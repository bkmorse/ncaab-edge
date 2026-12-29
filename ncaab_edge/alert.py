"""Pick alerts: a nightly summary, and a watcher that catches new lines.

`ncaab alert` evaluates a day's games (tomorrow after 3 pm, else today),
saves the predictions to the prediction log, writes the `picks` report to
alerts/<date>.txt and, when something qualifies, shows a macOS notification.
One run uses one odds refresh (3 credits of The Odds API's free 500 a month).

`ncaab alert --watch` is the early-line watcher. Opening lines are where the
model did best in backtests, and they move within hours, so it checks
ESPN's (free) DraftKings lines for today and tomorrow and looks only at games
whose lines appeared since the last check. It spends odds credits only when
one of those new games looks like a pick at DraftKings, to get FanDuel and
BetOnline prices before notifying. Each game is alerted at most once.

Both run on a schedule with launchd (macOS's built-in scheduler; a run missed
while the Mac slept happens when it wakes): `--install` for the nightly job,
`--install --watch` for the watcher (every 30 minutes, quiet overnight).
`ncaab update --install` adds a morning retrain (6 am) with the same scheduler.
"""
import contextlib
import io
import os
import plistlib
import shutil
import subprocess
import json
import sys
from datetime import date, datetime, timedelta

from .paths import ALERTS_DIR, HOME

LABEL = 'com.ncaab-edge.alert'
WATCH_LABEL = 'com.ncaab-edge.watch'
PLIST = os.path.expanduser('~/Library/LaunchAgents/%s.plist' % LABEL)
WATCH_PLIST = os.path.expanduser('~/Library/LaunchAgents/%s.plist' % WATCH_LABEL)
UPDATE_LABEL = 'com.ncaab-edge.update'
UPDATE_PLIST = os.path.expanduser('~/Library/LaunchAgents/%s.plist' % UPDATE_LABEL)
SEEN_FILE = ALERTS_DIR / 'seen_lines.json'   # game id -> when its line was first seen
WATCH_LOG = ALERTS_DIR / 'watch.txt'
QUIET_HOURS = (1, 8)       # the watcher does nothing from 1 am to 8 am
SCOREBOARD_TTL = 300       # the watcher wants lines no older than 5 minutes


def default_day(now=None):
    now = now or datetime.now()
    return now.date() + timedelta(days=1) if now.hour >= 15 else now.date()


def notify(title, message):
    """macOS notification (no-op elsewhere). Returns True if shown."""
    if sys.platform != 'darwin' or not shutil.which('osascript'):
        return False
    script = 'display notification %s with title %s' % (_q(message), _q(title))
    return subprocess.run(['osascript', '-e', script], capture_output=True).returncode == 0


def _q(text):
    return '"%s"' % str(text).replace('\\', '\\\\').replace('"', '\\"')


def run(pred, day=None, n=5, always_notify=False):
    """Evaluate ``day``, save the report, notify. Returns (picks, report path)."""
    from .cmd_predict import print_picks
    from . import picklog
    day = day or default_day()
    results = []
    try:
        picklog.grade()
        results = picklog.day_report(day - timedelta(days=1))
    except Exception:   # offline: the picks still matter more
        pass
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print('ncaab-edge alert, %s\n' % datetime.now().strftime('%a %b %d %I:%M %p'))
        if results:
            print('\n'.join(results) + '\n')
        picks = print_picks(pred, day, n, source='alert')
    ALERTS_DIR.mkdir(parents=True, exist_ok=True)
    path = ALERTS_DIR / ('%s.txt' % day.isoformat())
    path.write_text(buf.getvalue())
    print(buf.getvalue(), end='')
    mark_seen(lined_games([day]))   # so the watcher doesn't repeat these
    when = 'today' if day == date.today() else day.strftime('%a %b %d')
    yesterday = _short_result(results)
    if picks:
        top = picks[0]
        notify('ncaab-edge: %d pick%s for %s' % (len(picks), 's' if len(picks) > 1 else '', when),
               '%s%s %+d @ %s (EV %+.1f%%). Full list: ncaab picks%s' % (
                   yesterday, top['label'].split(' (')[0], top['price'], top['book'],
                   100 * top['ev'], '' if day == date.today() else ' --date %s' % day))
    elif always_notify or yesterday:
        notify('ncaab-edge', '%sNo picks for %s yet.' % (yesterday, when))
    return picks, path


def _short_result(lines):
    """'Yesterday 3-2, +0.80u. ' from day_report's first line, or ''."""
    if not lines or 'still open.' in lines[0] and ', ' not in lines[0]:
        return ''
    rec = lines[0].split(': ', 1)[1].split(', beat')[0].split(' (')[0]
    return 'Yesterday %s. ' % rec.replace(' units', 'u')


# --------------------------------------------------------------------------
# Early-line watcher
# --------------------------------------------------------------------------
def lined_games(days, ttl=None):
    """{game_id: day} for games not started yet that have a DraftKings line."""
    from . import espn
    from .market import market_line
    out = {}
    for day in days:
        events = espn.scoreboard(day, ttl) if ttl else espn.scoreboard(day)
        for ev in events:
            comp = ev['competitions'][0]
            if ev['status']['type'].get('state') == 'pre' and market_line(comp)[0] is not None:
                out[ev['id']] = day
    return out


def load_seen():
    return json.loads(SEEN_FILE.read_text()) if SEEN_FILE.exists() else {}


def mark_seen(game_ids, now=None):
    """Remember games whose lines were looked at; forget ones over 2 weeks old."""
    seen = load_seen()
    stamp = (now or datetime.now()).isoformat(timespec='minutes')
    for gid in game_ids:
        seen.setdefault(gid, stamp)
    cutoff = ((now or datetime.now()) - timedelta(days=14)).isoformat()
    seen = {k: v for k, v in seen.items() if v >= cutoff}
    ALERTS_DIR.mkdir(parents=True, exist_ok=True)
    SEEN_FILE.write_text(json.dumps(seen, indent=0))


def quiet(now):
    return QUIET_HOURS[0] <= now.hour < QUIET_HOURS[1]


def watch(make_pred, now=None, n=5):
    """One watcher pass. ``make_pred`` builds the Predictor, only if there are
    new lines. Returns the picks found (list), or None when it did nothing."""
    from . import odds, settings, slate
    now = now or datetime.now()
    if quiet(now):
        return None
    days = [now.date(), now.date() + timedelta(days=1)]
    seen = load_seen()
    new = {g: d for g, d in lined_games(days, SCOREBOARD_TTL).items() if g not in seen}
    if not new:
        return None
    pred = make_pred()
    sizing = settings.status()
    picks, notes = [], []
    for day in sorted(set(new.values())):
        ids = {g for g, d in new.items() if d == day}
        games = [g for g in slate.evaluate(pred, day, fetch_odds=False)
                 if g['event']['id'] in ids]
        # A looser screen at DraftKings decides whether other books are worth
        # a refresh: FanDuel or BetOnline may have a better number.
        maybe = slate.candidates(pred, games, sizing, min_spread=slate.MIN_SPREAD_EDGE - 1,
                                 min_ml=0.0)
        if maybe and odds.api_key():
            if odds.budget_status()[1] == 0:
                notes.append('no odds refreshes left today: FanDuel/BetOnline prices '
                             'may be old')
            # spends a refresh if the budget allows, else uses the last odds
            games = [g for g in slate.evaluate(pred, day) if g['event']['id'] in ids]
        picks += [c for c in slate.candidates(pred, games, sizing) if not c['major']]
    mark_seen(new, now)
    picks.sort(key=lambda c: -c['ev'])
    from . import picklog
    picklog.record(picks[:n], 'watch')
    _log_watch(now, new, picks, notes)
    if picks:
        top = picks[0]
        when = 'today' if top['g']['day'] == date.today() else top['g']['day'].strftime('%a')
        notify('ncaab-edge: new line%s, %d pick%s' % ('s' if len(new) > 1 else '', len(picks),
                                                     's' if len(picks) > 1 else ''),
               '%s %+d @ %s, %s (EV %+.1f%%). Details: %s' % (
                   top['label'].split(' (')[0], top['price'], top['book'], when,
                   100 * top['ev'], WATCH_LOG.name))
    return picks[:n]


def _log_watch(now, new, picks, notes):
    lines = ['%s  %d new line%s' % (now.strftime('%a %b %d %I:%M %p'), len(new),
                                    '' if len(new) == 1 else 's')]
    for c in picks:
        stake = ('$%g' % c['stake']) if c['stake'] is not None else \
            '%.1f%% of bankroll' % (100 * c['stake_pct'])
        lines.append('  %s %+d @ %s  (%s, %s)  EV %+.1f%%, stake %s' % (
            c['label'], c['price'], c['book'], c['g']['game'], c['g']['day'],
            100 * c['ev'], stake))
        lines += ['    - %s' % f for f in c['flags']]
        lines.append('    log: ncaab bet "%s" --price %+d --book %s' % (
            c['bet'], c['price'], c['book'].replace('.ag', '')))
    if not picks:
        lines.append('  no picks among them')
    lines += ['  (%s)' % x for x in notes]
    ALERTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(WATCH_LOG, 'a') as f:
        f.write('\n'.join(lines) + '\n\n')
    print('\n'.join(lines))


# --------------------------------------------------------------------------
# launchd jobs
# --------------------------------------------------------------------------
def _job(label, args, python, schedule):
    return {
        'Label': label,
        'ProgramArguments': [python or sys.executable, '-m', 'ncaab_edge'] + args,
        'EnvironmentVariables': {'NCAAB_HOME': str(HOME),
                                 'PATH': '/usr/bin:/bin:/usr/sbin:/sbin'},
        'WorkingDirectory': str(HOME),
        **schedule,
        'StandardOutPath': str(ALERTS_DIR / 'launchd.log'),
        'StandardErrorPath': str(ALERTS_DIR / 'launchd.log'),
    }


def _load(label, plist, job):
    ALERTS_DIR.mkdir(parents=True, exist_ok=True)
    os.makedirs(os.path.dirname(plist), exist_ok=True)
    _launchctl('bootout', label, plist)            # replace an older version, if any
    with open(plist, 'wb') as f:
        plistlib.dump(job, f)
    r = _launchctl('bootstrap', label, plist)
    if r.returncode != 0:
        raise SystemExit('launchctl could not load the job: %s' % r.stderr.strip())
    return plist


def install(hour=21, minute=0, python=None):
    """Write and load the nightly job. Returns the plist path."""
    return _load(LABEL, PLIST, _job(LABEL, ['alert'], python,
                                    {'StartCalendarInterval': {'Hour': hour, 'Minute': minute}}))


def install_watch(minutes=30, python=None):
    """Write and load the watcher job (runs every ``minutes``)."""
    return _load(WATCH_LABEL, WATCH_PLIST,
                 _job(WATCH_LABEL, ['alert', '--watch'], python,
                      {'StartInterval': int(minutes * 60), 'RunAtLoad': True}))


def install_update(hour=6, minute=0, python=None):
    """Write and load the morning retrain job (`ncaab update`), so the first
    command of the day doesn't have to wait for it."""
    return _load(UPDATE_LABEL, UPDATE_PLIST,
                 _job(UPDATE_LABEL, ['update'], python,
                      {'StartCalendarInterval': {'Hour': hour, 'Minute': minute}}))


def uninstall(watcher=False, job=None):
    """Remove a job: job = 'nightly' (default), 'watch' or 'update'."""
    job = job or ('watch' if watcher else 'nightly')
    label, plist = {'nightly': (LABEL, PLIST), 'watch': (WATCH_LABEL, WATCH_PLIST),
                    'update': (UPDATE_LABEL, UPDATE_PLIST)}[job]
    _launchctl('bootout', label, plist)
    if os.path.exists(plist):
        os.remove(plist)
        return True
    return False


def installed():
    """(hour, minute) of the installed nightly job, or None."""
    if not os.path.exists(PLIST):
        return None
    with open(PLIST, 'rb') as f:
        t = plistlib.load(f).get('StartCalendarInterval', {})
    return t.get('Hour'), t.get('Minute', 0)


def update_installed():
    """(hour, minute) of the morning retrain job, or None."""
    if not os.path.exists(UPDATE_PLIST):
        return None
    with open(UPDATE_PLIST, 'rb') as f:
        t = plistlib.load(f).get('StartCalendarInterval', {})
    return t.get('Hour'), t.get('Minute', 0)


def watch_installed():
    """Minutes between watcher runs, or None."""
    if not os.path.exists(WATCH_PLIST):
        return None
    with open(WATCH_PLIST, 'rb') as f:
        return plistlib.load(f).get('StartInterval', 0) // 60


def _launchctl(action, label=LABEL, plist=PLIST):
    domain = 'gui/%d' % os.getuid()
    args = [domain, plist] if action == 'bootstrap' else ['%s/%s' % (domain, label)]
    return subprocess.run(['launchctl', action] + args, capture_output=True, text=True)
