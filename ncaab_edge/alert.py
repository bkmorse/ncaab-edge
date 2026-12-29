"""Nightly alert: check the next day's lines and notify when there are picks.

`ncaab alert` evaluates a day's games (tomorrow after 3 pm, else today),
saves the predictions to the prediction log, writes the `picks` report to
alerts/<date>.txt and, when something qualifies, shows a macOS notification.

`ncaab alert --install` runs it every evening with launchd (macOS's built-in
scheduler; a missed run happens when the Mac wakes). One run uses one odds
refresh (3 credits of The Odds API's free 500 a month).
"""
import contextlib
import io
import os
import plistlib
import shutil
import subprocess
import sys
from datetime import date, datetime, timedelta

from .paths import ALERTS_DIR, HOME

LABEL = 'com.ncaab-edge.alert'
PLIST = os.path.expanduser('~/Library/LaunchAgents/%s.plist' % LABEL)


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
    day = day or default_day()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print('ncaab-edge alert, %s\n' % datetime.now().strftime('%a %b %d %I:%M %p'))
        picks = print_picks(pred, day, n)
    ALERTS_DIR.mkdir(parents=True, exist_ok=True)
    path = ALERTS_DIR / ('%s.txt' % day.isoformat())
    path.write_text(buf.getvalue())
    print(buf.getvalue(), end='')
    when = 'today' if day == date.today() else day.strftime('%a %b %d')
    if picks:
        top = picks[0]
        notify('ncaab-edge: %d pick%s for %s' % (len(picks), 's' if len(picks) > 1 else '', when),
               '%s %+d @ %s (EV %+.1f%%). Full list: ncaab picks%s' % (
                   top['label'].split(' (')[0], top['price'], top['book'], 100 * top['ev'],
                   '' if day == date.today() else ' --date %s' % day))
    elif always_notify:
        notify('ncaab-edge', 'No picks for %s yet.' % when)
    return picks, path


def install(hour=21, minute=0, python=None):
    """Write and load the launchd job. Returns the plist path."""
    ALERTS_DIR.mkdir(parents=True, exist_ok=True)
    job = {
        'Label': LABEL,
        'ProgramArguments': [python or sys.executable, '-m', 'ncaab_edge', 'alert'],
        'EnvironmentVariables': {'NCAAB_HOME': str(HOME),
                                 'PATH': '/usr/bin:/bin:/usr/sbin:/sbin'},
        'WorkingDirectory': str(HOME),
        'StartCalendarInterval': {'Hour': hour, 'Minute': minute},
        'StandardOutPath': str(ALERTS_DIR / 'launchd.log'),
        'StandardErrorPath': str(ALERTS_DIR / 'launchd.log'),
    }
    os.makedirs(os.path.dirname(PLIST), exist_ok=True)
    _launchctl('bootout')            # replace an older version, if any
    with open(PLIST, 'wb') as f:
        plistlib.dump(job, f)
    r = _launchctl('bootstrap')
    if r.returncode != 0:
        raise SystemExit('launchctl could not load the job: %s' % r.stderr.strip())
    return PLIST


def uninstall():
    _launchctl('bootout')
    if os.path.exists(PLIST):
        os.remove(PLIST)
        return True
    return False


def installed():
    """(hour, minute) of the installed job, or None."""
    if not os.path.exists(PLIST):
        return None
    with open(PLIST, 'rb') as f:
        t = plistlib.load(f).get('StartCalendarInterval', {})
    return t.get('Hour'), t.get('Minute', 0)


def _launchctl(action):
    domain = 'gui/%d' % os.getuid()
    args = [domain, PLIST] if action == 'bootstrap' else ['%s/%s' % (domain, LABEL)]
    return subprocess.run(['launchctl', action] + args, capture_output=True, text=True)
