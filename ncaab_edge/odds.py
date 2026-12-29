"""Sportsbook lines from The Odds API (https://the-odds-api.com).

Needs a free API key, read from the ODDS_API_KEY environment variable or the
file data/odds_api_key. One odds call returns every upcoming game, for all
three markets (spreads, totals, moneylines), so it covers the whole slate. It
costs 1 credit per market: 3 credits.

Quota budget (free tier = 500 credits/month): odds are reused for an hour, and
each day may spend at most (credits left / 30), about 5 refreshes a day on the
free tier, so the quota lasts. When the day's budget is spent, the last
downloaded odds are shown instead, with their age.

Every fetch is also logged to data/odds_seen.csv, so the first line seen for
each game and book acts as that book's "opener".
"""
import csv
import json
import difflib
import os
import re
import time
from datetime import date, datetime
from zoneinfo import ZoneInfo

import requests

from . import espn
from .paths import DATA_DIR

API = 'https://api.the-odds-api.com/v4'
KEY_FILE = DATA_DIR / 'odds_api_key'
SEEN_FILE = DATA_DIR / 'odds_seen.csv'
QUOTA_FILE = DATA_DIR / 'odds_quota.json'
DEFAULT_BOOKS = ['fanduel', 'betonlineag']
MARKETS = ['spreads', 'totals', 'h2h']   # h2h = moneyline; 1 credit each
CACHE_TTL = 3600          # reuse odds for an hour
MONTHLY_CREDITS = 500     # free tier; used until the API reports the real number
FORCE_REFRESH = False     # set by --refresh-odds (still within the daily budget)
EASTERN = ZoneInfo('America/New_York')

_memo = {}
last_note = None   # data age / credits from the last markets() call


def api_key():
    key = os.environ.get('ODDS_API_KEY')
    if not key and KEY_FILE.exists():
        key = KEY_FILE.read_text().strip()
    return key or None


def _quota():
    q = json.loads(QUOTA_FILE.read_text()) if QUOTA_FILE.exists() else {}
    today = date.today().isoformat()
    if q.get('day') != today:  # new day: fix today's allowance
        # The reset date isn't known, so budget as if the credits left must
        # last 30 more days. The API reports the true balance after each call,
        # so a monthly reset shows up automatically.
        remaining = q.get('remaining', MONTHLY_CREDITS)
        q = {'remaining': remaining, 'day': today, 'used_today': 0,
             'allowance': max(1, remaining // 30)}
    return q


def _save_quota(q):
    DATA_DIR.mkdir(exist_ok=True)
    QUOTA_FILE.write_text(json.dumps(q))


def budget_status():
    """(credits left this month, refreshes left today)."""
    q = _quota()
    return q['remaining'], max(0, q['allowance'] - q['used_today']) // len(MARKETS)


def _call(path, params, ttl, paid=False, cost=1):
    """GET with on-disk caching. Returns (json, note) where note describes
    data age / quota for paid calls. cost = credits the call uses."""
    url = '%s/%s' % (API, path)
    cache_url = url + '?' + '&'.join('%s=%s' % kv for kv in sorted(params.items())
                                     if kv[0] != 'apiKey')
    cached = espn._cache_path(cache_url)
    age = time.time() - cached.stat().st_mtime if cached.exists() else None
    fresh = age is not None and age < ttl and not (paid and FORCE_REFRESH)
    q = _quota() if paid else None

    def from_cache(reason):
        stamp = datetime.fromtimestamp(cached.stat().st_mtime).strftime('%b %d %I:%M %p')
        return json.loads(cached.read_text()), 'odds from %s (%s)' % (stamp, reason)

    def left():
        return max(0, q['allowance'] - q['used_today']) // cost

    if fresh:
        return (from_cache('cached; %d credits left, %d refreshes left today'
                           % (q['remaining'], left()))
                if paid else (json.loads(cached.read_text()), None))
    if paid and q['used_today'] + cost > q['allowance']:
        if age is None:
            return [], ('no odds: today\'s budget of %d refreshes is used up'
                        % q['allowance'])
        return from_cache('daily budget used; next refresh tomorrow')
    resp = requests.get(url, params=params, timeout=20)
    if resp.status_code == 401:
        raise SystemExit('The Odds API rejected the API key (401). Check '
                         'ODDS_API_KEY or %s.' % KEY_FILE)
    if resp.status_code == 429 or (resp.status_code >= 400 and age is not None):
        if paid:
            q['remaining'] = 0 if resp.status_code == 429 else q['remaining']
            _save_quota(q)
        if age is not None:
            return from_cache('The Odds API refused (%d); showing last odds'
                              % resp.status_code)
        raise SystemExit('The Odds API refused the request (%d).' % resp.status_code)
    resp.raise_for_status()
    espn.CACHE_DIR.mkdir(exist_ok=True)
    cached.write_text(resp.text)
    if not paid:
        return resp.json(), None
    q['used_today'] += int(float(resp.headers.get('x-requests-last') or cost))
    if resp.headers.get('x-requests-remaining') is not None:
        q['remaining'] = int(float(resp.headers['x-requests-remaining']))
    _save_quota(q)
    return resp.json(), 'odds just updated; %d credits left, %d refreshes left today' % (
        q['remaining'], left())


def sport_key(key):
    """Find the NCAA men's basketball key from the (free) sports list."""
    sports, _ = _call('sports', {'apiKey': key, 'all': 'true'}, ttl=30 * 86400)
    for s in sports:
        text = (s.get('title', '') + ' ' + s.get('description', '')).lower()
        if s.get('group') == 'Basketball' and ('ncaa' in text or 'college' in text) \
           and 'women' not in text and 'champ' not in s['key']:
            return s['key']
    return 'basketball_ncaab'


def _norm(name):
    n = name.lower().replace('&', 'and')
    n = re.sub(r'\bst\b\.?', 'state', n)
    n = re.sub(r"[^a-z0-9 ]", '', n)
    return re.sub(r'\s+', ' ', n).strip()


def _match_events(events, day_events):
    """Map Odds API events to ESPN event ids by team names and date."""
    out = {}
    for ev in events:
        local = datetime.fromisoformat(ev['commence_time'].replace('Z', '+00:00')) \
            .astimezone(EASTERN).date()
        best, best_score = None, 0.0
        for espn_ev in day_events.get(local, []):
            comp = espn_ev['competitions'][0]
            names = {c['homeAway']: _norm(c['team']['displayName'])
                     for c in comp['competitors']}
            sc = min(difflib.SequenceMatcher(None, _norm(ev['home_team']), names.get('home', '')).ratio(),
                     difflib.SequenceMatcher(None, _norm(ev['away_team']), names.get('away', '')).ratio())
            # neutral-site games are sometimes listed with home/away swapped
            sw = min(difflib.SequenceMatcher(None, _norm(ev['home_team']), names.get('away', '')).ratio(),
                     difflib.SequenceMatcher(None, _norm(ev['away_team']), names.get('home', '')).ratio())
            score, swapped = max((sc, False), (sw, True))
            if score > best_score:
                best, best_score, best_swapped = espn_ev['id'], score, swapped
        if best and best_score >= 0.6:
            out[ev['id']] = (best, best_swapped)
    return out


def lines(days, books=None):
    """{espn_event_id: {book: (home_line, home_price, away_price)}} for ``days``.

    home_line uses ESPN's home team: -3.5 means ESPN's home team is favored
    by 3.5. Returns {} when no API key is configured.
    """
    return markets(days, books)['spreads']


def parse_events(events, matched):
    """Odds API events -> {'spreads': {espn_id: {book: (home_line, home_price,
    away_price)}}, 'totals': {espn_id: {book: (total, over_price,
    under_price)}}, 'h2h': {espn_id: {book: (home_price, away_price)}}}."""
    out = {'spreads': {}, 'totals': {}, 'h2h': {}}
    for ev in events:
        if ev['id'] not in matched:
            continue
        espn_id, swapped = matched[ev['id']]
        home_name = ev['away_team'] if swapped else ev['home_team']
        away_name = ev['home_team'] if swapped else ev['away_team']
        for bk in ev.get('bookmakers', []):
            for mk in bk.get('markets', []):
                pts = {o['name']: (o.get('point'), o.get('price')) for o in mk['outcomes']}
                if mk['key'] == 'spreads':
                    point, price = pts.get(home_name, (None, None))
                    if point is not None:
                        out['spreads'].setdefault(espn_id, {})[bk['title']] = (
                            float(point), price, pts.get(away_name, (None, None))[1])
                elif mk['key'] == 'totals':
                    point, over = pts.get('Over', (None, None))
                    if point is not None:
                        out['totals'].setdefault(espn_id, {})[bk['title']] = (
                            float(point), over, pts.get('Under', (None, None))[1])
                elif mk['key'] == 'h2h':
                    hp, ap = pts.get(home_name, (None, None))[1], \
                        pts.get(away_name, (None, None))[1]
                    if hp is not None and ap is not None:
                        out['h2h'].setdefault(espn_id, {})[bk['title']] = (hp, ap)
    return out


def markets(days, books=None, quiet=False):
    """Spreads, totals and moneylines for ``days`` (see parse_events).

    All empty when no API key is configured. The data age and credit status
    is printed (unless ``quiet``) and kept in ``last_note``.
    """
    global last_note
    key = api_key()
    if not key:
        return {'spreads': {}, 'totals': {}, 'h2h': {}}
    books = books or DEFAULT_BOOKS
    memo_key = (tuple(sorted(days)), tuple(books))
    if memo_key in _memo:
        return _memo[memo_key]
    events, note = _call('sports/%s/odds' % sport_key(key), {
        'apiKey': key, 'markets': ','.join(MARKETS), 'oddsFormat': 'american',
        'bookmakers': ','.join(books)}, ttl=CACHE_TTL, paid=True, cost=len(MARKETS))
    day_events = {d: espn.scoreboard(d) for d in days}
    out = parse_events(events, _match_events(events, day_events))
    if note and note.startswith("odds just"):  # log only fresh downloads
        now = datetime.now().isoformat(timespec='seconds')
        _log_seen([[now, eid, book, line, hp]
                   for eid, books_ in out['spreads'].items()
                   for book, (line, hp, _) in books_.items()])
    last_note = note
    if note and not quiet:
        print('(FanDuel/BetOnline: %s)' % note)
    _memo[memo_key] = out
    return out


def _log_seen(rows):
    if not rows:
        return
    new = not SEEN_FILE.exists()
    with open(SEEN_FILE, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['seen_at', 'event_id', 'book', 'home_line', 'price'])
        w.writerows(rows)


def first_seen():
    """{(event_id, book): first home_line logged} = our record of the opener."""
    out = {}
    if SEEN_FILE.exists():
        with open(SEEN_FILE) as f:
            for r in csv.DictReader(f):
                out.setdefault((r['event_id'], r['book']), float(r['home_line']))
    return out
