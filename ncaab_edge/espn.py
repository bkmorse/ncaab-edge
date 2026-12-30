"""Thin client for ESPN's public (unofficial) men's college basketball JSON API.

Responses for finished games and past dates never change, so they are cached
on disk under ``cache/``. Anything that can still change (today's scoreboard,
rankings, team list) is cached for a short time only.
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha1

import requests

BASE = 'https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball'
D1_GROUP = 50
from .paths import CACHE_DIR
SHORT_TTL = 60 * 30  # 30 minutes for data that can still change

_session = requests.Session()
_session.headers['User-Agent'] = 'ncaab-predictor/1.0'


def _cache_path(url):
    return CACHE_DIR / (sha1(url.encode()).hexdigest() + '.json')


def get(url, ttl=None, retries=4):
    """GET a JSON document. ttl=None caches forever; ttl=0 skips the cache."""
    path = _cache_path(url)
    if ttl != 0 and path.exists():
        if ttl is None or time.time() - path.stat().st_mtime < ttl:
            return json.loads(path.read_text())
    for attempt in range(retries):
        try:
            resp = _session.get(url, timeout=20)
            if resp.status_code == 200:
                data = resp.json()
                CACHE_DIR.mkdir(exist_ok=True)
                path.write_text(json.dumps(data))
                return data
            if resp.status_code == 404:
                if ttl is None:  # permanent data: remember that it doesn't exist
                    CACHE_DIR.mkdir(exist_ok=True)
                    path.write_text('null')
                return None
        except (requests.RequestException, ValueError):
            pass
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError('ESPN request failed: %s' % url)


def d1_teams():
    data = get('%s/teams?groups=%d&limit=500' % (BASE, D1_GROUP), ttl=86400)
    teams = [t['team'] for t in data['sports'][0]['leagues'][0]['teams']]
    return {t['id']: t for t in teams}


def scoreboard(day, ttl=SHORT_TTL):
    """All D1 games on a date. Others are cached for ``ttl`` seconds; a past
    date is cached forever once every game on it is settled (a copy saved while
    games were still on, e.g. the night of, is fetched again)."""
    url = '%s/scoreboard?dates=%s&groups=%d&limit=500' % (
        BASE, day.strftime('%Y%m%d'), D1_GROUP)
    if day < date.today():
        data = get(url, ttl=None)
        if data and not all(_settled(e) for e in data.get('events', [])):
            data = get(url, ttl=SHORT_TTL if _cache_path(url).stat().st_mtime >
                       time.time() - SHORT_TTL else 0)
    else:
        data = get(url, ttl=ttl)
    return data.get('events', []) if data else []


def _settled(event):
    """Final, or never going to be played (postponed, canceled, forfeited)."""
    t = event.get('status', {}).get('type', {})
    return bool(t.get('completed')) or t.get('state') == 'post' or t.get('name') in (
        'STATUS_POSTPONED', 'STATUS_CANCELED', 'STATUS_FORFEIT', 'STATUS_ABANDONED')


def summary(event_id):
    """Full game summary incl. team box scores. Only call for final games."""
    return get('%s/summary?event=%s' % (BASE, event_id))


def summaries(event_ids, workers=8, chunk=500):
    """Summaries in order, fetched in parallel, a chunk at a time so that only
    ``chunk`` of them (they are large) are in memory at once."""
    event_ids = list(event_ids)
    with ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(event_ids), chunk):
            yield from pool.map(summary, event_ids[i:i + chunk])


def ap_rankings():
    """{team_id: rank} from the current AP poll (falls back to first poll)."""
    data = get('%s/rankings' % BASE, ttl=SHORT_TTL * 4) or {}
    polls = data.get('rankings', [])
    poll = next((p for p in polls if p.get('type') == 'ap' or
                 'AP' in p.get('name', '')), polls[0] if polls else None)
    if not poll:
        return {}
    return {r['team']['id']: r['current'] for r in poll['ranks']}
