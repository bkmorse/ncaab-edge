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
from pathlib import Path

import requests

BASE = 'https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball'
D1_GROUP = 50
CACHE_DIR = Path(__file__).resolve().parent.parent / 'cache'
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
                return None
        except (requests.RequestException, ValueError):
            pass
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError('ESPN request failed: %s' % url)


def d1_teams():
    data = get('%s/teams?groups=%d&limit=500' % (BASE, D1_GROUP), ttl=86400)
    teams = [t['team'] for t in data['sports'][0]['leagues'][0]['teams']]
    return {t['id']: t for t in teams}


def scoreboard(day):
    """All D1 games on a date. Past dates are cached forever."""
    url = '%s/scoreboard?dates=%s&groups=%d&limit=500' % (
        BASE, day.strftime('%Y%m%d'), D1_GROUP)
    ttl = None if day < date.today() else SHORT_TTL
    data = get(url, ttl=ttl)
    return data.get('events', []) if data else []


def summary(event_id):
    """Full game summary incl. team box scores. Only call for final games."""
    return get('%s/summary?event=%s' % (BASE, event_id))


def summaries(event_ids, workers=8):
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(summary, event_ids))


def ap_rankings():
    """{team_id: rank} from the current AP poll (falls back to first poll)."""
    data = get('%s/rankings' % BASE, ttl=SHORT_TTL * 4) or {}
    polls = data.get('rankings', [])
    poll = next((p for p in polls if p.get('type') == 'ap' or
                 'AP' in p.get('name', '')), polls[0] if polls else None)
    if not poll:
        return {}
    return {r['team']['id']: r['current'] for r in poll['ranks']}
