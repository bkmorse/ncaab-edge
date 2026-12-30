"""ESPN's BPI game predictions: a second outside rating next to Torvik's.

ESPN's Basketball Power Index publishes a predicted margin for every game in
its core API (the "predictor"), and keeps the pre-game number after the game
is played, so it can be backtested fairly. Added to the main model it cut the
average miss by 0.03 pts (better in all six seasons, most in Nov-Dec, when
BPI's roster and recruiting inputs matter most); see README.

Training games are kept in data/bpi.csv so each retrain only downloads new
games. Margins are from the home team's point of view, like everything else.
Where BPI is missing, Torvik's prediction stands in (they agree closely).
"""
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

from . import espn
from .paths import DATA_DIR

ARCHIVE = DATA_DIR / 'bpi.csv'
URL = ('https://sports.core.api.espn.com/v2/sports/basketball/leagues/'
       'mens-college-basketball/events/{0}/competitions/{0}/predictor')
UPCOMING_TTL = 3 * 3600      # BPI updates its numbers about once a day
MISSING_AFTER = 3            # days after a game to stop retrying a missing number


def parse(doc, home_id):
    """Home-team predicted margin from a predictor document, or NaN."""
    try:
        team = doc['homeTeam']
        stats = {s['name']: s.get('value') for s in team.get('statistics', [])}
        mov = float(stats['teampredmov'])
    except (KeyError, TypeError, ValueError):
        return np.nan
    m = re.search(r'/teams/(\d+)', team.get('team', {}).get('$ref', ''))
    if m and str(home_id) and m.group(1) != str(home_id):
        mov = -mov                      # ESPN listed the other team as home
    return mov


def _fetch(game_id, home_id):
    """(margin or NaN, whether the request worked)."""
    try:
        r = requests.get(URL.format(game_id), timeout=20,
                         headers={'User-Agent': 'ncaab-predictor/1.0'})
    except requests.RequestException:
        return np.nan, False
    if r.status_code != 200:
        return np.nan, r.status_code == 404
    try:
        return parse(r.json(), home_id), True
    except ValueError:
        return np.nan, False


def load_archive():
    if not ARCHIVE.exists():
        return pd.DataFrame(columns=['game_id', 'bpi']).set_index('game_id')['bpi']
    df = pd.read_csv(ARCHIVE, dtype={'game_id': str})
    return df.set_index('game_id')['bpi']


def history(meta, log=print, workers=4):
    """BPI margins aligned with ``meta`` (training games), downloading any not
    in the archive. Games still missing a few days later are recorded as
    missing so they aren't requested every day."""
    arch = load_archive()
    ids = meta['game_id'].astype(str).values
    homes = meta['home_id'].astype(str).values
    dates = pd.to_datetime(meta['date']).dt.date.values
    todo = [i for i, g in enumerate(ids) if g not in arch.index]
    if todo:
        log('Downloading ESPN BPI predictions for %d games%s...' % (
            len(todo), ' (one time, about %d minutes)' % (len(todo) // 800 + 1)
            if len(todo) > 2000 else ''))
        with ThreadPoolExecutor(workers) as pool:
            got = list(pool.map(lambda i: _fetch(ids[i], homes[i]), todo))
        cutoff = date.today() - timedelta(days=MISSING_AFTER)
        # keep numbers found, and games ESPN answered for without one (a few
        # days on, it never will); failed requests are retried next time
        new = {ids[i]: v for i, (v, ok) in zip(todo, got)
               if np.isfinite(v) or (ok and dates[i] < cutoff)}
        if new:
            arch = pd.concat([arch, pd.Series(new, name='bpi')])
            arch.index.name = 'game_id'
            ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
            arch.reset_index().to_csv(ARCHIVE, index=False)
    out = arch.reindex(ids).values.astype(float)
    log('ESPN BPI predictions matched for %d of %d training games.'
        % (np.isfinite(out).sum(), len(out)))
    return out


def upcoming(events):
    """{event id: BPI home margin} for upcoming ESPN scoreboard events (cached
    for a few hours; games without a number are left out)."""
    out = {}

    def one(event):
        try:
            comp = event['competitions'][0]
            home = next(c['team']['id'] for c in comp['competitors']
                        if c.get('homeAway') == 'home')
            doc = espn.get(URL.format(event['id']), ttl=UPCOMING_TTL, retries=2)
        except Exception:
            return None
        return parse(doc, home) if doc else None

    with ThreadPoolExecutor(4) as pool:
        for event, v in zip(events, pool.map(one, events)):
            if v is not None and np.isfinite(v):
                out[event['id']] = float(v)
    return out


def fill(bpi_margin, torvik_margin):
    """BPI where known, else Torvik's prediction (NaN only if both are missing)."""
    b = np.asarray(bpi_margin, dtype=float)
    t = np.asarray(torvik_margin, dtype=float)
    return np.where(np.isfinite(b), b, t)
