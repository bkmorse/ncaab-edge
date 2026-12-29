"""Builds a game log (one row per finished D1-vs-D1 game) from ESPN."""
from datetime import date, timedelta

import pandas as pd

from . import espn

from .paths import DATA_DIR
BOX_FIELDS = {
    'fieldGoalsMade-fieldGoalsAttempted': ('fgm', 'fga'),
    'threePointFieldGoalsMade-threePointFieldGoalsAttempted': ('tpm', 'tpa'),
    'freeThrowsMade-freeThrowsAttempted': ('ftm', 'fta'),
    'offensiveRebounds': 'oreb',
    'defensiveRebounds': 'dreb',
    'assists': 'ast',
    'steals': 'stl',
    'blocks': 'blk',
    'totalTurnovers': 'tov',
    'fouls': 'pf',
}
BOX_STATS = ['fgm', 'fga', 'tpm', 'tpa', 'ftm', 'fta', 'oreb', 'dreb', 'ast',
             'stl', 'blk', 'tov', 'pf']


def current_season(today=None):
    """ESPN labels a season by the year it ends: Dec 2026 -> 2027."""
    today = today or date.today()
    return today.year + 1 if today.month >= 8 else today.year


def season_dates(season, until=None):
    start, end = date(season - 1, 11, 1), date(season, 4, 15)
    if until:
        end = min(end, until)
    day = start
    while day <= end:
        yield day
        day += timedelta(days=1)


def _parse_box(team_stats):
    out = {}
    for stat in team_stats:
        key = BOX_FIELDS.get(stat['name'])
        if not key:
            continue
        value = stat['displayValue']
        if isinstance(key, tuple):
            made, att = value.split('-')
            out[key[0]], out[key[1]] = int(made), int(att)
        else:
            out[key] = int(value)
    return out


def _game_rows(day, events, d1):
    """Final D1-vs-D1 games from one scoreboard, as partial rows."""
    rows = []
    for event in events:
        comp = event['competitions'][0]
        if not event['status']['type'].get('completed'):
            continue
        if event.get('season', {}).get('type') not in (2, 3):
            continue
        sides = {c['homeAway']: c for c in comp['competitors']}
        if set(sides) != {'home', 'away'}:
            continue
        home, away = sides['home'], sides['away']
        if home['team']['id'] not in d1 or away['team']['id'] not in d1:
            continue
        rows.append({
            'game_id': event['id'], 'date': day.isoformat(),
            'season': event['season']['year'],
            'postseason': event['season']['type'] == 3,
            'neutral': bool(comp.get('neutralSite')),
            'home_id': home['team']['id'], 'away_id': away['team']['id'],
            'home_pts': int(home['score']), 'away_pts': int(away['score']),
        })
    return rows


def fetch_season(season, until, log=print):
    """Return the game log for a season through ``until`` (inclusive)."""
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / ('games_%d.csv' % season)
    existing = pd.read_csv(path, dtype={'game_id': str, 'home_id': str,
                                        'away_id': str}) \
        if path.exists() else pd.DataFrame()
    last = date.fromisoformat(existing['date'].max()) if len(existing) else None

    d1 = espn.d1_teams()
    new_rows = []
    days = [d for d in season_dates(season, until) if not last or d > last]
    for i, day in enumerate(days):
        new_rows += _game_rows(day, espn.scoreboard(day), d1)
        if i % 20 == 0:
            log('  %d season: scanned through %s (%d new games)'
                % (season, day, len(new_rows)))
    if not new_rows:
        return existing

    log('  %d season: downloading %d box scores...' % (season, len(new_rows)))
    for row, summ in zip(new_rows, espn.summaries([r['game_id'] for r in new_rows])):
        try:
            teams = {t['homeAway']: _parse_box(t['statistics'])
                     for t in summ['boxscore']['teams']}
            for side in ('home', 'away'):
                for stat in BOX_STATS:
                    row['%s_%s' % (side, stat)] = teams[side][stat]
        except (KeyError, TypeError, ValueError):
            row['bad'] = True  # box score missing or incomplete
    new = pd.DataFrame(new_rows)
    if 'bad' in new:
        new = new[new['bad'] != True].drop(columns='bad')
    games = pd.concat([existing, new], ignore_index=True) \
        .drop_duplicates('game_id').sort_values(['date', 'game_id'])
    games.to_csv(path, index=False)
    return games


BOX_TOLERANCE = 5   # points; a bigger gap means the box score is wrong


def box_score_ok(games):
    """True where both teams' points match their box score (2 x FGM + 3PM +
    FTM) within BOX_TOLERANCE. A few dozen ESPN box scores are off by a point
    or two (stat-keeping slips); the handful off by more are unusable."""
    ok = pd.Series(True, index=games.index)
    for side in ('home', 'away'):
        calc = 2 * games[side + '_fgm'] + games[side + '_tpm'] + games[side + '_ftm']
        ok &= (calc - games[side + '_pts']).abs() <= BOX_TOLERANCE
    return ok


def load_games(seasons, until, log=print):
    games = pd.concat([fetch_season(s, until, log) for s in seasons], ignore_index=True)
    ok = box_score_ok(games)
    if (~ok).any():
        log('  Left out %d games whose box score doesn\'t match the final score.'
            % (~ok).sum())
    return games[ok].reset_index(drop=True)


PLAYER_STATS = ['min', 'pts', 'fgm', 'fga', 'tpm', 'tpa', 'ftm', 'fta',
                'oreb', 'dreb', 'ast', 'stl', 'blk', 'tov', 'pf']
_PLAYER_KEYS = {'minutes': 'min', 'points': 'pts', 'assists': 'ast',
                'turnovers': 'tov', 'steals': 'stl', 'blocks': 'blk',
                'offensiveRebounds': 'oreb', 'defensiveRebounds': 'dreb',
                'fouls': 'pf',
                'fieldGoalsMade-fieldGoalsAttempted': ('fgm', 'fga'),
                'threePointFieldGoalsMade-threePointFieldGoalsAttempted': ('tpm', 'tpa'),
                'freeThrowsMade-freeThrowsAttempted': ('ftm', 'fta')}


def _player_rows(game_id, summ):
    """One row per player who logged minutes in the game."""
    rows = []
    for team in (summ or {}).get('boxscore', {}).get('players', []):
        for block in team.get('statistics', []):
            keys = block.get('keys', [])
            for a in block.get('athletes', []):
                if a.get('didNotPlay') or not a.get('stats'):
                    continue
                row = {'game_id': game_id, 'team_id': team['team']['id'],
                       'player_id': a['athlete']['id'],
                       'player': a['athlete']['displayName']}
                try:
                    for k, v in zip(keys, a['stats']):
                        key = _PLAYER_KEYS.get(k)
                        if isinstance(key, tuple):
                            made, att = v.split('-')
                            row[key[0]], row[key[1]] = int(made), int(att)
                        elif key:
                            row[key] = int(v)
                except ValueError:
                    continue  # '--' placeholders: no usable stat line
                if row.get('min', 0) > 0:
                    rows.append(row)
    return rows


def load_players(games, log=print):
    """Player box scores for every game in ``games`` (from the summary cache)."""
    path = DATA_DIR / 'players.csv'
    existing = pd.read_csv(path, dtype={'game_id': str, 'team_id': str,
                                        'player_id': str}) \
        if path.exists() else pd.DataFrame(columns=['game_id'])
    todo = sorted(set(games['game_id']) - set(existing['game_id']))
    if todo:
        log('  reading player box scores for %d games...' % len(todo))
        rows = []
        for gid, summ in zip(todo, espn.summaries(todo)):
            rows += _player_rows(gid, summ)
        existing = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
        existing.to_csv(path, index=False)
    return existing


# --------------------------------------------------------------------------
# Game types (regular season, conference tournament, NCAA tournament, ...)
# --------------------------------------------------------------------------
NCAA_TOURNAMENT_ID = 22     # ESPN's id for the men's NCAA tournament
KINDS = ['regular', 'neutral_reg', 'conf', 'ncaa', 'other_post']
KIND_NAME = {'regular': 'Regular season, home/away', 'neutral_reg': 'Regular season, neutral site',
             'conf': 'Conference tournaments', 'ncaa': 'NCAA tournament',
             'other_post': 'NIT and other postseason'}


def event_kind(event):
    """One of KINDS for an ESPN scoreboard event."""
    comp = event['competitions'][0]
    if comp.get('tournamentId') == NCAA_TOURNAMENT_ID:
        return 'ncaa'
    if event.get('season', {}).get('type') == 3:
        return 'other_post'
    month = event.get('date', '')[5:7]
    if (comp.get('type') or {}).get('abbreviation') == 'TRNMNT' and month in ('02', '03'):
        return 'conf'
    return 'neutral_reg' if comp.get('neutralSite') else 'regular'


def event_kinds(games):
    """Series game_id -> kind, cached in data/events.csv (from the scoreboards,
    which are already on disk for past dates)."""
    path = DATA_DIR / 'events.csv'
    known = pd.read_csv(path, dtype=str).set_index('game_id')['kind'] if path.exists() \
        else pd.Series(dtype=str)
    missing = games[~games['game_id'].isin(known.index)]
    if len(missing):
        add = {}
        for day in sorted(set(missing['date'])):
            for ev in espn.scoreboard(date.fromisoformat(day)):
                add[ev['id']] = event_kind(ev)
        known = pd.concat([known, pd.Series(add, dtype=str)])
        known = known[~known.index.duplicated()]
        DATA_DIR.mkdir(exist_ok=True)
        known.rename_axis('game_id').rename('kind').to_csv(path)
    return known.reindex(games['game_id']).fillna('regular')
