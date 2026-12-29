"""Rest between games: days since each team's previous game.

Backtests (six seasons) found that a team playing on consecutive days does
worse than its ratings say, and adding rest to the model gained about 40
units over some 4,400 bets with a 3+ point edge at closing lines. About 4% of
games are back-to-backs, mostly in early-season events and conference
tournaments. Travel distance, time zones and altitude were tested too and
didn't help, so they're left out.

Features (home minus away):
  d_rest - days of rest, capped at MAX_REST (a team's first game counts as MAX_REST)
  d_b2b  - 1 if the team played the day before
"""
from datetime import date, timedelta

import numpy as np
import pandas as pd

MAX_REST = 7
FEATURES = ['d_rest', 'd_b2b']


def rest_table(games):
    """Series indexed by (game_id, team_id): days since the team's previous
    game that season, capped at MAX_REST."""
    g = games[['game_id', 'date', 'season', 'home_id', 'away_id']]
    long = pd.concat([g.rename(columns={side: 'team'})[['game_id', 'date', 'season', 'team']]
                      for side in ('home_id', 'away_id')], ignore_index=True)
    long['d'] = pd.to_datetime(long['date'])
    long = long.sort_values(['team', 'd'])
    rest = long.groupby(['team', 'season'])['d'].diff().dt.days
    long['rest'] = rest.fillna(MAX_REST).clip(upper=MAX_REST)
    return long.set_index(['game_id', 'team'])['rest']


def features(rest_home, rest_away):
    rh = np.minimum(np.asarray(rest_home, dtype=float), MAX_REST)
    ra = np.minimum(np.asarray(rest_away, dtype=float), MAX_REST)
    return pd.DataFrame({'d_rest': rh - ra,
                         'd_b2b': (rh <= 1).astype(float) - (ra <= 1).astype(float)})


def game_features(rest, game_ids, home_ids, away_ids):
    """Rest features for historical games."""
    h = rest.reindex(list(zip(game_ids, home_ids))).fillna(MAX_REST).values
    a = rest.reindex(list(zip(game_ids, away_ids))).fillna(MAX_REST).values
    return features(h, a)


def last_games(games):
    """DataFrame team_id, last_date: each team's latest game of the latest season."""
    cur = games[games['season'] == games['season'].max()]
    long = pd.concat([cur[['date', side]].rename(columns={side: 'team_id'})
                      for side in ('home_id', 'away_id')])
    return long.groupby('team_id')['date'].max().reset_index(name='last_date')


def rest_days(team_ids, day, last, scoreboard, through):
    """Days of rest before ``day`` for each team.

    ``last`` maps team_id -> date of its last finished game in the training
    data, which runs ``through`` a date. Games after that (today's, when
    predicting tomorrow) come from ``scoreboard(day)``, which lists games of
    any status.
    """
    latest = {t: date.fromisoformat(last[t]) for t in team_ids if t in last}
    d = through + timedelta(days=1)
    while d < day:
        for ev in scoreboard(d):
            if ev['status']['type'].get('name') in ('STATUS_POSTPONED', 'STATUS_CANCELED'):
                continue
            for c in ev['competitions'][0]['competitors']:
                t = c['team']['id']
                if t in team_ids and (t not in latest or latest[t] < d):
                    latest[t] = d
        d += timedelta(days=1)
    return np.array([min((day - latest[t]).days, MAX_REST) if t in latest else MAX_REST
                     for t in team_ids], dtype=float)
