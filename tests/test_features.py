import numpy as np
import pandas as pd

from ncaab_edge import features
from ncaab_edge.data import BOX_STATS


def synthetic_season(strength, hca=3.0, rounds=3):
    """Round-robin games where margin = strength[home] - strength[away] + hca."""
    teams = list(strength)
    rows, day, gid = [], pd.Timestamp('2025-11-05'), 0
    for _ in range(rounds):
        for i, h in enumerate(teams):
            for a in teams[i + 1:] + teams[:i]:
                margin = strength[h] - strength[a] + hca
                row = {'game_id': str(gid), 'date': day.date().isoformat(), 'season': 2026,
                       'postseason': False, 'neutral': False, 'home_id': h, 'away_id': a,
                       'home_pts': 70 + margin / 2, 'away_pts': 70 - margin / 2}
                for side in ('home', 'away'):
                    for s in BOX_STATS:
                        row['%s_%s' % (side, s)] = {'fga': 60, 'fgm': 26, 'tpa': 20, 'tpm': 7,
                                                    'fta': 20, 'ftm': 14, 'oreb': 9, 'dreb': 24,
                                                    'tov': 12}.get(s, 10)
                rows.append(row)
                gid += 1
                day += pd.Timedelta(days=1)
    return pd.DataFrame(rows)


def test_possessions_formula():
    assert features.possessions(60, 10, 12, 20) == 60 - 10 + 12 + 0.475 * 20


def test_ratings_recover_team_strength_and_ordering():
    strength = {'A': 10.0, 'B': 4.0, 'C': 0.0, 'D': -6.0, 'E': -8.0}
    games = synthetic_season(strength)
    prof = features.snapshot(features._team_game_rows(games))
    srs = prof['srs']
    assert list(srs.sort_values(ascending=False).index) == ['A', 'B', 'C', 'D', 'E']
    # differences close to the truth (ridge shrinks slightly toward 0)
    assert abs((srs['A'] - srs['E']) - 18.0) < 1.5


def test_training_set_uses_only_earlier_games():
    games = synthetic_season({'A': 5.0, 'B': 0.0, 'C': -5.0, 'D': 1.0}, rounds=4)
    X, y, meta = features.training_set(games)
    assert len(X) > 0
    # each training game's date must be later than the games its features were built from:
    # the first eligible game can't appear before both teams have MIN_GAMES prior games
    first = meta['date'].min()
    before = games[games['date'] < first]
    counts = pd.concat([before['home_id'], before['away_id']]).value_counts()
    g = games[games['game_id'] == meta.iloc[0]['game_id']].iloc[0]
    assert counts[g['home_id']] >= features.MIN_GAMES and counts[g['away_id']] >= features.MIN_GAMES
    assert np.isfinite(X.values).all()
