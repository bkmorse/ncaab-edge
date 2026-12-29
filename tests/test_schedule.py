from datetime import date

import pandas as pd

from ncaab_edge import schedule


def _games():
    return pd.DataFrame({
        'game_id': ['1', '2', '3', '4'],
        'date': ['2026-11-10', '2026-11-11', '2026-11-20', '2027-11-05'],
        'season': [2027, 2027, 2027, 2028],
        'home_id': ['A', 'A', 'B', 'A'], 'away_id': ['B', 'C', 'A', 'B']})


def test_rest_table_caps_and_resets_each_season():
    rest = schedule.rest_table(_games())
    assert rest[('1', 'A')] == schedule.MAX_REST          # first game of the season
    assert rest[('2', 'A')] == 1                          # back-to-back
    assert rest[('3', 'A')] == schedule.MAX_REST          # 9 days, capped
    assert rest[('4', 'A')] == schedule.MAX_REST          # new season


def test_features_are_home_minus_away():
    f = schedule.features([1, 3], [7, 1])
    assert list(f['d_rest']) == [-6, 2] and list(f['d_b2b']) == [1, -1]


def test_rest_days_counts_games_after_the_training_data():
    def ev(team, status='STATUS_SCHEDULED'):
        return {'status': {'type': {'name': status}},
                'competitions': [{'competitors': [{'team': {'id': team}}]}]}
    boards = {date(2026, 12, 29): [ev('A'), ev('B', 'STATUS_POSTPONED')]}
    rest = schedule.rest_days(['A', 'B', 'C'], date(2026, 12, 30),
                              {'A': '2026-12-20', 'B': '2026-12-27'},
                              lambda d: boards.get(d, []), through=date(2026, 12, 28))
    # A plays today (so tomorrow is a back-to-back); B's game today was postponed;
    # C has no games this season
    assert list(rest) == [1, 3, schedule.MAX_REST]


def test_last_games_uses_latest_season_only():
    last = schedule.last_games(_games()).set_index('team_id')['last_date']
    assert last['A'] == '2027-11-05' and 'C' not in last
