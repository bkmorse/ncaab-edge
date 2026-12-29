import pandas as pd

from ncaab_edge import availability


def make(games_n=6, star_misses=(5,)):
    """Team T: 7 players; the star (p0) sits out game index 5. Opponent O always full."""
    games, players = [], []
    for g in range(games_n):
        gid = 'g%d' % g
        games.append({'game_id': gid, 'date': '2026-01-%02d' % (g + 1), 'season': 2027,
                      'home_id': 'T', 'away_id': 'O'})
        for team in ('T', 'O'):
            for p in range(7):
                if team == 'T' and p == 0 and g in star_misses:
                    continue
                players.append({'game_id': gid, 'team_id': team, 'player_id': '%s%d' % (team, p),
                                'player': '%s player %d' % (team, p), 'min': 30 - p * 2,
                                'pts': 25 - p * 3 if p < 6 else 0, 'fgm': 8, 'fga': 15, 'ftm': 3,
                                'fta': 4, 'oreb': 1, 'dreb': 4, 'stl': 1, 'ast': 3, 'blk': 0,
                                'pf': 2, 'tov': 2})
    return pd.DataFrame(games), pd.DataFrame(players)


def test_star_absence_is_detected_and_guessed_next_game():
    games, players = make(games_n=7, star_misses=(5, 6))
    miss, trackers = availability.replay(games, players)
    assert miss.loc[('g4', 'T'), 'top3_out'] == 0
    assert miss.loc[('g5', 'T'), 'top3_out'] == 1            # actually sat
    assert miss.loc[('g5', 'T'), 'top3_out_guess'] == 0      # played the game before
    assert miss.loc[('g6', 'T'), 'top3_out_guess'] == 1      # missed last game -> assumed out
    assert miss.loc[('g5', 'O'), 'top3_out'] == 0
    top = [r['player'] for r in trackers['T'].report()]
    assert top[0] == 'T player 0'                            # still the team's best player


def test_incomplete_box_score_counts_as_no_absences():
    games, players = make(games_n=6)
    players = players[~((players.game_id == 'g5') & (players.team_id == 'T') &
                        (players.player_id != 'T1'))]       # only 1 player listed
    miss, _ = availability.replay(games, players)
    assert miss.loc[('g5', 'T'), 'top3_out'] == 0
