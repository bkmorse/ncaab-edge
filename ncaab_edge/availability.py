"""Player availability (injuries, illness, suspensions, ...).

ESPN's feed has no college injury reports, so absences are measured from box
scores: one of a team's top-3 rotation players logging no minutes was
unavailable. Backtesting (2025-26 + 2026-27) found each missing top-3 player
costs about 1.9 points.

Before a game the absences aren't known, so by default a top-3 player who
missed the team's previous game is assumed still out (true ~2/3 of the time).
Command-line overrides (--out / --back) replace that guess with real news.

Features (home minus away):
  d_top3_out  - number of the team's top-3 players out
  d_value_out - their combined average Game Score (Hollinger) per game
"""
from collections import defaultdict

import pandas as pd

MIN_TEAM_GAMES = 3      # need a few games before anyone counts as a regular
REGULAR_SHARE = 0.6     # played in at least 60% of the team's games...
REGULAR_MINUTES = 15.0  # ...averaging at least this many minutes
MIN_PLAYERS = 5         # fewer listed players = incomplete box score
TOP_N = 3
FEATURES = ['d_top3_out', 'd_value_out']


def game_score(p):
    return (p['pts'] + 0.4 * p['fgm'] - 0.7 * p['fga'] - 0.4 * (p['fta'] - p['ftm'])
            + 0.7 * p['oreb'] + 0.3 * p['dreb'] + p['stl'] + 0.7 * p['ast']
            + 0.7 * p['blk'] - 0.4 * p['pf'] - p['tov'])


class TeamTracker:
    """Running season-to-date player totals for one team."""

    def __init__(self):
        self.games = 0
        self.played = defaultdict(int)
        self.minutes = defaultdict(float)
        self.gs = defaultdict(float)
        self.names = {}
        self.last_lineup = set()

    def top(self):
        """[(player_id, value)] of the top rotation players, best first."""
        if self.games < MIN_TEAM_GAMES:
            return []
        regs = []
        for pid, n in self.played.items():
            if n >= REGULAR_SHARE * self.games and \
               self.minutes[pid] / n >= REGULAR_MINUTES:
                regs.append((pid, self.gs[pid] / n))
        return sorted(regs, key=lambda r: -r[1])[:TOP_N]

    def add_game(self, lineup_rows):
        self.games += 1
        for r in lineup_rows:
            pid = r['player_id']
            self.played[pid] += 1
            self.minutes[pid] += r['min']
            self.gs[pid] += r['gs']
            self.names[pid] = r['player']
        self.last_lineup = {r['player_id'] for r in lineup_rows}

    def report(self):
        """Top players with value, minutes and whether they played last game."""
        return [{'player_id': pid, 'player': self.names[pid], 'value': v,
                 'minutes': self.minutes[pid] / self.played[pid],
                 'played_last': pid in self.last_lineup}
                for pid, v in self.top()]


def _out_stats(top, absent):
    out = [(pid, v) for pid, v in top if pid in absent]
    return len(out), sum(max(v, 0.0) for _, v in out)


def replay(games, players):
    """Walk every season in date order.

    Returns (DataFrame indexed by (game_id, team_id) with top3_out/value_out
    for who actually sat out, {team_id: TeamTracker} for the latest season).
    """
    players = players.copy()
    for c in ['min', 'pts', 'fgm', 'fga', 'ftm', 'fta', 'oreb', 'dreb',
              'stl', 'ast', 'blk', 'pf', 'tov']:
        players[c] = players[c].fillna(0)
    players['gs'] = game_score(players)
    by_game = {k: g.to_dict('records')
               for k, g in players.groupby(['game_id', 'team_id'])}
    out, trackers = [], {}
    for season, sg in games.sort_values(['date', 'game_id']).groupby('season'):
        trackers = defaultdict(TeamTracker)
        for g in sg.itertuples():
            for team in (g.home_id, g.away_id):
                lineup = by_game.get((g.game_id, team), [])
                if len(lineup) < MIN_PLAYERS:
                    out.append((g.game_id, team, 0, 0.0, 0, 0.0))
                    continue
                t = trackers[team]
                top = t.top()
                present = {r['player_id'] for r in lineup}
                absent = {pid for pid, _ in top if pid not in present}
                guessed = {pid for pid, _ in top if pid not in t.last_lineup}
                out.append((g.game_id, team, *_out_stats(top, absent),
                            *_out_stats(top, guessed)))
                t.add_game(lineup)
    df = pd.DataFrame(out, columns=['game_id', 'team_id', 'top3_out', 'value_out',
                                    'top3_out_guess', 'value_out_guess'])
    return df.set_index(['game_id', 'team_id']), dict(trackers)


def game_features(miss, game_ids, home_ids, away_ids, guess=False):
    """Home-minus-away availability features for historical games.

    guess=True uses only what was knowable before tip-off (missed last game).
    """
    cols = ['top3_out_guess', 'value_out_guess'] if guess else ['top3_out', 'value_out']
    h = miss[cols].reindex(list(zip(game_ids, home_ids))).fillna(0).values
    a = miss[cols].reindex(list(zip(game_ids, away_ids))).fillna(0).values
    d = h - a
    return pd.DataFrame({'d_top3_out': d[:, 0], 'd_value_out': d[:, 1]})


def rotation_table(trackers):
    """Snapshot of every team's top players, saved for prediction time."""
    rows = []
    for team, t in trackers.items():
        for rank, r in enumerate(t.report(), 1):
            rows.append({'team_id': team, 'rank': rank, **r})
    return pd.DataFrame(rows)
