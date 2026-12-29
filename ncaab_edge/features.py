"""Season-to-date team profiles.

For every game, each team is described only by games played *before* that
date, so the model learns from information that was actually available.
"""
import numpy as np
import pandas as pd

from .data import BOX_STATS

SUMS = ['games', 'wins', 'pts', 'opp_pts', 'poss', 'opp_poss'] + BOX_STATS + \
       ['opp_' + s for s in BOX_STATS]
MIN_GAMES = 4
RIDGE = 2.0  # shrinks ratings of teams with few games toward average
MARGIN_CAP = None   # cap per-game margins in the rating fit (blowout control)
HALF_LIFE = None    # days; weight recent games more in the rating fit


def possessions(fga, oreb, tov, fta):
    return fga - oreb + tov + 0.475 * fta


def _team_game_rows(games):
    """Two rows per game: one from each team's point of view."""
    out = []
    for side, opp in (('home', 'away'), ('away', 'home')):
        df = pd.DataFrame({
            'date': games['date'], 'season': games['season'],
            'team': games[side + '_id'], 'opp': games[opp + '_id'],
            # 1 = home, 0 = away, 0.5 = neutral site
            'loc': np.where(games['neutral'], 0.5, 1.0 if side == 'home' else 0.0),
            'pts': games[side + '_pts'], 'opp_pts': games[opp + '_pts'],
        })
        for s in BOX_STATS:
            df[s] = games['%s_%s' % (side, s)]
            df['opp_' + s] = games['%s_%s' % (opp, s)]
        out.append(df)
    rows = pd.concat(out, ignore_index=True)
    rows['games'] = 1
    rows['wins'] = (rows['pts'] > rows['opp_pts']).astype(int)
    rows['poss'] = possessions(rows['fga'], rows['oreb'], rows['tov'], rows['fta'])
    rows['opp_poss'] = possessions(rows['opp_fga'], rows['opp_oreb'],
                                   rows['opp_tov'], rows['opp_fta'])
    return rows


def _solve_ratings(rows, teams, asof=None):
    """Opponent- and venue-adjusted ratings via ridge least squares.

    margin  = srs[t] - srs[o] + hca * venue
    off_eff = mu + off[t] - def[o] + h2 * venue   (points per 100 possessions)
    """
    idx = {t: i for i, t in enumerate(teams)}
    n, m = len(teams), len(rows)
    ti = rows['team'].map(idx).values
    oi = rows['opp'].map(idx).values
    venue = (rows['loc'].values - 0.5) * 2  # +1 home, -1 away, 0 neutral

    A = np.zeros((m, n + 1))
    A[np.arange(m), ti] += 1
    A[np.arange(m), oi] -= 1
    A[:, n] = venue
    margin = (rows['pts'] - rows['opp_pts']).values
    if MARGIN_CAP:
        margin = np.clip(margin, -MARGIN_CAP, MARGIN_CAP)
    w = None
    if HALF_LIFE and asof is not None:
        age = (pd.Timestamp(asof) - pd.to_datetime(rows['date'])).dt.days.values
        w = 0.5 ** (age / HALF_LIFE)
    srs = _ridge(A, margin, n, w=w)

    B = np.zeros((m, 2 * n + 2))
    B[np.arange(m), ti] = 1            # offense of team
    B[np.arange(m), n + oi] = -1       # defense of opponent
    B[:, 2 * n] = venue
    B[:, 2 * n + 1] = 1                # intercept (league average)
    eff = (100 * rows['pts'] / rows['poss']).values
    sol = _ridge(B, eff, 2 * n, intercept_cols=2, w=w)
    off, dfn = sol[:n], sol[n:2 * n]
    return {t: (srs[i], off[i], dfn[i]) for t, i in idx.items()}


def _ridge(A, y, n_penalized, intercept_cols=1, w=None):
    penalty = np.r_[np.full(n_penalized, RIDGE), np.full(intercept_cols, 1e-3)]
    Aw = A if w is None else A * w[:, None]
    lhs = Aw.T @ A + np.diag(penalty)
    return np.linalg.solve(lhs, Aw.T @ y)


def _profiles(sums, ratings):
    """Turn cumulative sums into per-team rate stats."""
    s = sums
    g = s['games']
    p = pd.DataFrame(index=s.index)
    p['games'] = g
    p['win_pct'] = s['wins'] / g
    p['ppg'] = s['pts'] / g
    p['opp_ppg'] = s['opp_pts'] / g
    p['mov'] = p['ppg'] - p['opp_ppg']
    p['pace'] = (s['poss'] + s['opp_poss']) / 2 / g
    p['ortg'] = 100 * s['pts'] / s['poss']
    p['drtg'] = 100 * s['opp_pts'] / s['opp_poss']
    p['net_rtg'] = p['ortg'] - p['drtg']
    p['efg'] = (s['fgm'] + 0.5 * s['tpm']) / s['fga']
    p['opp_efg'] = (s['opp_fgm'] + 0.5 * s['opp_tpm']) / s['opp_fga']
    p['ts'] = s['pts'] / (2 * (s['fga'] + 0.475 * s['fta']))
    p['fg_pct'] = s['fgm'] / s['fga']
    p['tp_pct'] = s['tpm'] / s['tpa'].clip(lower=1)
    p['ft_pct'] = s['ftm'] / s['fta'].clip(lower=1)
    p['tp_rate'] = s['tpa'] / s['fga']
    p['ft_rate'] = s['fta'] / s['fga']
    p['opp_ft_rate'] = s['opp_fta'] / s['opp_fga']
    p['tov_pct'] = s['tov'] / s['poss']
    p['opp_tov_pct'] = s['opp_tov'] / s['opp_poss']
    p['orb_pct'] = s['oreb'] / (s['oreb'] + s['opp_dreb'])
    p['drb_pct'] = s['dreb'] / (s['dreb'] + s['opp_oreb'])
    p['ast_rate'] = s['ast'] / s['fgm']
    p['stl_pct'] = s['stl'] / s['opp_poss']
    p['blk_pct'] = s['blk'] / (s['opp_fga'] - s['opp_tpa']).clip(lower=1)
    p['pf_pg'] = s['pf'] / g
    r = pd.DataFrame.from_dict(ratings, orient='index',
                               columns=['srs', 'adj_off', 'adj_def'])
    p = p.join(r)
    p['adj_net'] = p['adj_off'] - p['adj_def']
    return p


def _sos(rows, profiles):
    srs = profiles['srs']
    return rows.assign(o=rows['opp'].map(srs)).groupby('team')['o'].mean()


def snapshot(rows, asof=None):
    """Profiles of every team from the given team-game rows."""
    sums = rows.groupby('team')[SUMS].sum()
    teams = list(sums.index)
    prof = _profiles(sums, _solve_ratings(rows, teams, asof))
    prof['sos'] = _sos(rows, prof)
    return prof


def season_profiles(games):
    """{(season, date): profiles DataFrame of games strictly before date}."""
    rows = _team_game_rows(games)
    out = {}
    for season, srows in rows.groupby('season'):
        for day in sorted(srows['date'].unique()):
            before = srows[srows['date'] < day]
            if len(before):
                out[(season, day)] = snapshot(before, asof=day)
    return out, rows


def matchup_features(home, away, neutral):
    """Feature vector(s): home-minus-away stat differences plus venue.

    ``home`` and ``away`` are DataFrames of team profiles aligned row-wise.
    """
    diff = home.reset_index(drop=True) - away.reset_index(drop=True)
    diff = diff.drop(columns=['games'])
    diff.columns = ['d_' + c for c in diff.columns]
    diff['venue'] = np.where(np.asarray(neutral, dtype=bool), 0.0, 1.0)
    return diff


def total_features(home, away, neutral, league_ortg):
    """Feature vector(s) for the combined score (over/under).

    Unlike the spread features these are symmetric: swapping home and away
    changes nothing except the venue flag. ``league_ortg`` is the average
    points per 100 possessions at the time (it drifts during a season).
    """
    h, a = home.reset_index(drop=True), away.reset_index(drop=True)
    poss = (h['pace'] + a['pace']) / 2
    eff = 2 * league_ortg + h['adj_off'] + a['adj_off'] - h['adj_def'] - a['adj_def']
    X = pd.DataFrame({
        'exp_total': poss * eff / 100,
        'poss': poss,
        'off_sum': h['adj_off'] + a['adj_off'],
        'def_sum': h['adj_def'] + a['adj_def'],
        'ppg_sum': h['ppg'] + a['ppg'] + h['opp_ppg'] + a['opp_ppg'],
        'tp_rate_sum': h['tp_rate'] + a['tp_rate'],
        'ft_rate_sum': h['ft_rate'] + a['ft_rate'] + h['opp_ft_rate'] + a['opp_ft_rate'],
        'tov_sum': h['tov_pct'] + a['tov_pct'] + h['opp_tov_pct'] + a['opp_tov_pct'],
        'orb_sum': h['orb_pct'] + a['orb_pct'],
        'league_ortg': np.full(len(h), float(league_ortg)),
    })
    X['venue'] = np.where(np.asarray(neutral, dtype=bool), 0.0, 1.0)
    return X


def league_ortg(prof):
    """Average offensive rating across teams, weighted by games played."""
    return float(np.average(prof['ortg'], weights=prof['games']))


def training_set(games, with_totals=False):
    """Features and margins for all games where both teams have history.

    With ``with_totals`` also returns total-points features (the target is
    home_pts + away_pts, kept in meta['total']).
    """
    profiles, _ = season_profiles(games)
    X, Xt, y, meta = [], [], [], []
    for (season, day), prof in profiles.items():
        g = games[(games['season'] == season) & (games['date'] == day)]
        g = g[g['home_id'].isin(prof.index) & g['away_id'].isin(prof.index)]
        if g.empty:
            continue
        h, a = prof.loc[g['home_id']], prof.loc[g['away_id']]
        ok = ((h['games'].values >= MIN_GAMES) & (a['games'].values >= MIN_GAMES))
        if not ok.any():
            continue
        g, h, a = g[ok], h[ok], a[ok]
        X.append(matchup_features(h, a, g['neutral'].values))
        if with_totals:
            Xt.append(total_features(h, a, g['neutral'].values, league_ortg(prof)))
        y.append((g['home_pts'] - g['away_pts']).values)
        meta.append(g[['game_id', 'date', 'season', 'neutral']].assign(
            total=(g['home_pts'] + g['away_pts']).values))
    out = (pd.concat(X, ignore_index=True), np.concatenate(y),
           pd.concat(meta, ignore_index=True))
    if with_totals:
        out += (pd.concat(Xt, ignore_index=True),)
    return out
