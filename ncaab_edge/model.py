"""Train and evaluate the spread model; save it with its error estimate."""

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .paths import MODEL_PATH


def candidates():
    return {
        'ridge': make_pipeline(StandardScaler(),
                               RidgeCV(alphas=np.logspace(-2, 3, 20))),
        # A random forest, tuned for this kind of tabular data.
        'random_forest': RandomForestRegressor(
            n_estimators=300, max_depth=10, min_samples_leaf=5,
            max_features='sqrt', n_jobs=-1, random_state=0),
        'gradient_boosting': HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.04, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=0),
    }


def _augment(X, y, neutral):
    """Neutral-site games have no real home team: add the mirrored game too."""
    flip = X[neutral].copy()
    venue = flip.pop('venue')
    flip = -flip
    flip['venue'] = venue
    return (pd.concat([X, flip[X.columns]], ignore_index=True),
            np.concatenate([y, -y[neutral]]))


def _score(y_true, pred):
    err = pred - y_true
    decided = y_true != 0
    return {
        'mae': float(np.mean(np.abs(err))),
        'rmse': float(np.sqrt(np.mean(err ** 2))),
        'winner_accuracy': float(np.mean(np.sign(pred[decided]) ==
                                         np.sign(y_true[decided]))),
    }


def train(X, y, meta, log=print, augment=True):
    """Pick the best model on a time-ordered holdout, then refit on all data.

    augment: mirror neutral-site games (right for margins; totals features
    are symmetric, so there it adds nothing).
    """
    neutral = meta['neutral'].values.astype(bool) if augment else \
        np.zeros(len(y), dtype=bool)
    dates = meta['date'].values
    cutoff = np.quantile(pd.to_datetime(dates).astype('int64'), 0.8)
    test = pd.to_datetime(dates).astype('int64') >= cutoff
    Xtr, ytr = _augment(X[~test].reset_index(drop=True), y[~test], neutral[~test])

    results = {}
    log('Evaluating on the most recent %d games (trained on %d earlier):'
        % (test.sum(), (~test).sum()))
    for name, model in candidates().items():
        model.fit(Xtr, ytr)
        results[name] = _score(y[test], model.predict(X[test]))
        log('  %-18s MAE %.2f  RMSE %.2f%s' % (
            name, results[name]['mae'], results[name]['rmse'],
            '  picks winner %.1f%%' % (100 * results[name]['winner_accuracy'])
            if augment else ''))
    best = min(results, key=lambda k: results[k]['mae'])
    log('Using %s.' % best)

    model = candidates()[best]
    Xall, yall = _augment(X, y, neutral)
    model.fit(Xall, yall)
    return {'name': best, 'model': model, 'features': list(X.columns),
            'sigma': results[best]['rmse'], 'metrics': results,
            'trained_through': str(max(dates)), 'n_games': len(y)}


EDGE_BUCKETS = [(0, 2), (2, 3), (3, 5), (5, 99)]
SPREAD_BUCKETS = [(0, 10), (10, 20), (20, 99)]
TOTAL_EDGE_BUCKETS = [(0, 2), (2, 4), (4, 6), (6, 99)]
SHRINK = 100  # pseudo-bets pulling small spread x edge cells toward the edge-only rate


def out_of_fold(X, X_pregame, y, meta, augment=True):
    """Ridge predictions for each game from a model that never saw its date
    block (5 blocks), using only pre-game knowable inputs."""
    neutral = meta['neutral'].values.astype(bool) if augment else \
        np.zeros(len(y), dtype=bool)
    d = pd.to_datetime(meta['date']).astype('int64').values
    folds = np.digitize(d, np.quantile(d, [.2, .4, .6, .8]))
    oof = np.zeros(len(y))
    for f in range(5):
        tr = folds != f
        Xt, yt = _augment(X[tr].reset_index(drop=True), y[tr], neutral[tr])
        oof[~tr] = candidates()['ridge'].fit(Xt, yt).predict(X_pregame[~tr])
    return oof


def line_record(oof, y, lines, edge_buckets=EDGE_BUCKETS, size_buckets=SPREAD_BUCKETS):
    """Win rate when betting the model's side of each line, by edge size.

    Works for spreads (home-margin convention) and totals alike: the model
    takes the side its prediction falls on. lines = {'open': array, 'close':
    array}. Returns {'open'|'close': [(lo, hi, win_rate, n)], name +
    '_by_spread': [(size_lo, size_hi, edge_lo, edge_hi, wins, n)]}.
    """
    out = {}
    for name, line in lines.items():
        line = np.asarray(line, dtype=float)
        ok = ~np.isnan(line)
        edge = oof[ok] - line[ok]
        result = np.sign(edge) * (y[ok] - line[ok])  # >0 covered, <0 lost
        rows = []
        for lo, hi in edge_buckets:
            s = (np.abs(edge) >= lo) & (np.abs(edge) < hi) & (result != 0)
            rows.append((lo, hi, float(np.mean(result[s] > 0)) if s.any() else None,
                         int(s.sum())))
        out[name] = rows
        grid = []
        for slo, shi in size_buckets:
            for lo, hi in edge_buckets:
                s = ((np.abs(line[ok]) >= slo) & (np.abs(line[ok]) < shi) &
                     (np.abs(edge) >= lo) & (np.abs(edge) < hi) & (result != 0))
                grid.append((slo, shi, lo, hi, int(np.sum(result[s] > 0)), int(s.sum())))
        out[name + '_by_spread'] = grid
    return out


def log_record(out, log, what='line'):
    log('Backtest vs betting lines (win rate betting the model\'s side of the %s):' % what)
    for o, c in zip(out['open'], out['close']):
        lo, hi = o[0], o[1]
        label = '%d+ pts' % lo if hi == 99 else '%d-%d pts' % (lo, hi)
        opened = '%5.1f%% (%d)' % (100 * o[2], o[3]) if o[3] else '    -    '
        closed = '%5.1f%% (%d)' % (100 * c[2], c[3]) if c[3] else '    -    '
        log('  edge %-8s at opening line %s   at closing line %s' % (label, opened, closed))


def backtest_ats(X, X_pregame, y, meta, open_line, close_line, log=print):
    """Against-the-spread record of the model by edge size (home-margin lines).

    Also returns 'oof' (the out-of-fold margins) for the moneyline backtest.
    """
    oof = out_of_fold(X, X_pregame, y, meta)
    out = line_record(oof, y, {'open': open_line, 'close': close_line})
    log_record(out, log, 'spread')
    out['oof'] = oof
    return out


def backtest_totals(X, y, meta, open_line, close_line, log=print):
    """Over/under record of the totals model by edge size."""
    oof = out_of_fold(X, X, y, meta, augment=False)
    out = line_record(oof, y, {'open': open_line, 'close': close_line},
                      TOTAL_EDGE_BUCKETS, [(0, 999)])
    log_record(out, log, 'total')
    ok = ~np.isnan(np.asarray(close_line, dtype=float))
    out['mae'] = float(np.mean(np.abs(oof[ok] - y[ok])))
    out['market_mae'] = float(np.mean(np.abs(np.asarray(close_line)[ok] - y[ok])))
    log('  Totals miss by %.1f pts on average (closing total: %.1f).'
        % (out['mae'], out['market_mae']))
    return out


def by_kind(oof, y, kinds, open_line, close_line, log=print, names=None):
    """Accuracy and 3+ point record per game type (regular season, conference
    tournament, NCAA tournament...). Returns {kind: {'n', 'mae', 'line_mae',
    'close': (rate, n), 'open': (rate, n), 'sd'}}."""
    kinds = np.asarray(kinds)
    out = {}
    log('Backtest by game type (3+ point edges; average miss vs the closing line):')
    for kind in dict.fromkeys(kinds):
        s = kinds == kind
        rec = {'n': int(s.sum()), 'mae': float(np.mean(np.abs(oof[s] - y[s]))),
               'sd': float(np.std(y[s] - oof[s]))}
        for name, line in (('close', close_line), ('open', open_line)):
            line = np.asarray(line, dtype=float)
            ok = s & np.isfinite(line)
            edge = oof[ok] - line[ok]
            result = np.sign(edge) * (y[ok] - line[ok])
            bet = (np.abs(edge) >= 3) & (result != 0)
            rec[name] = (float(np.mean(result[bet] > 0)) if bet.any() else None, int(bet.sum()))
            if name == 'close':
                rec['line_mae'] = float(np.mean(np.abs(line[ok] - y[ok]))) if ok.any() else None
        out[kind] = rec
        c, o = rec['close'], rec['open']
        log('  %-30s %6d games  miss %.2f (line %s)  close %s  open %s' % (
            (names or {}).get(kind, kind), rec['n'], rec['mae'],
            '%.2f' % rec['line_mae'] if rec['line_mae'] is not None else '-',
            '%.1f%% (%d)' % (100 * c[0], c[1]) if c[1] else '-',
            '%.1f%% (%d)' % (100 * o[0], o[1]) if o[1] else '-'))
    return out


# --------------------------------------------------------------------------
# Moneylines
# --------------------------------------------------------------------------
ML_MAX_PRICE = 400       # ignore prices beyond -400/+400: little value, noisy
ML_EV_BUCKETS = [(0, 0.03), (0.03, 0.06), (0.06, 0.10), (0.10, 9)]
# Picks are judged by the pooled return of every backtest bet at or above this
# estimated EV. The return of each narrow EV range flips sign with tiny model
# changes (a blend weight of 0.25 vs 0.30), so it's shown but not used.
ML_POOL_EV = 0.03


def implied(price):
    """Win probability implied by American odds (-150 -> 0.6, +150 -> 0.4)."""
    price = np.asarray(price, dtype=float)
    neg = -price / np.where(price < 0, 100 - price, 1.0)
    pos = 100 / np.where(price < 0, 1.0, price + 100)
    return np.where(price < 0, neg, pos)


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def blend(model_p, market_p, k):
    """Win probability between the market's (k=0) and the model's (k=1)."""
    z = _logit(market_p) + k * (_logit(model_p) - _logit(market_p))
    return 1 / (1 + np.exp(-z))


def no_vig(home_price, away_price):
    """Market home win probability with the bookmaker's margin removed."""
    ih, ia = implied(home_price), implied(away_price)
    return ih / (ih + ia)


def backtest_moneyline(oof, sigma, y, ml_home, ml_away, log=print):
    """Fit how much to trust the model over the market, then test betting it.

    The model's win probability (normal around its margin) is blended with
    the no-vig market probability: k = 0 trusts the market only, 1 the model
    only. k is chosen by log loss, then every game is bet on the side with
    positive expected value at the closing price. Returns {'k', 'buckets':
    [(ev_lo, ev_hi, roi, n)], 'pooled': (ML_POOL_EV, roi, n), 'n'}.
    """
    from scipy.stats import norm
    mh, ma = np.asarray(ml_home, dtype=float), np.asarray(ml_away, dtype=float)
    ok = (np.isfinite(mh) & np.isfinite(ma) & (np.abs(mh) <= 5000) &
          (np.abs(ma) <= 5000) & (y != 0))
    if ok.sum() < 200:
        log('Moneyline backtest: not enough historical moneylines.')
        return None
    p_model = norm.cdf(oof[ok] / sigma)
    p_mkt = no_vig(mh[ok], ma[ok])
    won = (y[ok] > 0).astype(float)
    ks = np.linspace(0, 1.2, 25)
    loss = [-np.mean(won * np.log(blend(p_model, p_mkt, k)) +
                     (1 - won) * np.log(1 - blend(p_model, p_mkt, k))) for k in ks]
    k = float(ks[int(np.argmin(loss))])
    p = blend(p_model, p_mkt, k)
    rows = []
    for side_p, price, side_won in ((p, mh[ok], won), (1 - p, ma[ok], 1 - won)):
        profit = np.where(price < 0, 100 / -price, price / 100)
        ev = side_p * profit - (1 - side_p)
        bet = (ev > 0) & (np.abs(price) <= ML_MAX_PRICE)
        rows.append((ev[bet], np.where(side_won[bet] == 1, profit[bet], -1.0)))
    ev = np.concatenate([r[0] for r in rows])
    pnl = np.concatenate([r[1] for r in rows])
    buckets = []
    for lo, hi in ML_EV_BUCKETS:
        s = (ev >= lo) & (ev < hi)
        buckets.append((lo, hi, float(pnl[s].mean()) if s.any() else None, int(s.sum())))
    log('Moneyline backtest (%d games, closing prices): trust in model vs market '
        'k = %.2f' % (ok.sum(), k))
    for lo, hi, roi, n in buckets:
        label = '%d%%+' % (100 * lo) if hi > 1 else '%d-%d%%' % (100 * lo, 100 * hi)
        log('  est. EV %-7s return per bet %s (%d bets)' % (
            label, '%+.1f%%' % (100 * roi) if n else '   -  ', n))
    s = ev >= ML_POOL_EV
    pooled = (ML_POOL_EV, float(pnl[s].mean()) if s.any() else None, int(s.sum()))
    log('  est. EV %d%%+ pooled (used for picks): return per bet %s (%d bets)' % (
        100 * ML_POOL_EV, '%+.1f%%' % (100 * pooled[1]) if pooled[2] else '-', pooled[2]))
    return {'k': k, 'buckets': buckets, 'pooled': pooled, 'n': int(ok.sum())}


def ml_bucket(bundle_ml, ev):
    """(backtest return per bet, bets) to judge a moneyline bet with this
    estimated EV: the pooled record of all bets at ML_POOL_EV or more, else
    (below it, or for models saved before pooling) its EV range."""
    pooled = (bundle_ml or {}).get('pooled')
    if pooled and ev >= pooled[0]:
        return pooled[1], pooled[2]
    for lo, hi, roi, n in (bundle_ml or {}).get('buckets', []):
        if lo <= ev < hi:
            return roi, n
    return None, 0


def cover_rate(bundle, edge, spread, which='close'):
    """Backtest cover rate for this edge AND spread size, shrunk toward the
    edge-only rate when the cell has few bets. Returns (rate, n_bets)."""
    base, _ = ats_rate(bundle, edge, which)
    if base is None:
        return None, 0
    for slo, shi, lo, hi, wins, n in bundle.get('ats', {}).get(which + '_by_spread', []):
        if slo <= abs(spread) < shi and lo <= abs(edge) < hi:
            return (wins + SHRINK * base) / (n + SHRINK), n
    return base, 0


def ats_rate(bundle, edge, which):
    for lo, hi, rate, n in bundle.get('ats', {}).get(which, []):
        if lo <= abs(edge) < hi:
            return rate, n
    return None, 0


def load():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
