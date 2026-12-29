"""Train and evaluate the spread model; save it with its error estimate."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL_PATH = Path(__file__).resolve().parent.parent / 'data' / 'model.joblib'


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


def train(X, y, meta, log=print):
    """Pick the best model on a time-ordered holdout, then refit on all data."""
    neutral = meta['neutral'].values.astype(bool)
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
        log('  %-18s MAE %.2f  RMSE %.2f  picks winner %.1f%%' % (
            name, results[name]['mae'], results[name]['rmse'],
            100 * results[name]['winner_accuracy']))
    best = min(results, key=lambda k: results[k]['mae'])
    log('Using %s.' % best)

    model = candidates()[best]
    Xall, yall = _augment(X, y, neutral)
    model.fit(Xall, yall)
    bundle = {'name': best, 'model': model, 'features': list(X.columns),
              'sigma': results[best]['rmse'], 'metrics': results,
              'trained_through': str(max(dates)), 'n_games': len(y)}
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    return bundle


EDGE_BUCKETS = [(0, 2), (2, 3), (3, 5), (5, 99)]
SPREAD_BUCKETS = [(0, 10), (10, 20), (20, 99)]
SHRINK = 100  # pseudo-bets pulling small spread x edge cells toward the edge-only rate


def backtest_ats(X, X_pregame, y, meta, open_line, close_line, log=print):
    """Against-the-spread record of the model by edge size.

    Out-of-fold predictions (5 date blocks), using only pre-game knowable
    absences, versus opening and closing lines (home-margin convention).
    Returns {'open'|'close': [(lo, hi, win_rate, n), ...]}.
    """
    neutral = meta['neutral'].values.astype(bool)
    d = pd.to_datetime(meta['date']).astype('int64').values
    folds = np.digitize(d, np.quantile(d, [.2, .4, .6, .8]))
    oof = np.zeros(len(y))
    for f in range(5):
        tr = folds != f
        Xt, yt = _augment(X[tr].reset_index(drop=True), y[tr], neutral[tr])
        oof[~tr] = candidates()['ridge'].fit(Xt, yt).predict(X_pregame[~tr])
    out = {}
    for name, line in (('open', open_line), ('close', close_line)):
        ok = ~np.isnan(line)
        edge = oof[ok] - line[ok]
        result = np.sign(edge) * (y[ok] - line[ok])  # >0 covered, <0 lost
        rows = []
        for lo, hi in EDGE_BUCKETS:
            s = (np.abs(edge) >= lo) & (np.abs(edge) < hi) & (result != 0)
            rows.append((lo, hi, float(np.mean(result[s] > 0)) if s.any() else None,
                         int(s.sum())))
        out[name] = rows
        grid = []  # (spread_lo, spread_hi, edge_lo, edge_hi, wins, n)
        for slo, shi in SPREAD_BUCKETS:
            for lo, hi in EDGE_BUCKETS:
                s = ((np.abs(line[ok]) >= slo) & (np.abs(line[ok]) < shi) &
                     (np.abs(edge) >= lo) & (np.abs(edge) < hi) & (result != 0))
                grid.append((slo, shi, lo, hi, int(np.sum(result[s] > 0)), int(s.sum())))
        out[name + '_by_spread'] = grid
    log('Backtest vs betting lines (win rate when betting the model\'s side):')
    for lo, hi, _, _ in [(r[0], r[1], 0, 0) for r in out['open']]:
        o = next(r for r in out['open'] if r[0] == lo)
        c = next(r for r in out['close'] if r[0] == lo)
        label = '%d+ pts' % lo if hi == 99 else '%d-%d pts' % (lo, hi)
        log('  edge %-8s at opening line %5.1f%% (%d)   at closing line %5.1f%% (%d)'
            % (label, 100 * (o[2] or 0), o[3], 100 * (c[2] or 0), c[3]))
    return out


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
