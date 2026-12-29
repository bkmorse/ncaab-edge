import numpy as np
import pandas as pd
import pytest

from ncaab_edge import model


def test_augment_mirrors_only_neutral_games():
    X = pd.DataFrame({'d_srs': [5.0, -2.0], 'venue': [1.0, 0.0]})
    y = np.array([7.0, -3.0])
    Xa, ya = model._augment(X, y, np.array([False, True]))
    assert len(Xa) == 3
    assert Xa.iloc[2]['d_srs'] == 2.0 and Xa.iloc[2]['venue'] == 0.0   # flipped, still neutral
    assert list(ya) == [7.0, -3.0, 3.0]


def test_cover_rate_shrinks_small_cells_toward_edge_rate():
    bundle = {'ats': {
        'close': [(0, 2, 0.5, 1000), (2, 3, 0.52, 1000), (3, 5, 0.56, 1000), (5, 99, 0.6, 1000)],
        'close_by_spread': [(20, 99, 3, 5, 0, 10)],   # 0 wins in 10 bets: tiny, noisy cell
    }}
    rate, n = model.cover_rate(bundle, 4.0, 25.0)
    assert n == 10
    assert rate == pytest.approx((0 + model.SHRINK * 0.56) / (10 + model.SHRINK))
    assert 0.5 < rate < 0.56          # pulled down, but not to 0%


def test_backtest_ats_counts_covers_correctly():
    # Model always says home by 10; the line says home by 4 -> edge 6 on the home side.
    n = 40
    rng = np.random.default_rng(0)
    X = pd.DataFrame({'d_srs': rng.normal(size=n), 'venue': 1.0})
    meta = pd.DataFrame({'neutral': False, 'date': pd.date_range('2026-01-01', periods=n).astype(str)})
    y = np.where(np.arange(n) % 4 == 0, 0.0, 8.0)       # 3 in 4 home wins by 8 (> 4: covers)

    class Const:
        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.full(len(X), 10.0)

    orig = model.candidates
    model.candidates = lambda: {'ridge': Const()}
    try:
        line = np.full(n, 4.0)
        out = model.backtest_ats(X, X, y, meta, line, line, log=lambda *a: None)
    finally:
        model.candidates = orig
    lo, hi, rate, count = out['close'][3]          # the 5+ pt edge bucket
    assert (lo, count) == (5, n) and rate == pytest.approx(0.75)
