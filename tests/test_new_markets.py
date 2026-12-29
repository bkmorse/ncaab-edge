import numpy as np
import pandas as pd
import pytest

from ncaab_edge import features, market, model


def profiles(**over):
    base = dict(pace=68.0, adj_off=5.0, adj_def=2.0, ppg=75.0, opp_ppg=70.0, tp_rate=0.38,
                ft_rate=0.3, opp_ft_rate=0.3, tov_pct=0.17, opp_tov_pct=0.17, orb_pct=0.3)
    base.update(over)
    return pd.DataFrame([base])


def test_total_features_are_symmetric_except_venue():
    h, a = profiles(pace=72, adj_off=8), profiles(pace=64, adj_def=6)
    x1 = features.total_features(h, a, [False], 105.0)
    x2 = features.total_features(a, h, [False], 105.0)
    pd.testing.assert_frame_equal(x1, x2)
    # 68 possessions at (2*105 + 8 + 5 - 2 - 6) per 100 = 145.4
    assert x1['exp_total'][0] == pytest.approx(68 * 215 / 100)


TOTAL_BUNDLE = {'ats': {'close': [(0, 2, 0.5, 900), (2, 4, 0.52, 900), (4, 6, 0.55, 900),
                                  (6, 99, 0.58, 900)],
                        'close_by_spread': [(0, 999, 4, 6, 495, 900)]}}


def test_best_total_takes_the_models_side_and_best_number():
    lines_ = [('DraftKings', 140.5, -110, -110), ('FanDuel', 139.5, -110, -110)]
    b = market.best_total(TOTAL_BUNDLE, 145.0, lines_)   # same price: the better number
    assert b['side'] == 'over' and b['book'] == 'FanDuel' and b['line'] == 139.5
    assert b['edge'] == pytest.approx(5.5) and b['ev'] > 0
    lines_[1] = ('FanDuel', 139.5, -120, -100)           # same edge bucket, worse price
    assert market.best_total(TOTAL_BUNDLE, 145.0, lines_)['book'] == 'DraftKings'
    b = market.best_total(TOTAL_BUNDLE, 134.0, lines_)
    assert b['side'] == 'under' and b['book'] == 'DraftKings'


def test_espn_scoreboard_total_and_moneyline_parsing():
    comp = {'odds': [{'overUnder': 138.5, 'total': {
        'over': {'close': {'line': 'o138.5', 'odds': '-114'}, 'open': {'line': 'o141'}},
        'under': {'close': {'line': 'u138.5', 'odds': '-106'}}},
        'moneyline': {'home': {'close': {'odds': '+150'}}, 'away': {'close': {'odds': '-180'}}}}]}
    assert market.dk_total(comp) == (138.5, -114.0, -106.0, 141.0)
    assert market.dk_moneyline(comp) == (150.0, -180.0)
    assert market.dk_total({'odds': []}) is None and market.dk_moneyline({}) is None


def test_moneyline_trusts_market_when_k_is_zero():
    lines_ = [('DraftKings', 150, -180)]
    no_trust = market.best_moneyline({'k': 0.0, 'buckets': []}, 0.60, lines_)
    assert no_trust['ev'] < 0                 # market price with vig: never positive
    trust = market.best_moneyline({'k': 1.0, 'buckets': [(0.03, 0.06, 0.04, 500),
                                                          (0.06, 0.1, 0.05, 200),
                                                          (0.1, 9, 0.06, 100)]}, 0.60, lines_)
    assert trust['side'] == 'home' and trust['ev'] == pytest.approx(0.6 * 1.5 - 0.4)
    assert trust['hist_roi'] == 0.06


def test_moneyline_skips_extreme_prices():
    assert market.best_moneyline({'k': 1.0, 'buckets': []}, 0.99, [('DK', -2000, 1200)]) is None


def test_blend_and_no_vig():
    assert model.no_vig(-110, -110) == pytest.approx(0.5)
    assert model.blend(0.7, 0.5, 0) == pytest.approx(0.5)
    assert model.blend(0.7, 0.5, 1) == pytest.approx(0.7)
    assert 0.5 < model.blend(0.7, 0.5, 0.5) < 0.7


def test_moneyline_backtest_learns_how_much_to_trust_the_model():
    rng = np.random.default_rng(1)
    n = 6000
    truth = rng.normal(0, 10, n)                     # true expected home margin
    y = np.round(truth + rng.normal(0, 11, n))
    y[y == 0] = 1
    # market sees truth plus noise; prices with ~4.5% vig
    p_mkt = 1 / (1 + np.exp(-(truth + rng.normal(0, 4, n)) / 6.5))

    def price(p):
        p = np.clip(p * 1.0225, 0.01, 0.99)
        return np.where(p >= 0.5, -100 * p / (1 - p), 100 * (1 - p) / p)
    mh, ma = price(p_mkt), price(1 - p_mkt)
    informed = model.backtest_moneyline(truth, 11.0, y, mh, ma, log=lambda *a: None)
    noise = model.backtest_moneyline(rng.normal(0, 10, n), 11.0, y, mh, ma,
                                     log=lambda *a: None)
    assert informed['k'] > 0.5          # the model knows the truth: trust it
    assert noise['k'] <= 0.1            # the model is noise: trust the market


@pytest.mark.parametrize('p, price, full', [(0.55, -110, (0.9091 * 0.55 - 0.45) / 0.9091),
                                            (0.5, -110, 0.0), (0.4, 200, (2 * 0.4 - 0.6) / 2)])
def test_kelly_fraction(p, price, full):
    assert market.kelly_fraction(p, price) == pytest.approx(full, abs=1e-4)


def test_stake_uses_fractional_kelly_with_cap():
    st = {'bankroll': 1000.0, 'kelly': 0.25, 'max_pct': 0.03}
    stake, frac = market.stake_for(0.56, -110, st)
    assert frac == pytest.approx(0.25 * market.kelly_fraction(0.56, -110))
    assert stake == round(1000 * frac)
    stake, frac = market.stake_for(0.75, -110, st)
    assert frac == 0.03 and stake == 30
    assert market.stake_for(0.56, -110, dict(st, bankroll=None))[0] is None


def test_implied_probability():
    assert model.implied(-150) == pytest.approx(0.6)
    assert model.implied(150) == pytest.approx(0.4)
    assert model.implied(-100) == pytest.approx(0.5)


def test_moneyline_needs_enough_backtest_history():
    from ncaab_edge import slate
    g = {'ml': {'ev': 0.08, 'hist_roi': 0.15, 'hist_n': 128}}
    assert not slate.qualifies(g, 'ml')
    g['ml']['hist_n'] = 357
    assert slate.qualifies(g, 'ml')


def test_price_alone_cannot_make_a_spread_or_total_pick():
    from ncaab_edge import slate
    g = {'total_pick': {'ev': 0.037, 'edge': 4.4, 'rate': 0.506}}   # +105, coin flip
    assert not slate.qualifies(g, 'total')
    g['total_pick']['rate'] = 0.55
    assert slate.qualifies(g, 'total')
    g = {'spread': {'ev': 0.01, 'edge': 3.5, 'rate': 0.525}}
    assert not slate.qualifies(g, 'spread')


def test_moneyline_picks_use_the_pooled_record():
    from ncaab_edge import model
    cal = {'k': 1.0, 'buckets': [(0.03, 0.06, -0.05, 1400), (0.06, 0.1, 0.14, 600),
                                 (0.1, 9, 0.01, 260)], 'pooled': (0.03, 0.01, 2260)}
    assert model.ml_bucket(cal, 0.04) == (0.01, 2260)    # not the 3-6% range's -5%
    assert model.ml_bucket(cal, 0.08) == (0.01, 2260)    # nor the 6-10% range's +14%
    cal['buckets'].insert(0, (0, 0.03, -0.04, 3000))
    assert model.ml_bucket(cal, 0.01) == (-0.04, 3000)   # below 3%: its own range
    del cal['pooled']
    assert model.ml_bucket(cal, 0.04) == (-0.05, 1400)   # older saved models


def test_moneyline_absence_check(monkeypatch):
    import pandas as pd
    from ncaab_edge import slate

    class P:
        bundle = {'sigma': 11.3}
        teams = {'U': {'abbreviation': 'UCLA'}}

        def ml_calibration(self, used_tv):
            return {'k': 0.25}

        def lineup(self, tid):
            return pd.DataFrame({'player': ['Trent Perry'] if tid == 'U' else [],
                                 'team_id': ['U'] if tid == 'U' else [],
                                 'out': [True] if tid == 'U' else []})

    b = {'side': 'away', 'price': 385, 'market_prob': 0.203, 'ev': 0.113}
    g = {'hid': 'U', 'aid': 'S', 'margin': 5.2, 'healthy_margin': 7.3, 'used_tv': True}
    text, major = slate._ml_absence_flag(P(), g, b, 0.03)       # EV +4.7% if he plays
    assert not major and text.startswith('assumes Trent Perry (UCLA) is out')
    text, major = slate._ml_absence_flag(P(), dict(g, healthy_margin=9.5), b, 0.03)
    assert major and text.startswith('edge depends on Trent Perry (UCLA) being out')
    assert slate._ml_absence_flag(P(), dict(g, healthy_margin=5.2), b, 0.03) is None


def test_early_season_backup_model_flag():
    from datetime import date
    from ncaab_edge import slate
    g = {'used_tv': False, 'day': date(2026, 12, 5)}
    assert slate.early_backup_flag(g).startswith('early season with no Torvik')
    assert slate.early_backup_flag(dict(g, day=date(2027, 1, 5))) is None
    assert slate.early_backup_flag(dict(g, used_tv=True)) is None


def test_spread_absence_note(monkeypatch):
    import pandas as pd
    from datetime import date
    from ncaab_edge import slate
    monkeypatch.setattr(slate, 'market_line', lambda comp: (None, None))
    monkeypatch.setattr(slate, 'postseason_flag', lambda pred, g: None)

    class P:
        teams = {'U': {'abbreviation': 'UCLA'}}

        def lineup(self, tid):
            return pd.DataFrame({'player': ['Trent Perry'], 'team_id': ['U'], 'out': [True]}) \
                if tid == 'U' else pd.DataFrame({'player': [], 'team_id': [], 'out': []})

    g = {'hid': 'U', 'aid': 'S', 'comp': {}, 'torvik': float('nan'), 'used_tv': True,
         'day': date(2027, 1, 5), 'healthy_margin': -5.0,
         'spread': {'edge': 6.0, 'line': 9.5}}   # home +9.5, model: home loses by 3.5 -> 6 pts
    flags, major = slate._spread_flags(P(), g)   # if he plays: home loses by 5 -> 4.5 pts
    assert not major and flags == [
        'assumes Trent Perry (UCLA) is out: 4.5-pt edge if everyone plays (still a pick)']
    g['healthy_margin'] = -8.0                       # 1.5-pt edge if he plays: held back
    flags, major = slate._spread_flags(P(), g)
    assert major and flags[0].startswith('edge depends on Trent Perry (UCLA) being out')
