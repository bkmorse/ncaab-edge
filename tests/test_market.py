import pytest

from ncaab_edge import bets, market


@pytest.mark.parametrize('price, profit', [(-110, 100 / 110), (-200, 0.5), (150, 1.5), (100, 1.0)])
def test_american_to_profit(price, profit):
    assert market.american_to_profit(price) == pytest.approx(profit)


def test_break_even_at_minus_110():
    assert market.break_even(-110) == pytest.approx(0.5238, abs=1e-4)
    assert market.break_even(100) == pytest.approx(0.5)


def test_parlay_price_matches_book_math():
    # -115 and -110 legs: 1.8696 * 1.9091 = 3.569 -> +257
    assert bets.parlay_price([-115, -110]) == 257
    assert bets.parlay_price([-110, -110]) == 264
    assert bets.american(bets.decimal(-150)) == -150
    assert bets.american(bets.decimal(250)) == 250


def test_bet_view_picks_the_side_the_model_likes(fake_pred):
    # model: home by 1; home is +2.5 -> home covers by 3.5 on average
    edge, side = market.bet_view(fake_pred, 1.0, 2.5, 'FSU', 'SYR')
    assert edge == pytest.approx(3.5) and side == 'FSU +2.5'
    # model: home by 1; home is -4.5 -> take the away team +4.5
    edge, side = market.bet_view(fake_pred, 1.0, -4.5, 'FSU', 'SYR')
    assert edge == pytest.approx(-3.5) and side == 'SYR +4.5'


def test_parse_line_orients_to_home_team(fake_pred):
    assert market.parse_line(fake_pred, 'FSU +3', '1', '2') == 3.0      # home +3
    assert market.parse_line(fake_pred, 'SYR -2', '1', '2') == 2.0      # away -2 = home +2
    assert market.parse_line(fake_pred, 'Syracuse pk', '1', '2') == 0.0
    with pytest.raises(SystemExit):
        market.parse_line(fake_pred, 'FSU three', '1', '2')


def test_best_line_prefers_lower_juice_in_same_edge_bucket(fake_pred):
    fake_pred.cur_ats = {'ats': {'close': [(0, 2, 0.5, 100), (2, 3, 0.54, 100),
                                           (3, 5, 0.56, 100), (5, 99, 0.59, 100)]}}
    lines = [('DraftKings', 2.5, -117, -103), ('BetOnline.ag', 2.0, -109, -111)]
    best = market.best_line(fake_pred, 0.0, lines)   # model: pick'em; home is getting points
    assert best['book'] == 'BetOnline.ag'            # +2 at -109 beats +2.5 at -117
    assert best['ev'] > 0


def test_best_line_none_without_lines(fake_pred):
    assert market.best_line(fake_pred, 3.0, []) is None
