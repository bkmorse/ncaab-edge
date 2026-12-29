import json

import pytest

from ncaab_edge import bets, espn


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(bets, 'BETS_FILE', tmp_path / 'bets.csv')
    games = {  # game_id: (team 1 score, team 2 score, home closing line)
        'g1': (80, 70, '-5.5'),    # team 1 (home) wins by 10
        'g2': (70, 72, '+1.5'),    # team 1 (home) loses by 2
    }

    def scoreboard(day):
        return [{'id': gid, 'status': {'type': {'completed': True}},
                 'competitions': [{'competitors': [
                     {'team': {'id': '1'}, 'score': str(s1)},
                     {'team': {'id': '2'}, 'score': str(s2)}]}]}
                for gid, (s1, s2, _) in games.items()]

    def summary(gid):
        return {'pickcenter': [{'pointSpread': {'home': {'close': {'line': games[gid][2]}}}}]}

    monkeypatch.setattr(espn, 'scoreboard', scoreboard)
    monkeypatch.setattr(espn, 'summary', summary)
    return bets


def single(gid, line, price=-110, stake=10):
    return dict(kind='single', game_id=gid, game_date='2026-12-01', team_id='1', opp_id='2',
                team_home=1, neutral=0, line=line, price=price, stake=stake, book='Test')


def test_single_bets_settle_win_loss_push_and_clv(ledger):
    ledger.add(**single('g1', -7.5))            # won by 10: covers -7.5
    ledger.add(**single('g1', -10))             # push
    ledger.add(**single('g2', 1.5, price=+120))  # lost by 2: misses +1.5
    assert ledger.settle() == 3
    won, push, lost = ledger.load()
    assert won['status'] == 'won' and float(won['profit']) == pytest.approx(10 / 1.1, abs=0.01)
    assert push['status'] == 'push' and float(push['profit']) == 0
    assert lost['status'] == 'lost' and float(lost['profit']) == -10
    assert won['clv'] == '-2.0'     # took -7.5, closed -5.5: 2 pts worse than the close
    assert lost['clv'] == '+0.0'
    assert ledger.settle() == 0     # nothing left to settle


def legs(*specs):
    out = []
    for gid, line in specs:
        leg = single(gid, line)
        leg.pop('kind'), leg.pop('stake'), leg.pop('book')
        out.append(leg)
    return json.dumps(out)


def parlay(legs_json, price=264):
    return dict(kind='parlay', legs=legs_json, game_date='2026-12-01', price=price, stake=10,
                book='Test', game_id='', team_id='1', opp_id='2', team_home=1, line=0)


def test_parlays_win_lose_and_drop_pushed_legs(ledger):
    ledger.add(**parlay(legs(('g1', -7.5), ('g2', 3.5))))     # both cover
    ledger.add(**parlay(legs(('g1', -7.5), ('g2', 1.5))))     # second leg loses
    ledger.add(**parlay(legs(('g1', -10), ('g2', 3.5))))      # first leg pushes
    assert ledger.settle() == 3
    both, one_lost, pushed = ledger.load()
    assert both['status'] == 'won' and float(both['profit']) == pytest.approx(26.40)
    assert one_lost['status'] == 'lost' and float(one_lost['profit']) == -10
    # pushed leg drops out: pays like a single -110 bet
    assert pushed['status'] == 'won' and float(pushed['profit']) == pytest.approx(9.09, abs=0.01)


def test_delete(ledger):
    ledger.add(**single('g1', -7.5))
    ledger.delete('1')
    assert ledger.load() == []
    with pytest.raises(SystemExit):
        ledger.delete('99')


def test_parse_bet_forms():
    from ncaab_edge.cmd_bets import parse_bet
    assert parse_bet('SYR -2.5') == ('SYR', 'spread', '', -2.5)
    assert parse_bet('Florida State pk') == ('Florida State', 'spread', '', 0.0)
    assert parse_bet('SYR ML') == ('SYR', 'ml', '', 0.0)
    assert parse_bet('Prairie View A&M over 145.5') == ('Prairie View A&M', 'total', 'over', 145.5)
    assert parse_bet('SYR u139') == ('SYR', 'total', 'under', 139.0)
    with pytest.raises(SystemExit):
        parse_bet('SYR to win big')


def test_totals_and_moneylines_settle(ledger, monkeypatch):
    monkeypatch.setattr(bets, '_closing_total', lambda gid: 146.5)
    ledger.add(**dict(single('g1', 147.5), market='total', side='over'))    # 150 total: won
    ledger.add(**dict(single('g1', 150), market='total', side='under'))     # push
    ledger.add(**dict(single('g2', 0, price=+150), market='ml'))           # team 1 lost
    ledger.add(**dict(single('g1', 0, price=-200), market='ml'))           # team 1 won
    assert ledger.settle() == 4
    over, push, ml_lost, ml_won = ledger.load()
    assert over['status'] == 'won' and over['clv'] == '-1.0'  # took 147.5, closed 146.5
    assert push['status'] == 'push'
    assert ml_lost['status'] == 'lost' and float(ml_lost['profit']) == -10
    assert ml_won['status'] == 'won' and float(ml_won['profit']) == pytest.approx(5.0)
