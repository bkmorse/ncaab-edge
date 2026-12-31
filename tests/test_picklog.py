from datetime import date

import pytest

from ncaab_edge import picklog

DAY = date(2026, 12, 29)


def _cand(market, gid='1', edge=5.0, line=-7.5, side='home', price=-110, ev=0.05, stake=10.0):
    g = {'event': {'id': gid}, 'day': DAY, 'hid': 'H', 'aid': 'A', 'neutral': False,
         'spread': {'line': line, 'edge': edge}, 'ml': {'side': side}}
    return {'market': market, 'g': g, 'label': 'Team +7.5 (half stake)', 'price': price,
            'book': 'FanDuel', 'prob': 0.56, 'ev': ev, 'stake_pct': 0.02, 'stake': stake,
            'flags': ['Torvik agrees']}


@pytest.fixture
def log(tmp_path, monkeypatch):
    monkeypatch.setattr(picklog, 'PICKS_LOG_FILE', tmp_path / 'picks_log.csv')


def test_record_keeps_the_first_showing(log):
    away_spread = _cand('spread', edge=-4.0, line=-7.5)        # model likes the away team
    assert picklog.record([away_spread, _cand('ml', side='away', price=250)]) == 2
    assert picklog.record([_cand('spread', edge=-6.0, line=-8.5)], 'alert') == 0   # same pick
    rows = picklog.load()
    assert rows[0]['team_id'] == 'A' and rows[0]['line'] == '7.5' and rows[0]['edge'] == '4.0'
    assert rows[0]['bet'] == 'Team +7.5' and rows[0]['source'] == 'picks'
    assert rows[1]['market'] == 'ml' and rows[1]['line'] == '' and rows[1]['price'] == '+250'


def test_grade_spread_and_moneyline(log, monkeypatch):
    picklog.record([_cand('spread', edge=-4.0, line=-7.5),      # A +7.5
                    _cand('ml', side='away', price=250, stake=None)])
    board = [{'id': '1', 'status': {'type': {'completed': True, 'name': 'STATUS_FINAL'}},
              'competitions': [{'competitors': [{'team': {'id': 'H'}, 'score': '70'},
                                                {'team': {'id': 'A'}, 'score': '65'}]}]}]
    monkeypatch.setattr(picklog.espn, 'scoreboard', lambda d: board)
    monkeypatch.setattr(picklog.lines, 'historical', lambda gid: {
        'spread_close': 9.0, 'ml_home': -400.0, 'ml_away': 320.0})
    assert picklog.grade(today=DAY) == 2
    sp, ml = picklog.load()
    assert sp['status'] == 'won' and sp['close'] == '9' and sp['clv'] == '-1.5'
    assert float(sp['profit']) == pytest.approx(10 / 1.1, abs=0.01)
    assert ml['status'] == 'lost' and ml['units'] == '-1.000' and ml['profit'] == ''
    assert float(ml['clv']) < 0                 # +250 was worse than the +320 close
    s = picklog.summarize(picklog.load())
    assert (s['w'], s['l'], s['open']) == (1, 1, 0) and s['staked'] == 10.0
    assert s['units'] == pytest.approx(100 / 110 - 1, abs=0.01)


def test_postponed_games_are_void(log, monkeypatch):
    picklog.record([_cand('spread')])
    board = [{'id': '1', 'status': {'type': {'completed': False, 'name': 'STATUS_POSTPONED'}},
              'competitions': [{'competitors': []}]}]
    monkeypatch.setattr(picklog.espn, 'scoreboard', lambda d: board)
    picklog.grade(today=DAY)
    assert picklog.load()[0]['status'] == 'void'


def test_over_under_pick_is_logged_and_graded(log, monkeypatch):
    c = _cand('total')
    c['g']['total_pick'] = {'line': 146.5, 'edge': 5.0}
    c['label'], c['bet'] = 'Over 146.5', 'H over 146.5'
    picklog.record([c])
    board = [{'id': '1', 'status': {'type': {'completed': True, 'name': 'STATUS_FINAL'}},
              'competitions': [{'competitors': [{'team': {'id': 'H'}, 'score': '80'},
                                                {'team': {'id': 'A'}, 'score': '70'}]}]}]
    monkeypatch.setattr(picklog.espn, 'scoreboard', lambda d: board)
    monkeypatch.setattr(picklog.lines, 'historical', lambda gid: {
        'spread_close': float('nan'), 'total_close': 148.0,
        'ml_home': float('nan'), 'ml_away': float('nan')})
    picklog.grade(today=DAY)
    r = picklog.load()[0]
    assert r['market'] == 'total' and r['line'] == '146.5'
    assert r['status'] == 'won' and r['clv'] == '+1.5'     # 150 > 146.5; close moved up


def _graded(pid, market, team, status, units, game='1', line='7.5', price='-110', bet='A +7.5',
            prob='0.55', day='2026-12-29'):
    return {'id': str(pid), 'game_id': game, 'market': market, 'team_id': team, 'line': line,
            'price': price, 'bet': bet, 'status': status, 'units': units, 'prob': prob,
            'game_date': day, 'clv': '', 'stake': '', 'profit': '', 'team_pts': '70',
            'opp_pts': '65'}


def test_match_bets_singles_parlays_and_price():
    import json
    picks = [_graded(1, 'spread', 'A', 'won', '0.909'),
             _graded(2, 'ml', 'B', 'lost', '-1', game='2', line='', price='+250', bet='B ML'),
             _graded(3, 'total', 'H', 'open', '', game='3', line='146.5', bet='H over 146.5'),
             _graded(4, 'spread', 'C', 'open', '', game='4')]
    bets = [{'id': '1', 'kind': '', 'game_id': '1', 'team_id': 'A', 'market': '', 'line': '8',
             'price': '-110'},                                   # half a point better
            {'id': '2', 'kind': 'single', 'game_id': '2', 'team_id': 'B', 'market': 'ml',
             'line': '0', 'price': '230'},                       # worse price
            {'id': '3', 'kind': 'single', 'game_id': '3', 'team_id': 'H', 'market': 'total',
             'side': 'over', 'line': '146.5', 'price': '-110'},
            {'id': '4', 'kind': 'parlay', 'legs': json.dumps([
                {'game_id': '4', 'team_id': 'C', 'line': 7.5, 'price': -110}])}]
    m = picklog.match_bets(picks, bets)
    assert m['1']['compare'] == 'better' and m['2']['compare'] == 'worse'
    assert m['3']['compare'] == 'same'
    assert m['4']['kind'] == 'parlay' and m['4']['compare'] is None
    bets[2]['side'] = 'under'                                    # other side of the total
    assert '3' not in picklog.match_bets(picks, bets)


def test_day_report():
    rows = [_graded(1, 'spread', 'A', 'won', '0.909'), _graded(2, 'ml', 'B', 'lost', '-1'),
            _graded(3, 'ml', 'B', 'open', '', day='2026-12-30')]
    lines = picklog.day_report(DAY, rows)
    assert lines[0] == "Tue Dec 29's picks: 1-1, -0.09 units"
    assert lines[1].startswith('  won   A +7.5') and lines[-1].startswith('All picks so far: 1-1')
    from ncaab_edge import alert
    assert alert._short_result(lines) == 'Yesterday 1-1, -0.09u. '
    assert picklog.day_report(date(2026, 12, 28), rows) == []


def test_verdict_and_luck_odds():
    import pytest
    lost = [_graded(i, 'spread', 'A', 'lost', '-1', prob='0.5') for i in range(3)]
    assert picklog.chance_at_most(lost) == pytest.approx(0.125)       # 0-3 on coin flips
    assert 'about 1 time in 8' in picklog.verdict(lost)[0]
    assert picklog.verdict(lost)[0].startswith('Too early to judge: 3 of 100')
    many = [_graded(i, 'spread', 'A', 'won' if i % 2 else 'lost', '0.909' if i % 2 else '-1',
                    prob='0.5') for i in range(120)]
    assert 'in line with the claimed rate' in picklog.verdict(many)[0]
    bad = [dict(r, status='lost', units='-1') if int(r['id']) % 3 else r for r in many]
    assert 'WORSE than claimed' in picklog.verdict(bad)[0]
    assert picklog.verdict([]) == []
