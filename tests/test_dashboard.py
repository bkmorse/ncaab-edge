import json

from ncaab_edge import dashboard, slate

NAMES = {'1': 'Duke', '2': 'UNC'}


def _pred(gid, day, side, line, home_pts, away_pts, close, pick='1'):
    return {'game_id': gid, 'game_date': day, 'home_id': '1', 'away_id': '2',
            'spread_book': 'FanDuel', 'spread_home_line': line, 'spread_price': '-110',
            'spread_side': side, 'spread_edge': '4', 'spread_pick': pick,
            'home_pts': home_pts, 'away_pts': away_pts, 'close_home_line': close,
            'graded_at': '2026-12-30T00:00'}


def test_pick_curve_and_clv():
    rows = [_pred('a', '2026-12-01', 'home', '-3', 80, 70, '-4'),     # won, +1 clv
            _pred('b', '2026-12-01', 'away', '-3', 80, 70, '-2'),     # lost, +1 clv (got +3, closed +2)
            _pred('c', '2026-12-02', 'away', '-3', 70, 72, '-3'),     # won
            _pred('d', '2026-12-02', 'away', '-3', 70, 72, '-3', pick='0')]   # not a pick
    out = dashboard.pick_data(rows, NAMES)
    curve = out['curves']['spread']
    assert [p['x'] for p in curve] == ['2026-12-01', '2026-12-02']
    assert curve[0]['y'] == -0.09 and curve[1]['y'] == 0.82    # -110: a win pays 0.91
    assert [b['y'] for b in out['clv']] == [1.0, 1.0, 0.0]
    assert out['clv'][1]['label'] == 'UNC +3'
    assert out['summary']['spread']['w'] == 2


def test_bet_curve_and_labels():
    rows = [{'id': '1', 'game_date': '2026-12-01', 'status': 'won', 'profit': '9.09',
             'stake': '10', 'team_id': '1', 'line': '-2.5', 'price': '-110', 'book': 'FanDuel',
             'clv': '+1.0', 'market': ''},
            {'id': '2', 'game_date': '2026-12-01', 'status': 'lost', 'profit': '-10',
             'stake': '10', 'team_id': '2', 'line': '0', 'price': '150', 'book': 'FanDuel',
             'market': 'ml'},
            {'id': '3', 'game_date': '2026-12-02', 'status': 'open', 'profit': '',
             'stake': '5', 'team_id': '1', 'line': '150.5', 'price': '-110',
             'book': 'BetOnline', 'market': 'total', 'side': 'over'}]
    out = dashboard.bet_data(rows, NAMES)
    assert out['curve'] == [{'x': '2026-12-01', 'y': -0.91}]
    assert (out['w'], out['l'], out['open']) == (1, 1, 1)
    assert [r['bet'] for r in out['recent']] == ['Over 150.5 (Duke game)', 'UNC ML', 'Duke -2.5']


def test_render_embeds_data_safely():
    html = dashboard.render({'x': '</script><b>'})
    payload = html.split('const DATA = ')[1].split(';\n')[0]
    assert '</script><b>' not in payload and json.loads(payload.replace('<\\/', '</'))


def test_totals_are_not_default_picks():
    assert 'total' not in slate.DEFAULT_MARKETS
