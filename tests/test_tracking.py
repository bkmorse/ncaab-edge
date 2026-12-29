from datetime import date

import pytest

from ncaab_edge import espn, lines, tracking


def game(gid='g1', spread=None, total=None, ml=None, margin=4.0):
    return {'event': {'id': gid}, 'day': date(2026, 12, 1), 'hid': '1', 'aid': '2',
            'neutral': False, 'model': 'ESPN+Torvik', 'margin': margin, 'win_prob': 0.62,
            'torvik': 3.5, 'torvik_total': 141.0, 'total': 146.0,
            'spread': spread, 'total_pick': total, 'ml': ml}


SPREAD = {'book': 'FanDuel', 'line': 1.5, 'price': -110, 'edge': 5.5, 'rate': 0.57,
          'ev': 0.09, 'break_even': 0.524}
TOTAL = {'book': 'DraftKings', 'line': 140.5, 'price': -108, 'edge': 5.5, 'side': 'over',
         'rate': 0.56, 'ev': 0.07, 'break_even': 0.52}


@pytest.fixture
def log_file(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, 'PREDICTIONS_FILE', tmp_path / 'predictions.csv')


def test_first_prediction_with_lines_is_kept(log_file):
    assert tracking.record([game()]) == 1                  # no lines yet
    assert tracking.record([game(spread=SPREAD)]) == 1     # lines arrived: replaced
    assert tracking.record([game(spread=dict(SPREAD, line=-1.5), margin=9)]) == 0  # kept
    rows = tracking.load()
    assert len(rows) == 1 and rows[0]['spread_home_line'] == '1.5'
    assert rows[0]['spread_side'] == 'home' and rows[0]['spread_pick'] == '1'


def test_grading_results_and_clv(log_file, monkeypatch):
    tracking.record([game(spread=SPREAD, total=TOTAL)])
    monkeypatch.setattr(espn, 'scoreboard', lambda day: [{
        'id': 'g1', 'status': {'type': {'completed': True}},
        'competitions': [{'competitors': [{'homeAway': 'home', 'score': '72'},
                                          {'homeAway': 'away', 'score': '73'}]}]}])
    monkeypatch.setattr(lines, 'historical', lambda gid: dict(
        lines._empty('DraftKings'), spread_close=-2.5, total_close=143.0))
    assert tracking.grade(today=date(2026, 12, 2)) == 1
    r = tracking.load()[0]
    assert r['close_home_line'] == '2.5'           # closed with home +2.5
    # home +1.5, lost by 1: covers. CLV: +1.5 taken, closed +2.5 -> -1.0
    assert tracking.spread_result(r) == (1, -1.0)
    # over 140.5, final 145: won. CLV: closed 143, took 140.5 -> +2.5
    assert tracking.total_result(r) == (1, 2.5)
    s = tracking.summarize(tracking.load(), 'spread', only_picks=True)
    assert (s['w'], s['l']) == (1, 0) and s['roi'] == pytest.approx(100 / 110)
    assert tracking.grade(today=date(2026, 12, 2)) == 0     # already graded


def test_accuracy_compares_to_closing_line(log_file, monkeypatch):
    tracking.record([game(spread=SPREAD, total=TOTAL)])
    rows = tracking.load()
    rows[0].update(home_pts=80, away_pts=70, close_home_line='-6', close_total='150',
                   graded_at='x')
    acc = tracking.accuracy(rows)
    assert acc['winner'] == 1.0
    assert acc['mae'] == 6.0 and acc['close_mae'] == 4.0          # |4-10| vs |6-10|
    assert acc['total_mae'] == 4.0 and acc['close_total_mae'] == 0.0
