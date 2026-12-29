from datetime import date

from ncaab_edge import torvik


def test_parse_prediction_text():
    assert torvik._parse('Duke -6.3, 76-70 (73%)', 'Duke', 'North Carolina') == 6.3
    assert torvik._parse('Duke -6.3, 76-70 (73%)', 'North Carolina', 'Duke') == -6.3
    assert torvik._parse('', 'A', 'B') is None


def row(day, t1, t2, text, final=False, neutral=0, archived=None):
    r = [''] * 55
    r[1], r[4], r[7], r[8], r[14] = day, text, neutral, t1, t2
    if final:
        r[27], r[28] = '70', '65'
        r[54] = archived
    return r


def test_finished_games_use_archived_pregame_prediction_only(monkeypatch):
    sched = [
        # finished: current-ratings text says Duke -9 (leaky), archived pre-game says -3.1
        row('2/7/26', 'Duke', 'North Carolina', 'Duke -9.0, 80-71 (80%)', final=True,
            archived=['k', '2/7/26', 'Duke -3.1, 76-73 (62%)', '76.4', '73.3']),
        # finished but no archived prediction -> skipped, never the leaky one
        row('2/8/26', 'Duke', 'Virginia', 'Duke -5.0, 70-65 (70%)', final=True, archived=''),
        # upcoming: current prediction is fine
        row('2/9/26', 'Kansas', 'Baylor', 'Baylor -2.0, 70-68 (58%)'),
    ]
    monkeypatch.setattr(torvik, '_schedule', lambda season: sched)
    p = torvik.predictions(2026)
    assert len(p) == 2
    day, away, home, neutral, home_margin, final, total = p[0]
    assert (away, home, final) == ('Duke', 'North Carolina', True)
    assert abs(home_margin - (-3.1)) < 0.01     # Duke (away) by 3.1 -> home margin -3.1
    assert abs(total - 149.7) < 0.01            # archived projected scores 76.4 + 73.3
    assert p[1][6] == 138.0                     # upcoming: from the text '70-68'
    assert p[1][2] == 'Baylor' and p[1][4] == 2.0


def test_names_learned_by_elimination():
    teams = {'10': {'location': 'Duke', 'displayName': 'Duke Blue Devils'},
             '20': {'location': 'Ole Miss', 'displayName': 'Ole Miss Rebels'},
             '30': {'location': 'Kansas', 'displayName': 'Kansas Jayhawks'}}
    d1, d2 = date(2026, 1, 1), date(2026, 1, 2)
    games = {d1: [('g1', '10', '30')], d2: [('g2', '20', '10')]}
    preds = [(d1, 'Kansas', 'Duke', False, 4.0, True),
             (d2, 'Duke', 'Mississippi', False, -2.0, True)]   # "Mississippi" = Ole Miss
    out = torvik.match_to_espn(preds, games, teams)
    assert out == {'g1': 4.0, 'g2': -2.0}
    assert torvik.match_to_espn.mapping['Mississippi'] == '20'
