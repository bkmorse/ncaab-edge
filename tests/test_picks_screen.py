from datetime import date

from ncaab_edge import cmd_predict


def _pick():
    g = {'event': {'id': '1', 'date': '2026-12-30T01:00Z'}, 'hname': 'Texas', 'aname': 'Rice',
         'neutral': False, 'margin': 20.0, 'win_prob': 0.95,
         'spread': {'line': -24.5, 'edge': -4.5}}
    return {'market': 'spread', 'label': 'Rice +24.5', 'bet': 'Rice +24.5', 'team': 'Rice',
            'price': -110, 'book': 'BetOnline.ag', 'ev': 0.05, 'prob': 0.551,
            'break_even': 0.524, 'stake': 3.5, 'stake_pct': 0.007, 'g': g, 'major': False,
            'flags': ['Torvik agrees', 'big spread: backtests are thinner and noisier here '
                      '(half stake)']}


def test_picks_screen(monkeypatch, capsys):
    sizing = {'bankroll': 500.0, 'kelly': 0.25, 'max_pct': 0.03}
    monkeypatch.setattr(cmd_predict, 'pick_list',
                        lambda *a, **k: ([_pick()], [], [_pick()], sizing, ['game']))
    monkeypatch.setattr(cmd_predict.picklog, 'record', lambda *a, **k: 0)
    cmd_predict.print_picks(None, date(2026, 12, 29), n=5)
    out = capsys.readouterr().out
    assert 'TOP 5 BETS · Tue Dec 29' in out
    row = next(line for line in out.splitlines() if line.startswith(' 1 '))
    assert 'Rice +24.5' in row and 'at Texas' in row and 'BetOnline' in row and '$3.50*' in row
    assert 'Texas by 20.0 vs the line of 24.5  ->  4.5-pt edge  ·  Torvik agrees' in out
    assert 'Total $3.50 of your $500 bankroll' in out
    assert 'ncaab bet "Rice +24.5" --price -110 --book BetOnline --stake 3.5' in out


def test_picks_screen_without_bankroll(monkeypatch, capsys):
    p = _pick()
    p['stake'] = None
    sizing = {'bankroll': None, 'kelly': 0.25, 'max_pct': 0.03}
    monkeypatch.setattr(cmd_predict, 'pick_list', lambda *a, **k: ([p], [], [p], sizing, ['g']))
    monkeypatch.setattr(cmd_predict.picklog, 'record', lambda *a, **k: 0)
    cmd_predict.print_picks(None, date(2026, 12, 29))
    out = capsys.readouterr().out
    assert '0.7%*' in out and 'ncaab bankroll AMOUNT' in out


def test_picks_type_option(monkeypatch):
    from ncaab_edge import cli
    seen = {}
    monkeypatch.setattr(cli, 'Predictor', lambda **k: None)
    monkeypatch.setattr(cmd_predict, 'print_picks',
                        lambda pred, day, n, markets, **k: seen.update(markets=markets))
    for argv, want in ((['picks'], ('spread', 'ml')), (['picks', '--type', 'ou'], ('total',)),
                       (['picks', '--type', 'ml'], ('ml',)),
                       (['picks', '--type', 'spread'], ('spread',))):
        cli.main(argv + ['--no-update'])
        assert seen['markets'] == want


def test_lock_rules():
    from ncaab_edge import slate
    p = _pick()                                        # Rice +24.5: a big spread
    assert slate.lock_reason(p).startswith('not a lock: spread of 20+')
    p['g']['spread']['line'] = -9.5
    assert slate.lock_reason(p) is None
    ml = dict(p, market='ml', price=385)
    assert slate.lock_reason(ml).startswith('not a lock: long shot')
    assert slate.lock_reason(dict(ml, price=240)) is None
    assert slate.lock_reason(dict(ml, price=-150)) is None
    marked = [dict(ml, flags=[], major=False)]
    slate._mark_locks(marked)
    slate._mark_locks(marked)                          # applied twice: one reason
    assert marked[0]['major'] and len(marked[0]['flags']) == 1


def test_locks_option_reaches_picks(monkeypatch):
    from ncaab_edge import cli
    seen = {}
    monkeypatch.setattr(cli, 'Predictor', lambda **k: None)
    monkeypatch.setattr(cmd_predict, 'print_picks',
                        lambda pred, day, n, markets, **k: seen.update(k))
    cli.main(['picks', '--locks', '--no-update'])
    assert seen['locks'] is True
    cli.main(['picks', '--no-update'])
    assert seen['locks'] is False
