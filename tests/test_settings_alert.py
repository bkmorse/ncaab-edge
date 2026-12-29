import plistlib
from datetime import datetime

from ncaab_edge import alert, bets, settings


def test_bankroll_adds_profit_of_bets_settled_after_it_was_set(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'SETTINGS_FILE', tmp_path / 'settings.json')
    monkeypatch.setattr(bets, 'BETS_FILE', tmp_path / 'bets.csv')
    bets.save([
        {'id': '1', 'placed_at': '2000-01-01T10:00', 'status': 'won', 'profit': '50', 'stake': '10'},
    ])
    settings.set_bankroll(500)
    rows = bets.load()
    rows += [{'id': '2', 'placed_at': '2999-01-01T10:00', 'status': 'lost', 'profit': '-20',
              'stake': '20'},
             {'id': '3', 'placed_at': '2999-01-01T10:00', 'status': 'open', 'profit': '',
              'stake': '15'}]
    bets.save(rows)
    st = settings.status(settle=False)
    assert st['bankroll'] == 480 and st['open_risk'] == 15     # the old win doesn't count
    assert st['kelly'] == 0.25 and st['max_pct'] == 0.03


def test_alert_day_is_tomorrow_in_the_evening():
    assert alert.default_day(datetime(2026, 12, 29, 21, 0)).isoformat() == '2026-12-30'
    assert alert.default_day(datetime(2026, 12, 29, 10, 0)).isoformat() == '2026-12-29'


def test_install_writes_launchd_job(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(alert, 'PLIST', str(tmp_path / 'job.plist'))
    monkeypatch.setattr(alert, '_launchctl', lambda action, *a: calls.append(action) or
                        type('R', (), {'returncode': 0, 'stderr': ''})())
    alert.install(21, 30, python='/venv/bin/python')
    job = plistlib.loads((tmp_path / 'job.plist').read_bytes())
    assert job['ProgramArguments'] == ['/venv/bin/python', '-m', 'ncaab_edge', 'alert']
    assert job['StartCalendarInterval'] == {'Hour': 21, 'Minute': 30}
    assert calls == ['bootout', 'bootstrap'] and alert.installed() == (21, 30)
    assert alert.uninstall() and alert.installed() is None


def test_install_watch_writes_interval_job(tmp_path, monkeypatch):
    monkeypatch.setattr(alert, 'WATCH_PLIST', str(tmp_path / 'watch.plist'))
    monkeypatch.setattr(alert, '_launchctl', lambda *a: type('R', (), {'returncode': 0,
                                                                         'stderr': ''})())
    alert.install_watch(20, python='/venv/bin/python')
    job = plistlib.loads((tmp_path / 'watch.plist').read_bytes())
    assert job['ProgramArguments'][-2:] == ['alert', '--watch']
    assert job['StartInterval'] == 1200 and alert.watch_installed() == 20
    assert alert.uninstall(watcher=True) and alert.watch_installed() is None


def test_watch_only_looks_at_new_lines(tmp_path, monkeypatch):
    from ncaab_edge import settings, slate
    monkeypatch.setattr(alert, 'ALERTS_DIR', tmp_path)
    monkeypatch.setattr(alert, 'SEEN_FILE', tmp_path / 'seen.json')
    monkeypatch.setattr(alert, 'WATCH_LOG', tmp_path / 'watch.txt')
    monkeypatch.setattr(alert, 'notify', lambda *a: None)
    monkeypatch.setattr(settings, 'status', lambda **k: {})
    day = datetime(2026, 12, 29, 14, 0)
    monkeypatch.setattr(alert, 'lined_games', lambda days, ttl=None: {'1': day.date(),
                                                                       '2': day.date()})
    evaluated = []

    def evaluate(pred, d, log=True, fetch_odds=True):
        evaluated.append(fetch_odds)
        return [{'event': {'id': '1'}}, {'event': {'id': '2'}}, {'event': {'id': '3'}}]

    monkeypatch.setattr(slate, 'evaluate', evaluate)
    seen_games = []
    monkeypatch.setattr(slate, 'candidates', lambda pred, games, sizing, **k:
                        seen_games.append([g['event']['id'] for g in games]) or [])
    alert.mark_seen(['1'], now=day)
    assert alert.watch(lambda: 'pred', now=day) == []
    assert seen_games[0] == ['2']             # game 1 was seen before, 3 has no new line
    assert evaluated == [False]               # nothing looked like a pick: no odds spent
    assert alert.watch(lambda: 1 / 0, now=day) is None     # nothing new: no model load
    assert alert.watch(lambda: 1 / 0, now=day.replace(hour=3)) is None   # quiet hours


def test_mark_seen_forgets_old_games(tmp_path, monkeypatch):
    monkeypatch.setattr(alert, 'ALERTS_DIR', tmp_path)
    monkeypatch.setattr(alert, 'SEEN_FILE', tmp_path / 'seen.json')
    alert.mark_seen(['old'], now=datetime(2026, 12, 1))
    alert.mark_seen(['new'], now=datetime(2026, 12, 29))
    assert set(alert.load_seen()) == {'new'}


def test_install_update_job(tmp_path, monkeypatch):
    monkeypatch.setattr(alert, 'UPDATE_PLIST', str(tmp_path / 'update.plist'))
    monkeypatch.setattr(alert, '_launchctl', lambda *a: type('R', (), {'returncode': 0,
                                                                         'stderr': ''})())
    alert.install_update(6, 15, python='/venv/bin/python')
    job = plistlib.loads((tmp_path / 'update.plist').read_bytes())
    assert job['ProgramArguments'][-1] == 'update'
    assert alert.update_installed() == (6, 15)
    assert alert.uninstall(job='update') and alert.update_installed() is None
