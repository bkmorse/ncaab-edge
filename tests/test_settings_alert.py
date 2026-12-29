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
    monkeypatch.setattr(alert, '_launchctl', lambda action: calls.append(action) or
                        type('R', (), {'returncode': 0, 'stderr': ''})())
    alert.install(21, 30, python='/venv/bin/python')
    job = plistlib.loads((tmp_path / 'job.plist').read_bytes())
    assert job['ProgramArguments'] == ['/venv/bin/python', '-m', 'ncaab_edge', 'alert']
    assert job['StartCalendarInterval'] == {'Hour': 21, 'Minute': 30}
    assert calls == ['bootout', 'bootstrap'] and alert.installed() == (21, 30)
    assert alert.uninstall() and alert.installed() is None
