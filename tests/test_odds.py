import json
from datetime import date

import pytest

from ncaab_edge import espn, odds


def espn_event(eid, home, away):
    return {'id': eid, 'competitions': [{'competitors': [
        {'homeAway': 'home', 'team': {'displayName': home}},
        {'homeAway': 'away', 'team': {'displayName': away}}]}]}


def test_match_events_handles_abbreviated_names_and_swaps():
    day = date(2026, 12, 29)
    espn_events = {day: [espn_event('e1', 'Florida State Seminoles', 'Syracuse Orange'),
                         espn_event('e2', 'Saint Louis Billikens', 'Dayton Flyers')]}
    api = [{'id': 'a1', 'commence_time': '2026-12-29T23:00:00Z',
            'home_team': 'Florida St Seminoles', 'away_team': 'Syracuse Orange'},
           {'id': 'a2', 'commence_time': '2026-12-30T00:00:00Z',     # 7pm ET on the 29th
            'home_team': 'Dayton Flyers', 'away_team': 'Saint Louis Billikens'}]  # swapped
    m = odds._match_events(api, espn_events)
    assert m['a1'] == ('e1', False)
    assert m['a2'] == ('e2', True)


@pytest.fixture
def quota_file(tmp_path, monkeypatch):
    monkeypatch.setattr(odds, 'QUOTA_FILE', tmp_path / 'quota.json')
    return tmp_path / 'quota.json'


def test_daily_allowance_spreads_credits_over_30_days(quota_file):
    quota_file.write_text(json.dumps({'remaining': 300, 'day': '2000-01-01'}))
    q = odds._quota()
    assert q['allowance'] == 10 and q['used_today'] == 0
    quota_file.write_text(json.dumps({'remaining': 5, 'day': '2000-01-01'}))
    assert odds._quota()['allowance'] == 1          # always at least one refresh a day


def test_budget_used_up_serves_cached_odds_without_network(quota_file, monkeypatch):
    params = {'apiKey': 'k', 'markets': 'spreads'}
    url = '%s/%s' % (odds.API, 'sports/x/odds')
    cache = espn._cache_path(url + '?markets=spreads')
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps([{'cached': True}]))
    import os, time
    old = time.time() - 7200                        # 2 hours old: past the 1-hour reuse window
    os.utime(cache, (old, old))
    quota_file.write_text(json.dumps({'remaining': 400, 'day': date.today().isoformat(),
                                      'used_today': 13, 'allowance': 13}))
    data, note = odds._call('sports/x/odds', params, ttl=odds.CACHE_TTL, paid=True)
    assert data == [{'cached': True}]
    assert 'daily budget used' in note              # and no network call was made


def test_no_key_means_no_odds(monkeypatch):
    monkeypatch.delenv('ODDS_API_KEY', raising=False)
    monkeypatch.setattr(odds, 'KEY_FILE', odds.DATA_DIR / 'definitely-missing-key')
    assert odds.lines([date.today()]) == {}


def test_parse_events_reads_all_three_markets():
    ev = {'id': 'a1', 'home_team': 'Duke', 'away_team': 'UNC', 'bookmakers': [{
        'title': 'FanDuel', 'markets': [
            {'key': 'spreads', 'outcomes': [{'name': 'Duke', 'point': -4.5, 'price': -110},
                                            {'name': 'UNC', 'point': 4.5, 'price': -110}]},
            {'key': 'totals', 'outcomes': [{'name': 'Over', 'point': 151.5, 'price': -105},
                                           {'name': 'Under', 'point': 151.5, 'price': -115}]},
            {'key': 'h2h', 'outcomes': [{'name': 'Duke', 'price': -190},
                                        {'name': 'UNC', 'price': 160}]}]}]}
    out = odds.parse_events([ev], {'a1': ('e1', False)})
    assert out['spreads'] == {'e1': {'FanDuel': (-4.5, -110, -110)}}
    assert out['totals'] == {'e1': {'FanDuel': (151.5, -105, -115)}}
    assert out['h2h'] == {'e1': {'FanDuel': (-190, 160)}}
    swapped = odds.parse_events([ev], {'a1': ('e1', True)})   # ESPN lists UNC at home
    assert swapped['spreads']['e1']['FanDuel'] == (4.5, -110, -110)
    assert swapped['h2h']['e1']['FanDuel'] == (160, -190)


def test_refresh_needs_room_for_all_three_credits(quota_file):
    quota_file.write_text(json.dumps({'remaining': 400, 'day': date.today().isoformat(),
                                      'used_today': 11, 'allowance': 13}))
    assert odds.budget_status() == (400, 0)          # 2 credits left < 3 per refresh
    quota_file.write_text(json.dumps({'remaining': 400, 'day': date.today().isoformat(),
                                      'used_today': 4, 'allowance': 13}))
    assert odds.budget_status() == (400, 3)


def test_global_options_work_after_the_command(monkeypatch):
    from ncaab_edge import cli
    seen = {}

    class FakePredictor:
        def __init__(self, auto_update=True, out=(), back=()):
            seen.update(auto_update=auto_update, out=list(out), back=list(back))

    monkeypatch.setattr(cli, 'Predictor', FakePredictor)
    monkeypatch.setattr(cli, 'cmd_lineup', lambda args, pred: None)
    cli.main(['--out', 'A', 'lineup', 'fsu', '--out', 'B', '--back', 'C', '--no-update'])
    assert seen == {'auto_update': False, 'out': ['A', 'B'], 'back': ['C']}
    cli.main(['lineup', 'fsu'])
    assert seen == {'auto_update': True, 'out': [], 'back': []}


def test_past_scoreboard_refetched_until_all_games_final(tmp_path, monkeypatch):
    import json
    import os
    import time
    from datetime import date
    from ncaab_edge import espn
    monkeypatch.setattr(espn, 'CACHE_DIR', tmp_path)
    day = date(2026, 12, 29)
    url = '%s/scoreboard?dates=20261229&groups=%d&limit=500' % (espn.BASE, espn.D1_GROUP)
    live = {'events': [{'id': '1', 'status': {'type': {'completed': False, 'state': 'in'}}}]}
    espn._cache_path(url).write_text(json.dumps(live))
    old = time.time() - 3600
    os.utime(espn._cache_path(url), (old, old))
    final = {'events': [{'id': '1', 'status': {'type': {'completed': True, 'state': 'post'}}}]}
    calls = []

    class R:
        status_code = 200

        def json(self):
            calls.append(1)
            return final

    monkeypatch.setattr(espn._session, 'get', lambda url, timeout: R())
    assert espn.scoreboard(day)[0]['status']['type']['completed']
    assert espn.scoreboard(day)[0]['status']['type']['completed'] and len(calls) == 1


def test_torvik_uses_saved_copy_when_site_fails(tmp_path, monkeypatch, capsys):
    import json
    from ncaab_edge import espn, torvik
    monkeypatch.setattr(espn, 'CACHE_DIR', tmp_path)
    monkeypatch.setattr(torvik, 'stale_note', None)
    espn._cache_path(torvik.URL % 2027).write_text(json.dumps([['row']]))

    def down(url, ttl=None, retries=4):
        raise RuntimeError('ESPN request failed: %s' % url)

    monkeypatch.setattr(espn, 'get', down)
    monkeypatch.setattr(torvik, 'espn_season', lambda today=None: 2027)
    assert torvik._schedule(2027) == [['row']]
    assert torvik.stale_note and "couldn't reach barttorvik.com" in capsys.readouterr().err
