import math

from ncaab_edge import espn, lines

DK = {'provider': {'name': 'DraftKings'}, 'spread': -10.5, 'overUnder': 162.5,
      'homeTeamOdds': {'moneyLine': -625}, 'awayTeamOdds': {'moneyLine': 455},
      'moneyline': {'home': {'close': {'odds': '-625'}, 'open': {'odds': '-500'}},
                    'away': {'close': {'odds': '+455'}, 'open': {'odds': '+380'}}},
      'pointSpread': {'home': {'close': {'line': '-10.5'}, 'open': {'line': '-9.5'}}},
      'total': {'over': {'close': {'line': 'o162.5'}, 'open': {'line': 'o159.5'}}}}
CONSENSUS = {'provider': {'name': 'consensus'}, 'spread': -14.0, 'overUnder': 141.5,
             'homeTeamOdds': {'moneyLine': -1286}, 'awayTeamOdds': {'moneyLine': 754},
             'pointSpread': {'home': {}}}
CORE = [{'provider': {'name': 'ESPN Bet - Live Odds'}, 'spread': 3.5, 'overUnder': 140},
        {'provider': {'name': 'ESPN BET'}, 'spread': 4.5, 'overUnder': 138.5,
         'homeTeamOdds': {'moneyLine': 165, 'open': {'pointSpread': {'american': '+5.5'}}},
         'awayTeamOdds': {'moneyLine': -200},
         'open': {'total': {'american': '135.5'}}}]


def test_draftkings_pickcenter_in_home_margin_convention():
    r = lines.from_pickcenter(DK)
    assert (r['spread_open'], r['spread_close']) == (9.5, 10.5)   # home favored
    assert (r['total_open'], r['total_close']) == (159.5, 162.5)
    assert (r['ml_home'], r['ml_away']) == (-625, 455)


def test_consensus_has_no_opener():
    r = lines.from_pickcenter(CONSENSUS)
    assert r['spread_close'] == 14.0 and r['total_close'] == 141.5
    assert math.isnan(r['spread_open']) and math.isnan(r['total_open'])
    assert r['ml_home'] == -1286


def test_core_api_skips_live_odds_and_reads_opener():
    r = lines.from_core(CORE)
    assert r['source'] == 'core:ESPN BET'
    assert r['spread_close'] == -4.5 and r['spread_open'] == -5.5   # home is the underdog
    assert (r['total_close'], r['total_open']) == (138.5, 135.5)
    assert (r['ml_home'], r['ml_away']) == (165, -200)


def test_historical_falls_back_from_summary_to_core_to_consensus(monkeypatch):
    summaries = {'dk': {'pickcenter': [DK]}, 'old': {'pickcenter': [CONSENSUS]},
                 'mid': {}}
    monkeypatch.setattr(espn, 'summary', lambda gid: summaries[gid])
    monkeypatch.setattr(espn, 'get', lambda url, ttl=None:
                        {'items': CORE} if '/mid/' in url else {'items': []})
    assert lines.historical('dk')['source'] == 'DraftKings'
    assert lines.historical('mid')['source'] == 'core:ESPN BET'
    assert lines.historical('old')['source'] == 'consensus'
    t = lines.table(['dk', 'old'], cache=False)
    assert t['spread_close'] == [10.5, 14.0]


def test_table_caches_finished_games(monkeypatch):
    calls = []
    monkeypatch.setattr(lines, 'historical', lambda gid: calls.append(gid) or
                        dict(lines._empty('DraftKings'), spread_close=float(len(gid))))
    assert lines.table(['a', 'bb'])['spread_close'] == [1.0, 2.0]
    assert lines.table(['bb', 'ccc', 'a'])['spread_close'] == [2.0, 3.0, 1.0]
    assert calls == ['a', 'bb', 'ccc']          # each game looked up once


def test_clean_drops_swapped_and_old_neutral_lines():
    import numpy as np
    hl = {'spread_open': [np.nan] * 4, 'spread_close': [12.0, -12.0, 5.0, 5.0],
          'total_open': [np.nan] * 4, 'total_close': [140.0] * 4,
          'ml_home': [-700, -700, -200, -200], 'ml_away': [500, 500, 170, 170],
          'source': ['consensus', 'DraftKings', 'consensus', 'DraftKings']}
    out, n = lines.clean(hl, neutral=[False, False, True, True])
    # 0: consistent; 1: spread says away favored, moneyline says home: dropped;
    # 2: old consensus source at a neutral site: dropped; 3: modern neutral: kept
    assert [np.isfinite(x) for x in out['spread_close']] == [True, False, False, True]
    assert np.isnan(out['ml_home'][1]) and out['total_close'][1] == 140.0 and n == 2


def test_clean_drops_swapped_openers():
    import numpy as np
    hl = {'spread_open': [-7.5, 2.0, -6.5, 3.0], 'spread_close': [7.5, -1.0, -8.0, 4.0],
          'total_open': [np.nan] * 4, 'total_close': [140.0] * 4,
          'ml_home': [np.nan] * 4, 'ml_away': [np.nan] * 4, 'source': ['DraftKings'] * 4}
    out, _ = lines.clean(hl, neutral=[False, False, False, True])
    # 0: flipped sides and moved 15 pts: dropped; 1: crossed zero by a little: kept;
    # 2: normal move: kept; 3: neutral-site opener: dropped. Closing lines all stay.
    assert [np.isfinite(x) for x in out['spread_open']] == [False, True, True, False]
    assert np.isfinite(out['spread_close']).all()
