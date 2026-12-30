import numpy as np
import pandas as pd

from ncaab_edge import bpi


def _doc(home, mov):
    return {'homeTeam': {'team': {'$ref': 'http://x/seasons/2025/teams/%s?lang=en' % home},
                         'statistics': [{'name': 'teampredmov', 'value': mov},
                                        {'name': 'gameProjection', 'value': 70.0}]}}


def test_parse_home_margin():
    assert bpi.parse(_doc('2184', 5.3), '2184') == 5.3
    assert bpi.parse(_doc('2184', 5.3), '99') == -5.3        # ESPN's home is our away team
    assert np.isnan(bpi.parse({'homeTeam': {'statistics': []}}, '1'))
    assert np.isnan(bpi.parse(None, '1'))


def test_fill_uses_torvik_where_bpi_is_missing():
    out = bpi.fill([3.0, np.nan, np.nan], [2.0, -4.0, np.nan])
    assert out[0] == 3.0 and out[1] == -4.0 and np.isnan(out[2])


def test_history_downloads_only_new_games(tmp_path, monkeypatch):
    monkeypatch.setattr(bpi, 'ARCHIVE', tmp_path / 'bpi.csv')
    pd.DataFrame({'game_id': ['1'], 'bpi': [2.5]}).to_csv(bpi.ARCHIVE, index=False)
    asked = []

    def fake(gid, home):
        asked.append(gid)
        return {'2': (-1.5, True), '3': (np.nan, True), '4': (np.nan, False)}[gid]

    monkeypatch.setattr(bpi, '_fetch', fake)
    meta = pd.DataFrame({'game_id': ['1', '2', '3', '4'], 'home_id': ['h'] * 4,
                         'date': ['2026-01-01'] * 4})
    out = bpi.history(meta, log=lambda *a: None)
    assert sorted(asked) == ['2', '3', '4']
    assert out[0] == 2.5 and out[1] == -1.5 and np.isnan(out[2]) and np.isnan(out[3])
    asked.clear()
    bpi.history(meta, log=lambda *a: None)
    assert asked == ['4']       # 3 had no number (recorded); 4's request failed (retried)
