from datetime import date

import numpy as np

from ncaab_edge import bracket, data

REGIONS = ['South', 'West', 'East', 'Midwest']


def _games(first_four_played=False):
    """A full first round: team ids are '<region letter><seed>'."""
    games = []
    for r in REGIONS:
        for top in range(1, 9):
            bottom = 17 - top
            teams = {'%s%d' % (r[0], top): top}
            if r == 'South' and bottom == 16:
                # a First Four slot: the play-in winner fills the first-round game
                teams['S16a' if first_four_played else 'TBD'] = 16
                if not first_four_played:
                    teams.pop('TBD')
            else:
                teams['%s%d' % (r[0], bottom)] = bottom
            games.append({'region': r, 'round': '1st Round', 'teams': teams,
                          'names': {}, 'winner': None, 'date': date(2025, 3, 20)})
    games.append({'region': 'South', 'round': 'First Four', 'teams': {'S16a': 16, 'S16b': 16},
                  'names': {}, 'winner': 'S16a' if first_four_played else None,
                  'date': date(2025, 3, 18)})
    return games


def test_build_places_seeds_and_first_four():
    rating = {'S1': 30, 'W1': 25, 'E1': 20, 'M1': 10}
    br = bracket.build(_games(), rating=rating)
    assert br.semis == (('South', 'Midwest'), ('West', 'East'))   # best 1 vs weakest 1
    assert br.slots[:2] == ['S1', ('S16a', 'S16b')]               # play-in pair in the slot
    assert br.slots[2:4] == ['S8', 'S9'] and len(br.slots) == 64
    played = bracket.build(_games(True), rating=rating)
    assert played.slots[1] == 'S16a' and ('S16a', 'S16b') in played.results


def test_semis_override():
    br = bracket.build(_games(), semis='east-south')
    assert br.semis == (('East', 'South'), ('West', 'Midwest'))
    assert br.regions == ['East', 'South', 'West', 'Midwest']


def test_simulate_respects_results_and_ratings():
    br = bracket.build(_games(True), rating={})
    strength = {t: (17 - int(t[1:3].rstrip('ab'))) for t in br.teams()}
    strength['M16'] = 100                                          # a monster 16 seed
    teams, probs = bracket.simulate(br, lambda a, b: strength[a] - strength[b], sigma=1.0,
                                    sims=300, seed=0)
    p = dict(zip(teams, probs[:, -1]))
    assert p['M16'] == 1.0 and np.isclose(probs.sum(axis=0)[-1], 1.0)
    assert 'S16b' not in teams                                    # lost its play-in game
    br2 = bracket.build(_games(False), rating={})                  # play-in not played yet
    t2, p2 = bracket.simulate(br2, lambda a, b: 0.0, sigma=1.0, sims=400, seed=0)
    r32 = dict(zip(t2, p2[:, 0]))
    assert 0.1 < r32['S16a'] < 0.4 and abs(r32['S16a'] + r32['S16b'] + r32['S1'] - 1) < 1e-9


def test_event_kind():
    def ev(tid=None, stype=2, kind='STD', neutral=False, month='01'):
        return {'date': '2025-%s-10T00:00Z' % month, 'season': {'type': stype},
                'competitions': [{'tournamentId': tid, 'type': {'abbreviation': kind},
                                  'neutralSite': neutral}]}
    assert data.event_kind(ev(22, 3, 'TRNMNT', True, '03')) == 'ncaa'
    assert data.event_kind(ev(None, 3, 'TRNMNT', True, '03')) == 'other_post'
    assert data.event_kind(ev(5, 2, 'TRNMNT', True, '03')) == 'conf'
    assert data.event_kind(ev(None, 2, 'TRNMNT', True, '11')) == 'neutral_reg'   # Maui etc.
    assert data.event_kind(ev()) == 'regular'


def test_box_score_check():
    import pandas as pd
    g = pd.DataFrame({'home_fgm': [30, 30], 'home_tpm': [8, 8], 'home_ftm': [10, 10],
                      'home_pts': [78, 90], 'away_fgm': [25, 25], 'away_tpm': [5, 5],
                      'away_ftm': [12, 12], 'away_pts': [67, 67]})
    assert list(data.box_score_ok(g)) == [True, False]
