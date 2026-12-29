"""The NCAA tournament bracket, read from ESPN, and its Monte Carlo simulation.

Once the field is announced, ESPN's scoreboard has every tournament game
with its region and round in a note ("Men's Basketball Championship - South
Region - 1st Round") and each team's seed in its rank. From the first-round
games this builds the bracket, plugs in First Four games for the slots they
feed, and keeps the winners of games already played (as of a date, so a past
tournament can be replayed from any point).

Final Four pairing: taken from the national semifinals once they're set. Before
that, the NCAA's rule is used: the region of the best No. 1 seed plays the
region of the weakest No. 1 seed. ESPN doesn't publish the committee's
overall seed list, so "best" means the model's rating; --semis overrides it.
"""
import re
from datetime import date, timedelta

import numpy as np

from . import espn
from .data import NCAA_TOURNAMENT_ID

SEED_ORDER = [1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15]
ROUNDS = ['R32', 'Sweet 16', 'Elite 8', 'Final 4', 'Final', 'Champion']
_NOTE = re.compile(r'Championship - (?:(\w[\w ]*?) Region - )?(.+)$')


def _note(comp):
    for n in comp.get('notes') or []:
        m = _NOTE.search(n.get('headline', ''))
        if m:
            return m.group(1), m.group(2).strip()
    return None, None


def tournament_games(season, until=None):
    """Every NCAA tournament game of ``season`` (ending year) on ESPN's
    scoreboard: [{'id', 'date', 'region', 'round', 'teams': {tid: seed},
    'names': {tid: name}, 'winner': tid or None}]. Games after ``until``
    count as unplayed."""
    out = []
    day = date(season, 3, 12)
    while day <= date(season, 4, 10):
        events = espn.scoreboard(day) if day <= date.today() + timedelta(days=7) else []
        for ev in events:
            comp = ev['competitions'][0]
            if comp.get('tournamentId') != NCAA_TOURNAMENT_ID:
                continue
            region, rnd = _note(comp)
            teams, names, winner = {}, {}, None
            for c in comp['competitors']:
                tid = c['team'].get('id')
                names[tid] = c['team'].get('location') or c['team'].get('displayName', tid)
                seed = (c.get('curatedRank') or {}).get('current')
                if tid and seed and seed <= 16:
                    teams[tid] = seed
                played = ev['status']['type'].get('completed') and (until is None or day < until)
                if played and c.get('winner'):
                    winner = tid
            out.append({'id': ev['id'], 'date': day, 'region': region, 'round': rnd,
                        'teams': teams, 'names': names, 'winner': winner})
        day += timedelta(days=1)
    return out


class Bracket:
    """64 slots (16 per region, in SEED_ORDER); a slot is a team id, or a
    First Four pair (tid_a, tid_b)."""

    def __init__(self, regions, slots, seeds, results, semis, names=None):
        self.names = names or {}        # tid -> name from ESPN (for teams no longer D1)
        self.regions = regions          # 4 region names, bracket order
        self.slots = slots              # 64 entries
        self.seeds = seeds              # tid -> seed
        self.results = results          # frozenset of (winner, loser) already played
        self.semis = semis              # ((r1, r2), (r3, r4)) region names

    def teams(self):
        out = []
        for s in self.slots:
            out += list(s) if isinstance(s, tuple) else [s]
        return out


def build(games, rating=None, semis=None):
    """Bracket from tournament_games(). ``rating`` (tid -> number) picks the
    Final Four pairing when it isn't known; ``semis`` is "East-South" style."""
    first = [g for g in games if g['round'] == '1st Round']
    if len(first) < 32:
        raise SystemExit('The NCAA tournament field isn\'t on ESPN yet (%d of 32 first-round '
                         'games found). It is announced on Selection Sunday.' % len(first))
    play_in = [g for g in games if g['round'] == 'First Four']
    seeds, results = {}, set()
    for g in games:
        seeds.update(g['teams'])
        if g['winner']:
            loser = [t for t in g['teams'] if t != g['winner']]
            if loser:
                results.add((g['winner'], loser[0]))
    regions = []
    for g in first:
        if g['region'] not in regions:
            regions.append(g['region'])
    slots = {}
    for g in first:
        r = g['region']
        known = sorted(g['teams'].items(), key=lambda kv: kv[1])
        top_seed = known[0][1] if known else None
        if top_seed is None or top_seed > 8:   # only the bottom seed is known? use it
            top_seed = 17 - known[0][1]
        bottom_seed = 17 - top_seed
        top = [t for t, s in known if s == top_seed]
        bottom = [t for t, s in known if s == bottom_seed]
        feeder = [p for p in play_in if p['region'] == r and
                  set(p['teams'].values()) == {bottom_seed}]
        if feeder and (not bottom or bottom[0] in feeder[0]['teams']):
            pair = tuple(feeder[0]['teams'])
            w = feeder[0]['winner']
            bottom_slot = w if w else pair
        else:
            bottom_slot = bottom[0] if bottom else None
        if not top or bottom_slot is None:
            raise SystemExit('Could not read the %s region\'s %d-%d game from ESPN.'
                             % (r, top_seed, bottom_seed))
        slots[(r, top_seed)] = top[0]
        slots[(r, bottom_seed)] = bottom_slot
    if len(regions) != 4:
        raise SystemExit('Expected 4 regions, found %s.' % regions)
    pairing = _semis(games, regions, slots, seeds, rating, semis)
    order = [pairing[0][0], pairing[0][1], pairing[1][0], pairing[1][1]]
    flat = [slots[(r, s)] for r in order for s in SEED_ORDER]
    names = {t: n for g in games for t, n in g.get('names', {}).items()}
    return Bracket(order, flat, seeds, frozenset(results), pairing, names)


def _semis(games, regions, slots, seeds, rating, semis):
    if semis:
        a, b = [x.strip().lower() for x in semis.split('-')]
        names = {r.lower(): r for r in regions}
        if a not in names or b not in names or a == b:
            raise SystemExit('--semis must name two different regions: %s.' % ', '.join(regions))
        rest = [r for r in regions if r.lower() not in (a, b)]
        return (names[a], names[b]), tuple(rest)
    # set by the games themselves once the Final Four teams are known
    region_of = {t: r for (r, _), t in slots.items() if not isinstance(t, tuple)}
    pairs = []
    for g in games:
        if g['round'] == 'Final Four' and len(g['teams']) == 2:
            rs = tuple(region_of.get(t) for t in g['teams'])
            if None not in rs:
                pairs.append(rs)
    if len(pairs) == 2:
        return pairs[0], pairs[1]
    if len(pairs) == 1:
        return pairs[0], tuple(r for r in regions if r not in pairs[0])
    # NCAA rule: best No. 1 seed's region meets the weakest No. 1 seed's region
    ones = sorted(regions, key=lambda r: -(rating or {}).get(slots[(r, 1)], 0))
    return (ones[0], ones[3]), (ones[1], ones[2])


def simulate(br, margin, sigma, sims=10000, seed=None):
    """Probabilities of reaching each round. ``margin(i, j)`` = predicted
    neutral-site margin of team i over team j (team ids). Returns
    (teams, probs[n_teams, len(ROUNDS)])."""
    teams = br.teams()
    idx = {t: k for k, t in enumerate(teams)}
    n = len(teams)
    m = np.zeros((n, n))
    for i, a in enumerate(teams):
        for j, b in enumerate(teams):
            if i < j:
                m[i, j] = margin(a, b)
                m[j, i] = -m[i, j]
    played = {(idx[w], idx[l]) for w, l in br.results if w in idx and l in idx}
    rng = np.random.default_rng(seed)
    reached = np.zeros((n, len(ROUNDS)))

    def game(i, j):
        if (i, j) in played:
            return i
        if (j, i) in played:
            return j
        return i if rng.normal(m[i, j], sigma) > 0 else j

    for _ in range(sims):
        alive = []
        for s in br.slots:
            alive.append(game(idx[s[0]], idx[s[1]]) if isinstance(s, tuple) else idx[s])
        r = 0
        while len(alive) > 1:
            alive = [game(alive[k], alive[k + 1]) for k in range(0, len(alive), 2)]
            reached[alive, r] += 1
            r += 1
    return teams, reached / sims
