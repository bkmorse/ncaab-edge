"""Training (update) and the Predictor used by every command."""
import difflib
import re
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import availability, data, espn, features, model, torvik
from .paths import PROFILES_PATH, ROTATION_PATH


# sports-reference.com style names (common in bracket files from other sources)
# that ESPN spells differently, mapped to ESPN team slugs.
ALIASES = {
    'virginia-commonwealth': 'vcu-rams', 'central-florida': 'ucf-knights',
    'louisiana-state': 'lsu-tigers', 'mississippi': 'ole-miss-rebels',
    'california-irvine': 'uc-irvine-anteaters', 'southern-california': 'usc-trojans',
    'brigham-young': 'byu-cougars', 'nevada-las-vegas': 'unlv-rebels',
    'north-carolina-state': 'nc-state-wolfpack', 'southern-methodist': 'smu-mustangs',
    'texas-christian': 'tcu-horned-frogs', 'alabama-birmingham': 'uab-blazers',
    'connecticut': 'uconn-huskies', 'miami-fl': 'miami-hurricanes',
    'maryland-baltimore-county': 'umbc-retrievers', 'texas-el-paso': 'utep-miners',
    'texas-san-antonio': 'utsa-roadrunners',
    'california-santa-barbara': 'uc-santa-barbara-gauchos',
    'california-davis': 'uc-davis-aggies', 'loyola-il': 'loyola-chicago-ramblers',
    'wisconsin-milwaukee': 'milwaukee-panthers', 'wisconsin-green-bay': 'green-bay-phoenix',
    'illinois-chicago': 'uic-flames', 'st-johns-ny': 'st-johns-red-storm',
    'southern-mississippi': 'southern-miss-golden-eagles',
    'north-carolina-wilmington': 'unc-wilmington-seahawks',
    'north-carolina-greensboro': 'unc-greensboro-spartans',
    'north-carolina-asheville': 'unc-asheville-bulldogs',
    'texas-arlington': 'ut-arlington-mavericks', 'miami-oh': 'miami-oh-redhawks',
    'pennsylvania': 'pennsylvania-quakers', 'pittsburgh': 'pittsburgh-panthers',
    'massachusetts': 'massachusetts-minutemen', 'detroit-mercy': 'detroit-mercy-titans',
    'appalachian-state': 'app-state-mountaineers', 'nebraska-omaha': 'omaha-mavericks',
    'missouri-kansas-city': 'kansas-city-roos', 'arkansas-little-rock': 'little-rock-trojans',
    'louisiana-lafayette': 'louisiana-ragin-cajuns', 'louisiana-monroe': 'ul-monroe-warhawks',
    'southern-illinois-edwardsville': 'siu-edwardsville-cougars',
    'cal-state-long-beach': 'long-beach-state-beach',
}


# --------------------------------------------------------------------------
# Building / loading
# --------------------------------------------------------------------------
def update(log=print):
    season = data.current_season()
    yesterday = date.today() - timedelta(days=1)
    log('Fetching ESPN games for the %d-%d seasons through %s...'
        % (season - 1, season, yesterday))
    games = data.load_games([season - 1, season], yesterday, log)
    log('%d games loaded. Building season-to-date team profiles...' % len(games))
    X, y, meta = features.training_set(games)
    log('Measuring player availability from box scores...')
    players = data.load_players(games, log)
    miss, trackers = availability.replay(games, players)
    teams = games.set_index('game_id').loc[meta['game_id']]
    avail = availability.game_features(miss, meta['game_id'], teams['home_id'],
                                       teams['away_id'])
    pregame = availability.game_features(miss, meta['game_id'], teams['home_id'],
                                         teams['away_id'], guess=True)
    X_pregame = pd.concat([X, pregame], axis=1)
    X = pd.concat([X, avail], axis=1)
    open_line, close_line = historical_lines(meta['game_id'])

    log('\n[Fallback model: ESPN stats only, for games Torvik doesn\'t cover]')
    fallback = model.train(X, y, meta, log)
    fallback['ats'] = model.backtest_ats(X, X_pregame, y, meta, open_line,
                                         close_line, log)

    log('\n[Main model: ESPN stats + Bart Torvik\'s pre-game prediction]')
    tv = torvik.game_feature(games, espn.d1_teams())
    tv = pd.Series(tv.values, index=games['game_id']).reindex(meta['game_id']).values
    log('Torvik predictions matched for %d of %d training games.'
        % (np.isfinite(tv).sum(), len(tv)))
    X['torvik'] = X_pregame['torvik'] = np.nan_to_num(tv)
    bundle = model.train(X, y, meta, log)
    bundle['ats'] = model.backtest_ats(X, X_pregame, y, meta, open_line,
                                       close_line, log)
    bundle['fallback'] = fallback
    availability.rotation_table(trackers).to_csv(ROTATION_PATH, index=False)

    current = games[games['season'] == season]
    if current.empty:  # offseason: fall back to last season's final profiles
        current = games[games['season'] == season - 1]
    prof = features.snapshot(features._team_game_rows(current))
    prof.index.name = 'team_id'
    prof.to_csv(PROFILES_PATH)
    bundle['updated_on'] = date.today().isoformat()
    model.joblib.dump(bundle, model.MODEL_PATH)
    log('Model saved (%d training games, typical miss %.1f pts).'
        % (bundle['n_games'], bundle['sigma']))
    return bundle


def historical_lines(game_ids):
    """Opening/closing DraftKings lines as expected HOME margin (NaN if none)."""
    op, cl = [], []
    for gid in game_ids:
        pc = (espn.summary(gid) or {}).get('pickcenter') or []
        try:
            ps = pc[0]['pointSpread']['home']
            op.append(-float(ps['open']['line']))
            cl.append(-float(ps['close']['line']))
        except (IndexError, KeyError, TypeError, ValueError):
            op.append(np.nan)
            cl.append(np.nan)
    return np.array(op), np.array(cl)


class Predictor:
    def __init__(self, auto_update=True, out=(), back=()):
        bundle = model.load()
        stale = not bundle or bundle.get('updated_on') != date.today().isoformat()
        if stale and auto_update:
            bundle = update()
        elif not bundle:
            sys.exit('No model yet: run `update` first.')
        self.bundle = bundle
        self.cur_ats = bundle.get('fallback', bundle)
        self.profiles = pd.read_csv(PROFILES_PATH, dtype={'team_id': str}) \
            .set_index('team_id')
        self.teams = espn.d1_teams()
        self.rotation = pd.read_csv(ROTATION_PATH, dtype={'team_id': str,
                                                          'player_id': str}) \
            if ROTATION_PATH.exists() else pd.DataFrame(
                columns=['team_id', 'player_id', 'player', 'played_last'])
        self.forced_out = {self._player(n) for n in out}
        self.forced_back = {self._player(n) for n in back}

    def _player(self, name):
        """Player id from a (partial) name among teams' top-3 players."""
        q = name.lower()
        hits = self.rotation[self.rotation['player'].str.lower().str.contains(
            re.escape(q))]
        exact = hits[hits['player'].str.lower() == q]
        if len(exact) == 1:
            hits = exact
        if len(hits) == 1:
            return hits.iloc[0]['player_id']
        if len(hits) > 1:
            raise SystemExit('"%s" matches several players: %s' % (
                name, ', '.join(hits['player'] + ' (' +
                                hits['team_id'].map(self.name) + ')')))
        raise SystemExit('"%s" is not one of any team\'s top-3 players, so the '
                         'model can\'t adjust for him. See `lineup TEAM`.' % name)

    def lineup(self, team_id):
        """Top-3 players with an 'out' flag (auto guess + overrides)."""
        r = self.rotation[self.rotation['team_id'] == team_id].copy()
        auto = ~r['played_last'].astype(bool)
        r['out'] = (auto | r['player_id'].isin(self.forced_out)) & \
            ~r['player_id'].isin(self.forced_back)
        r['why'] = np.where(r['player_id'].isin(self.forced_out), 'you said out',
                   np.where(r['player_id'].isin(self.forced_back), 'you said back',
                   np.where(auto, 'missed last game', '')))
        return r

    def _avail(self, team_ids):
        rows = []
        for tid in team_ids:
            r = self.lineup(tid)
            out = r[r['out']]
            rows.append((len(out), out['value'].clip(lower=0).sum()))
        return np.array(rows, dtype=float).reshape(-1, 2)

    def predict(self, home_ids, away_ids, neutral, use_availability=True,
                torvik_margin=None):
        """Predicted home margins and home win probabilities.

        torvik_margin: Torvik's predicted home margin per game (NaN/None where
        unavailable). Games with one use the main model, others the fallback.
        """
        h = self.profiles.loc[list(home_ids)]
        a = self.profiles.loc[list(away_ids)]
        X = features.matchup_features(h, a, neutral)
        if use_availability:
            d = self._avail(home_ids) - self._avail(away_ids)
        else:
            d = np.zeros((len(X), 2))
        X['d_top3_out'], X['d_value_out'] = d[:, 0], d[:, 1]
        tv = np.full(len(X), np.nan) if torvik_margin is None else \
            np.asarray(torvik_margin, dtype=float)
        self.used_torvik = np.isfinite(tv)
        fb = self.bundle.get('fallback', self.bundle)
        spread = np.zeros(len(X))
        sigma = np.full(len(X), fb['sigma'])
        if (~self.used_torvik).any():
            Xf = X[fb['features']].fillna(0)[~self.used_torvik]
            spread[~self.used_torvik] = fb['model'].predict(Xf)
        if self.used_torvik.any():
            Xm = X.assign(torvik=np.nan_to_num(tv))[self.bundle['features']].fillna(0)
            spread[self.used_torvik] = self.bundle['model'].predict(Xm[self.used_torvik])
            sigma[self.used_torvik] = self.bundle['sigma']
        return spread, norm.cdf(spread / sigma)

    def ats_bundle(self, i=0):
        """Backtest stats matching the model used for game i of last predict."""
        used = getattr(self, 'used_torvik', None)
        if used is not None and len(used) > i and used[i]:
            return self.bundle
        return self.bundle.get('fallback', self.bundle)

    def name(self, team_id, rank=None):
        t = self.teams.get(team_id, {})
        label = t.get('location') or t.get('displayName') or team_id
        return '(%d) %s' % (rank, label) if rank and rank < 99 else label

    def record(self, team_id):
        p = self.profiles.loc[team_id]
        wins = int(round(p['win_pct'] * p['games']))
        return '%d-%d' % (wins, int(p['games']) - wins)

    def resolve(self, query):
        """Find a team id from an abbreviation, slug, or (partial) name."""
        def norm_(s):
            return re.sub(r'[^a-z0-9]+', '-', str(s).lower()).strip('-')
        q = norm_(query)
        q = ALIASES.get(q, q)
        keys = {}
        for tid, t in self.teams.items():
            for field in ('abbreviation', 'slug', 'location', 'displayName',
                          'shortDisplayName'):
                if t.get(field):
                    keys.setdefault(norm_(t[field]), set()).add(tid)
        if q in keys and len(keys[q]) == 1:
            return next(iter(keys[q]))
        close = difflib.get_close_matches(q, keys, n=5, cutoff=0.75)
        ids = {tid for k in close for tid in keys[k]}
        if len(ids) == 1:
            return ids.pop()
        hint = ', '.join(sorted({self.teams[i]['location'] for i in ids})) or \
            'none - try the `teams` command'
        raise SystemExit('Could not identify team "%s". Close matches: %s'
                         % (query, hint))
