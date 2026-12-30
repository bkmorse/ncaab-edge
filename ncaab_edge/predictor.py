"""Training (update) and the Predictor used by every command."""
import difflib
import re
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import availability, bpi, data, espn, features, lines, model, schedule, torvik
from .paths import LAST_GAMES_PATH, PROFILES_PATH, ROTATION_PATH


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
HISTORY_SEASONS = 6
SKIP_SEASONS = {2021}   # COVID season: empty arenas, scrambled schedules


def seasons_to_load(season):
    """The current season plus the previous ones, HISTORY_SEASONS in all."""
    out, s = [], season
    while len(out) < HISTORY_SEASONS:
        if s not in SKIP_SEASONS:
            out.append(s)
        s -= 1
    return sorted(out)


def update(log=print):
    season = data.current_season()
    yesterday = date.today() - timedelta(days=1)
    seasons = seasons_to_load(season)
    log('Fetching ESPN games for the %d-%d seasons through %s...'
        % (seasons[0], seasons[-1], yesterday))
    games = data.load_games(seasons, yesterday, log)
    log('%d games loaded. Building season-to-date team profiles...' % len(games))
    X, y, meta, Xt = features.training_set(games, with_totals=True)
    log('Measuring player availability from box scores...')
    players = data.load_players(games, log)
    miss, trackers = availability.replay(games, players)
    teams = games.set_index('game_id').loc[meta['game_id']]
    avail = availability.game_features(miss, meta['game_id'], teams['home_id'],
                                       teams['away_id'])
    pregame = availability.game_features(miss, meta['game_id'], teams['home_id'],
                                         teams['away_id'], guess=True)
    rest = schedule.game_features(schedule.rest_table(games), meta['game_id'],
                                  teams['home_id'], teams['away_id'])
    X_pregame = pd.concat([X, pregame, rest], axis=1)
    X = pd.concat([X, avail, rest], axis=1)
    log('Reading historical betting lines...')
    hl, dropped = lines.clean(lines.table(meta['game_id']), meta['neutral'].values)
    log('  Left out %d games whose lines look swapped or unreliable (see lines.clean).'
        % dropped)
    for s_ in seasons:
        sel = (meta['season'] == s_).values
        log('  %d season: %d games, closing spread for %d, total %d, moneyline %d' % (
            s_, sel.sum(), np.isfinite(hl['spread_close'][sel]).sum(),
            np.isfinite(hl['total_close'][sel]).sum(), np.isfinite(hl['ml_home'][sel]).sum()))

    log('\n[Fallback model: ESPN stats only, for games Torvik doesn\'t cover]')
    fallback = model.train(X, y, meta, log)
    fallback['ats'] = model.backtest_ats(X, X_pregame, y, meta, hl['spread_open'],
                                         hl['spread_close'], log)
    kinds = data.event_kinds(games).reindex(meta['game_id']).fillna('regular').values
    fb_oof = fallback['ats'].pop('oof')
    fallback['ml'] = _moneyline(fb_oof, y, hl, log)
    # Bracket simulations use this model (hypothetical matchups have no Torvik
    # line), so measure its typical miss in neutral-site postseason games.
    post = np.isin(kinds, ['conf', 'ncaa'])
    fallback['tourney_sigma'] = float(np.sqrt(np.mean((fb_oof[post] - y[post]) ** 2)))

    log('\n[Main model: ESPN stats + Bart Torvik\'s and ESPN BPI\'s pre-game predictions]')
    tv = torvik.game_feature(games, espn.d1_teams())
    tv_total = pd.Series(torvik.game_feature.totals.values, index=games['game_id']) \
        .reindex(meta['game_id']).values.astype(float)
    tv = pd.Series(tv.values, index=games['game_id']).reindex(meta['game_id']).values
    log('Torvik predictions matched for %d of %d training games.'
        % (np.isfinite(tv).sum(), len(tv)))
    X['torvik'] = X_pregame['torvik'] = np.nan_to_num(tv)
    bp = bpi.history(meta.assign(home_id=teams['home_id'].astype(str).values), log)
    X['bpi'] = X_pregame['bpi'] = np.nan_to_num(bpi.fill(bp, tv))
    bundle = model.train(X, y, meta, log)
    bundle['ats'] = model.backtest_ats(X, X_pregame, y, meta, hl['spread_open'],
                                       hl['spread_close'], log)
    oof = bundle['ats'].pop('oof')
    bundle['ml'] = _moneyline(oof, y, hl, log)
    bundle['by_kind'] = model.by_kind(oof, y, kinds, hl['spread_open'], hl['spread_close'],
                                      log, data.KIND_NAME)
    bundle['fallback'] = fallback
    bundle['totals'] = _totals(Xt, meta, tv_total, hl, log)
    bundle['seasons'] = seasons
    availability.rotation_table(trackers).to_csv(ROTATION_PATH, index=False)
    schedule.last_games(games).to_csv(LAST_GAMES_PATH, index=False)

    current = games[games['season'] == season]
    if current.empty:  # offseason: fall back to last season's final profiles
        current = games[games['season'] == season - 1]
    prof = features.snapshot(features._team_game_rows(current))
    prof.index.name = 'team_id'
    prof.to_csv(PROFILES_PATH)
    bundle['updated_on'] = date.today().isoformat()
    model.MODEL_PATH.parent.mkdir(exist_ok=True)
    model.joblib.dump(bundle, model.MODEL_PATH)
    log('\nModel saved (%d training games, typical miss %.1f pts).'
        % (bundle['n_games'], bundle['sigma']))
    return bundle


def _moneyline(oof, y, hl, log):
    sigma = float(np.sqrt(np.mean((oof - y) ** 2)))
    return model.backtest_moneyline(oof, sigma, y, hl['ml_home'], hl['ml_away'], log)


def _totals(Xt, meta, tv_total, hl, log):
    """Over/under models: ESPN-only for every game, plus one with Torvik's
    projected total for games he covers."""
    yt = meta['total'].values.astype(float)
    log('\n[Totals model: ESPN stats only]')
    fb = model.train(Xt, yt, meta, log, augment=False)
    fb['ats'] = model.backtest_totals(Xt, yt, meta, hl['total_open'], hl['total_close'], log)
    has = np.isfinite(tv_total)
    out = {'fallback': fb, 'main': None}
    if has.sum() > 1000:
        log('\n[Totals model: ESPN stats + Torvik\'s projected total (%d games)]' % has.sum())
        Xm = Xt[has].reset_index(drop=True).assign(torvik_total=tv_total[has])
        mm = meta[has].reset_index(drop=True)
        main = model.train(Xm, yt[has], mm, log, augment=False)
        main['ats'] = model.backtest_totals(Xm, yt[has], mm, hl['total_open'][has],
                                            hl['total_close'][has], log)
        out['main'] = main
    return out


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
        self.last_games = pd.read_csv(LAST_GAMES_PATH, dtype=str) \
            .set_index('team_id')['last_date'].to_dict() if LAST_GAMES_PATH.exists() else {}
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

    def rest(self, home_ids, away_ids, day):
        """Rest features for games on ``day``. No difference when day is None
        (hypothetical matchups) or already in the training data (past games
        shown by `daily`; the saved last-game dates only cover the future)."""
        through = date.fromisoformat(self.bundle['trained_through'])
        if day is None or day <= through:
            return schedule.features(np.full(len(home_ids), schedule.MAX_REST),
                                     np.full(len(home_ids), schedule.MAX_REST))
        teams = sorted(set(home_ids) | set(away_ids))
        by_team = dict(zip(teams, schedule.rest_days(teams, day, self.last_games,
                                                     espn.scoreboard, through)))
        return schedule.features([by_team[t] for t in home_ids],
                                 [by_team[t] for t in away_ids])

    def predict(self, home_ids, away_ids, neutral, use_availability=True,
                torvik_margin=None, day=None, bpi_margin=None):
        """Predicted home margins and home win probabilities.

        torvik_margin: Torvik's predicted home margin per game (NaN/None where
        unavailable). Games with one use the main model, others the fallback.
        day: the game date, for rest between games (None = assume equal rest).
        bpi_margin: ESPN BPI's predicted home margin per game, for the main
        model (Torvik's number stands in where it's missing).
        """
        h = self.profiles.loc[list(home_ids)]
        a = self.profiles.loc[list(away_ids)]
        X = features.matchup_features(h, a, neutral)
        if use_availability:
            d = self._avail(home_ids) - self._avail(away_ids)
        else:
            d = np.zeros((len(X), 2))
        X['d_top3_out'], X['d_value_out'] = d[:, 0], d[:, 1]
        r = self.rest(list(home_ids), list(away_ids), day)
        X['d_rest'], X['d_b2b'] = r['d_rest'].values, r['d_b2b'].values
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
            b = tv if bpi_margin is None else bpi.fill(bpi_margin, tv)
            Xm = X.assign(torvik=np.nan_to_num(tv), bpi=np.nan_to_num(b))
            Xm = Xm[self.bundle['features']].fillna(0)
            spread[self.used_torvik] = self.bundle['model'].predict(Xm[self.used_torvik])
            sigma[self.used_torvik] = self.bundle['sigma']
        return spread, norm.cdf(spread / sigma)

    def predict_total(self, home_ids, away_ids, neutral, torvik_total=None):
        """Predicted combined scores, or (None, None) if the saved model has no
        totals model yet. Uses the Torvik version where his total is known."""
        tb = self.bundle.get('totals')
        if not tb:
            return None, None
        h = self.profiles.loc[list(home_ids)]
        a = self.profiles.loc[list(away_ids)]
        X = features.total_features(h, a, neutral, features.league_ortg(self.profiles))
        tt = np.full(len(X), np.nan) if torvik_total is None else \
            np.asarray(torvik_total, dtype=float)
        used = np.isfinite(tt) & (tb.get('main') is not None)
        out = np.zeros(len(X))
        fb = tb['fallback']
        if (~used).any():
            out[~used] = fb['model'].predict(X[fb['features']][~used])
        if used.any():
            main = tb['main']
            Xm = X.assign(torvik_total=np.nan_to_num(tt))
            out[used] = main['model'].predict(Xm[main['features']][used])
        return out, used

    def totals_bundle(self, used_torvik):
        tb = self.bundle.get('totals') or {}
        return tb.get('main') if used_torvik and tb.get('main') else tb.get('fallback')

    def ml_calibration(self, used_torvik):
        """Moneyline backtest (trust k and returns) for the model used."""
        b = self.bundle if used_torvik else self.bundle.get('fallback', self.bundle)
        return b.get('ml')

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
