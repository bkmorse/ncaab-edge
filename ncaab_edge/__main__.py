"""NCAAB predictor command line.

    python -m ncaab_edge update
    python -m ncaab_edge daily [--date YYYY-MM-DD]
    python -m ncaab_edge matchup HOME AWAY [--neutral]
    python -m ncaab_edge rankings [--top N]
    python -m ncaab_edge tournament BRACKET.csv [-n SIMS]
    python -m ncaab_edge teams [SEARCH]
    python -m ncaab_edge lineup TEAM

Global options --out "Player" / --back "Player" (repeatable) override the
automatic guess of which top players are unavailable.
"""
import argparse
import json
import difflib
import re
import sys
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import availability, bets, data, espn, features, model, odds, torvik

PROFILES_PATH = data.DATA_DIR / 'profiles.csv'
ROTATION_PATH = data.DATA_DIR / 'rotation.csv'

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


def fmt_pct(p):
    return '%4.1f%%' % (100 * p)


VALUE_EDGE = 3.0  # pts of disagreement with the line worth flagging


def market_line(comp):
    """(current, opening) point spread for the HOME team, e.g. -3.5 = home
    favored by 3.5. None when ESPN has no line."""
    odds = (comp.get('odds') or [None])[0]
    if not odds or odds.get('spread') is None:
        return None, None
    try:
        opening = float(odds['pointSpread']['home']['open']['line'])
    except (KeyError, TypeError, ValueError):
        opening = None
    return float(odds['spread']), opening


SHORT_BOOK = {'DraftKings': 'DK', 'FanDuel': 'FD', 'BetOnline.ag': 'BOL'}


def american_to_profit(price):
    """Profit per 1 unit staked at American odds (-110 -> 0.909)."""
    price = float(price) if price is not None else -110.0
    return 100.0 / -price if price < 0 else price / 100.0


def break_even(price):
    return 1.0 / (1.0 + american_to_profit(price))


def dk_prices(comp):
    """(home, away) DraftKings spread prices from an ESPN competition."""
    o = (comp.get('odds') or [{}])[0]
    out = []
    for side in ('home', 'away'):
        price = o.get(side + 'TeamOdds', {}).get('spreadOdds')
        if price is None:
            try:
                price = float(o['pointSpread'][side]['close']['odds'])
            except (KeyError, TypeError, ValueError):
                price = None
        out.append(price)
    return out


def all_lines(event_id, comp, book_odds):
    """[(book, home_line, home_price, away_price)]: DraftKings via ESPN plus
    The Odds API books. Prices default to -110 when unknown."""
    out = []
    cur, _ = market_line(comp)
    if cur is not None:
        out.append(('DraftKings', cur, *dk_prices(comp)))
    for book, (line, hp, ap) in sorted(book_odds.get(event_id, {}).items()):
        if book != 'DraftKings':
            out.append((book, line, hp, ap))
    return out


def best_line(pred, spread, lines):
    """Pick the book with the best expected value on the model's side.

    Expected win rate per edge size comes from the backtest against closing
    lines (current lines are closer to closing than opening). Returns a dict
    or None; books whose line flips the model to the other side are skipped.
    """
    if not lines:
        return None
    consensus = np.mean([spread + l for _, l, _, _ in lines])
    home_side = consensus >= 0
    best = None
    for book, line, hp, ap in lines:
        edge = spread + line
        if (edge >= 0) != home_side:
            continue
        price = hp if home_side else ap
        rate, _ = model.cover_rate(pred.cur_ats, edge, line, 'close')
        rate = rate if rate is not None else 0.5
        ev = rate * american_to_profit(price) - (1 - rate)
        cand = {'book': book, 'line': line, 'edge': edge, 'price': price,
                'rate': rate, 'ev': ev, 'break_even': break_even(price)}
        if best is None or ev > best['ev'] or \
           (ev == best['ev'] and abs(edge) > abs(best['edge'])):
            best = cand
    return best


def fmt_price(price):
    return '%+d' % float(price) if price is not None else '-110?'


def fmt_line(name, home_line):
    """'Syracuse -2.5' style, from the home team's spread."""
    return 'PK' if home_line == 0 else '%s %+g' % (name, home_line)


def bet_view(pred, spread, home_line, hname, aname):
    """(edge in pts toward home, side the model likes)."""
    edge = spread + home_line  # >0: home covers by this much on average
    if edge >= 0:
        return edge, '%s %+g' % (hname, home_line)
    return edge, '%s %+g' % (aname, -home_line)


def hist(pred, edge):
    """'55% at open / 52% at close' from the backtest for this edge size."""
    o, _ = model.ats_rate(pred.cur_ats, edge, 'open')
    c, _ = model.ats_rate(pred.cur_ats, edge, 'close')
    if o is None:
        return 'no backtest yet: run update'
    return 'historically %.0f%% if bet at the opener, %.0f%% at the close' % (100 * o, 100 * c)


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------
def cmd_daily(args, pred):
    day = date.fromisoformat(args.date) if args.date else date.today()
    rows = []
    for event in espn.scoreboard(day):
        comp = event['competitions'][0]
        sides = {c['homeAway']: c for c in comp['competitors']}
        h, a = sides.get('home'), sides.get('away')
        if not h or not a:
            continue
        hid, aid = h['team']['id'], a['team']['id']
        if hid not in pred.profiles.index or aid not in pred.profiles.index:
            continue
        rows.append((event, comp, h, a, hid, aid))
    if not rows:
        print('No D1 games found for %s.' % day)
        return
    tv_map = torvik.upcoming(day, [r[0] for r in rows], pred.teams)
    tv = [tv_map.get(r[0]['id'], np.nan) for r in rows]
    spreads, probs = pred.predict([r[4] for r in rows], [r[5] for r in rows],
                                  [bool(r[1].get('neutralSite')) for r in rows],
                                  torvik_margin=tv)
    used_tv = pred.used_torvik.copy()
    book_odds = odds.lines([day]) if day >= date.today() else {}
    print('Predictions for %s  (model: %s, trained through %s)\n'
          % (day, pred.bundle['name'], pred.bundle['trained_through']))
    correct = finished = 0
    for i, ((event, comp, h, a, hid, aid), spread, p) in enumerate(zip(rows, spreads, probs)):
        pred.cur_ats = pred.bundle if used_tv[i] else pred.bundle.get('fallback', pred.bundle)
        hname = pred.name(hid, h.get('curatedRank', {}).get('current'))
        aname = pred.name(aid, a.get('curatedRank', {}).get('current'))
        sep = 'vs' if comp.get('neutralSite') else 'at'
        winner, margin, wp = (hname, spread, p) if spread >= 0 \
            else (aname, -spread, 1 - p)
        line = '%-48s => %-24s by %4.1f  (%s)' % (
            '%s %s %s' % (aname, sep, hname), winner, margin, fmt_pct(wp))
        lines = all_lines(event['id'], comp, book_odds)
        best = best_line(pred, spread, lines)
        if best and not event['status']['type'].get('completed'):
            _, side = bet_view(pred, spread, best['line'], hname, aname)
            if args.value and abs(best['edge']) < args.value:
                continue
            line += '  | home %s' % ' '.join('%s %s' % (SHORT_BOOK.get(b, b[:3]),
                                                     '%+g' % l if l else 'PK')
                                             for b, l, _, _ in lines)
            line += '  best: %s %s @%s (edge %.1f)%s' % (
                side, fmt_price(best['price']), SHORT_BOOK.get(best['book'], best['book']),
                abs(best['edge']), '  VALUE' if abs(best['edge']) >= VALUE_EDGE else '')
        elif args.value:
            continue
        status = event['status']['type']
        if status.get('completed'):
            hs, as_ = int(h['score']), int(a['score'])
            right = (hs > as_) == (spread >= 0)
            finished += 1
            correct += right
            line += '   final %d-%d %s' % (max(hs, as_), min(hs, as_),
                                         'OK' if right else 'MISS')
        elif status.get('state') == 'in':
            line += '   live: %s' % status.get('shortDetail', '')
        outs = ['%s (%s)' % (r.player, pred.teams[r.team_id]['abbreviation'])
                for tid in (aid, hid) for r in pred.lineup(tid).itertuples() if r.out]
        if outs and not status.get('completed'):
            line += '   OUT: ' + ', '.join(outs)
        print(line)
    if finished:
        print('\nCompleted games: %d/%d picked correctly.' % (correct, finished))
    print('\nLines are the home team\'s spread (-3.5 = home favored by 3.5). '
          'DK = DraftKings (via ESPN)%s.' % (', FD = FanDuel, BOL = BetOnline (via The Odds API)'
                                         if odds.api_key() else '; set ODDS_API_KEY for FanDuel/BetOnline'))
    if not any(r[0]['id'] in book_odds or market_line(r[1])[0] is not None for r in rows):
        print('No lines posted yet for %s. Check back later (BetOnline usually posts first).' % day)
    print('best = the book with the best expected value on the model\'s side '
          '(line and price).')
    print('VALUE = model disagrees by %.0f+ pts; %s (break-even 52.4%%). '
          'Lines sharpen toward tip-off: run this when lines first post.'
          % (VALUE_EDGE, hist(pred, 4)))
    print('OUT = top-3 player assumed unavailable (missed last game). '
          'Override with --out/--back.')


def print_lineup(pred, tid, tname):
    r = pred.lineup(tid)
    if r.empty:
        print('%s: no player data yet' % tname)
        return
    print('%s top players: %s' % (tname, ', '.join(
        '%s %s%s' % (p.player, 'OUT' if p.out else 'in',
                     ' (%s)' % p.why if p.why else '') for p in r.itertuples())))


def parse_line(pred, text, hid, aid):
    """'FSU +2.5' / 'syracuse -2.5' / 'Florida State pk' -> home team's spread."""
    m = re.match(r'^\s*(.+?)\s+([+-]?\d+(?:\.\d+)?|pk|PK|even)\s*$', text)
    if not m:
        raise SystemExit('Could not read line "%s". Use e.g. --line "FSU +2.5".' % text)
    tid = pred.resolve(m.group(1))
    num = 0.0 if m.group(2).lower() in ('pk', 'even') else float(m.group(2))
    if tid == hid:
        return num
    if tid == aid:
        return -num
    raise SystemExit('"%s" is not in this game.' % m.group(1))


def print_book_line(pred, text, hid, aid, spread, hname, aname):
    label, _, line_text = text.partition(':') if ':' in text else ('Your line', '', text)
    home_line = parse_line(pred, line_text, hid, aid)
    edge, side = bet_view(pred, spread, home_line, hname, aname)
    print('%s: %s -> model edge %.1f pts, lean %s' % (
        label.strip(), fmt_line(hname, home_line), abs(edge), side))
    print('  Edges this size: %s (break-even 52.4%% at -110).' % hist(pred, edge))


def find_game(hid, aid, days=4):
    """(date, event) for home hid vs away aid in the next few days, or None."""
    for k in range(days):
        day = date.today() + timedelta(days=k)
        for event in espn.scoreboard(day):
            ids = {c['homeAway']: c['team']['id']
                   for c in event['competitions'][0]['competitors']}
            if ids.get('home') == hid and ids.get('away') == aid:
                return day, event
    return None


def print_market(pred, hid, aid, spread, hname, aname):
    """Compare to the betting line if the game is on the next few days' slate."""
    for k in range(4):
        day = date.today() + timedelta(days=k)
        for event in espn.scoreboard(day):
            comp = event['competitions'][0]
            ids = {c['homeAway']: c['team']['id'] for c in comp['competitors']}
            if ids.get('home') != hid or ids.get('away') != aid:
                continue
            cur, opening = market_line(comp)
            if cur is None:
                print('DraftKings: no line posted yet (%s).' % day)
            else:
                edge, side = bet_view(pred, spread, cur, hname, aname)
                print('DraftKings (%s): %s' % (day, fmt_line(hname, cur)), end='')
                if opening is not None and opening != cur:
                    print('   (opened %s; moved %.1f pts toward %s)' % (
                        fmt_line(hname, opening), abs(cur - opening),
                        hname if cur < opening else aname), end='')
                pr = dk_prices(comp)[0 if edge >= 0 else 1]
                print(' -> edge %.1f, lean %s (%s, break-even %.1f%%)'
                      % (abs(edge), side, fmt_price(pr), 100 * break_even(pr)))
                if opening is not None and (cur - opening) * edge < 0 and \
                   abs(cur - opening) >= 2:
                    print('  Note: the line moved %.1f pts AWAY from the model. That '
                          'often means news the model lacks (injury, lineup).'
                          % abs(cur - opening))
            book_odds = odds.lines([day])
            opened = odds.first_seen()
            for book, (bl, hp, ap) in sorted(book_odds.get(event['id'], {}).items()):
                e, sd = bet_view(pred, spread, bl, hname, aname)
                pr = hp if e >= 0 else ap
                first = opened.get((event['id'], book))
                print('%s: %s%s -> edge %.1f, lean %s (%s, break-even %.1f%%)' % (
                    book, fmt_line(hname, bl),
                    ('   first seen %s' % fmt_line(hname, first))
                    if first is not None and first != bl else '', abs(e), sd,
                    fmt_price(pr), 100 * break_even(pr)))
            lines = all_lines(event['id'], comp, book_odds)
            best = best_line(pred, spread, lines)
            if best:
                side = bet_view(pred, spread, best['line'], hname, aname)[1]
                print('%s: %s %s at %s. Backtest win rate for this edge: %.1f%% '
                      'vs %.1f%% needed -> expected %+.1f%% per bet.' % (
                          'Best bet' if best['ev'] > 0 else 'No bet (best available)',
                          side, fmt_price(best['price']), best['book'],
                          100 * best['rate'], 100 * best['break_even'], 100 * best['ev']))
                print('  (%s)' % hist(pred, best['edge']))
            if not odds.api_key():
                print('(Set ODDS_API_KEY to also see FanDuel and BetOnline.)')
            print()
            return


def resolve_bet(pred, text, vs=None, on=None):
    """Find the game for a bet like "SYR -2" and the model's view of it."""
    m = re.match(r'^\s*(.+?)\s+([+-]?\d+(?:\.\d+)?|pk|PK|even)\s*$', text)
    if not m:
        raise SystemExit('Write each bet as team and spread, e.g. "SYR -2" or "FSU +2.5".')
    tid = pred.resolve(m.group(1))
    line = 0.0 if m.group(2).lower() in ('pk', 'even') else float(m.group(2))
    opp = pred.resolve(vs) if vs else None
    start = date.fromisoformat(on) if on else date.today()
    days = [start] if on else [start + timedelta(days=k) for k in range(5)]
    found = None
    for day in days:
        for event in espn.scoreboard(day):
            comp = event['competitions'][0]
            ids = {c['homeAway']: c['team']['id'] for c in comp['competitors']}
            if tid in ids.values() and (opp is None or opp in ids.values()):
                found = (day, event, ids)
                break
        if found:
            break
    if not found:
        raise SystemExit('No %s game found %s. Use --date YYYY-MM-DD (and --vs TEAM).'
                         % (pred.name(tid), 'on %s' % on if on else 'in the next 5 days'))
    day, event, ids = found
    comp = event['competitions'][0]
    hid, aid = ids['home'], ids['away']
    team_home = tid == hid
    neutral = bool(comp.get('neutralSite'))
    leg = {'game_id': event['id'], 'game_date': day.isoformat(), 'team_id': tid,
           'opp_id': aid if team_home else hid, 'team_home': int(team_home),
           'neutral': int(neutral), 'line': line, 'model_margin': '', 'edge': '',
           'model': ''}
    if event['status']['type'].get('state') != 'pre':
        print('Note: %s has already started, so no model edge is recorded.' % event['name'])
    elif hid in pred.profiles.index and aid in pred.profiles.index:
        tv = torvik.upcoming(day, [event], pred.teams).get(event['id'], np.nan)
        sp, _ = pred.predict([hid], [aid], [neutral], torvik_margin=[tv])
        margin = sp[0] if team_home else -sp[0]
        leg.update(model_margin='%.1f' % margin, edge='%.1f' % (margin + line),
                   model='espn+torvik' if pred.used_torvik[0] else 'espn')
    return leg


def describe_leg(pred, leg):
    sep = 'vs' if str(leg['neutral']) == '1' else ('vs' if str(leg['team_home']) == '1' else 'at')
    return '%s %+g %s %s' % (pred.name(leg['team_id']), float(leg['line']), sep,
                             pred.name(leg['opp_id']))


def print_model_view(pred, leg):
    if leg['edge'] == '':
        return
    margin, edge = float(leg['model_margin']), float(leg['edge'])
    print('  Model: %s by %.1f -> edge %+.1f pts for your side.%s' % (
        pred.name(leg['team_id']) if margin >= 0 else pred.name(leg['opp_id']),
        abs(margin), edge, '  (model is on the OTHER side)' if edge < 0 else ''))


def cmd_picks(args, pred):
    """Top N bets for a date, ranked by backtested expected value."""
    day = date.fromisoformat(args.date) if args.date else date.today()
    rows = []
    for event in espn.scoreboard(day):
        comp = event['competitions'][0]
        sides = {c['homeAway']: c for c in comp['competitors']}
        if set(sides) != {'home', 'away'} or event['status']['type'].get('state') != 'pre':
            continue  # skip games already started or finished
        hid, aid = sides['home']['team']['id'], sides['away']['team']['id']
        if hid in pred.profiles.index and aid in pred.profiles.index:
            rows.append((event, comp, hid, aid))
    if not rows:
        print('No upcoming D1 games with data on %s.' % day)
        return
    book_odds = odds.lines([day])
    tv_map = torvik.upcoming(day, [r[0] for r in rows], pred.teams)
    tv = [tv_map.get(r[0]['id'], np.nan) for r in rows]
    neutral = [bool(r[1].get('neutralSite')) for r in rows]
    spreads, _ = pred.predict([r[2] for r in rows], [r[3] for r in rows], neutral,
                              torvik_margin=tv)
    used_tv = pred.used_torvik.copy()
    healthy, _ = pred.predict([r[2] for r in rows], [r[3] for r in rows], neutral,
                              use_availability=False, torvik_margin=tv)
    cands = []
    for i, (event, comp, hid, aid) in enumerate(rows):
        pred.cur_ats = pred.bundle if used_tv[i] else pred.bundle.get('fallback', pred.bundle)
        lines = all_lines(event['id'], comp, book_odds)
        best = best_line(pred, spreads[i], lines)
        if not best or best['ev'] <= 0 or abs(best['edge']) < args.min_edge:
            continue
        hname, aname = pred.name(hid), pred.name(aid)
        _, side = bet_view(pred, spreads[i], best['line'], hname, aname)
        home_side = best['edge'] >= 0
        flags, major = [], False
        cur, opening = market_line(comp)
        if cur is not None and opening is not None:
            # home_line rising = market moving toward the away team
            against = (opening - cur) if home_side else (cur - opening)
            if against <= -1.5:
                flags.append('line moved %.1f pts AGAINST this side since opening' % -against)
                major = major or against <= -2
            elif against >= 1.5:
                flags.append('line moved %.1f pts toward this side since opening (good sign)' % against)
        h_edge = healthy[i] + best['line']
        if (h_edge >= 0) != home_side or abs(h_edge) < 3 <= abs(best['edge']):
            outs = ['%s (%s)' % (r.player, pred.teams[r.team_id]['abbreviation'])
                    for tid in (hid, aid) for r in pred.lineup(tid).itertuples() if r.out]
            flags.append('edge depends on %s being out (%.1f pts if everyone plays)'
                         % (', '.join(outs) or 'absences', abs(h_edge) if (h_edge >= 0) == home_side else -abs(h_edge)))
            major = True
        if np.isfinite(tv[i]):
            tv_edge = tv[i] + best['line']
            flags.append('Torvik agrees' if (tv_edge >= 0) == home_side
                         else 'Torvik disagrees (alone he\'d take the other side)')
        if abs(best['line']) >= 20:
            flags.append('big spread: backtests are thinner and noisier here')
        team = side.rsplit(' ', 1)[0]
        cands.append({'major': major, 'ev': best['ev'], 'best': best, 'side': side,
                      'team': team, 'game': '%s %s %s' % (aname, 'vs' if neutral[i] else 'at', hname),
                      'margin': spreads[i], 'hname': hname, 'aname': aname, 'flags': flags,
                      'model': 'ESPN+Torvik' if used_tv[i] else 'ESPN only'})
    cands.sort(key=lambda c: (c['major'], -c['ev']))
    picks = [c for c in cands if not c['major']][:args.n]
    if len(picks) < args.n and args.include_flagged:
        picks += [c for c in cands if c['major']][:args.n - len(picks)]
    print('Top %d bets for %s (ranked by backtested expected value; %d games with a '
          '%g+ pt edge and positive EV)\n' % (args.n, day, len(cands), args.min_edge))
    if not picks:
        print('Nothing qualifies. Lines may not be posted yet, or no edge is big enough.')
    for k, c in enumerate(picks, 1):
        b = c['best']
        fav = c['hname'] if c['margin'] >= 0 else c['aname']
        print('%d. %s %s @ %s   (%s)' % (k, c['side'], fmt_price(b['price']), b['book'], c['game']))
        print('   Model (%s): %s by %.1f -> edge %.1f pts | est. cover %.1f%% vs %.1f%% '
              'needed | EV %+.1f%% per bet' % (c['model'], fav, abs(c['margin']), abs(b['edge']),
                                               100 * b['rate'], 100 * b['break_even'], 100 * b['ev']))
        for f in c['flags']:
            print('   - %s' % f)
        print('   log: ./ncaab bet "%s" --price %s --book %s --stake 1\n' % (
            c['side'], fmt_price(b['price']), b['book'].replace('.ag', '')))
    skipped = [c for c in cands if c['major'] and c not in picks]
    if skipped:
        print('Left out (positive EV but a warning sign; --include-flagged to allow):')
        for c in skipped[:5]:
            print('  - %s %s @ %s (EV %+.1f%%): %s' % (
                c['side'], fmt_price(c['best']['price']), c['best']['book'], 100 * c['ev'],
                '; '.join(f for f in c['flags'] if 'AGAINST' in f or 'depends' in f)))
        print()
    print('Est. cover = backtest win rate for this edge and spread size vs closing lines '
          '(conservative; earlier lines did better). Expect about 4 in 10 to lose.')


def cmd_bet(args, pred):
    """Log a bet: ./ncaab bet "SYR -2" --price -109 --book BetOnline --stake 20"""
    leg = resolve_bet(pred, args.bet, args.vs, args.date)
    b = bets.add(price=args.price, stake=args.stake, book=args.book or '',
                 note=args.note or '', kind='single', **leg)
    print('Logged bet #%s: %s (%s) at %s, stake %g, on %s.' % (
        b['id'], describe_leg(pred, leg), fmt_price(args.price),
        args.book or 'unknown book', args.stake, leg['game_date']))
    print_model_view(pred, leg)


def cmd_parlay(args, pred):
    """Log a parlay: ./ncaab parlay "A +3" "B -2" --book FanDuel --stake 5"""
    if len(args.legs) < 2:
        raise SystemExit('A parlay needs at least 2 legs.')
    leg_prices = [float(p) for p in args.leg_prices.split(',')] if args.leg_prices else None
    if leg_prices and len(leg_prices) != len(args.legs):
        raise SystemExit('--leg-prices needs one price per leg.')
    book_odds = odds.lines(sorted({date.today() + timedelta(days=k) for k in range(5)}))
    legs = []
    for i, text in enumerate(args.legs):
        leg = resolve_bet(pred, text)
        if leg_prices:
            leg['price'] = leg_prices[i]
        else:  # this book's current price for the leg, if The Odds API has it
            book = next((b for b in book_odds.get(leg['game_id'], {})
                         if args.book and args.book.lower().replace('.ag', '') in b.lower()), None)
            leg['price'] = -110.0
            if book:
                line, hp, ap = book_odds[leg['game_id']][book]
                team_line = line if str(leg['team_home']) == '1' else -line
                if abs(team_line - float(leg['line'])) < 0.01:
                    leg['price'] = float(hp if str(leg['team_home']) == '1' else ap)
        legs.append(leg)
    price = args.price if args.price is not None else bets.parlay_price(
        [l['price'] for l in legs])
    last = max(l['game_date'] for l in legs)
    b = bets.add(kind='parlay', legs=json.dumps(legs), game_date=last, price=price,
                 stake=args.stake, book=args.book or '', note=args.note or '',
                 game_id='', team_id=legs[0]['team_id'], opp_id=legs[0]['opp_id'],
                 team_home=legs[0]['team_home'], line=0, edge='')
    print('Logged parlay #%s: %d legs at %s, %s, stake %g:' % (
        b['id'], len(legs), args.book or 'unknown book', fmt_price(price), args.stake))
    for leg in legs:
        print('  - %s (%s)' % (describe_leg(pred, leg), fmt_price(leg['price'])))
        print_model_view(pred, leg)
    if args.price is None:
        print('  Parlay price computed from the leg prices; pass --price if the '
              'book quoted something different.')


def cmd_bets(args, pred):
    if args.delete:
        bets.delete(args.delete)
        print('Deleted bet #%s.' % args.delete)
        return
    n = bets.settle()
    if n:
        print('Settled %d bet(s) from final scores.\n' % n)
    rows = bets.load()
    if not rows:
        print('No bets logged yet. Example: ./ncaab bet "FSU +2" --price -109 '
              '--book BetOnline --stake 20')
        return
    shown = rows if args.all else rows[-args.last:]
    print('%-4s %-10s %-30s %-10s %6s %6s %6s %-7s %8s %6s' % (
        'ID', 'Date', 'Bet', 'Book', 'Price', 'Stake', 'Edge', 'Result', 'Profit', 'CLV'))
    for r in shown:
        if r.get('kind') == 'parlay':
            legs = json.loads(r['legs'])
            bet = '%d-leg parlay' % len(legs)
            result = r['status'].upper() if r['status'] != 'open' else 'open'
            done = [l for l in legs if l.get('status', 'open') != 'open']
            if r['status'] == 'open' and done:
                result += ' %d/%d' % (sum(l['status'] == 'won' for l in done), len(legs))
            print('%-4s %-10s %-30s %-10s %6s %6s %6s %-13s %8s %6s' % (
                r['id'], r['game_date'], bet, (r['book'] or '-')[:10], fmt_price(r['price']),
                r['stake'], '-', result, r['profit'] or '-', r['clv'] or '-'))
            for l in legs:
                st = l.get('status', 'open')
                print('%-4s %-10s   - %-26s %-10s %6s %6s %6s %-13s' % (
                    '', '', describe_leg(pred, l)[:26], '', fmt_price(l['price']), '',
                    l.get('edge') or '-', st.upper() + (' %s-%s' % (l['team_pts'], l['opp_pts'])
                                                       if st != 'open' else '')))
            continue
        team, opp = pred.name(r['team_id']), pred.name(r['opp_id'])
        sep = 'vs' if r['team_home'] == '1' or r.get('neutral') == '1' else '@'
        bet = '%s %+g %s %s' % (team, float(r['line']), sep, opp)
        result = r['status'].upper() if r['status'] != 'open' else 'open'
        if r['status'] != 'open' and r['team_pts']:
            result += ' %s-%s' % (r['team_pts'], r['opp_pts'])
        print('%-4s %-10s %-30s %-10s %6s %6s %6s %-13s %8s %6s' % (
            r['id'], r['game_date'], bet[:30], (r['book'] or '-')[:10], fmt_price(r['price']),
            r['stake'], r['edge'] or '-', result, r['profit'] or '-', r['clv'] or '-'))
    summarize(rows)


def summarize(rows):
    done = [r for r in rows if r['status'] in ('won', 'lost', 'push')]
    if not done:
        print('\nNo settled bets yet.')
        return

    def line(label, rs):
        if not rs:
            return
        w = sum(r['status'] == 'won' for r in rs)
        l = sum(r['status'] == 'lost' for r in rs)
        p = sum(r['status'] == 'push' for r in rs)
        staked = sum(float(r['stake']) for r in rs)
        prof = sum(float(r['profit']) for r in rs)
        clv = [float(r['clv']) for r in rs if r['clv']]
        beat = sum(c > 0 for c in clv)
        print('  %-22s %3d-%d-%d  win %5.1f%%  staked %8.2f  profit %+8.2f  ROI %+6.1f%%  '
              'avg CLV %s  beat close %s' % (
                  label, w, l, p, 100 * w / max(w + l, 1), staked, prof,
                  100 * prof / staked if staked else 0,
                  '%+.2f' % (sum(clv) / len(clv)) if clv else '  -  ',
                  '%d/%d' % (beat, len(clv)) if clv else '-'))

    singles = [r for r in done if r.get('kind') != 'parlay']
    parlays = [r for r in done if r.get('kind') == 'parlay']
    print('\nSettled bets:')
    line('All', done)
    if parlays:
        line('Singles', singles)
        line('Parlays', parlays)
    for book in sorted({r['book'] for r in done if r['book']}):
        line(book, [r for r in done if r['book'] == book])
    line('Model edge 3+ pts', [r for r in singles if r['edge'] and abs(float(r['edge'])) >= 3
                               and float(r['edge']) > 0])
    line('Against the model', [r for r in singles if r['edge'] and float(r['edge']) < 0])
    print('  (CLV = your line minus the DraftKings closing line for the same team; '
          'positive means you beat the close.)')
    open_n = sum(r['status'] == 'open' for r in rows)
    if open_n:
        print('  %d bet(s) still open.' % open_n)


def cmd_lineup(args, pred):
    tid = pred.resolve(args.team)
    r = pred.lineup(tid)
    print('%s: top players by average Game Score\n' % pred.name(tid))
    print('%-4s %-26s %7s %7s  %s' % ('#', 'Player', 'Value', 'Min', 'Status'))
    for p in r.itertuples():
        print('%-4d %-26s %7.1f %7.1f  %s' % (p.rank, p.player, p.value, p.minutes,
              ('OUT - ' + p.why) if p.out else ('in' + (' - ' + p.why if p.why else ''))))


def cmd_matchup(args, pred):
    hid, aid = pred.resolve(args.home), pred.resolve(args.away)
    found = find_game(hid, aid)
    tv = np.nan
    if found:
        tv = torvik.upcoming(found[0], [found[1]], pred.teams).get(found[1]['id'], np.nan)
        args.neutral = args.neutral or bool(found[1]['competitions'][0].get('neutralSite'))
    full, _ = pred.predict([hid], [aid], [args.neutral], use_availability=False,
                           torvik_margin=[tv])
    spread, prob = pred.predict([hid], [aid], [args.neutral], torvik_margin=[tv])
    spread, prob = spread[0], prob[0]
    pred.cur_ats = pred.ats_bundle(0)
    hname, aname = pred.name(hid), pred.name(aid)
    where = 'neutral site' if args.neutral else 'at %s' % hname
    print('%s (%s) vs %s (%s), %s\n' % (aname, pred.record(aid), hname,
                                       pred.record(hid), where))
    winner, margin, wp = (hname, spread, prob) if spread >= 0 \
        else (aname, -spread, 1 - prob)
    print('Prediction: %s by %.1f  (win probability %s)'
          % (winner, margin, fmt_pct(wp)))
    if np.isfinite(tv):
        print('  Model = ESPN stats + Torvik. Torvik alone: %s by %.1f' % (
            hname if tv >= 0 else aname, abs(tv)))
    else:
        print('  Model = ESPN stats only (no Torvik prediction for this game)')
    if abs(full[0] - spread) > 0.05:
        print('  (%s by %.1f if everyone plays; absences shift it %.1f pts)'
              % (hname if full[0] >= 0 else aname, abs(full[0]), abs(full[0] - spread)))
    print()
    for tid, tname in ((aid, aname), (hid, hname)):
        print_lineup(pred, tid, tname)
    print()
    print_market(pred, hid, aid, spread, hname, aname)
    for book_line in args.line:
        print_book_line(pred, book_line, hid, aid, spread, hname, aname)
    if args.line:
        print()
    cols = [('srs', 'Rating (SRS)', '%+.1f'), ('adj_off', 'Adj. offense', '%+.1f'),
            ('adj_def', 'Adj. defense (higher=better)', '%+.1f'),
            ('pace', 'Pace (poss/game)', '%.1f'), ('efg', 'Effective FG%', '%.3f'),
            ('tov_pct', 'Turnover rate', '%.3f'), ('orb_pct', 'Off. rebound %', '%.3f'),
            ('sos', 'Strength of schedule', '%+.1f')]
    print('%-30s %12s %12s' % ('', aname[:12], hname[:12]))
    for col, label, f in cols:
        print('%-30s %12s %12s' % (label, f % pred.profiles.loc[aid, col],
                                  f % pred.profiles.loc[hid, col]))


def neutral_matrix(pred, ids, use_availability=True):
    """margin[i, j] = predicted margin of team i over team j on a neutral floor."""
    n = len(ids)
    ii, jj = np.meshgrid(range(n), range(n), indexing='ij')
    mask = ii != jj
    home = [ids[i] for i in ii[mask]]
    away = [ids[j] for j in jj[mask]]
    spread, _ = pred.predict(home, away, np.ones(len(home), dtype=bool),
                             use_availability)
    m = np.zeros((n, n))
    m[mask] = spread
    return (m - m.T) / 2  # symmetrize: removes any home/away ordering bias


def cmd_rankings(args, pred):
    ids = list(pred.profiles[pred.profiles['games'] >= features.MIN_GAMES].index)
    ids = [i for i in ids if i in pred.teams]
    m = neutral_matrix(pred, ids, use_availability=False)  # full strength
    score = m.sum(axis=1) / (len(ids) - 1)
    order = np.argsort(-score)
    polls = espn.ap_rankings()
    print('Power rankings: average predicted margin vs every D1 team, neutral floor\n')
    print('%4s  %-26s %7s %8s %7s %7s %7s %4s' % (
        'Rank', 'Team', 'Record', 'Margin', 'SRS', 'AdjO', 'AdjD', 'AP'))
    for rank, i in enumerate(order[:args.top], 1):
        tid = ids[i]
        p = pred.profiles.loc[tid]
        print('%4d  %-26s %7s %+8.1f %+7.1f %+7.1f %+7.1f %4s' % (
            rank, pred.name(tid)[:26], pred.record(tid), score[i], p['srs'],
            p['adj_off'], p['adj_def'], polls.get(tid, '')))


def cmd_tournament(args, pred):
    with open(args.filename) as f:
        lines = [l.strip() for l in f if l.strip()]
    seed_order = [int(s) for s in lines[0].split(';')[1].split(',')]
    regions, field = [], []
    for line in lines[1:]:
        region, teams = line.split(';')
        ids = [pred.resolve(t) for t in teams.split(',')]
        regions.append(region)
        field += ids
    if len(field) != 64:
        sys.exit('Bracket must list 64 teams (got %d).' % len(field))
    seeds = {tid: seed_order[k % 16] for k, tid in enumerate(field)}
    m = neutral_matrix(pred, field)
    sigma = pred.bundle['sigma']
    rng = np.random.default_rng(args.seed)
    rounds = ['R32', 'Sweet 16', 'Elite 8', 'Final 4', 'Final', 'Champion']
    reached = np.zeros((64, len(rounds)))
    for _ in range(args.num_sims):
        alive = list(range(64))
        r = 0
        while len(alive) > 1:
            nxt = []
            for k in range(0, len(alive), 2):
                i, j = alive[k], alive[k + 1]
                nxt.append(i if rng.normal(m[i, j], sigma) > 0 else j)
            alive = nxt
            reached[alive, r] += 1
            r += 1
    reached /= args.num_sims
    order = np.lexsort((-reached[:, 4], -reached[:, 5]))
    print('NCAA tournament: %d simulations\n' % args.num_sims)
    print('%-4s %-24s %-9s' % ('Seed', 'Team', 'Region') +
          ''.join('%9s' % r for r in rounds))
    for i in order:
        tid = field[i]
        print('%-4d %-24s %-9s' % (seeds[tid], pred.name(tid)[:24],
                                   regions[i // 16][:9]) +
              ''.join('%9s' % fmt_pct(p) for p in reached[i]))


def cmd_teams(args, pred):
    q = (args.search or '').lower()
    for tid, t in sorted(pred.teams.items(), key=lambda kv: kv[1]['location']):
        text = ' '.join(str(t.get(k, '')) for k in
                        ('abbreviation', 'location', 'displayName', 'slug')).lower()
        if q in text:
            print('%-6s %-28s %s' % (t['abbreviation'], t['location'],
                                     t['displayName']))


def main(argv=None):
    p = argparse.ArgumentParser(prog='ncaab', description='NCAA men\'s basketball '
                                'predictor using ESPN data.')
    p.add_argument('--no-update', action='store_true',
                   help='Use the saved model even if it is not from today.')
    p.add_argument('--refresh-odds', action='store_true',
                   help='Fetch new FanDuel/BetOnline odds now instead of reusing '
                   'ones under an hour old (uses 1 credit; daily budget applies).')
    p.add_argument('--out', action='append', default=[], metavar='PLAYER',
                   help='Treat this player as unavailable (repeatable).')
    p.add_argument('--back', action='append', default=[], metavar='PLAYER',
                   help='Treat this player as available even if he missed '
                   'the last game (repeatable).')
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('update', help='Download new games and retrain the model.')
    d = sub.add_parser('daily', help='Predict every D1 game on a date.')
    d.add_argument('--date', help='YYYY-MM-DD (default: today)')
    d.add_argument('--value', type=float, metavar='PTS', nargs='?', const=VALUE_EDGE,
                   help='Only games where the model disagrees with the line by '
                   'PTS or more (default %g).' % VALUE_EDGE)
    m = sub.add_parser('matchup', help='Predict a game between two teams.')
    m.add_argument('home', help='Home team (abbreviation or name, e.g. PUR, purdue)')
    m.add_argument('away', help='Away team')
    m.add_argument('--neutral', action='store_true', help='Neutral-site game')
    m.add_argument('--line', action='append', default=[], metavar='"[BOOK:] TEAM +/-N"',
                   help='Your sportsbook\'s line, e.g. "FanDuel: FSU +3" '
                   '(repeatable, one per book).')
    r = sub.add_parser('rankings', help='Power rankings for all D1 teams.')
    r.add_argument('--top', type=int, default=25)
    t = sub.add_parser('tournament', help='Monte Carlo a 64-team bracket CSV.')
    t.add_argument('filename')
    t.add_argument('-n', '--num-sims', type=int, default=10000)
    t.add_argument('--seed', type=int, default=None)
    pk = sub.add_parser('picks', help='Top N recommended bets for a date.')
    pk.add_argument('-n', type=int, default=5, help='How many picks (default 5)')
    pk.add_argument('--date', help='YYYY-MM-DD (default: today)')
    pk.add_argument('--min-edge', type=float, default=3.0,
                    help='Minimum model edge in points (default 3; smaller edges '
                    'showed no reliable profit in backtests)')
    pk.add_argument('--include-flagged', action='store_true',
                    help='Fill the list with picks that have warning signs if needed')
    bt = sub.add_parser('bet', help='Log a bet, e.g. bet "FSU +2" --price -109 '
                        '--book BetOnline --stake 20')
    bt.add_argument('bet', help='Team and spread you bet, e.g. "SYR -2.5" or "FSU pk"')
    bt.add_argument('--price', type=float, default=-110, help='American odds (default -110)')
    bt.add_argument('--book', help='Sportsbook, e.g. BetOnline or FanDuel')
    bt.add_argument('--stake', type=float, default=1.0, help='Amount risked (default 1)')
    bt.add_argument('--vs', help='Opponent, if the team has more than one game soon')
    bt.add_argument('--date', help='Game date YYYY-MM-DD (default: next game)')
    bt.add_argument('--note', help='Optional note')
    pl = sub.add_parser('parlay', help='Log a parlay, e.g. parlay "A +3" "B -2" '
                        '--book FanDuel --stake 5')
    pl.add_argument('legs', nargs='+', help='Each leg as team and spread')
    pl.add_argument('--book', help='Sportsbook')
    pl.add_argument('--stake', type=float, default=1.0, help='Amount risked (default 1)')
    pl.add_argument('--price', type=float, help='Parlay odds as quoted, e.g. 257 for +257 '
                    '(default: computed from leg prices)')
    pl.add_argument('--leg-prices', help='Comma-separated leg prices, e.g. "-115,-110" '
                    '(default: the book\'s current prices, else -110)')
    pl.add_argument('--note', help='Optional note')
    bs = sub.add_parser('bets', help='Show logged bets and results (settles finished games).')
    bs.add_argument('--all', action='store_true', help='Show every bet')
    bs.add_argument('--last', type=int, default=25, help='Show the last N bets (default 25)')
    bs.add_argument('--delete', metavar='ID', help='Delete a bet by id')
    lu = sub.add_parser('lineup', help='Show a team\'s top players and who is out.')
    lu.add_argument('team')
    s = sub.add_parser('teams', help='List team names/abbreviations.')
    s.add_argument('search', nargs='?')
    args = p.parse_args(argv)

    if args.cmd == 'update':
        update()
        return
    odds.FORCE_REFRESH = args.refresh_odds
    pred = Predictor(auto_update=not args.no_update, out=args.out, back=args.back)
    {'picks': cmd_picks, 'bet': cmd_bet, 'parlay': cmd_parlay, 'bets': cmd_bets, 'lineup': cmd_lineup, 'daily': cmd_daily, 'matchup': cmd_matchup, 'rankings': cmd_rankings,
     'tournament': cmd_tournament, 'teams': cmd_teams}[args.cmd](args, pred)


if __name__ == '__main__':
    main()
