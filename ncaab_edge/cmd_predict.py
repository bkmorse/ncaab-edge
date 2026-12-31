"""Prediction commands: daily, matchup, picks, rankings, tournament, lineup, teams."""
import sys
import textwrap
from datetime import date, timedelta

import numpy as np

from . import (bpi, bracket, data, espn, features, model, odds, picklog, settings, slate, torvik,
               tracking)
from .market import (SHORT_BOOK, VALUE_EDGE, all_lines, best_line,
                     bet_view, fmt_pct, fmt_price, hist, market_line, stake_for)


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
    if day >= date.today():
        slate.evaluate(pred, day)  # saves upcoming games to the prediction log
    tv_map = torvik.upcoming(day, [r[0] for r in rows], pred.teams)
    tv = [tv_map.get(r[0]['id'], np.nan) for r in rows]
    bpi_map = bpi.upcoming([r[0] for r in rows]) if day >= date.today() else {}
    spreads, probs = pred.predict([r[4] for r in rows], [r[5] for r in rows],
                                  [bool(r[1].get('neutralSite')) for r in rows],
                                  torvik_margin=tv, day=day,
                                  bpi_margin=[bpi_map.get(r[0]['id'], np.nan) for r in rows])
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


def cmd_picks(args, pred):
    """Top N bets for a date, ranked by backtested expected value."""
    day = date.fromisoformat(args.date) if args.date else date.today()
    markets = ((PICK_TYPES[args.type],) if getattr(args, 'type', None)
               else tuple(args.market or slate.DEFAULT_MARKETS))
    print_picks(pred, day, args.n, markets=markets, min_spread=args.min_edge,
                min_total=args.min_total_edge, min_ml=args.min_ml_ev,
                include_flagged=args.include_flagged, locks=getattr(args, 'locks', False))


def pick_list(pred, day, n=5, markets=slate.DEFAULT_MARKETS, include_flagged=False,
              quiet=False, locks=False, **thresholds):
    """(picks, skipped-with-warnings, all candidates, sizing, evaluated games)."""
    games = slate.evaluate(pred, day, quiet=quiet)
    sizing = settings.status()
    cands = slate.candidates(pred, games, sizing, markets, locks=locks, **thresholds)
    picks = [c for c in cands if not c['major']][:n]
    if len(picks) < n and include_flagged:
        picks += [c for c in cands if c['major']][:n - len(picks)]
    skipped = [c for c in cands if c['major'] and c not in picks]
    return picks, skipped, cands, sizing, games


MARKET_NAME = {'spread': 'Spread', 'total': 'Total', 'ml': 'Moneyline'}
PICK_TYPES = {'spread': 'spread', 'ml': 'ml', 'ou': 'total'}    # picks --type
TYPE_HEADING = {('spread',): 'SPREAD BETS', ('ml',): 'MONEYLINE BETS',
                ('total',): 'OVER/UNDER BETS'}


def print_picks(pred, day, n=5, markets=slate.DEFAULT_MARKETS, include_flagged=False,
                min_spread=slate.MIN_SPREAD_EDGE, min_total=slate.MIN_TOTAL_EDGE,
                min_ml=slate.MIN_ML_EV, source='picks', locks=False):
    """The picks screen: a summary table, then why each pick, what was left
    out and the commands to log them. Returns the picks."""
    from .cmd_matchup import bold, dim, heading
    picks, skipped, cands, sizing, games = pick_list(
        pred, day, n, markets, include_flagged, min_spread=min_spread,
        min_total=min_total, min_ml=min_ml, quiet=True, locks=locks)
    picklog.record(picks, source)   # the recommendations log (`ncaab picklog`)
    if not games:
        print('No upcoming D1 games with data on %s.' % day)
        return picks
    what = TYPE_HEADING.get(tuple(markets), 'BETS')
    if locks:
        what = 'LOCKS' if what == 'BETS' else what.replace('BETS', 'LOCKS')
    print(bold('TOP %d %s · %s' % (n, what, day.strftime('%a %b %-d'))) +
          '   %d bet%s qualify' % (len(cands), '' if len(cands) == 1 else 's'))
    if not picks and tuple(markets) == ('total',):
        print('\nNothing qualifies. Over/unders rarely will: picks need a backtested win rate '
              'of %.0f%%,\nand over six seasons the model\'s over/under edges won about 50%% '
              'against closing totals.\n`--min-total-edge` lowers the edge needed, not that '
              'rule.' % (100 * slate.MIN_RATE))
    elif not picks:
        print('\nNothing qualifies%s. Lines may not be posted yet, or no edge is big enough.'
              % (' as a lock' if locks else ''))
    else:
        _pick_table(picks, sizing, bold, dim)
        heading('Why')
        for k, c in enumerate(picks, 1):
            g = c['g']
            print('  %s  %s' % (bold('%d' % k), bold(c['label'].split(' (')[0])) +
                  dim('  ·  %s%s' % (_versus(c), '  ·  ' + _tip(g) if _tip(g) else '')))
            for line in _reasons(c):
                print('     ' + line)
    if skipped:
        heading('Left out')
        print(dim('  Positive EV, but with a warning sign. Use --include-flagged to allow.'))
        w = max(len(c['label'].split(' (')[0]) for c in skipped[:5])
        for c in skipped[:5]:
            why = '; '.join(_short_flag(f) for f in c['flags']
                            if 'AGAINST' in f or 'depends' in f or f.startswith('early season')
                            or f.startswith('not a lock'))
            print('  %-*s  %5s  %-11s EV %+5.1f%%   %s' % (
                w, c['label'].split(' (')[0], fmt_price(c['price']), _book(c['book']),
                100 * c['ev'], why))
    if picks:
        heading('To log a bet')
        for c in picks:
            print('  ncaab bet "%s" --price %s --book %s --stake %s' % (
                c['bet'], fmt_price(c['price']), c['book'].replace('.ag', ''),
                ('%g' % c['stake']) if c['stake'] is not None else '1'))
    print()
    notes = []
    if odds.last_note:
        notes.append('FanDuel/BetOnline %s.' % odds.last_note)
    notes += ['Win = estimated chance the bet wins; Need = break-even at that price. Spread '
              'chances are backtest cover rates for that edge against closing lines; '
              'moneyline chances blend the model with the market. Even good picks lose '
              'about 4 in 10.',
              'Stakes: %g x Kelly, capped at %.0f%% of bankroll per bet.'
              % (sizing['kelly'], 100 * sizing['max_pct'])]
    for t in notes:
        print(dim(textwrap.fill(t, 96)))
    return picks


def _book(name):
    return {'BetOnline.ag': 'BetOnline'}.get(name, name)


def _tip(g):
    from .cmd_matchup import tip_time
    t = tip_time(g['event'])
    return t.split(', ', 1)[-1] if t else ''


def _versus(c):
    g = c['g']
    if c['market'] == 'total':
        return '%s %s %s' % (g['aname'], 'vs' if g['neutral'] else 'at', g['hname'])
    home = c['team'] == g['hname']
    opp = g['aname'] if home else g['hname']
    return '%s %s' % ('vs' if home or g['neutral'] else 'at', opp)


def _pick_table(picks, sizing, bold, dim):
    w = max(12, max(len(c['label'].split(' (')[0]) for c in picks))
    gw = 17 if all(c['market'] != 'total' for c in picks) else 30
    head = '   %-*s  %-*s  %5s  %-10s %6s  %6s  %6s  %8s' % (
        w, 'Bet', gw, 'Game', 'Price', 'Book', 'Win', 'Need', 'EV', 'Stake')
    print('\n' + dim(head))
    total = 0.0
    for k, c in enumerate(picks, 1):
        stake = c['stake']
        if stake is not None:
            total += stake
            st = _money(stake)
        else:
            st = '%.1f%%' % (100 * c['stake_pct'])
        half = c['market'] == 'spread' and any('half stake' in f for f in c['flags'])
        print('%2d %-*s  %-*s  %5s  %-10s %5.1f%%  %5.1f%%  %+5.1f%%  %7s%s' % (
            k, w, c['label'].split(' (')[0], gw, _versus(c)[:gw], fmt_price(c['price']),
            _book(c['book']), 100 * c['prob'], 100 * c['break_even'], 100 * c['ev'],
            st, '*' if half else ' '))
    if sizing.get('bankroll'):
        tail = 'Total %s of your %s bankroll' % (_money(total), _money(sizing['bankroll']))
        print(dim('%*s' % (len(head), tail)))
        if any('half stake' in f for c in picks for f in c['flags']):
            print(dim('%*s' % (len(head), '* half stake: big spread')))
    else:
        print(dim('   Stakes are %% of bankroll: set yours with `ncaab bankroll AMOUNT`.'))


def _short_flag(f):
    if f.startswith('early season with no Torvik'):
        return 'no Torvik rating this early in the season (these have been coin flips)'
    f = f.replace(' since opening', '').replace(' pts AGAINST this side', ' pts against it')
    f = f.replace(' (good sign)', ' (good sign)')
    if f.startswith('edge depends on '):    # 'edge depends on X being out (2.6 pts if ...)'
        f = 'edge only if ' + f[len('edge depends on '):].split(' being out')[0] + ' is out'
    return f


def _reasons(c):
    """Short lines explaining one pick."""
    g, out = c['g'], []
    if c['market'] == 'spread':
        b = g['spread']
        fav = g['hname'] if g['margin'] >= 0 else g['aname']
        tv = [f for f in c['flags'] if f.startswith('Torvik')]
        out.append('Model: %s by %.1f vs the line of %g  ->  %.1f-pt edge%s' % (
            fav, abs(g['margin']), abs(b['line']), abs(b['edge']),
            ('  ·  ' + tv[0]) if tv else ''))
    elif c['market'] == 'ml':
        b = g['ml']
        alone = g['win_prob'] if b['side'] == 'home' else 1 - g['win_prob']
        out.append('Model alone %.0f%% to win, market %.0f%%  ->  blended %.1f%%' % (
            100 * alone, 100 * b['market_prob'], 100 * b['prob']))
    else:
        out.append(c['why'])
    for f in c['flags']:
        if f.startswith('backtest:'):
            out.append('Backtest' + f[len('backtest'):].replace(
                'on %d ' % g['ml']['hist_n'], 'on {:,} '.format(g['ml']['hist_n'])))
        elif f.startswith('Torvik') and c['market'] == 'spread':
            continue
        elif f.startswith('big spread'):
            out.append('Half stake: big spread, where backtests are thinner')
        else:
            out.append(_short_flag(f)[0].upper() + _short_flag(f)[1:])
    return out

def _money(x):
    return '$%s' % ('{:,.0f}'.format(x) if abs(x) >= 20 else '{:,.2f}'.format(x))


def cmd_record(args, pred):
    """How the logged predictions did once the games finished."""
    n = tracking.grade()
    if n:
        print('Graded %d finished game(s).\n' % n)
    rows = tracking.load()
    if args.since:
        rows = [r for r in rows if r['game_date'] >= args.since]
    graded = [r for r in rows if r.get('graded_at')]
    if not rows:
        print('No predictions logged yet. They are saved automatically whenever '
              '`picks`, `daily` or the nightly alert looks at upcoming games.')
        return
    print('Prediction log: %d games from %s to %s, %d finished and graded.\n' % (
        len(rows), min(r['game_date'] for r in rows), max(r['game_date'] for r in rows),
        len(graded)))
    if not graded:
        print('Nothing to grade yet: check back after the games finish.')
        return
    acc = tracking.accuracy(rows)
    print('Picked the winner: %.1f%% of %d games' % (100 * acc['winner'], acc['games']))
    if 'mae' in acc:
        print('Margin miss: model %.2f pts vs DraftKings closing line %.2f (%d games)'
              % (acc['mae'], acc['close_mae'], acc['n_margin']))
    if 'total_mae' in acc:
        print('Total miss:  model %.2f pts vs DraftKings closing total %.2f (%d games)'
              % (acc['total_mae'], acc['close_total_mae'], acc['n_total']))

    def show(label, s, expect=None):
        if not s['n']:
            print('  %-24s  -' % label)
            return
        lo, hi = _interval(s['w'], s['n'])
        print('  %-24s %4d-%-4d%s win %5.1f%% (95%%: %2.0f-%2.0f%%)  ROI %+6.1f%%  CLV %s%s' % (
            label, s['w'], s['l'], ('-%d' % s['p']) if s['p'] else '  ', 100 * s['win'],
            100 * lo, 100 * hi, 100 * s['roi'],
            '%+.2f (beat close %d/%d)' % (s['clv'], s['beat'], s['n_clv'])
            if s['clv'] is not None else '  -  ',
            '   backtest %.1f%%' % (100 * expect) if expect else ''))

    for market, title, buckets in (
            ('spread', 'Spreads (model\'s side at the best line when logged)',
             model.EDGE_BUCKETS),
            ('total', 'Totals (model\'s side of the best over/under)', model.TOTAL_EDGE_BUCKETS),
            ('ml', 'Moneylines (best expected value side)', None)):
        print('\n%s:' % title)
        show('Qualifying picks', tracking.summarize(rows, market, only_picks=True))
        if buckets:
            ref = pred.bundle if market == 'spread' else pred.totals_bundle(True)
            for lo, hi, s in tracking.by_edge(rows, market, buckets):
                exp = model.ats_rate(ref, lo, 'close')[0] if ref else None
                show('edge %s' % ('%d+ pts' % lo if hi == 99 else '%d-%d pts' % (lo, hi)), s,
                     exp)
        else:
            show('All with positive EV', tracking.summarize(rows, market))
    print('\nROI assumes 1 unit per bet at the logged price. CLV = points better than '
          'the DraftKings closing number. The 95% range shows how much luck is in a '
          'win rate: until it is narrow, the record says little.')


def _interval(w, n):
    """95% Wilson interval for a win rate."""
    if not n:
        return 0.0, 1.0
    z, p = 1.96, w / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return c - h, c + h


def cmd_bankroll(args, pred):
    if args.amount is not None or args.kelly is not None or args.max_pct is not None:
        settings.set_bankroll(args.amount, args.kelly,
                              args.max_pct / 100 if args.max_pct is not None else None)
        if args.amount is not None:
            print('Bankroll set to %s. Profit from bets settled from now on is added '
                  'automatically.' % _money(args.amount))
    st = settings.status()
    if not st['start']:
        print('No bankroll set. Example: ncaab bankroll 500')
    else:
        print('Bankroll: %s (started at %s, %+.2f from settled bets; %s at risk in open bets)'
              % (_money(st['bankroll']), _money(st['start']), st['profit'],
                 _money(st['open_risk'])))
    print('Sizing: %g x Kelly, at most %.1f%% of bankroll per bet.'
          % (st['kelly'], 100 * st['max_pct']))
    for p_, price in ((0.55, -110), (0.58, -110)):
        _, frac = stake_for(p_, price, st)
        print('  e.g. %.0f%% to cover at -110 -> %.1f%% of bankroll%s' % (
            100 * p_, 100 * frac,
            ' = %s' % _money(st['bankroll'] * frac) if st['bankroll'] else ''))


def cmd_lineup(args, pred):
    tid = pred.resolve(args.team)
    r = pred.lineup(tid)
    print('%s: top players by average Game Score\n' % pred.name(tid))
    print('%-4s %-26s %7s %7s  %s' % ('#', 'Player', 'Value', 'Min', 'Status'))
    for p in r.itertuples():
        print('%-4d %-26s %7.1f %7.1f  %s' % (p.rank, p.player, p.value, p.minutes,
              ('OUT - ' + p.why) if p.out else ('in' + (' - ' + p.why if p.why else ''))))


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
    if args.filename:
        return file_tournament(args, pred)
    current = data.current_season()
    season = args.season or current
    as_of = date.fromisoformat(args.as_of) if args.as_of else None
    games = bracket.tournament_games(season, as_of)
    replay = season != current or as_of is not None
    profiles = profiles_asof(season, as_of) if replay else pred.profiles
    saved, pred.profiles = pred.profiles, profiles
    try:
        br = bracket.build(games, rating=profiles['srs'].to_dict(), semis=args.semis)
        ids = br.teams()
        missing = [t for t in ids if t not in profiles.index]
        if missing:   # e.g. a team that has since left Division I
            weak = profiles[profiles['srs'] <= profiles['srs'].quantile(0.1)].median()
            for t in missing:
                profiles.loc[t] = weak
            pred.profiles = profiles
            print('No game data for %s (no longer in Division I?); using a typical '
                  'bottom-10%% D1 rating.\n' % ', '.join(br.names.get(t, t) for t in missing))
        m = neutral_matrix(pred, ids, use_availability=not replay)
    finally:
        pred.profiles = saved
    pos = {t: k for k, t in enumerate(ids)}
    fb = pred.bundle.get('fallback', pred.bundle)
    sigma = fb.get('tourney_sigma', fb['sigma'])
    teams, probs = bracket.simulate(br, lambda a, b: m[pos[a], pos[b]], sigma,
                                    args.num_sims, args.seed)
    played = len(br.results)
    print('%d NCAA tournament%s: %d simulations, %d game%s already decided' % (
        season, ', as of %s' % as_of if as_of else '', args.num_sims, played,
        '' if played == 1 else 's'))
    print('Final Four: %s vs %s, %s vs %s%s' % (
        br.semis[0][0], br.semis[0][1], br.semis[1][0], br.semis[1][1],
        '' if args.semis or played >= 60 else ' (by the NCAA rule using model ratings; '
        '--semis to change)'))
    print('Model: ESPN stats only (no Torvik line exists for future matchups), typical miss '
          '%.1f pts in past tournament games.%s\n' % (
              sigma, '' if not replay else ' Ratings as of that date; injuries ignored.'
              if as_of else ' Ratings from the whole season; injuries ignored.'))
    region_of = {}
    for k, r in enumerate(br.regions):
        for slot in br.slots[16 * k:16 * (k + 1)]:
            for t in (slot if isinstance(slot, tuple) else (slot,)):
                region_of[t] = r
    print('%-4s %-24s %-9s' % ('Seed', 'Team', 'Region') +
          ''.join('%9s' % r for r in bracket.ROUNDS))
    order = np.lexsort([-probs[:, k] for k in range(len(bracket.ROUNDS))])
    for i in order:
        tid = teams[i]
        name = pred.name(tid) if tid in pred.teams else br.names.get(tid, tid)
        print('%-4s %-24s %-9s' % (br.seeds.get(tid, ''), name[:24],
                                   region_of[tid][:9]) +
              ''.join('%9s' % (fmt_pct(p) if p > 0 else '-') for p in probs[i]))


def profiles_asof(season, as_of):
    """Team profiles from ``season``'s games before ``as_of`` (all of them if None)."""
    games = data.load_games([season], date.today() - timedelta(days=1), lambda *a: None)
    if as_of:
        games = games[games['date'] < as_of.isoformat()]
    prof = features.snapshot(features._team_game_rows(games))
    prof.index = prof.index.astype(str)
    prof.index.name = 'team_id'
    return prof


def file_tournament(args, pred):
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


def cmd_picklog(args, pred=None):
    """How the recommended bets did (the picks log)."""
    n = picklog.grade()
    if n:
        print('Graded %d finished pick%s.\n' % (n, '' if n == 1 else 's'))
    rows = picklog.load()
    if args.since:
        rows = [r for r in rows if r['game_date'] >= args.since]
    if not rows:
        print('No recommendations logged yet. Every pick shown by `ncaab picks`, the evening '
              'alert or the line watcher is saved automatically.')
        return
    names = {}
    try:
        names = {tid: t.get('shortDisplayName') or t.get('location') or tid
                 for tid, t in espn.d1_teams().items()}
    except Exception:
        pass
    from . import bets
    matched = picklog.match_bets(rows, bets.load())
    s = picklog.summarize(rows)
    print('Recommendations: %d picks, %s to %s (%d still open)\n' % (
        len(rows), min(r['game_date'] for r in rows), max(r['game_date'] for r in rows), s['open']))
    for t in picklog.verdict(rows):
        print(textwrap.fill(t, 96) + '\n')
    head = '%-22s %-9s %-15s %-9s %-8s %-8s %-9s %s'
    print(head % ('', 'Record', 'Win % (95%)', 'Expected', 'Units', 'ROI', 'Stakes', 'CLV'))

    def line(label, rs, clv_unit=' pts'):
        t = picklog.summarize(rs)
        if clv_unit == ' pts':   # mixed rows: CLV of the spread picks only (in points)
            sp = picklog.summarize([r for r in rs if r['market'] == 'spread'])
            t.update(clv=sp['clv'], beat=sp['beat'], n_clv=sp['n_clv'])
        if not t['n'] and not t['p']:
            print('%-22s %s' % (label, '-  (%d open)' % t['open'] if t['open'] else '-'))
            return
        lo, hi = _interval(t['w'], t['n'])
        clv = '' if t['clv'] is None else '%+.1f%s (beat close %d/%d)' % (
            t['clv'], clv_unit, t['beat'], t['n_clv'])
        print(head % (label, '%d-%d%s' % (t['w'], t['l'], '-%d' % t['p'] if t['p'] else ''),
                      '%.0f%% (%.0f-%.0f)' % (100 * t['win'], 100 * lo, 100 * hi) if t['n'] else '-',
                      '%.1f%%' % (100 * t['exp_win']) if t['exp_win'] else '-',
                      '%+.2fu' % t['units'], '%+.1f%%' % (100 * t['roi']),
                      _money_signed(t['profit']) if t['staked'] else '-', clv))

    spreads = [r for r in rows if r['market'] == 'spread']
    mls = [r for r in rows if r['market'] == 'ml']
    line('All picks', rows)
    line('  Spreads', spreads)
    line('  Moneylines', mls, '%')
    taken = [r for r in rows if r['id'] in matched]
    if taken:
        line('  Picks you bet', taken)
        line('  Picks you skipped', [r for r in rows if r['id'] not in matched])
    print()
    for src, label in picklog.SOURCES.items():
        sub = [r for r in rows if r['source'] == src]
        if sub:
            line('  From %s' % label, sub)
    for lo, hi, label in ((0, 0.06, 'EV under 6%'), (0.06, 0.10, 'EV 6-10%'), (0.10, 9, 'EV 10%+')):
        sub = [r for r in rows if lo <= float(r['ev']) < hi]
        if sub:
            line('  %s' % label, sub)
    singles = [m for m in matched.values() if m['compare']]
    if singles:
        n = {k: sum(m['compare'] == k for m in singles) for k in ('better', 'same', 'worse')}
        print('\nYour price vs the recommended one, on %d single bet%s: better %d, same %d, '
              'worse %d' % (len(singles), '' if len(singles) == 1 else 's', n['better'],
                            n['same'], n['worse']))
    print('\nExpected = the average win chance the tool claimed for these picks. Units: 1 per '
          'pick at the\nrecommended price. Stakes: profit following the suggested stake sizes. '
          'CLV: points better than\nthe closing spread (spread picks), or win-probability '
          'points better than the closing\nmoneyline (moneyline row).')

    recent = sorted(rows, key=lambda r: (r['game_date'], int(r['id'])), reverse=True)[:args.n]
    print('\nMost recent %d:' % len(recent))
    print('%-7s %-30s %6s %-10s %6s %-13s %7s %6s  %s' % (
        'Date', 'Pick', 'Price', 'Book', 'EV', 'Result', 'Units', 'CLV', 'You'))
    for r in recent:
        opp = names.get(r['opp_id'], '')
        bet = '%s %s %s' % (r['bet'], 'vs' if r['neutral'] == '1' or r['team_home'] == '1'
                            else '@', opp)
        m = matched.get(r['id'])
        you = ''
        if m:
            you = 'in parlay #%s' % m['bet_id'] if m['kind'] == 'parlay' else \
                'bet #%s at %+g%s' % (m['bet_id'], float(m['price']),
                                       ' (%s)' % m['compare'] if m['compare'] != 'same' else '')
        print('%-7s %-30s %6s %-10s %5.1f%% %-13s %7s %6s  %s' % (
            date.fromisoformat(r['game_date']).strftime('%b %d'), bet[:30], r['price'],
            r['book'].replace('.ag', '')[:10], 100 * float(r['ev']),
            '%s %s-%s' % (r['status'], r['team_pts'], r['opp_pts']) if r['team_pts'] else r['status'],
            '%+.2f' % float(r['units']) if r['units'] else '', r['clv'], you))


def _money_signed(x):
    return ('+' if x >= 0 else '-') + _money(abs(x))
