"""Prediction commands: daily, matchup, picks, rankings, tournament, lineup, teams."""
import sys
from datetime import date, timedelta

import numpy as np

from . import espn, features, model, odds, settings, slate, torvik, tracking
from .market import (SHORT_BOOK, VALUE_EDGE, all_lines, all_moneylines, all_totals, best_line,
                     best_moneyline, best_total, bet_view, break_even, dk_prices, fmt_line,
                     fmt_pct, fmt_price, hist, market_line, parse_line, stake_for)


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


def print_market(pred, hid, aid, spread, hname, aname, total=None, used_tt=False,
                 win_prob=None, used_tv=False):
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
            mk = odds.markets([day])
            if total is not None:
                tl = all_totals(event['id'], comp, mk)
                bt = best_total(pred.totals_bundle(used_tt), total, tl)
                if tl:
                    print('Totals: %s' % ', '.join('%s %g' % (SHORT_BOOK.get(b, b), l)
                                                   for b, l, _, _ in tl))
                if bt:
                    print('%s: %s %g %s at %s (model total %.1f, edge %.1f). Backtest win '
                          'rate %.1f%% vs %.1f%% needed -> expected %+.1f%% per bet.' % (
                              'Best total' if bt['ev'] > 0 else 'No total bet (best available)',
                              bt['side'].capitalize(), bt['line'], fmt_price(bt['price']),
                              bt['book'], total, bt['edge'], 100 * bt['rate'],
                              100 * bt['break_even'], 100 * bt['ev']))
            if win_prob is not None:
                bm = best_moneyline(pred.ml_calibration(used_tv), win_prob,
                                    all_moneylines(event['id'], comp, mk))
                if bm:
                    team = hname if bm['side'] == 'home' else aname
                    print('%s: %s %s at %s. Win chance %.1f%% (blend of model and market) vs '
                          '%.1f%% needed -> expected %+.1f%% per bet.' % (
                              'Best moneyline' if bm['ev'] > 0 else 'No moneyline bet (best available)',
                              team, fmt_price(bm['price']), bm['book'], 100 * bm['prob'],
                              100 * bm['break_even'], 100 * bm['ev']))
            if not odds.api_key():
                print('(Set ODDS_API_KEY to also see FanDuel and BetOnline.)')
            print()
            return


def cmd_picks(args, pred):
    """Top N bets for a date, ranked by backtested expected value."""
    day = date.fromisoformat(args.date) if args.date else date.today()
    print_picks(pred, day, args.n, markets=args.market, min_spread=args.min_edge,
                min_total=args.min_total_edge, min_ml=args.min_ml_ev,
                include_flagged=args.include_flagged)


def pick_list(pred, day, n=5, markets=('spread', 'total', 'ml'), include_flagged=False,
              **thresholds):
    """(picks, skipped-with-warnings, all candidates, sizing, evaluated games)."""
    games = slate.evaluate(pred, day)
    sizing = settings.status()
    cands = slate.candidates(pred, games, sizing, markets, **thresholds)
    picks = [c for c in cands if not c['major']][:n]
    if len(picks) < n and include_flagged:
        picks += [c for c in cands if c['major']][:n - len(picks)]
    skipped = [c for c in cands if c['major'] and c not in picks]
    return picks, skipped, cands, sizing, games


MARKET_NAME = {'spread': 'Spread', 'total': 'Total', 'ml': 'Moneyline'}


def print_picks(pred, day, n=5, markets=('spread', 'total', 'ml'), include_flagged=False,
                min_spread=slate.MIN_SPREAD_EDGE, min_total=slate.MIN_TOTAL_EDGE,
                min_ml=slate.MIN_ML_EV):
    picks, skipped, cands, sizing, games = pick_list(
        pred, day, n, markets, include_flagged, min_spread=min_spread,
        min_total=min_total, min_ml=min_ml)
    if not games:
        print('No upcoming D1 games with data on %s.' % day)
        return picks
    print('Top %d bets for %s (ranked by backtested expected value; %d bets qualify)\n'
          % (n, day, len(cands)))
    if not picks:
        print('Nothing qualifies. Lines may not be posted yet, or no edge is big enough.')
    for k, c in enumerate(picks, 1):
        print('%d. [%s] %s %s @ %s   (%s)' % (k, MARKET_NAME[c['market']], c['label'],
                                             fmt_price(c['price']), c['book'],
                                             c['g']['game']))
        print('   %s | EV %+.1f%% per bet' % (c['why'], 100 * c['ev']))
        for f in c['flags']:
            print('   - %s' % f)
        stake = c['stake']
        if stake is not None:
            print('   Stake: %s (%.1f%% of your %s bankroll)' % (
                _money(stake), 100 * c['stake_pct'], _money(sizing['bankroll'])))
        else:
            print('   Stake: %.1f%% of your bankroll (set it with `ncaab bankroll AMOUNT`)'
                  % (100 * c['stake_pct']))
        print('   log: ncaab bet "%s" --price %s --book %s --stake %s\n' % (
            c['bet'], fmt_price(c['price']), c['book'].replace('.ag', ''),
            ('%g' % stake) if stake is not None else '1'))
    if skipped:
        print('Left out (positive EV but a warning sign; --include-flagged to allow):')
        for c in skipped[:5]:
            print('  - %s %s @ %s (EV %+.1f%%): %s' % (
                c['label'], fmt_price(c['price']), c['book'], 100 * c['ev'],
                '; '.join(f for f in c['flags'] if 'AGAINST' in f or 'depends' in f)))
        print()
    print('Est. = backtest win rate for this edge vs closing lines (conservative; earlier '
          'lines did better). Moneyline chances blend the model with the market, as '
          'fitted in the backtest. Expect about 4 in 10 to lose.')
    print('Stakes: %g x Kelly, capped at %.0f%% of bankroll per bet.'
          % (sizing['kelly'], 100 * sizing['max_pct']))
    return picks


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


def cmd_matchup(args, pred):
    hid, aid = pred.resolve(args.home), pred.resolve(args.away)
    found = find_game(hid, aid)
    tv = np.nan
    tt = np.nan
    if found:
        tv = torvik.upcoming(found[0], [found[1]], pred.teams).get(found[1]['id'], np.nan)
        tt = torvik.upcoming.totals.get(found[1]['id'], np.nan)
        args.neutral = args.neutral or bool(found[1]['competitions'][0].get('neutralSite'))
    full, _ = pred.predict([hid], [aid], [args.neutral], use_availability=False,
                           torvik_margin=[tv])
    spread, prob = pred.predict([hid], [aid], [args.neutral], torvik_margin=[tv])
    spread, prob = spread[0], prob[0]
    used_tv = bool(pred.used_torvik[0])
    pred.cur_ats = pred.ats_bundle(0)
    totals, used_tt = pred.predict_total([hid], [aid], [args.neutral], torvik_total=[tt])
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
    if totals is not None:
        print('Total points: %.1f%s' % (totals[0], '  (Torvik: %.0f)' % tt if np.isfinite(tt)
                                         else ''))
    print()
    for tid, tname in ((aid, aname), (hid, hname)):
        print_lineup(pred, tid, tname)
    print()
    print_market(pred, hid, aid, spread, hname, aname,
                 totals[0] if totals is not None else None,
                 bool(used_tt[0]) if totals is not None else False, prob, used_tv)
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
