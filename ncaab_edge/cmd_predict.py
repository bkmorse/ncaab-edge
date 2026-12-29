"""Prediction commands: daily, matchup, picks, rankings, tournament, lineup, teams."""
import sys
from datetime import date, timedelta

import numpy as np

from . import espn, features, odds, torvik
from .market import SHORT_BOOK, VALUE_EDGE, all_lines, best_line, bet_view, break_even, dk_prices, fmt_line, fmt_pct, fmt_price, hist, market_line, parse_line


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
