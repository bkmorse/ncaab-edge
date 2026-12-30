"""Bet tracker commands: bet, parlay, bets."""
import json
import re
from datetime import date, timedelta

import numpy as np

from . import bets, bpi, espn, odds, torvik
from .market import fmt_price


BET_FORMS = ('Write each bet as team and spread ("SYR -2", "FSU pk"), team and '
             'ML for a moneyline ("SYR ML"), or team and over/under for the '
             'game total ("SYR over 145.5", "SYR u145.5").')


def parse_bet(text):
    """'SYR -2' / 'SYR ML' / 'SYR over 145.5' -> (team text, market, side, line)."""
    t = text.strip()
    m = re.match(r'^(.+?)\s+(?:(over|under)\s*|([ou]))(\d+(?:\.\d+)?)$', t, re.I)
    if m:
        side = (m.group(2) or m.group(3)).lower()
        return m.group(1), 'total', 'over' if side.startswith('o') else 'under', \
            float(m.group(4))
    m = re.match(r'^(.+?)\s+(ml|moneyline)$', t, re.I)
    if m:
        return m.group(1), 'ml', '', 0.0
    m = re.match(r'^(.+?)\s+([+-]?\d+(?:\.\d+)?|pk|even)$', t, re.I)
    if m:
        num = 0.0 if m.group(2).lower() in ('pk', 'even') else float(m.group(2))
        return m.group(1), 'spread', '', num
    raise SystemExit(BET_FORMS)


def resolve_bet(pred, text, vs=None, on=None):
    """Find the game for a bet like "SYR -2" and the model's view of it."""
    team_text, market, side, line = parse_bet(text)
    tid = pred.resolve(team_text)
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
           'model': '', 'market': market, 'side': side}
    if event['status']['type'].get('state') != 'pre':
        print('Note: %s has already started, so no model edge is recorded.' % event['name'])
    elif hid in pred.profiles.index and aid in pred.profiles.index:
        tv = torvik.upcoming(day, [event], pred.teams).get(event['id'], np.nan)
        tv_total = torvik.upcoming.totals.get(event['id'], np.nan)
        bp = bpi.upcoming([event]).get(event['id'], np.nan)
        sp, _ = pred.predict([hid], [aid], [neutral], torvik_margin=[tv], day=day,
                             bpi_margin=[bp])
        margin = sp[0] if team_home else -sp[0]
        leg.update(model_margin='%.1f' % margin,
                   model='espn+torvik' if pred.used_torvik[0] else 'espn')
        if market == 'spread':
            leg['edge'] = '%.1f' % (margin + line)
        elif market == 'total':
            tot, _ = pred.predict_total([hid], [aid], [neutral], torvik_total=[tv_total])
            if tot is not None:
                leg['model_margin'] = '%.1f' % tot[0]   # predicted total
                leg['edge'] = '%.1f' % ((tot[0] - line) * (1 if side == 'over' else -1))
    return leg


def describe_leg(pred, leg):
    sep = 'vs' if str(leg['neutral']) == '1' else ('vs' if str(leg['team_home']) == '1' else 'at')
    team, opp = pred.name(leg['team_id']), pred.name(leg['opp_id'])
    market = leg.get('market') or 'spread'
    if market == 'total':
        return '%s %g (%s %s %s)' % (leg['side'].capitalize(), float(leg['line']), team, sep, opp)
    if market == 'ml':
        return '%s ML %s %s' % (team, sep, opp)
    return '%s %+g %s %s' % (team, float(leg['line']), sep, opp)


def print_model_view(pred, leg):
    market = leg.get('market') or 'spread'
    if market == 'total' and leg['edge'] != '':
        edge = float(leg['edge'])
        print('  Model: total %s -> edge %+.1f pts for your side.%s' % (
            leg['model_margin'], edge, '  (model is on the OTHER side)' if edge < 0 else ''))
        return
    if leg['edge'] == '' or market != 'spread':
        return
    margin, edge = float(leg['model_margin']), float(leg['edge'])
    print('  Model: %s by %.1f -> edge %+.1f pts for your side.%s' % (
        pred.name(leg['team_id']) if margin >= 0 else pred.name(leg['opp_id']),
        abs(margin), edge, '  (model is on the OTHER side)' if edge < 0 else ''))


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
            if book and leg['market'] == 'spread':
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
        bet = describe_leg(pred, r)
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
    by_market = {m: [r for r in singles if (r.get('market') or 'spread') == m]
                 for m in ('spread', 'total', 'ml')}
    if parlays or sum(bool(v) for v in by_market.values()) > 1:
        for m, label in (('spread', 'Spreads'), ('total', 'Totals'), ('ml', 'Moneylines')):
            line(label, by_market[m])
        line('Parlays', parlays)
    for book in sorted({r['book'] for r in done if r['book']}):
        line(book, [r for r in done if r['book'] == book])
    line('Model edge 3+ pts', [r for r in singles if r['edge'] and abs(float(r['edge'])) >= 3
                               and float(r['edge']) > 0])
    line('Against the model', [r for r in singles if r['edge'] and float(r['edge']) < 0])
    print('  (CLV = points better than the DraftKings closing number for the same '
          'bet, spreads and totals; positive means you beat the close.)')
    open_n = sum(r['status'] == 'open' for r in rows)
    if open_n:
        print('  %d bet(s) still open.' % open_n)
