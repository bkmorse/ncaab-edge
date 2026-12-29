"""Bet tracker commands: bet, parlay, bets."""
import json
import re
from datetime import date, timedelta

import numpy as np

from . import bets, espn, odds, torvik
from .market import fmt_price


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
