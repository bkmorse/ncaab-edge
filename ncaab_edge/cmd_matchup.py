"""`matchup`: one game in detail, laid out so the answer comes first.

Sections, in order: the verdict (bet or not, by the same rules as `picks`),
the prediction, every book's lines side by side, the math behind the best
available bets, players, team stats, and the fine print.
"""
import os
import sys
import textwrap
from datetime import date, datetime, timedelta

import numpy as np

from . import bpi, espn, odds, settings, slate, torvik
from .market import (all_lines, all_moneylines, all_totals, best_line, best_moneyline,
                     bet_view, fmt_line, fmt_price, hist, market_line, parse_line)

BOOK_NAME = {'BetOnline.ag': 'BetOnline'}
INDENT = '  '


# --------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------
def _color():
    return sys.stdout.isatty() and not os.environ.get('NO_COLOR')


def bold(text):
    return '\033[1m%s\033[0m' % text if _color() else text


def dim(text):
    return '\033[2m%s\033[0m' % text if _color() else text


def heading(text):
    print('\n' + bold(text.upper()))


def row(label, value, width=18):
    print('%s%-*s %s' % (INDENT, width, label, value))


def book(name):
    return BOOK_NAME.get(name, name)


def money(x):
    return '$%s' % ('{:,.0f}'.format(x) if abs(x) >= 20 else '{:,.2f}'.format(x))


def side_line(team, line):
    """'Florida State +2.5' / 'Syracuse PK' from that team's own spread."""
    return '%s %s' % (team, 'PK' if line == 0 else '%+g' % line)


# --------------------------------------------------------------------------
# Game lookup
# --------------------------------------------------------------------------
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


def tip_time(event):
    try:
        t = datetime.fromisoformat(event['date'].replace('Z', '+00:00')).astimezone()
    except (KeyError, ValueError):
        return ''
    return t.strftime('%a %b %-d, %-I:%M %p')


# --------------------------------------------------------------------------
# The command
# --------------------------------------------------------------------------
def cmd_matchup(args, pred):
    hid, aid = pred.resolve(args.home), pred.resolve(args.away)
    found = find_game(hid, aid)
    day, event = found if found else (None, None)
    tv = tt = bp = np.nan
    if event:
        tv = torvik.upcoming(day, [event], pred.teams).get(event['id'], np.nan)
        bp = bpi.upcoming([event]).get(event['id'], np.nan)
        tt = torvik.upcoming.totals.get(event['id'], np.nan)
        args.neutral = args.neutral or bool(event['competitions'][0].get('neutralSite'))
    full, _ = pred.predict([hid], [aid], [args.neutral], use_availability=False,
                           torvik_margin=[tv], day=day, bpi_margin=[bp])
    spread, prob = pred.predict([hid], [aid], [args.neutral], torvik_margin=[tv], day=day,
                                bpi_margin=[bp])
    spread, prob = float(spread[0]), float(prob[0])
    used_tv = bool(pred.used_torvik[0])
    pred.cur_ats = pred.ats_bundle(0)
    totals, _ = pred.predict_total([hid], [aid], [args.neutral], torvik_total=[tt])
    total = float(totals[0]) if totals is not None else None
    hname, aname = pred.name(hid), pred.name(aid)

    g = {'hid': hid, 'aid': aid, 'hname': hname, 'aname': aname, 'margin': spread,
         'win_prob': prob, 'healthy_margin': float(full[0]), 'torvik': float(tv),
         'bpi': float(bp),
         'model': 'ESPN+Torvik' if used_tv else 'ESPN only', 'day': day,
         'spread': None, 'ml': None, 'total_pick': None}
    mk = book_lines = None
    if event and event['status']['type'].get('state') == 'pre':
        comp = g['comp'] = event['competitions'][0]
        mk = odds.markets([day], quiet=True)
        book_lines = {
            'spread': all_lines(event['id'], comp, mk['spreads']),
            'total': all_totals(event['id'], comp, mk),
            'ml': all_moneylines(event['id'], comp, mk)}
        g['spread'] = best_line(pred, spread, book_lines['spread'])
        if g['spread']:
            g['spread']['side_text'] = bet_view(pred, spread, g['spread']['line'],
                                                hname, aname)[1]
        g['ml'] = best_moneyline(pred.ml_calibration(used_tv), prob, book_lines['ml'])

    # Header
    sep = 'vs' if args.neutral else 'at'
    print(bold('%s (%s) %s %s (%s)' % (aname, pred.record(aid), sep, hname, pred.record(hid))))
    sub = ['neutral site' if args.neutral else 'at %s' % hname]
    if event:
        sub.insert(0, tip_time(event))
    print(dim(' · '.join(s for s in sub if s)))

    print_verdict(pred, g, event, book_lines)
    print_prediction(g, total, tt)
    if book_lines:
        print_lines(pred, g, book_lines)
        print_bets(pred, g)
    for text in args.line:
        print_book_line(pred, text, hid, aid, spread, hname, aname)
    print_players(pred, g)
    print_stats(pred, aid, hid, aname, hname)
    print_notes(pred, g, mk)


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------
def print_verdict(pred, g, event, book_lines):
    heading('Verdict')
    if not event:
        print(INDENT + 'No scheduled game in the next 4 days: prediction only, no lines.')
        return
    if event['status']['type'].get('state') != 'pre':
        print(INDENT + 'This game has started or finished: no bet.')
        return
    if not book_lines['spread'] and not book_lines['ml']:
        print(INDENT + 'No lines posted yet. Check back later (or let the watcher tell you).')
        return
    sizing = settings.status(settle=False)
    cands = slate.candidates(pred, [g], sizing)
    good = [c for c in cands if not c['major']]
    if good:
        c = good[0]
        stake = money(c['stake']) if c['stake'] is not None else \
            '%.1f%% of bankroll' % (100 * c['stake_pct'])
        print(INDENT + bold('BET: %s %s at %s' % (c['label'], fmt_price(c['price']),
                                                  book(c['book']))))
        print('%sExpected %+.1f%% per bet. Suggested stake: %s.' % (INDENT, 100 * c['ev'], stake))
        warn = [f for f in c['flags'] if 'big spread' in f]
        if warn:
            print(INDENT + 'Note: ' + warn[0])
        return
    if cands:
        c = cands[0]
        print(INDENT + bold('CAUTION: %s %s at %s looks like value, but:' % (
            c['label'], fmt_price(c['price']), book(c['book']))))
        for f in c['flags']:
            if 'AGAINST' in f or 'depends' in f:
                print('%s- %s' % (INDENT, f))
        print(INDENT + 'Wait for news, or skip it.')
        return
    print(INDENT + bold('NO BET.') + ' The model and the market roughly agree.')
    for label, text in no_bet_reasons(g):
        row(label, text, width=10)


def no_bet_reasons(g):
    """[(market, why it doesn't qualify)]."""
    s, m = g['spread'], g['ml']
    out = []
    if s:
        why = ('picks need %g+' % slate.MIN_SPREAD_EDGE if abs(s['edge']) < slate.MIN_SPREAD_EDGE
               else 'backtest says it doesn\'t pay at this price')
        out.append(('Spread', 'edge %.1f pts (%s at %s); %s' % (
            abs(s['edge']), s['side_text'], book(s['book']), why)))
    if m:
        team = g['hname'] if m['side'] == 'home' else g['aname']
        out.append(('Moneyline', 'worth %+.1f%% (%s %s); picks need %+.0f%%' % (
            100 * m['ev'], team, fmt_price(m['price']), 100 * slate.MIN_ML_EV)))
    return out


def print_prediction(g, total, tt):
    heading('Prediction')
    m, hname, aname = g['margin'], g['hname'], g['aname']
    winner, wp = (hname, g['win_prob']) if m >= 0 else (aname, 1 - g['win_prob'])
    print('%s%s, win chance %.0f%%' % (INDENT, bold('%s by %.1f' % (winner, abs(m))), 100 * wp))
    if np.isfinite(g['torvik']):
        row('Torvik alone', '%s by %.1f' % (hname if g['torvik'] >= 0 else aname,
                                            abs(g['torvik'])))
    else:
        row('Model', 'ESPN stats only (no Torvik prediction for this game)')
    if np.isfinite(g.get('bpi', np.nan)):
        row('ESPN BPI alone', '%s by %.1f' % (hname if g['bpi'] >= 0 else aname, abs(g['bpi'])))
    shift = g['healthy_margin'] - m
    if abs(shift) > 0.05:
        h = g['healthy_margin']
        row('If everyone plays', '%s by %.1f  (absences shift it %.1f pts)'
            % (hname if h >= 0 else aname, abs(h), abs(shift)))
    if total is not None:
        row('Total points', '%.1f%s' % (total, '  (Torvik %.0f)' % tt if np.isfinite(tt) else ''))


def print_lines(pred, g, bl):
    """One row per book: spread (for the model's side), total, moneylines."""
    heading('Lines')
    hname, aname = g['hname'], g['aname']
    lean_home = (g['spread']['edge'] >= 0) if g['spread'] else g['margin'] >= 0
    lean = hname if lean_home else aname
    abbr = {t: pred.teams.get(t, {}).get('abbreviation', '') for t in (g['hid'], g['aid'])}
    books = []
    for src in (bl['spread'], bl['total'], bl['ml']):
        for r in src:
            if r[0] not in books:
                books.append(r[0])
    sp = {b: (l, hp, ap) for b, l, hp, ap in bl['spread']}
    tl = {b: l for b, l, _, _ in bl['total']}
    ml = {b: (hp, ap) for b, hp, ap in bl['ml']}
    spread_head = 'Spread (%s)' % lean
    w = max(18, len(spread_head)) + 2
    print('%s%-12s %-*s %-8s %s' % (INDENT, '', w, spread_head, 'Total', 'Moneyline'))
    for b in books:
        s = ''
        if b in sp:
            line, hp, ap = sp[b]
            mine = line if lean_home else -line
            s = '%-7s %s' % ('PK' if mine == 0 else '%+g' % mine,
                             fmt_price(hp if lean_home else ap))
        t = '%g' % tl[b] if b in tl else ''
        m = '%s %s · %s %s' % (abbr[g['aid']], fmt_price(ml[b][1]), abbr[g['hid']],
                               fmt_price(ml[b][0])) if b in ml else ''
        print('%s%-12s %-*s %-8s %s' % (INDENT, book(b), w, s, t, m))
    cur, opening = market_line(g['comp'])
    if cur is not None and opening is not None and opening != cur:
        toward = hname if cur < opening else aname
        moved = abs(cur - opening)
        note = 'DraftKings opened %s: moved %.1f pts toward %s.' % (
            fmt_line(hname, opening), moved, toward)
        if moved >= 2 and (cur - opening) * (g['margin'] + cur) < 0:
            note += ' That\'s away from the model, which often means news it lacks.'
        print(dim(INDENT + note))


def print_bets(pred, g):
    heading('Best available bets')
    s, m = g['spread'], g['ml']
    if s:
        bet_row('Spread', '%s %s at %s' % (s['side_text'], fmt_price(s['price']), book(s['book'])),
                'edge %.1f pts · covers %.1f%% vs %.1f%% needed · EV %+.1f%%' % (
                    abs(s['edge']), 100 * s['rate'], 100 * s['break_even'], 100 * s['ev']),
                slate.qualifies(g, 'spread'))
    if m:
        team = g['hname'] if m['side'] == 'home' else g['aname']
        bet_row('Moneyline', '%s %s at %s' % (team, fmt_price(m['price']), book(m['book'])),
                'wins %.1f%% vs %.1f%% needed · EV %+.1f%%' % (
                    100 * m['prob'], 100 * m['break_even'], 100 * m['ev']),
                slate.qualifies(g, 'ml'))
    if not s and not m:
        print(INDENT + 'No lines to bet.')


def bet_row(market, bet, detail, ok):
    """Two lines: the bet with a pass/bet mark, then the numbers under it."""
    print('%s%-10s %-44s %s' % (INDENT, market, bet, bold('BET') if ok else dim('pass')))
    print('%s%-10s %s' % (INDENT, '', dim(detail)))


def print_book_line(pred, text, hid, aid, spread, hname, aname):
    label, _, line_text = text.partition(':') if ':' in text else ('Your line', '', text)
    home_line = parse_line(pred, line_text, hid, aid)
    edge, side = bet_view(pred, spread, home_line, hname, aname)
    heading(label.strip())
    print('%s%s -> model edge %.1f pts, lean %s' % (INDENT, fmt_line(hname, home_line),
                                                   abs(edge), side))
    print('%sEdges this size: %s (break-even 52.4%% at -110).' % (INDENT, hist(pred, edge)))


def print_players(pred, g):
    heading('Players (top 3)')
    for tid, name in ((g['aid'], g['aname']), (g['hid'], g['hname'])):
        r = pred.lineup(tid)
        if r.empty:
            row(name, 'no player data yet')
            continue
        playing = ['%s%s' % (p.player, ' (you said back)' if p.why == 'you said back' else '')
                   for p in r.itertuples() if not p.out]
        out = ['%s (%s)' % (p.player, p.why) for p in r.itertuples() if p.out]
        row(name, ', '.join(playing) or '-')
        if out:
            row('', 'OUT: ' + ', '.join(out))


def print_stats(pred, aid, hid, aname, hname):
    heading('Team stats')
    cols = [('srs', 'Rating (SRS)', '%+.1f'), ('adj_off', 'Adj. offense', '%+.1f'),
            ('adj_def', 'Adj. defense', '%+.1f'), ('pace', 'Pace (poss/game)', '%.1f'),
            ('efg', 'Effective FG%', '%.3f'), ('tov_pct', 'Turnover rate', '%.3f'),
            ('orb_pct', 'Off. rebound %', '%.3f'), ('sos', 'Schedule strength', '%+.1f')]
    def short(tid, name):
        return name if len(name) <= 14 else pred.teams.get(tid, {}).get('abbreviation', name[:14])
    print('%s%-20s %14s %14s' % (INDENT, '', short(aid, aname), short(hid, hname)))
    for col, label, f in cols:
        print('%s%-20s %14s %14s' % (INDENT, label, f % pred.profiles.loc[aid, col],
                                     f % pred.profiles.loc[hid, col]))


def print_notes(pred, g, mk):
    notes = []
    if mk is not None:
        if odds.last_note:
            notes.append('FanDuel/BetOnline %s.' % odds.last_note)
        elif not odds.api_key():
            notes.append('DraftKings only: set ODDS_API_KEY to add FanDuel and BetOnline.')
    if g['spread']:
        notes.append('Cover rates are backtests against closing lines; edges this size '
                     'were %s.' % hist(pred, g['spread']['edge']).replace('historically ', ''))
    if g['ml']:
        notes.append('Moneyline win chance blends the model with the market.')
    notes.append('Adj. defense: higher is better. Totals are for reference only: '
                 'no edge in backtests.')
    print()
    for n in notes:
        print(dim(textwrap.fill(n, 96)))
