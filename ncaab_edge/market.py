"""Betting lines, prices and edges: odds math shared by the commands."""
import re

import numpy as np

from . import model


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
