"""Bet log: record bets, settle them from ESPN final scores, track results.

Stored in bets.csv in the ncaab-edge home folder (see paths.py), outside
data/. Three markets (the ``market`` column; blank means spread):
  spread: line from the bet team's point of view ("SYR -2.5" = Syracuse
          giving 2.5)
  total:  line is the over/under, side is 'over' or 'under'; the team just
          identifies the game
  ml:     moneyline on the team; line is unused
Closing line value (CLV) compares your number to DraftKings' closing number
(via ESPN), in points, for spreads and totals: positive = you got a better
number than the close.
"""
import csv
import json
from datetime import date, datetime

from . import espn
from .paths import BETS_FILE, DATA_DIR

FIELDS = ['id', 'placed_at', 'game_id', 'game_date', 'team_id', 'opp_id',
          'team_home', 'neutral', 'line', 'price', 'stake', 'book', 'model_margin', 'edge',
          'model', 'status', 'team_pts', 'opp_pts', 'profit', 'close_line', 'clv',
          'note', 'kind', 'legs', 'market', 'side']


def load():
    if not BETS_FILE.exists():
        return []
    with open(BETS_FILE) as f:
        return list(csv.DictReader(f))


def save(rows):
    DATA_DIR.mkdir(exist_ok=True)
    with open(BETS_FILE, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in FIELDS})


def add(**bet):
    rows = load()
    bet['id'] = str(max([int(r['id']) for r in rows] or [0]) + 1)
    bet['placed_at'] = datetime.now().isoformat(timespec='minutes')
    bet['status'] = 'open'
    rows.append(bet)
    save(rows)
    return bet


def delete(bet_id):
    rows = load()
    keep = [r for r in rows if r['id'] != str(bet_id)]
    if len(keep) == len(rows):
        raise SystemExit('No bet with id %s.' % bet_id)
    save(keep)


def profit(price, stake):
    price = float(price)
    return stake * (100.0 / -price if price < 0 else price / 100.0)


def _closing_line(game_id, team_home):
    """DraftKings closing spread for the bet team (None if unavailable)."""
    pc = (espn.summary(game_id) or {}).get('pickcenter') or []
    try:
        home_close = float(pc[0]['pointSpread']['home']['close']['line'])
    except (IndexError, KeyError, TypeError, ValueError):
        return None
    return home_close if team_home else -home_close


def _closing_total(game_id):
    """DraftKings closing over/under (None if unavailable)."""
    pc = (espn.summary(game_id) or {}).get('pickcenter') or []
    try:
        return float(str(pc[0]['total']['over']['close']['line']).lstrip('ou'))
    except (IndexError, KeyError, TypeError, ValueError):
        return None


def decimal(price):
    """American odds -> decimal payout multiplier (-110 -> 1.909)."""
    price = float(price)
    return 1 + (100.0 / -price if price < 0 else price / 100.0)


def american(dec):
    """Decimal multiplier -> American odds (3.57 -> +257)."""
    return round((dec - 1) * 100) if dec >= 2 else round(-100 / (dec - 1))


def parlay_price(leg_prices):
    out = 1.0
    for p in leg_prices:
        out *= decimal(p)
    return american(out)


def _settle_leg(r, boards):
    """Fill in result fields of a single bet / parlay leg if its game is final.
    Returns 'won' / 'lost' / 'push', or None if not final yet."""
    day = date.fromisoformat(r['game_date'])
    if day > date.today():
        return None
    if day not in boards:
        boards[day] = {e['id']: e for e in espn.scoreboard(day)}
    event = boards[day].get(r['game_id'])
    if not event or not event['status']['type'].get('completed'):
        return None
    comp = event['competitions'][0]
    pts = {c['team']['id']: int(c['score']) for c in comp['competitors']}
    tp, op = pts[r['team_id']], pts[r['opp_id']]
    r['team_pts'], r['opp_pts'] = tp, op
    market = r.get('market') or 'spread'
    if market == 'ml':
        return 'won' if tp > op else 'lost'
    if market == 'total':
        over = r.get('side') == 'over'
        cover = (tp + op - float(r['line'])) * (1 if over else -1)
        close = _closing_total(r['game_id'])
        if close is not None:  # over: a lower number than the close is better
            r['close_line'] = close
            r['clv'] = '%+.1f' % ((close - float(r['line'])) * (1 if over else -1))
    else:
        cover = tp - op + float(r['line'])
        close = _closing_line(r['game_id'], str(r['team_home']) == '1')
        if close is not None:
            r['close_line'] = close
            r['clv'] = '%+.1f' % (float(r['line']) - close)
    return 'won' if cover > 0 else ('lost' if cover < 0 else 'push')


def settle():
    """Settle open bets and parlays whose games are final. Returns count settled."""
    rows = load()
    n = 0
    boards = {}
    for r in rows:
        if r['status'] != 'open':
            continue
        stake = float(r['stake'])
        if r.get('kind') == 'parlay':
            legs = json.loads(r['legs'])
            for leg in legs:
                if leg.get('status', 'open') == 'open':
                    res = _settle_leg(leg, boards)
                    if res:
                        leg['status'] = res
            r['legs'] = json.dumps(legs)
            states = [l.get('status', 'open') for l in legs]
            if 'lost' in states:
                r['status'], r['profit'] = 'lost', '%.2f' % -stake
            elif 'open' in states:
                continue  # wait for the remaining legs
            elif all(st == 'push' for st in states):
                r['status'], r['profit'] = 'push', '0.00'
            else:
                if 'push' in states:  # pushed legs drop out of the parlay
                    dec = 1.0
                    for l in legs:
                        if l['status'] == 'won':
                            dec *= decimal(l['price'])
                else:
                    dec = decimal(r['price'])
                r['status'], r['profit'] = 'won', '%.2f' % (stake * (dec - 1))
            clvs = [float(l['clv']) for l in legs if l.get('clv')]
            if clvs:
                r['clv'] = '%+.1f' % (sum(clvs) / len(clvs))
            n += 1
            continue
        res = _settle_leg(r, boards)
        if not res:
            continue
        r['status'] = res
        r['profit'] = {'won': '%.2f' % profit(r['price'], stake),
                       'lost': '%.2f' % -stake, 'push': '0.00'}[res]
        n += 1
    if n:
        save(rows)
    return n
