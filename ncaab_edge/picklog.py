"""Recommendation log: every bet `picks` recommended, graded after the game.

Separate from your own bet log (bets.csv) and from the prediction log
(predictions.csv, every game). This holds only what the tool actually told
you to bet, at the price and book it named, so you can see how its advice
did. Stored in picks_log.csv in the ncaab-edge home folder.

A pick is logged the first time it's shown (by `picks`, the evening alert or
the line watcher): one row per game, market and side, at that first price,
since betting early is the plan. Grading uses ESPN's final score; closing line
value (CLV) compares the recommended number with the DraftKings close:
  spread: points better than the closing spread (positive = beat the close)
  ml:     percentage points of win probability better than the close
  total:  points better than the closing total (lower for an over, higher for an under)
"""
import csv
import math
from datetime import date, datetime

from . import espn, lines, model
from .paths import PICKS_LOG_FILE

FIELDS = ['id', 'shown_at', 'source', 'rank', 'game_id', 'game_date', 'market',
          'team_id', 'opp_id', 'team_home', 'neutral', 'bet', 'line', 'price', 'book',
          'edge', 'prob', 'ev', 'stake_pct', 'stake', 'flags',
          'status', 'team_pts', 'opp_pts', 'units', 'profit', 'close', 'clv', 'graded_at']
SOURCES = {'picks': '`ncaab picks`', 'alert': 'evening alert', 'watch': 'line watcher'}


def load():
    if not PICKS_LOG_FILE.exists():
        return []
    with open(PICKS_LOG_FILE) as f:
        return list(csv.DictReader(f))


def save(rows):
    PICKS_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = PICKS_LOG_FILE.with_suffix('.tmp')
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in FIELDS})
    tmp.replace(PICKS_LOG_FILE)


def _key(r):
    return r['game_id'], r['market'], r['team_id']


def row_for(c, source, rank):
    """A log row from one slate.candidates() pick."""
    g = c['g']
    if c['market'] == 'spread':
        b = g['spread']
        home = b['edge'] >= 0
        line = b['line'] if home else -b['line']      # from the bet team's side
        edge = abs(b['edge'])
    elif c['market'] == 'total':     # team = home side; bet says Over/Under
        b = g['total_pick']
        home, line, edge = True, b['line'], abs(b['edge'])
    else:
        home = g['ml']['side'] == 'home'
        line, edge = '', ''
    team, opp = (g['hid'], g['aid']) if home else (g['aid'], g['hid'])
    return {'shown_at': datetime.now().isoformat(timespec='minutes'), 'source': source,
            'rank': rank, 'game_id': g['event']['id'], 'game_date': g['day'].isoformat(),
            'market': c['market'], 'team_id': team, 'opp_id': opp, 'team_home': int(home),
            'neutral': int(bool(g['neutral'])),
            'bet': c['label'].split(' (')[0] if c['market'] != 'total' else c['bet'],
            'line': '%g' % line if line != '' else '', 'price': '%+d' % c['price'],
            'book': c['book'], 'edge': '%.1f' % edge if edge != '' else '',
            'prob': '%.4f' % c['prob'], 'ev': '%.4f' % c['ev'],
            'stake_pct': '%.4f' % c['stake_pct'],
            'stake': '%.2f' % c['stake'] if c['stake'] is not None else '',
            'flags': ' | '.join(c['flags']), 'status': 'open'}


def record(picks, source='picks'):
    """Log picks not logged before (first showing wins). Returns how many."""
    if not picks:
        return 0
    rows = load()
    seen = {_key(r) for r in rows}
    next_id = max([int(r['id']) for r in rows] or [0]) + 1
    n = 0
    for rank, c in enumerate(picks, 1):
        r = row_for(c, source, rank)
        if _key(r) in seen:
            continue
        r['id'] = str(next_id)
        next_id += 1
        rows.append(r)
        seen.add(_key(r))
        n += 1
    if n:
        save(rows)
    return n


def _profit(price):
    price = float(price)
    return 100.0 / -price if price < 0 else price / 100.0


def grade(today=None):
    """Settle open picks whose games are final. Returns how many."""
    today = today or date.today()
    rows = load()
    boards, n = {}, 0
    for r in rows:
        if r['status'] != 'open':
            continue
        day = date.fromisoformat(r['game_date'])
        if day > today:
            continue
        if day not in boards:
            boards[day] = {e['id']: e for e in espn.scoreboard(day)}
        ev = boards[day].get(r['game_id'])
        if not ev:
            continue
        state = ev['status']['type']
        if state.get('name') in ('STATUS_POSTPONED', 'STATUS_CANCELED'):
            r.update(status='void', units='0', profit='0', graded_at=_now())
            n += 1
            continue
        if not state.get('completed'):
            continue
        pts = {c['team']['id']: int(c['score']) for c in ev['competitions'][0]['competitors']}
        tp, op = pts[r['team_id']], pts[r['opp_id']]
        home = r['team_home'] == '1'
        close = lines.historical(r['game_id'])
        if r['market'] == 'spread':
            margin = tp - op + float(r['line'])
            status = 'won' if margin > 0 else 'lost' if margin < 0 else 'push'
            if math.isfinite(close['spread_close']):
                cl = -close['spread_close'] if home else close['spread_close']
                r['close'] = '%g' % cl
                r['clv'] = '%+.1f' % (float(r['line']) - cl)
        elif r['market'] == 'total':
            over = ' over ' in ' %s ' % r['bet'].lower()
            diff = (tp + op - float(r['line'])) * (1 if over else -1)
            status = 'won' if diff > 0 else 'lost' if diff < 0 else 'push'
            tc = close.get('total_close', float('nan'))
            if math.isfinite(tc):
                r['close'] = '%g' % tc
                r['clv'] = '%+.1f' % ((tc - float(r['line'])) * (1 if over else -1))
        else:
            status = 'won' if tp > op else 'lost'
            mine, theirs = (close['ml_home'], close['ml_away']) if home else \
                (close['ml_away'], close['ml_home'])
            if math.isfinite(mine) and math.isfinite(theirs):
                p_close = float(model.no_vig(mine, theirs))
                p_mine = float(model.implied(float(r['price'])))
                r['close'] = '%+d' % mine
                r['clv'] = '%+.1f' % (100 * (p_close - p_mine))
        units = {'won': _profit(r['price']), 'lost': -1.0, 'push': 0.0}[status]
        r.update(status=status, team_pts=tp, opp_pts=op, units='%.3f' % units,
                 graded_at=_now())
        if r['stake']:
            r['profit'] = '%.2f' % (units * float(r['stake']))
        n += 1
    if n:
        save(rows)
    return n


def _now():
    return datetime.now().isoformat(timespec='minutes')


def summarize(rows):
    """{'w','l','p','n','win','units','roi','profit','staked','clv','beat','n_clv','open'}."""
    done = [r for r in rows if r['status'] in ('won', 'lost', 'push')]
    w = sum(r['status'] == 'won' for r in done)
    lost = sum(r['status'] == 'lost' for r in done)
    units = sum(float(r['units']) for r in done)
    staked_rows = [r for r in done if r.get('stake')]
    clvs = [float(r['clv']) for r in done if r.get('clv')]
    return {'w': w, 'l': lost, 'p': len(done) - w - lost, 'n': w + lost,
            'win': w / (w + lost) if w + lost else None, 'units': units,
            'roi': units / len(done) if done else None,
            'profit': sum(float(r['profit'] or 0) for r in staked_rows),
            'staked': sum(float(r['stake']) for r in staked_rows),
            'clv': sum(clvs) / len(clvs) if clvs else None,
            'beat': sum(c > 0 for c in clvs), 'n_clv': len(clvs),
            'open': sum(r['status'] == 'open' for r in rows),
            'exp_win': (sum(float(r['prob']) for r in done if r['status'] != 'push') /
                        (w + lost)) if w + lost else None}


# --------------------------------------------------------------------------
# Picks you bet (matched against your bet log, bets.csv)
# --------------------------------------------------------------------------
def _bet_legs(bet_rows):
    """(leg, parent bet) for every single bet and every parlay leg."""
    import json
    for b in bet_rows:
        if b.get('kind') == 'parlay':
            for leg in json.loads(b.get('legs') or '[]'):
                yield leg, b
        elif b.get('game_id'):
            yield b, b


def _same_bet(pick, leg):
    market = leg.get('market') or 'spread'
    if str(leg.get('game_id')) != pick['game_id'] or market != pick['market']:
        return False
    if market == 'total':
        return (leg.get('side') or '').lower() in pick['bet'].lower().split()
    return str(leg.get('team_id')) == pick['team_id']


def match_bets(rows, bet_rows):
    """{pick id: {'kind': 'single'|'parlay', 'bet_id', 'line', 'price', 'compare'}} for
    the picks you bet. ``compare`` (singles only) is 'better', 'same' or 'worse':
    your number against the recommended one (the line first, then the price)."""
    out = {}
    legs = list(_bet_legs(bet_rows))
    for r in rows:
        for leg, parent in legs:
            if not _same_bet(r, leg):
                continue
            single = parent.get('kind') != 'parlay'
            m = {'kind': 'single' if single else 'parlay', 'bet_id': parent['id'],
                 'line': leg.get('line'), 'price': leg.get('price') if not single
                 else parent.get('price'), 'compare': None}
            if single:
                m['compare'] = _compare(r, m)
            if r['id'] not in out or (single and out[r['id']]['kind'] == 'parlay'):
                out[r['id']] = m
    return out


def _compare(pick, m):
    """'better' / 'same' / 'worse' for your bet vs the recommended number."""
    try:
        price, rec_price = float(m['price']), float(pick['price'])
    except (TypeError, ValueError):
        return None
    if pick['market'] in ('spread', 'total') and pick['line'] and m['line'] not in (None, ''):
        mine, rec = float(m['line']), float(pick['line'])
        if pick['market'] == 'total' and 'over' in pick['bet'].lower().split():
            mine, rec = -mine, -rec          # a lower total is better for an over
        if abs(mine - rec) >= 0.25:
            return 'better' if mine > rec else 'worse'
    a, b = _profit(price), _profit(rec_price)
    return 'same' if abs(a - b) < 1e-9 else ('better' if a > b else 'worse')


# --------------------------------------------------------------------------
# One day's results (for the evening alert)
# --------------------------------------------------------------------------
def day_report(day, rows=None):
    """Lines describing how ``day``'s recommendations did, or [] if none."""
    rows = load() if rows is None else rows
    mine = [r for r in rows if r['game_date'] == day.isoformat()]
    if not mine:
        return []
    s = summarize(mine)
    head = '%s\'s picks: ' % day.strftime('%a %b %-d')
    if not s['n'] and not s['p']:
        return [head + '%d still open.' % s['open']]
    text = head + '%d-%d%s, %+.2f units' % (s['w'], s['l'], '-%d' % s['p'] if s['p'] else '',
                                           s['units'])
    if s['n_clv']:
        text += ', beat the close on %d of %d' % (s['beat'], s['n_clv'])
    if s['open']:
        text += ' (%d still open)' % s['open']
    lines = [text]
    for r in sorted(mine, key=lambda r: int(r['id'])):
        if r['status'] in ('won', 'lost', 'push'):
            lines.append('  %-5s %s %s (%s-%s)' % (r['status'], r['bet'], r['price'],
                                                  r['team_pts'], r['opp_pts']))
    total = summarize(rows)
    if total['n']:
        lines.append('All picks so far: %d-%d, %+.2f units' % (total['w'], total['l'],
                                                              total['units']))
    return lines


JUDGE_AFTER = 100   # graded picks before the record says much


def _win_counts(rows):
    """(wins, [P(k wins) for k = 0..n]) for graded picks, if each pick's claimed
    win chance were right."""
    graded = [r for r in rows if r['status'] in ('won', 'lost')]
    dist = [1.0]
    for p in (float(r['prob']) for r in graded):
        dist = [(dist[k] if k < len(dist) else 0) * (1 - p) +
                (dist[k - 1] * p if k else 0) for k in range(len(dist) + 1)]
    return sum(r['status'] == 'won' for r in graded), dist


def chance_at_most(rows):
    """Chance of this few wins or fewer, if the claimed win chances were right."""
    wins, dist = _win_counts(rows)
    return sum(dist[:wins + 1])


def chance_at_least(rows):
    """Chance of this many wins or more, if the claimed win chances were right."""
    wins, dist = _win_counts(rows)
    return sum(dist[wins:])


def _odds(p):
    return 'about 1 time in {:,}'.format(int(round(1 / p, -1 if p < 0.1 else 0))) \
        if p < 0.5 else 'more often than not'


def verdict(rows):
    """One line on whether there are enough results to judge, and if so,
    whether the picks are winning as often as claimed."""
    s = summarize(rows)
    n = s['n']
    if not n:
        return []
    if n < JUDGE_AFTER:
        if s['win'] < s['exp_win']:
            return ['Too early to judge: %d of %d graded picks. A record this bad or worse '
                    'happens %s even when the claimed odds are right, so watch closing line '
                    'value for now.' % (n, JUDGE_AFTER, _odds(chance_at_most(rows)))]
        return ['Too early to judge: %d of %d graded picks. Winning more than claimed this '
                'early is mostly luck too; watch closing line value for now.'
                % (n, JUDGE_AFTER)]
    if chance_at_most(rows) < 0.025:
        word = 'WORSE than claimed, beyond what luck explains: time to rethink the picks.'
    elif chance_at_least(rows) < 0.025:
        word = 'better than claimed, beyond what luck explains.'
    else:
        word = 'in line with the claimed rate (the gap is within normal luck).'
    return ['%d graded picks: won %.1f%% vs %.1f%% claimed, %+.1f units. That is %s'
            % (n, 100 * s['win'], 100 * s['exp_win'], s['units'], word)]
