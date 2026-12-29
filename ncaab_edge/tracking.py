"""Prediction log: every pre-game prediction, graded once the game is final.

The backtest says how the model *would have* done; this records how it
actually does, live. Every time `picks`, `daily` or `alert` evaluates a game
that hasn't started, its prediction and the best available bet in each
market are saved to predictions.csv (one row per game; the first prediction
with betting lines is kept, since betting early is the plan). After the game,
`ncaab record` fills in the score and DraftKings' closing numbers and reports
the record.

Lines here use the HOME team's spread as posted (-3.5 = home favored by 3.5).
"""
import csv
import math
from datetime import date, datetime

from . import espn, lines
from .paths import PREDICTIONS_FILE

FIELDS = [
    'game_id', 'game_date', 'logged_at', 'home_id', 'away_id', 'neutral', 'model',
    'pred_margin', 'win_prob', 'torvik_margin', 'pred_total', 'torvik_total',
    'spread_book', 'spread_home_line', 'spread_price', 'spread_side', 'spread_edge',
    'spread_rate', 'spread_ev', 'spread_pick',
    'total_book', 'total_line', 'total_price', 'total_side', 'total_edge',
    'total_rate', 'total_ev', 'total_pick',
    'ml_book', 'ml_side', 'ml_price', 'ml_prob', 'ml_ev', 'ml_pick',
    'home_pts', 'away_pts', 'close_home_line', 'close_total', 'graded_at',
]


def load():
    if not PREDICTIONS_FILE.exists():
        return []
    with open(PREDICTIONS_FILE) as f:
        return list(csv.DictReader(f))


def save(rows):
    PREDICTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = PREDICTIONS_FILE.with_suffix('.tmp')
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in FIELDS})
    tmp.replace(PREDICTIONS_FILE)


def _f(x, fmt='%.2f'):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return ''
    return fmt % x


def row_for(g):
    """A prediction-log row from one slate.evaluate() game."""
    from .slate import qualifies   # import here: slate imports this module
    r = {'game_id': g['event']['id'], 'game_date': g['day'].isoformat(),
         'logged_at': datetime.now().isoformat(timespec='minutes'),
         'home_id': g['hid'], 'away_id': g['aid'], 'neutral': int(g['neutral']),
         'model': g['model'], 'pred_margin': _f(g['margin']), 'win_prob': _f(g['win_prob'], '%.4f'),
         'torvik_margin': _f(g['torvik']), 'pred_total': _f(g['total']),
         'torvik_total': _f(g['torvik_total'])}
    s = g['spread']
    if s:
        r.update(spread_book=s['book'], spread_home_line=_f(s['line'], '%g'),
                 spread_price=_f(s['price'], '%g'),
                 spread_side='home' if s['edge'] >= 0 else 'away',
                 spread_edge=_f(abs(s['edge'])), spread_rate=_f(s['rate'], '%.4f'),
                 spread_ev=_f(s['ev'], '%.4f'), spread_pick=int(qualifies(g, 'spread')))
    t = g['total_pick']
    if t:
        r.update(total_book=t['book'], total_line=_f(t['line'], '%g'),
                 total_price=_f(t['price'], '%g'), total_side=t['side'],
                 total_edge=_f(t['edge']), total_rate=_f(t['rate'], '%.4f'),
                 total_ev=_f(t['ev'], '%.4f'), total_pick=int(qualifies(g, 'total')))
    m = g['ml']
    if m:
        r.update(ml_book=m['book'], ml_side=m['side'], ml_price=_f(m['price'], '%g'),
                 ml_prob=_f(m['prob'], '%.4f'), ml_ev=_f(m['ev'], '%.4f'),
                 ml_pick=int(qualifies(g, 'ml')))
    return r


def _has_lines(r):
    return bool(r.get('spread_book') or r.get('total_book') or r.get('ml_book'))


def record(games):
    """Add predictions for games not logged yet. A game logged before any
    lines were posted is replaced once lines exist; otherwise the first
    prediction stands."""
    if not games:
        return 0
    rows = load()
    index = {r['game_id']: i for i, r in enumerate(rows)}
    n = 0
    for g in games:
        new = row_for(g)
        i = index.get(new['game_id'])
        if i is None:
            index[new['game_id']] = len(rows)
            rows.append(new)
            n += 1
        elif not _has_lines(rows[i]) and _has_lines(new):
            rows[i] = new
            n += 1
    if n:
        save(rows)
    return n


def grade(today=None):
    """Fill in final scores and closing lines for finished games. Returns count."""
    today = today or date.today()
    rows = load()
    boards, n = {}, 0
    for r in rows:
        if r.get('graded_at') or date.fromisoformat(r['game_date']) > today:
            continue
        day = date.fromisoformat(r['game_date'])
        if day not in boards:
            boards[day] = {e['id']: e for e in espn.scoreboard(day)}
        ev = boards[day].get(r['game_id'])
        if not ev or not ev['status']['type'].get('completed'):
            continue
        pts = {c['homeAway']: int(c['score']) for c in ev['competitions'][0]['competitors']}
        close = lines.historical(r['game_id'])
        r.update(home_pts=pts['home'], away_pts=pts['away'],
                 close_home_line=_f(-close['spread_close'], '%g'),
                 close_total=_f(close['total_close'], '%g'),
                 graded_at=datetime.now().isoformat(timespec='minutes'))
        n += 1
    if n:
        save(rows)
    return n


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------
def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def profit_per_unit(price):
    price = float(price) if price not in (None, '') else -110.0
    return 100.0 / -price if price < 0 else price / 100.0


def spread_result(r):
    """(+1 won / -1 lost / 0 push, clv in points) for the logged spread bet."""
    line = _num(r['spread_home_line'])
    margin = int(r['home_pts']) - int(r['away_pts'])
    home = r['spread_side'] == 'home'
    cover = (margin + line) * (1 if home else -1)
    close = _num(r.get('close_home_line'))
    clv = None if close is None else (line - close) * (1 if home else -1)
    return (cover > 0) - (cover < 0), clv


def total_result(r):
    line = _num(r['total_line'])
    total = int(r['home_pts']) + int(r['away_pts'])
    over = r['total_side'] == 'over'
    diff = (total - line) * (1 if over else -1)
    close = _num(r.get('close_total'))
    clv = None if close is None else (close - line) * (1 if over else -1)
    return (diff > 0) - (diff < 0), clv


def ml_result(r):
    home_won = int(r['home_pts']) > int(r['away_pts'])
    return 1 if home_won == (r['ml_side'] == 'home') else -1, None


def summarize(rows, market, only_picks=False):
    """{'w','l','p','roi','clv','beat','n_clv'} for one market's logged bets."""
    fn = {'spread': spread_result, 'total': total_result, 'ml': ml_result}[market]
    w = l = p = 0
    units = 0.0
    clvs = []
    for r in rows:
        if not r.get('graded_at') or not r.get(market + '_book'):
            continue
        if only_picks and r.get(market + '_pick') != '1':
            continue
        res, clv = fn(r)
        if res > 0:
            w += 1
            units += profit_per_unit(r[market + '_price'])
        elif res < 0:
            l += 1
            units -= 1
        else:
            p += 1
        if clv is not None:
            clvs.append(clv)
    n = w + l
    return {'w': w, 'l': l, 'p': p, 'n': n, 'win': w / n if n else None,
            'roi': units / (n + p) if n + p else None,
            'clv': sum(clvs) / len(clvs) if clvs else None,
            'beat': sum(c > 0 for c in clvs), 'n_clv': len(clvs)}


def by_edge(rows, market, buckets):
    """[(lo, hi, summary)] for the market's logged bets by edge size."""
    out = []
    for lo, hi in buckets:
        sel = [r for r in rows if r.get(market + '_edge') and
               lo <= float(r[market + '_edge']) < hi]
        out.append((lo, hi, summarize(sel, market)))
    return out


def accuracy(rows):
    """Straight-up and margin/total errors of graded games vs the closing line."""
    g = [r for r in rows if r.get('graded_at')]
    out = {'games': len(g)}
    if not g:
        return out
    margin = [(float(r['pred_margin']), int(r['home_pts']) - int(r['away_pts']),
               _num(r.get('close_home_line'))) for r in g]
    decided = [(p, a) for p, a, _ in margin if a != 0]
    out['winner'] = sum((p >= 0) == (a > 0) for p, a in decided) / len(decided)
    both = [(p, a, c) for p, a, c in margin if c is not None]
    if both:
        out['n_margin'] = len(both)
        out['mae'] = sum(abs(p - a) for p, a, _ in both) / len(both)
        out['close_mae'] = sum(abs(-c - a) for _, a, c in both) / len(both)
    tot = [(float(r['pred_total']), int(r['home_pts']) + int(r['away_pts']),
            _num(r.get('close_total'))) for r in g if r.get('pred_total')]
    tot = [t for t in tot if t[2] is not None]
    if tot:
        out['n_total'] = len(tot)
        out['total_mae'] = sum(abs(p - a) for p, a, _ in tot) / len(tot)
        out['close_total_mae'] = sum(abs(c - a) for _, a, c in tot) / len(tot)
    return out
