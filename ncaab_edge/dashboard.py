"""Results dashboard: one local web page with your bets and the model's live record.

`ncaab dashboard` settles bets, grades the prediction log, and writes
dashboard.html in the ncaab-edge home folder (it never leaves your computer),
then opens it in the browser. It shows:

  - bankroll, your record and profit, the model's live record, average CLV
  - your cumulative profit over time
  - the model's qualifying picks (live, from the prediction log), in units
  - closing line value of each graded spread pick
  - live win rate by edge size next to the backtest's
  - your recent bets
  - the recommendations log (every pick the tool showed): units over time,
    claimed vs actual win rates, picks you bet vs skipped, recent picks
"""
import json
import webbrowser
from datetime import datetime
from pathlib import Path

from . import bets, espn, model, picklog, settings, tracking
from .paths import HOME

OUT_FILE = HOME / 'dashboard.html'
TEMPLATE = Path(__file__).with_name('dashboard.html')


def _names():
    try:
        return {tid: t.get('shortDisplayName') or t.get('abbreviation') or tid
                for tid, t in espn.d1_teams().items()}
    except Exception:  # offline: show ids
        return {}


def _bet_label(r, names):
    if r.get('kind') == 'parlay':
        legs = json.loads(r['legs'] or '[]')
        return '%d-leg parlay: %s' % (len(legs), ', '.join(_bet_label(l, names) for l in legs))
    team = names.get(r['team_id'], r['team_id'])
    market = r.get('market') or 'spread'
    if market == 'ml':
        return '%s ML' % team
    if market == 'total':
        return '%s %g (%s game)' % ((r.get('side') or '').capitalize(), float(r['line']), team)
    return '%s %+g' % (team, float(r['line']))


def bet_data(rows, names):
    """Cumulative profit by date and the recent-bets table."""
    settled = sorted((r for r in rows if r['status'] in ('won', 'lost', 'push')),
                     key=lambda r: (r['game_date'], int(r['id'])))
    curve, total = [], 0.0
    for r in settled:
        total += float(r['profit'] or 0)
        if curve and curve[-1]['x'] == r['game_date']:
            curve[-1]['y'] = round(total, 2)
        else:
            curve.append({'x': r['game_date'], 'y': round(total, 2)})
    w = sum(r['status'] == 'won' for r in settled)
    lost = sum(r['status'] == 'lost' for r in settled)
    staked = sum(float(r['stake'] or 0) for r in settled)
    clvs = [float(r['clv']) for r in settled if r.get('clv')]
    recent = [{'date': r['game_date'], 'bet': _bet_label(r, names), 'book': r['book'],
               'price': '%+d' % float(r['price']) if r['price'] else '',
               'stake': float(r['stake'] or 0), 'status': r['status'],
               'profit': float(r['profit']) if r.get('profit') else None,
               'clv': r.get('clv') or ''}
              for r in sorted(rows, key=lambda r: (r['game_date'], int(r['id'])),
                              reverse=True)[:25]]
    return {'curve': curve, 'w': w, 'l': lost, 'p': len(settled) - w - lost,
            'profit': round(total, 2), 'roi': total / staked if staked else None,
            'clv': sum(clvs) / len(clvs) if clvs else None, 'n_clv': len(clvs),
            'open': sum(r['status'] == 'open' for r in rows), 'recent': recent}


def pick_data(rows, names):
    """The model's qualifying picks from the prediction log, graded."""
    graded = sorted((r for r in rows if r.get('graded_at')),
                    key=lambda r: (r['game_date'], r['game_id']))
    curves, clv_bars = {}, []
    for market, fn in (('spread', tracking.spread_result), ('ml', tracking.ml_result)):
        pts, units = [], 0.0
        for r in graded:
            if r.get(market + '_pick') != '1':
                continue
            res, clv = fn(r)
            units += tracking.profit_per_unit(r[market + '_price']) if res > 0 else \
                (-1.0 if res < 0 else 0.0)
            if pts and pts[-1]['x'] == r['game_date']:
                pts[-1]['y'] = round(units, 2)
            else:
                pts.append({'x': r['game_date'], 'y': round(units, 2)})
            if market == 'spread' and clv is not None:
                home = r['spread_side'] == 'home'
                team = names.get(r['home_id' if home else 'away_id'], '?')
                line = float(r['spread_home_line']) * (1 if home else -1)
                clv_bars.append({'x': r['game_date'], 'y': round(clv, 1),
                                 'label': '%s %+g' % (team, line)})
        curves[market] = pts
    summary = {m: tracking.summarize(rows, m, only_picks=True) for m in ('spread', 'ml')}
    return {'curves': curves, 'clv': clv_bars, 'summary': summary,
            'logged': len(rows), 'graded': len(graded)}


CLAIM_BUCKETS = [(0, 0.30, 'Under 30%'), (0.30, 0.50, '30-50%'), (0.50, 0.54, '50-54%'),
                 (0.54, 0.56, '54-56%'), (0.56, 1.01, '56% and up')]


def rec_data(rows, bet_rows, names):
    """The recommendations log: units by market over time, claimed vs actual
    win rates, bet vs skipped, recent picks."""
    matched = picklog.match_bets(rows, bet_rows)
    done = sorted((r for r in rows if r['status'] in ('won', 'lost', 'push')),
                  key=lambda r: (r['game_date'], int(r['id'])))
    curves = {}
    for market in ('spread', 'ml', 'total'):
        pts, units = [], 0.0
        for r in done:
            if r['market'] != market:
                continue
            units += float(r['units'])
            if pts and pts[-1]['x'] == r['game_date']:
                pts[-1]['y'] = round(units, 2)
            else:
                pts.append({'x': r['game_date'], 'y': round(units, 2)})
        curves[market] = pts
    calib = []
    for lo, hi, label in CLAIM_BUCKETS:
        sub = [r for r in done if r['status'] != 'push' and lo <= float(r['prob']) < hi]
        if sub:
            calib.append({'bucket': label, 'n': len(sub),
                          'claimed': sum(float(r['prob']) for r in sub) / len(sub),
                          'actual': sum(r['status'] == 'won' for r in sub) / len(sub)})

    def summary(rs):
        t = picklog.summarize(rs)
        sp = picklog.summarize([r for r in rs if r['market'] == 'spread'])
        return {k: t[k] for k in ('w', 'l', 'p', 'n', 'win', 'units', 'roi', 'open',
                                  'exp_win')} | {'clv': sp['clv'], 'beat': sp['beat'],
                                                 'n_clv': sp['n_clv']}
    recent = []
    for r in sorted(rows, key=lambda r: (r['game_date'], int(r['id'])), reverse=True)[:25]:
        m = matched.get(r['id'])
        recent.append({
            'date': r['game_date'], 'bet': r['bet'],
            'game': ('vs ' if r['team_home'] == '1' or r['neutral'] == '1' else 'at ')
            + names.get(r['opp_id'], r['opp_id']),
            'price': r['price'], 'book': r['book'].replace('.ag', ''), 'ev': float(r['ev']),
            'status': r['status'], 'units': float(r['units']) if r['units'] else None,
            'clv': r['clv'],
            'you': '' if not m else ('parlay' if m['kind'] == 'parlay' else 'bet')})
    return {'curves': curves, 'calib': calib, 'all': summary(rows),
            'bet': summary([r for r in rows if r['id'] in matched]) if matched else None,
            'skipped': summary([r for r in rows if r['id'] not in matched]) if matched
            else None, 'recent': recent, 'n': len(rows)}


def edge_table(rows):
    """Live spread record by edge size next to the backtest's closing-line rate."""
    try:
        bundle = model.load()
    except Exception:
        bundle = None
    out = []
    for lo, hi, s in tracking.by_edge(rows, 'spread', model.EDGE_BUCKETS):
        exp = model.ats_rate(bundle, lo, 'close')[0] if bundle else None
        out.append({'edge': '%d+ pts' % lo if hi == 99 else '%d-%d pts' % (lo, hi),
                    'w': s['w'], 'l': s['l'], 'win': s['win'], 'backtest': exp,
                    'clv': s['clv']})
    return out


def build():
    """Collect everything the page shows (a JSON-able dict)."""
    try:
        bets.settle()
        tracking.grade()
    except Exception:  # offline: show what's already settled
        pass
    names = _names()
    try:
        picklog.grade()
    except Exception:
        pass
    bet_rows, pred_rows = bets.load(), tracking.load()
    sizing = settings.status(settle=False)
    return {'generated': datetime.now().strftime('%b %d, %Y %I:%M %p'),
            'bankroll': sizing['bankroll'], 'start': sizing['start'],
            'bets': bet_data(bet_rows, names), 'picks': pick_data(pred_rows, names),
            'edges': edge_table(pred_rows), 'recs': rec_data(picklog.load(), bet_rows, names)}


def render(data):
    payload = json.dumps(data).replace('</', '<\\/')
    return TEMPLATE.read_text().replace('/*DATA*/null', payload)


def write(path=OUT_FILE):
    path = Path(path)
    path.write_text(render(build()))
    return path


def cmd_dashboard(args):
    path = write()
    print('Dashboard written to %s' % path)
    if not args.no_open:
        webbrowser.open(path.resolve().as_uri())
