"""Bankroll and bet sizing (settings.json in the ncaab-edge home folder).

Stakes use fractional Kelly: the Kelly criterion says what fraction of a
bankroll maximizes long-run growth for a given edge; betting a quarter of it
gives up a little growth for much smaller swings, and protects against the
edge estimates being too optimistic. A cap keeps any single bet small.

The current bankroll is the starting amount plus the profit of bets settled
since it was set, so stakes shrink after losses and grow after wins.
"""
import json
from datetime import datetime

from . import bets
from .paths import SETTINGS_FILE

DEFAULTS = {'bankroll': None, 'bankroll_set_at': None, 'kelly': 0.25, 'max_pct': 0.03}


def load():
    s = dict(DEFAULTS)
    if SETTINGS_FILE.exists():
        s.update(json.loads(SETTINGS_FILE.read_text()))
    return s


def save(s):
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(s, indent=2))


def set_bankroll(amount, kelly=None, max_pct=None):
    s = load()
    if amount is not None:
        s['bankroll'] = float(amount)
        s['bankroll_set_at'] = datetime.now().isoformat(timespec='minutes')
    if kelly is not None:
        s['kelly'] = float(kelly)
    if max_pct is not None:
        s['max_pct'] = float(max_pct)
    save(s)
    return s


def status(settle=True):
    """{'start', 'profit', 'bankroll' (current), 'open_risk', 'kelly', 'max_pct'}."""
    s = load()
    if settle:
        try:
            bets.settle()
        except Exception:  # offline: size from what's already settled
            pass
    since = s.get('bankroll_set_at') or ''
    rows = [r for r in bets.load() if (r.get('placed_at') or '') >= since]
    profit = sum(float(r['profit']) for r in rows if r['status'] in ('won', 'lost', 'push')
                 and r.get('profit'))
    open_risk = sum(float(r['stake']) for r in rows if r['status'] == 'open')
    start = s.get('bankroll')
    return {'start': start, 'profit': profit if start else 0.0,
            'bankroll': start + profit if start else None, 'open_risk': open_risk,
            'kelly': s['kelly'], 'max_pct': s['max_pct']}
