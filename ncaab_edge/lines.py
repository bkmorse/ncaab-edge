"""Historical betting lines for finished games (for training and backtests).

ESPN keeps them in different places depending on the season:
  * 2026 season on: DraftKings opening and closing lines in the game summary
    ("pickcenter").
  * 2024-2025: only in ESPN's core odds API (ESPN BET, or another book).
  * 2022-2023: a "consensus" line in the summary, with no opening number.

Every game gets the same fields, in the model's conventions:
  spread_open / spread_close: expected HOME margin (-(home spread)), so a
      home team favored by 3.5 is +3.5
  total_open / total_close: the over/under
  ml_home / ml_away: closing American moneyline prices
Missing values are NaN. ``source`` says where the numbers came from.

``clean`` removes lines that can't be trusted before they're used. ESPN's
data often has the teams swapped for neutral-site games: in the 2022-2023
consensus lines (the spread names one favorite, the same provider's
moneyline the other, and the moneyline matches the results), and in the
openers of later seasons (an opener of +7.5 closing at -7.5, with Torvik
agreeing with the close). A swapped line looks like a big model edge that
always wins, so these made the model look far better than it is. See
``clean`` for the rules.
"""
import math

from . import espn

CORE_ODDS = ('https://sports.core.api.espn.com/v2/sports/basketball/leagues/'
             'mens-college-basketball/events/%s/competitions/%s/odds')
NAN = float('nan')
FIELDS = ['spread_open', 'spread_close', 'total_open', 'total_close',
          'ml_home', 'ml_away']
# Core-API providers in order of preference (in-game "live" odds never count).
PREFERRED = ['DraftKings', 'ESPN BET', 'consensus', 'Caesars Sportsbook']


def _num(v):
    """'-3.5', 'o145.5', '+120', 'EVEN', 3.5 -> float (NaN if unusable)."""
    if v is None:
        return NAN
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().lower().lstrip('ou')
    if s in ('even', 'ev', 'pk', 'pick'):
        return 0.0 if s in ('pk', 'pick') else 100.0
    try:
        return float(s)
    except ValueError:
        return NAN


def _empty(source=None):
    out = dict.fromkeys(FIELDS, NAN)
    out['source'] = source
    return out


def from_pickcenter(pc):
    """Lines from a summary's pickcenter entry (DraftKings or consensus)."""
    out = _empty((pc.get('provider') or {}).get('name'))
    ps = (pc.get('pointSpread') or {}).get('home') or {}
    if 'close' in ps or 'open' in ps:
        out['spread_open'] = -_num((ps.get('open') or {}).get('line'))
        out['spread_close'] = -_num((ps.get('close') or {}).get('line'))
    if math.isnan(out['spread_close']) and pc.get('spread') is not None:
        out['spread_close'] = -_num(pc['spread'])
    tot = (pc.get('total') or {}).get('over') or {}
    out['total_open'] = _num((tot.get('open') or {}).get('line'))
    out['total_close'] = _num((tot.get('close') or {}).get('line'))
    if math.isnan(out['total_close']) and pc.get('overUnder') is not None:
        out['total_close'] = _num(pc['overUnder'])
    ml = pc.get('moneyline') or {}
    for side in ('home', 'away'):
        price = _num(((ml.get(side) or {}).get('close') or {}).get('odds'))
        if math.isnan(price):
            price = _num((pc.get(side + 'TeamOdds') or {}).get('moneyLine'))
        out['ml_' + side] = price
    if out['source'] == 'consensus':      # consensus numbers have no opener
        out['spread_open'] = out['total_open'] = NAN
    return out


def _core_pick(items):
    usable = [i for i in items if 'live' not in
              ((i.get('provider') or {}).get('name') or '').lower()
              and i.get('spread') is not None]
    for name in PREFERRED:
        for i in usable:
            if (i.get('provider') or {}).get('name') == name:
                return i
    return usable[0] if usable else None


def from_core(items):
    """Lines from ESPN's core odds API items."""
    it = _core_pick(items or [])
    if not it:
        return None
    name = (it.get('provider') or {}).get('name')
    out = _empty('core:%s' % name)
    home = it.get('homeTeamOdds') or {}
    away = it.get('awayTeamOdds') or {}
    out['spread_close'] = -_num(it.get('spread'))
    out['total_close'] = _num(it.get('overUnder'))
    out['ml_home'] = _num(home.get('moneyLine'))
    out['ml_away'] = _num(away.get('moneyLine'))
    # Only trust an opener from books known to store a real one.
    if name in ('ESPN BET', 'DraftKings'):
        opened = (home.get('open') or {}).get('pointSpread') or {}
        out['spread_open'] = -_num(opened.get('american'))
        out['total_open'] = _num(((it.get('open') or {}).get('total') or {})
                                 .get('american'))
    return out


def historical(game_id):
    """Lines for one finished game (see module docstring).

    The summary's line (DraftKings, or consensus in older seasons) is used
    when it has one; only games without one ask the core odds API.
    """
    pc = ((espn.summary(game_id) or {}).get('pickcenter') or [None])[0]
    if pc:
        found = from_pickcenter(pc)
        if not math.isnan(found['spread_close']):
            return found
    try:
        core = from_core((espn.get(CORE_ODDS % (game_id, game_id), ttl=None) or {})
                         .get('items'))
    except RuntimeError:   # ESPN unreachable: treat as no line
        core = None
    if core and not math.isnan(core['spread_close']):
        return core
    return _empty()


def table(game_ids, cache=True):
    """{field: [values]} for many games, aligned with ``game_ids``.

    Lines of finished games never change, so they are saved to
    data/lines.csv and only new games are looked up.
    """
    import pandas as pd
    from .paths import DATA_DIR
    path = DATA_DIR / 'lines.csv'
    known = pd.read_csv(path, dtype={'game_id': str}).set_index('game_id') \
        if cache and path.exists() else pd.DataFrame(columns=FIELDS + ['source'])
    new = [g for g in dict.fromkeys(game_ids) if g not in known.index]
    if new:
        add = pd.DataFrame([historical(g) for g in new], index=pd.Index(new, name='game_id'))
        known = pd.concat([known, add])
        if cache:
            DATA_DIR.mkdir(exist_ok=True)
            known.to_csv(path, index_label='game_id')
    rows = known.reindex(list(game_ids))
    out = {f: [float(v) for v in rows[f]] for f in FIELDS}
    out['source'] = [None if pd.isna(v) else v for v in rows['source']]
    return out


OLD_SOURCES = ('consensus', 'teamrankings')   # 2022-2023 summary providers
OPEN_FLIP = 6.0


def clean(hl, neutral):
    """Blank out untrustworthy spreads and moneylines (totals are kept).

    Removed: (1) any game whose spread and moneyline disagree about the
    favorite (spread of 2.5+); (2) every neutral-site game from the old
    consensus sources, where swapped teams were common and can't always be
    detected; (3) opening spreads of neutral-site games, for the same reason;
    (4) any opener on the other side of zero from the close by more than
    OPEN_FLIP points (real lines rarely move that far). Returns (cleaned
    copy of hl, number of games with a closing line or moneyline blanked).
    """
    import numpy as np
    out = {k: (np.array(v, dtype=float) if k != 'source' else list(v)) for k, v in hl.items()}
    sp, mh, ma = out['spread_close'], out['ml_home'], out['ml_away']
    checkable = np.isfinite(sp) & np.isfinite(mh) & np.isfinite(ma) & (np.abs(sp) >= 2.5)
    inconsistent = checkable & ((sp > 0) != (mh < ma))
    old = np.array([s in OLD_SOURCES for s in out['source']])
    drop = inconsistent | (old & np.asarray(neutral, dtype=bool))
    n = int((drop & (np.isfinite(sp) | np.isfinite(mh))).sum())
    so = out['spread_open']
    bad_open = np.asarray(neutral, dtype=bool) | (
        (np.sign(so) != np.sign(sp)) & (np.abs(so - sp) > OPEN_FLIP))
    for f in ('spread_open', 'spread_close', 'ml_home', 'ml_away'):
        out[f][drop] = np.nan
    so[bad_open] = np.nan
    return out, n
