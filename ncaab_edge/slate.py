"""Evaluate a day's upcoming games in every market: spread, total, moneyline.

``evaluate`` is shared by `picks`, `daily`, `alert` and the prediction log,
so all of them see the same numbers. ``candidates`` turns the evaluation
into bets worth considering, with the warning flags `picks` shows.
"""
from datetime import date

import numpy as np

from . import bpi, data, espn, odds, torvik, tracking
from .market import (all_lines, all_moneylines, all_totals, best_line, best_moneyline,
                     best_total, bet_view, market_line, stake_for)

# Default thresholds (overridable on the command line). Smaller edges showed
# no reliable profit in backtests.
MIN_SPREAD_EDGE = 3.0      # points
MIN_TOTAL_EDGE = 4.0       # points
MIN_ML_EV = 0.03           # expected return per bet
MIN_ML_HISTORY = 300       # backtest bets needed at that estimated EV to trust it
# Spreads and totals: the backtest win rate itself must beat a coin flip by
# this much, so a generous price alone (say +105) can't make a pick.
MIN_RATE = 0.53
BIG_SPREAD = 20            # spreads this big get half stakes (thin backtests)


def upcoming_games(pred, day):
    """[(event, comp, home_id, away_id)] for D1 games on ``day`` not yet started."""
    rows = []
    for event in espn.scoreboard(day):
        comp = event['competitions'][0]
        sides = {c['homeAway']: c for c in comp['competitors']}
        if set(sides) != {'home', 'away'} or event['status']['type'].get('state') != 'pre':
            continue
        hid, aid = sides['home']['team']['id'], sides['away']['team']['id']
        if hid in pred.profiles.index and aid in pred.profiles.index:
            rows.append((event, comp, hid, aid))
    return rows


def evaluate(pred, day, log=True, fetch_odds=True, quiet=False):
    """One dict per upcoming game with the model's view of every market.

    Keys: event, comp, hid, aid, hname, aname, neutral, game, margin,
    win_prob, healthy_margin, torvik, torvik_total, used_tv, total, used_tt,
    spread (best spread bet dict or None), total_pick, ml.
    With ``log`` the predictions are saved to the prediction log. Without
    ``fetch_odds`` only DraftKings (free, via ESPN) is used: no API credits.
    """
    rows = upcoming_games(pred, day)
    if not rows:
        return []
    mk = odds.markets([day], quiet=quiet) if fetch_odds and day >= date.today() else {'spreads': {}, 'totals': {}, 'h2h': {}}
    events = [r[0] for r in rows]
    tv_map = torvik.upcoming(day, events, pred.teams)
    tt_map = torvik.upcoming.totals
    tv = np.array([tv_map.get(e['id'], np.nan) for e in events], dtype=float)
    tt = np.array([tt_map.get(e['id'], np.nan) for e in events], dtype=float)
    home, away = [r[2] for r in rows], [r[3] for r in rows]
    neutral = [bool(r[1].get('neutralSite')) for r in rows]
    bpi_map = bpi.upcoming(events)
    bp = np.array([bpi_map.get(e['id'], np.nan) for e in events], dtype=float)
    margins, probs = pred.predict(home, away, neutral, torvik_margin=tv, day=day, bpi_margin=bp)
    used_tv = pred.used_torvik.copy()
    healthy, _ = pred.predict(home, away, neutral, use_availability=False,
                              torvik_margin=tv, day=day, bpi_margin=bp)
    totals, used_tt = pred.predict_total(home, away, neutral, torvik_total=tt)

    out = []
    for i, (event, comp, hid, aid) in enumerate(rows):
        hname, aname = pred.name(hid), pred.name(aid)
        g = {'event': event, 'comp': comp, 'hid': hid, 'aid': aid, 'hname': hname,
             'aname': aname, 'neutral': neutral[i], 'day': day,
             'game': '%s %s %s' % (aname, 'vs' if neutral[i] else 'at', hname),
             'margin': float(margins[i]), 'win_prob': float(probs[i]),
             'healthy_margin': float(healthy[i]), 'torvik': float(tv[i]),
             'torvik_total': float(tt[i]), 'used_tv': bool(used_tv[i]),
             'model': 'ESPN+Torvik' if used_tv[i] else 'ESPN only',
             'total': float(totals[i]) if totals is not None else None,
             'used_tt': bool(used_tt[i]) if totals is not None else False}
        pred.cur_ats = pred.bundle if used_tv[i] else pred.bundle.get('fallback', pred.bundle)
        g['spread'] = best_line(pred, margins[i], all_lines(event['id'], comp, mk['spreads']))
        if g['spread']:
            g['spread']['side_text'] = bet_view(pred, margins[i], g['spread']['line'],
                                                hname, aname)[1]
            g['spread']['bundle'] = pred.cur_ats
        g['total_pick'] = best_total(pred.totals_bundle(g['used_tt']), g['total'],
                                     all_totals(event['id'], comp, mk)) \
            if g['total'] is not None else None
        g['ml'] = best_moneyline(pred.ml_calibration(g['used_tv']), float(probs[i]),
                                 all_moneylines(event['id'], comp, mk))
        out.append(g)
    if log:
        tracking.record(out)
    return out


EARLY_MONTHS = (11, 12)

# `picks --locks`: only the most reliable kinds of pick. Spreads of 20+ points
# covered about 50% on seasons the model hadn't seen, and long-shot moneylines
# lose most of the time on a thin backtest edge.
LOCK_MAX_SPREAD = 20.0
LOCK_MAX_ML_PRICE = 250


def _mark_locks(picks):
    """Hold back picks that aren't locks, with the reason (once each)."""
    for c in picks:
        why = lock_reason(c)
        if why and not (c['flags'] and c['flags'][0].startswith('not a lock')):
            c['flags'] = [why] + c['flags']
            c['major'] = True


def lock_reason(c):
    """Why a pick isn't a lock (None if it is)."""
    if c['market'] == 'spread' and abs(c['g']['spread']['line']) >= LOCK_MAX_SPREAD:
        return 'not a lock: spread of %d+ points' % LOCK_MAX_SPREAD
    if c['market'] == 'ml' and c['price'] > LOCK_MAX_ML_PRICE:
        return 'not a lock: long shot (longer than +%d)' % LOCK_MAX_ML_PRICE
    if c['market'] == 'total':
        return 'not a lock: over/unders showed no edge in backtests'
    return None


def early_backup_flag(g):
    """Warning (holds the pick back) for a November-December game rated by the
    ESPN-only backup model, i.e. with no Torvik prediction. Rosters turn over
    every year and early on a team's stats are only a few games deep: in
    backtests, backup-model edges of 3+ pts covered 51.4% of 3,233 bets in
    Nov-Dec (52.4% breaks even at -110); from January on, 53%."""
    if g.get('used_tv', True) or g['day'].month not in EARLY_MONTHS:
        return None
    return ('early season with no Torvik rating: the ESPN-only model\'s picks have been '
            'coin flips in Nov-Dec (51% in backtests)')


def _ml_absence_flag(pred, g, b, min_ml):
    """(text, major) about a guessed absence behind a moneyline bet, or None.

    The bet is re-rated as if everyone plays. Major (the pick is held back)
    when its EV then falls below ``min_ml``; a note when the EV drops by 2+
    points but still qualifies."""
    from scipy.stats import norm
    from . import model
    from .market import american_to_profit
    cal = pred.ml_calibration(g.get('used_tv', True))
    if not cal or abs(g['healthy_margin'] - g['margin']) < 0.05:
        return None
    sb = pred.bundle if g.get('used_tv', True) else pred.bundle.get('fallback', pred.bundle)
    p_home = float(norm.cdf(g['healthy_margin'] / sb['sigma']))
    mkt_home = b['market_prob'] if b['side'] == 'home' else 1 - b['market_prob']
    p = float(model.blend(p_home, mkt_home, cal['k']))
    p = p if b['side'] == 'home' else 1 - p
    ev = p * american_to_profit(b['price']) - (1 - p)
    if ev >= min_ml and b['ev'] - ev < 0.02:
        return None
    who = _outs(pred, g)
    if ev < min_ml:
        return 'edge depends on %s being out (EV %+.1f%% if everyone plays)' % (
            who, 100 * ev), True
    return 'assumes %s is out: EV %+.1f%% if everyone plays (still a pick)' % (
        who, 100 * ev), False


ABSENCE_NOTE_PTS = 1.5   # a guessed absence worth this much of a spread edge gets a note


def _outs(pred, g):
    """'Trent Perry (UCLA), ...': the top players assumed out in this game."""
    outs = ['%s (%s)' % (r.player, pred.teams[r.team_id]['abbreviation'])
            for tid in (g['hid'], g['aid']) for r in pred.lineup(tid).itertuples() if r.out]
    return ', '.join(outs) or 'absences'


def _spread_flags(pred, g):
    """(flags, major) warning signs for the model's spread bet."""
    best = g['spread']
    home_side = best['edge'] >= 0
    flags, major = [], False
    cur, opening = market_line(g['comp'])
    if cur is not None and opening is not None:
        # home_line rising = market moving toward the away team
        against = (opening - cur) if home_side else (cur - opening)
        if against <= -1.5:
            flags.append('line moved %.1f pts AGAINST this side since opening' % -against)
            major = major or against <= -2
        elif against >= 1.5:
            flags.append('line moved %.1f pts toward this side since opening (good sign)'
                         % against)
    h_edge = g['healthy_margin'] + best['line']
    same_side = (h_edge >= 0) == home_side
    if not same_side or abs(h_edge) < 3 <= abs(best['edge']):
        flags.append('edge depends on %s being out (%.1f pts if everyone plays)'
                     % (_outs(pred, g), abs(h_edge) if same_side else -abs(h_edge)))
        major = True
    elif abs(best['edge']) - abs(h_edge) >= ABSENCE_NOTE_PTS:
        flags.append('assumes %s is out: %.1f-pt edge if everyone plays (still a pick)'
                     % (_outs(pred, g), abs(h_edge)))
    if np.isfinite(g['torvik']):
        tv_edge = g['torvik'] + best['line']
        flags.append('Torvik agrees' if (tv_edge >= 0) == home_side
                     else 'Torvik disagrees (alone he\'d take the other side)')
    if abs(best['line']) >= 20:
        flags.append('big spread: backtests are thinner and noisier here')
    post = postseason_flag(pred, g)
    if post:
        flags.append(post)
    early = early_backup_flag(g)
    if early:
        flags.insert(0, early)
        major = True
    return flags, major


def postseason_flag(pred, g):
    """A caution for tournament games, where the backtest has few bets."""
    event = g.get('event')
    kind = data.event_kind(event) if event else None
    if kind not in ('conf', 'ncaa', 'other_post'):
        return None
    rec = (pred.bundle.get('by_kind') or {}).get(kind, {}).get('close', (None, 0))
    return '%s: only %d backtest bets with a 3+ pt edge at closing lines (%s), too few to ' \
        'confirm an edge' % (data.KIND_NAME[kind], rec[1],
                             '%.0f%% won' % (100 * rec[0]) if rec[1] else 'none')


def qualifies(g, market, min_spread=MIN_SPREAD_EDGE, min_total=MIN_TOTAL_EDGE,
              min_ml=MIN_ML_EV):
    """Whether a game's best bet in ``market`` passes the thresholds (ignoring
    warning flags)."""
    if market == 'spread':
        b = g['spread']
        return bool(b and b['ev'] > 0 and abs(b['edge']) >= min_spread and
                    b['rate'] >= MIN_RATE)
    if market == 'total':
        b = g['total_pick']
        return bool(b and b['ev'] > 0 and b['edge'] >= min_total and b['rate'] >= MIN_RATE)
    b = g['ml']
    return bool(b and b['ev'] >= min_ml and (b['hist_roi'] or 0) > 0 and
                b['hist_n'] >= MIN_ML_HISTORY)


# Totals are left out by default: six seasons of backtests found no edge
# against closing totals (see README). `picks --type ou` still shows them.
DEFAULT_MARKETS = ('spread', 'ml')


def candidates(pred, games, sizing, markets=DEFAULT_MARKETS,
               min_spread=MIN_SPREAD_EDGE, min_total=MIN_TOTAL_EDGE, min_ml=MIN_ML_EV,
               locks=False):
    """Bets worth considering, each a dict with market, label, price, book,
    ev, prob, stake, flags, major and a `bet` command to log it.

    A spread and a moneyline on the same game are near-duplicates, so only
    the better of the two is kept; a total on the same game is separate.
    With ``locks``, picks that aren't locks (see lock_reason) are held back
    with the reason, and a game's lock is preferred over its non-lock.
    """
    out = []
    for g in games:
        per_game = []
        if 'spread' in markets and qualifies(g, 'spread', min_spread=min_spread):
            b = g['spread']
            flags, major = _spread_flags(pred, g)
            team = b['side_text'].rsplit(' ', 1)[0]
            fav = g['hname'] if g['margin'] >= 0 else g['aname']
            per_game.append({
                'market': 'spread', 'label': b['side_text'], 'bet': b['side_text'],
                'price': b['price'], 'book': b['book'], 'ev': b['ev'], 'prob': b['rate'],
                'break_even': b['break_even'], 'flags': flags, 'major': major, 'g': g,
                'why': 'Model (%s): %s by %.1f -> edge %.1f pts | est. cover %.1f%% vs '
                       '%.1f%% needed' % (g['model'], fav, abs(g['margin']), abs(b['edge']),
                                          100 * b['rate'], 100 * b['break_even']),
                'team': team})
        if 'ml' in markets and qualifies(g, 'ml', min_ml=min_ml):
            b = g['ml']
            team = g['hname'] if b['side'] == 'home' else g['aname']
            flags = ['backtest: %+.1f%% per bet on %d moneyline bets with estimated EV 3%%+'
                     % (100 * b['hist_roi'], b['hist_n'])]
            post = postseason_flag(pred, g)
            if post:
                flags.append(post)
            absent = _ml_absence_flag(pred, g, b, min_ml)
            if absent:
                flags.insert(0, absent[0])
            early = early_backup_flag(g)
            if early:
                flags.insert(0, early)
            per_game.append({
                'market': 'ml', 'label': '%s ML' % team, 'bet': '%s ML' % team,
                'price': b['price'], 'book': b['book'], 'ev': b['ev'], 'prob': b['prob'],
                'break_even': b['break_even'], 'flags': flags, 'major': bool(early or (absent and absent[1])), 'g': g,
                'why': 'Model (%s): %s win chance %.1f%% (market %.1f%%, model alone %.1f%%) '
                       'vs %.1f%% needed' % (
                           g['model'], team, 100 * b['prob'], 100 * b['market_prob'],
                           100 * (g['win_prob'] if b['side'] == 'home' else 1 - g['win_prob']),
                           100 * b['break_even']),
                'team': team})
        if locks:
            _mark_locks(per_game)
        if len(per_game) > 1:   # spread and moneyline: keep the better one
            per_game = [max(per_game, key=lambda c: (not c['major'], c['ev']))]
        if 'total' in markets and qualifies(g, 'total', min_total=min_total):
            b = g['total_pick']
            label = '%s %g' % (b['side'].capitalize(), b['line'])
            flags = []
            if np.isfinite(g['torvik_total']):
                agrees = (g['torvik_total'] - b['line'] >= 0) == (b['side'] == 'over')
                flags.append('Torvik agrees (projects %.0f)' % g['torvik_total'] if agrees else
                             'Torvik disagrees (projects %.0f)' % g['torvik_total'])
            per_game.append({
                'market': 'total', 'label': label,
                'bet': '%s %s %g' % (g['hname'], b['side'], b['line']),
                'price': b['price'], 'book': b['book'], 'ev': b['ev'], 'prob': b['rate'],
                'break_even': b['break_even'], 'flags': flags, 'major': False, 'g': g,
                'why': 'Model total %.1f vs %g -> edge %.1f pts | est. %.1f%% vs %.1f%% needed'
                       % (g['total'], b['line'], b['edge'], 100 * b['rate'],
                          100 * b['break_even']),
                'team': g['hname']})
        if locks:
            _mark_locks(per_game)   # the total, added above
        out += per_game
    for c in out:
        c['stake'], c['stake_pct'] = stake_for(c['prob'], c['price'], sizing)
        if c['market'] == 'spread' and abs(c['g']['spread']['line']) >= BIG_SPREAD:
            c['stake_pct'] /= 2
            if c['stake'] is not None:
                c['stake'] = round(c['stake'] / 2, 2 if c['stake'] < 40 else 0)
            c['flags'] = [f + ' (half stake)' if f.startswith('big spread') else f
                          for f in c['flags']]
    out.sort(key=lambda c: (c['major'], -c['ev']))
    return out
