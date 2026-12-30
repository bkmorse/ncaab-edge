"""Bart Torvik's T-Rank game predictions (https://barttorvik.com).

Uses the season schedule file <season>_super_sked.json. Each row holds two
predictions:
  * field 54: the prediction archived before the game was played. Used for
    finished games (an honest input for training and backtests).
  * field 4: the prediction from *current* ratings. For finished games it
    includes later results (it backtests far too well: 8.5 MAE, better than
    Vegas), so it is only used for games not yet played.

Torvik is free; please don't hammer it. The current season is downloaded at
most every 6 hours, past seasons once.
"""
import difflib
import json
import re
import sys
from datetime import date, datetime

import numpy as np

from . import espn
from .data import DATA_DIR

URL = 'https://barttorvik.com/%d_super_sked.json'
NAMES_FILE = DATA_DIR / 'torvik_names.json'  # Torvik name -> ESPN team id
PRED = re.compile(r'^(.+?) (-?[\d.]+), (\d+)-(\d+) \((\d+)%\)$')


def _norm(name):
    n = name.lower().replace('&', 'and')
    n = re.sub(r'\bst\b\.?', 'state', n)
    n = n.replace('connecticut', 'uconn').replace('saint ', 'st ')
    return re.sub(r'[^a-z0-9]+', ' ', n).strip()


stale_note = None   # set when barttorvik.com can't be reached and an older copy is used


def _schedule(season):
    """Torvik's season file. If his site can't be reached (down, or refusing
    requests), the last saved copy is used, with a warning, rather than
    failing: it still has his predictions for upcoming games as of that copy."""
    global stale_note
    current = season >= espn_season()
    try:
        return espn.get(URL % season, ttl=6 * 3600 if current else None, retries=2) or []
    except RuntimeError:
        path = espn._cache_path(URL % season)
        if not path.exists():
            raise
        when = datetime.fromtimestamp(path.stat().st_mtime).strftime('%b %d %I:%M %p')
        if stale_note is None:
            print('Warning: couldn\'t reach barttorvik.com; using Torvik\'s predictions saved %s.'
                  % when, file=sys.stderr)
        stale_note = when
        return json.loads(path.read_text()) or []


def espn_season(today=None):
    today = today or date.today()
    return today.year + 1 if today.month >= 8 else today.year


def _parse(text, team1, team2):
    """'Duke -3.1, 76-73 (62%)' -> predicted margin for team1 (None if n/a)."""
    m = PRED.match(text or '')
    if not m:
        return None
    fav, spread = m.group(1), abs(float(m.group(2)))
    if fav == team1:
        return spread
    if fav == team2:
        return -spread
    return None


def predictions(season):
    """[(date, away_name, home_name, neutral, home_margin, final, total)].

    For neutral sites 'home' is Torvik's second-listed team. total is his
    projected combined score (NaN if unknown).
    """
    out = []
    for r in _schedule(season):
        try:
            t1, t2, neutral = r[8], r[14], bool(r[7])
            day = datetime.strptime(r[1], '%m/%d/%y').date()
        except (IndexError, TypeError, ValueError):
            continue
        final = bool(r[27]) and bool(r[28])
        total = np.nan
        if final:
            pre = r[54] if isinstance(r[54], list) and len(r[54]) > 2 else None
            margin1 = _parse(pre[2], t1, t2) if pre else None
            if pre and margin1 is not None:
                try:  # more precise than the rounded text
                    margin1 = np.sign(margin1) * abs(float(pre[3]) - float(pre[4]))
                    total = float(pre[3]) + float(pre[4])
                except (ValueError, TypeError, IndexError):
                    pass
        else:
            margin1 = _parse(r[4], t1, t2)
            m = PRED.match(r[4] or '')
            if m:
                total = float(m.group(3)) + float(m.group(4))
        if margin1 is None:
            continue
        # "t1 at t2": t2 is home, so home margin = -(t1 margin)
        out.append((day, t1, t2, neutral, -margin1, final, total))
    return out


def match_to_espn(preds, games_by_day, teams, seed=None):
    """{espn_game_id: torvik home margin (ESPN home orientation)}.

    Projected totals for the same games end up in match_to_espn.totals.

    games_by_day: {date: [(game_id, home_id, away_id)]}

    Torvik and ESPN spell many schools differently ("Mississippi" / "Ole
    Miss"), so names are learned: fuzzy-matched games vote for a Torvik name
    -> ESPN team mapping, then games with one known team assign the other.
    """
    from collections import Counter, defaultdict
    names = {tid: _norm(t.get('location', '')) for tid, t in teams.items()}
    alt = {tid: _norm(t.get('displayName', '')) for tid, t in teams.items()}

    def sim(tv, tid):
        a = _norm(tv)
        return max(difflib.SequenceMatcher(None, a, names.get(tid, '')).ratio(),
                   difflib.SequenceMatcher(None, a, alt.get(tid, '')).ratio() * 0.95)

    votes = defaultdict(Counter)
    for name, tid in (seed or {}).items():         # names learned earlier
        votes[name][tid] += 1000
    for day, away, home, *_ in preds:              # pass 1: fuzzy names
        if home in votes and away in votes:
            continue
        for gid, hid, aid in games_by_day.get(day, []):
            straight = min(sim(home, hid), sim(away, aid))
            swapped = min(sim(home, aid), sim(away, hid))
            if max(straight, swapped) >= 0.8:
                pair = (hid, aid) if straight >= swapped else (aid, hid)
                votes[home][pair[0]] += 1
                votes[away][pair[1]] += 1
    mapping = {n: c.most_common(1)[0][0] for n, c in votes.items()}
    for _ in range(2):                              # pass 2: by elimination
        for day, away, home, *_ in preds:
            known = [(n, mapping[n]) for n in (home, away) if n in mapping]
            unknown = [n for n in (home, away) if n not in mapping]
            if len(known) != 1 or len(unknown) != 1:
                continue
            for gid, hid, aid in games_by_day.get(day, []):
                if known[0][1] in (hid, aid):
                    other = aid if known[0][1] == hid else hid
                    votes[unknown[0]][other] += 1
        mapping = {n: c.most_common(1)[0][0] for n, c in votes.items()}

    out, totals = {}, {}
    for day, away, home, _neutral, home_margin, _final, *rest in preds:
        h, a = mapping.get(home), mapping.get(away)
        for gid, hid, aid in games_by_day.get(day, []):
            if (h, a) == (hid, aid):
                out[gid] = home_margin
            elif (h, a) == (aid, hid):   # listed the other way round
                out[gid] = -home_margin
            else:
                continue
            totals[gid] = rest[0] if rest else np.nan
    match_to_espn.mapping = mapping
    match_to_espn.totals = totals
    return out


def game_feature(games, teams):
    """Torvik pre-game home margin for each historical ESPN game (NaN if none).

    Returns a Series aligned with ``games``; projected totals are in
    game_feature.totals (same alignment)."""
    by_day = {}
    for g in games.itertuples():
        by_day.setdefault(date.fromisoformat(g.date), []).append(
            (g.game_id, g.home_id, g.away_id))
    matched, totals, names = {}, {}, {}
    for season in sorted(games['season'].unique()):
        matched.update(match_to_espn(predictions(int(season)), by_day, teams))
        totals.update(match_to_espn.totals)
        names.update(match_to_espn.mapping)
    NAMES_FILE.parent.mkdir(exist_ok=True)
    NAMES_FILE.write_text(json.dumps(names, indent=0, sort_keys=True))
    game_feature.totals = games['game_id'].map(totals)
    return games['game_id'].map(matched)


def upcoming(day, events, teams):
    """{espn_event_id: torvik home margin} for games on ``day``.

    Projected totals for the same games end up in upcoming.totals."""
    by_day = {day: [(e['id'],
                     *[c['team']['id'] for side in ('home', 'away')
                       for c in e['competitions'][0]['competitors']
                       if c['homeAway'] == side])
                    for e in events]}
    preds = [p for p in predictions(espn_season(day)) if p[0] == day]
    seed = json.loads(NAMES_FILE.read_text()) if NAMES_FILE.exists() else None
    out = match_to_espn(preds, by_day, teams, seed=seed)
    upcoming.totals = match_to_espn.totals
    return out
