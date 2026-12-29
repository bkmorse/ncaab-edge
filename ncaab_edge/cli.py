"""NCAAB predictor command line.

    python -m ncaab_edge update
    python -m ncaab_edge daily [--date YYYY-MM-DD]
    python -m ncaab_edge matchup HOME AWAY [--neutral]
    python -m ncaab_edge rankings [--top N]
    python -m ncaab_edge tournament BRACKET.csv [-n SIMS]
    python -m ncaab_edge teams [SEARCH]
    python -m ncaab_edge lineup TEAM

Global options --out "Player" / --back "Player" (repeatable) override the
automatic guess of which top players are unavailable.

Command-line interface (argument parsing and dispatch).
"""
import argparse


from . import odds
from .cmd_bets import cmd_bet, cmd_bets, cmd_parlay
from .cmd_predict import cmd_daily, cmd_lineup, cmd_matchup, cmd_picks, cmd_rankings, cmd_teams, cmd_tournament
from .market import VALUE_EDGE
from .predictor import Predictor, update


def main(argv=None):
    p = argparse.ArgumentParser(prog='ncaab', description='NCAA men\'s basketball '
                                'predictor using ESPN data.')
    p.add_argument('--no-update', action='store_true',
                   help='Use the saved model even if it is not from today.')
    p.add_argument('--refresh-odds', action='store_true',
                   help='Fetch new FanDuel/BetOnline odds now instead of reusing '
                   'ones under an hour old (uses 1 credit; daily budget applies).')
    p.add_argument('--out', action='append', default=[], metavar='PLAYER',
                   help='Treat this player as unavailable (repeatable).')
    p.add_argument('--back', action='append', default=[], metavar='PLAYER',
                   help='Treat this player as available even if he missed '
                   'the last game (repeatable).')
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('update', help='Download new games and retrain the model.')
    d = sub.add_parser('daily', help='Predict every D1 game on a date.')
    d.add_argument('--date', help='YYYY-MM-DD (default: today)')
    d.add_argument('--value', type=float, metavar='PTS', nargs='?', const=VALUE_EDGE,
                   help='Only games where the model disagrees with the line by '
                   'PTS or more (default %g).' % VALUE_EDGE)
    m = sub.add_parser('matchup', help='Predict a game between two teams.')
    m.add_argument('home', help='Home team (abbreviation or name, e.g. PUR, purdue)')
    m.add_argument('away', help='Away team')
    m.add_argument('--neutral', action='store_true', help='Neutral-site game')
    m.add_argument('--line', action='append', default=[], metavar='"[BOOK:] TEAM +/-N"',
                   help='Your sportsbook\'s line, e.g. "FanDuel: FSU +3" '
                   '(repeatable, one per book).')
    r = sub.add_parser('rankings', help='Power rankings for all D1 teams.')
    r.add_argument('--top', type=int, default=25)
    t = sub.add_parser('tournament', help='Monte Carlo a 64-team bracket CSV.')
    t.add_argument('filename')
    t.add_argument('-n', '--num-sims', type=int, default=10000)
    t.add_argument('--seed', type=int, default=None)
    pk = sub.add_parser('picks', help='Top N recommended bets for a date.')
    pk.add_argument('-n', type=int, default=5, help='How many picks (default 5)')
    pk.add_argument('--date', help='YYYY-MM-DD (default: today)')
    pk.add_argument('--min-edge', type=float, default=3.0,
                    help='Minimum model edge in points (default 3; smaller edges '
                    'showed no reliable profit in backtests)')
    pk.add_argument('--include-flagged', action='store_true',
                    help='Fill the list with picks that have warning signs if needed')
    bt = sub.add_parser('bet', help='Log a bet, e.g. bet "FSU +2" --price -109 '
                        '--book BetOnline --stake 20')
    bt.add_argument('bet', help='Team and spread you bet, e.g. "SYR -2.5" or "FSU pk"')
    bt.add_argument('--price', type=float, default=-110, help='American odds (default -110)')
    bt.add_argument('--book', help='Sportsbook, e.g. BetOnline or FanDuel')
    bt.add_argument('--stake', type=float, default=1.0, help='Amount risked (default 1)')
    bt.add_argument('--vs', help='Opponent, if the team has more than one game soon')
    bt.add_argument('--date', help='Game date YYYY-MM-DD (default: next game)')
    bt.add_argument('--note', help='Optional note')
    pl = sub.add_parser('parlay', help='Log a parlay, e.g. parlay "A +3" "B -2" '
                        '--book FanDuel --stake 5')
    pl.add_argument('legs', nargs='+', help='Each leg as team and spread')
    pl.add_argument('--book', help='Sportsbook')
    pl.add_argument('--stake', type=float, default=1.0, help='Amount risked (default 1)')
    pl.add_argument('--price', type=float, help='Parlay odds as quoted, e.g. 257 for +257 '
                    '(default: computed from leg prices)')
    pl.add_argument('--leg-prices', help='Comma-separated leg prices, e.g. "-115,-110" '
                    '(default: the book\'s current prices, else -110)')
    pl.add_argument('--note', help='Optional note')
    bs = sub.add_parser('bets', help='Show logged bets and results (settles finished games).')
    bs.add_argument('--all', action='store_true', help='Show every bet')
    bs.add_argument('--last', type=int, default=25, help='Show the last N bets (default 25)')
    bs.add_argument('--delete', metavar='ID', help='Delete a bet by id')
    lu = sub.add_parser('lineup', help='Show a team\'s top players and who is out.')
    lu.add_argument('team')
    s = sub.add_parser('teams', help='List team names/abbreviations.')
    s.add_argument('search', nargs='?')
    args = p.parse_args(argv)

    if args.cmd == 'update':
        update()
        return
    odds.FORCE_REFRESH = args.refresh_odds
    pred = Predictor(auto_update=not args.no_update, out=args.out, back=args.back)
    {'picks': cmd_picks, 'bet': cmd_bet, 'parlay': cmd_parlay, 'bets': cmd_bets, 'lineup': cmd_lineup, 'daily': cmd_daily, 'matchup': cmd_matchup, 'rankings': cmd_rankings,
     'tournament': cmd_tournament, 'teams': cmd_teams}[args.cmd](args, pred)
