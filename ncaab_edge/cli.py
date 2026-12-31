"""NCAAB predictor command line.

    ncaab update [--install]         download new games, retrain (--install: every morning)
    ncaab picks [-n 5] [--date D]    best bets: spreads and moneylines
    ncaab daily [--date D]           every game on a date
    ncaab matchup HOME AWAY          one game in detail
    ncaab picklog                    how the recommended bets did
    ncaab record                     how logged predictions did
    ncaab bankroll [AMOUNT]          bet sizing
    ncaab alert [--install]          nightly pick notifications
    ncaab alert --watch [--install]  alert when new lines are posted
    ncaab dashboard                  charts of your results (local web page)
    ncaab bet / parlay / bets        bet tracker
    ncaab rankings / tournament / lineup / teams

Options --out "Player" / --back "Player" (repeatable) override the automatic
guess of which top players are unavailable. They, --no-update and
--refresh-odds go before or after the command:
    ncaab matchup fsu syracuse --out "Rancik" --back "Sadiq White"

Command-line interface (argument parsing and dispatch).
"""
import argparse
from datetime import date, timedelta

from . import alert, dashboard, odds
from .cmd_bets import cmd_bet, cmd_bets, cmd_parlay
from .cmd_matchup import cmd_matchup
from .cmd_predict import (cmd_bankroll, cmd_daily, cmd_lineup, cmd_picklog, cmd_picks,
                          cmd_rankings, cmd_record, cmd_teams, cmd_tournament)
from .slate import MIN_ML_EV, MIN_SPREAD_EDGE, MIN_TOTAL_EDGE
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
    # The same options also work after the command (`ncaab matchup fsu syracuse
    # --out Rancik`), which is how most tools read. They get their own names
    # here and are merged into the ones above after parsing.
    common = argparse.ArgumentParser(add_help=False)
    g = common.add_argument_group('options for any command (before or after it)')
    g.add_argument('--no-update', dest='no_update_after', action='store_true',
                   help='Use the saved model even if it is not from today.')
    g.add_argument('--refresh-odds', dest='refresh_odds_after', action='store_true',
                   help='Fetch new FanDuel/BetOnline odds now (3 credits).')
    g.add_argument('--out', dest='out_after', action='append', default=[], metavar='PLAYER',
                   help='Treat this player as unavailable (repeatable).')
    g.add_argument('--back', dest='back_after', action='append', default=[], metavar='PLAYER',
                   help='Treat this player as available (repeatable).')
    sub = p.add_subparsers(dest='cmd', required=True)
    _add = sub.add_parser

    def add_parser(name, **kw):
        return _add(name, parents=[common], **kw)
    sub.add_parser = add_parser
    up = sub.add_parser('update', help='Download new games and retrain the model.')
    up.add_argument('--install', action='store_true',
                    help='Retrain every morning automatically (macOS launchd)')
    up.add_argument('--time', default='06:00', help='Time for --install, HH:MM (default 06:00)')
    up.add_argument('--uninstall', action='store_true', help='Remove the morning retrain')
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
    t = sub.add_parser('tournament', help='Odds for every NCAA tournament team (the real '
                       'bracket from ESPN, or a bracket file).')
    t.add_argument('filename', nargs='?', help='A 64-team bracket file (default: the real '
                   'bracket from ESPN, once announced)')
    t.add_argument('--season', type=int, help='Season by ending year, e.g. 2025 for 2024-25')
    t.add_argument('--as-of', metavar='YYYY-MM-DD', help='Replay from this date: later '
                   'games count as unplayed and ratings use only earlier games')
    t.add_argument('--semis', metavar='REGION-REGION', help='Final Four pairing, e.g. '
                   'East-South (default: from ESPN once set, else the NCAA rule)')
    t.add_argument('-n', '--num-sims', type=int, default=10000)
    t.add_argument('--seed', type=int, default=None)
    pk = sub.add_parser('picks', help='Top N recommended bets for a date.')
    pk.add_argument('-n', type=int, default=5, help='How many picks (default 5)')
    pk.add_argument('--date', help='YYYY-MM-DD (default: today)')
    pk.add_argument('--type', choices=['spread', 'ml', 'ou'],
                    help='Only one kind of bet: spread, ml (moneyline) or ou '
                    '(over/under). Default: the best of spreads and moneylines. '
                    'Over/unders showed no edge in backtests')
    pk.add_argument('--market', action='append', choices=['spread', 'total', 'ml'],
                    help=argparse.SUPPRESS)   # older spelling of --type
    pk.add_argument('--min-edge', type=float, default=MIN_SPREAD_EDGE,
                    help='Minimum spread edge in points (default %g; smaller edges '
                    'showed no reliable profit in backtests)' % MIN_SPREAD_EDGE)
    pk.add_argument('--min-total-edge', type=float, default=MIN_TOTAL_EDGE,
                    help='Minimum over/under edge in points (default %g)' % MIN_TOTAL_EDGE)
    pk.add_argument('--min-ml-ev', type=float, default=MIN_ML_EV,
                    help='Minimum moneyline expected return, e.g. 0.03 = 3%%%% '
                    '(default %g)' % MIN_ML_EV)
    pk.add_argument('--locks', action='store_true',
                    help='Only the most reliable kinds of pick: spreads under 20 points and '
                    'moneylines at +250 or shorter (the rest are listed as left out)')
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
    pl = sub.add_parser('picklog', help='How the recommended bets did (grades finished games).')
    pl.add_argument('--since', metavar='YYYY-MM-DD', help='Only picks from this date on')
    pl.add_argument('-n', type=int, default=15, help='How many recent picks to list (default 15)')
    rc = sub.add_parser('record', help='How the logged predictions did (grades finished games).')
    rc.add_argument('--since', metavar='YYYY-MM-DD', help='Only games from this date on')
    bk = sub.add_parser('bankroll', help='Show or set the bankroll used to size bets.')
    bk.add_argument('amount', type=float, nargs='?', help='Set the starting bankroll')
    bk.add_argument('--kelly', type=float, help='Fraction of full Kelly (default 0.25)')
    bk.add_argument('--max-pct', type=float, help='Most to risk on one bet, %% of '
                    'bankroll (default 3)')
    al = sub.add_parser('alert', help='Check a day\'s picks and notify (for a nightly job).')
    al.add_argument('--date', help='YYYY-MM-DD (default: tomorrow after 3 pm, else today)')
    al.add_argument('-n', type=int, default=5, help='How many picks (default 5)')
    al.add_argument('--always-notify', action='store_true',
                    help='Notify even when nothing qualifies')
    al.add_argument('--install', action='store_true',
                    help='Run the alert every evening (macOS launchd)')
    al.add_argument('--time', default='21:00', help='Time for --install, HH:MM (default 21:00)')
    al.add_argument('--watch', action='store_true',
                    help='Check for newly posted lines (with --install: every --every '
                    'minutes; with --uninstall: remove the watcher)')
    al.add_argument('--every', type=int, default=30,
                    help='Minutes between watcher runs for --install --watch (default 30)')
    al.add_argument('--uninstall', action='store_true', help='Remove the nightly job')
    al.add_argument('--status', action='store_true', help='Show which jobs are installed')
    db = sub.add_parser('dashboard', help='Build a local web page charting your results.')
    db.add_argument('--no-open', action='store_true', help='Write it without opening it')
    lu = sub.add_parser('lineup', help='Show a team\'s top players and who is out.')
    lu.add_argument('team')
    s = sub.add_parser('teams', help='List team names/abbreviations.')
    s.add_argument('search', nargs='?')
    args = p.parse_args(argv)
    args.no_update = args.no_update or args.no_update_after
    args.refresh_odds = args.refresh_odds or args.refresh_odds_after
    args.out = args.out + args.out_after
    args.back = args.back + args.back_after

    if args.cmd == 'update':
        if args.uninstall:
            print('Morning retrain removed.' if alert.uninstall(job='update')
                  else 'No morning retrain was installed.')
        elif args.install:
            hour, minute = _hhmm(args.time)
            path = alert.install_update(hour, minute)
            print('Morning retrain installed: runs `ncaab update` every day at %02d:%02d (or '
                  'when the Mac next wakes, if it was asleep).' % (hour, minute))
            print('  Job file: %s' % path)
            print('  Log:      %s' % (alert.ALERTS_DIR / 'launchd.log'))
            print('  Remove with: ncaab update --uninstall')
        else:
            update()
        return
    if args.cmd == 'alert' and (args.install or args.uninstall or args.status):
        return cmd_alert_setup(args)
    if args.cmd == 'dashboard':
        return dashboard.cmd_dashboard(args)
    if args.cmd == 'picklog':
        return cmd_picklog(args)
    if args.cmd == 'alert' and args.watch:
        odds.FORCE_REFRESH = args.refresh_odds
        alert.watch(lambda: Predictor(auto_update=not args.no_update, out=args.out,
                                      back=args.back), n=args.n)
        return
    if args.cmd == 'picks':
        args.market = tuple(args.market or ('spread', 'ml'))
        if 'total' in args.market:
            print('Note: totals showed no edge against closing totals in six seasons of '
                  'backtests; treat total picks with suspicion.\n')
    odds.FORCE_REFRESH = args.refresh_odds
    pred = Predictor(auto_update=not args.no_update, out=args.out, back=args.back)
    {'picks': cmd_picks, 'bet': cmd_bet, 'parlay': cmd_parlay, 'bets': cmd_bets,
     'lineup': cmd_lineup, 'daily': cmd_daily, 'matchup': cmd_matchup,
     'rankings': cmd_rankings, 'tournament': cmd_tournament, 'teams': cmd_teams,
     'record': cmd_record, 'bankroll': cmd_bankroll,
     'alert': cmd_alert}[args.cmd](args, pred)


def cmd_alert(args, pred):
    alert.run(pred, date.fromisoformat(args.date) if args.date else None, args.n,
              args.always_notify)


def cmd_alert_setup(args):
    if args.uninstall and args.watch:
        print('Line watcher removed.' if alert.uninstall(watcher=True)
              else 'No line watcher was installed.')
        return
    if args.uninstall:
        print('Nightly alert removed.' if alert.uninstall() else 'No nightly alert was installed.')
        return
    if args.install and args.watch:
        if not 5 <= args.every <= 240:
            raise SystemExit('Use --every between 5 and 240 minutes.')
        # lines already posted were covered by picks / the nightly alert
        alert.mark_seen(alert.lined_games([date.today(), date.today() + timedelta(days=1)]))
        path = alert.install_watch(args.every)
        print('Line watcher installed: checks for new DraftKings lines every %d minutes '
              '(not between %d am and %d am).' % (args.every, *alert.QUIET_HOURS))
        print('  It is free unless a new game looks like a pick; then it uses one odds '
              'refresh (3 credits) for FanDuel/BetOnline prices.')
        print('  Job file: %s' % path)
        print('  Log:      %s' % alert.WATCH_LOG)
        print('  Remove with: ncaab alert --watch --uninstall')
        return
    if args.install:
        hour, minute = _hhmm(args.time)
        path = alert.install(hour, minute)
        print('Nightly alert installed: runs every day at %02d:%02d (or when the Mac next '
              'wakes, if it was asleep).' % (hour, minute))
        print('  Job file: %s' % path)
        print('  Reports:  %s/<date>.txt' % alert.ALERTS_DIR)
        print('  Remove with: ncaab alert --uninstall')
        return
    when = alert.installed()
    print('Nightly alert: %s' % ('installed, runs daily at %02d:%02d' % when if when
                                 else 'not installed (ncaab alert --install)'))
    every = alert.watch_installed()
    print('Line watcher:  %s' % ('installed, checks every %d minutes' % every if every
                                 else 'not installed (ncaab alert --watch --install)'))
    up = alert.update_installed()
    print('Morning retrain: %s' % ('installed, runs daily at %02d:%02d' % up if up
                                   else 'not installed (ncaab update --install)'))


def _hhmm(text):
    try:
        hour, minute = (int(x) for x in text.split(':'))
        assert 0 <= hour < 24 and 0 <= minute < 60
    except (ValueError, AssertionError):
        raise SystemExit('Use --time HH:MM, e.g. --time 21:30.')
    return hour, minute
