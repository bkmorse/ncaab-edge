# ncaab-edge

Predicts NCAA men's Division I basketball games and compares the predictions
with sportsbook lines for spreads, totals (over/under) and moneylines. It
combines a model built from ESPN box scores with Bart Torvik's T-Rank
predictions, adjusts for missing players, shows DraftKings, FanDuel and
BetOnline lines, recommends bets and sizes them, alerts you when new lines
post, tracks both your bets and every prediction it makes, and charts the
results on a local dashboard.

Inspired by [roclark/clarktech-ncaab-predictor](https://github.com/roclark/clarktech-ncaab-predictor).

> **A betting tool, not a sure thing.** Over six seasons of backtests, picks
> with a 3+ point edge won about 54.5% against the closing line, and one season
> of the six came in below break-even. You need 52.4% to break even at -110,
> so even good picks lose about 4 times in 10. Bet small and track results.

## Contents

- [Quick start](#quick-start)
- [Daily routine](#daily-routine)
- [Commands](#commands)
- [How it works](#how-it-works)
- [How good is it?](#how-good-is-it)
- [Setup details](#setup-details)
- [Files](#files)
- [Code layout](#code-layout)
- [Development](#development)
- [Caveats](#caveats)

## Quick start

```
git clone https://github.com/bkmorse/ncaab-edge.git
cd ncaab-edge
python3 -m venv .venv    # needs Python 3.10+; on a Mac use /opt/homebrew/bin/python3
.venv/bin/pip install -e .
.venv/bin/ncaab update                      # first run: about an hour, downloads 6 seasons
.venv/bin/ncaab picks                       # today's recommended bets
```

To run `ncaab` from any folder, link it into a folder on your PATH:

```
ln -s "$PWD/.venv/bin/ncaab" /opt/homebrew/bin/ncaab     # or ~/.local/bin, /usr/local/bin
```

Without installing, `./ncaab ...` from the project folder works too. The
examples below just say `ncaab`.

To add FanDuel and BetOnline lines, which is optional, get a free key at
[the-odds-api.com](https://the-odds-api.com) and save it:

```
mkdir -p data && echo "YOUR_KEY" > data/odds_api_key
```

Without a key, everything still works with DraftKings lines only (from ESPN).

## Daily routine

Lines start soft and get sharper as tip-off nears. The model's edge has been
biggest against **opening** lines, so bet early.

| When | Run | Why |
|---|---|---|
| Once | `ncaab bankroll 500`, `ncaab alert --install`, `ncaab alert --watch --install` and `ncaab update --install` | Sizes every pick; notifies you when new lines look like picks, plus an evening summary; retrains at 6 am so commands are fast all day |
| When a "new lines" notification arrives | Check `alerts/watch.txt` (or `ncaab picks --date YYYY-MM-DD`) and bet soon | Opening lines are where the model did best, and they move within hours |
| Morning of the game | `ncaab picks` and check injury news | Override the absence guesses with `--out`/`--back` |
| After you bet | `ncaab bet "TEAM +3.5" --price -110 --book BetOnline --stake 1` | Records the model's view at bet time |
| Next day | `ncaab bets` | Settles results and shows whether you beat the closing line |
| Every few weeks | `ncaab picklog`, `ncaab record` or `ncaab dashboard` | How your bets and the model's live predictions are doing, compared with the backtest |

If a pick depends on a player whose status is unknown, wait for news or skip it.

## Commands

Run `ncaab --help` or `ncaab COMMAND --help` for every option. Teams can be
abbreviations, names or slugs, such as `fsu`, `"florida state"` or `PUR`. In
`matchup`, the home team goes first.

### Predictions

```
ncaab picks                       # top 5 bets today (spreads and moneylines), sized
ncaab picks -n 10 --date 2026-12-30 --min-edge 4
ncaab picks --type spread         # one kind of bet only: spread, ml (moneyline) or ou (over/under)
ncaab picks --locks               # only the most reliable kinds: spreads under 20, moneylines +250 or shorter
ncaab daily                       # every D1 game today: pick, spread, win %, lines
ncaab daily --value               # only games where model and line differ by 3+ pts
ncaab matchup fsu syracuse        # one game: verdict first, then prediction, lines, players
ncaab matchup duke unc --neutral  # hypothetical neutral-site game
ncaab rankings --top 25           # power rankings (full-strength rosters)
ncaab tournament                  # every team's odds in this season's NCAA tournament (from ESPN)
ncaab tournament --season 2025 --as-of 2025-03-18   # replay a past tournament from a date
ncaab tournament example-bracket.csv -n 20000   # simulate your own 64-team bracket file
ncaab lineup syracuse             # a team's top-3 players and who's assumed out
ncaab teams carolina              # look up team names
```

### Injuries and lineups

ESPN has no college injury reports, so the model assumes a top-3 player who
missed his team's last game is still out. Override that when you know better:

```
ncaab matchup fsu syracuse --back "Sadiq White"     # he's playing
ncaab matchup fsu syracuse --out "Rancik"           # he's out
```

Both work with any command, before or after it, and can be repeated. Partial
names work.

### Comparing your own lines

```
ncaab matchup fsu syracuse --line "FanDuel: FSU +3" --line "BetOnline: SYR -2"
```

### March

```
ncaab tournament                  # once the field is announced (Selection Sunday)
ncaab tournament --semis East-South   # set the Final Four pairing if it's not on ESPN yet
ncaab tournament --season 2025 --as-of 2025-03-27   # replay 2025 from the Sweet 16
```

`tournament` with no file reads the real bracket from ESPN: seeds, regions,
the First Four, and every game already played, which it keeps as played. It
then simulates the rest 10,000 times and shows each team's chance of reaching
each round. The Final Four pairing comes from ESPN once the semifinals are
set; before that it uses the NCAA's rule (the best No. 1 seed's region plays
the weakest No. 1 seed's region, judged by the model's ratings).

Future matchups have no Torvik line, so the simulation uses the ESPN-only
model, with the spread of results it showed in past tournament games (it
misses by about 11 points). The model has no proven betting edge in
tournament games (see [How good is it?](#how-good-is-it)), so tournament picks
come with a warning.

### Bet sizing

```
ncaab bankroll 500                # set your bankroll; picks then shows a stake for each bet
ncaab bankroll                    # current bankroll (start + settled profit since you set it)
ncaab bankroll --kelly 0.2 --max-pct 2   # more cautious sizing
```

Stakes use a quarter of the Kelly criterion, which sizes each bet by how big
its edge is, capped at 3% of the bankroll. Full Kelly maximizes long-run growth
only if the edge estimates are exactly right; a quarter of it gives up a
little growth for much smaller swings, and leaves room for the estimates being
optimistic. The bankroll updates itself as bets settle.

### Recommendations log

```
ncaab picklog                     # how the recommended bets did (grades finished games first)
ncaab picklog --since 2027-01-01 -n 30
```

Every bet the tool recommends is saved to `picks_log.csv`: the picks `ncaab
picks` shows, the evening alert's, and the line watcher's. It's separate from
your own bet log and from the prediction log. Each pick is logged once, the
first time it's shown, at that price and book. After the game, `picklog`
shows the record and units at 1 per pick, the profit following the suggested
stakes, closing line value, and the win rate the tool claimed next to the
real one. It also breaks results down by market, by where the pick came from
and by estimated EV, and lists the latest picks.

Until 100 picks are graded, `picklog` says it's too early to judge and how
often a record that bad (or worse) happens by luck alone if the claimed win
chances are right, worked out from each pick's own claimed chance. After
100, it says whether the picks are winning as often as claimed, or worse or
better beyond what luck explains.

Picks are matched to your bet log automatically (same game, market and side,
singles or parlay legs), so `picklog` compares the picks you bet with the ones
you skipped, and shows whether your price was better, the same or worse than
the recommended one. The 9 pm alert starts with yesterday's results ("Mon Dec
28's picks: 3-2, +0.80 units, beat the close on 4 of 5"), and `ncaab
dashboard` charts the log: units over time, claimed vs actual win rate, and
picks you bet vs skipped.

### Prediction log

```
ncaab record                      # grades finished games, then the record by market
ncaab record --since 2027-01-01
```

Every time `picks`, `daily` or the alert looks at a game that hasn't started,
the prediction and the best bet in each market are saved to `predictions.csv`
(one row per game, first prediction with lines). `record` grades them after
the games and compares the live results with the backtest, including how often
the logged line beat the closing line. It shows a 95% range for each win rate:
a few dozen bets can't confirm an edge, a few hundred start to.

### Alerts

```
ncaab alert --watch --install     # new-line watcher: every 30 min (--every 15 to change)
ncaab alert --install             # evening summary at 9 pm (macOS); --time 21:30 to change
ncaab alert --watch               # run one watcher pass now
ncaab alert                       # run the summary now (tomorrow's games after 3 pm, else today's)
ncaab alert --status
ncaab alert --watch --uninstall   # remove the watcher; --uninstall alone removes the summary
```

**The watcher** is for betting opening lines, where the model's backtest edge
was largest (in 2026-27, 3+ point picks won 63% against the opener but 55%
against the close). Every 30 minutes it checks ESPN's DraftKings lines for
today and tomorrow, which is free, and looks only at games whose lines
appeared since the last check. If one of them looks like a pick at
DraftKings, it spends one odds refresh (3 credits) to get FanDuel and
BetOnline prices, then notifies you and writes the picks, with ready-to-run
`ncaab bet` commands, to `alerts/watch.txt`. Each game is alerted once, and it
stays quiet from 1 am to 8 am.

**The evening summary** runs `picks` for the next day, saves the report to
`alerts/<date>.txt`, logs the predictions and notifies you when something
qualifies. Each run uses one odds refresh.

Both use launchd, macOS's built-in scheduler, so a run missed while the Mac
was asleep happens when it wakes.

### Dashboard

```
ncaab dashboard                   # writes dashboard.html and opens it in your browser
```

One page with your bankroll, record and profit over time, the model's live
record (qualifying picks from the prediction log, in units), the closing line
value of each spread pick, and the live win rate by edge size next to the
backtest's. It settles bets and grades predictions first. The page is a local
file built from `bets.csv` and `predictions.csv`; nothing is uploaded. Run it
again to refresh.

### Bet tracker

```
ncaab bet "Prairie View A&M +36.5" --price -110 --book BetOnline --stake 1
ncaab bet "Duke -4.5" --vs unc --date 2027-01-10 --book FanDuel --stake 25
ncaab bet "Duke over 151.5" --price -105 --book FanDuel     # total (or "Duke u151.5")
ncaab bet "UNC ML" --price +160 --book BetOnline            # moneyline
ncaab parlay "Prairie View A&M +36.5" "New Hampshire +36.5" --book FanDuel --stake 1
ncaab bets                        # results; settles finished games automatically
ncaab bets --all                  # every bet, not just the last 25
ncaab bets --delete 3             # remove a mistaken entry
```

- **Price** defaults to -110 and **stake** to 1, so you can track in units.
- **Parlays** are priced from each leg's current price at that book unless you pass `--price`. A pushed leg drops out.
- **Each bet records the model's edge at the moment you log it.** Bets logged after tip-off record no edge, so the tracker can't flatter the model.
- **CLV (closing line value)** is how many points better your number was than DraftKings' closing number for the same bet (spreads and totals). Positive means you got a better number than the market's final price. Over 30-50 bets, CLV is a better sign of a real edge than wins and losses, which are mostly luck over that span.

### Maintenance

```
ncaab update                      # retrain now (otherwise automatic once per day)
ncaab update --install            # retrain every morning at 6 (--time 05:30 to change)
ncaab update --uninstall
ncaab daily --no-update           # skip the daily retrain
ncaab picks --refresh-odds        # fetch fresh FanDuel/BetOnline odds (3 credits)
```

## How it works

1. **Data.** Every finished D1-vs-D1 game of the last six seasons (2021-22
   on; the 2020-21 COVID season is skipped), from ESPN's public JSON API:
   scores, team box scores, player box scores and betting lines. Lines are
   DraftKings opening and closing numbers from 2025-26 on, ESPN BET or other
   books through ESPN's core odds API for 2023-24 and 2024-25, and a consensus
   closing line before that.
2. **Team profiles.** For each game, both teams are described only by games
   played *before* that date. The profile covers four factors, pace, raw and
   opponent-adjusted offensive and defensive efficiency, an SRS-style rating
   and strength of schedule. The adjustments come from a ridge least-squares fit.
3. **Player availability.** A top-3 rotation player (ranked by average Game
   Score) who logs no minutes counts as an absence, and the model learns what
   each one costs (about 1.6 points for a typical top-3 player).
4. **Rest.** Days since each team's last game, and whether it played the day
   before. Back-to-backs are about 4% of games, mostly early-season events and
   conference tournaments, and the team playing its second game in two days
   does worse than its ratings say.
5. **Bart Torvik and ESPN BPI.** Torvik's pre-game prediction for each game, from the free
   `<season>_super_sked.json` on barttorvik.com, is an input to the model.
   Finished games use only his *archived pre-game* prediction. The file's other
   prediction uses later results, so it's used only for games not yet played.
   ESPN's BPI predicted margin comes from ESPN's core API, which keeps each
   game's pre-game number (kept in data/bpi.csv so retrains only download new
   games). Where BPI is missing, Torvik's number stands in.
6. **Model.** Ridge regression, a random forest and gradient boosting are
   scored on the most recent 20% of games, and the best one is refit on all of
   them. Ridge has won each time. Games without a Torvik prediction, such as
   hypothetical matchups, power rankings and brackets, use an ESPN-only
   fallback model.
7. **Totals.** A second model predicts combined points from both teams'
   pace and adjusted offense and defense, plus Torvik's projected score.
8. **Moneylines.** The win probability comes from the predicted margin, then
   is blended with the market's no-vig probability. The backtest picks how
   much to trust the model: about 35% model, the rest market. The model alone is too
   confident to bet at face value.
9. **Betting.** Every retrain backtests all three markets against six seasons
   of lines, by edge size. `picks`, `daily` and `matchup` use those win
   rates and each book's price to estimate expected profit.

`picks --locks` keeps only the kinds of pick that held up best: spreads under
20 points (bigger spreads covered about 50% on seasons the model hadn't seen)
and moneylines at +250 or shorter (long shots lose most of the time on a thin
backtest edge). The rest are listed under "Left out" with the reason; when a
game has both, its lock is shown instead of the other bet. "Lock" is a name,
not a promise: these still lose about 45% of the time.

`picks` requires a 3+ point edge on spreads and a backtested win rate of at
least 53%, so a generous price alone can't make a pick. It leaves out picks
where the line moved 2+ points against that side since opening, or where the
edge exists only because a player is assumed out. It halves the stake on
spreads of 20+ and notes whether Torvik agrees. Moneylines need 3%+ expected
return and 300+ backtest bets showing a profit at that level.

## How good is it?

Cross-validated over 25,600 games in six seasons (2021-22 to 2026-27). Each
prediction uses only information available before tip-off.

**Accuracy (average miss in points):**

| | Avg miss |
|---|---|
| Torvik alone | 8.95 |
| ESPN BPI alone | 9.02 |
| **Combined model (what the tool uses)** | **8.82** |
| Closing line | 8.76 |

**Spreads: win rate betting the model's side** (break-even 52.4% at -110;
opening lines only exist from 2023-24 on):

| Model vs line | At the opening line | At the closing line |
|---|---|---|
| 0-2 pts | 51.6% (9,924) | 50.6% (16,819) |
| 2-3 pts | 54.5% (2,338) | 52.4% (4,116) |
| 3-5 pts | 58.4% (1,458) | 55.6% (2,876) |
| 5+ pts | 54.4% (226) | 53.1% (480) |

**By season, 3+ point edges at the closing line:** 53.8%, 54.6%, 55.4%,
53.1%, 58.9% and 58.3% (2021-22 to 2026-27, 200-740 bets each). At the
opening line: 56.1%, 58.6%, 57.5% and 60.9% (2023-24 on). The edge shows up
in every season, but it varies a lot. Opening lines beat closing lines in
every season that has both.

**Adding ESPN's BPI** (December 2026) cut the average miss from 8.85 to 8.82
points, better in all six seasons and most in November and December. 3+ point
edges at the close went from 54.5% (4,104 bets) to 55.3% (3,356): fewer
bets, more of them winners. 5+ point edges did worse (55.1% to 53.1%), and
the betting gain is not yet statistically clear (about a 2-in-3 chance it's
real), so the picks log is the judge.

**Data fixes that lowered these numbers** (December 2026). ESPN's historical
lines often have the teams swapped for neutral-site games. A swapped line
looks like a huge model edge that always "wins", so these made the model
look much better than it is:

- *Closing lines, 2021-22 and 2022-23:* the "consensus" spread names one
  favorite and the same provider's moneyline the other (the moneyline
  matches the results). 5+ point edges looked like 60% winners instead of 55%.
- *Opening lines, 2023-24 on:* an opener of +7.5 that closes at -7.5, with
  Torvik agreeing with the close. 5+ point edges at the opener looked like
  62% winners instead of 57%.

Now left out of every backtest: games whose spread and moneyline disagree,
all neutral-site consensus lines, all neutral-site openers, and any opener
on the other side of zero from the close by more than 6 points (see
`lines.clean`). A full audit found the rest clean: Torvik's archived
predictions are genuinely pre-game (each season he misses by more than the
closing line, and near-exact hits happen at chance rates), moneylines and
totals have no impossible values, and only 7 games had a box score that
didn't match the final score (they're left out too).

**By game type, 3+ point edges at the closing line:** regular season 55.2%
(3,026 bets), neutral-site regular season 57.1% (191), conference tournaments
49.4% (87), NCAA tournament 58.6% (29). Tournament samples are too small to
say whether the model is better or worse there, so `picks` and `matchup`
mark postseason picks with that warning. In tournament games the model
misses by about as much as the closing line, as in the regular season.

**Totals: no edge.** Against closing totals the model's side won 50-51% at
every edge size, and it misses by 13.1 points on average versus 12.9 for the
closing total. Against opening totals, 4-6 point edges won 56.8% (1,779), but
that didn't hold for bigger edges. So `picks`, the alerts and `matchup` don't
suggest over/under bets. `matchup` shows the predicted total for reference,
the prediction log keeps grading totals in case that changes, and
`picks --type ou` still shows them, but they rarely qualify.

**Moneylines: a small, unstable edge.** All bets with an estimated 3%+
expected return made roughly +1% to +5% per bet, depending on the blend
weight. But the result for each EV range swings with tiny changes to the
model: moving the weight from 0.25 to 0.30 turned the 3-6% range from +5.0%
to -2.8%. So a moneyline pick is judged by the pooled record of every
backtest bet with an estimated 3%+ return, currently +2.4% per bet over 2,385
bets, and needs that to be positive over at least 300 bets. (It was +4.7%
over 1,388 before BPI: the sharper model earns more trust in the blend, so
it finds more bets, each worth a little less. Total backtest profit is about
the same.) Treat moneyline
picks as weaker than spread picks. These are mostly underdogs, so results
swing a lot.

When the model disagrees with an opener, the line moves toward it about
3 times as often as away.

**Adding rest** (December 2026) gained about 40 units at closing lines and
30 at openers over the 3+ point bets, compared with the same model without
it. In a paired bootstrap by game day, the gain was positive 99% of the time.
That figure is somewhat optimistic, since several variants were tried.

Tried and rejected, with no gain in cross-validation: capping blowout margins,
weighting recent games more, using last season's rating as a prior, weighting
recent *seasons* more, travel distance, time zones, altitude, and valuing
injuries over the whole rotation by minutes, with odds that a player sits
again based on how many games in a row he has missed. Knowing exactly who sat
out, even in hindsight, cut the average miss by only 0.01 points: the season
stats and Torvik already capture most of it.

## Setup details

- **Python:** 3.10 or newer (tested on 3.10-3.14). Dependencies are in `pyproject.toml`.
- **Where files go:** the project folder when installed with `pip install -e .`
  (the usual setup), otherwise `~/.ncaab-edge`. Set `NCAAB_HOME` to use
  another folder. See `ncaab_edge/paths.py`.
- **The Odds API (optional):** the free tier gives 500 credits a month. One
  fetch covers every upcoming game for both books in all three markets, and
  costs 3 credits (1 per market). To stay within the limit, odds are reused
  for an hour, and each day may spend at most credits left ÷ 30 (about 16
  credits, or 5 refreshes). Past that, the last odds are shown with their age.
  To add books, edit `DEFAULT_BOOKS` in `ncaab_edge/odds.py` (up to 10 books
  cost the same). To save credits, drop a market from `MARKETS` there.
- **Torvik:** free, no key. Downloaded at most every 6 hours.

## Files

| Path | What |
|---|---|
| `ncaab_edge/` | The code (see [Code layout](#code-layout)) |
| `tests/` | Offline test suite |
| `pyproject.toml` | Package metadata, dependencies and the `ncaab` command |
| `ncaab` | Launcher for running without installing |
| `bets.csv` | **Your bet log.** Not in git and not backed up, so copy it somewhere safe now and then |
| `predictions.csv` | The prediction log, graded by `ncaab record`. Personal; not in git |
| `picks_log.csv` | Every recommended bet, graded by `ncaab picklog`. Personal; not in git |
| `settings.json` | Bankroll and sizing settings. Not in git |
| `alerts/` | Alert reports, the watcher's log (`watch.txt`) and the jobs' log. Not in git |
| `dashboard.html` | The page `ncaab dashboard` writes. Personal; not in git |
| `data/` | Downloaded game logs, trained model, team profiles, odds log, API key. Safe to delete and rebuild with `ncaab update` (except `odds_api_key`) |
| `cache/` | Raw API responses. Safe to delete (the next run re-downloads them) |
| `example-bracket.csv` | Example 64-team bracket for `tournament` (a fictional field built from the power rankings) |

## Code layout

| Module | What it does |
|---|---|
| `cli.py` | Command-line options, `alert` setup; dispatches to the command modules |
| `cmd_predict.py` | `daily`, `picks`, `record`, `bankroll`, `rankings`, `tournament`, `lineup`, `teams` |
| `bracket.py` | The NCAA bracket from ESPN (seeds, First Four, results so far) and its simulation |
| `cmd_matchup.py` | `matchup`: verdict, prediction, lines by book, bets, players, stats |
| `cmd_bets.py` | `bet`, `parlay`, `bets` |
| `predictor.py` | Training (`update`), the `Predictor` class, team-name lookup |
| `slate.py` | Evaluates a day's games in every market; the candidate bets behind `picks` |
| `market.py` | Lines, prices, odds math, edges, expected value and Kelly stakes |
| `lines.py` | Historical lines for training: DraftKings, ESPN's core odds API or consensus, by season |
| `tracking.py` | The prediction log: recording, grading, results |
| `picklog.py` | The recommendations log: every pick shown, graded after the game |
| `settings.py` | Bankroll and sizing |
| `alert.py` | The evening alert, the new-line watcher and their launchd jobs |
| `dashboard.py`, `dashboard.html` | `ncaab dashboard`: collects the data; the page template and charts |
| `features.py` | Season-to-date team profiles and opponent-adjusted ratings |
| `availability.py` | Player absences from box scores |
| `schedule.py` | Rest between games |
| `model.py` | Model selection, training and the betting-line backtest |
| `torvik.py` | Bart Torvik predictions and team-name matching |
| `bpi.py` | ESPN BPI game predictions (archived for training, live for picks) |
| `odds.py` | The Odds API client with the credit budget |
| `bets.py` | Bet log storage and settlement |
| `data.py`, `espn.py` | ESPN game and player data, with an on-disk cache |
| `paths.py` | Where data, cache, the model and the personal files live |

## Development

```
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest            # offline: tests use a temp folder and block network access
.venv/bin/ruff check ncaab_edge tests
```

GitHub Actions runs both on every push, on Python 3.10-3.14
(`.github/workflows/tests.yml`).

## Caveats

- **Backtests aren't guarantees.** 55% against closing lines is unusually
  strong, it varied from 51% to 58% by season, and markets adapt. `ncaab
  record` tracks the live results: trust those over the backtest.
- **Claimed win chances, checked on unseen seasons** (December 2026): each
  season's picks were rated using only the seasons before it. Spread picks
  claimed 54.1% and covered 54.5% (3,357 bets), and moneyline picks claimed
  36% and won 40% (453 bets), so neither overstates its odds. Within spread
  picks, though, a higher claimed rate didn't reliably mean a higher real
  one, so treat 54% and 55% as the same. Adjusting the rate for the size of
  the spread made it worse (big spreads claimed 56% and covered 50%), so that
  adjustment was dropped.
- **Big spreads (20+)** have the least backtest data, and late garbage-time
  scoring often decides them. Keep those stakes smaller.
- **Injuries are guessed** from who missed the last game. That's right about
  2 times in 3, and it can't tell an injury from a coach's decision. Check
  the news and use `--out`/`--back`.
- **Early season** predictions (a team's first 4 games) are the weakest.
  Rosters turn over every year, so in November a team's stats are only a
  few games deep; Torvik's preseason ratings (built from rosters, transfers
  and recruits) carry the model until then. Without Torvik, edges of 3+
  points covered just 51.4% in November and December, so picks from the
  ESPN-only backup model are held back in those months. (Torvik covers
  nearly every game, so this only matters if his site is down.)
- **`daily --date` for a past date** uses today's team stats, so its
  correct/missed tally looks better than a real forecast would have.
- **Unofficial data sources.** ESPN's API and Torvik's files are free and
  undocumented, so either can change without notice.
- **Not included yet:** conference standings, conference tournament brackets
  and bracket projections before Selection Sunday.
- Bet responsibly, and only where sports betting is legal for you.

## License

MIT. See [LICENSE](LICENSE).
