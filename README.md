# ncaab-edge

Predicts NCAA men's Division I basketball games and compares the predictions
with sportsbook lines. It combines a model built from ESPN box scores with
Bart Torvik's T-Rank predictions, adjusts for missing players, shows
DraftKings, FanDuel and BetOnline lines, recommends bets and tracks your
results.

Inspired by [roclark/clarktech-ncaab-predictor](https://github.com/roclark/clarktech-ncaab-predictor).

> **A betting tool, not a sure thing.** The best realistic result is winning
> about 55-59% of spread bets. You need 52.4% to break even at -110, so even
> good picks lose about 4 times in 10. Bet small and track your results.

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
.venv/bin/ncaab update                      # first run: ~10 min, downloads 2 seasons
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
| Evening before, when lines post (BetOnline is usually first) | `ncaab --refresh-odds picks --date YYYY-MM-DD` | Best numbers of the day |
| Morning of the game | `ncaab picks` and check injury news | Override the absence guesses with `--out`/`--back` |
| After you bet | `ncaab bet "TEAM +3.5" --price -110 --book BetOnline --stake 1` | Records the model's view at bet time |
| Next day | `ncaab bets` | Settles results and shows whether you beat the closing line |

If a pick depends on a player whose status is unknown, wait for news or skip it.

## Commands

Run `ncaab --help` or `ncaab COMMAND --help` for every option. Teams can be
abbreviations, names or slugs, such as `fsu`, `"florida state"` or `PUR`. In
`matchup`, the home team goes first.

### Predictions

```
ncaab picks                       # top 5 bets for today, ranked by expected profit
ncaab picks -n 10 --date 2026-12-30 --min-edge 4
ncaab daily                       # every D1 game today: pick, spread, win %, lines
ncaab daily --value               # only games where model and line differ by 3+ pts
ncaab matchup fsu syracuse        # one game in detail: lineups, every book, best bet
ncaab matchup duke unc --neutral  # hypothetical neutral-site game
ncaab rankings --top 25           # power rankings (full-strength rosters)
ncaab tournament example-bracket.csv -n 20000   # simulate a 64-team bracket (see example-bracket.csv)
ncaab lineup syracuse             # a team's top-3 players and who's assumed out
ncaab teams carolina              # look up team names
```

### Injuries and lineups

ESPN has no college injury reports, so the model assumes a top-3 player who
missed his team's last game is still out. Override that when you know better:

```
ncaab --back "Sadiq White" matchup fsu syracuse     # he's playing
ncaab --out "Rancik" matchup fsu syracuse           # he's out
```

Both work with any command and can be repeated. Partial names work.

### Comparing your own lines

```
ncaab matchup fsu syracuse --line "FanDuel: FSU +3" --line "BetOnline: SYR -2"
```

### Bet tracker

```
ncaab bet "Prairie View A&M +36.5" --price -110 --book BetOnline --stake 1
ncaab bet "Duke -4.5" --vs unc --date 2027-01-10 --book FanDuel --stake 25
ncaab parlay "Prairie View A&M +36.5" "New Hampshire +36.5" --book FanDuel --stake 1
ncaab bets                        # results; settles finished games automatically
ncaab bets --all                  # every bet, not just the last 25
ncaab bets --delete 3             # remove a mistaken entry
```

- **Price** defaults to -110 and **stake** to 1, so you can track in units.
- **Parlays** are priced from each leg's current price at that book unless you pass `--price`. A pushed leg drops out.
- **Each bet records the model's edge at the moment you log it.** Bets logged after tip-off record no edge, so the tracker can't flatter the model.
- **CLV (closing line value)** is your line minus DraftKings' closing line for the same team. Positive means you got a better number than the market's final price. Over 30-50 bets, CLV is a better sign of a real edge than wins and losses, which are mostly luck over that span.

### Maintenance

```
ncaab update                      # retrain now (otherwise automatic once per day)
ncaab --no-update daily           # skip the daily retrain
ncaab --refresh-odds picks        # fetch fresh FanDuel/BetOnline odds (1 credit)
```

## How it works

1. **Data.** Every finished D1-vs-D1 game this season and last, from ESPN's
   public JSON API: scores, team box scores, player box scores, and DraftKings
   opening and closing lines.
2. **Team profiles.** For each game, both teams are described only by games
   played *before* that date. The profile covers four factors, pace, raw and
   opponent-adjusted offensive and defensive efficiency, an SRS-style rating
   and strength of schedule. The adjustments come from a ridge least-squares fit.
3. **Player availability.** A top-3 rotation player (ranked by average Game
   Score) who logs no minutes counts as an absence. The model learned from
   two seasons of absences that each one costs about 1.9 points.
4. **Bart Torvik.** Torvik's pre-game prediction for each game, from the free
   `<season>_super_sked.json` on barttorvik.com, is an input to the model.
   Finished games use only his *archived pre-game* prediction. The file's other
   prediction uses later results, so it's used only for games not yet played.
5. **Model.** Ridge regression, a random forest and gradient boosting are
   scored on the most recent 20% of games, and the best one is refit on all of
   them. Ridge has won each time. Games without a Torvik prediction, such as
   hypothetical matchups, power rankings and brackets, use an ESPN-only
   fallback model.
6. **Betting.** Every retrain backtests the model against two seasons of
   opening and closing lines, by edge size and spread size. `picks`, `daily`
   and `matchup` use those cover rates and each book's price to estimate
   expected profit.

`picks` requires a 3+ point edge, which is where the backtest showed reliable
profit. It leaves out picks where the line moved 2+ points against that side
since opening, or where the edge exists only because a player is assumed out.
It also flags big spreads and notes whether Torvik agrees.

## How good is it?

Cross-validated over about 6,400 games (2025-26 and 2026-27). Each prediction
uses only information available before tip-off.

**Accuracy (average miss in points):**

| | Avg miss |
|---|---|
| ESPN-only model | 9.20 |
| Torvik alone | 9.20 |
| **Combined (what the tool uses)** | **9.04** |
| Vegas opening line | 9.11 |
| Vegas closing line | 8.97 |

**Win rate betting the model's side against the spread** (break-even 52.4% at -110):

| Model vs line | At the opening line | At the closing line |
|---|---|---|
| 0-2 pts | 52.3% | 51.8% |
| 2-3 pts | 54.3% | 51.1% |
| 3-5 pts | 56.9% | 55.7% |
| 5+ pts | 66.1% | 59.4% |

By spread size, with a 3+ point edge at the closing line, it won 56-58% on
spreads under 20 (about 1,000 bets). On spreads of 20+ it was inconsistent:
about 48% on 3-5 point edges and 57.5% on 5+ point edges (40 bets).

When the model disagrees with an opener, the line moves toward it about
3 times as often as away.

Tried and rejected, with no gain in cross-validation: capping blowout margins,
weighting recent games more, and using last season's rating as a prior.

## Setup details

- **Python:** 3.10 or newer (tested on 3.10-3.14). Dependencies are in `pyproject.toml`.
- **Where files go:** the project folder when installed with `pip install -e .`
  (the usual setup), otherwise `~/.ncaab-edge`. Set `NCAAB_HOME` to use
  another folder. See `ncaab_edge/paths.py`.
- **The Odds API (optional):** the free tier gives 500 credits a month. One
  fetch costs 1 credit and covers every upcoming game for both books. To stay
  within the limit, odds are reused for an hour, and each day may spend at most
  credits left ÷ 30 (about 16). Past that, the last odds are shown with their
  age. To add books, edit `DEFAULT_BOOKS` in `ncaab_edge/odds.py` (up to
  10 books cost the same 1 credit).
- **Torvik:** free, no key. Downloaded at most every 6 hours.

## Files

| Path | What |
|---|---|
| `ncaab_edge/` | The code (see [Code layout](#code-layout)) |
| `tests/` | Offline test suite |
| `pyproject.toml` | Package metadata, dependencies and the `ncaab` command |
| `ncaab` | Launcher for running without installing |
| `bets.csv` | **Your bet log.** Not in git and not backed up, so copy it somewhere safe now and then |
| `data/` | Downloaded game logs, trained model, team profiles, odds log, API key. Safe to delete and rebuild with `ncaab update` (except `odds_api_key`) |
| `cache/` | Raw API responses. Safe to delete (the next run re-downloads them) |
| `example-bracket.csv` | Example 64-team bracket for `tournament` (a fictional field built from the power rankings) |

## Code layout

| Module | What it does |
|---|---|
| `cli.py` | Command-line options; dispatches to the command modules |
| `cmd_predict.py` | `daily`, `matchup`, `picks`, `rankings`, `tournament`, `lineup`, `teams` |
| `cmd_bets.py` | `bet`, `parlay`, `bets` |
| `predictor.py` | Training (`update`), the `Predictor` class, team-name lookup |
| `market.py` | Lines, prices, odds math, edges and expected value |
| `features.py` | Season-to-date team profiles and opponent-adjusted ratings |
| `availability.py` | Player absences from box scores |
| `model.py` | Model selection, training and the betting-line backtest |
| `torvik.py` | Bart Torvik predictions and team-name matching |
| `odds.py` | The Odds API client with the credit budget |
| `bets.py` | Bet log storage and settlement |
| `data.py`, `espn.py` | ESPN game and player data, with an on-disk cache |
| `paths.py` | Where data, cache, the model and the bet log live |

## Development

```
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest            # offline: tests use a temp folder and block network access
.venv/bin/ruff check ncaab_edge tests
```

GitHub Actions runs both on every push, on Python 3.10-3.14
(`.github/workflows/tests.yml`).

## Caveats

- **Backtests aren't guarantees.** 56% against closing lines is unusually
  strong, and markets adapt. Track real results with `bets` before trusting it.
- **Big spreads (20+)** have the least backtest data, and late garbage-time
  scoring often decides them. Keep those stakes smaller.
- **Injuries are guessed** from who missed the last game. That's right about
  2 times in 3, and it can't tell an injury from a coach's decision. Check
  the news and use `--out`/`--back`.
- **Early season** predictions (a team's first 4 games) are the weakest.
- **`daily --date` for a past date** uses today's team stats, so its
  correct/missed tally looks better than a real forecast would have.
- **Unofficial data sources.** ESPN's API and Torvik's files are free and
  undocumented, so either can change without notice.
- **Not included yet:** conference standings, conference tournament and
  field-of-68 projections.
- Bet responsibly, and only where sports betting is legal for you.

## License

MIT. See [LICENSE](LICENSE).
