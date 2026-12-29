"""Where ncaab-edge keeps its files.

Home folder, in order of preference:
  1. $NCAAB_HOME, if set
  2. the project folder, when running from a source checkout (it has a
     pyproject.toml), which is also the case for `pip install -e .`
  3. ~/.ncaab-edge otherwise (e.g. a regular `pip install`)

Inside it:
  data/     downloaded games, trained model, odds log, API key (rebuildable)
  cache/    raw API responses (safe to delete)
  bets.csv         your bet log (personal; back it up)
  predictions.csv  every prediction made before tip-off, graded afterwards
  settings.json    bankroll and bet-sizing settings
  alerts/          nightly alert reports
"""
import os
from pathlib import Path


def _home():
    env = os.environ.get('NCAAB_HOME')
    if env:
        return Path(env).expanduser().resolve()
    checkout = Path(__file__).resolve().parent.parent
    if (checkout / 'pyproject.toml').exists():
        return checkout
    return Path.home() / '.ncaab-edge'


HOME = _home()
DATA_DIR = HOME / 'data'
CACHE_DIR = HOME / 'cache'
BETS_FILE = HOME / 'bets.csv'
MODEL_PATH = DATA_DIR / 'model.joblib'
PROFILES_PATH = DATA_DIR / 'profiles.csv'
ROTATION_PATH = DATA_DIR / 'rotation.csv'
LAST_GAMES_PATH = DATA_DIR / 'last_games.csv'
PREDICTIONS_FILE = HOME / 'predictions.csv'   # every pre-game prediction, graded later
PICKS_LOG_FILE = HOME / 'picks_log.csv'       # every recommended bet, graded later
SETTINGS_FILE = HOME / 'settings.json'         # bankroll and bet sizing
ALERTS_DIR = HOME / 'alerts'                   # nightly alert reports and logs
