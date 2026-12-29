import os

from ncaab_edge import paths


def test_home_comes_from_env_in_tests():
    assert str(paths.HOME) == os.path.realpath(os.environ['NCAAB_HOME'])
    assert paths.DATA_DIR == paths.HOME / 'data'
    assert paths.BETS_FILE == paths.HOME / 'bets.csv'
    assert paths.MODEL_PATH.parent == paths.DATA_DIR
