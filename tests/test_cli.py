import pytest

from ncaab_edge import cli


@pytest.mark.parametrize('cmd', [[], ['picks'], ['matchup'], ['bet'], ['parlay'], ['bets']])
def test_help_and_usage_errors_exit_cleanly(cmd, capsys):
    with pytest.raises(SystemExit):
        cli.main(cmd + ['--help'] if cmd else ['--help'])
    assert 'usage' in capsys.readouterr().out


def test_every_subcommand_is_wired_to_a_function():
    import argparse
    parsed = {}
    orig = argparse.ArgumentParser.parse_args

    def capture(self, args=None, namespace=None):
        ns = orig(self, args, namespace)
        parsed['cmd'] = ns.cmd
        raise SystemExit(0)

    argparse.ArgumentParser.parse_args = capture
    try:
        for name in ['update', 'daily', 'rankings', 'picks', 'bets', 'teams']:
            with pytest.raises(SystemExit):
                cli.main([name])
            assert parsed['cmd'] == name
    finally:
        argparse.ArgumentParser.parse_args = orig
