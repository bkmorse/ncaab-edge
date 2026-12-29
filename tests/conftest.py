"""Test setup: an isolated home folder and no network access."""
import os
import tempfile

# Must be set before ncaab_edge is imported: paths.py reads it at import time.
os.environ['NCAAB_HOME'] = tempfile.mkdtemp(prefix='ncaab-edge-test-')

import pytest  # noqa: E402
import requests  # noqa: E402


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*a, **k):
        raise RuntimeError('tests must not use the network')
    monkeypatch.setattr(requests, 'get', blocked)
    monkeypatch.setattr(requests.Session, 'get', blocked)


class FakePred:
    """Minimal stand-in for Predictor where only names/ids matter."""
    def __init__(self, teams=None):
        self.teams = teams or {}
        self.bundle = {'ats': {}}
        self.cur_ats = self.bundle

    def resolve(self, q):
        q = q.lower()
        for tid, t in self.teams.items():
            if q in (t['abbreviation'].lower(), t['location'].lower()):
                return tid
        raise SystemExit('unknown team %s' % q)

    def name(self, tid, rank=None):
        return self.teams[tid]['location']


@pytest.fixture
def fake_pred():
    return FakePred({
        '1': {'abbreviation': 'FSU', 'location': 'Florida State'},
        '2': {'abbreviation': 'SYR', 'location': 'Syracuse'},
    })
