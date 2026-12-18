# type: ignore
"""Differential tests: random programs evaluated by plp and by ProbLog must agree.

Skipped unless ProbLog is available, either in this interpreter or in the one named by
PROBLOG_PYTHON (keeping ProbLog out of symprog's environment):

    python -m venv .problog && .problog/bin/pip install problog pysdd
    PROBLOG_PYTHON=.problog/bin/python pytest tests/test_problog_differential.py

PROBLOG_FUZZ_N sets the number of programs (default 50). A failing seed can be shrunk
to a small program with `python -m tests.problog_fuzz --minimize SEED`; see
tests/problog_fuzz.py for what the generator covers.
"""

import os
from functools import lru_cache

import pytest

from tests.problog_fuzz import compare, generate, problog_python, run_problog

N = int(os.environ.get("PROBLOG_FUZZ_N", "50"))
PYTHON = problog_python()

pytestmark = pytest.mark.skipif(PYTHON is None, reason="ProbLog not available (set PROBLOG_PYTHON)")


@lru_cache(maxsize=1)
def _oracle():
    """ProbLog's results for all seeds, computed in one batch."""
    return run_problog([generate(seed).source for seed in range(N)], PYTHON)


@pytest.mark.parametrize("seed", range(N))
def test_plp_agrees_with_problog(seed):
    program = generate(seed)
    outcome = compare(program, _oracle()[seed])
    if outcome.status == "discarded":
        pytest.skip(f"ProbLog rejects the program: {outcome.detail[:120]}")
    assert outcome.status == "agree", (
        f"{outcome.status}: {outcome.detail}\n"
        f"(shrink with: python -m tests.problog_fuzz --minimize {seed})\n"
        f"--- ProbLog\n{program.source}--- plp\n{outcome.plp_source}"
    )
