# type: ignore
"""ProbLog compatibility suite.

Runs ProbLog's system-test programs, and tddlog's regression programs that record
expected outcomes, through plp (see tests/problog_suite/README.md for sources) and
compares every probability with the expected outcome in the file's comments.

- Programs that use features plp cannot express are skipped, naming the feature
  (`tests.problog_translate.Unsupported`).
- Programs plp is known to get wrong are strict xfails listed in KNOWN_FAILURES, so
  fixing the underlying bug makes them fail until the entry is removed.

Slow programs run only with PROBLOG_SUITE_SLOW=1. For a summary table run `python -m tests.problog_suite.report`.
"""

import os
from pathlib import Path

import pytest

from tests.problog_translate import Unsupported, run, translate

SUITE = Path(__file__).parent / "problog_suite"
TOL = 1e-5

_CYCLIC = ("BUG-2: recursion through a positive cycle is encoded as head <-> body, which "
           "admits non-minimal models (see test_plp_problog.py, tests 23-24)")

KNOWN_FAILURES = {
    "problog/8_smokers_network.pl": _CYCLIC,
    "problog/advars_smokers.pl": _CYCLIC,
    "problog/advars_smokers_alt.pl": _CYCLIC,
    "problog/smokers_or.pl": _CYCLIC,
    "regress/chain_mixed.pl": _CYCLIC,
    "regress/chain_source.pl": _CYCLIC,
    "regress/chain_target.pl": _CYCLIC,
}

TOO_SLOW = {
    "regress/certain_closure.pl": "transitive closure over a 64-atom cycle does not finish in 60s",
}


# Correct, but slow: run with PROBLOG_SUITE_SLOW=1.
SLOW = {
    "problog/generated.pl": "about 40s to compile",
}


def _programs():
    for path in sorted(SUITE.glob("problog/*.pl")) + sorted(SUITE.glob("regress/*.pl")):
        rel = str(path.relative_to(SUITE))
        marks = []
        if rel in KNOWN_FAILURES:
            marks.append(pytest.mark.xfail(reason=KNOWN_FAILURES[rel], strict=True))
        yield pytest.param(path, id=rel, marks=marks)


@pytest.mark.parametrize("path", _programs())
def test_problog_program(path):
    rel = str(path.relative_to(SUITE))
    if rel in TOO_SLOW:
        pytest.skip(TOO_SLOW[rel])
    if rel in SLOW and not os.environ.get("PROBLOG_SUITE_SLOW"):
        pytest.skip(f"slow ({SLOW[rel]}); set PROBLOG_SUITE_SLOW=1 to run")
    try:
        translation = translate(path.read_text())
    except Unsupported as e:
        pytest.skip(f"unsupported: {e}")
    got = run(translation)
    for key, name, expected in translation.queries:
        assert got[name] == pytest.approx(expected, abs=TOL), f"{key}\n{translation.source}"
