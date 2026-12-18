"""Evaluate ProbLog programs with ProbLog itself: the oracle for differential testing.

Runs under an interpreter that has ProbLog installed (not symprog's), as

    $PROBLOG_PYTHON -I tests/problog_oracle.py < programs.json

reading a JSON list of program strings and writing, for each, either
``{"ok": {term: probability}}`` or ``{"error": "Type: message"}``. It imports nothing
from this repository.
"""

import json
import signal
import sys

PER_PROGRAM_TIMEOUT = 20  # seconds; ProbLog can take very long on some cyclic programs


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def main():
    from problog import get_evaluatable
    from problog.program import PrologString

    try:
        evaluatable = get_evaluatable("sdd")
    except Exception:  # pysdd not installed
        evaluatable = get_evaluatable()
    signal.signal(signal.SIGALRM, _alarm)
    out = []
    for src in json.load(sys.stdin):
        signal.alarm(PER_PROGRAM_TIMEOUT)
        try:
            result = evaluatable.create_from(PrologString(src)).evaluate()
            out.append({"ok": {str(k).replace(" ", ""): float(v) for k, v in result.items()}})
        except _Timeout:
            out.append({"error": f"Timeout: over {PER_PROGRAM_TIMEOUT}s"})
        except Exception as e:  # noqa: BLE001 — every failure is reported, not raised
            out.append({"error": f"{type(e).__name__}: {e}"[:300]})
        finally:
            signal.alarm(0)
    json.dump(out, sys.stdout)


if __name__ == "__main__":
    main()
