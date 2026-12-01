"""Coverage report: how much of the ProbLog test suite plp handles.

Run from the repository root:

    python -m tests.problog_suite.report            # markdown table to stdout
    python -m tests.problog_suite.report --json     # machine-readable

Each program is translated with `tests.problog_translate` and run in its own process
with a time limit, then classified as one of:

  pass         every expected probability matches (abs tol 1e-5)
  wrong        runs, but some probability differs
  error        translation succeeded, plp raised an exception
  timeout      ran past the time limit
  unsupported  uses a feature plp cannot express (the feature is named)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from tests.problog_translate import Unsupported, translate

SUITE = Path(__file__).parent
TOL = 1e-5


def programs() -> list[Path]:
    return sorted(SUITE.glob("problog/*.pl")) + sorted(SUITE.glob("regress/*.pl"))


_CHILD = """
import json, sys
from tests.problog_translate import translate, run
t = translate(open(sys.argv[1]).read())
print(json.dumps(run(t)))
"""


def classify(path: Path, timeout: float) -> dict:
    rel = str(path.relative_to(SUITE))
    try:
        t = translate(path.read_text())
    except Unsupported as e:
        return {"program": rel, "status": "unsupported", "feature": e.feature, "detail": e.detail}
    try:
        proc = subprocess.run([sys.executable, "-c", _CHILD, str(path)], capture_output=True,
                              text=True, timeout=timeout, cwd=SUITE.parent.parent)
    except subprocess.TimeoutExpired:
        return {"program": rel, "status": "timeout", "desugared": sorted(t.desugared)}
    if proc.returncode != 0:
        last = (proc.stderr.strip().splitlines() or ["?"])[-1]
        return {"program": rel, "status": "error", "detail": last[:200],
                "desugared": sorted(t.desugared)}
    got = json.loads(proc.stdout.strip().splitlines()[-1])
    diffs = [(k, p, got[n]) for k, n, p in t.queries if abs(got[n] - p) > TOL]
    return {"program": rel, "status": "wrong" if diffs else "pass",
            "detail": "; ".join(f"{k}: expected {p:.6g}, got {g:.6g}" for k, p, g in diffs),
            "desugared": sorted(t.desugared)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("only", nargs="*", help="program paths relative to the suite")
    args = ap.parse_args()
    paths = [SUITE / p for p in args.only] if args.only else programs()
    rows = []
    for p in paths:
        row = classify(p, args.timeout)
        rows.append(row)
        print(f"{row['status']:12} {row['program']}  {row.get('feature', '')} {row.get('detail', '')}",
              file=sys.stderr)
    if args.json:
        print(json.dumps(rows, indent=1))
        return
    by_status = Counter(r["status"] for r in rows)
    print("| status | count |\n|---|---|")
    for s in ("pass", "wrong", "error", "timeout", "unsupported"):
        print(f"| {s} | {by_status.get(s, 0)} |")
    print("\n| unsupported feature | programs |\n|---|---|")
    for f, n in Counter(r["feature"] for r in rows if r["status"] == "unsupported").most_common():
        print(f"| {f} | {n} |")
    print("\n| program | status | detail |\n|---|---|---|")
    for r in rows:
        detail = r.get("feature", "")
        if r.get("detail"):
            detail = f"{detail}: {r['detail']}" if detail else r["detail"]
        print(f"| {r['program']} | {r['status']} | {detail.replace('|', '/')} |")


if __name__ == "__main__":
    main()
