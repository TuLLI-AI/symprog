"""Benchmark of plp's compilation options on the ProbLog suite and scalable programs.

Run from the repository root:

    python -m tests.problog_suite.compile_bench                      # every program, default configs
    python -m tests.problog_suite.compile_bench --programs graph8 chain10 --timeout 30
    python -m tests.problog_suite.compile_bench --configs direct cnf --jobs 4

Each (program, configuration) pair runs in its own process with a time limit (compile
plus inference), reporting compile time and SDD size, and checking that every
configuration computes the same probabilities. The programs are the suite programs plp
can translate plus three scalable families: random cyclic graphs (`graphN`, path
queries), smokers networks (`smokersN`) and acyclic chains of diamonds (`chainN`).
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SUITE = Path(__file__).parent

CONFIGS = {
    "direct": {},
    "direct-pruned": {"prune": True},
    "cnf-pruned": {"compile": "cnf", "prune": True},
    "cnf-right-pruned": {"compile": "cnf", "compile_options": {"vtree": "right"}, "prune": True},
    "cnf-min-fill-pruned": {"compile": "cnf", "compile_options": {"var_order": "min-fill"}, "prune": True},
}


def _program(lines: list[str]) -> str:
    return "def prog():\n" + "".join(f"    {l}\n" for l in lines)


def graph(n: int, p: float = 0.25, seed: int = 0) -> str:
    """A ring over n nodes plus random edges; query a path across it."""
    rng = random.Random(seed)
    lines = [
        f"e[n{i}, n{j}]: {rng.choice([0.1, 0.3, 0.5, 0.7, 0.9])}"
        for i in range(n) for j in range(n)
        if i != j and (j == (i + 1) % n or rng.random() < p)
    ]
    return _program(lines + [
        "p[X, Y] :- e[X, Y]", "p[X, Y] :- e[X, Z] & p[Z, Y]", f"query(p[n0, n{n - 1}])",
    ])


def smokers(n: int, p: float = 0.3, seed: int = 0) -> str:
    rng = random.Random(seed)
    lines = []
    for i in range(n):
        lines.append(f"stress[x{i}]: 0.3")
        for j in range(n):
            if i != j and rng.random() < p:
                lines += [f"friend[x{i}, x{j}]: 1", f"influences[x{i}, x{j}]: 0.2"]
    return _program(lines + [
        "smokes[X] :- stress[X]",
        "smokes[X] :- friend[X, Y] & influences[Y, X] & smokes[Y]",
        "asthma[X, 0.4] :- smokes[X]",
        f"query(smokes[x{n - 1}])",
    ])


def chain(n: int, seed: int = 0) -> str:
    """n diamonds in a row: many paths, no cycles."""
    rng = random.Random(seed)
    lines = []
    for i in range(n):
        for a, b in ((f"n{i}", f"n{i + 1}"), (f"n{i}", f"m{i}"), (f"m{i}", f"n{i + 1}")):
            lines.append(f"e[{a}, {b}]: {rng.choice([0.3, 0.6, 0.9])}")
    return _program(lines + [
        "p[X, Y] :- e[X, Y]", "p[X, Y] :- e[X, Z] & p[Z, Y]", f"query(p[n0, n{n}])",
    ])


SCALED = {
    **{f"graph{n}": (graph, n) for n in (6, 8, 10, 12)},
    **{f"smokers{n}": (smokers, n) for n in (8, 16, 20)},
    **{f"chain{n}": (chain, n) for n in (10, 20, 40)},
}


def source(name: str) -> str:
    if name in SCALED:
        fn, n = SCALED[name]
        return fn(n)
    from tests.problog_translate import translate
    return translate((SUITE / name).read_text()).source


def programs() -> list[str]:
    from tests.problog_translate import Unsupported, translate
    names = []
    for path in sorted(SUITE.glob("problog/*.pl")) + sorted(SUITE.glob("regress/*.pl")):
        try:
            translate(path.read_text())
        except Unsupported:
            continue
        names.append(str(path.relative_to(SUITE)))
    return names + list(SCALED)


def run_one(name: str, config: dict) -> dict:
    """Compile and query one program (in this process)."""
    from symprog import Parser

    prog = Parser(language="plp", **config).parse(source(name))  # grounding: the same for all
    t0 = time.perf_counter()
    prog._build_semantics()
    t1 = time.perf_counter()
    out = prog.inference()
    out = out if isinstance(out, list) else [out]
    return dict(
        compile=t1 - t0,
        inference=time.perf_counter() - t1,
        size=prog.solver._formula_obj.size(),
        probs=[float(o.inference.item()) for o in out],
    )


def measure(name: str, config: str, timeout: float) -> dict:
    cmd = [sys.executable, "-m", "tests.problog_suite.compile_bench", "--one", name, config]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"error": "timeout"}
    if p.returncode != 0:
        return {"error": (p.stderr.strip().splitlines() or [f"exit code {p.returncode}"])[-1][:120]}
    return json.loads(p.stdout.strip().splitlines()[-1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--programs", nargs="+", help="suite paths (problog/x.pl) or scaled names")
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--json", action="store_true", help="print raw results as JSON lines")
    ap.add_argument("--one", nargs=2, metavar=("PROGRAM", "CONFIG"), help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.one:
        print(json.dumps(run_one(args.one[0], CONFIGS[args.one[1]])))
        return

    names = args.programs or programs()
    pairs = [(n, c) for n in names for c in args.configs]
    with ThreadPoolExecutor(args.jobs) as pool:
        results = dict(zip(pairs, pool.map(lambda nc: measure(*nc, args.timeout), pairs)))
    if args.json:
        for (n, c), r in results.items():
            print(json.dumps({"program": n, "config": c, **r}))
        return

    def cell(r: dict) -> str:
        if "error" in r:
            return "timeout" if r["error"] == "timeout" else "error"
        return f"{r['compile']:.2f}s/{r['size']}"

    print("compile time / SDD size (each cell); probabilities checked across configs\n")
    print("| program | " + " | ".join(args.configs) + " |")
    print("|---" * (len(args.configs) + 1) + "|")
    disagree = []
    for n in names:
        rs = [results[(n, c)] for c in args.configs]
        probs = [r["probs"] for r in rs if "probs" in r]
        if any(len(p) != len(probs[0]) or any(abs(a - b) > 1e-5 for a, b in zip(p, probs[0])) for p in probs):
            disagree.append(n)
        print(f"| {n} | " + " | ".join(cell(r) for r in rs) + " |")
    print(f"\nprograms whose probabilities differ between configs: {disagree or 'none'}")


if __name__ == "__main__":
    main()
