"""Differential testing of plp against ProbLog on random programs.

`generate(seed)` writes a small random ProbLog program within the fragment plp supports:
probabilistic facts (some repeated), ground annotated disjunctions, rules with
negation (some with variables local to the negation), disjunctions in bodies, positive
recursion, weighted rules, inhibitory heads, first-order ADs with a body, inequalities
and evidence.
Programs are stratified by construction: positive literals use predicates of the same
or a lower stratum (so cycles occur), negated ones strictly lower strata.

Each program is translated to plp (`tests.problog_translate`) and run there, and run
with ProbLog in a separate interpreter (`tests/problog_oracle.py`), whose path is given
by the PROBLOG_PYTHON environment variable, e.g.

    python -m venv .problog && .problog/bin/pip install problog pysdd
    PROBLOG_PYTHON=.problog/bin/python python -m tests.problog_fuzz --n 500

Programs ProbLog rejects (e.g. inconsistent evidence) are discarded; any other
difference, including plp raising where ProbLog does not, is reported with its seed.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ORACLE = Path(__file__).with_name("problog_oracle.py")
TOL = 1e-6
WEIGHTS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
VARS = ["X", "Y", "Z"]


@dataclass
class Pred:
    name: str
    arity: int
    stratum: int  # -1 for base (fact) predicates


@dataclass
class Program:
    seed: int
    source: str
    queries: list[str]
    features: set[str] = field(default_factory=set)


def _atom(name: str, args) -> str:
    return f"{name}({','.join(args)})" if args else name


def generate(seed: int, n_consts: int = 3) -> Program:
    rng = random.Random(seed)
    consts = ["a", "b", "c", "d"][:n_consts]
    features: set[str] = set()
    lines = [":- unknown(fail)."]

    # --- base predicates and facts ------------------------------------------------
    base = [Pred("b0", 1, -1)] + [Pred(f"b{i}", rng.choice([0, 1, 2]), -1)
                                  for i in range(1, rng.randint(2, 4))]
    fact_atoms = []
    for p in base:
        tuples = list(itertools.product(consts, repeat=p.arity))
        for args in rng.sample(tuples, k=max(1, int(len(tuples) * rng.uniform(0.3, 0.9)))):
            fact_atoms.append(_atom(p.name, args))
            lines.append(f"{rng.choice(WEIGHTS)}::{_atom(p.name, args)}.")
            if rng.random() < 0.1:
                features.add("repeated fact")
                lines.append(f"{rng.choice(WEIGHTS)}::{_atom(p.name, args)}.")
    if rng.random() < 0.4:  # a ground AD over atoms of one base predicate
        p = rng.choice([q for q in base if q.arity >= 1])
        atoms = rng.sample(list(itertools.product(consts, repeat=p.arity)), k=2)
        w1 = rng.choice([0.2, 0.3, 0.4])
        w2 = rng.choice([0.3, 0.4, 0.5])
        features.add("ground AD")
        lines.append(f"{w1}::{_atom(p.name, atoms[0])}; {w2}::{_atom(p.name, atoms[1])}.")

    # --- derived predicates, by stratum ---------------------------------------------
    derived = []
    n_strata = rng.randint(1, 3)
    for i in range(rng.randint(2, 4)):
        derived.append(Pred(f"d{i}", rng.choice([0, 1, 1, 2]), min(i * n_strata // 4, n_strata - 1)))

    def literal(head_stratum: int, strict: bool):
        pool = base + [p for p in derived
                       if (p.stratum < head_stratum if strict else p.stratum <= head_stratum)]
        p = rng.choice(pool)
        args = [rng.choice(VARS) if rng.random() < 0.8 else rng.choice(consts)
                for _ in range(p.arity)]
        return p, args

    def body(head_vars: list[str], stratum: int, strict: bool = False) -> str:
        """A rule body; `strict` restricts every literal to lower strata (inhibitor
        bodies act negatively on their head, so the same stratum would be a negative
        cycle)."""
        positives, negatives = [], []
        for _ in range(rng.randint(1, 3)):
            negated = rng.random() < 0.3
            (negatives if negated else positives).append(literal(stratum, strict or negated))
        bound = {a for _, args in positives for a in args if a in VARS}
        # range restriction: bind head variables with unary/binary base atoms
        for v in head_vars:
            if v not in bound:
                p = rng.choice([q for q in base if q.arity >= 1])
                args = [v] + [rng.choice(consts) for _ in range(p.arity - 1)]
                rng.shuffle(args)
                positives.append((p, args))
                bound.add(v)
        # Safe Prolog order: positive atoms, then comparisons, then negations, so every
        # variable of a comparison or negation is bound by then or local to the negation.
        # (ProbLog runs bodies left to right: `X \= Y` with X, Y unbound fails, and
        # `\+ b(Y)` before Y is bound means "no Y has b(Y)"; plp's bodies are formulas.)
        rng.shuffle(positives)
        parts = [_atom(p.name, a) for p, a in positives]
        bvars = sorted(bound & set(VARS))
        if rng.random() < 0.2:
            # a disjunction over already-bound variables (it binds nothing new); one
            # disjunct may be negated
            features.add("disjunction")
            disjuncts = []
            for k in range(2):
                p, a = literal(stratum, strict)
                a = [x if x not in VARS or x in bound else rng.choice(bvars or consts)
                     for x in a]
                negated = k == 1 and rng.random() < 0.3
                if negated:
                    pn, an = literal(stratum, True)
                    an = [x if x not in VARS or x in bound else rng.choice(bvars or consts)
                          for x in an]
                    disjuncts.append(f"\\+{_atom(pn.name, an)}")
                else:
                    disjuncts.append(_atom(p.name, a))
            parts.append(f"({disjuncts[0]} ; {disjuncts[1]})")
        if len(bvars) >= 2 and rng.random() < 0.2:
            features.add("inequality")
            x, y = rng.sample(bvars, 2)
            parts.append(f"{x} \\= {y}")
        for p, a in negatives:
            if set(a) & set(VARS) - bound:
                features.add("local variable under negation")
            parts.append(f"\\+{_atom(p.name, a)}")
        return ", ".join(parts)

    for p in derived:
        head_vars = VARS[:p.arity]
        head = _atom(p.name, head_vars)
        for _ in range(rng.randint(1, 3)):
            r = rng.random()
            if r < 0.3:
                features.add("weighted rule")
                lines.append(f"{rng.choice(WEIGHTS[:-1])}::{head} :- {body(head_vars, p.stratum)}.")
            elif r < 0.4:
                features.add("inhibitor")
                lines.append(f"{rng.choice(WEIGHTS)}::\\+{head} :- {body(head_vars, p.stratum, True)}.")
            else:
                lines.append(f"{head} :- {body(head_vars, p.stratum)}.")
    # first-order AD with a body, over two derived predicates of one arity and stratum
    for p, q in itertools.combinations(derived, 2):
        if p.arity == q.arity and p.stratum == q.stratum and rng.random() < 0.3:
            features.add("first-order AD")
            head_vars = VARS[:p.arity]
            w1, w2 = rng.choice([0.2, 0.3, 0.4]), rng.choice([0.3, 0.4, 0.5])
            lines.append(f"{w1}::{_atom(p.name, head_vars)}; {w2}::{_atom(q.name, head_vars)} "
                         f":- {body(head_vars, p.stratum)}.")
            break

    # --- evidence and queries -------------------------------------------------------
    preds = base + derived
    if rng.random() < 0.4:
        # observed true only on atoms with a fact (otherwise often impossible evidence,
        # which ProbLog rejects); false on any atom
        features.add("evidence")
        if rng.random() < 0.5:
            lines.append(f"evidence({rng.choice(fact_atoms)}, {rng.choice(['true', 'false'])}).")
        else:
            p = rng.choice(preds)
            args = [rng.choice(consts) for _ in range(p.arity)]
            lines.append(f"evidence({_atom(p.name, args)}, false).")
    candidates = [_atom(p.name, args) for p in derived
                  for args in itertools.product(consts, repeat=p.arity)]
    queries = rng.sample(candidates, k=min(5, len(candidates)))
    lines += [f"query({q})." for q in queries]
    return Program(seed, "\n".join(lines) + "\n", queries, features)


# ---------------------------------------------------------------------------
# Running and comparing
# ---------------------------------------------------------------------------

def problog_python() -> str | None:
    """The interpreter with ProbLog installed: $PROBLOG_PYTHON, else this one if it has it."""
    path = os.environ.get("PROBLOG_PYTHON")
    if path:
        return path
    try:
        import problog  # noqa: F401
        return sys.executable
    except ImportError:
        return None


def run_problog(sources: list[str], python: str, timeout: float | None = None) -> list[dict]:
    proc = subprocess.run([python, "-I", str(ORACLE)], input=json.dumps(sources),
                          capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"ProbLog oracle failed:\n{proc.stderr[-2000:]}")
    return json.loads(proc.stdout)


@dataclass
class Outcome:
    program: Program
    status: str          # agree | differ | plp_error | discarded
    detail: str = ""
    plp_source: str = ""


def compare(program: Program, oracle: dict) -> Outcome:
    from tests.problog_translate import run, translate

    if "error" in oracle:
        return Outcome(program, "discarded", oracle["error"])
    expected = oracle["ok"]
    try:
        t = translate(program.source, queries=program.queries)
    except Exception as e:  # noqa: BLE001
        return Outcome(program, "plp_error", f"translator: {type(e).__name__}: {e}")
    try:
        got = run(t)
    except Exception as e:  # noqa: BLE001
        return Outcome(program, "plp_error", f"{type(e).__name__}: {e}"[:300], t.source)
    diffs = []
    for key, name, _ in t.queries:
        want = expected.get(key.replace(" ", ""), 0.0)
        if abs(got[name] - want) > TOL:
            diffs.append(f"{key}: ProbLog {want:.6g}, plp {got[name]:.6g}")
    if diffs:
        return Outcome(program, "differ", "; ".join(diffs), t.source)
    return Outcome(program, "agree", plp_source=t.source)


def check(seeds, python: str) -> list[Outcome]:
    programs = [generate(s) for s in seeds]
    oracle = run_problog([p.source for p in programs], python)
    return [compare(p, o) for p, o in zip(programs, oracle)]


def minimize(program: Program, python: str) -> Program:
    """Shrink a failing program: drop clauses, then queries, while it still fails the
    same way (ProbLog accepts it, and plp differs or raises). Greedy, one pass per round,
    each round's candidates evaluated by ProbLog in one batch."""
    def fails(o: Outcome) -> bool:
        return o.status in ("differ", "plp_error")

    def variants(p: Program):
        lines = p.source.splitlines()
        for i, line in enumerate(lines):
            if line.startswith(":-") or line.startswith("query("):
                continue
            yield Program(p.seed, "\n".join(lines[:i] + lines[i + 1:]) + "\n", p.queries, p.features)
        if len(p.queries) > 1:
            for q in p.queries:
                src = "\n".join(l for l in lines if l != f"query({q}).") + "\n"
                yield Program(p.seed, src, [x for x in p.queries if x != q], p.features)

    current = program
    while True:
        candidates = list(variants(current))
        oracle = run_problog([c.source for c in candidates], python)
        for c, o in zip(candidates, oracle):
            if fails(compare(c, o)):
                current = c
                break
        else:
            return current


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=200, help="number of programs")
    ap.add_argument("--seed", type=int, default=0, help="first seed")
    ap.add_argument("--show", type=int, default=3, help="failures to print in full")
    ap.add_argument("--minimize", type=int, metavar="SEED",
                    help="shrink the failing program of SEED and print it")
    args = ap.parse_args()
    python = problog_python()
    if python is None:
        sys.exit("No ProbLog: set PROBLOG_PYTHON to an interpreter with problog installed.")
    if args.minimize is not None:
        program = generate(args.minimize)
        small = minimize(program, python)
        o = compare(small, run_problog([small.source], python)[0])
        print(f"seed {args.minimize} {o.status}: {o.detail}\n--- ProbLog\n{small.source}"
              f"--- plp\n{o.plp_source}")
        return
    outcomes = check(range(args.seed, args.seed + args.n), python)
    counts: dict[str, int] = {}
    for o in outcomes:
        counts[o.status] = counts.get(o.status, 0) + 1
    print(" ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    failures = [o for o in outcomes if o.status in ("differ", "plp_error")]
    for o in failures:
        print(f"seed {o.program.seed} {o.status} [{', '.join(sorted(o.program.features))}]: "
              f"{o.detail}")
    for o in failures[:args.show]:
        print(f"\n--- seed {o.program.seed} (ProbLog)\n{o.program.source}--- plp\n{o.plp_source}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
