# type: ignore
"""Tests for compiling CNFs to decision-DNNF circuits
(symprog.solvers.solver_interfaces.ddnnf), checked against brute-force enumeration, with
and without pruning by a SAT solver."""
import itertools
import math
import random

import pytest
from pysat.solvers import Solver as SatSolver

from symprog import Solver
from symprog.solvers.solver_interfaces.ddnnf import AND, OR, LIT, compile_cnf, elimination_order

pytestmark = pytest.mark.filterwarnings("ignore::symprog.ExperimentalWarning")


class Prob:
    """Weighted model counting with floats."""
    true, false = 1.0, 0.0
    sum = staticmethod(lambda x, y: x + y)
    product = staticmethod(lambda x, y: x * y)


def brute_force(clauses, n, weights):
    total = 0.0
    for values in itertools.product([False, True], repeat=n):
        if all(any((l > 0) == values[abs(l) - 1] for l in c) for c in clauses):
            total += math.prod(weights[v + 1] if b else 1 - weights[v + 1] for v, b in enumerate(values))
    return total


def compile_(clauses, sat_prune, branching="min-fill"):
    if not sat_prune:
        return compile_cnf(clauses, branching=branching)
    with SatSolver(name="m22", bootstrap_with=clauses) as sat:
        return compile_cnf(clauses, sat_solver=sat, branching=branching)


def wmc(circuit, n, weights):
    return circuit.evaluate(
        Prob(),
        literal=lambda l: weights[abs(l)] if l > 0 else 1 - weights[abs(l)],
        smooth_vars=range(1, n + 1),
    )


def random_cnf(rng, n, m, k=3):
    return [[v * rng.choice([-1, 1]) for v in rng.sample(range(1, n + 1), k)] for _ in range(m)]


@pytest.mark.parametrize("branching", ["auto", "min-fill", "min-degree", "frequency"])
@pytest.mark.parametrize("sat_prune", [False, True])
@pytest.mark.parametrize("seed", range(40))
def test_random_cnf_matches_brute_force(seed, sat_prune, branching):
    rng = random.Random(seed)
    n = rng.randint(3, 10)
    clauses = random_cnf(rng, n, rng.randint(1, 5 * n), k=min(3, n))
    weights = {v: rng.uniform(0.05, 0.95) for v in range(1, n + 1)}
    circuit = compile_(clauses, sat_prune, branching)
    assert wmc(circuit, n, weights) == pytest.approx(brute_force(clauses, n, weights), abs=1e-9)


@pytest.mark.parametrize("sat_prune", [False, True])
def test_circuit_is_decomposable_and_deterministic(sat_prune):
    rng = random.Random(0)
    clauses = random_cnf(rng, 12, 30)
    circuit = compile_(clauses, sat_prune)
    scope = circuit.variables()
    for i in circuit.reachable():
        kind, children = circuit.nodes[i]
        if kind == AND:
            ## children share no variables
            assert sum(len(scope[c]) for c in children) == len(scope[i])
        if kind == OR:
            ## the branches decide a shared variable in opposite ways
            first, second = (_literal_children(circuit, c) for c in children)
            assert any(-l in second for l in first)


def _literal_children(circuit, i):
    """The literals conjoined at node `i` (itself, if a literal)."""
    kind, payload = circuit.nodes[i]
    if kind == LIT:
        return {payload}
    if kind == AND:
        return {circuit.nodes[c][1] for c in payload if circuit.nodes[c][0] == LIT}
    return set()


@pytest.mark.parametrize("sat_prune", [False, True])
def test_unsatisfiable_component_makes_the_formula_false(sat_prune):
    ## two independent components, the second unsatisfiable (but not by unit propagation)
    clauses = [[1, 2], [-1, 3],
               [4, 5], [4, -5], [-4, 5], [-4, -5]]
    circuit = compile_(clauses, sat_prune)
    assert wmc(circuit, 5, {v: 0.5 for v in range(1, 6)}) == 0.0


def test_sat_pruning_and_caching_are_sound_across_components():
    ## a component (over 1, 2) shared by both branches of variable 5, and a component
    ## (over 3, 4) which is satisfiable only when 5 is true: pruning the false branch
    ## must not leave a wrong cached value for the shared component
    clauses = [[1, 2], [-1, -2],
               [3, 4, -5], [3, -4], [-3, 4], [-3, -4, 5], [5, 3], [5, -3]]
    weights = {v: 0.3 + 0.1 * v for v in range(1, 6)}
    with SatSolver(name="m22", bootstrap_with=clauses) as sat:
        circuit = compile_cnf(clauses, sat_solver=sat)
    assert wmc(circuit, 5, weights) == pytest.approx(brute_force(clauses, 5, weights))


def test_components_are_cached():
    ## different decisions on 1 and 2 leave the same residual formula over 5, ..., 9
    clauses = [[1, 2, 5], [-1, -2, 5], [1, -2, 6], [-1, 2, 6], [5, 6, 7], [-7, 8, 9], [-8, 9]]
    weights = {v: 0.1 * v for v in range(1, 10)}
    circuit = compile_cnf(clauses)
    assert circuit.stats["cache_hits"] > 0
    assert wmc(circuit, 9, weights) == pytest.approx(brute_force(clauses, 9, weights))


def test_constants():
    assert wmc(compile_cnf([]), 2, {1: 0.3, 2: 0.6}) == pytest.approx(1.0)
    assert wmc(compile_cnf([[]]), 2, {1: 0.3, 2: 0.6}) == 0.0
    assert wmc(compile_cnf([[1, -1]]), 1, {1: 0.3}) == pytest.approx(1.0)
    assert wmc(compile_cnf([[1], [-1]]), 1, {1: 0.3}) == 0.0


def test_elimination_order_covers_all_variables():
    clauses = [[1, -2], [2, 3], [3, -4, 5], [6]]
    for heuristic in ["min-fill", "min-degree"]:
        assert sorted(elimination_order(clauses, heuristic)) == [1, 2, 3, 4, 5, 6]
    with pytest.raises(ValueError):
        elimination_order(clauses, "nope")


def _parity(n):
    f = "v0"
    for i in range(1, n):
        f = f"Xor({f}, v{i})"
    return f


@pytest.mark.parametrize("n", [3, 8])
def test_pysat_clausify_matches_pysat(n):
    """The memoized Tseitin encoding has the same models as the formula."""
    s = Solver(_stype="pysat")
    s.add(_parity(n))
    assert int(s.query(mode="Count", fast=True).inference) == 2 ** (n - 1)
    assert len(list(s.models())) == 2 ** (n - 1)


def test_pysat_parity_chain_is_polynomial():
    """A chain of 150 XORs: exponential for pysat's own clausification (which walks the
    formula as a tree), and for branching on the inputs first; linear here."""
    n = 150
    s = Solver(_stype="pysat")
    s.add(_parity(n))
    clauses, _ = s.solver.clausify(s._formula_obj)
    assert len(clauses) < 20 * n
    circuit, _ = s.solver.compile(s._formula_obj)
    assert circuit.stats["decisions"] < 20 * n
    assert int(s.query(mode="Count", fast=True).inference) == 2 ** (n - 1)
