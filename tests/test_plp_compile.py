# type: ignore
"""plp compilation options: CNF compilation (`compile="cnf"`, `compile_options`) and
query-relevance pruning (`prune`) must not change any result."""
import pytest

from symprog import Parser
from symprog.solvers.solver_interfaces.sdd import cnf_var_order

PROGRAMS = {
    ## Tseitin removes the program's only formula (a tautology): an empty CNF
    "facts_only": """
def prog():
    a: 0.3
    b: 0.5
    query(a)
    query(b)
""",
    "cyclic_paths": """
def prog():
    e[n1, n2]: 0.6
    e[n2, n3]: 0.1
    e[n1, n3]: 0.4
    e[n3, n1]: 0.3
    e[n3, n4]: 0.8
    p[X, Y] :- e[X, Y]
    p[X, Y] :- e[X, Z] & p[Z, Y]
    query(p[n1, n4])
    query(p[n2, n1])
""",
    "ad_evidence_negation": """
def prog():
    c[n1]: 0.4
    c[n2]: 0.7
    a[X, 0.3] | b[X, 0.5] <= c[X]
    d[0.6] :- a[n1] & ~b[n2]
    f :- d | b[n1]
    g :- c[n1] & ~f
    evidence(c[n2], True)
    query(d)
    query(g)
""",
    "inhibitors": """
def prog():
    p1: 0.4; p2: 0.75
    n1: 0.3
    p[0.6] :- p1
    p[0.7] :- p2
    p[0.5, False] :- n1
    unrelated :- p2 & ~n1
    query(p)
""",
}

CONFIGS = {
    "direct-pruned": dict(prune=True),
    "cnf-pruned": dict(compile="cnf", prune=True),
    "cnf": dict(compile="cnf"),
    "cnf-right": dict(compile="cnf", compile_options=dict(vtree="right")),
    "cnf-min-fill": dict(compile="cnf", compile_options=dict(var_order="min-fill")),
    "cnf-min-degree-search": dict(
        compile="cnf",
        compile_options=dict(var_order="min-degree", search_period=5, post_minimize=True),
    ),
}


def probs(src, **kwargs):
    out = Parser(language="plp", **kwargs).parse(src).inference()
    out = out if isinstance(out, list) else [out]
    return [o.inference.item() for o in out]


@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("name", PROGRAMS)
def test_compilation_options_agree(name, config):
    assert probs(PROGRAMS[name], **CONFIGS[config]) == pytest.approx(
        probs(PROGRAMS[name]), abs=1e-6
    )


def test_pruning_drops_irrelevant_rules():
    src = """
def prog():
    e[n1, n2]: 0.5
    e[n2, n3]: 0.5
    e[n3, n4]: 0.5
    p[X, Y] :- e[X, Y]
    p[X, Y] :- e[X, Z] & p[Z, Y]
    query(p[n2, n4])
"""
    pruned = Parser(language="plp", prune=True).parse(src)
    full = Parser(language="plp").parse(src)
    assert probs(src) == pytest.approx([0.25], abs=1e-6)
    pruned.inference(), full.inference()
    ## the paths from n1 are not compiled, but every fact still has a weight
    assert "p__n1__n4" not in pruned.solver.solver.var_list
    assert "p__n1__n4" in full.solver.solver.var_list
    assert sorted(pruned.solver.weight_names) == sorted(full.solver.weight_names)


def test_query_outside_pruned_part_rebuilds():
    src = """
def prog():
    e[n1, n2]: 0.5
    e[n2, n3]: 0.5
    p[X, Y] :- e[X, Y]
    p[X, Y] :- e[X, Z] & p[Z, Y]
    query(p[n2, n3])
"""
    program = Parser(language="plp", prune=True).parse(src)
    assert program.inference().inference.item() == pytest.approx(0.5, abs=1e-6)
    ## p(n1, n3) was not compiled for the program's query: asking for it rebuilds
    out = program.inference(query="p__n1__n3")
    assert [o.inference.item() for o in out] == pytest.approx([0.25, 0.5], abs=1e-6)
    out = program.inference(evidence="p__n1__n3")
    assert out.inference.item() == pytest.approx(1.0, abs=1e-6)


def test_gradient_covers_pruned_facts():
    src = """
def prog():
    a: 0.4
    b: 0.7
    q :- a
    r :- b
    query(q)
"""
    program = Parser(language="plp", prune=True).parse(src)
    grad = program.grad(key="weights")
    names = program.solver.weight_names
    assert grad[names.index("a")].item() == pytest.approx(1.0, abs=1e-5)
    assert grad[names.index("b")].item() == pytest.approx(0.0, abs=1e-5)


def test_invalid_compile_options():
    with pytest.raises(ValueError, match="compile must be one of"):
        Parser(language="plp", compile="bdd")
    with pytest.raises(ValueError, match="only to compile='cnf'"):
        Parser(language="plp", compile_options=dict(vtree="right"))


@pytest.mark.parametrize("heuristic", ["min-degree", "min-fill"])
def test_cnf_var_order_is_a_permutation(heuristic):
    dimacs = "p cnf 5 3\n1 -2 0\n2 3 0\n-3 1 0\n"
    order = cnf_var_order(dimacs, 5, heuristic)
    assert sorted(order) == [1, 2, 3, 4, 5]
    assert order[-1] in (4, 5)  # variables in no clause come last
