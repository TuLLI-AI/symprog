import pytest

from symprog import Parser

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def prob(program) -> float:
    return program.inference().inference.item()

# ---------------------------------------------------------------------------
# Regression: bare atom as a constraint (was silently dropped)
# ---------------------------------------------------------------------------

def test_bare_atom():
    @Parser(language="constraint")
    def prog():
        a: 0.9  # type: ignore
        a  # type: ignore

    assert prob(prog) == pytest.approx(0.9, abs=1e-5)


def test_bare_atom_operator_notation():
    @Parser(language="constraint")
    def prog():
        a: 0.9  # type: ignore
        And(a, a)  # type: ignore
        Or(a, a)   # type: ignore

    assert prob(prog) == pytest.approx(0.9, abs=1e-5)


# ---------------------------------------------------------------------------
# Basic propositional formulas
# ---------------------------------------------------------------------------

def test_negation():
    @Parser(language="constraint")
    def prog():
        a: 0.9  # type: ignore
        not a  # type: ignore

    assert prob(prog) == pytest.approx(0.1, abs=1e-5)


def test_conjunction():
    @Parser(language="constraint")
    def prog():
        a: 0.9  # type: ignore
        b: 0.7  # type: ignore
        a and b  # type: ignore

    assert prob(prog) == pytest.approx(0.9 * 0.7, abs=1e-5)


def test_disjunction():
    @Parser(language="constraint")
    def prog():
        a: 0.9  # type: ignore
        b: 0.7  # type: ignore
        a or b  # type: ignore

    assert prob(prog) == pytest.approx(1 - 0.1 * 0.3, abs=1e-5)


def test_tautology():
    @Parser(language="constraint")
    def prog():
        a: 0.9  # type: ignore
        a or not a  # type: ignore

    assert prob(prog) == pytest.approx(1.0, abs=1e-5)


def test_contradiction():
    @Parser(language="constraint")
    def prog():
        a: 0.9  # type: ignore
        a and not a  # type: ignore

    assert prob(prog) == pytest.approx(0.0, abs=1e-5)


# ---------------------------------------------------------------------------
# Operator notation: Implies, Biconditional, Xor, Not
# ---------------------------------------------------------------------------

def test_implies():
    # P(not a or b) = P(not a) + P(a)*P(b) = 0.1 + 0.9*0.7 = 0.73
    @Parser(language="constraint")
    def prog():
        a: 0.9  # type: ignore
        b: 0.7  # type: ignore
        Implies(a, b)  # type: ignore

    assert prob(prog) == pytest.approx(0.1 + 0.9 * 0.7, abs=1e-5)


def test_biconditional():
    # P(a<=>b) = P(a)*P(b) + P(~a)*P(~b) = 0.81 + 0.01 = 0.82
    @Parser(language="constraint")
    def prog():
        a: 0.9  # type: ignore
        b: 0.9  # type: ignore
        Biconditional(a, b)  # type: ignore

    assert prob(prog) == pytest.approx(0.81 + 0.01, abs=1e-5)


def test_xor_binary():
    # P(a xor b) = P(a)*P(~b) + P(~a)*P(b) = 0.9*0.3 + 0.1*0.7 = 0.34
    @Parser(language="constraint")
    def prog():
        a: 0.9  # type: ignore
        b: 0.7  # type: ignore
        Xor(a, b)  # type: ignore

    assert prob(prog) == pytest.approx(0.9 * 0.3 + 0.1 * 0.7, abs=1e-5)


def test_xor_ternary():
    # P(exactly one of a,b,c) = 0.9*0.3*0.5 + 0.1*0.7*0.5 + 0.1*0.3*0.5 = 0.185
    @Parser(language="constraint")
    def prog():
        a: 0.9  # type: ignore
        b: 0.7  # type: ignore
        c: 0.5  # type: ignore
        Xor(a, b, c)  # type: ignore

    expected = 0.9 * 0.3 * 0.5 + 0.1 * 0.7 * 0.5 + 0.1 * 0.3 * 0.5
    assert prob(prog) == pytest.approx(expected, abs=1e-5)


def test_not_operator():
    @Parser(language="constraint")
    def prog():
        a: 0.9  # type: ignore
        Not(a)  # type: ignore

    assert prob(prog) == pytest.approx(0.1, abs=1e-5)


# ---------------------------------------------------------------------------
# Infix / operator-notation equivalence
# ---------------------------------------------------------------------------

def test_and_infix_vs_operator():
    @Parser(language="constraint")
    def prog_infix():
        a: 0.9  # type: ignore
        b: 0.7  # type: ignore
        a and b  # type: ignore

    @Parser(language="constraint")
    def prog_op():
        a: 0.9  # type: ignore
        b: 0.7  # type: ignore
        And(a, b)  # type: ignore

    assert prob(prog_infix) == pytest.approx(prob(prog_op), abs=1e-6)


def test_or_infix_vs_operator():
    @Parser(language="constraint")
    def prog_infix():
        a: 0.9  # type: ignore
        b: 0.7  # type: ignore
        a or b  # type: ignore

    @Parser(language="constraint")
    def prog_op():
        a: 0.9  # type: ignore
        b: 0.7  # type: ignore
        Or(a, b)  # type: ignore

    assert prob(prog_infix) == pytest.approx(prob(prog_op), abs=1e-6)


def test_not_infix_vs_operator():
    @Parser(language="constraint")
    def prog_infix():
        a: 0.9  # type: ignore
        not a  # type: ignore

    @Parser(language="constraint")
    def prog_op():
        a: 0.9  # type: ignore
        Not(a)  # type: ignore

    assert prob(prog_infix) == pytest.approx(prob(prog_op), abs=1e-6)


# ---------------------------------------------------------------------------
# Multiple constraints (implicit conjunction across lines)
# ---------------------------------------------------------------------------

def test_multiple_constraints():
    @Parser(language="constraint")
    def prog():
        a: 0.9  # type: ignore
        b: 0.7  # type: ignore
        a  # type: ignore
        b  # type: ignore

    # two separate lines → P(a and b) = 0.9 * 0.7
    assert prob(prog) == pytest.approx(0.9 * 0.7, abs=1e-5)


def test_multiple_constraints_equals_conjunction():
    @Parser(language="constraint")
    def prog_split():
        a: 0.9  # type: ignore
        b: 0.7  # type: ignore
        a  # type: ignore
        b  # type: ignore

    @Parser(language="constraint")
    def prog_conjoined():
        a: 0.9  # type: ignore
        b: 0.7  # type: ignore
        a and b  # type: ignore

    assert prob(prog_split) == pytest.approx(prob(prog_conjoined), abs=1e-6)


# ---------------------------------------------------------------------------
# Conditioning
# ---------------------------------------------------------------------------

def test_conditioning_self():
    """P(a | a) = 1."""
    @Parser(language="constraint")
    def prog():
        a: 0.9  # type: ignore
        a  # type: ignore
        condition: a  # type: ignore

    assert prob(prog) == pytest.approx(1.0, abs=1e-5)


def test_conditioning_independent():
    """P(a => b | a) = P(b | a) = P(b) = 0.7 for independent a, b."""
    @Parser(language="constraint")
    def prog():
        a: 0.5  # type: ignore
        b: 0.7  # type: ignore
        Implies(a, b)  # type: ignore
        condition: a  # type: ignore

    assert prob(prog) == pytest.approx(0.7, abs=1e-5)


# ---------------------------------------------------------------------------
# First-order grounding
# ---------------------------------------------------------------------------

def test_grounding_xor():
    """Xor(s(X)) grounds to Xor(s__a, s__b)."""
    @Parser(language="constraint")
    def prog():
        a: X  # type: ignore
        b: X  # type: ignore
        s: {a: 0.9, b: 0.7}  # type: ignore
        Xor(s(X))  # type: ignore

    # P(Xor(s__a, s__b)) = 0.9*0.3 + 0.1*0.7 = 0.34
    assert prob(prog) == pytest.approx(0.9 * 0.3 + 0.1 * 0.7, abs=1e-5)


def test_grounding_and():
    """And(s(X)) grounds to And(s__a, s__b)."""
    @Parser(language="constraint")
    def prog():
        a: X  # type: ignore
        b: X  # type: ignore
        s: {a: 0.9, b: 0.7}  # type: ignore
        And(s(X))  # type: ignore

    assert prob(prog) == pytest.approx(0.9 * 0.7, abs=1e-5)

def test_grounding_single():
    """And(s(X)) grounds to And(s__a)."""
    @Parser(language="constraint")
    def prog():
        a: X  # type: ignore
        s: {a: 0.9}  # type: ignore
        And(s(X))  # type: ignore

    assert prob(prog) == pytest.approx(0.9, abs=1e-5)


def test_grounding_or():
    """Or(s(X)) grounds to Or(s__a, s__b)."""
    @Parser(language="constraint")
    def prog():
        a: X  # type: ignore
        b: X  # type: ignore
        s: {a: 0.9, b: 0.7}  # type: ignore
        Or(s(X))  # type: ignore

    assert prob(prog) == pytest.approx(1 - 0.1 * 0.3, abs=1e-5)


def test_grounding_aggregate_condition():
    """condition: Xor(s(X)) grounds to a single Xor over the domain, not one per element."""
    @Parser(language="constraint")
    def prog():
        a: X  # type: ignore
        b: X  # type: ignore
        s: {a: 0.9, b: 0.7}  # type: ignore
        t: {a: 1.0, b: 0.0}  # type: ignore
        Or(s(X) and t(X))  # type: ignore
        condition: Xor(s(X))  # type: ignore

    # P(s__a | exactly one of s__a, s__b) = 0.9*0.3 / (0.9*0.3 + 0.1*0.7)
    assert prob(prog) == pytest.approx(0.27 / 0.34, abs=1e-5)


def test_grounding_constant_atom():
    """A body atom on a domain constant, s(a), grounds to s__a (was silently dropped)."""
    @Parser(language="constraint")
    def prog():
        a: X  # type: ignore
        b: X  # type: ignore
        s: {a: 0.9, b: 0.7}  # type: ignore
        s(a)  # type: ignore

    assert prob(prog) == pytest.approx(0.9, abs=1e-5)


def test_grounding_constant_formula_and_condition():
    """Constants ground inside formulas and conditions alike."""
    @Parser(language="constraint")
    def prog():
        a: X  # type: ignore
        b: X  # type: ignore
        s: {a: 0.9, b: 0.7}  # type: ignore
        s(a) and not s(b)  # type: ignore
        condition: s(a) or s(b)  # type: ignore

    assert prob(prog) == pytest.approx(0.9 * 0.3 / (1 - 0.1 * 0.3), abs=1e-5)


def test_grounding_universal_condition():
    """condition: s(X) (no aggregate) conjoins its ground instances into one condition."""
    @Parser(language="constraint")
    def prog():
        a: X  # type: ignore
        b: X  # type: ignore
        s: {a: 0.9, b: 0.7}  # type: ignore
        t: {a: 0.5, b: 0.5}  # type: ignore
        And(t(X))  # type: ignore
        condition: Implies(s(X), t(X))  # type: ignore

    # P(t_a & t_b | (s_a -> t_a) & (s_b -> t_b)), each element independent:
    # P(t | s -> t) = 0.5 / (1 - p_s * 0.5)
    expected = (0.5 / (1 - 0.9 * 0.5)) * (0.5 / (1 - 0.7 * 0.5))
    assert prob(prog) == pytest.approx(expected, abs=1e-5)


def test_grounding_relation():
    """Predicates with several arguments ground over all of their types (their atoms had
    no weights, so the solver rejected them as unknown variables)."""
    @Parser(language="constraint")
    def prog():
        a: X  # type: ignore
        b: X  # type: ignore
        c: Y  # type: ignore
        Or(edge(X, Y))  # type: ignore

    ## two fair atoms, edge__a__c and edge__b__c, and no others
    assert prob(prog) == pytest.approx(0.75, abs=1e-5)
    assert prog.solver.weight_names == ["edge__a__c", "edge__b__c"]
    assert prog.inference(mode="Count", fast=True).inference == 3


def test_grounding_relation_with_weighted_predicate():
    """Relations can be mixed with weighted one-argument predicates."""
    @Parser(language="constraint")
    def prog():
        a: X  # type: ignore
        b: X  # type: ignore
        s: {a: 0.9, b: 0.7}  # type: ignore
        Implies(edge(a, b), s(b))  # type: ignore

    assert prob(prog) == pytest.approx(1 - 0.5 * 0.3, abs=1e-5)


def test_grounding_relation_sudoku():
    """A 4x4 Sudoku over typed rows, columns and digits has 288 solutions."""
    @Parser(language="constraint")
    def sudoku():
        r1: Row; r2: Row; r3: Row; r4: Row  # type: ignore
        c1: Col; c2: Col; c3: Col; c4: Col  # type: ignore
        d1: Digit; d2: Digit; d3: Digit; d4: Digit  # type: ignore

        Xor(at(Row, Col, d1), at(Row, Col, d2), at(Row, Col, d3), at(Row, Col, d4))  # type: ignore
        Or(at(Row, c1, Digit), at(Row, c2, Digit), at(Row, c3, Digit), at(Row, c4, Digit))  # type: ignore
        Or(at(r1, Col, Digit), at(r2, Col, Digit), at(r3, Col, Digit), at(r4, Col, Digit))  # type: ignore
        Or(at(r1, c1, Digit), at(r1, c2, Digit), at(r2, c1, Digit), at(r2, c2, Digit))  # type: ignore
        Or(at(r1, c3, Digit), at(r1, c4, Digit), at(r2, c3, Digit), at(r2, c4, Digit))  # type: ignore
        Or(at(r3, c1, Digit), at(r3, c2, Digit), at(r4, c1, Digit), at(r4, c2, Digit))  # type: ignore
        Or(at(r3, c3, Digit), at(r3, c4, Digit), at(r4, c3, Digit), at(r4, c4, Digit))  # type: ignore

    assert sudoku.inference(mode="Count", fast=True).inference == 288

    ## the top row starts 1, 2 and cell (2, 1) is a 3, so cell (2, 2) is a 4
    clues = {"at__r1__c1__d1", "at__r1__c2__d2", "at__r2__c1__d3"}
    posterior = sudoku.inference(query={"at__r2__c2__d4"}, evidence=clues).inference
    assert posterior.item() == pytest.approx(1.0, abs=1e-5)


# ---------------------------------------------------------------------------
# Categorical choices (OneOf)
# ---------------------------------------------------------------------------

PX, PY = [0.7, 0.2, 0.1], [0.5, 0.4, 0.1]


@Parser(language="constraint")
def different():
    """Two choices from {v1, v2, v3} that must differ."""
    v1: V; v2: V; v3: V  # type: ignore
    x: {v1: 0.7, v2: 0.2, v3: 0.1}  # type: ignore
    y: {v1: 0.5, v2: 0.4, v3: 0.1}  # type: ignore
    OneOf(x(V), V)  # type: ignore
    OneOf(y(V), V)  # type: ignore
    not (x(V) and y(V))  # type: ignore


def choice_prob(event, given=lambda i, j: True):
    """P(event | given) for the two choices, by enumeration."""
    table = [(PX[i] * PY[j], event(i, j), given(i, j)) for i in range(3) for j in range(3)]
    return sum(p for p, e, g in table if e and g) / sum(p for p, _, g in table if g)


def test_oneof_probability_and_posterior():
    assert prob(different) == pytest.approx(choice_prob(lambda i, j: i != j), abs=1e-5)
    for j in range(3):
        posterior = different.inference(query={f"y__v{j + 1}"}).inference.item()
        assert posterior == pytest.approx(choice_prob(lambda _, b: b == j, lambda a, b: a != b), abs=1e-5)


def test_oneof_evidence():
    ## evidence for an option
    result = different.inference(evidence={"x__v1"}).inference.item()
    assert result == pytest.approx(choice_prob(lambda i, j: i != j, lambda i, _: i == 0), abs=1e-5)
    ## evidence against an option, with a query
    result = different.inference(query={"y__v1"}, evidence={"~x__v1"}).inference.item()
    assert result == pytest.approx(choice_prob(lambda _, j: j == 0, lambda i, j: i != j and i != 0), abs=1e-5)
    ## ... which would be normalized incorrectly without one
    with pytest.raises(ValueError, match="condition"):
        different.inference(evidence={"~x__v1"})
    with pytest.raises(ValueError, match="condition"):
        different.inference(conditional="x__v1")


def test_query_and_evidence_notation():
    """Atoms in queries and evidence can be written as in the program."""
    def value(**kwargs):
        return different.inference(**kwargs).inference.item()

    expected = value(query={"y__v1"}, evidence={"~x__v1"})
    assert value(query={"y(v1)"}, evidence={"~x(v1)"}) == expected
    assert value(query="y( v1 )", evidence="~x(v1)") == expected
    assert value(query={"y(v1)"}, evidence="~x(v1) ~x(v2)") == value(query={"y__v1"}, evidence="~x__v1 ~x__v2")
    ## several queries, and gradients
    assert [out.inference.item() for out in different.inference(queries="x(v1) y(v1)")] == [
        value(query="x(v1)"), value(query="y(v1)")
    ]
    grad = different.grad(query={"y(v1)"}, evidence={"x(v2)"}, key="weights")
    assert grad.tolist() == different.grad(query={"y__v1"}, evidence={"x__v2"}, key="weights").tolist()
    ## the checks on evidence and unknown atoms still apply
    with pytest.raises(ValueError, match="condition"):
        different.inference(evidence={"~x(v1)"})
    with pytest.raises(ValueError, match="Unknown variable"):
        different.inference(query={"y(v9)"})


def test_query_notation_relation():
    """Atoms with several arguments, with and without spaces."""
    @Parser(language="constraint")
    def graph():
        n1: N; n2: N  # type: ignore
        red: C; blue: C  # type: ignore
        OneOf(color(N, C), C)  # type: ignore
        not (color(n1, C) and color(n2, C))  # type: ignore

    for query in ({"color(n1,red)"}, {"color(n1, red)"}, "color(n1, red)"):
        assert graph.inference(query=query).inference.item() == pytest.approx(0.5)
    out = graph.inference(query={"color(n1, red)"}, evidence="color(n2, blue) ~color(n2, red)")
    assert out.inference.item() == pytest.approx(1.0)


@pytest.mark.parametrize("literals, expected", [
    ("at(r2,c2,d4)", "at__r2__c2__d4"),
    ("at( r2 , c2,  d4 )", "at__r2__c2__d4"),
    ("~at(r2, c2, d4)", "~at__r2__c2__d4"),
    ("s(a)", "s__a"),
    ("s(a) ~t(a, b) c", "s__a ~t__a__b c"),
    ## variable names are unchanged
    ("at__r2__c2__d4", "at__r2__c2__d4"),
    ("~a", "~a"),
    ("", ""),
    ## so are operators, which are not predicates
    ("Not(a)", "Not(a)"),
])
def test_normalize_literals(literals, expected):
    assert different.language.normalize_literals(literals) == expected


def test_normalize_literals_other_languages():
    """Only the constraint language rewrites literals."""
    for name in ("plp", "brasp"):
        assert Parser(language=name).language.normalize_literals("s(a)") == "s(a)"


def test_query_notation_tensorize():
    torch = pytest.importorskip("torch")
    modules = [
        different.tensorize(query={"y(v1)"}, evidence={"x(v2)"}),
        different.tensorize(query={"y__v1"}, evidence={"x__v2"}),
    ]
    names = different.solver.weight_names
    weights = different.solver.weights.weights.detach()
    expected = different.inference(query={"y(v1)"}, evidence={"x(v2)"}).inference.item()
    for module in modules:
        result = module(**{name: weights[names.index(name)] for name in module.input_symbols})
        assert torch.as_tensor(result).item() == pytest.approx(expected, abs=1e-5)


def test_query_notation_independent_variables():
    """The notation does not depend on `OneOf`, and mixes with plain variables."""
    @Parser(language="constraint")
    def prog():
        a: X; b: X  # type: ignore
        s: {a: 0.3, b: 0.6}  # type: ignore
        rain: 0.2
        Or(s(a), s(b), rain)  # type: ignore

    total = 1 - 0.7 * 0.4 * 0.8
    assert prog.inference(query="s(a)").inference.item() == pytest.approx(0.3 / total, abs=1e-5)
    ## without s(a) and rain, only s(b) can satisfy the program
    result = prog.inference(query={"s(b)"}, evidence={"~s(a)", "~rain"}).inference.item()
    assert result == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("atom", [
    "y(v9)",        # unknown constant
    "z(v1)",        # unknown predicate
    "y(V)",         # a type rather than a constant
    "y(v1, v2)",    # wrong number of arguments
    "y(v1",         # unbalanced
])
def test_query_notation_unknown_atoms(atom):
    for kwargs in ({"query": {atom}}, {"query": {"x(v1)"}, "evidence": {atom}}):
        with pytest.raises(ValueError, match="Unknown variable"):
            different.inference(**kwargs)


def test_oneof_condition():
    """The options are exclusive in the probability of the condition too."""
    @Parser(language="constraint")
    def prog():
        v1: V; v2: V; v3: V  # type: ignore
        x: {v1: 0.7, v2: 0.2, v3: 0.1}  # type: ignore
        y: {v1: 0.5, v2: 0.4, v3: 0.1}  # type: ignore
        OneOf(x(V), V); OneOf(y(V), V)  # type: ignore
        not (x(V) and y(V))  # type: ignore
        condition: x(v1) or y(v2)  # type: ignore

    expected = choice_prob(lambda i, j: i != j, lambda i, j: i == 0 or j == 1)
    assert prob(prog) == pytest.approx(expected, abs=1e-5)
    samples = prog.sample(4000)
    assert samples["return_values"]["True"] / samples["executed"] == pytest.approx(expected, abs=0.05)


def test_oneof_differs_from_xor():
    """A choice is certain to have one option, independent variables are not."""
    @Parser(language="constraint")
    def choice():
        a: X; b: X; c: X  # type: ignore
        OneOf(s(X), X)  # type: ignore

    @Parser(language="constraint")
    def coins():
        a: X; b: X; c: X  # type: ignore
        Xor(s(X))  # type: ignore

    assert prob(choice) == pytest.approx(1.0, abs=1e-5)
    assert prob(coins) == pytest.approx(3 / 8, abs=1e-5)
    assert choice.sample(50)["return_values"] == {"True": 50.0}


def test_oneof_before_and_after_use():
    """The position of a OneOf does not matter, and independent variables can be mixed in."""
    @Parser(language="constraint")
    def prog():
        a: X; b: X; c: X  # type: ignore
        t: {a: 0.3}  # type: ignore
        Implies(s(a), t(a))  # type: ignore
        OneOf(s(X), X)  # type: ignore
        s: {a: 0.5, b: 0.25, c: 0.25}  # type: ignore

    assert prob(prog) == pytest.approx(0.5 + 0.5 * 0.3, abs=1e-5)
    samples = prog.sample(4000)
    assert samples["return_values"]["True"] / samples["attempts"] == pytest.approx(0.65, abs=0.05)


def test_oneof_gradient():
    """The gradient of log P in the logits is the posterior minus the prior."""
    torch = pytest.importorskip("torch")
    different.inference()
    names = different.solver.weight_names
    prior = torch.tensor([PX, PY], dtype=torch.float64)
    order = [f"{choice}__v{v}" for choice in "xy" for v in (1, 2, 3)]
    logits = prior.log().requires_grad_()
    weights = logits.softmax(1).flatten()[[order.index(name) for name in names]]
    log_prob = different.solver.as_function(mode="LogProb")(weights)
    grad, = torch.autograd.grad(log_prob, logits)
    posterior = torch.tensor([[different.inference(query={f"{c}__v{v}"}).inference.item() for v in (1, 2, 3)] for c in "xy"])
    assert torch.allclose(grad.float(), (posterior - prior).float(), atol=1e-5)


def test_oneof_sudoku():
    """Under a uniform model, a 4x4 grid is a valid Sudoku with probability 288 / 4^16."""
    @Parser(language="constraint")
    def sudoku():
        r1: R; r2: R; r3: R; r4: R  # type: ignore
        c1: C; c2: C; c3: C; c4: C  # type: ignore
        d1: D; d2: D; d3: D; d4: D  # type: ignore

        OneOf(at(R, C, D), D)  # type: ignore
        Or(at(R, c1, D), at(R, c2, D), at(R, c3, D), at(R, c4, D))  # type: ignore
        Or(at(r1, C, D), at(r2, C, D), at(r3, C, D), at(r4, C, D))  # type: ignore
        Or(at(r1, c1, D), at(r1, c2, D), at(r2, c1, D), at(r2, c2, D))  # type: ignore
        Or(at(r1, c3, D), at(r1, c4, D), at(r2, c3, D), at(r2, c4, D))  # type: ignore
        Or(at(r3, c1, D), at(r3, c2, D), at(r4, c1, D), at(r4, c2, D))  # type: ignore
        Or(at(r3, c3, D), at(r3, c4, D), at(r4, c3, D), at(r4, c4, D))  # type: ignore

    assert sudoku.inference(mode="Count", fast=True).inference == 288
    assert prob(sudoku) == pytest.approx(288 / 4**16, rel=1e-4)


def test_oneof_invalid():
    def partial_weights():
        a: X; b: X  # type: ignore
        s: {a: 0.5}  # type: ignore
        OneOf(s(X), X)  # type: ignore

    def wrong_sum():
        a: X; b: X  # type: ignore
        s: {a: 0.5, b: 0.6}  # type: ignore
        OneOf(s(X), X)  # type: ignore

    def nested():
        a: X; b: X  # type: ignore
        Not(OneOf(s(X), X))  # type: ignore

    def in_condition():
        a: X; b: X  # type: ignore
        s(a)  # type: ignore
        condition: OneOf(s(X), X)  # type: ignore

    def unknown_type():
        a: X; b: X  # type: ignore
        OneOf(s(X), Y)  # type: ignore

    def twice():
        a: X; b: X  # type: ignore
        c: Y; d: Y  # type: ignore
        OneOf(s(X, Y), X)  # type: ignore
        OneOf(s(X, Y), Y)  # type: ignore

    for program, message in [
        (partial_weights, "every option"), (wrong_sum, "sum to 1"), (nested, "statement of its own"),
        (in_condition, "statement of its own"), (unknown_type, "declared beforehand"), (twice, "another OneOf"),
    ]:
        with pytest.raises(ValueError, match=message):
            Parser(language="constraint")(program).inference()


# ---------------------------------------------------------------------------
# Invalid programs
# ---------------------------------------------------------------------------

def test_import_raises():
    with pytest.raises((ValueError, Exception)):
        @Parser(language="constraint")
        def prog():
            import os  # type: ignore


def test_non_float_weight_raises():
    with pytest.raises((ValueError, Exception)):
        @Parser(language="constraint")
        def prog():
            a: 1  # type: ignore  # int, not float
            a  # type: ignore


def test_nested_function_raises():
    with pytest.raises((ValueError, Exception)):
        @Parser(language="constraint")
        def prog():
            a: 0.9  # type: ignore
            def helper(): pass  # type: ignore

# ---------------------------------------------------------------------------
# Programs without weights (should default to 0.5)
# ---------------------------------------------------------------------------

#### doesn't work 
# def test_no_weight():
#     @Parser(language="constraint")
#     def prog():
#         a and b  # type: ignore

#     assert prob(prog) == pytest.approx(0.25, abs=1e-5)