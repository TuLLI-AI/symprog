# type: ignore
import pytest

from symprog import Parser

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def prob(program) -> float:
    return program.inference().inference.item()

# ---------------------------------------------------------------------------
# Comparison to problog: https://dtai.cs.kuleuven.be/problog/tutorial/basic/10_inhibitioneffects.html
# ---------------------------------------------------------------------------

def test_inhibition_basic():
    # https://dtai.cs.kuleuven.be/problog/editor.html#task=prob&hash=e5970d5443c8e62c298a46a87fa29689
    @Parser(language="plp")
    def noisyor():
        c1: 0.5; c2: 0.5
        
        e[0.3] :- c1 
        e[0.4] :- c2
        
        evidence(c1, True)
        evidence(c2, True)
        
        query(e)

    assert prob(noisyor) == pytest.approx(0.5800000429153442, abs=1e-5)

def test_inhibition_1(): 
    @Parser(language="plp")
    def inhibition_1():
        p1: 0.4; p2: 0.75
        n1: 0.3; n2: 0.6
        
        p[0.6] :- p1 
        p[0.7] :- p2
        n[0.7] :- n1
        n[0.6] :- n2
        y :- p
        y[False] :- n
        
        ## evidence and query 
        evidence(p1, False)
        evidence(n1, False)
        query(y)

    assert prob(inhibition_1) == pytest.approx(0.3359999656677246, abs=1e-5)

def test_inhibition_2():
    # https://dtai.cs.kuleuven.be/problog/editor.html#task=prob&hash=ecfaa78c4e594401b76f230f45a64f8c
    @Parser(language="plp")
    def inh():
        c1: 0.5; c2: 0.5
            
        e1[0.3] :- c1 
        ## weighted inhibitory rules 
        e1[0.2, False] :- c2

        e2[0.4] :- c2 
        ## weighted inhibitory rules 
        e2[0.2, False] :- c1

        e :- e1 
        e :- e2
        
        evidence(c1, True)
        evidence(c2, True)
            
        query(e)

    assert prob(inh) == pytest.approx(0.4832, abs=1e-5)

def test_inhibition_3():
    # https://dtai.cs.kuleuven.be/problog/editor.html#task=prob&hash=ecfaa78c4e594401b76f230f45a64f8c
    @Parser(language="plp")
    def inh2():
        c1: 0.5; c2: 0.5
            
        e[0.3] :- c1 
        e[0.4] :- c2 

        e[0.166666, False] :- c1 & c2
        evidence(c1, True)
        evidence(c2, True)
        query(e)

    assert prob(inh2) == pytest.approx(0.4833333, abs=1e-5)

def test_non_disjoint_proof():
    # https://dtai.cs.kuleuven.be/problog/editor.html#task=prob&hash=cdcaf69e24a6d1979c6853987bf25096
    @Parser(language="plp")
    def disjoint():
        head_1: 0.4; head_2: 0.7; head_3: 0.5
        win :- head_1
        win :- head_2 & head_3 
        query(win)

    assert prob(disjoint) == pytest.approx(0.61, abs=1e-5)

def test_ad_1():
    @Parser(language="plp")
    def simple_ad():
        a[0.5] | c[0.05]
        f:0.4
        
        b :- a 
        b :- c
        d :- b & f

        query(b)

    assert prob(simple_ad) == pytest.approx(0.55000, abs=1e-5)    


def test_bayes_net_1():
    
    @Parser(language="plp")
    def bayes1():
        burglary: 0.7
        earthquake: 0.2
        p_alarm1: 0.9
        p_alarm2: 0.8
        p_alarm3: 0.1

        alarm :- burglary & earthquake & p_alarm1
        alarm :- burglary & ~earthquake & p_alarm2
        alarm :- ~burglary & earthquake & p_alarm3

        evidence(alarm, True)
        query(burglary)

    assert prob(bayes1) == pytest.approx(0.98965517, abs=1e-5)

def test_bayes_net_2():
    
    @Parser(language="plp")
    def bayes2():
        burglary: 0.7
        earthquake: 0.2
        p_alarm1: 0.9
        p_alarm2: 0.8
        p_alarm3: 0.1

        alarm :- burglary & earthquake & p_alarm1
        alarm :- burglary & ~earthquake & p_alarm2
        alarm :- ~burglary & earthquake & p_alarm3

        evidence(alarm, True)
        query(earthquake)

    assert prob(bayes2) == pytest.approx(0.22758621, abs=1e-5)

def test_bayes_net_3():
    
    @Parser(language="plp")
    def bayes2():
        burglary: 0.7
        earthquake: 0.2

        alarm[0.9] :- burglary & earthquake
        alarm[0.8] :- burglary & ~earthquake
        alarm[0.1] :- ~burglary & earthquake

        evidence(alarm, True)
        query(earthquake)

    assert prob(bayes2) == pytest.approx(0.22758621, abs=1e-5)

def test_ad(): 
    @Parser(language="plp")
    def ad_1():
        a[0.5] | c[0.05]
        f:0.4
        
        b :- a 
        b :- c
        d :- b & f

        evidence(a, True)
        query(b) 

    assert prob(ad_1) == pytest.approx(1.0, abs=1e-5)

def test_ad_2(): 
    @Parser(language="plp")
    def ad_2():
        a[0.5] | c[0.05] 
        f:0.4
        
        b :- a 
        b :- c
        d :- b & f

        evidence(a, False)
        query(b) 

    assert prob(ad_2) == pytest.approx(0.1, abs=1e-5)

def test_first_order_1():
    @Parser(language="plp")
    def fo():
        person[john] : 0.5; person[mary] : 0.7

        burglary: 0.7 
        earthquake: 0.2 

        alarm[0.9] :- burglary & earthquake 
        alarm[0.8] :- burglary & ~earthquake
        alarm[0.1] :- ~burglary & earthquake

        calls[X, 0.8] :- alarm & person[X]
        calls[X, 0.1] :- ~alarm & person[X]

        query(calls[john])    

    assert prob(fo) == pytest.approx(0.25299999, abs=1e-5)

def test_first_order_2():
    @Parser(language="plp")
    def fo():
        person[john] : 1.0; person[mary] : 1.0

        burglary: 0.7; earthquake: 0.2 

        alarm[0.9] :- burglary & earthquake 
        alarm[0.8] :- burglary & ~earthquake
        alarm[0.1] :- ~burglary & earthquake

        calls[X, 0.8] :- alarm & person[X]
        calls[X, 0.1] :- ~alarm & person[X]

        query(calls[john])    

    assert prob(fo) == pytest.approx(0.506, abs=1e-5)

def test_graph_1(): 
    # https://dtai.cs.kuleuven.be/problog/tutorial/basic/04_pgraph.html
    @Parser(language="plp")
    def graph():
        edge[n1,n2]: 0.6
        edge[n1,n3]: 0.1 
        edge[n2,n5]: 0.4
        edge[n2,n6]: 0.3
        edge[n3,n4]: 0.3 
        edge[n4,n5]: 0.8
        edge[n5,n6]: 0.2 

        path[X,Y] :- edge[X,Y]
        path[X,Y] :- edge[X,Z] & path[Z,Y]

        query(path[n1,n6])   

    assert prob(graph) == pytest.approx(0.2167296, abs=1e-5)

def test_graph_2(): 
    # https://dtai.cs.kuleuven.be/problog/tutorial/basic/04_pgraph.html
    @Parser(language="plp")
    def graph():
        edge[n1,n2]: 0.6
        edge[n1,n3]: 0.1 
        edge[n2,n5]: 0.4
        edge[n2,n6]: 0.3
        edge[n3,n4]: 0.3 
        edge[n4,n5]: 0.8
        edge[n5,n6]: 0.2 

        path[X,Y] :- edge[X,Y]
        path[X,Y] :- edge[X,Z] & path[Z,Y]

        query(path[n1,n5])   

    assert prob(graph) == pytest.approx(0.25824, abs=1e-5)

# ---------------------------------------------------------------------------
# Closed-world negation: a negated atom that cannot be derived is true.
# Previously a rule body was dropped whenever it mentioned an undefined atom,
# regardless of polarity, and the first-order grounder took variable domains
# from negated literals, so e.g. `safe[x]` below got probability 0.
# ---------------------------------------------------------------------------

def probs(program) -> list[float]:
    out = program.inference()
    out = out if isinstance(out, list) else [out]
    return [o.inference.item() for o in out]


def test_negated_atom_undefined():
    # ProbLog: 0.4::a. p :- a, \+q.  query(p).  % 0.4  (q has no clauses)
    @Parser(language="plp")
    def prog():
        a: 0.4
        p :- a & ~q
        query(p)

    assert prob(prog) == pytest.approx(0.4, abs=1e-5)


def test_disjunct_undefined():
    @Parser(language="plp")
    def prog():
        a: 0.4
        p :- a | q
        query(p)

    assert prob(prog) == pytest.approx(0.4, abs=1e-5)


def test_negation_of_undefined_is_certain():
    # p always holds; r :- \+p never does; s holds because its second disjunct does
    @Parser(language="plp")
    def prog():
        a: 0.3
        p :- ~q
        r :- ~p
        s :- a | ~q
        query(p)
        query(r)
        query(s)

    assert probs(prog) == pytest.approx([1.0, 0.0, 1.0], abs=1e-5)


def test_negation_of_certain_atom_with_evidence():
    @Parser(language="plp")
    def prog():
        a: 0.3
        b: 0.6
        p :- ~q
        r :- p & a
        r :- b
        evidence(p, True)
        query(r)

    assert prob(prog) == pytest.approx(1 - 0.7 * 0.4, abs=1e-5)


def test_first_order_negated_atom_not_derivable():
    # hit[x] has no derivation, so safe[x] is certain; hit[y] holds w.p. 0.5
    @Parser(language="plp")
    def prog():
        n[x]: 1.0
        n[y]: 1.0
        e[x, y]: 0.5
        hit[B] :- e[C, B]
        safe[A] :- n[A] & ~hit[A]
        query(safe[x])
        query(safe[y])

    assert probs(prog) == pytest.approx([1.0, 0.5], abs=1e-5)


def test_first_order_negated_atom_no_base_facts():
    # the body predicate of hit has no facts at all
    @Parser(language="plp")
    def prog():
        n[x]: 1.0
        e[y, z]: 0.0
        hit[B] :- f[C, B]
        safe[A] :- n[A] & ~hit[A]
        query(safe[x])

    assert prob(prog) == pytest.approx(1.0, abs=1e-5)


def test_first_order_double_negation():
    @Parser(language="plp")
    def prog():
        n[x]: 1.0
        n[y]: 1.0
        e[x, y]: 0.5
        hit[B] :- e[C, B]
        safe[A] :- n[A] & ~hit[A]
        unsafe[A] :- n[A] & ~safe[A]
        query(unsafe[x])
        query(unsafe[y])

    assert probs(prog) == pytest.approx([0.0, 0.5], abs=1e-5)


def _structural_sufficiency(weights):
    """Pr(every attacker of a is itself attacked), for independent attack edges
    `weights[(b, a)]`, as a plp program and in closed form."""
    args = sorted({x for edge in weights for x in edge})
    lines = [f"arg[{a}]: 1.0" for a in args]
    lines += [f"att[{b}, {a}]: {w}" for (b, a), w in weights.items()]
    lines += [
        "defended[B] :- att[C, B]",
        "unanswered[A] :- att[B, A] & ~defended[B]",
        "sufficient[A] :- arg[A] & ~unanswered[A]",
    ]
    lines += [f"query(sufficient[{a}])" for a in args]
    src = "def ss():\n" + "\n".join("    " + l for l in lines)

    expected = []
    for a in args:
        p = 1.0
        for (b, target), w in weights.items():
            if target == a:
                unattacked = 1.0
                for (c, t), v in weights.items():
                    if t == b:
                        unattacked *= 1.0 - v
                p *= 1.0 - w * unattacked
        expected.append(p)
    return Parser(language="plp").parse(src), expected


@pytest.mark.parametrize("weights", [
    # Appendix D of arXiv:2605.19141: a3 attacks a1, a4 attacks a3, a2 attacks a4
    {("a3", "a1"): 1.0, ("a4", "a3"): 1.0, ("a2", "a4"): 0.3},
    # a mutual attack plus an unattacked attacker
    {("a1", "a2"): 0.9, ("a2", "a1"): 0.9, ("a3", "a1"): 0.5},
    # a chain, where the head of the chain is never attacked
    {("a1", "a2"): 0.6, ("a2", "a3"): 0.7, ("a3", "a4"): 0.8},
])
def test_structural_sufficiency_closed_form(weights):
    program, expected = _structural_sufficiency(weights)
    assert probs(program) == pytest.approx(expected, abs=1e-5)


# ---------------------------------------------------------------------------
# Programs without rules, repeated facts, and queries against evidence
# (found by the ProbLog compatibility suite, tests/test_problog_suite.py)
# ---------------------------------------------------------------------------

def test_facts_only_program():
    """A program with no rules has no formulas; it used to crash with IndexError."""
    @Parser(language="plp")
    def prog():
        a: 0.3
        b: 0.5
        query(a)
        query(b)

    assert probs(prog) == pytest.approx([0.3, 0.5], abs=1e-6)


def test_facts_only_program_with_evidence():
    @Parser(language="plp")
    def prog():
        a: 0.3
        b: 0.5
        evidence(a, True)
        query(b)

    assert probs(prog) == pytest.approx([0.5], abs=1e-6)


def test_repeated_fact_is_noisy_or():
    """ProbLog 00_trivial_duplicate.pl: two facts for p(1) are independent causes."""
    @Parser(language="plp")
    def prog():
        p[n1]: 0.3
        p[n2]: 0.2
        p[n1]: 0.6
        query(p[n1])
        query(p[n2])

    assert probs(prog) == pytest.approx([1 - 0.7 * 0.4, 0.2], abs=1e-6)


def test_fact_and_first_order_rule_same_atom():
    """ProbLog tc_1.pl: stressed(1) is both a fact and derived by a rule."""
    @Parser(language="plp")
    def prog():
        stressed[n1]: 0.2
        stressed[X, 0.2] :- person[X]
        person[n1]: 1.0
        person[n2]: 1.0
        query(stressed[n1])
        query(stressed[n2])

    assert probs(prog) == pytest.approx([0.36, 0.2], abs=1e-6)


def test_fact_and_rule_same_atom_with_evidence():
    """ProbLog tc_2.pl."""
    @Parser(language="plp")
    def prog():
        r[0.2] :- a
        h[0.2] :- r
        a: 0.2
        r: 0.2
        evidence(h, True)
        query(a)

    assert probs(prog) == pytest.approx([0.3103448275862069], abs=1e-6)


def test_certain_and_probabilistic_fact():
    """`b.` and `0.3::b.` together make b certain."""
    @Parser(language="plp")
    def prog():
        b: 0.3
        b: 1.0
        c :- b
        query(c)

    assert probs(prog) == pytest.approx([1.0], abs=1e-6)


@pytest.mark.parametrize("truth, expected", [(False, 0.0), (True, 1.0)])
def test_query_against_evidence_on_fact(truth, expected):
    """Querying an atom observed false gives 0 (it used to give 1)."""
    prog = Parser(language="plp").parse(
        f"def prog():\n    b: 0.2\n    evidence(b, {truth})\n    query(b)\n"
    )
    assert probs(prog) == pytest.approx([expected], abs=1e-6)


def test_query_against_evidence_on_rule_head():
    """tddlog regress/facts_evidence.pl: k is observed false and queried."""
    @Parser(language="plp")
    def prog():
        a: 0.3
        a: 0.4
        b: 0.5
        k: 0.2
        k: 0.5
        c :- a & b
        c :- ~a
        c :- k
        evidence(c, True)
        evidence(k, False)
        query(a)
        query(b)
        query(k)

    assert probs(prog) == pytest.approx([0.29 / 0.71, 0.5 / 0.71, 0.0], abs=1e-6)


# ---------------------------------------------------------------------------
# Positive cycles: least-model semantics (BUG-2)
# ---------------------------------------------------------------------------

def test_cycle_does_not_support_itself():
    """p and q only support each other when c is false; the least model makes both false
    there. The completion p <-> q, q <-> (p | c) also allows p = q = true (0.667)."""
    @Parser(language="plp")
    def prog():
        c: 0.5
        p :- q
        q :- p
        q :- c
        query(p)
        query(q)

    assert probs(prog) == pytest.approx([0.5, 0.5], abs=1e-6)


def test_cycle_with_evidence():
    """Two causes feeding a 3-cycle: a, b, d hold iff either cause does."""
    @Parser(language="plp")
    def prog():
        c1: 0.3
        c2: 0.4
        a :- b
        b :- d
        d :- a
        a :- c1
        d :- c2
        evidence(b, True)
        query(c1)

    assert probs(prog) == pytest.approx([0.3 / (1 - 0.7 * 0.6)], abs=1e-6)


def test_cyclic_graph_reachability():
    """path over the 2-cycle n1 <-> n2: path(n1, n1) needs both edges."""
    @Parser(language="plp")
    def prog():
        e[n1, n2]: 0.6
        e[n2, n1]: 0.5
        path[X, Y] :- e[X, Y]
        path[X, Y] :- e[X, Z] & path[Z, Y]
        query(path[n1, n1])
        query(path[n1, n2])

    assert probs(prog) == pytest.approx([0.3, 0.6], abs=1e-6)


def test_deterministic_closure_is_certain():
    """A closure over certain facts folds to constants."""
    @Parser(language="plp")
    def prog():
        e[n1, n2]: 1.0
        e[n2, n3]: 1.0
        e[n3, n1]: 1.0
        w: 0.4
        eq[X, Y] :- e[X, Y]
        eq[X, Z] :- eq[X, Y] & eq[Y, Z]
        q :- eq[n3, n2] & w
        query(q)

    assert probs(prog) == pytest.approx([0.4], abs=1e-6)


# ---------------------------------------------------------------------------
# Relational heads: ground and first-order rule heads, ADs, shared AD atoms
# ---------------------------------------------------------------------------

def test_weighted_ground_head_with_constant():
    """`h[a, 0.3]` is h(a) with weight 0.3 (it used to become an invalid name h__a__0.3)."""
    @Parser(language="plp")
    def prog():
        b: 0.5
        h[a, 0.3] :- b
        query(h[a])

    assert probs(prog) == pytest.approx([0.15], abs=1e-6)


def test_ground_rule_head_feeds_first_order_rule():
    """p(n1) is only derived by a ground rule; q(X) :- p(X) must still see it."""
    @Parser(language="plp")
    def prog():
        b: 0.5
        p[n1] :- b
        q[X] :- p[X]
        query(q[n1])

    assert probs(prog) == pytest.approx([0.5], abs=1e-6)


def test_ground_head_with_existential_body():
    """`p[n1] :- e[X]`: one ground clause per X, combined by noisy-or."""
    @Parser(language="plp")
    def prog():
        e[a]: 0.5
        e[b]: 0.5
        p[n1, 0.4] :- e[X]
        query(p[n1])

    # each clause instance fires with 0.5 * 0.4 independently
    assert probs(prog) == pytest.approx([1 - 0.8 ** 2], abs=1e-6)


def test_first_order_inhibitor():
    """`d[X, False] :- c[X]` inhibits d(X) (it used to be ignored)."""
    @Parser(language="plp")
    def prog():
        c[n1]: 0.5
        b[n1]: 1.0
        d[X, 0.5] :- b[X]
        d[X, False] :- c[X]
        query(d[n1])

    assert probs(prog) == pytest.approx([0.25], abs=1e-6)


def test_relational_annotated_disjunction():
    """ProbLog `0.3::p(1); 0.4::p(2).` with p used by other rules."""
    @Parser(language="plp")
    def prog():
        p[n1, 0.3] | p[n2, 0.4]
        a :- p[n1]
        q[X] :- p[X]
        none :- ~p[n1] & ~p[n2]
        query(a)
        query(none)
        query(q[n2])

    assert probs(prog) == pytest.approx([0.3, 0.3, 0.4], abs=1e-6)


def test_ad_atom_also_rule_head():
    @Parser(language="plp")
    def prog():
        x[0.3] | y[0.7]
        c: 0.5
        x :- c
        query(x)
        query(y)

    # x: AD choice or c, independently; y is only the AD choice
    assert probs(prog) == pytest.approx([1 - 0.7 * 0.5, 0.7], abs=1e-6)


def test_ad_atom_also_fact():
    @Parser(language="plp")
    def prog():
        x[0.3] | y[0.7]
        x: 0.5
        query(x)

    assert probs(prog) == pytest.approx([0.65], abs=1e-6)


def test_atom_in_two_ads():
    @Parser(language="plp")
    def prog():
        x[0.3] | y[0.7]
        x[0.5] | z[0.5]
        query(x)
        query(y)
        query(z)

    assert probs(prog) == pytest.approx([0.65, 0.7, 0.5], abs=1e-6)


def test_relational_ad_atom_with_fact_and_rule():
    @Parser(language="plp")
    def prog():
        p[n1, 0.3] | p[n2, 0.4]
        p[n1]: 0.5
        c: 0.2
        p[n2] :- c
        query(p[n1])
        query(p[n2])

    assert probs(prog) == pytest.approx([1 - 0.7 * 0.5, 1 - 0.6 * 0.8], abs=1e-6)


def test_first_order_annotated_disjunction_without_body_rejected():
    with pytest.raises(ValueError, match="without a body"):
        Parser(language="plp").parse(
            "def prog():\n    n[a]: 1.0\n    p[X, 0.3] | q[X, 0.7]\n    query(p[a])\n"
        ).inference()


# ---------------------------------------------------------------------------
# Inequality and equality between terms
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rule", [
    "two :- p[X] & p[Y] & (X != Y)",   # plain-name head (used to give 0)
    "two :- p[X] & p[Y] & X != Y",     # unparenthesised: Python reads (... & X) != Y
])
def test_inequality_plain_name_head(rule):
    prog = Parser(language="plp").parse(
        f"def prog():\n    p[n1]: 0.5\n    p[n2]: 0.5\n    {rule}\n    query(two)\n"
    )
    assert probs(prog) == pytest.approx([0.25], abs=1e-6)


def test_inequality_first_order_head():
    @Parser(language="plp")
    def prog():
        p[n1]: 0.5
        p[n2]: 0.5
        q[X] :- p[X] & p[Y] & (X != Y)
        query(q[n1])

    assert probs(prog) == pytest.approx([0.25], abs=1e-6)


def test_inequality_under_negation():
    """`~(X != n1)` holds only for X = n1 (it used to be dropped)."""
    @Parser(language="plp")
    def prog():
        p[n1]: 0.5
        p[n2]: 0.5
        q[X] :- p[X] & ~(X != n1)
        query(q[n1])
        query(q[n2])

    assert probs(prog) == pytest.approx([0.5, 0.0], abs=1e-6)


def test_inequality_in_disjunction():
    @Parser(language="plp")
    def prog():
        p[n1]: 0.5
        p[n2]: 0.5
        c: 0.2
        q[X] :- p[X] & ((X != n1) | c)
        query(q[n1])
        query(q[n2])

    assert probs(prog) == pytest.approx([0.1, 0.5], abs=1e-6)


def test_equality():
    @Parser(language="plp")
    def prog():
        p[n1]: 0.5
        p[n2]: 0.5
        q[X] :- p[X] & (X == n1)
        query(q[n1])
        query(q[n2])

    assert probs(prog) == pytest.approx([0.5, 0.0], abs=1e-6)


def test_ground_comparison_in_propositional_rule():
    @Parser(language="plp")
    def prog():
        p: 0.5
        q :- p & (a != b)
        r :- p & (a == b)
        query(q)
        query(r)

    assert probs(prog) == pytest.approx([0.5, 0.0], abs=1e-6)


def test_unbound_inequality_rejected():
    with pytest.raises(ValueError, match="no positive atom"):
        Parser(language="plp").parse(
            "def prog():\n    p[n1]: 0.5\n    q :- p[n1] & (X != n1)\n    query(q)\n"
        ).inference()


# ---------------------------------------------------------------------------
# Variables local to a negation: `~s[X]` with X bound nowhere else means
# "no X has s(X)" (Prolog / ProbLog). Expected values are ProbLog 2.2.6's.
# ---------------------------------------------------------------------------

def _plp(lines):
    return probs(Parser(language="plp").parse(
        "def prog():\n" + "\n".join("    " + l for l in lines) + "\n"))


@pytest.mark.parametrize("negation", ["~s[X]", "~s[_]"])
def test_local_variable_under_negation(negation):
    """Used to mean "some X lacks s(X)" (0.75)."""
    got = _plp(["e[n1]: 1.0", "s[n2]: 0.5", "s[n3]: 0.5",
                f"p :- e[n1] & {negation}", "query(p)"])
    assert got == pytest.approx([0.25], abs=1e-6)


def test_local_variable_first_order_head():
    got = _plp(["e[n1]: 1.0", "s[n2]: 0.5", "s[n3]: 0.5",
                "h[X] :- e[X] & ~s[Y]", "query(h[n1])"])
    assert got == pytest.approx([0.25], abs=1e-6)


def test_local_variable_next_to_head_variable():
    """In `~r[X, _]`, X is bound by the head and `_` is local to the negation."""
    got = _plp(["e[n1]: 1.0", "e[n2]: 1.0", "r[n1, a]: 0.5", "r[n1, b]: 0.5",
                "h[X] :- e[X] & ~r[X, _]", "query(h[n1])", "query(h[n2])"])
    assert got == pytest.approx([0.25, 1.0], abs=1e-6)


def test_head_variable_only_under_negation():
    """X ranges over all constants, not only those of s (h(n1) used to be 0)."""
    got = _plp(["e[n1]: 1.0", "e[n2]: 1.0", "s[n2]: 0.5",
                "h[X] :- ~s[X]", "query(h[n1])", "query(h[n2])"])
    assert got == pytest.approx([1.0, 0.5], abs=1e-6)


def test_variable_bound_outside_negation_is_not_local():
    got = _plp(["e[n2]: 1.0", "e[n3]: 1.0", "s[n2]: 0.5", "s[n3]: 0.5",
                "p :- e[X] & ~s[X]", "query(p)"])
    assert got == pytest.approx([0.75], abs=1e-6)


def test_nested_negation_local_variables():
    """`\\+ (a(Y), \\+ b(Y, _))`: Y is local to the outer negation, `_` to the inner."""
    got = _plp(["e[n1]: 1.0", "a[c1]: 0.5", "a[c2]: 0.5",
                "b[c1, d1]: 0.5", "b[c1, d2]: 0.5", "b[c2, d1]: 0.5",
                "p :- e[n1] & ~(a[Y] & ~b[Y, _])", "query(p)"])
    assert got == pytest.approx([0.65625], abs=1e-6)


def test_negation_with_local_variable_and_comparison():
    """p(X) holds if a(X) and every other a(Y) has s(Y)."""
    got = _plp(["a[c1]: 0.5", "a[c2]: 0.5", "s[c1]: 0.4",
                "p[X] :- a[X] & ~(a[Y] & (Y != X) & ~s[Y])",
                "query(p[c1])", "query(p[c2])"])
    assert got == pytest.approx([0.25, 0.35], abs=1e-6)


# ---------------------------------------------------------------------------
# Probabilities must lie in [0, 1]
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lines", [
    ["a: 1.5", "query(a)"],
    ["a: -0.2", "query(a)"],
    ["b: 1.0", "a[1.5] :- b", "query(a)"],
    ["b: 1.0", "a[1.5, False] :- b", "query(a)"],
    ["b[n1]: 1.0", "a[X, 1.5] :- b[X]", "query(a[n1])"],
    ["a[1.5] | b[0.1]", "query(a)"],
])
def test_probability_out_of_range_rejected(lines):
    with pytest.raises(ValueError, match=r"must be a number in \[0, 1\]"):
        _plp(lines)


# ---------------------------------------------------------------------------
# Annotated disjunctions with a body: `h1[..., w1] | h2[..., w2] <= body`
# (ProbLog `w1::h1; w2::h2 :- body`). Expected values are ProbLog 2.2.6's.
# ---------------------------------------------------------------------------

def test_first_order_ad_choice_per_grounding():
    """Each X makes its own choice: a(n1) and a(n2) are independent."""
    got = _plp(["c[n1]: 1.0", "c[n2]: 1.0", "a[X, 0.3] | b[X, 0.7] <= c[X]",
                "x :- a[n1] & a[n2]", "query(a[n1])", "query(x)"])
    assert got == pytest.approx([0.3, 0.09], abs=1e-6)


def test_first_order_ad_body_only_variable():
    """As in ProbLog, each ground instance of the clause (over Y too) chooses independently."""
    got = _plp(["c[n1, n1]: 1.0", "c[n1, n2]: 1.0", "a[X, 0.5] | b[X, 0.5] <= c[X, Y]",
                "query(a[n1])", "query(b[n1])"])
    assert got == pytest.approx([0.75, 0.75], abs=1e-6)


def test_first_order_ad_heads_exclusive():
    got = _plp(["c[n1]: 1.0", "a[X, 0.3] | b[X, 0.7] <= c[X]",
                "both :- a[n1] & b[n1]", "query(both)"])
    assert got == pytest.approx([0.0], abs=1e-6)


def test_first_order_ad_probabilistic_body():
    got = _plp(["c[n1]: 0.6", "a[X, 0.3] | b[X, 0.5] <= c[X]", "query(a[n1])", "query(b[n1])"])
    assert got == pytest.approx([0.18, 0.3], abs=1e-6)


def test_first_order_ad_with_other_cause():
    got = _plp(["c[n1]: 1.0", "a[X, 0.3] | b[X, 0.7] <= c[X]", "a[n1]: 0.5", "query(a[n1])"])
    assert got == pytest.approx([0.65], abs=1e-6)


def test_first_order_ad_with_evidence():
    got = _plp(["c[n1]: 0.5", "a[X, 0.3] | b[X, 0.6] <= c[X]", "evidence(b[n1], False)",
                "query(a[n1])", "query(c[n1])"])
    assert got == pytest.approx([0.15 / 0.7, 0.2 / 0.7], abs=1e-6)


def test_chained_first_order_ads():
    got = _plp(["s[n1]: 1.0", "t[X, 0.4] | u[X, 0.6] <= s[X]", "v[X, 0.5] | w[X, 0.5] <= t[X]",
                "query(v[n1])"])
    assert got == pytest.approx([0.2], abs=1e-6)


def test_propositional_ad_with_body():
    got = _plp(["c: 0.6", "x[0.3] | y[0.5] <= c", "query(x)", "query(y)"])
    assert got == pytest.approx([0.18, 0.3], abs=1e-6)


def test_first_order_ad_with_negation_in_body():
    got = _plp(["c[n1]: 1.0", "c[n2]: 1.0", "d[n2]: 0.5",
                "a[X, 0.4] | b[X, 0.6] <= c[X] & ~d[X]", "query(a[n1])", "query(a[n2])"])
    assert got == pytest.approx([0.4, 0.2], abs=1e-6)


def test_ad_head_without_probability_rejected():
    with pytest.raises(ValueError, match="needs a probability"):
        _plp(["c[n1]: 1.0", "a[X] | b[X, 0.7] <= c[X]", "query(a[n1])"])


def test_weighted_propositional_head_with_relational_body():
    """`a[0.5] :- p[n1]`: the body used to stay ungrounded (read as false)."""
    got = _plp(["p[n1]: 0.6", "p[n2]: 0.5", "a[0.5] :- p[n1]", "b[0.5] :- p[X]",
                "c[False] :- p[n2]", "c :- p[n1]", "query(a)", "query(b)", "query(c)"])
    # b: one clause instance per X, each 0.5 -> noisy-or over p(n1), p(n2)
    assert got == pytest.approx([0.3, 1 - (1 - 0.3) * (1 - 0.25), 0.6 * 0.5], abs=1e-6)


# ---------------------------------------------------------------------------
# Found by differential testing against ProbLog (tests/problog_fuzz.py)
# ---------------------------------------------------------------------------

def test_atom_with_only_inhibitors_is_false():
    """`d[0.4, False] :- b` with no rule for d: d is false (it used to raise KeyError)."""
    got = _plp(["b: 0.5", "c: 0.5", "d[0.4, False] :- b", "e :- c & ~d", "query(d)", "query(e)"])
    assert got == pytest.approx([0.0, 0.5], abs=1e-6)


def test_first_order_atom_with_only_inhibitors_is_false():
    got = _plp(["b[n1]: 0.5", "d[X, 0.4, False] :- b[X]", "e[X] :- b[X] & ~d[X]",
                "query(e[n1])"])
    assert got == pytest.approx([0.5], abs=1e-6)


def test_false_evidence_on_underivable_atom_is_ignored():
    """Evidence that an atom nothing derives is false holds trivially (it used to raise
    'Unknown circuit variable')."""
    got = _plp(["b[n1]: 0.5", "d[X] :- b[X] & c[X]", "evidence(d[n1], False)",
                "evidence(zzz, False)", "query(b[n1])"])
    assert got == pytest.approx([0.5], abs=1e-6)


def test_true_evidence_on_underivable_atom_rejected():
    with pytest.raises(ValueError, match="no fact or rule can derive it"):
        _plp(["b[n1]: 0.5", "d[X] :- b[X] & c[X]", "evidence(d[n1], True)", "query(b[n1])"])


# ---------------------------------------------------------------------------
# Disjunctive bodies: a variable's values are the union over the disjuncts
# (they used to be intersected across all atoms). Expected values are ProbLog's.
# ---------------------------------------------------------------------------

def test_disjunctive_body_first_order_head():
    got = _plp(["a[c1]: 0.3", "b[c1]: 0.4", "b[c2]: 0.5", "h[X] :- a[X] | b[X]",
                "query(h[c1])", "query(h[c2])"])
    assert got == pytest.approx([0.58, 0.5], abs=1e-6)


def test_disjunct_without_the_variable_leaves_it_unconstrained():
    """In `a[X] & (b[X] | ~c[X, Y])` the negated disjunct holds for any X."""
    got = _plp(["a[c1]: 0.3", "a[c2]: 0.5", "b[c1]: 0.4", "c[c2, d1]: 0.6",
                "h[X] :- a[X] & (b[X] | ~c[X, Y])", "query(h[c1])", "query(h[c2])"])
    assert got == pytest.approx([0.3, 0.2], abs=1e-6)


def test_recursion_through_disjunction():
    got = _plp(["e[c1, c2]: 0.5", "e[c2, c1]: 0.5", "s[c1]: 0.5",
                "r[X] :- s[X] | (e[Y, X] & r[Y])", "query(r[c1])", "query(r[c2])"])
    assert got == pytest.approx([0.5, 0.25], abs=1e-6)


def test_nested_disjunction():
    got = _plp(["a[c1]: 0.5", "b[c2]: 0.4", "c[c3]: 0.3", "d[c3]: 0.9",
                "h[X] :- a[X] | (b[X] | (c[X] & d[X]))",
                "query(h[c1])", "query(h[c2])", "query(h[c3])"])
    assert got == pytest.approx([0.5, 0.4, 0.27], abs=1e-6)
