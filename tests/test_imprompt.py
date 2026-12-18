"""Tests of Imprompt (Wu, Yang and Murali, arXiv:2607.22683) as a symprog language, with a
scripted LM."""
import math

import pytest

from symprog import Parser
from symprog.lang.languages.imprompt import (
    AnyStr, Bool, Dyn, ImpromptRuntimeError, ImpromptSyntaxError, ImpromptTypeError, MockLM,
    Regex, Str, Ty, concat, finite_strings, show_ir, star, union,
)

# ---------------------------------------------------------------------------
# The Fair-Use program of Fig. 3
# ---------------------------------------------------------------------------

FAIR_USE = '''
def prog(INPUT):
    _ = reason("Assess if the use of given material constitutes Fair Use.")
    x = "{INPUT}"
    b = reason("Determine if {x} is highly transformative.") @ Bool
    if b:
        imp = reason("Access the commercial impact of {x}.")
        neg = reason("Determine if {imp} on the original copyright holder is negligible.") @ Bool
        if neg:
            say("Likely Fair Use.")
        else:
            say("Borderline Case.")
    else:
        pur = reason("Determine if the purpose of {x} is clearly parody or critique.") @ Bool
        if not pur:
            res = get(Dyn, "Unlikely Fair Use, because {res}.")
            say(res)
'''


def fair_use_lm(**overrides):
    rules = {
        r"highly transformative": {"true": 0.7, "false": 0.3},
        r"commercial impact of": "It sells few copies.",
        r"negligible": {"true": 0.8, "false": 0.2},
        r"parody or critique": {"true": 0.4, "false": 0.6},
        r"Unlikely Fair Use, because \{res\}": "it copies the work verbatim",
    }
    rules.update(overrides)
    return MockLM(rules)


def fair_use(lm=None, **kwargs):
    return Parser(language="imprompt", lm=lm or fair_use_lm(), inputs={"INPUT": "a parody song"}, **kwargs).parse(FAIR_USE)


def test_concrete_syntax():
    source = fair_use().language.source()
    assert source.splitlines()[2] == 'let b = reason "Determine if {x} is highly transformative." as Bool'
    assert "if !pur {" in source
    assert 'get res: Dyn from "Unlikely Fair Use, because {res}."' in source


def test_stepwise_run():
    prog = fair_use()
    result = prog.execute()
    assert result.output == "Likely Fair Use."
    assert result.lm_calls == 4  ## _, b, imp, neg
    ## π holds the posted prompts (not the answers), in order
    assert result.history == [
        "Assess if the use of given material constitutes Fair Use.",
        "Determine if a parody song is highly transformative.",
        "Access the commercial impact of a parody song.",
        "Determine if It sells few copies. on the original copyright holder is negligible.",
    ]
    assert result.env["imp"] == "It sells few copies."


def test_stepwise_other_branch():
    prog = fair_use(fair_use_lm(**{r"highly transformative": "false", r"parody or critique": "false"}))
    assert prog.execute().output == "it copies the work verbatim"
    prog = fair_use(fair_use_lm(**{r"highly transformative": "false", r"parody or critique": "true"}))
    assert prog.execute().output == ""


def test_execute_with_arguments():
    lm = MockLM({r"transformative": lambda p, c: "true" if "song" in p.split("\n\n")[-1] else "false",
                 r"negligible": "true", r"parody": "true"})
    prog = fair_use(lm)
    assert prog.execute("a song").output == "Likely Fair Use."
    assert prog.execute(INPUT="a copy").output == ""


def test_ir():
    ir = show_ir(fair_use().language.ir()).splitlines()
    ## reason e as τ is ⟦e⟧; post; cgen τ
    k = ir.index("cgen Bool")
    assert ir[k - 1] == "post" and "gen" not in ir[k - 2]
    assert ir[:4] == ['push "Assess if the use of given material constitutes Fair Use."', "post", "gen", "pop _"]


# ---------------------------------------------------------------------------
# Types (Figs. 6, 7, 8)
# ---------------------------------------------------------------------------

def test_missing_cast_is_a_type_error():
    with pytest.raises(ImpromptTypeError, match="b is not boolean"):
        Parser(language="imprompt").parse('''
def prog(INPUT):
    x = "{INPUT}"
    b = reason("Determine if {x} is highly transformative.")
    if b:
        say("yes")
''')


@pytest.mark.parametrize("body, message", [
    ('say("{y}")', "not bound"),
    ('t = get(Dyn, "no hole {x}")', "must contain the hole"),
    ('x = reason("q") @ Bool\n    x = "a"', "has type Bool"),
    ('while "x":\n        pass', "not boolean"),
])
def test_type_errors(body, message):
    with pytest.raises(ImpromptTypeError, match=message):
        Parser(language="imprompt").parse(f"def prog(x):\n    {body}\n")


def test_syntax_errors():
    with pytest.raises(ImpromptSyntaxError, match="say"):
        Parser(language="imprompt").parse("def prog():\n    return 1\n")
    with pytest.raises(ImpromptSyntaxError, match="unknown type"):
        Parser(language="imprompt").parse('def prog():\n    x = reason("q") @ Tag\n')


def test_scoping_after_if():
    ## variables bound in both branches stay in scope
    prog = Parser(language="imprompt", lm=MockLM({"q": "true"})).parse('''
def prog():
    b = reason("q") @ Bool
    if b:
        y = "yes"
    else:
        y = "no"
    say(y)
''')
    assert prog.execute().output == "yes"
    with pytest.raises(ImpromptTypeError, match="not bound"):
        Parser(language="imprompt").parse('def prog():\n    if True:\n        y = "a"\n    say("{y}")\n')


def test_surface_variants():
    """get + infer (as in Imprompt-Py), f-strings, ip.* prefixes, cast(), lit()."""
    lm = MockLM({r"The tag of \w+ is \{t\}": "NN", "q": "false"})
    prog = Parser(language="imprompt", lm=lm, inputs={"wd": "fox"}).parse('''
def prog(wd):
    Tag = Ty("a tag", r"^(NN|VB)$")
    t = get(Tag())
    infer(f"The tag of {wd} is {t}.")
    b = ip.reason("q") @ ip.Bool
    c = cast(reason("q"), Bool)
    if not b and not c:
        say(t)
        say(lit("{literal}"))
''')
    assert prog.execute().output == "NN{literal}"
    assert prog.language.program.types["Tag"].pattern == "^(NN|VB)$"


def test_while():
    answers = iter(["false", "false", "true"])
    lm = MockLM({"Done": lambda p, c: next(answers), "Pick": "7"})
    prog = Parser(language="imprompt", lm=lm).parse('''
def prog():
    Digit = Ty("a digit", r"[0-9]")
    done = False
    while not done:
        d = reason("Pick a digit") @ Digit
        say("<{d}>")
        done = reason("Done?") @ Bool
    say("end")
''')
    result = prog.execute()
    assert result.output == "<7><7><7>end"
    assert prog.language.constraint().matches(result.output)


# ---------------------------------------------------------------------------
# Baseline compilation (Section 4)
# ---------------------------------------------------------------------------

def test_baseline_prompt():
    prompt = fair_use().language.prompt(preamble="")
    assert prompt.startswith('<set var="_"><reason>Assess if')
    assert '<set var="x">a parody song</set>' in prompt  ## σ substituted
    assert '<convert format="a boolean value"><reason>Determine if <var name="x"/>' in prompt
    assert "<condition><var name=\"pur\"/> is false</condition>" in prompt
    assert '<generate var="res" format="a value"><source>Unlikely Fair Use, because <var name="res"/>.</source></generate>' in prompt


def test_constraints():
    ## Fig. 14: the tightest constraint of `say y` is the string itself
    prog = Parser(language="imprompt").parse('def prog():\n    x = "Hello"\n    y = "{x} world!"\n    say(y)\n')
    assert prog.language.constraint() == Str("Hello world!")
    ## the Fair-Use program says a Dyn, so C[P] = Σ*
    assert fair_use().language.constraint() == AnyStr()
    ## with a typed explanation, the constraint is informative
    prog = Parser(language="imprompt", inputs={"x": "q"}).parse('''
def prog(x):
    b = reason("{x}") @ Bool
    if b:
        say("Yes: {x}")
    else:
        n = reason("How many?") @ Ty("a number", r"[0-9]+")
        say(n)
''')
    phi = prog.language.constraint()
    assert phi.matches("Yes: q") and phi.matches("42") and not phi.matches("Yes: r") and not phi.matches("")
    ## branches that bind different literals are joined
    prog = Parser(language="imprompt").parse('''
def prog():
    b = reason("q") @ Bool
    if b:
        y = "a"
    else:
        y = "b"
    say(y)
''')
    assert set(prog.language.constraint().strings()) == {"a", "b"}


def test_baseline_run():
    lm = MockLM({r"<output>": "Likely Fair Use."})
    assert fair_use(lm, strategy="baseline").execute().output == "Likely Fair Use."
    prog = Parser(language="imprompt", lm=MockLM({".": {"true": 0.9, "false": 0.1}}), strategy="baseline").parse(
        'def prog():\n    b = reason("q") @ Bool\n    say(b)\n')
    assert prog.execute().output == "true"  ## decoded under C[P] = {true, false}
    prog = Parser(language="imprompt", lm=MockLM(default="hi"), strategy="baseline").parse(
        'def prog():\n    n = reason("q") @ Ty("a number", r"[0-9]+")\n    say(n)\n')
    with pytest.raises(ImpromptRuntimeError, match="does not satisfy"):
        prog.execute()


def test_constraint_algebra():
    assert concat(Str("a"), Str("b")) == Str("ab")
    assert union(Str("a"), AnyStr()) == AnyStr()
    assert star(star(Str("a"))) == star(Str("a"))
    assert union(Str("a"), Str("a")) == Str("a")
    assert finite_strings(r"^(CC|CD|N[NS])$") == ["CC", "CD", "NN", "NS"]
    assert finite_strings(r"ab?c") == ["ac", "abc"]
    assert finite_strings(r"[0-9]+") is None
    assert Regex(r"[0-9]+").strings() is None
    assert Bool.constraint().strings() == ["true", "false"]
    assert Ty("x", r"^a|b$").equivalent(Ty("y", r"b|a"))


# ---------------------------------------------------------------------------
# The tree of stepwise runs, and its solver
# ---------------------------------------------------------------------------

def test_distribution_and_inference():
    prog = fair_use()
    dist = prog.language.distribution()
    expected = {"Likely Fair Use.": 0.56, "Borderline Case.": 0.14, "": 0.12, "it copies the work verbatim": 0.18}
    assert dist.keys() == expected.keys()
    assert all(math.isclose(dist[k], v) for k, v in expected.items())

    for output, p in expected.items():
        out = prog.inference(mode="Prob", query=prog.language.output_var(output))
        assert math.isclose(float(out.inference), p, rel_tol=1e-5)


def test_inference_with_evidence():
    prog = fair_use()
    prog.language.runs()
    ## node 0 is the cast of b; value 0 is "true"
    assert prog.language.choices[0]["values"] == ["true", "false"]
    out = prog.inference(mode="Prob", query=prog.language.output_var("Likely Fair Use."), evidence={"c0_0"})
    assert math.isclose(float(out.inference), 0.8, rel_tol=1e-5)


def test_deterministic_program_inference():
    prog = Parser(language="imprompt", lm=MockLM()).parse('def prog():\n    say("hi")\n')
    assert prog.language.distribution() == {"hi": 1.0}
    assert math.isclose(float(prog.inference(mode="Prob", query="out_0").inference), 1.0)


def test_solver_is_rebuilt_when_the_lm_changes():
    prog = fair_use()
    likely = lambda: float(prog.inference(mode="Prob", query=prog.language.output_var("Likely Fair Use.")).inference)
    assert math.isclose(likely(), 0.56, rel_tol=1e-5)
    prog.language.lm = fair_use_lm(**{r"highly transformative": {"true": 0.5, "false": 0.5}})
    assert math.isclose(likely(), 0.4, rel_tol=1e-5)
    prog.language.inputs = {"INPUT": "another song"}
    assert math.isclose(likely(), 0.4, rel_tol=1e-5)


def test_trace_values():
    trace = fair_use().execute().trace
    posted = [s.value for s in trace if s.instr == "post"]
    assert posted[1] == "Determine if a parody song is highly transformative."
    assert [s.value for s in trace if s.instr == "cgen Bool"] == ["true", "true"]
    assert [s.value for s in trace if s.instr == "pop imp"] == ["It sells few copies."]
