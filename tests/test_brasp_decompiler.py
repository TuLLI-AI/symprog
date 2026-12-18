import itertools
import os
import sys

import pytest
import torch

from symprog import Parser
from symprog.lang.languages.brasp import Run
from symprog.lang.languages.brasp_compiler import compile_transformer
from symprog.lang.languages.brasp_decompiler import boolean_expression, decompile, disagreement, observed_agreement

sys.path.insert(0, os.path.dirname(__file__))
from test_brasp_compiler import PROGRAMS, parse  # noqa: E402


def reparse(prog, source):
    return Parser(language="brasp", alphabet=prog.language.alphabet).parse(source)


def brute_force(a, b, n):
    """The words of length n where the outputs of two programs differ somewhere, by running both."""
    count = 0
    for word in map("".join, itertools.product(a.language.alphabet, repeat=n)):
        ra, rb = Run(a.language.alphabet, word), Run(a.language.alphabet, word)
        a.prog(ra)
        b.prog(rb)
        count += any(ra.vectors[k] != rb.vectors[k] for k in a.language.architecture.outputs)
    return count


@pytest.mark.parametrize("name", PROGRAMS)
def test_round_trip(name):
    """A compiled transformer decompiles to a program equivalent to the original (exactly, on
    all words of length up to 5), with confident tables and hard heads."""
    prog = parse(name)
    d = decompile(compile_transformer(prog, max_length=8))
    back = reparse(prog, d.source)
    for n in range(1, 6):
        assert disagreement(prog, back, n).count == 0
    assert d.confidence > 0.99 and not d.notes
    assert all(r.hard for r in d.heads.values())


def test_round_trip_reads_like_the_original():
    prog = parse("warm-up")
    source = decompile(compile_transformer(prog)).source
    assert "prev_a = last((Qa[j] for j in before(i)), default=False)" in source
    assert "seen_a = last((True for j in before(i) if Qa[j]), default=False)" in source
    assert "b_after_a = Qb[i] and seen_a[i]" in source
    assert "x = last((prev_a[j] for j in before(i) if Qb[j]), default=False)" in source


def test_heads_as_vectors():
    """An operation with two attentions in one expression: each head's signals become vectors."""
    prog = parse("heads inside an expression")
    source = decompile(compile_transformer(prog)).source
    assert "y_head1__found = last((True for j in before(i)), default=False)" in source
    assert "y_head2__Qb_at_j = first((Qb[j] for j in onwards(i)), default=False)" in source


@pytest.mark.parametrize("name", ["warm-up", "scores of i and j", "dyck depth 2 (future masks)"])
@pytest.mark.parametrize("scale", [0.02, 0.1, 0.3])
def test_perturbed(name, scale):
    """Perturbed weights decompile to a valid program, and the exact disagreement count (from
    the circuit) matches running both programs on every word."""
    prog = parse(name)
    model = compile_transformer(prog, max_length=8).randomize(scale, seed=1)
    back = reparse(prog, decompile(model).source)
    result = disagreement(prog, back, 5)
    assert result.count == brute_force(prog, back, 5)
    if result.count:
        word = result.example
        ra, rb = Run(prog.language.alphabet, word), Run(prog.language.alphabet, word)
        prog.prog(ra)
        back.prog(rb)
        assert any(ra.vectors[k] != rb.vectors[k] for k in result.names)


def test_small_noise_keeps_the_program():
    prog = parse("warm-up")
    model = compile_transformer(prog).randomize(0.01, seed=0)
    back = reparse(prog, decompile(model).source)
    assert disagreement(prog, back, 6).count == 0


def test_randomize():
    prog = parse("warm-up")
    model = compile_transformer(prog)
    before = [p.clone() for p in model.parameters()]
    assert model.randomize(0.1, seed=3) is model
    assert all(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
    again = compile_transformer(prog).randomize(0.1, seed=3)
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), again.parameters()))
    fresh = compile_transformer(prog).randomize(0.02, seed=0, reinit=True)
    assert all(p.abs().max() < 0.2 for p in fresh.parameters())
    ## still a program, whatever it computes
    reparse(prog, decompile(fresh).source)


def test_observed_agreement():
    prog = parse("warm-up")
    words = ["".join(w) for k in range(1, 6) for w in itertools.product("ab", repeat=k)]
    clean = observed_agreement(compile_transformer(prog), prog, words)
    assert set(clean) >= {"prev_a", "seen_a", "x"} and min(clean.values()) == 1.0
    noisy = compile_transformer(prog).randomize(0.05, seed=1)
    assert min(observed_agreement(noisy, reparse(prog, decompile(noisy).source), words).values()) < 1.0


def test_disagreement_finds_a_difference():
    a = parse("warm-up")
    b = reparse(a, "def prog(i):\n    x = last((Qa[j] for j in before(i) if Qb[j]), default=False)\n    return x\n")
    result = disagreement(a, b, 4)
    assert result.count == brute_force(a, b, 4) > 0
    assert result.example is not None and len(result.example) == 4


def test_boolean_expression():
    assert boolean_expression(["p[i]", "q[j]"], {(False, False): False, (False, True): False,
                                                  (True, False): False, (True, True): True}) == "p[i] and q[j]"
    assert boolean_expression(["p[i]"], {(False,): True, (True,): True}) == "True"
    ## a missing row is a don't care
    assert boolean_expression(["p[i]", "q[i]"], {(True, False): True, (False, True): False}) in ("p[i]", "not q[i]")


@pytest.mark.parametrize("name", ["warm-up", "dyck depth 2 (future masks)", "heads inside an expression"])
def test_disagreement_up_to(name):
    """On the words of length 1 to n (padded), the exact count matches running both programs
    on every word, with the outputs compared at the word's own positions."""
    prog = parse(name)
    back = reparse(prog, decompile(compile_transformer(prog, max_length=8).randomize(0.1, seed=2)).source)
    result = disagreement(prog, back, 5, up_to=True)
    assert result.total == sum(2 ** m for m in range(1, 6))
    assert result.count == sum(brute_force(prog, back, m) for m in range(1, 6))
    if result.example:
        assert 1 <= len(result.example) <= 5 and brute_force_word(prog, back, result.example)
    ## a compiled model round-trips on every length
    exact = reparse(prog, decompile(compile_transformer(prog, max_length=8)).source)
    assert disagreement(prog, exact, 5, up_to=True).count == 0


def brute_force_word(a, b, word):
    ra, rb = Run(a.language.alphabet, word), Run(a.language.alphabet, word)
    a.prog(ra)
    b.prog(rb)
    return any(ra.vectors[k] != rb.vectors[k] for k in a.language.architecture.outputs)
