"""Decompiling a transformer with the layout of `compile_transformer` back into a B-RASP program.

`compile_transformer(prog)` fixes what every coordinate of the residual stream means (`prev_a`,
`x.found`, `x.prev_a@j`, ...) and which coordinates each component reads. Whatever the weights
(compiled, perturbed with `model.randomize`, trained), each component can then be read off by
**clamping**: set the coordinates it declares as inputs to ±1 (the others to 0, `one` to 1),
and look at what it writes.

- **FFNs.** Each operation of a layer is read as a conditional probability table,
  Pr(z = 1 | inputs) = sigmoid(beta * output), which is rounded at 1/2 and minimized into a
  Boolean expression (`and`, `or`, `not`).
- **Attention heads.** The score S(a, b), for an assignment a of the query's inputs and b of
  the key's, holds when the logit of a matching key beats the logit of BOS (the "no match"
  position): logit(a, b) > logit(a, BOS), with soft version sigmoid(logit(a, b) - logit(a, BOS)).
  The direction (rightmost or leftmost) is the sign of the logit's slope in `pos`, and the head
  is hard when both the score margin and the slope per position are large. The values are read
  off W_V W_O: what the head writes in `found` at a real position and at BOS, and in each copy
  for each value of the copied vector.

The result is a B-RASP program. Each operation with one attention is folded back into
`last((value for j in mask(i) if score), default=...)` when its table has that shape (it does for a
compiled model); otherwise the head's signals become vectors of their own,
`h__found = last((True for j in before(i) if score), default=False)`, and the operation is a
Boolean expression of them. Expressions are written over the program's own vectors when the
table factors through them, else over the coordinates.

```python
model = compile_transformer(prog).randomize(0.05, seed=1)
d = decompile(model)
print(d)              # the program, annotated with probabilities and margins
d.source              # the program alone, for `Parser(language="brasp", alphabet=...)`
disagreement(prog, Parser(language="brasp", alphabet="ab").parse(d.source), n=6)
```

**Clamped and observed.** Decompilation reads what each component computes on clean ±1 inputs.
The transformer itself runs on its own, possibly unclean, residual stream: `observed_agreement`
compares the signs of its coordinates with the vectors of a program, on actual words.
"""
from __future__ import annotations

import ast
import itertools
import math
import re
from dataclasses import dataclass, field

import torch
from sympy import POSform, SOPform, symbols as sympy_symbols
from sympy.logic.boolalg import And as SAnd, BooleanFalse, BooleanTrue, Not as SNot, Or as SOr

from symprog.lang.languages.brasp import And, Compile, Not, Or, Run, symbol_weight
from symprog.lang.languages.brasp_compiler import BOS, ONE, CompiledTransformer, HeadSpec, _reads
from symprog.solvers.solver import Solver

__all__ = ["decompile", "Decompilation", "HeadReading", "disagreement", "Disagreement", "observed_agreement"]

MAX_VARIABLES = 20     ## the most variables of a truth table that decompilation writes
MAX_MINIMIZED = 8      ## the most variables minimized exactly (Quine-McCluskey); above, decisions
MAX_ROWS = 1 << 18     ## the most rows that decompilation enumerates for one expression


# ----------------------------------------------------------------------------
# Boolean expressions
# ----------------------------------------------------------------------------

def _render(expr, texts: dict) -> str:
    """A sympy Boolean expression as B-RASP (Python) source."""
    if isinstance(expr, BooleanTrue):
        return "True"
    if isinstance(expr, BooleanFalse):
        return "False"
    if isinstance(expr, SNot):
        inner = expr.args[0]
        text = _render(inner, texts)
        return f"not {text}" if inner.is_Symbol else f"not ({text})"
    if isinstance(expr, SAnd):
        return " and ".join(f"({_render(a, texts)})" if isinstance(a, SOr) else _render(a, texts)
                            for a in sorted(expr.args, key=str))
    if isinstance(expr, SOr):
        return " or ".join(_render(a, texts) for a in sorted(expr.args, key=str))
    return texts[expr]


def _shannon(variables: list[str], table: dict[tuple[bool, ...], bool]) -> str:
    """A truth table as nested decisions (Shannon expansion), splitting first on the variable
    that leaves the fewest mixed rows; the rows missing from `table` are don't cares. For
    tables too large to minimize exactly."""
    def build(rows: list, free: list[int]) -> str:
        values = {v for _, v in rows}
        if len(values) <= 1:
            return "True" if values == {True} else "False"

        def mixed(k):
            return sum(len({v for key, v in rows if key[k] == side}) > 1 for side in (False, True))

        k = min((k for k in free if len({key[k] for key, _ in rows}) > 1), key=mixed)
        rest = [f for f in free if f != k]
        hi = build([(key, v) for key, v in rows if key[k]], rest)
        lo = build([(key, v) for key, v in rows if not key[k]], rest)
        x = variables[k]
        wrap = lambda e: f"({e})" if " or " in e else e
        if hi == lo:
            return hi
        if (hi, lo) == ("True", "False"):
            return x
        if (hi, lo) == ("False", "True"):
            return f"not {x}"
        if hi == "True":
            return f"{x} or {lo}"
        if lo == "False":
            return f"{x} and {wrap(hi)}"
        if hi == "False":
            return f"not {x} and {wrap(lo)}"
        if lo == "True":
            return f"not {x} or {hi}"
        return f"{x} and {wrap(hi)} or not {x} and {wrap(lo)}"

    return build(list(table.items()), list(range(len(variables))))


def boolean_expression(variables: list[str], table: dict[tuple[bool, ...], bool]) -> str:
    """The shortest of the minimal DNF and CNF of a truth table over `variables` (source
    texts), as B-RASP source. The rows missing from `table` are don't cares. Above
    `MAX_MINIMIZED` variables, nested decisions instead (`_shannon`)."""
    values = set(table.values())
    if not values:
        return "False"
    if len(values) == 1:
        return "True" if values.pop() else "False"
    if len(variables) > MAX_MINIMIZED:
        return _shannon(variables, table)
    syms = sympy_symbols(f"x0:{len(variables)}")
    texts = dict(zip(syms, variables))
    rows = list(itertools.product([0, 1], repeat=len(variables)))
    minterms = [list(r) for r in rows if table.get(tuple(map(bool, r))) is True]
    dontcares = [list(r) for r in rows if tuple(map(bool, r)) not in table]
    candidates = [_render(SOPform(syms, minterms, dontcares), texts),
                  _render(POSform(syms, minterms, dontcares), texts)]
    return min(candidates, key=len)


def sanitize(name: str) -> str:
    """A coordinate name (`x.found`, `x.prev_a@j`, `y · head 2.found`) as a vector name."""
    name = name.replace("@j", "_at_j").replace(" · head ", "_head").replace(".", "__")
    return re.sub(r"\W", "_", name, flags=re.ASCII)


# ----------------------------------------------------------------------------
# What decompilation returns
# ----------------------------------------------------------------------------

@dataclass
class HeadReading:
    """An attention head, read off its weights.

    `choose` is the direction read from the slope of the logits in `pos` (`slope` per position:
    the compiled `gap`); `score` lists, for each assignment of the query's inputs (`query`) and
    the key's (`key`), the logit difference with BOS and Pr(score) = sigmoid(difference);
    `margin` is the smallest |difference|. `found` is what the head writes in its `found`
    coordinate when it attends to a real position, and when it attends to BOS (compiled: +1,
    -1); `copies` maps each copy to the copied vector and what it writes for false and true."""
    name: str
    op: str
    layer: int
    mask: str
    choose: str
    slope: float
    margin: float
    score: list[dict]
    found: tuple[float, float]
    copies: dict[str, tuple[str, float, float]]

    @property
    def hard(self) -> bool:
        """Whether the head is close to hard attention: matches beat BOS (and BOS beats
        non-matches) by a wide margin, and neighboring matches differ widely."""
        return self.margin > 5 and abs(self.slope) > 5


@dataclass
class Decompilation:
    """A decompiled transformer: `source` is the B-RASP program (MAP: every probability rounded
    at 1/2), `annotated` the same with comments (each operation's least certain row, each
    head's margins), `cpts` each operation's conditional probability table (clamped), `heads`
    each head's reading, and `notes` what decompilation could not express."""
    source: str
    annotated: str
    cpts: dict[str, list[dict]]
    heads: dict[str, HeadReading]
    notes: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        return self.annotated

    @property
    def confidence(self) -> float:
        """The smallest |2 Pr - 1| over the rows of the operations' tables: 1 when every
        operation is (close to) deterministic, 0 when one row is a coin flip."""
        return min([abs(2 * r["Pr"] - 1) for rows in self.cpts.values() for r in rows] or [1.0])


# ----------------------------------------------------------------------------
# The decompiler
# ----------------------------------------------------------------------------

class _Decompiler:
    def __init__(self, model: CompiledTransformer):
        self.m = model
        self.ix = model.index
        self.coords = {c.name: c for c in model.layout}
        self.symbols = [f"Q{a}" for a in model.alphabet]
        self.copies = {h.copied(n): h for h in model.heads for n in h.value_j}
        self.signals = {c.name for c in model.layout if c.kind == "attention"}
        self.ops = [c for c in model.layout if c.kind == "ffn"]
        self.op_layer = {c.name: c.layer for c in self.ops}
        self.op_table = {}
        for layer, tables in enumerate(model.tables):
            for t in tables:
                if t.output in self.op_layer:
                    self.op_table[t.output] = t
        self.notes: list[str] = []
        self.needed: set[str] = set()   ## head signals that the source refers to
        self.renamed: dict[str, str] = {}  ## symbol coordinates whose embedding changed
        self.folded: set[str] = set()      ## operations written as one attention
        self._memo: dict = {}
        with torch.no_grad():
            _, stages, _ = model(torch.zeros(1, 1, dtype=torch.long), trace=True)
        self.bos_stage = {label: x[0, 0] for label, x in stages}

    ## clamping -----------------------------------------------------------------------

    def possible(self, a: dict[str, bool]) -> bool:
        """One symbol per position."""
        symbols = [a[s] for s in self.symbols if s in a]
        return sum(symbols) <= 1 and (len(symbols) < len(self.symbols) or sum(symbols) == 1)

    def assignments(self, names: list[str]):
        if len(names) > MAX_VARIABLES:
            raise ValueError(f"{len(names)} inputs, too many to enumerate")
        for bits in itertools.product([False, True], repeat=len(names)):
            a = dict(zip(names, bits))
            if self.possible(a):
                yield a

    def state(self, a: dict[str, bool]) -> torch.Tensor:
        """The clamped residual stream: `one` is 1, the inputs ±1 (a head's copies are 0, as
        written, when it found no match), the rest 0."""
        x = torch.zeros(self.m.width)
        x[self.ix[ONE]] = 1.0
        for name, v in a.items():
            if name in self.copies and not a.get(self.copies[name].found, True):
                continue
            x[self.ix[name]] = 1.0 if v else -1.0
        return x

    def probability(self, op: str, a: dict[str, bool]) -> float:
        """Pr(op = 1) given its clamped inputs (the FFN of its layer)."""
        t = self.op_table[op]
        key = (op, tuple(a[n] for n in t.inputs))
        if key not in self._memo:
            with torch.no_grad():
                out = self.m.ffn[self.op_layer[op]](self.state({n: a[n] for n in t.inputs}))[self.ix[op]].item()
            self._memo[key] = 1 / (1 + math.exp(-max(min(self.m.beta * out, 60), -60)))
        return self._memo[key]

    def computed(self, name: str, layer: int) -> bool:
        return self.op_layer.get(name) == layer

    def deps(self, name: str, layer: int) -> list[str]:
        """The coordinates, written before the FFN of `layer`, that the vector `name` is read
        from: its table's inputs if that FFN computes it, else its own coordinate."""
        return list(self.op_table[name].inputs) if self.computed(name, layer) else [name]

    def value(self, name: str, layer: int, a: dict[str, bool]) -> bool:
        """The (rounded) value of the vector `name` at a position where the coordinates written
        before the FFN of `layer` are `a` (computed by that FFN, if it computes `name`)."""
        return self.probability(name, a) > 0.5 if self.computed(name, layer) else a[name]

    ## writing expressions -------------------------------------------------------------

    def text(self, name: str, pos: str) -> str:
        """The vector `name` at position `pos` ("i" or "j"), as source."""
        if name.startswith("pos % "):
            return f"({pos} % {name.split(' % ', 1)[1]})"
        if name in self.signals:
            self.needed.add(name)
            return f"{sanitize(name)}[{pos}]"
        return f"{self.renamed.get(name, name)}[{pos}]"

    def express(self, function, groups: list[tuple[str, list[str], list[str] | None]], layer: int) -> str:
        """`function` (from one assignment per group to a bool) as a Boolean expression. Each
        group is (position, raw coordinates, candidate vectors or None): the expression is
        written over the candidates where the function factors through them (their values at
        that position, computed by the FFN of `layer` where it computes them), else over the
        raw coordinates."""
        def attempt(use: list[bool]):
            spaces, labels = [], []
            for (pos, raw, cands), u in zip(groups, use):
                names = list(dict.fromkeys([n for c in cands for n in self.deps(c, layer)] + raw)) if u else raw
                if len(names) > MAX_VARIABLES or 1 << len(names) > MAX_ROWS:
                    return None
                if u:
                    labels.append([self.text(c, pos) for c in cands])
                    spaces.append([(a, tuple(self.value(c, layer, a) for c in cands))
                                   for a in self.assignments(names)])
                else:
                    labels.append([self.text(r, pos) for r in raw])
                    spaces.append([(a, tuple(a[r] for r in raw)) for a in self.assignments(list(raw))])
            if sum(len(lab) for lab in labels) > MAX_VARIABLES or math.prod(map(len, spaces)) > MAX_ROWS:
                return None
            table: dict = {}
            for combo in itertools.product(*spaces):
                key = tuple(v for _, k in combo for v in k)
                out = function([a for a, _ in combo])
                if table.setdefault(key, out) != out:
                    return None
            return [t for lab in labels for t in lab], table

        options = [use for use in itertools.product([True, False], repeat=len(groups))
                   if all(cands is not None or not u for (_, _, cands), u in zip(groups, use))]
        options.sort(key=lambda use: -sum(use))
        for use in options:
            saved = set(self.needed)
            result = attempt(list(use))
            if result is not None:
                ## keep only the signals the chosen expression refers to
                self.needed = saved | {n for n in self.signals if any(
                    t == f"{sanitize(n)}[{p}]" for t in result[0] for p in "ij")}
                return boolean_expression(*result)
            self.needed = saved
        raise ValueError(f"a table of {sum(len(raw) for _, raw, _ in groups)} inputs, too large to decompile")

    ## the embedding ------------------------------------------------------------------

    def embedding(self) -> list[str]:
        lines = []
        token = self.m.token.detach()
        mean_position = self.m.position.detach()[1:].mean(0)
        for s in self.symbols:
            writes = [a for k, a in enumerate(self.m.alphabet, start=1)
                      if (token[k, self.ix[s]] + mean_position[self.ix[s]]).item() > 0]
            if writes != [s[1:]]:
                name = f"{s}_emb"
                expr = " or ".join(f"Q{a}[i]" for a in writes) if writes else "False"
                if len(writes) == len(self.m.alphabet):
                    expr = "True"
                lines.append(f"{name} = {expr}")
                self.renamed[s] = name
                self.notes.append(f"the embedding writes {s} for the symbols {writes or 'none'}")
        for p in [c.name for c in self.m.layout if c.name.startswith("pos % ")]:
            m, r = (int(x) for x in p.split(" % ")[1].split(" == "))
            position = self.m.position.detach()
            wrong = [j for j in range(1, self.m.max_length + 1)
                     if (position[j, self.ix[p]].item() > 0) != (j % m == r)]
            if wrong:
                self.notes.append(f"the positional encoding {p} is flipped at positions {wrong}")
        return lines

    ## attention heads ----------------------------------------------------------------

    def read_head(self, h: HeadSpec) -> tuple[HeadReading, dict]:
        L = h.layer
        head = next(a for a in self.m.attention[L] if a.spec.name == h.name)
        before = "embedding · FFN" if L == 1 else f"layer {L - 1} · FFN"
        bos = self.bos_stage[before]
        tables = {t.output: t for t in self.m.tables[L - 1]}
        q_inputs = list(dict.fromkeys(n for _, f in h.query_features() for n in tables[f].inputs))
        k_inputs = list(dict.fromkeys(n for _, f in h.key_features() for n in tables[f].inputs))
        W_Q, W_K, W_V, W_O = (getattr(head, w).detach() for w in ("W_Q", "W_K", "W_V", "W_O"))
        ffn = self.m.ffn[L - 1]

        def written(a):  ## the residual stream after the FFN of layer L - 1, clamped
            x = self.state(a)
            return x + ffn(x)

        with torch.no_grad():
            queries = [(a, written(a) @ W_Q) for a in self.assignments(q_inputs)]
            keys = [(b, written(b) @ W_K) for b in self.assignments(k_inputs)]
            k_bos = bos @ W_K
            S, rows, slopes = {}, [], []
            for a, q in queries:
                base = (q @ k_bos).item()
                slopes.append((q @ W_K[self.ix["pos"]]).item() / self.m.max_length)
                for b, k in keys:
                    diff = (q @ k).item() - base
                    S[(tuple(a.items()), tuple(b.items()))] = diff > 0
                    rows.append({"query": a, "key": b, "difference": diff,
                                 "Pr": 1 / (1 + math.exp(-max(min(diff, 60), -60)))})
            M = W_V @ W_O
            real = torch.zeros(self.m.width)
            real[self.ix[ONE]] = 1.0
            found = ((real @ M)[self.ix[h.found]].item(), (bos @ M)[self.ix[h.found]].item())
            copies = {}
            for n in h.value_j:
                out = []
                for v in (False, True):
                    x = real.clone()
                    x[self.ix[n]] = 1.0 if v else -1.0
                    out.append((x @ M)[self.ix[h.copied(n)]].item())
                copies[h.copied(n)] = (n, out[0], out[1])
        slope = sum(slopes) / len(slopes)
        if any((s > 0) != (slope > 0) for s in slopes):
            self.notes.append(f"the direction of {h.name} depends on the query")
        reading = HeadReading(
            name=h.name, op=h.op, layer=L, mask=h.mask, choose="last" if slope > 0 else "first",
            slope=slope, margin=min(abs(r["difference"]) for r in rows), score=rows, found=found,
            copies=copies,
        )
        return reading, {"S": S, "q_inputs": q_inputs, "k_inputs": k_inputs}

    def score_text(self, h: HeadSpec, info: dict) -> str:
        S = info["S"]

        def function(assignment):
            a, b = assignment
            return S[(tuple((n, a[n]) for n in info["q_inputs"]), tuple((n, b[n]) for n in info["k_inputs"]))]

        return self.express(function, [("i", info["q_inputs"], h.score_i or None),
                                       ("j", info["k_inputs"], h.score_j or None)], h.layer - 1)

    def copy_text(self, reading: HeadReading, copy: str) -> str:
        source, if_false, if_true = reading.copies[copy]
        t, f = if_true > 0, if_false > 0
        return "True" if t and f else "False" if not (t or f) else \
            self.text(source, "j") if t else f"not {self.text(source, 'j')}"

    def head_lines(self, h: HeadSpec, reading: HeadReading, score: str) -> list[str]:
        """The head's signals as vectors of their own (only those the program refers to)."""
        loop = f"for j in {h.mask}(i)" + ("" if score == "True" else f" if {score}")
        real, at_bos = (v > 0 for v in reading.found)
        lines = []
        if h.found in self.needed:
            lines.append(f"{sanitize(h.found)} = " + (str(at_bos) if score == "False" else
                         f"{reading.choose}(({real} {loop}), default={at_bos})"))
        for copy in reading.copies:
            if copy in self.needed:
                lines.append(f"{sanitize(copy)} = " + ("False" if score == "False" else
                             f"{reading.choose}(({self.copy_text(reading, copy)} {loop}), default=False)"))
        return lines

    ## operations ---------------------------------------------------------------------

    def op_text(self, name: str, readings: dict, scores: dict) -> str:
        t = self.op_table[name]
        layer = self.op_layer[name]
        heads = [h for h in self.m.heads if h.op == name]
        probability = lambda a: self.probability(name, a) > 0.5
        source = self.coords[name].description

        if len(heads) == 1:
            h = heads[0]
            r = readings[h.name]
            signals = {h.found} | set(r.copies)
            rest = [n for n in t.inputs if n not in signals]
            matched_real, matched_bos = (v > 0 for v in r.found)
            depends = any(probability({**a, h.found: True}) != probability({**a, h.found: False})
                          for a in self.assignments(list(t.inputs)) if h.found in t.inputs) \
                or any(n in t.inputs for n in r.copies)
            if not depends:
                return self.express(lambda a: probability({**a[0], h.found: False}),
                                    [("i", rest, h.default_i or None)], layer)
            if matched_real and not matched_bos and h.found in t.inputs:
                sources = list(dict.fromkeys(src for src, _, _ in r.copies.values()))

                def value(assignment):
                    at_j, at_i = assignment
                    a = {**at_i, h.found: True}
                    for copy, (src, if_false, if_true) in r.copies.items():
                        a[copy] = (if_true if at_j[src] else if_false) > 0
                    return probability(a)

                value_text = self.express(value, [("j", sources, None), ("i", rest, h.value_i or None)], layer)
                default_text = self.express(
                    lambda a: probability({**a[0], h.found: False, **{c: False for c in r.copies}}),
                    [("i", rest, h.default_i or None)], layer)
                score = scores[h.name]
                if score == "False":  ## never matches: the default
                    return default_text
                self.folded.add(name)
                loop = f"for j in {h.mask}(i)" + ("" if score == "True" else f" if {score}")
                return f"{r.choose}(({value_text} {loop}), default={default_text})"
            self.notes.append(f"{name}: the head's found signal is not +1 at a match and -1 at BOS")

        ## a Boolean expression of its inputs (with the head signals as vectors)
        reads = [n for _, n in _reads(ast.parse(source, mode="eval").body)] if not heads else None
        return self.express(lambda a: probability(a[0]), [("i", list(t.inputs), reads)], layer)

    ## the program --------------------------------------------------------------------

    def run(self) -> Decompilation:
        m = self.m
        sections: dict[int, list] = {L: [] for L in range(m.layers + 1)}
        sections[0] += [(line, None) for line in self.embedding()]
        readings, scores, infos = {}, {}, {}
        for h in m.heads:
            readings[h.name], infos[h.name] = self.read_head(h)
            scores[h.name] = self.score_text(h, infos[h.name])
        cpts = {}
        for c in self.ops:
            sections[c.layer].append((f"{c.name} = {self.op_text(c.name, readings, scores)}", ("op", c.name)))
            t = self.op_table[c.name]
            cpts[c.name] = [{**a, "Pr": self.probability(c.name, a)}
                            for a in self.assignments(list(t.inputs))
                            if not any(n in self.copies and not a.get(self.copies[n].found, True) and a[n]
                                       for n in a)]
        ## the head signals the operations (or scores) refer to, before their layer's operations
        plain, annotated = ["def prog(i):"], ["def prog(i):"]
        commented: set[str] = set()

        def describe(r: HeadReading) -> str:
            return (f"head {r.name}: score margin {r.margin:.1f}, {r.slope:+.1f} per position"
                    + ("" if r.hard else " (soft)"))

        for L in range(m.layers + 1):
            head_lines = []
            for h in m.heads:
                if h.layer == L:
                    for line in self.head_lines(h, readings[h.name], scores[h.name]):
                        head_lines.append((line, ("head", h.name)))
            for line, tag in head_lines + sections[L]:
                plain.append("    " + line)
                kind, owner = tag or (None, None)
                if kind == "head" and owner not in commented:
                    commented.add(owner)
                    annotated.append(f"    # {describe(readings[owner])}")
                elif kind == "op":
                    worst = min(cpts[owner], key=lambda row: abs(2 * row["Pr"] - 1))
                    given = ", ".join(f"{k}={int(v)}" for k, v in worst.items() if k != "Pr")
                    annotated.append(f"    # {owner}: confidence {abs(2 * worst['Pr'] - 1):.3f} "
                                     f"(least certain row: Pr = {worst['Pr']:.3f}" + (f" at {given})" if given else ")"))
                    if owner in self.folded:
                        for h in m.heads:
                            if h.op == owner:
                                annotated.append(f"    #   {describe(readings[h.name])}")
                annotated.append("    " + line)
        outputs = list(m.outputs)
        ret = f"    return {outputs[0]}" if len(outputs) == 1 else \
            "    return {" + ", ".join(f'"{o}": {o}' for o in outputs) + "}"
        plain.append(ret)
        annotated.append(ret)
        return Decompilation("\n".join(plain) + "\n", "\n".join(annotated) + "\n", cpts, readings,
                             list(dict.fromkeys(self.notes)))


def decompile(model: CompiledTransformer) -> Decompilation:
    """Reads a transformer with the layout of `compile_transformer` (compiled, perturbed or
    trained) as a B-RASP program: see the module docstring."""
    return _Decompiler(model).run()


# ----------------------------------------------------------------------------
# Comparing programs, exactly and on words
# ----------------------------------------------------------------------------

class _Recording(Compile):
    """`Compile`, keeping each defined vector by name."""

    def __init__(self, alphabet, n, up_to=False):
        super().__init__(alphabet, n, up_to=up_to)
        self.vectors = {f"Q{a}": self.Q[a] for a in self.alphabet}

    def define(self, name, values):
        vector = super().define(name, values)
        self.vectors[name] = vector
        return vector


@dataclass
class Disagreement:
    """Of the `total` words of length `n` (of length 1 to n, with `up_to`), `count` are those
    where the programs disagree on some position of the compared vectors (`names`); `example`
    is one of them, if any."""
    n: int
    count: int
    total: int
    example: str | None
    names: list[str]
    up_to: bool = False

    @property
    def fraction(self) -> float:
        return self.count / self.total


def disagreement(a, b, n: int, names: list[str] | None = None, up_to: bool = False) -> Disagreement:
    """The exact number of words of length n on which two parsed B-RASP programs (over the same
    alphabet) give different values to the vectors `names` (by default, the outputs of `a`) at
    some position: both are compiled into one circuit, with shared inputs, constrained to
    differ (as in the notebook's "do two programs agree?"). With `up_to`, of the words of
    length 1 to n (padded, see `Compile`), comparing their real positions."""
    alphabet = list(a.language.alphabet)
    names = list(names or a.language.architecture.outputs)
    both = _Recording(alphabet, n, up_to=up_to)
    both.prefix = "A_"
    a.prog(both)
    first = {k: both.vectors[k] for k in names}
    both.prefix = "B_"
    both.vectors = {f"Q{s}": both.Q[s] for s in alphabet}
    b.prog(both)
    missing = [k for k in names if k not in both.vectors]
    if missing:
        raise ValueError(f"the second program has no vectors {missing}")
    total = both.words
    terms = []
    for k in names:
        for i, (u, v) in enumerate(zip(first[k], both.vectors[k]), start=1):
            if isinstance(u, bool) and isinstance(v, bool):
                differ = u != v
            elif isinstance(u, bool):
                differ = Not(v) if u else v
            elif isinstance(v, bool):
                differ = Not(u) if v else u
            else:
                differ = f"Xor({u}, {v})"
            ## with padding, only the real positions count (position 1 always is one)
            terms.append(And(differ, Not(both.pad(i))) if up_to and i > 1 else differ)
    if any(t is True for t in terms):
        return Disagreement(n, total, total, None, names, up_to)
    terms = [t for t in terms if t is not False]
    if not terms:
        return Disagreement(n, 0, total, None, names, up_to)
    solver = Solver.from_kwargs(
        var_list=both.inputs + both.defined,
        var_weights={v: symbol_weight(len(alphabet), n, up_to) for v in both.inputs},
        aux_vars=set(both.defined),
        categoricals=set(both.inputs),
    )
    solver.add(list(both.formulas) + [Or(*terms)])
    count = int(round(float(solver.query(mode="Count").inference)))
    example = both.word(next(iter(solver.models()))) if count else None
    return Disagreement(n, count, total, example, names, up_to)


@torch.no_grad()
def observed_agreement(model: CompiledTransformer, prog, words) -> dict[str, float]:
    """For each vector of `prog` that is also a coordinate of `model`, the fraction of the
    positions of `words` where the sign of the transformer's coordinate (on its own residual
    stream, not clamped) agrees with the program."""
    totals: dict[str, list[int]] = {}
    for word in words:
        if not word:
            continue
        run = Run(model.alphabet, word)
        prog.prog(run)
        mine = model.run(word)
        for name, vector in run.vectors.items():
            if name in mine and not name.startswith("Q"):
                totals.setdefault(name, []).extend(int(x == y) for x, y in zip(mine[name], vector))
    return {name: sum(v) / len(v) for name, v in totals.items()}
