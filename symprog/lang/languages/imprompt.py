"""Imprompt as an embedded `symprog` language.

Imprompt is the prompt programming language of Wu, Yang and Murali, *Imprompt: A Language
Framework for Prompt Programming* (arXiv:2607.22683). A program describes a task as an
Imp-like program whose primitives talk to a language model (LM):

```python
@Parser(language="imprompt", lm=MockLM(...))
def fair_use(INPUT):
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

fair_use.execute("a parody song ...")   # runs the program (stepwise, by default)
```

| Imprompt                    | Python                                                   |
|-----------------------------|----------------------------------------------------------|
| literal `"l"`               | a string without placeholders (or `lit("...")`)          |
| template `"..{x}.."`        | a string with `{x}` placeholders, or an f-string         |
| `true`, `false`             | `True`, `False`                                          |
| `!e`, `e1 && e2`, `e1 || e2`| `not e`, `e1 and e2`, `e1 or e2`                         |
| `reason e`                  | `reason(e)`                                              |
| `e as τ`                    | `e @ τ` (or `cast(e, τ)`)                                |
| `let x = e`                 | `x = e`                                                  |
| `get x: τ from t`           | `x = get(τ, "..{x}..")` (or `x = get(τ)` + `infer(t)`)   |
| `say e`                     | `say(e)`                                                 |
| `if e {..} else {..}`       | `if e: .. else: ..` (a missing `else` is `skip`)         |
| `while e {..}`              | `while e: ..`                                            |
| `skip`                      | `pass`                                                   |
| `Ty<ω, φ>`                  | `Tag = Ty("a part-of-speech tag", r"CC|CD|NN")` (regex φ)|

The function's parameters are the external variables (the global environment σ), and
`inputs(x="...")` in the program declares default values for them.

The meaning of a program is given by its compilers (Section 3.4 of the paper):

- **baseline** (Section 4): the whole program becomes one XML-structured prompt ⟦P⟧σ, and the
  LM's single answer is decoded under the global, type-directed constraint C[P];
- **stepwise** (Section 5): the program becomes Imprompt-IR, run by a stack machine
  (`Machine`) that posts prompts and decodes one typed answer at a time.

On top of the paper, `semantics` gives the stepwise compilation a `symprog` solver. Each cast
to a finite type (`Bool`, enumerations) branches the run, with the LM's constrained-decoding
probabilities. The tree of runs is encoded as a weighted formula, so
`prog.inference(mode="Prob", query=...)` gives the exact probability of each output.

Deviations from the paper, where its rules do not quite work as written:

- statements without output (`skip`, `let`, `get`) yield the constraint ε (the empty
  string), not ⊥: by C-Seq, ⊥ would make any program with a `let` unsatisfiable;
- the template of `get x` may mention `x` itself (the hole to fill), as in Fig. 3;
- after `if`, the variables bound in *both* branches (with equivalent types) stay in scope;
- `while` widens only the variables that its body modifies (`mv`), which is still sound;
- posted prompts are joined with `sep` (a blank line by default) to form the history π.
"""
from __future__ import annotations

import ast
import itertools
import math
import random
import re
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any, Callable, Iterable

from symprog.solvers.solver import Solver
from symprog.lang.language import ASTModelingLanguage, LanguageRegistry

try:  ## Python >= 3.11
    from re import _parser as _sre_parse, _constants as _sre_constants  # type: ignore
except ImportError:  # pragma: no cover
    import sre_parse as _sre_parse  # type: ignore
    import sre_constants as _sre_constants  # type: ignore

__all__ = [
    "ImpromptLanguage",
    "ImpromptSyntaxError",
    "ImpromptTypeError",
    "ImpromptRuntimeError",
    "Type", "Ty", "Dyn", "Bool",
    "Constraint", "Bot", "Eps", "Str", "AnyStr", "Regex", "Concat", "Union", "Star",
    "Program", "Machine", "Result", "Path",
    "LM", "MockLM", "HFLM",
    "show", "show_ir",
]


class ImpromptSyntaxError(SyntaxError):
    """A Python construct that is not Imprompt."""


class ImpromptTypeError(TypeError):
    """A program that is not well-typed (Figures 6 and 7 of the paper)."""


class ImpromptRuntimeError(RuntimeError):
    """An error while running a program (e.g., a branch on a non-Boolean)."""


# ----------------------------------------------------------------------------
# String constraints (Section 2): regular expressions, built from types and programs
# ----------------------------------------------------------------------------

class Constraint:
    """A string constraint φ, a decidable set of strings Mod(φ). Constraints are regular
    expressions, built with the smart constructors `concat`, `union` and `star`."""

    def regex(self) -> str:
        raise NotImplementedError

    def matches(self, s: str) -> bool:
        """s |= φ."""
        return re.fullmatch(self.regex(), s, re.DOTALL) is not None

    def strings(self, limit: int = 256) -> list[str] | None:
        """The strings of a finite Mod(φ) (with at most `limit` strings), else None."""
        return None

    def __str__(self) -> str:
        return self.show()

    def show(self) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class Bot(Constraint):
    """⊥, no string."""
    def regex(self): return r"(?!)"
    def strings(self, limit=256): return []
    def show(self): return "⊥"


@dataclass(frozen=True)
class Eps(Constraint):
    """ε, the empty string (the output of a statement that says nothing)."""
    def regex(self): return ""
    def strings(self, limit=256): return [""]
    def show(self): return "ε"


@dataclass(frozen=True)
class Str(Constraint):
    """A singleton {s}."""
    s: str
    def regex(self): return re.escape(self.s)
    def strings(self, limit=256): return [self.s]
    def show(self): return repr(self.s)


@dataclass(frozen=True)
class AnyStr(Constraint):
    """Σ*, every string (the constraint of Dyn)."""
    def regex(self): return r"[\s\S]*"
    def show(self): return "Σ*"


@dataclass(frozen=True)
class Regex(Constraint):
    """The language of a user regular expression (anchors ^ and $ are dropped)."""
    pattern: str
    label: str = ""
    def regex(self): return f"(?:{self.pattern})"
    def strings(self, limit=256): return finite_strings(self.pattern, limit)
    def show(self): return self.label or f"/{self.pattern}/"


@dataclass(frozen=True)
class Concat(Constraint):
    parts: tuple
    def regex(self): return "".join(p.regex() for p in self.parts)
    def strings(self, limit=256):
        out = [""]
        for p in self.parts:
            s = p.strings(limit)
            if s is None:
                return None
            out = [a + b for a in out for b in s]
            if len(out) > limit:
                return None
        return _dedupe(out)
    def show(self): return " · ".join(_paren(p, (Union,)) for p in self.parts)


@dataclass(frozen=True)
class Union(Constraint):
    options: tuple
    def regex(self): return "(?:" + "|".join(o.regex() for o in self.options) + ")"
    def strings(self, limit=256):
        out = []
        for o in self.options:
            s = o.strings(limit)
            if s is None:
                return None
            out += s
        out = _dedupe(out)
        return out if len(out) <= limit else None
    def show(self): return " ∨ ".join(_paren(o, ()) for o in self.options)


@dataclass(frozen=True)
class Star(Constraint):
    body: Constraint
    def regex(self): return f"(?:{self.body.regex()})*"
    def show(self): return f"({self.body.show()})*"


def _paren(c: Constraint, kinds: tuple) -> str:
    return f"({c.show()})" if isinstance(c, kinds) else c.show()


def _dedupe(xs: Iterable) -> list:
    return list(dict.fromkeys(xs))


def concat(*parts: Constraint) -> Constraint:
    """φ1 · φ2 · ..., simplified (ε dropped, ⊥ absorbing, literals and Σ* merged)."""
    flat: list[Constraint] = []
    for p in parts:
        for q in (p.parts if isinstance(p, Concat) else (p,)):
            if isinstance(q, Bot):
                return Bot()
            if isinstance(q, Eps):
                continue
            if flat and isinstance(q, Str) and isinstance(flat[-1], Str):
                flat[-1] = Str(flat[-1].s + q.s)
            elif flat and isinstance(q, AnyStr) and isinstance(flat[-1], AnyStr):
                continue
            else:
                flat.append(q)
    return Eps() if not flat else flat[0] if len(flat) == 1 else Concat(tuple(flat))


def union(*options: Constraint) -> Constraint:
    """φ1 ∨ φ2 ∨ ..., simplified (⊥ dropped, duplicates removed, Σ* absorbing)."""
    flat: list[Constraint] = []
    for o in options:
        for q in (o.options if isinstance(o, Union) else (o,)):
            if isinstance(q, AnyStr):
                return AnyStr()
            if not isinstance(q, Bot) and q not in flat:
                flat.append(q)
    return Bot() if not flat else flat[0] if len(flat) == 1 else Union(tuple(flat))


def star(body: Constraint) -> Constraint:
    """φ*, simplified."""
    if isinstance(body, (Bot, Eps)):
        return Eps()
    if isinstance(body, (AnyStr, Star)):
        return body
    return Star(body)


def finite_strings(pattern: str, limit: int = 256) -> list[str] | None:
    """The strings matched by a regular expression, if they are finitely many (at most
    `limit`), else None. Handles literals, classes, alternation, groups and bounded repeats."""
    try:
        parsed = _sre_parse.parse(pattern)
    except re.error:
        return None
    C = _sre_constants

    def seq(items) -> list[str] | None:
        out = [""]
        for op, av in items:
            opts = node(op, av)
            if opts is None:
                return None
            out = [a + b for a in out for b in opts]
            if len(out) > limit:
                return None
        return out

    def node(op, av) -> list[str] | None:
        if op is C.LITERAL:
            return [chr(av)]
        if op is C.AT:
            return [""]
        if op is C.SUBPATTERN:
            return seq(av[-1])
        if op is C.BRANCH:
            out: list[str] = []
            for branch in av[1]:
                s = seq(branch)
                if s is None:
                    return None
                out += s
            return out
        if op is C.IN:
            chars: list[str] = []
            for o, a in av:
                if o is C.LITERAL:
                    chars.append(chr(a))
                elif o is C.RANGE and a[1] - a[0] < limit:
                    chars += [chr(c) for c in range(a[0], a[1] + 1)]
                else:
                    return None
            return chars
        if op in (C.MAX_REPEAT, C.MIN_REPEAT):
            lo, hi, sub = av
            if hi is C.MAXREPEAT or hi > 16:
                return None
            body = seq(sub)
            if body is None:
                return None
            out = []
            for k in range(lo, hi + 1):
                out += ["".join(t) for t in itertools.product(body, repeat=k)]
                if len(out) > limit:
                    return None
            return out
        return None

    out = seq(parsed)
    return None if out is None or len(out) > limit else _dedupe(out)


# ----------------------------------------------------------------------------
# Types (Section 3.3)
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Type:
    """A type: `Dyn`, `Bool`, or a user type Ty<ω, φ> with description ω and constraint φ
    (a regular expression; None for Σ*)."""
    name: str
    description: str
    pattern: str | None = None

    def constraint(self) -> Constraint:
        """C[τ]."""
        if self.pattern is None:
            return AnyStr()
        if self.name == "Bool":
            return Union((Str("true"), Str("false")))
        return Regex(_strip_anchors(self.pattern), self.name)

    def equivalent(self, other: "Type") -> bool:
        """τ1 ≡ τ2 iff C[τ1] ≡ C[τ2] (here: the same regular expression, or the same finite
        language)."""
        a, b = self.constraint(), other.constraint()
        if a.regex() == b.regex():
            return True
        sa, sb = a.strings(), b.strings()
        return sa is not None and sb is not None and set(sa) == set(sb)

    def __str__(self) -> str:
        return self.name


def _strip_anchors(pattern: str) -> str:
    if pattern.startswith("^"):
        pattern = pattern[1:]
    if pattern.endswith("$") and not pattern.endswith("\\$"):
        pattern = pattern[:-1]
    return pattern


def Ty(description: str, pattern: str | None = None, name: str | None = None) -> Type:
    """A user type Ty<ω, φ>, with φ a regular expression (None: any string)."""
    return Type(name or "Ty", description, pattern)


Dyn = Type("Dyn", "a value", None)
Bool = Type("Bool", "a boolean value", "true|false")
BUILTIN_TYPES = {"Dyn": Dyn, "Bool": Bool}


# ----------------------------------------------------------------------------
# Core syntax (Figure 5)
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Hole:
    """A placeholder {x} in a template."""
    name: str


@dataclass(frozen=True)
class Var:
    name: str

@dataclass(frozen=True)
class Lit:
    s: str

@dataclass(frozen=True)
class Template:
    parts: tuple  ## of strings and `Hole`s

    @property
    def holes(self) -> list[str]:
        return [p.name for p in self.parts if isinstance(p, Hole)]

@dataclass(frozen=True)
class BoolLit:
    value: bool

@dataclass(frozen=True)
class Not:
    e: Any

@dataclass(frozen=True)
class BinOp:
    op: str  ## "&&" or "||"
    left: Any
    right: Any

@dataclass(frozen=True)
class Reason:
    e: Any

@dataclass(frozen=True)
class Cast:
    e: Any
    ty: Type


@dataclass(frozen=True)
class Skip:
    line: int = field(default=0, compare=False)

@dataclass(frozen=True)
class Let:
    x: str
    e: Any
    line: int = field(default=0, compare=False)

@dataclass(frozen=True)
class Get:
    x: str
    ty: Type
    t: Template
    line: int = field(default=0, compare=False)

@dataclass(frozen=True)
class If:
    cond: Any
    then: Any
    else_: Any
    line: int = field(default=0, compare=False)

@dataclass(frozen=True)
class While:
    cond: Any
    body: Any
    line: int = field(default=0, compare=False)

@dataclass(frozen=True)
class Say:
    e: Any
    line: int = field(default=0, compare=False)

@dataclass(frozen=True)
class Seq:
    stmts: tuple
    line: int = field(default=0, compare=False)


def seq(stmts: list) -> Any:
    stmts = [s for s in stmts if not isinstance(s, Skip)]
    return Skip() if not stmts else stmts[0] if len(stmts) == 1 else Seq(tuple(stmts))


def _stmts(c) -> tuple:
    return c.stmts if isinstance(c, Seq) else () if isinstance(c, Skip) else (c,)


@dataclass
class Program:
    """An Imprompt program: its name, external variables (the function's parameters),
    user types, default inputs, and body (a statement)."""
    name: str
    params: list[str]
    body: Any
    types: dict[str, Type] = field(default_factory=dict)
    inputs: dict[str, str] = field(default_factory=dict)
    gamma: dict[str, Type] = field(default_factory=dict)  ## the type of each variable


def _quote(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


def show_expr(e) -> str:
    """An expression in Imprompt's concrete syntax."""
    if isinstance(e, Var):
        return e.name
    if isinstance(e, Lit):
        return _quote(e.s)
    if isinstance(e, Template):
        return _quote("".join(f"{{{p.name}}}" if isinstance(p, Hole) else p for p in e.parts))
    if isinstance(e, BoolLit):
        return "true" if e.value else "false"
    if isinstance(e, Not):
        inner = show_expr(e.e)
        return f"!{inner}" if isinstance(e.e, (Var, BoolLit)) else f"!({inner})"
    if isinstance(e, BinOp):
        return f"{_show_operand(e.left)} {e.op} {_show_operand(e.right)}"
    if isinstance(e, Reason):
        return f"reason {show_expr(e.e)}"
    if isinstance(e, Cast):
        return f"{show_expr(e.e)} as {e.ty}"
    raise TypeError(f"not an expression: {e!r}")


def _show_operand(e) -> str:
    s = show_expr(e)
    return f"({s})" if isinstance(e, (BinOp, Reason, Cast)) else s


def show(c, indent: int = 0) -> str:
    """A statement (or `Program`) in Imprompt's concrete syntax (as in Fig. 3)."""
    if isinstance(c, Program):
        types = [f"type {n} = Ty<{_quote(t.description)}, /{t.pattern}/>" for n, t in c.types.items()]
        return "\n".join(types + [show(c.body, indent)])
    pad = "    " * indent
    if isinstance(c, Seq):
        return "\n".join(show(s, indent) for s in c.stmts)
    if isinstance(c, Skip):
        return pad + "skip"
    if isinstance(c, Let):
        return f"{pad}let {c.x} = {show_expr(c.e)}"
    if isinstance(c, Get):
        return f"{pad}get {c.x}: {c.ty} from {show_expr(c.t)}"
    if isinstance(c, Say):
        return f"{pad}say {show_expr(c.e)}"
    if isinstance(c, If):
        out = f"{pad}if {show_expr(c.cond)} {{\n{show(c.then, indent + 1)}\n{pad}}}"
        if not isinstance(c.else_, Skip):
            out += f" else {{\n{show(c.else_, indent + 1)}\n{pad}}}"
        return out
    if isinstance(c, While):
        return f"{pad}while {show_expr(c.cond)} {{\n{show(c.body, indent + 1)}\n{pad}}}"
    raise TypeError(f"not a statement: {c!r}")


# ----------------------------------------------------------------------------
# Frontend: Python syntax -> core syntax
# ----------------------------------------------------------------------------

PLACEHOLDER = re.compile(r"\{([A-Za-z_]\w*)\}")
MODULE_PREFIXES = {"ip", "imprompt"}  ## `ip.reason(...)`, `ip.true` as in the paper's Fig. 27


def parse_template(s: str):
    """A string constant: a `Template` if it has {x} placeholders, else a `Lit`."""
    parts: list = []
    pos = 0
    for m in PLACEHOLDER.finditer(s):
        if m.start() > pos:
            parts.append(s[pos:m.start()])
        parts.append(Hole(m.group(1)))
        pos = m.end()
    if pos < len(s):
        parts.append(s[pos:])
    return Template(tuple(parts)) if any(isinstance(p, Hole) for p in parts) else Lit(s)


class Frontend:
    """Translates the body of a Python function into an Imprompt `Program`."""

    def __init__(self, types: dict[str, Type] | None = None):
        self.types: dict[str, Type] = {**BUILTIN_TYPES, **(types or {})}
        self.user_types: dict[str, Type] = dict(types or {})
        self.inputs: dict[str, str] = {}

    def error(self, node, message: str):
        return ImpromptSyntaxError(f"line {getattr(node, 'lineno', '?')}: {message}")

    def program(self, fn: ast.FunctionDef) -> Program:
        params = [a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs]
        body = self.block(fn.body, top=True)
        return Program(fn.name, params, body, self.user_types, self.inputs)

    def block(self, stmts: list[ast.stmt], top: bool = False):
        out = []
        pending_get: tuple | None = None  ## `x = get(T)` waiting for its `infer(...)`
        for k, node in enumerate(stmts):
            if pending_get is not None:
                x, ty, line = pending_get
                call = node.value if isinstance(node, ast.Expr) else None
                if not (isinstance(call, ast.Call) and self.fname(call) == "infer" and len(call.args) == 1):
                    raise self.error(node, f"`{x} = get(...)` must be followed by `infer(\"...{{{x}}}...\")`")
                out.append(Get(x, ty, self.template(call.args[0]), line))
                pending_get = None
                continue
            if k == 0 and top and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) \
                    and isinstance(node.value.value, str):
                continue  ## docstring
            stmt = self.stmt(node)
            if isinstance(stmt, tuple):  ## a pending get
                pending_get = stmt
            elif stmt is not None:
                out.append(stmt)
        if pending_get is not None:
            raise self.error(stmts[-1], f"`{pending_get[0]} = get(...)` must be followed by `infer(...)`")
        return seq(out)

    def fname(self, call: ast.Call) -> str | None:
        f = call.func
        if isinstance(f, ast.Name):
            return f.id
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in MODULE_PREFIXES:
            return f.attr
        return None

    def stmt(self, node: ast.stmt):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Pass):
            return Skip(line)
        if isinstance(node, ast.Expr):
            call = node.value
            name = self.fname(call) if isinstance(call, ast.Call) else None
            if name == "say":
                if len(call.args) != 1:
                    raise self.error(node, "say takes one expression")
                return Say(self.expr(call.args[0]), line)
            if name == "inputs":
                for kw in call.keywords:
                    self.inputs[kw.arg] = _to_text(ast.literal_eval(kw.value))
                return None
            if name in ("reason", "cast"):  ## a reason whose answer is discarded
                return Let("_", self.expr(call), line)
            raise self.error(node, "expected say(...), or an assignment (an expression's value must be bound)")
        if isinstance(node, ast.Assign):
            if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                raise self.error(node, "assign to one variable")
            x = node.targets[0].id
            value = node.value
            name = self.fname(value) if isinstance(value, ast.Call) else None
            if name == "Ty":  ## a type declaration
                args = [ast.literal_eval(a) for a in value.args]
                kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in value.keywords}
                ty = Ty(*args, **kwargs, name=x) if "name" not in kwargs else Ty(*args, **kwargs)
                self.types[x] = self.user_types[x] = ty
                return None
            if name == "get":
                ty = self.type(value.args[0]) if value.args else Dyn
                if len(value.args) == 1:
                    return (x, ty, line)
                if len(value.args) != 2:
                    raise self.error(node, "get(τ, template)")
                return Get(x, ty, self.template(value.args[1]), line)
            return Let(x, self.expr(value), line)
        if isinstance(node, ast.If):
            return If(self.expr(node.test), self.block(node.body), self.block(node.orelse) if node.orelse else Skip(), line)
        if isinstance(node, ast.While):
            if node.orelse:
                raise self.error(node, "while ... else is not Imprompt")
            return While(self.expr(node.test), self.block(node.body), line)
        if isinstance(node, ast.Return):
            raise self.error(node, "Imprompt programs output with say(...), not return")
        raise self.error(node, f"{type(node).__name__} is not an Imprompt statement")

    def template(self, node) -> Template:
        t = self.expr(node)
        if isinstance(t, Lit):
            raise self.error(node, "a template needs at least one {x} placeholder")
        if not isinstance(t, Template):
            raise self.error(node, "expected a template string")
        return t

    def type(self, node) -> Type:
        if isinstance(node, ast.Call) and self.fname(node) == "Ty":  ## an inline type
            args = [ast.literal_eval(a) for a in node.args]
            kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}
            return Ty(*args, **kwargs)
        if isinstance(node, ast.Call) and not node.args and not node.keywords:
            node = node.func  ## `T()` as in Imprompt-Py
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in MODULE_PREFIXES:
            node = ast.Name(node.attr)
        if isinstance(node, ast.Name) and node.id in self.types:
            return self.types[node.id]
        raise self.error(node, f"unknown type {ast.unparse(node)} (declare it with `T = Ty(\"description\", r\"regex\")`)")

    def expr(self, node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return BoolLit(node.value)
            if isinstance(node.value, str):
                return parse_template(node.value)
            raise self.error(node, f"{node.value!r}: Imprompt values are strings and Booleans")
        if isinstance(node, ast.JoinedStr):
            parts: list = []
            for v in node.values:
                if isinstance(v, ast.Constant):
                    parts.append(v.value)
                elif isinstance(v, ast.FormattedValue) and isinstance(v.value, ast.Name) and v.format_spec is None:
                    parts.append(Hole(v.value.id))
                else:
                    raise self.error(node, "f-string placeholders must be variables")
            return Template(tuple(parts)) if any(isinstance(p, Hole) for p in parts) else Lit("".join(parts))
        if isinstance(node, ast.Name):
            return Var(node.id)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in MODULE_PREFIXES \
                and node.attr in ("true", "false"):
            return BoolLit(node.attr == "true")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return Not(self.expr(node.operand))
        if isinstance(node, ast.BoolOp):
            op = "&&" if isinstance(node.op, ast.And) else "||"
            values = [self.expr(v) for v in node.values]
            out = values[0]
            for v in values[1:]:
                out = BinOp(op, out, v)
            return out
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            return Cast(self.expr(node.left), self.type(node.right))
        if isinstance(node, ast.Call):
            name = self.fname(node)
            if name == "reason" and len(node.args) == 1:
                return Reason(self.expr(node.args[0]))
            if name == "cast" and len(node.args) == 2:
                return Cast(self.expr(node.args[0]), self.type(node.args[1]))
            if name == "lit" and len(node.args) == 1:
                return Lit(ast.literal_eval(node.args[0]))
        raise self.error(node, f"{ast.unparse(node)} is not an Imprompt expression")


def _to_text(v) -> str:
    """An input value as a string (lists are joined with commas)."""
    if isinstance(v, str):
        return v
    if isinstance(v, (list, tuple)):
        return ", ".join(map(str, v))
    return str(v)


# ----------------------------------------------------------------------------
# Type checking (Figures 6 and 7)
# ----------------------------------------------------------------------------

def typeof(e, gamma: dict[str, Type], external: set[str], line: int = 0) -> Type:
    """Γ ⊢ e : τ."""
    def err(msg):
        return ImpromptTypeError(f"line {line}: {msg}")
    if isinstance(e, Var):
        if e.name in gamma:
            return gamma[e.name]
        if e.name in external:
            return Dyn
        raise err(f"{e.name} is not bound")
    if isinstance(e, Lit):
        return Dyn
    if isinstance(e, Template):
        for x in e.holes:
            if x not in gamma and x not in external:
                raise err(f"the template mentions {{{x}}}, which is not bound")
        return Dyn
    if isinstance(e, BoolLit):
        return Bool
    if isinstance(e, Not):
        if typeof(e.e, gamma, external, line) is not Bool and not typeof(e.e, gamma, external, line).equivalent(Bool):
            raise err(f"{show_expr(e.e)} is not boolean")
        return Bool
    if isinstance(e, BinOp):
        for side in (e.left, e.right):
            if not typeof(side, gamma, external, line).equivalent(Bool):
                raise err(f"{show_expr(side)} is not boolean")
        return Bool
    if isinstance(e, Reason):
        typeof(e.e, gamma, external, line)
        return Dyn
    if isinstance(e, Cast):
        typeof(e.e, gamma, external, line)
        return e.ty
    raise err(f"not an expression: {e!r}")


def check(c, gamma: dict[str, Type], external: set[str], types: dict[str, Type]) -> dict[str, Type]:
    """Γ ⊢ c ⊣ Γ'. `types` collects the type of every variable (for `typeof(x)` in C-While)."""
    line = getattr(c, "line", 0)

    def bind(x: str, tau: Type) -> dict[str, Type]:
        if x == "_":
            return gamma
        if x in gamma:  ## T-Let-2
            if not gamma[x].equivalent(tau):
                raise ImpromptTypeError(f"line {line}: {x} has type {gamma[x]}, not {tau}")
            return gamma
        if x in types and not types[x].equivalent(tau):
            raise ImpromptTypeError(f"line {line}: {x} is bound elsewhere with type {types[x]}, not {tau}")
        types[x] = tau
        return {**gamma, x: tau}  ## T-Let

    if isinstance(c, Skip):
        return gamma
    if isinstance(c, Let):
        return bind(c.x, typeof(c.e, gamma, external, line))
    if isinstance(c, Get):
        if c.x not in c.t.holes:
            raise ImpromptTypeError(f"line {line}: the template of get {c.x} must contain the hole {{{c.x}}}")
        for x in c.t.holes:  ## the other placeholders must be bound
            if x != c.x and x not in gamma and x not in external:
                raise ImpromptTypeError(f"line {line}: the template mentions {{{x}}}, which is not bound")
        if c.x in gamma:
            raise ImpromptTypeError(f"line {line}: get binds a fresh variable, and {c.x} is already bound")
        return bind(c.x, c.ty)
    if isinstance(c, Say):
        typeof(c.e, gamma, external, line)
        return gamma
    if isinstance(c, Seq):
        for s in c.stmts:
            gamma = check(s, gamma, external, types)
        return gamma
    if isinstance(c, If):
        if not typeof(c.cond, gamma, external, line).equivalent(Bool):
            raise ImpromptTypeError(f"line {line}: {show_expr(c.cond)} is not boolean")
        g1 = check(c.then, gamma, external, types)
        g2 = check(c.else_, gamma, external, types)
        ## T-If gives Γ; we also keep the variables bound in both branches
        both = {x: t for x, t in g1.items() if x not in gamma and x in g2 and g2[x].equivalent(t)}
        return {**gamma, **both}
    if isinstance(c, While):
        if not typeof(c.cond, gamma, external, line).equivalent(Bool):
            raise ImpromptTypeError(f"line {line}: {show_expr(c.cond)} is not boolean")
        check(c.body, gamma, external, types)
        return gamma
    raise ImpromptTypeError(f"not a statement: {c!r}")


def typecheck(program: Program) -> dict[str, Type]:
    """Type checks the program, and returns the type of each variable."""
    types: dict[str, Type] = {}
    check(program.body, {}, set(program.params), types)
    program.gamma = types
    return types


# ----------------------------------------------------------------------------
# Baseline compilation (Section 4): prompt ⟦P⟧σ and constraint C[P]
# ----------------------------------------------------------------------------

BASELINE_PREAMBLE = (
    "You are executing a program written with XML-like tags. Follow its control flow step by "
    "step, and respond with exactly the text of its <output> statements, in order, and nothing else.\n\n"
)


def render_type(ty: Type) -> str:
    """⟦τ⟧ (Fig. 11)."""
    return ty.description


def render_expr(e) -> str:
    """⟦e⟧ (Fig. 12)."""
    if isinstance(e, Var):
        return f'<var name="{e.name}"/>'
    if isinstance(e, Lit):
        return e.s
    if isinstance(e, Template):
        return "".join(f'<var name="{p.name}"/>' if isinstance(p, Hole) else p for p in e.parts)
    if isinstance(e, BoolLit):
        return f"<bool>{'true' if e.value else 'false'}</bool>"
    if isinstance(e, Not):
        return f"{render_expr(e.e)} is false"
    if isinstance(e, BinOp):
        return f"{render_expr(e.left)} {'and' if e.op == '&&' else 'or'} {render_expr(e.right)}"
    if isinstance(e, Reason):
        return f"<reason>{render_expr(e.e)}</reason>"
    if isinstance(e, Cast):
        return f'<convert format="{render_type(e.ty)}">{render_expr(e.e)}</convert>'
    raise TypeError(f"not an expression: {e!r}")


def render(c) -> str:
    """⟦c⟧ (Fig. 13)."""
    if isinstance(c, Skip):
        return ""
    if isinstance(c, Let):
        return f'<set var="{c.x}">{render_expr(c.e)}</set>'
    if isinstance(c, Get):
        return f'<generate var="{c.x}" format="{render_type(c.ty)}"><source>{render_expr(c.t)}</source></generate>'
    if isinstance(c, If):
        return (f"<if><condition>{render_expr(c.cond)}</condition>"
                f"<then>{render(c.then)}</then><else>{render(c.else_)}</else></if>")
    if isinstance(c, While):
        return f"<while><condition>{render_expr(c.cond)}</condition><body>{render(c.body)}</body></while>"
    if isinstance(c, Say):
        return f"<output>{render_expr(c.e)}</output>"
    if isinstance(c, Seq):
        return "\n".join(render(s) for s in c.stmts)
    raise TypeError(f"not a statement: {c!r}")


def substitute(prompt: str, sigma: dict[str, str]) -> str:
    """⟦P⟧σ: the external variables' placeholders replaced by their values."""
    for x, v in sigma.items():
        prompt = prompt.replace(f'<var name="{x}"/>', v)
    return prompt


def expr_constraint(e, delta: dict[str, Constraint], sigma: dict[str, str], gamma: dict[str, Type]) -> Constraint:
    """Δ ⊢ e ⇝ φ (Fig. 15)."""
    if isinstance(e, Lit):
        return Str(e.s)                                                     # E-Str
    if isinstance(e, (Var, Hole)):
        x = e.name
        if x in delta:
            return delta[x]                                                 # E-Var
        if x in sigma:
            return Str(sigma[x])                                            # E-Var-Ext
        return gamma.get(x, Dyn).constraint()
    if isinstance(e, Template):                                             # E-Tmpl
        return concat(*(Str(p) if isinstance(p, str) else expr_constraint(p, delta, sigma, gamma) for p in e.parts))
    if isinstance(e, BoolLit):
        return Str("true" if e.value else "false")                          # E-True, E-False
    if isinstance(e, (Not, BinOp)):
        return Bool.constraint()                                            # E-Not, E-BOp
    if isinstance(e, Reason):
        return Dyn.constraint()                                             # E-Reason
    if isinstance(e, Cast):
        return e.ty.constraint()                                            # E-Cast
    raise TypeError(f"not an expression: {e!r}")


def modified(c) -> set[str]:
    """mv(c) (Fig. 17)."""
    if isinstance(c, (Let, Get)):
        return {c.x}
    if isinstance(c, Seq):
        return set().union(*(modified(s) for s in c.stmts))
    if isinstance(c, If):
        return modified(c.then) | modified(c.else_)
    if isinstance(c, While):
        return modified(c.body)
    return set()


def join(d1: dict, d2: dict) -> dict:
    """Δ1 ⊔ Δ2."""
    return {**d1, **d2, **{x: union(d1[x], d2[x]) for x in d1.keys() & d2.keys()}}


def stmt_constraint(c, delta: dict, sigma: dict, gamma: dict) -> tuple[Constraint, dict]:
    """Δ ⊢ c ⇝ φ ⊣ Δ' (Fig. 16), with ε (not ⊥) for statements that output nothing."""
    if isinstance(c, Skip):
        return Eps(), delta                                                 # C-Skip
    if isinstance(c, Let):
        return Eps(), {**delta, c.x: expr_constraint(c.e, delta, sigma, gamma)}  # C-Let
    if isinstance(c, Get):
        return Eps(), {**delta, c.x: c.ty.constraint()}                     # C-Get
    if isinstance(c, Say):
        return expr_constraint(c.e, delta, sigma, gamma), delta             # C-Say
    if isinstance(c, Seq):                                                  # C-Seq
        phis = []
        for s in c.stmts:
            phi, delta = stmt_constraint(s, delta, sigma, gamma)
            phis.append(phi)
        return concat(*phis), delta
    if isinstance(c, If):                                                   # C-If
        p1, d1 = stmt_constraint(c.then, delta, sigma, gamma)
        p2, d2 = stmt_constraint(c.else_, delta, sigma, gamma)
        return union(p1, p2), join(d1, d2)
    if isinstance(c, While):                                                # C-While
        widened = {**delta, **{x: gamma.get(x, Dyn).constraint() for x in modified(c.body)}}
        phi, _ = stmt_constraint(c.body, widened, sigma, gamma)
        return star(phi), widened
    raise TypeError(f"not a statement: {c!r}")


# ----------------------------------------------------------------------------
# Stepwise compilation (Section 5): Imprompt-IR (Fig. 19) and its machine (Fig. 22)
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class IPost: pass
@dataclass(frozen=True)
class IGen: pass
@dataclass(frozen=True)
class ICGen:
    ty: Type
@dataclass(frozen=True)
class IPush:
    s: str
@dataclass(frozen=True)
class ILookup:
    x: str
@dataclass(frozen=True)
class IPop:
    x: str
@dataclass(frozen=True)
class IDup: pass
@dataclass(frozen=True)
class IPrint: pass
@dataclass(frozen=True)
class ICat: pass
@dataclass(frozen=True)
class ITemplate:
    t: Template
@dataclass(frozen=True)
class IAnd: pass
@dataclass(frozen=True)
class IOr: pass
@dataclass(frozen=True)
class INot: pass
@dataclass(frozen=True)
class ISeq:
    items: tuple
@dataclass(frozen=True)
class IBr:
    then: Any
    else_: Any
@dataclass(frozen=True)
class IWhile:
    cond: Any
    body: Any
@dataclass(frozen=True)
class INop: pass


def iseq(*items) -> Any:
    flat = []
    for i in items:
        flat += list(i.items) if isinstance(i, ISeq) else [] if isinstance(i, INop) else [i]
    return INop() if not flat else flat[0] if len(flat) == 1 else ISeq(tuple(flat))


def compile_expr(e) -> Any:
    """⟦e⟧ : Expr → IR (Fig. 20)."""
    if isinstance(e, Var):
        return ILookup(e.name)
    if isinstance(e, Lit):
        return IPush(e.s)
    if isinstance(e, Template):
        parts = [ILookup(p.name) if isinstance(p, Hole) else IPush(p) for p in e.parts]
        out = parts[0]
        for p in parts[1:]:
            out = iseq(out, p, ICat())
        return out
    if isinstance(e, BoolLit):
        return IPush("true" if e.value else "false")
    if isinstance(e, Not):
        return iseq(compile_expr(e.e), INot())
    if isinstance(e, BinOp):
        return iseq(compile_expr(e.left), compile_expr(e.right), IAnd() if e.op == "&&" else IOr())
    if isinstance(e, Reason):
        return iseq(compile_expr(e.e), IPost(), IGen())
    if isinstance(e, Cast):  ## ⟦reason e as τ⟧ = ⟦e⟧; post; cgen τ
        inner = e.e.e if isinstance(e.e, Reason) else e.e
        return iseq(compile_expr(inner), IPost(), ICGen(e.ty))
    raise TypeError(f"not an expression: {e!r}")


def compile_stmt(c) -> Any:
    """⟦c⟧ : Stmt → IR (Fig. 21)."""
    if isinstance(c, Skip):
        return INop()
    if isinstance(c, Let):
        return iseq(compile_expr(c.e), IPop(c.x))
    if isinstance(c, Get):
        return iseq(ITemplate(c.t), IPost(), ICGen(c.ty), IPop(c.x))
    if isinstance(c, Say):
        return iseq(compile_expr(c.e), IPrint())
    if isinstance(c, If):
        return iseq(compile_expr(c.cond), IBr(compile_stmt(c.then), compile_stmt(c.else_)))
    if isinstance(c, While):
        return IWhile(compile_expr(c.cond), compile_stmt(c.body))
    if isinstance(c, Seq):
        return iseq(*(compile_stmt(s) for s in c.stmts))
    raise TypeError(f"not a statement: {c!r}")


def show_instr(i) -> str:
    """A primitive instruction, as text."""
    if isinstance(i, ICGen):
        return f"cgen {i.ty}"
    if isinstance(i, IPush):
        return f"push {_quote(i.s)}"
    if isinstance(i, (ILookup, IPop)):
        return f"{'lookup' if isinstance(i, ILookup) else 'pop'} {i.x}"
    if isinstance(i, ITemplate):
        return f"template {show_expr(i.t)}"
    return type(i).__name__[1:].lower()


def show_ir(ir, indent: int = 0) -> str:
    """An IR program, one instruction per line."""
    pad = "  " * indent
    if isinstance(ir, ISeq):
        return "\n".join(show_ir(i, indent) for i in ir.items)
    if isinstance(ir, IBr):
        return f"{pad}br\n{pad}  then:\n{show_ir(ir.then, indent + 2)}\n{pad}  else:\n{show_ir(ir.else_, indent + 2)}"
    if isinstance(ir, IWhile):
        return f"{pad}while\n{pad}  cond:\n{show_ir(ir.cond, indent + 2)}\n{pad}  body:\n{show_ir(ir.body, indent + 2)}"
    return pad + show_instr(ir)


def _truth(s: str) -> bool:
    v = s.strip()
    if v not in ("true", "false"):
        raise ImpromptRuntimeError(f"expected a Boolean (true or false), got {s!r}")
    return v == "true"


@dataclass
class Step:
    """One transition ⟨ρ, π, S, ir⟩ --ℓ--> ⟨ρ', π', S', ir'⟩ of the machine."""
    instr: str
    stack: tuple   ## S' (top first)
    label: str     ## ℓ, the printed string ("" for ε)
    value: str = ""  ## the string the step moved: posted, decoded, pushed, bound, or printed


@dataclass
class Result:
    """The observable behaviour of a run: its outputs (ℓ labels), with the prompt history
    π, the environment ρ, and (stepwise) the trace of transitions, or (baseline) the prompt
    and constraint."""
    strategy: str
    outputs: list[str]
    history: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    trace: list[Step] = field(default_factory=list)
    prompt: str | None = None
    constraint: Constraint | None = None

    @property
    def output(self) -> str:
        return "".join(self.outputs)

    def __str__(self) -> str:
        return self.output

    def __repr__(self) -> str:
        return f"Result({self.strategy}, output={self.output!r}, lm_calls={self.lm_calls})"

    @property
    def lm_calls(self) -> int:
        if self.strategy == "baseline":
            return 1
        return sum(1 for s in self.trace if s.instr == "gen" or s.instr.startswith("cgen"))


class Machine:
    """The labelled transition system of Fig. 22: runs Imprompt-IR with an environment ρ,
    a prompt history π (the list of posted prompts), and a value stack S.

    `decode(prompt, constraint)` is decode(D[π], φ): by default, the LM's `generate`.
    """

    def __init__(self, ir, sigma: dict[str, str], lm: "LM | None" = None, sep: str = "\n\n",
                 decode: Callable | None = None, max_steps: int = 100_000, check: bool = True):
        if decode is None and lm is None:
            raise ImpromptRuntimeError("the stepwise machine needs an LM (`lm=`)")
        self.ir = ir
        self.sigma = sigma
        self.decode = decode or lm.generate
        self.sep = sep
        self.max_steps = max_steps
        self.check = check

    def run(self) -> Result:
        rho: dict[str, str] = {}
        pi: list[str] = []
        stack: list[str] = []  ## top at the end
        trace: list[Step] = []
        outputs: list[str] = []
        pending = [self.ir]  ## the continuation, next instruction at the end

        def lookup(x):
            if x in rho:
                return rho[x]
            if x in self.sigma:
                return self.sigma[x]
            raise ImpromptRuntimeError(f"{x} is not bound")

        steps = 0
        while pending:
            steps += 1
            if steps > self.max_steps:
                raise ImpromptRuntimeError(f"more than {self.max_steps} steps (a non-terminating while?)")
            i = pending.pop()
            label = value = ""
            if isinstance(i, ISeq):                                          # I-Seq
                pending.extend(reversed(i.items))
                continue
            if isinstance(i, INop):                                          # I-Nop
                continue
            if isinstance(i, IWhile):                                        # I-While
                pending.append(IBr(iseq(i.body, i), INop()))
                pending.append(i.cond)
                trace.append(Step("while", tuple(reversed(stack)), ""))
                continue
            if isinstance(i, IBr):                                           # I-Branch-T/F
                value = stack.pop()
                pending.append(i.then if _truth(value) else i.else_)
            elif isinstance(i, IPost):                                       # I-Post
                value = stack.pop()
                pi.append(value)
            elif isinstance(i, (IGen, ICGen)):                               # I-Gen, I-Cgen
                constraint = i.ty.constraint() if isinstance(i, ICGen) else None
                s = self.decode(self.sep.join(pi), constraint)
                if self.check and constraint is not None and not constraint.matches(s):
                    raise ImpromptRuntimeError(f"the LM's answer {s!r} does not satisfy C[{i.ty}] = {constraint}")
                stack.append(s)
            elif isinstance(i, IPush):                                       # I-Push
                stack.append(i.s)
            elif isinstance(i, ILookup):                                     # I-Lookup
                stack.append(lookup(i.x))
            elif isinstance(i, IPop):                                        # I-Pop
                value = rho[i.x] = stack.pop()
            elif isinstance(i, IDup):                                        # I-Dup
                stack.append(stack[-1])
            elif isinstance(i, IPrint):                                      # I-Print
                label = value = stack.pop()
                outputs.append(label)
            elif isinstance(i, ICat):                                        # I-Cat
                s2, s1 = stack.pop(), stack.pop()
                stack.append(s1 + s2)
            elif isinstance(i, ITemplate):                                   # I-Template
                stack.append("".join(
                    p if isinstance(p, str) else rho.get(p.name, self.sigma.get(p.name, "{" + p.name + "}"))
                    for p in i.t.parts))
            elif isinstance(i, (IAnd, IOr)):                                 # I-And, I-Or
                s2, s1 = _truth(stack.pop()), _truth(stack.pop())
                v = (s1 and s2) if isinstance(i, IAnd) else (s1 or s2)
                stack.append("true" if v else "false")
            elif isinstance(i, INot):                                        # I-Not
                stack.append("false" if _truth(stack.pop()) else "true")
            else:
                raise ImpromptRuntimeError(f"unknown instruction {i!r}")
            if not value and stack and not isinstance(i, (IBr, IPost, IPop, IPrint)):
                value = stack[-1]  ## what the step pushed
            trace.append(Step("br" if isinstance(i, IBr) else show_instr(i), tuple(reversed(stack)), label, value))

        return Result("stepwise", outputs, pi, rho, trace)


# ----------------------------------------------------------------------------
# Language models: decode(D[π], φ)
# ----------------------------------------------------------------------------

class LM:
    """A language model, as the decoding function decode(D[π], φ) of the paper.

    Subclasses implement `distribution(prompt, candidates)`, the probability with which
    constrained decoding produces each string of a finite constraint, and `complete(prompt,
    constraint)`, decoding under an infinite (or no) constraint. `generate` dispatches: a finite
    constraint is decoded from its distribution (the most likely string if `greedy`, else a
    sample). Every call is logged in `calls`.
    """

    def __init__(self, greedy: bool = True, seed: int | None = None):
        self.greedy = greedy
        self.rng = random.Random(seed)
        self.calls: list[dict] = []

    def distribution(self, prompt: str, candidates: list[str]) -> dict[str, float]:
        raise NotImplementedError

    def complete(self, prompt: str, constraint: Constraint | None) -> str:
        raise NotImplementedError

    def generate(self, prompt: str, constraint: Constraint | None = None) -> str:
        values = constraint.strings() if constraint is not None else None
        if values is not None:
            dist = self.distribution(prompt, values)
            if self.greedy:
                out = max(dist, key=dist.get)
            else:
                out = self.rng.choices(list(dist), weights=list(dist.values()))[0]
        else:
            out = self.complete(prompt, constraint)
        self.calls.append({"prompt": prompt, "constraint": None if constraint is None else str(constraint),
                           "response": out})
        return out


class MockLM(LM):
    """A scripted LM, for testing and for sketching programs without a model.

    `rules` is a list of (pattern, response): the rule used for a prompt is the one whose
    pattern (a regular expression) matches *latest* in the prompt, i.e. the most recently
    posted question. A response is a string, a distribution {string: probability} (used for
    finite constraints, or sampled from), or a function of (prompt, constraint) returning either.
    Without a matching rule, finite constraints are uniform and other answers are `default`.
    """

    def __init__(self, rules: list[tuple[str, Any]] | dict | None = None, default: str = "",
                 greedy: bool = True, seed: int | None = None):
        super().__init__(greedy, seed)
        self.rules = list(rules.items()) if isinstance(rules, dict) else list(rules or [])
        self.default = default

    def respond(self, prompt: str, constraint: Constraint | None):
        best, best_end = None, -1
        for pattern, response in self.rules:
            ends = [m.end() for m in re.finditer(pattern, prompt, re.DOTALL)]
            if ends and ends[-1] > best_end:
                best, best_end = response, ends[-1]
        if callable(best):
            best = best(prompt, constraint)
        return best

    def distribution(self, prompt, candidates):
        r = self.respond(prompt, None)
        if r is None:
            return {c: 1 / len(candidates) for c in candidates}
        if isinstance(r, str):
            if r not in candidates:
                raise ImpromptRuntimeError(f"the scripted answer {r!r} is not one of {candidates}")
            return {c: float(c == r) for c in candidates}
        total = sum(r.get(c, 0.0) for c in candidates)
        if total <= 0:
            raise ImpromptRuntimeError(f"the scripted distribution {r} gives no weight to {candidates}")
        return {c: r.get(c, 0.0) / total for c in candidates}

    def complete(self, prompt, constraint):
        r = self.respond(prompt, constraint)
        if r is None:
            return self.default
        if isinstance(r, dict):
            if self.greedy:
                return max(r, key=r.get)
            return self.rng.choices(list(r), weights=list(r.values()))[0]
        return r


class HFLM(LM):
    """A Hugging Face `transformers` causal LM, with constrained decoding.

    - For a finite constraint, `distribution` is exact for token-by-token constrained decoding:
      the candidates (each followed by end-of-sequence) form a token trie, and at each step the
      next-token distribution is renormalized over the tokens the trie allows.
    - For Σ*, `complete` decodes freely (up to `max_new_tokens`).
    - For an infinite regular constraint, `complete` decodes greedily among the `top_k` most
      likely tokens that keep the text a prefix of the language (with the `regex` package's
      partial matching), and stops at end-of-sequence once the text is in the language.

    With `chat=True`, the prompt π is the single user turn of the model's chat template.
    """

    def __init__(self, model: str = "HuggingFaceTB/SmolLM2-135M-Instruct", chat: bool = True,
                 max_new_tokens: int = 48, top_k: int = 200, greedy: bool = True,
                 seed: int | None = None, device: str = "cpu", system: str | None = None):
        super().__init__(greedy, seed)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.name = model
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model).to(device).eval()
        self.device = device
        self.chat = chat and self.tokenizer.chat_template is not None
        self.system = system
        self.max_new_tokens = max_new_tokens
        self.top_k = top_k
        self.eos = self.tokenizer.eos_token_id

    def prompt_ids(self, prompt: str) -> list[int]:
        if self.chat:
            messages = ([{"role": "system", "content": self.system}] if self.system else []) + \
                       [{"role": "user", "content": prompt}]
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            return self.tokenizer(text, add_special_tokens=False)["input_ids"]
        return self.tokenizer(prompt)["input_ids"]

    def logprobs(self, ids: list[int]):
        with self.torch.no_grad():
            out = self.model(self.torch.tensor([ids], device=self.device))
        return self.torch.log_softmax(out.logits[0].float(), dim=-1)

    def distribution(self, prompt, candidates):
        base = self.prompt_ids(prompt)
        seqs = {c: self.tokenizer(c, add_special_tokens=False)["input_ids"] + [self.eos] for c in candidates}
        allowed: dict[tuple, set[int]] = {}  ## trie: prefix -> allowed next tokens
        for toks in seqs.values():
            for k in range(len(toks)):
                allowed.setdefault(tuple(toks[:k]), set()).add(toks[k])
        scores = {}
        for c, toks in seqs.items():
            lp = self.logprobs(base + toks[:-1])
            total = 0.0
            for k, tok in enumerate(toks):
                row = lp[len(base) - 1 + k]
                options = sorted(allowed[tuple(toks[:k])])
                if len(options) > 1:  ## renormalize over the allowed tokens
                    total += float(row[tok] - self.torch.logsumexp(row[options], dim=0))
            scores[c] = total
        z = max(scores.values())
        weights = {c: math.exp(s - z) for c, s in scores.items()}
        norm = sum(weights.values())
        return {c: w / norm for c, w in weights.items()}

    def complete(self, prompt, constraint):
        ids = self.prompt_ids(prompt)
        if constraint is None or isinstance(constraint, AnyStr):
            with self.torch.no_grad():
                out = self.model.generate(
                    self.torch.tensor([ids], device=self.device), max_new_tokens=self.max_new_tokens,
                    do_sample=not self.greedy, pad_token_id=self.eos)
            return self.tokenizer.decode(out[0][len(ids):], skip_special_tokens=True).strip()
        import regex  ## partial matching
        pattern = regex.compile(constraint.regex(), regex.DOTALL)
        generated: list[int] = []
        text = ""
        for _ in range(self.max_new_tokens):
            lp = self.logprobs(ids + generated)[-1]
            for tok in self.torch.topk(lp, self.top_k).indices.tolist():
                if tok == self.eos:
                    if pattern.fullmatch(text):
                        return text
                    continue
                candidate = self.tokenizer.decode(generated + [tok], skip_special_tokens=True)
                if pattern.fullmatch(candidate, partial=True):
                    generated.append(tok)
                    text = candidate
                    break
            else:
                break
        if pattern.fullmatch(text):
            return text
        raise ImpromptRuntimeError(f"constrained decoding under {constraint} found no answer (got {text!r})")


# ----------------------------------------------------------------------------
# The tree of stepwise runs, and its solver
# ----------------------------------------------------------------------------

class _Branch(Exception):
    def __init__(self, values, dist):
        self.values, self.dist = values, dist


@dataclass
class Path:
    """One run of the stepwise machine: the answers chosen at each finite cast (with their
    probabilities), its outputs, and its probability."""
    choices: tuple   ## of (node id, value, probability)
    output: str
    result: Result

    @property
    def probability(self) -> float:
        return math.prod(p for _, _, p in self.choices)


def enumerate_runs(ir, sigma: dict[str, str], lm: LM, sep: str = "\n\n", max_runs: int = 10_000) -> tuple[list[Path], dict]:
    """All runs of the stepwise machine, branching at each decoding under a finite constraint
    (with the LM's probabilities) and decoding the others once (greedily, cached).

    Returns the runs and the choice nodes {node id: {"prompt", "values", "dist"}}.
    """
    complete_cache: dict = {}
    dist_cache: dict = {}
    nodes: dict[tuple, int] = {}
    info: dict[int, dict] = {}

    def run(prefix: tuple):
        k = 0

        def decode(prompt, constraint):
            nonlocal k
            values = constraint.strings() if constraint is not None else None
            if values is None:
                key = (prompt, None if constraint is None else constraint.regex())
                if key not in complete_cache:
                    greedy, lm.greedy = lm.greedy, True
                    try:
                        complete_cache[key] = lm.complete(prompt, constraint)
                    finally:
                        lm.greedy = greedy
                return complete_cache[key]
            if k < len(prefix):
                v = prefix[k]
                k += 1
                return v
            key = (prompt, tuple(values))
            if key not in dist_cache:
                dist_cache[key] = lm.distribution(prompt, values)
            raise _Branch(values, dist_cache[key] | {"__prompt__": prompt})

        return Machine(ir, sigma, decode=decode, sep=sep).run()

    paths: list[Path] = []
    todo = [()]  ## prefixes of choices
    while todo:
        prefix = todo.pop()
        try:
            result = run(prefix)
        except _Branch as b:
            prompt = b.dist.pop("__prompt__")
            if prefix not in nodes:
                nodes[prefix] = len(nodes)
                info[nodes[prefix]] = {"prompt": prompt, "values": b.values, "dist": dict(b.dist)}
            for v in reversed(b.values):
                if b.dist.get(v, 0.0) > 0.0:
                    todo.append(prefix + (v,))
            continue
        choices = tuple((nodes[prefix[:k]], v, info[nodes[prefix[:k]]]["dist"][v]) for k, v in enumerate(prefix))
        paths.append(Path(choices, result.output, result))
        if len(paths) > max_runs:
            raise ImpromptRuntimeError(f"more than {max_runs} runs")
    return paths, info


def _ident(s: str) -> str:
    return re.sub(r"\W", "_", s)


# ----------------------------------------------------------------------------
# The language
# ----------------------------------------------------------------------------

STRATEGIES = ("stepwise", "baseline")


@LanguageRegistry(name="imprompt")
class ImpromptLanguage(ASTModelingLanguage):
    """Imprompt programs (see the module docstring).

    Arguments (of `Parser(language="imprompt", ...)`):
        lm: the language model (`MockLM`, `HFLM`, or any `LM`).
        strategy: "stepwise" (default) or "baseline", the compiler used by `execute`.
        inputs: default values of the external variables (also `inputs(x="...")` in the program).
        types: user types by name, `{"Tag": Ty("a part-of-speech tag", r"CC|NN")}`.
        sep: the separator of posted prompts in the history π.

    `prog.execute(...)` runs the program on its inputs and returns a `Result`.
    `prog.language` gives the compilations: `source()`, `prompt(σ)`, `constraint(σ)`, `ir()`.

    **Inference** (`prog.inference(mode="Prob", query=...)`) is over the stepwise runs on the
    default inputs: every decoding under a finite constraint (a cast to Bool, or to an
    enumerated type) is a categorical choice, weighted by the LM's constrained-decoding
    probabilities, and the variable `out_k` holds when the program outputs `outputs[k]`
    (`output_var(s)` gives the variable of an output s; `choices` describes the choice nodes,
    whose variables are `c<node>_<k>` for the k-th value).
    """

    def __init__(self, lm: LM | None = None, strategy: str = "stepwise", inputs: dict | None = None,
                 types: dict[str, Type] | None = None, sep: str = "\n\n", **solver_kwargs) -> None:
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy is one of {STRATEGIES}, not {strategy!r}")
        super().__init__(**solver_kwargs)
        self.lm = lm
        self.strategy = strategy
        self.inputs = {k: _to_text(v) for k, v in (inputs or {}).items()}
        self._runs_for = None    ## the (LM, inputs) of `paths`, `choices` and `outputs`
        self._solver_for = None  ## the (LM, inputs) of the last solver
        self.user_types = dict(types or {})
        self.sep = sep
        self.program: Program | None = None
        self.paths: list[Path] = []
        self.choices: dict[int, dict] = {}
        self.outputs: list[str] = []

    def _key(self, sigma: dict | None = None, lm: LM | None = None) -> tuple:
        return id(lm or self.lm), tuple(sorted(self.sigma(sigma).items()))

    @property
    def rebuild_semantics(self) -> bool:
        """Whether the solver is stale: the LM or the inputs changed since it was built
        (`ProbabilisticProgram` then rebuilds it)."""
        return self._solver_for != self._key()

    @property
    def glbs(self) -> dict[str, ModuleType | Callable]:
        return {"__imprompt__": self}

    def parse(self, tree: ast.AST) -> ast.AST:
        fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef)), None)  # type: ignore
        if fn is None:
            raise ImpromptSyntaxError("an Imprompt program is a function definition")
        front = Frontend({**self.user_types})
        self.program = front.program(fn)
        self.inputs = {**front.inputs, **self.inputs}
        typecheck(self.program)
        ## the Python program: runs the Imprompt program on its arguments
        fn.body = [ast.Return(ast.Call(
            func=ast.Attribute(ast.Name("__imprompt__", ast.Load()), "run", ast.Load()),
            args=[ast.Call(ast.Name("dict", ast.Load()), [ast.Call(ast.Name("locals", ast.Load()), [], [])], [])],
            keywords=[]))]
        fn.decorator_list = []
        ## parameters default to None, i.e. to the declared inputs
        fn.args.defaults = [ast.Constant(None)] * len(fn.args.posonlyargs + fn.args.args)
        fn.args.kw_defaults = [ast.Constant(None)] * len(fn.args.kwonlyargs)
        ast.fix_missing_locations(tree)
        return tree

    ## the compilations
    def _program(self) -> Program:
        if self.program is None:
            raise ValueError("no program has been parsed")
        return self.program

    def sigma(self, sigma: dict | None = None) -> dict[str, str]:
        """The global environment: the default inputs, updated with `sigma`."""
        given = {k: _to_text(v) for k, v in (sigma or {}).items() if v is not None}
        return {**self.inputs, **given}

    def source(self) -> str:
        """The program in Imprompt's concrete syntax."""
        return show(self._program())

    def prompt(self, sigma: dict | None = None, preamble: str = BASELINE_PREAMBLE) -> str:
        """⟦P⟧σ, the baseline prompt."""
        return preamble + substitute(render(self._program().body), self.sigma(sigma))

    def constraint(self, sigma: dict | None = None) -> Constraint:
        """C[P], the baseline's global constraint (on the inputs σ)."""
        p = self._program()
        phi, _ = stmt_constraint(p.body, {}, self.sigma(sigma), p.gamma)
        return phi

    def ir(self):
        """⟦P⟧, the program in Imprompt-IR."""
        return compile_stmt(self._program().body)

    def run(self, sigma: dict | None = None, strategy: str | None = None, lm: LM | None = None) -> Result:
        """Runs the program on the inputs σ with a compiler: `stepwise` (the IR machine) or
        `baseline` (one prompt, decoded under C[P])."""
        strategy = strategy or self.strategy
        lm = lm or self.lm
        if lm is None:
            raise ImpromptRuntimeError("no LM: use Parser(language='imprompt', lm=...) or set `prog.language.lm`")
        sigma = self.sigma(sigma)
        missing = [x for x in self._program().params if x not in sigma]
        if missing:
            raise ImpromptRuntimeError(f"no value for the external variable(s) {', '.join(missing)}")
        if strategy == "stepwise":
            return Machine(self.ir(), sigma, lm, sep=self.sep).run()
        if strategy == "baseline":
            prompt, phi = self.prompt(sigma), self.constraint(sigma)
            s = lm.generate(prompt, phi)
            if not phi.matches(s):
                raise ImpromptRuntimeError(f"the LM's answer {s!r} does not satisfy C[P] = {phi}")
            return Result("baseline", [s], [prompt], prompt=prompt, constraint=phi)
        raise ValueError(f"strategy is one of {STRATEGIES}, not {strategy!r}")

    ## the exact semantics of the stepwise compilation
    def runs(self, sigma: dict | None = None, lm: LM | None = None) -> list[Path]:
        """All stepwise runs on σ, branching at each finite cast (see `enumerate_runs`)."""
        lm = lm or self.lm
        if lm is None:
            raise ImpromptRuntimeError("no LM")
        self.paths, self.choices = enumerate_runs(self.ir(), self.sigma(sigma), lm, sep=self.sep)
        self.outputs = _dedupe(p.output for p in self.paths)
        self._runs_for = self._key(sigma, lm)
        return self.paths

    def distribution(self, sigma: dict | None = None, lm: LM | None = None) -> dict[str, float]:
        """The probability of each output of the stepwise compilation."""
        out: dict[str, float] = {}
        for p in self.runs(sigma, lm):
            out[p.output] = out.get(p.output, 0.0) + p.probability
        return out

    def output_var(self, output: str) -> str:
        """The solver's variable for an output (of the runs on the default inputs)."""
        if self._runs_for != self._key():
            self.runs()
        return f"out_{self.outputs.index(output)}"

    def semantics(self, program: str) -> Solver:
        """A solver over the tree of stepwise runs on the default inputs (see the class docstring)."""
        paths = self.paths if self._runs_for == self._key() else self.runs()
        choice_vars: dict[tuple[int, str], str] = {}
        weights: dict[str, float] = {}
        formulas: list[str] = []
        for node, info in self.choices.items():
            names = []
            for k, v in enumerate(info["values"]):
                name = f"c{node}_{k}"
                choice_vars[(node, v)] = name
                weights[name] = float(info["dist"].get(v, 0.0))
                names.append(name)
            ## exactly one value per choice node
            formulas.append(f"Or({', '.join(names)})" if len(names) > 1 else names[0])
            formulas += [f"Not(And({a}, {b}))" for a, b in itertools.combinations(names, 2)]

        if not weights:  ## a deterministic program: one (certain) dummy choice
            weights["c_true"] = 1.0
            formulas.append("c_true")
        out_vars = [f"out_{k}" for k in range(len(self.outputs))]
        for k, output in enumerate(self.outputs):
            conjunctions = []
            for p in paths:
                if p.output == output:
                    lits = [choice_vars[(node, v)] for node, v, _ in p.choices]
                    conjunctions.append(None if not lits else lits[0] if len(lits) == 1 else f"And({', '.join(lits)})")
            o = out_vars[k]
            if None in conjunctions:  ## a run without choices: the only run
                formulas.append(o)
                continue
            d = conjunctions[0] if len(conjunctions) == 1 else f"Or({', '.join(conjunctions)})"
            formulas += [f"Or(Not({o}), {d})", f"Or({o}, Not({d}))"]

        solver = Solver.from_kwargs(
            var_list=list(weights) + out_vars,
            var_weights=weights or None,
            aux_vars=set(out_vars),
            categoricals=set(weights),
            **self.solver_kwargs,
        )
        solver.add(formulas)
        self._solver_for = self._key()
        return solver
