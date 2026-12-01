"""Translate ProbLog programs into the plp language, for the ProbLog compatibility suite.

Only the fragment of ProbLog that plp can express is translated; anything else raises
`Unsupported`, naming the missing feature (arithmetic, lists, builtins, ...). The
translation is meant to be a plain syntax mapping, with a few documented desugarings
recorded in `Translation.desugared`:

  ad_body       ``p1::h1; p2::h2 :- b`` (ground) becomes a fresh annotated disjunction
                over choice atoms plus one rule per head.
  negated_query ``query(\\+a)`` becomes an auxiliary rule ``q :- ~a`` that is queried.
  query_expand  queries are taken from the expected outcomes, so a non-ground
                ``query(a(X))`` becomes one query per ground atom listed there.

Constants are renamed so that they are valid lowercase Python identifiers that plp
does not read as variables: numbers become ``n1``, ``nm1`` (-1), ``f0p5`` (0.5), and
names that clash with Python keywords or plp builtins get a trailing ``_``.
"""

from __future__ import annotations

import keyword
import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Terms
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Var:
    name: str


@dataclass(frozen=True)
class Num:
    value: int | float


@dataclass(frozen=True)
class Struct:
    name: str
    args: tuple = ()


class PrologSyntaxError(Exception):
    pass


class Unsupported(Exception):
    """The program uses a feature plp cannot express. `feature` is a short category."""

    def __init__(self, feature: str, detail: str = ""):
        super().__init__(f"{feature}: {detail}" if detail else feature)
        self.feature = feature
        self.detail = detail


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

_SYMBOL_CHARS = "+-*/\\^<>=~:.?@#&$"
_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+|%[^\n]*|/\*.*?\*/)
  | (?P<num>\d+\.\d+(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+|\d+)
  | (?P<var>[A-Z_][A-Za-z0-9_]*)
  | (?P<atom>[a-z][A-Za-z0-9_]*)
  | (?P<qatom>'(?:[^'\\]|\\.|'')*')
  | (?P<str>"(?:[^"\\]|\\.)*")
  | (?P<punct>[()\[\]{},|!;])
  | (?P<sym>[+\-*/\\^<>=~:.?@#&$]+)
    """,
    re.VERBOSE | re.DOTALL,
)


@dataclass
class Tok:
    kind: str  # num var atom punct end
    text: str
    start: int
    end: int


def tokenize(src: str) -> list[Tok]:
    toks: list[Tok] = []
    pos = 0
    while pos < len(src):
        m = _TOKEN_RE.match(src, pos)
        if not m:
            raise PrologSyntaxError(f"unexpected character {src[pos]!r} at {pos}")
        kind = m.lastgroup
        text = m.group()
        if kind == "ws":
            pass
        elif kind == "sym" and text == "." and (m.end() == len(src) or src[m.end()] in " \t\r\n%"):
            toks.append(Tok("end", ".", m.start(), m.end()))
        elif kind == "sym" and text not in _KNOWN_SYMBOLS:
            # A run of symbol characters such as `::\+` or `b.` + clause end: split it
            # into the longest known operators, a trailing `.` ending the clause.
            start = m.start()
            while text:
                if text == "." and (start + 1 == len(src) or src[start + 1] in " \t\r\n%"):
                    toks.append(Tok("end", ".", start, start + 1))
                    break
                n = next((k for k in range(len(text), 0, -1) if text[:k] in _KNOWN_SYMBOLS), len(text))
                toks.append(Tok("atom", text[:n], start, start + n))
                text, start = text[n:], start + n
        elif kind == "qatom":
            toks.append(Tok("atom", text[1:-1].replace("''", "'"), m.start(), m.end()))
        elif kind == "str":
            toks.append(Tok("atom", text[1:-1], m.start(), m.end()))
        elif kind == "sym":
            toks.append(Tok("atom", text, m.start(), m.end()))
        else:
            toks.append(Tok(kind, text, m.start(), m.end()))
        pos = m.end()
    return toks


# ---------------------------------------------------------------------------
# Operator-precedence parser
# ---------------------------------------------------------------------------

_INFIX = {
    ":-": (1200, "xfx"), "<-": (1200, "xfx"), "-->": (1200, "xfx"),
    ";": (1100, "xfy"), "|": (1100, "xfy"),
    "->": (1050, "xfy"), "*->": (1050, "xfy"),
    ",": (1000, "xfy"),
    "::": (999, "xfx"),
    "=": (700, "xfx"), "\\=": (700, "xfx"), "==": (700, "xfx"), "\\==": (700, "xfx"),
    "<": (700, "xfx"), ">": (700, "xfx"), "=<": (700, "xfx"), ">=": (700, "xfx"),
    "=:=": (700, "xfx"), "=\\=": (700, "xfx"), "is": (700, "xfx"), "=..": (700, "xfx"),
    "@<": (700, "xfx"), "@>": (700, "xfx"), "@=<": (700, "xfx"), "@>=": (700, "xfx"),
    ":": (200, "xfy"),
    "+": (500, "yfx"), "-": (500, "yfx"), "/\\": (500, "yfx"), "\\/": (500, "yfx"),
    "xor": (500, "yfx"),
    "*": (400, "yfx"), "/": (400, "yfx"), "//": (400, "yfx"), "mod": (400, "yfx"),
    "rem": (400, "yfx"), "<<": (400, "yfx"), ">>": (400, "yfx"), "div": (400, "yfx"),
    "**": (200, "xfx"), "^": (200, "xfy"),
}
_PREFIX = {":-": (1200, "fx"), "?-": (1200, "fx"), "\\+": (900, "fy"), "not": (900, "fy"),
           "-": (200, "fy"), "+": (200, "fy"), "\\": (200, "fy")}
_KNOWN_SYMBOLS = {op for op in list(_INFIX) + list(_PREFIX) if not op.isalnum()}


class _Parser:
    def __init__(self, toks: list[Tok]):
        self.toks = toks
        self.i = 0

    def peek(self) -> Tok | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def next(self) -> Tok:
        tok = self.peek()
        if tok is None:
            raise PrologSyntaxError("unexpected end of input")
        self.i += 1
        return tok

    def expect(self, text: str):
        tok = self.next()
        if tok.text != text:
            raise PrologSyntaxError(f"expected {text!r}, got {tok.text!r} at {tok.start}")

    def clauses(self) -> list:
        out = []
        while self.peek() is not None:
            term, _ = self.parse(1200)
            tok = self.next()
            if tok.kind != "end":
                raise PrologSyntaxError(f"expected '.', got {tok.text!r} at {tok.start}")
            out.append(term)
        return out

    def _infix_op(self, tok: Tok | None):
        if tok is None or tok.kind == "end":
            return None
        if tok.kind in ("atom", "punct") and tok.text in _INFIX:
            return _INFIX[tok.text]
        return None

    def _starts_term(self, tok: Tok | None) -> bool:
        if tok is None or tok.kind == "end":
            return False
        if tok.kind == "punct":
            return tok.text in "([{!"
        return not (tok.kind == "atom" and tok.text in _INFIX and tok.text not in _PREFIX)

    def _arglist(self) -> tuple:
        args = []
        while True:
            arg, _ = self.parse(999)
            args.append(arg)
            tok = self.next()
            if tok.text == ")":
                return tuple(args)
            if tok.text != ",":
                raise PrologSyntaxError(f"expected ',' or ')', got {tok.text!r} at {tok.start}")

    def primary(self, max_prec: int):
        tok = self.next()
        if tok.kind == "num":
            return Num(float(tok.text) if any(c in tok.text for c in ".eE") else int(tok.text)), 0
        if tok.kind == "var":
            return Var(tok.text), 0
        if tok.text == "(":
            term, _ = self.parse(1200)
            self.expect(")")
            return term, 0
        if tok.text == "[":
            if self.peek() and self.peek().text == "]":
                self.next()
                return Struct("[]"), 0
            items = []
            while True:
                item, _ = self.parse(999)
                items.append(item)
                t = self.next()
                if t.text == ",":
                    continue
                tail = Struct("[]")
                if t.text == "|":
                    tail, _ = self.parse(999)
                    t = self.next()
                if t.text != "]":
                    raise PrologSyntaxError(f"expected ']', got {t.text!r}")
                break
            for item in reversed(items):
                tail = Struct(".", (item, tail))
            return tail, 0
        if tok.text == "{":
            term, _ = self.parse(1200)
            self.expect("}")
            return Struct("{}", (term,)), 0
        if tok.kind in ("atom", "punct"):
            name = tok.text
            nxt = self.peek()
            if nxt is not None and nxt.text == "(" and nxt.start == tok.end:
                self.next()
                return Struct(name, self._arglist()), 0
            if name in _PREFIX and self._starts_term(nxt):
                if name == "-" and nxt.kind == "num" and nxt.start == tok.end:
                    self.next()
                    v = float(nxt.text) if any(c in nxt.text for c in ".eE") else int(nxt.text)
                    return Num(-v), 0
                prec, typ = _PREFIX[name]
                if prec > max_prec:
                    prec = 999
                arg, _ = self.parse(prec if typ == "fy" else prec - 1)
                return Struct(name, (arg,)), prec
            prec = max(_INFIX.get(name, (0,))[0], _PREFIX.get(name, (0,))[0])
            return Struct(name), (prec if prec <= max_prec else 0)
        raise PrologSyntaxError(f"unexpected token {tok.text!r} at {tok.start}")

    def parse(self, max_prec: int):
        left, left_prec = self.primary(max_prec)
        while True:
            tok = self.peek()
            op = self._infix_op(tok)
            if op is None:
                return left, left_prec
            prec, typ = op
            left_max = prec if typ == "yfx" else prec - 1
            right_max = prec if typ == "xfy" else prec - 1
            if prec > max_prec or left_prec > left_max:
                return left, left_prec
            self.next()
            right, _ = self.parse(right_max)
            left, left_prec = Struct(tok.text, (left, right)), prec


def parse_program(src: str) -> list:
    return _Parser(tokenize(src)).clauses()


def parse_term(src: str):
    p = _Parser(tokenize(src))
    term, _ = p.parse(1200)
    if p.peek() is not None:
        raise PrologSyntaxError(f"trailing input in term {src!r}")
    return term


# ---------------------------------------------------------------------------
# Expected outcomes
# ---------------------------------------------------------------------------


def expected_outcomes(src: str) -> list[tuple[str, float]]:
    """`(term, probability)` pairs from a file's ``%Expected outcome:`` comment block."""
    out = []
    reading = False
    for line in src.splitlines():
        s = line.strip()
        if s.lstrip("% ").lower().startswith("expected outcome"):
            reading = True
            continue
        if not reading:
            continue
        if not s.startswith("%"):
            break
        body = s.lstrip("%").strip()
        if not body:
            continue
        parts = body.rsplit(None, 1)
        if len(parts) != 2:
            break
        try:
            p = float(parts[1])
        except ValueError:
            break
        out.append((parts[0].strip(), p))
    return out


# ---------------------------------------------------------------------------
# Translation
# ---------------------------------------------------------------------------

_RESERVED = set(keyword.kwlist) | set(getattr(keyword, "softkwlist", [])) | {
    "query", "evidence", "sum", "np", "True", "False", "None",
}

_ARITH = {"is", "<", ">", "=<", ">=", "=:=", "=\\=", "+", "-", "*", "/", "//", "mod", "**",
          "^", "succ", "plus", "abs", "min", "max"}
_UNIFY = {"=", "==", "@<", "@>", "@=<", "@>=", "=.."}
_BUILTINS = {
    "call", "findall", "forall", "between", "member", "memberchk", "length", "append",
    "aggregate", "aggregate_all", "bagof", "setof", "msort", "sort", "sort/4", "nth0", "nth1",
    "writeln", "write", "nl", "print", "atom", "number", "integer", "float", "var", "nonvar",
    "ground", "copy_term", "functor", "arg", "atom_codes", "atom_chars", "atom_length",
    "atom_concat", "number_codes", "atom_number", "subquery", "consult", "use_module",
    "assert", "asserta", "assertz", "retract", "!", "once", "catch", "throw", "clause",
    "reverse", "last", "select", "permutation", "sum_list", "sumlist", "max_list",
    "min_list", "list_to_set", "exclude", "include", "maplist", "foldl", "nb_getval",
    "nb_setval", "b_getval", "b_setval", "debugprint", "seq", "random", "subtract",
    "intersection", "union", "delete", "exclude", "partition", "numlist", "is_list",
    "succ_or_zero", "call_cleanup", "try_call", "with_scope", "dif",
}


class _Unchanged:
    pass


TRUE = Struct("true")


def mangle_name(name: str) -> str:
    """A ProbLog functor or atom constant as a plp identifier."""
    if re.fullmatch(r"[a-z][A-Za-z0-9_]*", name) and "__" not in name:
        return name + "_" if name in _RESERVED else name
    safe = re.sub(r"[^A-Za-z0-9]", lambda m: f"x{ord(m.group()):02x}", name)
    return "q_" + safe


def mangle_const(term) -> str:
    if isinstance(term, Num):
        v = term.value
        if isinstance(v, int):
            return f"n{v}" if v >= 0 else f"nm{-v}"
        return "f" + repr(v).replace("-", "m").replace(".", "p").replace("+", "")
    if isinstance(term, Struct) and not term.args:
        if term.name == "[]":
            raise Unsupported("lists", "[]")
        return mangle_name(term.name)
    if isinstance(term, Struct) and term.name == ".":
        raise Unsupported("lists", show(term))
    raise Unsupported("compound terms", show(term))


def show(term) -> str:
    if isinstance(term, Var):
        return term.name
    if isinstance(term, Num):
        return repr(term.value)
    if not term.args:
        return term.name
    return f"{term.name}({', '.join(show(a) for a in term.args)})"


def term_key(term) -> str:
    """The text of a term as ProbLog prints it in expected outcomes, without spaces."""
    if isinstance(term, Var):
        return term.name
    if isinstance(term, Num):
        return repr(term.value) if isinstance(term.value, float) else str(term.value)
    if term.name == "\\+" and len(term.args) == 1:
        return "\\+" + term_key(term.args[0])
    if not term.args:
        return term.name
    return f"{term.name}({','.join(term_key(a) for a in term.args)})"


def _vars(term) -> set[str]:
    if isinstance(term, Var):
        return {term.name}
    if isinstance(term, Struct):
        return set().union(*(_vars(a) for a in term.args)) if term.args else set()
    return set()


def _is_ground(term) -> bool:
    return not _vars(term)


def _eval_prob(term) -> float:
    if isinstance(term, Num):
        return float(term.value)
    if isinstance(term, Var):
        raise Unsupported("non-ground probabilities", f"{term.name}::")
    if isinstance(term, Struct) and len(term.args) == 2 and term.name in "+-*/":
        a, b = _eval_prob(term.args[0]), _eval_prob(term.args[1])
        return {"+": a + b, "-": a - b, "*": a * b, "/": a / b}[term.name]
    if isinstance(term, Struct) and term.name == "t":
        raise Unsupported("learnable probabilities", show(term))
    if isinstance(term, Struct) and term.name == "-" and len(term.args) == 1:
        return -_eval_prob(term.args[0])
    raise Unsupported("non-ground probabilities", show(term))


@dataclass
class Translation:
    source: str
    queries: list[tuple[str, str, float]]  # (expected term, plp ground name, probability)
    desugared: set[str] = field(default_factory=set)


class Translator:
    def __init__(self):
        self.lines: list[str] = []
        self.desugared: set[str] = set()
        self._fresh = 0

    def fresh(self, stem: str) -> str:
        self._fresh += 1
        return f"{stem}_{self._fresh}"

    # -- atoms ----------------------------------------------------------------

    def _arg(self, term) -> str:
        if isinstance(term, Var):
            if term.name == "_":
                return "_"
            if term.name.startswith("_"):
                return "V" + term.name
            return term.name
        return mangle_const(term)

    def atom(self, term) -> str:
        """An atom as plp source: ``p``, ``p[a, X]``."""
        if isinstance(term, Var):
            raise Unsupported("meta-calls", term.name)
        if isinstance(term, Num):
            raise Unsupported("compound terms", f"number {term.value} used as a goal")
        if term.name == ":" and len(term.args) == 2:
            raise Unsupported("scopes / modules", show(term))
        if term.name == ".":
            raise Unsupported("lists", show(term))
        pred = mangle_name(term.name)
        if not term.args:
            return pred
        return f"{pred}[{', '.join(self._arg(a) for a in term.args)}]"

    def goal(self, term) -> str:
        """An atom used as a goal, query or evidence. A ground atom is written as the
        name plp grounds it to, which also reaches atoms of annotated disjunctions
        (plp only allows plain names there)."""
        if isinstance(term, Struct) and term.args and _is_ground(term):
            return self.ground_name(term)
        return self.atom(term)

    def ground_name(self, term) -> str:
        """The name plp's grounder gives a ground atom: ``p__a__b``."""
        if term.name == ":" and len(term.args) == 2:
            raise Unsupported("scopes / modules", show(term))
        pred = mangle_name(term.name)
        if not term.args:
            return pred
        return pred + "__" + "__".join(mangle_const(a) for a in term.args)

    # -- bodies ---------------------------------------------------------------

    def body(self, term, top: bool = True) -> str | None:
        """A goal as a plp body expression, or None for `true`.

        `top` marks a conjunct of the top-level conjunction, the only place plp reads
        inequality filters.
        """
        if isinstance(term, Var):
            raise Unsupported("meta-calls", term.name)
        if isinstance(term, Num):
            raise Unsupported("compound terms", f"number {term.value} used as a goal")
        name, args = term.name, term.args
        if name == "," and len(args) == 2:
            parts = [self.body(a, top) for a in args]
            parts = [p for p in parts if p is not None]
            return " & ".join(parts) if parts else None
        if name in (";", "|") and len(args) == 2:
            if any(isinstance(a, Struct) and a.name == "->" for a in args):
                raise Unsupported("if-then-else", show(term))
            parts = [self.body(a, False) for a in args]
            if any(p is None for p in parts):
                return None
            return "(" + " | ".join(f"({p})" if " & " in p else p for p in parts) + ")"
        if name in ("\\+", "not") and len(args) == 1:
            inner = self.body(args[0], False)
            if inner is None:
                return "fail_"
            return f"~{inner}" if re.fullmatch(r"[\w\[\], ]+", inner) else f"~({inner})"
        if name == "true" and not args:
            return None
        if name in ("fail", "false") and not args:
            return "fail_"  # never defined, so false under the closed-world assumption
        if name in ("\\=", "\\==") and len(args) == 2:
            a, b = args
            if _is_ground(a) and _is_ground(b):
                return None if a != b else "fail_"
            if not top:
                raise Unsupported("inequality under negation or disjunction", show(term))
            self.desugared.add("inequality")
            return f"({self._arg(a)} != {self._arg(b)})"
        if name in ("->", "*->"):
            raise Unsupported("if-then-else", show(term))
        if name in _ARITH and args:
            raise Unsupported("arithmetic", show(term))
        if name in _UNIFY and len(args) == 2:
            raise Unsupported("unification / term comparison", show(term))
        if name in _BUILTINS or name.startswith("aggregate"):
            raise Unsupported("builtins", f"{name}/{len(args)}")
        return self.goal(term)

    # -- clauses --------------------------------------------------------------

    def head(self, term, weight: float | None, negated: bool, body: str | None):
        """Emit one (possibly weighted / negated) clause."""
        if isinstance(term, Var) or isinstance(term, Num):
            raise Unsupported("compound terms", f"head {show(term)}")
        for a in term.args:
            if not isinstance(a, Var):
                mangle_const(a)  # raises for compound / list arguments
        ground = _is_ground(term)
        if body is None and not ground:
            raise Unsupported("non-ground facts", show(term))
        if body is None and not negated:
            self.lines.append(f"{self.atom(term)}: {1.0 if weight is None else weight!r}")
            return
        body = body if body is not None else "true_"
        if body == "true_":
            raise Unsupported("negated facts", show(term))
        tags = ([repr(weight)] if weight is not None else []) + (["False"] if negated else [])
        if not tags:
            self.lines.append(f"{self.atom(term)} :- {body}")
        elif not term.args:
            self.lines.append(f"{self.atom(term)}[{', '.join(tags)}] :- {body}")
        elif ground:
            # plp reads constants inside a weighted head as arguments, so name the atom.
            self.lines.append(f"{self.ground_name(term)}[{', '.join(tags)}] :- {body}")
        else:
            args = ", ".join(self._arg(a) for a in term.args)
            self.lines.append(f"{mangle_name(term.name)}[{args}, {', '.join(tags)}] :- {body}")

    def _head_parts(self, term):
        """`(atom, weight, negated)` of a possibly annotated head."""
        weight = None
        if isinstance(term, Struct) and term.name == "::" and len(term.args) == 2:
            weight = _eval_prob(term.args[0])
            term = term.args[1]
        negated = False
        if isinstance(term, Struct) and term.name == "\\+" and len(term.args) == 1:
            negated = True
            term = term.args[0]
        return term, weight, negated

    def _disjuncts(self, term) -> list:
        if isinstance(term, Struct) and term.name in (";", "|") and len(term.args) == 2:
            return self._disjuncts(term.args[0]) + self._disjuncts(term.args[1])
        return [term]

    def clause(self, term):
        if isinstance(term, Struct) and term.name in (":-", "?-") and len(term.args) == 1:
            directive = term.args[0]
            if isinstance(directive, Struct) and directive.name == "use_module":
                return
            if show(directive) == "unknown(fail)":
                return  # undefined predicates fail: plp's closed-world assumption
            raise Unsupported("directives", show(directive))
        if isinstance(term, Struct) and term.name == "-->":
            raise Unsupported("definite clause grammars")
        if isinstance(term, Struct) and term.name == "query" and len(term.args) == 1:
            return  # queries are taken from the expected outcomes
        if isinstance(term, Struct) and term.name == "evidence" and len(term.args) in (1, 2):
            self.evidence(term)
            return

        head, body_term = term, None
        if isinstance(term, Struct) and term.name in (":-", "<-") and len(term.args) == 2:
            head, body_term = term.args
        body = self.body(body_term) if body_term is not None else None

        disjuncts = self._disjuncts(head)
        if len(disjuncts) > 1:
            self.annotated_disjunction(disjuncts, body)
            return
        atom, weight, negated = self._head_parts(head)
        if weight is not None and weight >= 1.0 and not negated:
            weight = None
        if weight is not None and body is None and negated:
            raise Unsupported("negated facts", show(head))
        self.head(atom, weight, negated, body)

    def annotated_disjunction(self, disjuncts, body: str | None):
        heads = []
        for d in disjuncts:
            atom, weight, negated = self._head_parts(d)
            if negated:
                raise Unsupported("negated heads in annotated disjunctions", show(d))
            heads.append((atom, 1.0 if weight is None else weight))
        if not all(_is_ground(a) for a, _ in heads):
            raise Unsupported("first-order annotated disjunctions",
                              "; ".join(show(a) for a, _ in heads))
        if body is None:
            self.lines.append(" | ".join(f"{self.ground_name(a)}[{w!r}]" for a, w in heads))
            return
        if any(v for v in re.findall(r"\b[A-Z]\w*", body)):
            raise Unsupported("first-order annotated disjunctions", body)
        self.desugared.add("ad_body")
        choices = [self.fresh("ad_choice") for _ in heads]
        self.lines.append(" | ".join(f"{c}[{w!r}]" for c, (_, w) in zip(choices, heads)))
        for c, (atom, _) in zip(choices, heads):
            self.lines.append(f"{self.goal(atom)} :- {body} & {c}")

    def evidence(self, term):
        target = term.args[0]
        value = True
        if len(term.args) == 2:
            flag = term.args[1]
            if not (isinstance(flag, Struct) and flag.name in ("true", "false")):
                raise Unsupported("evidence values", show(flag))
            value = flag.name == "true"
        if isinstance(target, Struct) and target.name == "\\+" and len(target.args) == 1:
            target, value = target.args[0], not value
        if not _is_ground(target):
            raise Unsupported("non-ground evidence", show(target))
        self.lines.append(f"evidence({self.goal(target)}, {value})")

    def query(self, key: str) -> str:
        """Add a query for the expected-outcome term `key`; return the plp name queried."""
        term = parse_term(key)
        negated = False
        if isinstance(term, Struct) and term.name == "\\+" and len(term.args) == 1:
            negated, term = True, term.args[0]
        if not isinstance(term, Struct) or not _is_ground(term):
            raise Unsupported("non-ground queries", key)
        if term.name == ":" and len(term.args) == 2:
            raise Unsupported("scopes / modules", key)
        if negated:
            self.desugared.add("negated_query")
            name = self.fresh("neg_query")
            self.lines.append(f"{name} :- ~{self.goal(term)}")
            self.lines.append(f"query({name})")
            return name
        self.lines.append(f"query({self.goal(term)})")
        return self.ground_name(term)


def translate(src: str, name: str = "problog_program") -> Translation:
    """Translate a ProbLog program, querying the atoms of its expected outcomes."""
    expected = expected_outcomes(src)
    if not expected:
        raise Unsupported("no expected outcome")
    if re.search(r"\w<\w+>|\)\s*=>", src):
        raise Unsupported("aggregates", "aggregate-head syntax")
    try:
        clauses = parse_program(src)
    except PrologSyntaxError as e:
        raise Unsupported("syntax not handled by the translator", str(e)) from e
    t = Translator()
    for clause in clauses:
        t.clause(clause)
    queries = []
    seen = {}
    for key, p in expected:
        k = re.sub(r"\s+", "", key)
        if k not in seen:
            seen[k] = t.query(key)
        queries.append((key, seen[k], p))
    if len(seen) != len({v for v in seen.values()}):
        raise Unsupported("query names collide after translation")
    body = "\n".join("    " + line for line in t.lines)
    return Translation(f"def {name}():\n{body}\n", queries, t.desugared)


def run(translation: Translation) -> dict[str, float]:
    """Query probabilities of a translated program, keyed by plp ground name."""
    from symprog import Parser

    out = Parser(language="plp").parse(translation.source).inference()
    out = out if isinstance(out, list) else [out]
    names = sorted({q for _, q, _ in translation.queries})
    if len(out) != len(names):
        raise RuntimeError(f"expected {len(names)} results, got {len(out)}")
    return {n: float(o.inference.item()) for n, o in zip(names, out)}
