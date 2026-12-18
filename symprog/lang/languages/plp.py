import ast
import copy
import itertools
import numpy as np
from typing import Any, Callable
from types import ModuleType
from platform import node
from symprog.lang.language import ASTModelingLanguage, LanguageRegistry
from symprog.lang.languages.utils import ProgramValidator
from symprog.solvers.solver import Solver
from .utils import make_sampler, extract_cond


def _eval_weight(node):
    """Like _eval_numeric but also maps True → 1.0 and False → 0.0.

    Used when parsing fact-annotation weights where boolean literals are
    valid shorthand for certainty/impossibility.  Not used for head-subscript
    parsing where ``False`` signals an inhibitory rule rather than a weight.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return float(node.value)
    return _eval_numeric(node)


def _eval_numeric(node):
    """Evaluate a constant arithmetic expression to a float, or return None.

    Handles plain numeric literals and compound expressions like ``1/9``, ``3*0.1``.
    Returns None for non-numeric nodes (e.g. Name, BoolOp) and for boolean
    constants (False / True) so they are not mistaken for probability weights.
    """
    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, bool):
            return None  # False/True are not numeric weights
        if isinstance(v, (int, float)):
            return float(v) # type: ignore 
        return None
    if isinstance(node, ast.BinOp):
        left = _eval_numeric(node.left)
        right = _eval_numeric(node.right)
        if left is None or right is None:
            return None
        try:
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.FloorDiv):
                return float(int(left // right))
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Pow):
                return float(left ** right)
        except (ZeroDivisionError, ArithmeticError):
            return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        val = _eval_numeric(node.operand)
        return -val if val is not None else None
    return None


class _Everything:
    """A set containing every name: `_close_world` with it only folds constants."""

    def __contains__(self, item):
        return True


def _substitute_names(node, mapping):
    """A copy of `node` with each `Name` in `mapping` replaced by a constant (bool) or
    another name (str)."""

    class _Sub(ast.NodeTransformer):
        def visit_Name(self, n):
            if isinstance(n.ctx, ast.Load) and n.id in mapping:
                v = mapping[n.id]
                return ast.Constant(v) if isinstance(v, bool) else ast.Name(id=v, ctx=ast.Load())
            return n

    return _Sub().visit(copy.deepcopy(node))


class PLPGroundingTransformer(ast.NodeTransformer):
    def __init__(self):
        self.predicate_domains = {}
        self.constants = set()
        self._base_predicates = set()
        self._ground_atoms = set()
        self._derivable_names: set | None = None  # set once forward-chaining runs
        self._ad_rule_counter = 0  # numbers the ground instances of AD rules

    def _is_variable(self, name):
        return isinstance(name, str) and name[0].isupper()

    def _parse_subscript(self, node):
        if not isinstance(node, ast.Subscript):
            return None, []
        if not isinstance(node.value, ast.Name):
            return None, []

        pred = node.value.id
        slc = node.slice

        if isinstance(slc, ast.Name):
            return pred, [slc.id]
        if isinstance(slc, ast.Tuple):
            args = []
            for e in slc.elts:
                if isinstance(e, ast.Name):
                    args.append(e.id)
                elif isinstance(e, ast.Constant):
                    args.append(e.value)
                else:
                    v = _eval_numeric(e)
                    args.append(v if v is not None else e)
            return pred, args
        if isinstance(slc, ast.Constant):
            return pred, [slc.value]
        # Numeric expression used as a sole weight (e.g. pred[1/3])
        v = _eval_numeric(slc)
        if v is not None:
            return pred, [v]
        return pred, []

    def _split_head(self, node):
        """Split a rule head `pred[args..., weight, False]` into (pred, args, weight, negated).

        Annotations come last: a trailing `False` marks an inhibitory head and a trailing
        number before it is the clause weight, so `h[a, 0.3]` is `h(a)` with weight 0.3
        and `d[X, 0.5, False]` is `\\+d(X)` with weight 0.5. Everything before them is
        an argument. Only for rule and AD heads: in a fact `p[1]: 0.3` the 1 is an argument.
        """
        if not isinstance(node, ast.Subscript) or not isinstance(node.value, ast.Name):
            return None, [], None, False
        elts = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
        negated = False
        if elts and isinstance(elts[-1], ast.Constant) and elts[-1].value is False:
            negated = True
            elts = elts[:-1]
        weight = None
        if elts and not isinstance(elts[-1], ast.Name):
            w = _eval_numeric(elts[-1])
            if w is not None:
                weight = w
                elts = elts[:-1]
        args = []
        for e in elts:
            if isinstance(e, ast.Name):
                args.append(e.id)
            elif isinstance(e, ast.Constant):
                args.append(e.value)
            else:
                v = _eval_numeric(e)
                args.append(v if v is not None else e)
        return node.value.id, args, weight, negated

    @staticmethod
    def _annotated_head(name, weight, negated):
        """A ground head with its annotations: `name`, `name[w]`, `name[False]`, `name[w, False]`."""
        tags = ([ast.Constant(weight)] if weight is not None else []) + (
            [ast.Constant(False)] if negated else [])
        if not tags:
            return ast.Name(id=name, ctx=ast.Store())
        slc = tags[0] if len(tags) == 1 else ast.Tuple(elts=tags, ctx=ast.Load())
        return ast.Subscript(value=ast.Name(id=name, ctx=ast.Load()), slice=slc, ctx=ast.Store())

    def _is_first_order(self, args):
        return any(self._is_variable(a) for a in args)

    def _register_ground_fact(self, pred, args):
        if pred not in self.predicate_domains:
            self.predicate_domains[pred] = {}
        self._base_predicates.add(pred)
        self._ground_atoms.add((pred, tuple(str(a) for a in args)))
        for i, arg in enumerate(args):
            if not self._is_variable(arg):
                self.predicate_domains[pred].setdefault(i, set()).add(arg)
                self.constants.add(arg)

    def _atoms_by_polarity(self, node, negated=False, out=None):
        """Collect `(subscript, negated)` for every predicate atom in a rule body.

        `negated` is True when the atom sits under an odd number of `~`. The `-`
        introduced by the `:-` syntax is not a negation and is walked through.
        """
        if out is None:
            out = []
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Invert, ast.Not)):
            self._atoms_by_polarity(node.operand, not negated, out)
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            out.append((node, negated))
        else:
            for child in ast.iter_child_nodes(node):
                self._atoms_by_polarity(child, negated, out)
        return out

    @staticmethod
    def _merge_domains(positive, negative):
        """Variable domains come from positive literals only. A variable that occurs only
        in negated literals is either a head variable (ranging over all constants) or
        local to its negation, where `_expand_local_negations` quantifies it."""
        return positive

    def _positive_vars(self, node):
        """Variables bound by the atoms of `node` that are under no negation at all.
        (An atom under `~~` is positive in polarity, but it binds nothing: Prolog runs
        it inside the negation.)"""
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Invert, ast.Not)):
            return set()
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            _, args = self._parse_subscript(node)
            return {a for a in args if self._is_variable(a)}
        out = set()
        for child in ast.iter_child_nodes(node):
            out |= self._positive_vars(child)
        return out

    def _vars(self, node):
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and self._is_variable(n.id)}

    def _expand_local_negations(self, node, bound):
        """Quantify the variables local to each negation inside it, as Prolog does.

        In `p :- e[n1] & ~s[X]`, X is bound by nothing outside the negation, so the
        literal means "no X has s(X)": it becomes `~(s[c1] | s[c2] | ...)` over the
        groundings of s, not one rule per X (which would mean "some X lacks s(X)").
        `bound` holds the variables bound outside: head variables and those of
        positive literals. Nested negations quantify their own local variables.
        """
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Invert, ast.Not)):
            inner = node.operand
            local = (self._vars(inner) - bound) & self._positive_vars(inner)
            inner = self._expand_local_negations(inner, bound | local)
            if not local:
                return ast.UnaryOp(op=node.op, operand=inner)
            domains = self._get_variable_domains(inner)
            domains = {v: domains.get(v, set()) for v in local}
            disjuncts = [
                self._substitute_node(inner, subst, partial=True)
                for subst in self._enumerate_substitutions(domains)
            ]
            if not disjuncts:
                return ast.Constant(True)   # nothing can match: the negation holds
            either = disjuncts[0]
            for d in disjuncts[1:]:
                either = ast.BinOp(left=either, op=ast.BitOr(), right=d)
            return ast.UnaryOp(op=node.op, operand=either)
        if isinstance(node, (ast.BinOp, ast.BoolOp, ast.UnaryOp)):
            for field, value in ast.iter_fields(node):
                if isinstance(value, ast.AST):
                    setattr(node, field, self._expand_local_negations(value, bound))
                elif isinstance(value, list):
                    setattr(node, field, [
                        self._expand_local_negations(v, bound) if isinstance(v, ast.AST) else v
                        for v in value
                    ])
        return node

    def _get_variable_domains(self, body_node):
        """Possible values of the variables bound by a body, following its structure:
        a conjunction intersects the values its conjuncts allow, a disjunction takes the
        union over the disjuncts that bind the variable (`h[X] :- a[X] | b[X]` ranges X
        over both a's and b's values), and atoms under negation bind nothing."""
        node = body_node
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return self._get_variable_domains(node.operand)   # the `:-` artifact
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Invert, ast.Not)):
            return {}
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            pred, args = self._parse_subscript(node)
            domains: dict = {}
            for i, arg in enumerate(args):
                if self._is_variable(arg):
                    values = set(self.predicate_domains.get(pred, {}).get(i, set()))
                    domains[arg] = domains[arg] & values if arg in domains else values
            return domains
        is_or = ((isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr))
                 or (isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or)))
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitAnd, ast.BitOr)):
            parts = [node.left, node.right]
        elif isinstance(node, ast.BoolOp):
            parts = node.values
        else:
            parts = list(ast.iter_child_nodes(node)) if not isinstance(node, ast.Compare) else []
        part_domains = [self._get_variable_domains(part) for part in parts]
        domains = {}
        for var in set().union(*part_domains) if part_domains else set():
            present = [d[var] for d in part_domains if var in d]
            if not is_or:
                domains[var] = set.intersection(*map(set, present))
            elif len(present) == len(part_domains):
                domains[var] = set.union(*map(set, present))
            else:
                # a disjunct that does not bind var holds for any value of it
                domains[var] = set(self.constants)
        return domains

    def _ground_name(self, pred, args):
        return f"{pred}__{'__'.join(str(a) for a in args)}"

    def _substitute_node(self, node, substitution, partial=False):
        """Substitute and ground `node`. With `partial`, variables may stay unbound."""
        result = _PLPSubstituter(substitution, self).visit(copy.deepcopy(node))
        if partial:
            return result
        for child in ast.walk(result):
            if _is_term_comparison(child):
                raise ValueError(
                    f"Comparison `{ast.unparse(child)}` has a variable that no positive atom "
                    f"in the rule body binds"
                )
        return result

    def _enumerate_substitutions(self, var_domains):
        vars_list = sorted(var_domains.keys())
        domain_lists = [sorted(var_domains[v]) for v in vars_list]
        for combo in itertools.product(*domain_lists):
            yield dict(zip(vars_list, combo))

    # ------------------------------------------------------------------
    # Inequality constraints (grounding-time filter, not Boolean vars)
    # ------------------------------------------------------------------

    def _extract_inequalities(self, node):
        """Strip `X != Y` comparisons from body; return (stripped_body, inequalities).

        inequalities: list of (lhs_str, rhs_str) pairs.  Each element is a
        variable name or a constant string (resolved via the substitution dict).

        Python operator precedence means `A & B & Y != Z` parses as
        `(A & B & Y) != Z` (a top-level Compare with a BinOp on the left).
        Explicit parentheses `A & B & (Y != Z)` produce a BinOp chain whose
        rightmost leaf is the Compare.  Both forms are handled here.
        """
        def get_name(n):
            if isinstance(n, ast.Name):
                return n.id
            if isinstance(n, ast.Constant):
                return str(n.value)
            return None

        def is_notEq(n):
            return (isinstance(n, ast.Compare)
                    and len(n.ops) == 1
                    and isinstance(n.ops[0], ast.NotEq))

        def try_extract(n):
            """Try to read n as an inequality; return (remaining_body, (lhs, rhs)) or None.

            Handles two forms:
              - `Y != Z`          → remaining = True
              - `(A & ... & Y) != Z`  → remaining = A & ...  (precedence artifact)
            """
            if not is_notEq(n):
                return None
            rhs = get_name(n.comparators[0])
            if rhs is None:
                return None
            lhs_node = n.left
            lhs = get_name(lhs_node)
            if lhs is not None:
                return ast.Constant(True), (lhs, rhs)
            # Python precedence: left side is a BinOp chain ending in a Name
            if isinstance(lhs_node, ast.BinOp) and isinstance(lhs_node.op, ast.BitAnd):
                trailing = get_name(lhs_node.right)
                if trailing is not None:
                    return lhs_node.left, (trailing, rhs)
            return None

        # ── case 1: top-level is a Compare (no-parens precedence artifact) ──────
        result = try_extract(node)
        if result is not None:
            body, ineq = result
            return body, [ineq]

        # ── case 2: BinOp(&) chain — flatten, partition, rebuild ─────────────────
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd):
            # Flatten left-associative BinOp(&) chain into an ordered list
            elems: list = []
            cur = node
            while isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.BitAnd):
                elems.insert(0, cur.right)
                cur = cur.left
            elems.insert(0, cur)

            keep, ineqs = [], []
            for elem in elems:
                r = try_extract(elem)
                if r is not None:
                    remaining, ineq = r
                    if not (isinstance(remaining, ast.Constant) and remaining.value is True):
                        keep.append(remaining)  # residual body after precedence extraction
                    ineqs.append(ineq)
                else:
                    keep.append(elem)

            if not ineqs:
                return node, []

            if len(keep) == 0:
                return ast.Constant(True), ineqs
            if len(keep) == 1:
                return keep[0], ineqs
            rebuilt = keep[0]
            for k in keep[1:]:
                rebuilt = ast.BinOp(left=rebuilt, op=ast.BitAnd(), right=k)
            return rebuilt, ineqs

        return node, []

    def _check_inequalities_bound(self, inequalities, var_domains):
        """Every variable of an extracted inequality must be bound by the rule."""
        for side in (x for pair in inequalities for x in pair):
            if self._is_variable(side) and side not in var_domains:
                raise ValueError(
                    f"Inequality on `{side}`, which no positive atom in the rule binds")

    def _satisfies_inequalities(self, substitution, inequalities):
        """Return True iff all inequality constraints pass for this substitution."""
        for lhs, rhs in inequalities:
            lv = substitution.get(lhs, lhs)
            rv = substitution.get(rhs, rhs)
            if str(lv) == str(rv):
                return False
        return True

    # ------------------------------------------------------------------
    # Relevance grounding: forward-chaining from base facts
    # ------------------------------------------------------------------

    def _domains_from_derivable(self, body_node, derivable):
        """Compute variable domains by matching body subscripts against derivable atoms.

        For each subscript `pred[A, B, ...]` in the body, find all (pred, args) tuples
        in derivable that match the pattern (constants must equal, variables are free).
        Returns a dict mapping variable name → set of possible ground values.
        """
        positive: dict[str, set] = {}
        negative: dict[str, set] = {}
        for child, negated in self._atoms_by_polarity(body_node):
            pred, args = self._parse_subscript(child)
            if pred is None or not args:
                continue
            domains = negative if negated else positive
            for (dpred, dargs) in derivable:
                if dpred != pred or len(dargs) != len(args):
                    continue
                # Check constant positions match
                ok = True
                for parg, darg in zip(args, dargs):
                    if not self._is_variable(parg) and str(parg) != str(darg):
                        ok = False
                        break
                if ok:
                    for parg, darg in zip(args, dargs):
                        if self._is_variable(parg):
                            domains.setdefault(str(parg), set()).add(str(darg))
        return self._merge_domains(positive, negative)

    def _body_is_derivable(self, node, derivable_names: set) -> bool:
        """True iff the ground body can possibly hold, given the derivable atoms.

        A positive atom can hold only if it is derivable. A negated literal never rules
        a body out: if its atom is not derivable, the literal is certainly true. A
        disjunction can hold if either side can.
        """
        known_preds = set(self.predicate_domains.keys())

        def is_atom(name):
            return any(name == pred or name.startswith(pred + '__') for pred in known_preds)

        def may_hold(n):
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.Invert, ast.Not)):
                return True
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitAnd):
                return may_hold(n.left) and may_hold(n.right)
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitOr):
                return may_hold(n.left) or may_hold(n.right)
            if isinstance(n, ast.BoolOp):
                combine = all if isinstance(n.op, ast.And) else any
                return combine(may_hold(v) for v in n.values)
            if isinstance(n, ast.Constant) and isinstance(n.value, bool):
                return n.value
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                return not is_atom(n.id) or n.id in derivable_names
            return all(may_hold(child) for child in ast.iter_child_nodes(n))

        return may_hold(node)

    def _head_args_from_fo_stmt(self, stmt):
        """Return (pred, head_args) for a relational rule, or (None, None) for an inhibitory
        one (`d[X, False] :- ...` never derives d)."""
        if not self._is_first_order_stmt(stmt):
            return None, None
        pred, args, _, negated = self._split_head(stmt.target)
        if negated:
            return None, None
        return pred, args

    def _derivation_rules(self, stmt):
        """The `(pred, head_args, body)` rules a statement derives atoms by: one for a
        relational rule (none for an inhibitory one), one per relational head of an AD rule."""
        ad_rule = self._ad_rule_parts(stmt)
        if ad_rule is not None:
            heads, body = ad_rule
            return [(pred, args, body) for pred, args, _ in heads if args]
        pred, head_args = self._head_args_from_fo_stmt(stmt)
        if pred is None or head_args is None:
            return []
        return [(pred, head_args, stmt.annotation)]

    @staticmethod
    def _flatten_or(node):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return PLPGroundingTransformer._flatten_or(node.left) + PLPGroundingTransformer._flatten_or(node.right)
        return [node]

    def _ad_rule_parts(self, stmt):
        """`h1[..., w1] | h2[..., w2] <= body` → `([(pred, args, weight), ...], body)`, else None.

        An annotated disjunction with a body, ProbLog's `w1::h1; w2::h2 :- body`. (`:-`
        cannot follow a `|` expression in Python syntax, so the body is written after `<=`.)
        """
        if not isinstance(stmt, ast.Expr):
            return None
        v = stmt.value
        if not (isinstance(v, ast.Compare) and len(v.ops) == 1 and isinstance(v.ops[0], ast.LtE)):
            return None
        if not self._is_disjunction_of_heads(v.left) and not isinstance(v.left, ast.Subscript):
            return None
        heads = []
        for h in self._flatten_or(v.left):
            pred, args, weight, negated = self._split_head(h)
            if negated:
                raise ValueError(f"Inhibitory head in an annotated disjunction: {ast.unparse(h)}")
            if weight is None:
                raise ValueError(f"Head of an annotated disjunction needs a probability: {ast.unparse(h)}")
            heads.append((pred, args, weight))
        return heads, v.comparators[0]

    def _ground_ad_rule(self, heads, body_raw):
        """Ground `w1::h1; w2::h2 :- body`: each ground instance of the clause (over all
        its variables, as in ProbLog) is an independent choice among its heads, written as
        a fresh AD over choice atoms plus one rule per head:

            h1__adr<n>[w1] | h2__adr<n>[w2]
            h1 :- body & h1__adr<n>
            h2 :- body & h2__adr<n>
        """
        body, inequalities = self._extract_inequalities(body_raw)
        head_vars = {a for _, args, _ in heads for a in args if self._is_variable(a)}
        body = self._expand_local_negations(body, head_vars | self._positive_vars(body))
        var_domains = self._get_variable_domains(body)
        for v in head_vars:
            if v not in var_domains:
                var_domains[v] = set(self.constants)
        self._check_inequalities_bound(inequalities, var_domains)

        out = []
        for substitution in self._enumerate_substitutions(var_domains):
            if not self._satisfies_inequalities(substitution, inequalities):
                continue
            ground_heads = []
            for pred, args, weight in heads:
                gargs = [substitution.get(a, a) for a in args]
                ground_heads.append((pred, gargs, self._ground_name(pred, gargs) if args else pred, weight))
            relational = [g for pred, gargs, g, _ in ground_heads if gargs]
            if (self._derivable_names is not None and relational
                    and not any(g in self._derivable_names for g in relational)):
                continue  # the body cannot hold
            for pred, gargs, _, _ in ground_heads:
                for i, arg in enumerate(gargs):
                    self.predicate_domains.setdefault(pred, {}).setdefault(i, set()).add(arg)
            ground_body = self._substitute_node(body, substitution)
            n = self._ad_rule_counter
            self._ad_rule_counter += 1
            choices = [f"{g}__adr{n}" for _, _, g, _ in ground_heads]
            ad = None
            for choice, (_, _, _, weight) in zip(choices, ground_heads):
                atom = ast.Subscript(value=ast.Name(id=choice, ctx=ast.Load()),
                                     slice=ast.Constant(weight), ctx=ast.Load())
                ad = atom if ad is None else ast.BinOp(left=ad, op=ast.BitOr(), right=atom)
            out.append(ast.Expr(value=ad))
            for choice, (_, _, g, _) in zip(choices, ground_heads):
                out.append(ast.AnnAssign(
                    target=ast.Name(id=g, ctx=ast.Store()),
                    annotation=ast.BinOp(left=copy.deepcopy(ground_body), op=ast.BitAnd(),
                                         right=ast.Name(id=choice, ctx=ast.Load())),
                    value=None,
                    simple=1,
                ))
        return out

    def _compute_derivable(self, fo_stmts: list) -> set:
        """Forward-chain from explicitly declared facts to find all derivable ground atoms.

        Returns a set of ground name strings (e.g. 'edge__n1__n2', 'path__n1__n5').
        Also updates self.predicate_domains with domains of derived predicates.
        """
        # Seed with explicitly declared base facts (weight > 0 or any explicit declaration)
        derivable: set[tuple] = set(self._ground_atoms)
        derivable_names: set[str] = {
            self._ground_name(p, list(a)) for p, a in derivable
        }

        rules = [rule for stmt in fo_stmts for rule in self._derivation_rules(stmt)]
        changed = True
        while changed:
            changed = False
            for pred, head_args, body_raw in rules:
                body, inequalities = self._extract_inequalities(body_raw)

                # Variable domains restricted to currently derivable atoms
                var_domains = self._domains_from_derivable(body, derivable)
                for v in head_args:
                    if self._is_variable(v) and v not in var_domains:
                        var_domains[v] = set(self.constants) # type: ignore
                if not var_domains and any(self._is_variable(v) for v in head_args):
                    continue  # no domain info yet

                for subst in self._enumerate_substitutions(var_domains):
                    if not self._satisfies_inequalities(subst, inequalities):
                        continue
                    ground_head_args = tuple(str(subst.get(str(a), a)) for a in head_args)
                    atom = (pred, ground_head_args)
                    if atom in derivable:
                        continue
                    ground_body = self._substitute_node(body, subst, partial=True)
                    if self._body_is_derivable(ground_body, derivable_names):
                        derivable.add(atom)
                        gname = self._ground_name(pred, list(ground_head_args))
                        derivable_names.add(gname)
                        for i, arg in enumerate(ground_head_args):
                            self.predicate_domains.setdefault(pred, {}).setdefault(i, set()).add(arg)
                        changed = True

        return derivable_names

    def _body_has_subscripts(self, node):
        """Return True if the node contains any Subscript with a Name value (a predicate call)."""
        for child in ast.walk(node):
            if isinstance(child, ast.Subscript) and isinstance(child.value, ast.Name):
                return True
        return False

    def _has_subscript_body_plain_head(self, stmt):
        """True if stmt is a rule with an argument-free head (`a`, `a[0.4]`) whose body
        contains subscript atoms; grounding it needs the predicate domains."""
        return self._is_propositional_rule(stmt) and self._body_has_subscripts(stmt.annotation)

    def _is_propositional_rule(self, stmt):
        """A rule whose head has no arguments, `a :- ...` or annotated `a[0.4] :- ...`,
        and whose body has atoms to ground or comparisons to evaluate."""
        if not isinstance(stmt, ast.AnnAssign) or _eval_weight(stmt.annotation) is not None:
            return False
        target = stmt.target
        if isinstance(target, ast.Subscript):
            pred, args, _, _ = self._split_head(target)
            if pred is None or args:
                return False
        elif not isinstance(target, ast.Name):
            return False
        return self._body_has_subscripts(stmt.annotation) or any(
            _is_term_comparison(n) for n in ast.walk(stmt.annotation))

    def _ground_propositional_rule(self, node):
        """Ground the body of a rule whose head has no arguments: rewrite body atoms to
        ground names, one rule per substitution of the body's variables (an existential
        body becomes a disjunction of rules). The head, with any annotation, is kept."""
        target = node.target
        body, inequalities = self._extract_inequalities(node.annotation)
        body = self._expand_local_negations(body, self._positive_vars(body))
        var_domains = self._get_variable_domains(body)
        self._check_inequalities_bound(inequalities, var_domains)
        if not var_domains:
            if not self._satisfies_inequalities({}, inequalities):
                return []
            node.annotation = self._substitute_node(body, {})
            return node
        rules = []
        for substitution in self._enumerate_substitutions(var_domains):
            if not self._satisfies_inequalities(substitution, inequalities):
                continue
            rules.append(ast.AnnAssign(
                target=copy.deepcopy(target),
                annotation=self._substitute_node(body, substitution),
                value=None,
                simple=1,
            ))
        return rules

    def visit_AnnAssign(self, node):
        target = node.target

        if self._is_propositional_rule(node):
            return self._ground_propositional_rule(node)
        if not isinstance(target, ast.Subscript):
            return node

        # a fact: every subscript element is an argument (`p[n1]: 0.3`, `p[1]: 1.0`)
        ann_weight = _eval_weight(node.annotation)
        if ann_weight is not None:
            pred, args = self._parse_subscript(target)
            if not args:
                return node
            if not self._is_first_order(args):
                self._register_ground_fact(pred, args)
                ground = self._ground_name(pred, args)
                return ast.AnnAssign(
                    target=ast.Name(id=ground, ctx=ast.Store()),
                    annotation=ast.Constant(ann_weight),
                    value=None,
                    simple=1,
                )
            raise ValueError(f"Cannot have variables in weight declaration: {pred}[{args}]")

        pred, head_args, weight, negated = self._split_head(target)
        if not head_args:
            # propositional weighted / inhibitory head: b[0.4] :- c, b[False] :- c
            return node

        # a rule over a relational head, ground (`h[a, 0.3] :- b`) or first order
        body, inequalities = self._extract_inequalities(node.annotation)
        head_vars = {a for a in head_args if self._is_variable(a)}
        body = self._expand_local_negations(body, head_vars | self._positive_vars(body))
        var_domains = self._get_variable_domains(body)
        for v in head_args:
            if self._is_variable(v) and v not in var_domains:
                var_domains[v] = set(self.constants)
        self._check_inequalities_bound(inequalities, var_domains)

        ground_rules = []
        for substitution in self._enumerate_substitutions(var_domains):
            if not self._satisfies_inequalities(substitution, inequalities):
                continue
            ground_head_args = [substitution.get(a, a) for a in head_args]
            gname = self._ground_name(pred, ground_head_args)
            # Relevance filter: skip atoms not reachable by forward-chaining
            if self._derivable_names is not None and gname not in self._derivable_names:
                continue
            if not negated:
                for i, arg in enumerate(ground_head_args):
                    self.predicate_domains.setdefault(pred, {}).setdefault(i, set()).add(arg)
            ground_rules.append(ast.AnnAssign(
                target=self._annotated_head(gname, weight, negated),
                annotation=self._substitute_node(body, substitution),
                value=None,
                simple=1,
            ))
        return ground_rules

    def _is_first_order_stmt(self, stmt):
        """A rule (not a fact) whose head has arguments, ground or not. All of these are
        grounded together, so ground heads also register their constants and take part
        in forward chaining."""
        if not isinstance(stmt, ast.AnnAssign) or not isinstance(stmt.target, ast.Subscript):
            return False
        if _eval_weight(stmt.annotation) is not None:
            return False
        pred, args, _, _ = self._split_head(stmt.target)
        return pred is not None and bool(args)

    def _visit_stmt(self, stmt):
        result = self.visit(stmt)
        if isinstance(result, list):
            return result
        if result is not None:
            return [result]
        return []

    def visit_FunctionDef(self, node):
        # Rename every `_` to a unique anonymous variable (ANON0, ANON1, …) so
        # wildcards are treated as independent existential variables during grounding.
        renamer = _WildcardRenamer()
        node.body = [renamer.visit(stmt) for stmt in node.body]

        new_body = []
        deferred_fo = []   # first-order subscript-head rules (may register new predicate domains)
        deferred_wc = []   # plain-Name-head rules with subscript bodies (depend on predicate domains)
        deferred_q  = []   # query/evidence calls with wildcard subscripts (need all domains known)

        for stmt in node.body:
            if self._is_first_order_stmt(stmt) or self._ad_rule_parts(stmt) is not None:
                deferred_fo.append(stmt)
            elif self._has_subscript_body_plain_head(stmt):
                deferred_wc.append(stmt)
            elif self._is_wildcard_query_stmt(stmt):
                deferred_q.append(stmt)
            else:
                new_body.extend(self._visit_stmt(stmt))

        # Heads of first-order rules are predicates even when none of their atoms turns out
        # to be derivable; registering them lets body atoms like `~hit[x]` be grounded to
        # `hit__x` (an undefined, hence false, atom) instead of being left unresolved.
        for stmt in deferred_fo:
            ad_rule = self._ad_rule_parts(stmt)
            preds = ([pred for pred, args, _ in ad_rule[0] if args] if ad_rule is not None
                     else [self._split_head(stmt.target)[0]])
            for pred in preds:
                if pred is not None:
                    self.predicate_domains.setdefault(pred, {})

        # Relevance grounding: forward-chain from base facts to find only derivable atoms.
        # This also populates predicate_domains for derived predicates.
        self._derivable_names = self._compute_derivable(deferred_fo)

        # First deferred pass: first-order subscript-head rules (only emit derivable groundings)
        for stmt in deferred_fo:
            new_body.extend(self._visit_stmt(stmt))

        # Second deferred pass: plain-Name-head rules with subscript bodies (uses those domains)
        for stmt in deferred_wc:
            new_body.extend(self._visit_stmt(stmt))

        # Third deferred pass: wildcard query/evidence calls (all predicate domains now known)
        for stmt in deferred_q:
            new_body.extend(self._visit_stmt(stmt))

        node.body = new_body
        return node

    def _is_wildcard_query_stmt(self, stmt):
        """True for query(pred[ANON*]) / evidence(pred[ANON*], …) calls with variable subscripts."""
        if not isinstance(stmt, ast.Expr):
            return False
        val = stmt.value
        if not isinstance(val, ast.Call) or not isinstance(val.func, ast.Name):
            return False
        if val.func.id not in ('query', 'evidence'):
            return False
        inner = val.args[0] if val.args else None
        if not isinstance(inner, ast.Subscript):
            return False
        pred, args = self._parse_subscript(inner)
        return pred is not None and self._is_first_order(args)

    def _ground_annotated_disjunction(self, node):
        """`p[n1, 0.3] | p[n2, 0.4]` → `p__n1[0.3] | p__n2[0.4]`, registering the atoms
        like facts. Plain-name heads (`a[0.3] | b[0.7]`) are left as they are."""
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            node.left = self._ground_annotated_disjunction(node.left)
            node.right = self._ground_annotated_disjunction(node.right)
            return node
        pred, args, weight, negated = self._split_head(node)
        if not args:
            return node
        if negated:
            raise ValueError(f"Inhibitory head in an annotated disjunction: {ast.unparse(node)}")
        if self._is_first_order(args):
            raise ValueError(
                f"First-order annotated disjunction without a body: {ast.unparse(node)}. "
                f"Bind its variables with a body, `... <= body`")
        self._register_ground_fact(pred, args)
        name = self._ground_name(pred, args)
        if weight is None:
            return ast.Name(id=name, ctx=ast.Load())
        return ast.Subscript(value=ast.Name(id=name, ctx=ast.Load()),
                             slice=ast.Constant(weight), ctx=ast.Load())

    @staticmethod
    def _is_disjunction_of_heads(node):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return (PLPGroundingTransformer._is_disjunction_of_heads(node.left)
                    and PLPGroundingTransformer._is_disjunction_of_heads(node.right))
        return isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)

    def visit_Expr(self, node):
        val = node.value

        ad_rule = self._ad_rule_parts(node)
        if ad_rule is not None:
            return self._ground_ad_rule(*ad_rule)

        if isinstance(val, ast.BinOp) and isinstance(val.op, ast.BitOr) and self._is_disjunction_of_heads(val):
            node.value = self._ground_annotated_disjunction(val)
            return node

        if isinstance(val, ast.Subscript) and isinstance(val.value, ast.Name):
            pred, args = self._parse_subscript(val)
            if pred and args and not self._is_first_order(args):
                self._register_ground_fact(pred, args)
                ground = self._ground_name(pred, args)
                return ast.Expr(value=ast.Name(id=ground, ctx=ast.Load()))

        if isinstance(val, ast.Call) and isinstance(val.func, ast.Name):
            if val.func.id in ("query", "evidence"):
                inner = val.args[0] if val.args else None
                if isinstance(inner, ast.Subscript):
                    pred, args = self._parse_subscript(inner)
                    if pred and not self._is_first_order(args):
                        ground = self._ground_name(pred, args)
                        val.args[0] = ast.Name(id=ground, ctx=ast.Load())
                        return node
                    # Wildcard/variable subscript: expand to one call per ground instance.
                    # Predicate domains are available because this runs in deferred_q pass.
                    if pred and self._is_first_order(args):
                        var_domains = {}
                        for i, arg in enumerate(args):
                            if self._is_variable(arg):
                                var_domains[arg] = set(
                                    self.predicate_domains.get(pred, {}).get(i, set())
                                )
                        if var_domains:
                            extra_args = val.args[1:]  # e.g. truth value for evidence
                            result = []
                            for substitution in self._enumerate_substitutions(var_domains):
                                ground_args = [substitution.get(a, a) for a in args]
                                ground_name = self._ground_name(pred, ground_args)
                                result.append(ast.Expr(value=ast.Call(
                                    func=ast.Name(id=val.func.id, ctx=ast.Load()),
                                    args=[ast.Name(id=ground_name, ctx=ast.Load())] + extra_args,
                                    keywords=[],
                                )))
                            return result
                if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name):
                    pred = inner.func.id
                    args = [a.id for a in inner.args if isinstance(a, ast.Name)]
                    if args and not self._is_first_order(args):
                        ground = self._ground_name(pred, args)
                        val.args[0] = ast.Name(id=ground, ctx=ast.Load())
                        return node

        return node


class _WildcardRenamer(ast.NodeTransformer):
    """Renames each anonymous variable `_` to a unique uppercase name ANON0, ANON1, …

    Each occurrence of `_` gets a fresh name so wildcards are independent
    (matching standard Prolog semantics where `_` is always a distinct variable).
    """
    def __init__(self):
        self._counter = 0

    def visit_Name(self, node):
        if node.id == '_':
            name = f'ANON{self._counter}'
            self._counter += 1
            return ast.Name(id=name, ctx=node.ctx)
        return node


def _is_term_comparison(node):
    """`X != Y` or `X == a`: a single equality test between variables or constants."""
    return (isinstance(node, ast.Compare) and len(node.ops) == 1
            and isinstance(node.ops[0], (ast.Eq, ast.NotEq))
            and all(isinstance(n, (ast.Name, ast.Constant)) for n in (node.left, node.comparators[0])))


class _PLPSubstituter(ast.NodeTransformer):

    def __init__(self, substitution, grounding):
        self.substitution = substitution
        self.grounding = grounding

    def _term_value(self, node):
        """The ground value of a comparison operand, or None while it is an unbound variable."""
        if isinstance(node, ast.Constant):
            return str(node.value)
        if self.grounding._is_variable(node.id):
            value = self.substitution.get(node.id)
            return None if value is None else str(value)
        return node.id

    def visit_Compare(self, node):
        """Fold `X != Y` / `X == Y` to a constant once both sides are ground, wherever it
        occurs in the body (under `~`, inside `|`, ...)."""
        self.generic_visit(node)
        if not _is_term_comparison(node):
            return node
        left, right = self._term_value(node.left), self._term_value(node.comparators[0])
        if left is None or right is None:
            # substitute the bound side; the other is bound later (e.g. by the head)
            if left is not None:
                node.left = ast.Name(id=left, ctx=ast.Load())
            if right is not None:
                node.comparators = [ast.Name(id=right, ctx=ast.Load())]
            return node
        return ast.Constant((left == right) == isinstance(node.ops[0], ast.Eq))

    def visit_Subscript(self, node):
        self.generic_visit(node)

        if not isinstance(node.value, ast.Name):
            return node

        pred, args = self.grounding._parse_subscript(node)
        if pred is None:
            return node

        ground_args = []
        for arg in args:
            if self.grounding._is_variable(arg) and arg in self.substitution:
                ground_args.append(self.substitution[arg])
            else:
                ground_args.append(arg)

        # Some variable still unresolved: substitute the bound ones, keep the atom
        if any(self.grounding._is_variable(a) for a in ground_args):
            elts = [
                ast.Name(id=a, ctx=ast.Load()) if isinstance(a, str)
                else a if isinstance(a, ast.AST) else ast.Constant(a)
                for a in ground_args
            ]
            node.slice = elts[0] if len(elts) == 1 else ast.Tuple(elts=elts, ctx=ast.Load())
            return node

        # Only rewrite known predicates — avoids clobbering unrelated subscript expressions
        if pred not in self.grounding.predicate_domains:
            return node

        ground_name = self.grounding._ground_name(pred, ground_args)
        return ast.Name(id=ground_name, ctx=ast.Load())

class PLPSemantics(ast.NodeVisitor):
    """Extracts semantic formulas from the compiled PLP program AST.

    Visits the compiled (transformed) AST and extracts:
      - biconditionals: rule assignments like `b = a and (not c)` → `b <-> (a & ~c)`
      - categoricals: AD mutual exclusion asserts like `assert sum([a,b,c]) == 1`
      - evidence: sampler assignments with IfExp like `a = ... if False else True`
    """

    def __init__(self, mapper, keep: set[str] | None = None):
        self.mapper = mapper
        self.keep = keep  # derived atoms whose rules are encoded (None: all)
        self._formulas = []
        self._conditionals = []
        self._categoricals = []
        self._evidence = {}

    @property
    def formulas(self):
        return self._formulas

    @property
    def conditionals(self):
        return self._conditionals

    @property
    def categoricals(self):
        return self._categoricals

    @property
    def evidence(self):
        return self._evidence

    @property
    def evidence_formula(self):
        """Build conjunction of evidence literals: e.g., {a: True, b: False} → a ∧ ¬b"""
        if not self._evidence:
            return None
        formula = None
        for name, truth in self._evidence.items():
            lit = self.mapper.Symbol(name, return_val=True)
            if not truth:
                lit = self.mapper.Not(lit)
            formula = lit if formula is None else self.mapper.And(formula, lit)
        return formula

    def _is_sampler(self, node):
        """Check if an Assign value is a np.random.random() < weight expression."""
        if isinstance(node, ast.Compare):
            return isinstance(node.left, ast.Call)
        if isinstance(node, ast.IfExp):
            return self._is_sampler(node.body)
        return False

    def visit_Assign(self, node):
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            return
        name = node.targets[0].id
        val = node.value

        # evidence: a = np.random.random() < 0.9 if False else True
        if isinstance(val, ast.IfExp) and isinstance(val.test, ast.Constant) and val.test.value is False:
            assert isinstance(val.orelse, ast.Constant)
            self._evidence[name] = val.orelse.value
            return

        # sampler: a = np.random.random() < 0.9 — skip, weight already tracked
        if self._is_sampler(val):
            return

        # rule assignment: b = <bool_expr> → biconditional b <-> rhs
        # ast.Constant excluded: fixpoint init `head = False` must not create head ↔ False
        if isinstance(val, (ast.BoolOp, ast.UnaryOp, ast.Name)):
            if self.keep is not None and name not in self.keep:
                return
            lhs = extract_cond(self.mapper, test=ast.Name(id=name, ctx=ast.Load()), relax=True)
            rhs = extract_cond(self.mapper, test=val, relax=True)
            self._formulas.append(self.mapper.Biconditional(lhs, rhs))

    def _build_exactly_one(self, names):
        """Build exactly-one constraint: (a ∨ b ∨ c) ∧ (¬a ∨ ¬b) ∧ (¬a ∨ ¬c) ∧ (¬b ∨ ¬c)"""
        syms = [self.mapper.Symbol(n, return_val=True) for n in names]

        # at least one
        formula = syms[0]
        for s in syms[1:]:
            formula = self.mapper.Or(formula, s)

        # at most one: pairwise mutual exclusion
        for i in range(len(syms)):
            for j in range(i + 1, len(syms)):
                clause = self.mapper.Or(self.mapper.Not(syms[i]), self.mapper.Not(syms[j]))
                formula = self.mapper.And(formula, clause)

        return formula

    def visit_Assert(self, node):
        # AD mutual exclusion: assert sum([a, b, c]) == 1
        if isinstance(node.test, ast.Compare):
            left = node.test.left
            if isinstance(left, ast.Call) and isinstance(left.func, ast.Name) and left.func.id == 'sum':
                if left.args and isinstance(left.args[0], ast.List):
                    names = [
                        elt.id for elt in left.args[0].elts
                        if isinstance(elt, ast.Name)
                    ]


                    self._categoricals.append(names)
                    self._formulas.append(self._build_exactly_one(names))
                    return

        # evidence assertions on rule heads: assert b / assert not b
        if isinstance(node.test, (ast.Name, ast.UnaryOp)):
            formula = extract_cond(self.mapper, test=node.test, relax=True)
            self._conditionals.append(formula)

    def visit_FunctionDef(self, node):
        self.generic_visit(node)


class PLPTransformer(ast.NodeTransformer):
    """
    Transforms the raw AST of the input program to a Python AST that can be executed. 
    Serves as the foundation of the transformation pipeline for the constraint language.

    Attributes: 
        fact_weights (dict): 
            A dictionary mapping ground facts to their weights. E.g., {"s__a": 0.9}
        rule_heads (list): 
            A list of the heads of all rules in the program. E.g., ["alarm"]
        rule_weights (dict): 
            A dictionary mapping rule heads to their weights. E.g., {"alarm": 0.5}
        queries (list): 
            A list of all queries in the program. E.g., ["alarm"]
        evidence (dict): 
            A dictionary mapping ground facts to their observed values. E.g., {"s__a": True}


    """
    def __init__(self, variable_weights: dict[str, float] | None = None):
        self.variable_weights = variable_weights or {}
        self.fact_weights = {}
        self.clause_weights = {}  # {"b__w0": 0.4} — separate sampler per weighted rule
        self.rules = {}          # {"b": [body_expr1, body_expr2, ...]}
        self.neg_rules = {}      # {"b": [inh_body1, ...]} from b[False] :- ...
        self.rule_order = []     # preserve first-seen order of heads
        self._weight_counter = {}  # {"b": 0, ...} — counter for naming b__w0, b__w1
        self.queries = []
        self.evidence = {}
        self._ad_variables = set()
        self._categorical_groups = []  # [["a", "b", "c"], ...] — AD groups
        self._fact_occurrences = {}  # {"b": [0.3, 0.6]} — one weight per fact statement
        self.unrolled_vars = set()  # iteration copies of recursive heads, p__it1, ...
        self._ad_asserts = []        # the exactly-one assert of each AD group, by group index
        self._ad_group_weights = []  # the weight of each choice of each AD group

    def _parse_head(self, node):
        """Returns (name, weight, inhibitory).

        e1             → ('e1', None, False)
        e1[0.8]        → ('e1', 0.8, False)
        e1[1/9]        → ('e1', 0.111…, False)   # fraction literal
        e1[False]      → ('e1', None, True)
        e1[0.2, False] → ('e1', 0.2, True)
        """
        if isinstance(node, ast.Subscript):
            assert isinstance(node.value, ast.Name)
            slc = node.slice
            if isinstance(slc, ast.Tuple):
                vals = []
                for e in slc.elts:
                    if isinstance(e, ast.Constant):
                        vals.append(e.value)
                    else:
                        v = _eval_numeric(e)
                        if v is not None:
                            vals.append(v)
                weight = next((v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)), None)
                inhibitory = False in vals
                return node.value.id, weight, inhibitory
            if isinstance(slc, ast.Constant):
                if slc.value is False:
                    return node.value.id, None, True
                return node.value.id, slc.value, False
            # Numeric expression weight (e.g. 1/9, 3/4)
            v = _eval_numeric(slc)
            if v is not None:
                return node.value.id, v, False
            raise ValueError(f"Unsupported head subscript: {ast.dump(slc)}")
        assert isinstance(node, ast.Name)
        return node.id, None, False
    
    def _body_to_expr(self, node):
        """Convert & | ~ to and / or / not."""
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd):
            left = self._body_to_expr(node.left)
            right = self._body_to_expr(node.right)
            return ast.BoolOp(op=ast.And(), values=[left, right])
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            left = self._body_to_expr(node.left)
            right = self._body_to_expr(node.right)
            return ast.BoolOp(op=ast.Or(), values=[left, right])
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
            return ast.UnaryOp(op=ast.Not(), operand=self._body_to_expr(node.operand))
        return node
    
    def _add_rule(self, head_name, weight, body_expr):
        self._check_weight(head_name, weight)
        if weight is not None:
            idx = self._weight_counter.get(head_name, 0)
            self._weight_counter[head_name] = idx + 1
            w_name = f"{head_name}__w{idx}"
            self.clause_weights[w_name] = weight
            self.variable_weights[w_name] = weight
            body_expr = ast.BoolOp(
                op=ast.And(),
                values=[
                    ast.Name(id=w_name, ctx=ast.Load()),
                    body_expr,
                ],
            )
        if head_name not in self.rules:
            self.rules[head_name] = []
            self.rule_order.append(head_name)
        self.rules[head_name].append(body_expr)

    def _add_neg_rule(self, head_name, body_expr, weight=None):
        self._check_weight(head_name, weight)
        if weight is not None:
            idx = self._weight_counter.get(head_name, 0)
            self._weight_counter[head_name] = idx + 1
            w_name = f"{head_name}__w{idx}"
            self.clause_weights[w_name] = weight
            self.variable_weights[w_name] = weight
            body_expr = ast.BoolOp(
                op=ast.And(),
                values=[
                    ast.Name(id=w_name, ctx=ast.Load()),
                    body_expr,
                ],
            )
        if head_name not in self.neg_rules:
            self.neg_rules[head_name] = []
        self.neg_rules[head_name].append(body_expr)
        if head_name not in self.rules:
            self.rules[head_name] = []
            self.rule_order.append(head_name)

    def _strip_usub(self, node):
        """Strip the USub introduced by :- syntax, handling operator precedence."""
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return node.operand
        # USub consumed by first operand due to precedence — strip from leftmost leaf
        if isinstance(node, ast.BinOp):
            node.left = self._strip_usub(node.left)
            return node
        return node
    
    def _collect_ad_pairs(self, node):
        """Recursively collect (name, weight) from chained BitOr of Subscripts."""
        if isinstance(node, ast.Subscript):
            name, weight, _ = self._parse_head(node)
            return [(name, weight)]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return self._collect_ad_pairs(node.left) + self._collect_ad_pairs(node.right)
        raise ValueError(f"Unexpected node in annotated disjunction: {ast.dump(node)}")


    def _process_annotated_disjunction(self, node):
        """a[0.3] | b[0.5] | c[0.1] → collect weights, return mutual exclusion assert.
        
        
        """
        pairs = self._collect_ad_pairs(node)  # [("a", 0.3), ("b", 0.5), ("c", 0.1)]

        prob_sum = 0.0
        self._categorical_groups.append([name for name, _ in pairs])
        for name, weight in pairs:
            self.fact_weights[name] = weight
            self.variable_weights[name] = weight  # type: ignore
            self._ad_variables.add(name)
            self._check_weight(name, weight)
            prob_sum += weight

        _WEIGHT_TOL = 1e-9
        if prob_sum > 1.0 + _WEIGHT_TOL:
            raise ValueError(f"Probabilities in annotated disjunction sum to > 1: {prob_sum}")

        names = [name for name, _ in pairs]

        if 1.0 - prob_sum > _WEIGHT_TOL:
            none_name = "__".join(names) + "__none"
            none_weight = round(1.0 - prob_sum, 10)
            self.fact_weights[none_name] = none_weight
            self.variable_weights[none_name] = none_weight
            self._ad_variables.add(none_name)
            names.append(none_name)
            self._categorical_groups[-1].append(none_name)

        self._ad_group_weights.append(
            [w for _, w in pairs] + ([self.fact_weights[names[-1]]] if len(names) > len(pairs) else []))
        assertion = ast.Assert(
            test=ast.Compare(
                left=ast.Call(
                    func=ast.Name(id='sum', ctx=ast.Load()),
                    args=[ast.List(
                        elts=[ast.Name(id=n, ctx=ast.Load()) for n in names],
                        ctx=ast.Load(),
                    )],
                    keywords=[],
                ),
                ops=[ast.Eq()],
                comparators=[ast.Constant(1)],
            ),
        )
        self._ad_asserts.append(assertion)
        return assertion
    def _is_annotated_disjunction(self, node):
        """Check if a BinOp(BitOr) chain consists entirely of Subscript nodes (weighted heads)."""
        if isinstance(node, ast.Subscript):
            return True
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return self._is_annotated_disjunction(node.left) and self._is_annotated_disjunction(node.right)
        return False

    @staticmethod
    def _check_weight(name, weight):
        if weight is None:
            return
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0.0 <= weight <= 1.0:
            raise ValueError(f"Probability of {name} must be a number in [0, 1], got {weight!r}")

    def _add_fact(self, name, weight):
        self._check_weight(name, weight)
        self._fact_occurrences.setdefault(name, []).append(weight)
        self.fact_weights[name] = weight
        self.variable_weights[name] = weight  # type: ignore

    def _split_shared_ad_atoms(self):
        """Give an AD atom its own choice variable when it has other causes too.

        An atom of an annotated disjunction that is also a rule head, a fact, or an atom
        of another AD (``0.3::x; 0.7::y. x :- c.``) becomes a rule head over a fresh
        choice ``x__ad<group>``, which takes its place in the AD, so its causes combine
        by noisy-or rather than the AD's choice standing for the atom itself.
        """
        heads = set(self.rules) | set(self.neg_rules)
        counts: dict[str, int] = {}
        for group in self._categorical_groups:
            for name in group:
                counts[name] = counts.get(name, 0) + 1
        shared = {
            name for name in counts
            if counts[name] > 1 or name in heads or name in self._fact_occurrences
        }
        for g, group in enumerate(self._categorical_groups):
            for j, name in enumerate(group):
                if name not in shared:
                    continue
                choice = f"{name}__ad{g}"
                weight = self._ad_group_weights[g][j]
                group[j] = choice
                self.fact_weights[choice] = weight
                self.variable_weights[choice] = weight
                self._ad_variables.add(choice)
                for elt in self._ad_asserts[g].test.left.args[0].elts:  # type: ignore
                    if elt.id == name:
                        elt.id = choice
                self._add_rule(name, None, ast.Name(id=choice, ctx=ast.Load()))
        for name in shared:
            self.fact_weights.pop(name, None)
            self.variable_weights.pop(name, None)
            self._ad_variables.discard(name)

    def _split_shared_facts(self):
        """Give every fact statement its own independent choice, as in ProbLog.

        An atom stated as a fact more than once (``0.3::a. 0.6::a.``), or stated as a
        fact and also derived by rules, becomes a rule head with one fresh fact per
        statement, ``a :- a__f0``, ``a :- a__f1``, so its causes combine by noisy-or
        instead of the last statement overwriting the others.
        """
        heads = set(self.rules) | set(self.neg_rules)
        for name, weights in self._fact_occurrences.items():
            if name in self._ad_variables or (len(weights) < 2 and name not in heads):
                continue
            self.fact_weights.pop(name, None)
            self.variable_weights.pop(name, None)
            for k, weight in enumerate(weights):
                fact = f"{name}__f{k}"
                self.fact_weights[fact] = weight
                self.variable_weights[fact] = weight
                self._add_rule(name, None, ast.Name(id=fact, ctx=ast.Load()))

    def _process_stmt(self, stmt):
        """Process a single statement, collecting into self state."""
        # rule: a :- (b & c) or a[0.8] :- b, a:0.8 (a weighted fact without a body)
        if isinstance(stmt, ast.AnnAssign):
            head_name, weight, inhibitory = self._parse_head(stmt.target)

            ### weighted fact, no body (annotation is a numeric literal or fraction like 1/9)
            ann_weight = _eval_weight(stmt.annotation)
            if ann_weight is not None:
                self._add_fact(head_name, ann_weight)
                return None

            body = self._strip_usub(stmt.annotation)  # strip USub
            body_expr = self._body_to_expr(body)
            if inhibitory:
                self._add_neg_rule(head_name, body_expr, weight)
            else:
                self._add_rule(head_name, weight, body_expr)
            return None

        if isinstance(stmt, ast.Expr):
            val = stmt.value

            # query(a) / evidence(b, True)
            if isinstance(val, ast.Call) and isinstance(val.func, ast.Name):
                if val.func.id == "query":
                    assert isinstance(val.args[0], ast.Name)
                    self.queries.append(val.args[0].id)
                    return None
                if val.func.id == "evidence":
                    assert isinstance(val.args[0], ast.Name)
                    name = val.args[0].id
                    assert isinstance(val.args[1], ast.Constant)
                    truth = val.args[1].value if len(val.args) > 1 else True
                    self.evidence[name] = truth
                    return None
                
            ## annotated disjunction: a[0.3] | b[0.5] | c[0.1]
            if isinstance(val, ast.BinOp) and isinstance(val.op, ast.BitOr):
                if self._is_annotated_disjunction(val):
                    return self._process_annotated_disjunction(val)

            # weighted fact: b[0.9]
            if isinstance(val, ast.Subscript):
                name, weight, _ = self._parse_head(val)
                self._add_fact(name, weight)
                return None

            # bare fact: b  (always true)
            if isinstance(val, ast.Name):
                self._add_fact(val.id, 1.0)
                return None
                # )

        return stmt
    
    def _find_sccs(self, pos_deps, neg_deps):
        """An implementation of Tarjan's algorithm for strongly connected components. 
        Used for finding cycles in the underlying program and rules. 

        Arguments: 
            pos_deps: 
                A dictionary mapping rule heads to the set of rule heads they depend on positively.
            neg_deps: 
                A dictionary mapping rule heads to the set of rule heads they depend on negatively. 
        Returns: 
            A list of strongly connected components, where each component is a list of rule heads. 
            The components are returned in reverse topological order (i.e., if component A depends on B, 
            then A appears before B in the list).  
        
        """
        all_deps = {h: pos_deps[h] | neg_deps[h] for h in self.rules}
        
        index_counter = [0]
        stack = []
        on_stack = set()
        index = {}
        lowlink = {}
        sccs = []

        def strongconnect(v):
            index[v] = lowlink[v] = index_counter[0]
            index_counter[0] += 1
            stack.append(v)
            on_stack.add(v)

            for w in all_deps.get(v, set()):
                if w not in index:
                    strongconnect(w)
                    lowlink[v] = min(lowlink[v], lowlink[w])
                elif w in on_stack:
                    lowlink[v] = min(lowlink[v], index[w])

            if lowlink[v] == index[v]:
                scc = []
                while True:
                    w = stack.pop()
                    on_stack.remove(w)
                    scc.append(w)
                    if w == v:
                        break
                sccs.append(scc)

        for v in self.rules:
            if v not in index:
                strongconnect(v)

        return sccs  # returned in reverse topological order
    
    def _build_dependency_graph(self):
        """Build positive and negative dependency graphs from collected rules."""
        pos_deps = {h: set() for h in self.rules}
        neg_deps = {h: set() for h in self.rules}
        for head, bodies in self.rules.items():
            for body in bodies:
                p, n = self._extract_deps(body)
                pos_deps[head] |= p
                neg_deps[head] |= n
        for head, bodies in self.neg_rules.items():
            for body in bodies:
                p, n = self._extract_deps(body)
                neg_deps[head] |= p
                pos_deps[head] |= n
        return pos_deps, neg_deps
    
    def _extract_deps(self, node, positive=True):
        """Extract variable names from a body expression, tracking polarity."""
        pos, neg = set(), set()
        if isinstance(node, ast.Name):
            if node.id in self.rules:  # only track rule heads, not facts
                (pos if positive else neg).add(node.id)
        elif isinstance(node, ast.BoolOp):
            for val in node.values:
                p, n = self._extract_deps(val, positive)
                pos |= p; neg |= n
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            p, n = self._extract_deps(node.operand, not positive)
            pos |= p; neg |= n
        elif isinstance(node, ast.Compare):
            pass  # random() < weight, skip
        return pos, neg
    
    def _check_stratification(self, sccs, neg_deps):
        """Reject programs with negation within an SCC (negative cycle)."""
        node_to_scc = {}
        for i, scc in enumerate(sccs):
            for node in scc:
                node_to_scc[node] = i
        for head, negs in neg_deps.items():
            for dep in negs:
                if dep in node_to_scc and node_to_scc[dep] == node_to_scc[head]:
                    raise ValueError(
                        f"Negative cycle: '{head}' and '{dep}' depend on each "
                        f"other through negation (not stratifiable)"
                    )
                
    def _has_cycle(self, scc, pos_deps):
        """Check if an SCC has a real cycle (multi-node or self-loop)."""
        if len(scc) > 1:
            return True
        v = scc[0]
        return v in pos_deps.get(v, set())
    
    def _make_rule_value(self, head):
        """Build the combined value for a rule head: (pos1 or pos2) and not inh1 and not inh2."""
        pos_bodies = self.rules.get(head, [])
        if not pos_bodies:
            return ast.Constant(False)

        if len(pos_bodies) == 1:
            pos_expr = pos_bodies[0]
        else:
            pos_expr = ast.BoolOp(op=ast.Or(), values=pos_bodies)

        neg_bodies = self.neg_rules.get(head, [])
        if not neg_bodies:
            return pos_expr

        inhibitors = [ast.UnaryOp(op=ast.Not(), operand=b) for b in neg_bodies]
        return ast.BoolOp(op=ast.And(), values=[pos_expr] + inhibitors) # type: ignore 
    
    def _make_unrolled_scc(self, scc, new_body):
        """Emit a recursive component as its least fixpoint, unrolled into straight-line code.

        The rules of a component ``scc`` with a positive cycle (e.g. ``p :- q``,
        ``q :- p``, ``q :- c``) cannot be written as ``head = body`` alone: as formulas,
        ``p <-> q, q <-> (p or c)`` also hold with p and q true when c is false, a
        model in which p and q only support each other. ProbLog's semantics is the least
        model, the limit of iterating the rules from all-false. Since the bodies are
        monotone in the atoms of the component (negation within it is rejected by
        stratification), every iteration that does not reach the fixpoint makes at
        least one more atom true, so ``len(scc)`` iterations always reach it:

            p__it1 = c            # q, p := False
            q__it1 = c
            p = q__it1            # iteration 2 = len(scc), written to the heads
            q = p__it1 or c

        Iteration 0 is substituted as ``False`` and every body simplified, so constants
        do not become variables. Each ``x__itK`` becomes a deterministic variable.
        """
        everything = _Everything()
        # facts of weight 1 hold in every world of non-zero weight: fold them as True
        certain = {
            name: True for name, weight in self.fact_weights.items()
            if weight == 1.0 and name not in self.evidence
        }
        values = {
            head: _substitute_names(self._make_rule_value(head), certain) for head in scc
        }
        current: dict = {head: False for head in scc}   # head -> bool or variable name
        stmts = []
        for k in range(1, len(scc) + 1):
            last = k == len(scc)
            updated = {}
            for head in scc:
                value = self._close_world(_substitute_names(values[head], current), everything)
                if isinstance(value, bool) and not last:
                    updated[head] = value
                    continue
                if isinstance(value, bool):
                    value = self._constant_body(head, value, new_body)
                target = head if last else f"{head}__it{k}"
                if not last:
                    self.unrolled_vars.add(target)
                stmts.append(ast.Assign(targets=[ast.Name(id=target, ctx=ast.Store())], value=value))
                updated[head] = target
            if not last and all(isinstance(v, bool) for v in updated.values()) and updated == current:
                # converged on constants: write them out and stop early
                for head in scc:
                    stmts.append(ast.Assign(
                        targets=[ast.Name(id=head, ctx=ast.Store())],
                        value=self._constant_body(head, updated[head], new_body),
                    ))
                return stmts
            current = updated
        return stmts

    def _constant_body(self, head, value, new_body):
        """A rule value that is constant, as a weight-1 or weight-0 variable."""
        if value:
            return self._certain_body(head, new_body)
        name = f"{head}__false"
        if name not in self.clause_weights:
            self.clause_weights[name] = 0.0
            self.variable_weights[name] = 0.0
            new_body.append(make_sampler(name, 0.0))
        return ast.Name(id=name, ctx=ast.Load())

    def _has_undefined(self, node, defined):
        """Check if a body expression references any undefined atom (closed-world → always false)."""
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            return node.id not in defined
        for child in ast.iter_child_nodes(node):
            if self._has_undefined(child, defined):
                return True
        return False

    def _close_world(self, node, defined):
        """Simplify a rule body under the closed-world assumption: an undefined atom is False.

        Returns ``True`` or ``False`` when the body simplifies to a constant, and the
        simplified expression otherwise. Polarity matters: ``not q`` with ``q`` undefined
        is True, and an undefined disjunct is dropped rather than falsifying the body.
        Expression forms other than and/or/not/atoms fall back to treating any undefined
        atom as making the whole body false.
        """
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            return node if node.id in defined else False
        if isinstance(node, ast.Constant) and isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            operand = self._close_world(node.operand, defined)
            if isinstance(operand, bool):
                return not operand
            return ast.UnaryOp(op=ast.Not(), operand=operand)
        if isinstance(node, ast.BoolOp):
            is_and = isinstance(node.op, ast.And)
            values = []
            for value in node.values:
                v = self._close_world(value, defined)
                if isinstance(v, bool):
                    if v is not is_and:     # False in a conjunction, True in a disjunction
                        return v
                    continue                # the identity element: drop it
                values.append(v)
            if not values:
                return is_and
            if len(values) == 1:
                return values[0]
            return ast.BoolOp(op=node.op, values=values)
        return False if self._has_undefined(node, defined) else node

    def _certain_body(self, head, new_body):
        """A body that is always true, as a weight-1 variable (constant rule values are not
        turned into formulas by `PLPSemantics`)."""
        name = f"{head}__true"
        if name not in self.clause_weights:
            self.clause_weights[name] = 1.0
            self.variable_weights[name] = 1.0
            new_body.append(make_sampler(name, 1.0))
        return ast.Name(id=name, ctx=ast.Load())

    def _close_world_rules(self, rules, new_body):
        """Apply `_close_world` to every body in `rules` (head → bodies), in place.
        Drops bodies that are false and heads left without bodies; returns True if anything changed."""
        defined = set(self.fact_weights) | set(self.clause_weights) | set(self.rules)
        changed = False
        for head in list(rules):
            bodies = []
            for body in rules[head]:
                v = self._close_world(body, defined)
                if v is False:
                    continue
                bodies.append(self._certain_body(head, new_body) if v is True else v)
            if [ast.dump(b) for b in bodies] != [ast.dump(b) for b in rules[head]]:
                changed = True
                rules[head] = bodies
            if not rules[head]:
                del rules[head]
                if rules is self.rules:
                    self.rule_order = [h for h in self.rule_order if h != head]
        return changed

    def _make_simple_assignment(self, head):
        """Emit: head = body1 or body2 or ..."""
        return ast.Assign(
            targets=[ast.Name(id=head, ctx=ast.Store())],
            value=self._make_rule_value(head),
        )


    def visit_FunctionDef(self, node):
        first_pass_stmts = []
        # first pass: collect facts, rules, evidence, queries
        for stmt in node.body:
            result = self._process_stmt(stmt)
            if result is not None:
                if isinstance(result, list):
                    first_pass_stmts.extend(result)
                else:
                    first_pass_stmts.append(result)

        self._split_shared_ad_atoms()
        self._split_shared_facts()
        new_body = []

        ## all fact samplers (including AD variables), with evidence baked in
        for name, weight in self.fact_weights.items():
            if name in self.evidence:
                new_body.append(make_sampler(name, weight, evidence=self.evidence[name]))
            else:
                new_body.append(make_sampler(name, weight))

        ## clause weight samplers
        for name, weight in self.clause_weights.items():
            new_body.append(make_sampler(name, weight))

        ## first-pass results (AD mutual exclusion asserts, etc.)
        new_body.extend(first_pass_stmts)

        ## closed-world: undefined atoms are false. Simplify rule bodies accordingly and
        ## drop the bodies that become false (fixed point, since dropping every body of a
        ## head makes that head undefined), then emit zero-weight samplers for dropped heads
        all_heads = set(self.rules) | set(self.neg_rules)
        changed = True
        while changed:
            changed = self._close_world_rules(self.rules, new_body)
            changed = self._close_world_rules(self.neg_rules, new_body) or changed
        # an atom with inhibitors but no rule that can make it true is false: its
        # inhibitors are irrelevant
        for head in list(self.neg_rules):
            if head not in self.rules:
                del self.neg_rules[head]

        surviving = set(self.fact_weights) | set(self.clause_weights) | set(self.rules)
        for name in sorted(all_heads - surviving):
            new_body.append(make_sampler(name, 0))
            self.variable_weights[name] = 0
            self.fact_weights[name] = 0

        ## do dependency analysis of program and rules.
        pos_deps, neg_deps = self._build_dependency_graph()
        sccs = self._find_sccs(pos_deps, neg_deps)
        self._check_stratification(sccs, neg_deps)

        ## write out rules 
        for scc in sccs:
            if self._has_cycle(scc, pos_deps):
                new_body.extend(self._make_unrolled_scc(scc, new_body))
            else:
                new_body.append(self._make_simple_assignment(scc[0]))
        
        ## evidence on an atom nothing defines: observing it false is trivially true (drop
        ## it), observing it true is impossible
        defined = set(self.fact_weights) | set(self.clause_weights) | set(self.rules)
        for name, truth in list(self.evidence.items()):
            if name in defined:
                continue
            if truth:
                raise ValueError(f"Evidence `{name}` is true, but no fact or rule can derive it")
            del self.evidence[name]

        ## make evidence into assertions 
        for name, truth in self.evidence.items():
            if name not in self.fact_weights:
                if truth:
                    test = ast.Name(id=name, ctx=ast.Load())
                else:
                    test = ast.UnaryOp(op=ast.Not(), operand=ast.Name(id=name, ctx=ast.Load()))
                new_body.append(ast.Assert(test=test))

        ## queries 
        if self.queries:
            new_body.append(ast.Return(
                value=ast.Dict(
                    keys=[ast.Constant(q) for q in self.queries],
                    values=[ast.Name(id=q, ctx=ast.Load()) for q in self.queries],
                ),
            ))

        node.body = new_body
        return node
    
@LanguageRegistry(name="plp")
class PLPLanguage(ASTModelingLanguage):
    """Implements a small fragment of a Problog-like probabilistic logic programming (plp) language.
    
    The language supports probabilistic facts and rules, as well as probabilistic inference.
    The language is designed to be simple and illustrative, and is not intended to be a full 
    implementation of Problog. The language is also designed to be easily extensible, allowing 
    for additional features to be added in the future.
    
    """
    COMPILE_MODES = ("direct", "cnf")

    def __init__(
        self,
        compile: str = "direct",
        compile_options: dict | None = None,
        prune: bool = False,
        **solver_kwargs,
    ):
        """
        Arguments:
            prune: Whether to compile only the rules that the program's queries and
                evidence depend on (as ProbLog grounds from its queries), instead of the
                whole program (the default). Probabilistic facts are always kept, so
                weights and gradients cover every fact. The circuit is then specific to
                the queries: a query or evidence outside the compiled part rebuilds the
                solver, and tensorized modules or `as_function` results built earlier
                cover only the old part.
            compile: How the program's formula is compiled into the solver's circuit.
                "direct" (the default) applies the solver's operations to the formula
                as built, so an SDD is minimized on the fly; "cnf" instead translates
                the formula to CNF (Tseitin, via Z3) and compiles that with the SDD
                package's CNF compiler, which conjoins clauses bottom-up by vtree.
            compile_options: For "cnf", options of `SddMapper.load_dimacs`:
                `vtree`, `var_order`, `search_period` and `post_minimize`.
            **solver_kwargs: Passed to the `Solver`.
        """
        if compile not in self.COMPILE_MODES:
            raise ValueError(f"compile must be one of {self.COMPILE_MODES}, not {compile!r}")
        if compile_options and compile != "cnf":
            raise ValueError("compile_options apply only to compile='cnf'")
        super().__init__(**solver_kwargs)     
        self.compile = compile
        self.compile_options = dict(compile_options or {})
        self.prune = prune
        self._compiled = None  # derived atoms encoded by the last `semantics` (None: all)
        self._variable_weights = {}
        self._deterministic_vars = set()
        self._categoricals = set() 
        self._evidence_literals = set()
        self._query_literals = set() 

    @property 
    def glbs(self) -> dict[str, ModuleType | Callable]:
        """Global variables to be injected into the program during execution
        
        Returns: 
            A dictionary of string to module or callable mappings to be injected 
            into the program during execution. For example, in the constraint language, 
            we inject the numpy module as "np" to allow users to sample from distributions.
        """
        return {"np" : np}    
    
    @property 
    def evidence_literals(self) -> set[str]: 
        return self._evidence_literals
    @property 
    def query_literals(self) -> set[str]: 
        return self._query_literals
            
    @property 
    def variable_weights(self) -> dict[str, float]:
        """Return dictionary containing variables and their weights. This is used by the solver 
        to compute the probability of each variable assignment.
        
        Returns:
            A dictionary mapping variable names to their weights.  
        """
        return self._variable_weights
    
    @property 
    def variables(self) -> set[str]:
        """Returns the set of variable names in the program. This is used by the solver to 
        compute the probability of each variable assignment.
        
        Returns:
            A set of variable names in the program.  
        """
        return set(self._variable_weights.keys()) | self._deterministic_vars | set(itertools.chain(*self._categoricals))
    

    def parse(self, tree: ast.AST) -> ast.AST:
        """Transforms the raw AST of the input program to a Python AST that can be executed. 
        Serves as the foundation of the transformation pipeline for the constraint language.
        
        Arguments: 
            tree: The raw AST of the input program.
        Returns:
            The transformed AST of the input program.
        """
        ## validate general correctness and safety
        ProgramValidator().visit(tree)
        self._compiled = None

        ## perform grounding (if first-order constructs used)
        grounder = PLPGroundingTransformer()
        tree = grounder.visit(tree)

        ## builds Boolean python program
        transformer = PLPTransformer(self._variable_weights)
        tree = transformer.visit(tree)
        ast.fix_missing_locations(tree)

        ## collect the variables 
        self._variable_weights = transformer.variable_weights
        self._deterministic_vars = set(transformer.rules.keys()) | transformer.unrolled_vars
        self._categoricals = [frozenset(g) for g in transformer._categorical_groups]

        ## collect evidence and query variables 
        evidence_literals = [] 
        for evid, polarity in transformer.evidence.items():
            evidence_literals.append(
                str(evid) if polarity is True else f"~{evid}"
            )
        self._evidence_literals = set(evidence_literals)
        self._query_literals = set(transformer.queries)

        # Non-derivable query atoms: never registered as variables → probability 0.
        # Register them with weight 0 so the SDD correctly returns 0 for the query.
        defined = set(self._variable_weights) | self._deterministic_vars
        for q in self._query_literals:
            if q not in defined:
                self._variable_weights[q] = 0.0

        return tree

    def covers(self, atoms: set[str]) -> bool:
        return self._compiled is None or all(
            a in self._compiled or a in self._variable_weights or a not in self.variables
            for a in atoms
        )

    @staticmethod
    def _relevant(program: str, roots: set[str]) -> set[str]:
        """The atoms that `roots` depend on through rule definitions (`roots` included)."""
        deps: dict[str, set[str]] = {}
        for node in ast.walk(ast.parse(program)):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, (ast.BoolOp, ast.UnaryOp, ast.Name))
            ):
                deps.setdefault(node.targets[0].id, set()).update(
                    n.id for n in ast.walk(node.value) if isinstance(n, ast.Name)
                )
        seen, stack = set(), list(roots)
        while stack:
            atom = stack.pop()
            if atom in seen:
                continue
            seen.add(atom)
            stack.extend(d for d in deps.get(atom, ()) if d not in seen)
        return seen

    def semantics(self, program, roots: set[str] | None = None):
        """Executes the transformed AST of the input program and returns the result. 
        
        Arguments: 
            program: 
                The raw python native program to extra semantics from and execute. 
                For the constraint language, this will be a string containing the raw program.
        Returns:
            The result of executing the input program. For the constraint language, 
            this will be a boolean value indicating whether the constraints are satisfied.
        
        """
        ## the derived atoms to encode: those the queries and evidence depend on
        if roots is not None or not self.prune:
            roots = None if not self.prune else set(roots) | self._roots()
        else:
            roots = self._roots() or None
        keep = None if roots is None else self._relevant(program, roots)
        if keep is not None and self._compiled is not None:
            keep |= self._compiled
        self._compiled = keep

        ## collect solver variables (every probabilistic fact, so weights are complete)
        vars = [
            str(v) for v in self.variables
            if keep is None or v in self._variable_weights or v in keep
            or v in self._categorical_vars()
        ]
        aux_vars = set([i for i in vars if i not in self._variable_weights])
        categoricals = set(itertools.chain(*self._categoricals))

        if self.compile == "cnf":
            ## build the formulas in Z3, then compile their CNF
            from symprog.solvers.mapper import MapperRegistry
            formulas = self._formulas(program, MapperRegistry.build_instance("z3", var_list=vars), vars, keep)
            return Solver.from_cnf(
                var_list=vars, # type: ignore
                var_weights=self.variable_weights, # type: ignore
                aux_vars=aux_vars, # type: ignore
                categoricals=categoricals, # type: ignore
                formulas=formulas, # type: ignore
                compile_options=self.compile_options,
                **self.solver_kwargs, # type: ignore
            )

        ## initialize variables 
        solver = Solver.from_kwargs(
            var_list=vars, # type: ignore 
            var_weights=self.variable_weights, # type: ignore 
            aux_vars=aux_vars, # type: ignore         
            categoricals=categoricals, # type: ignore
            **self.solver_kwargs, # type: ignore 
        )
        solver.add(self._formulas(program, solver.solver, vars, keep))
        return solver

    def _roots(self) -> set[str]:
        """The atoms of the program's queries and evidence."""
        return {l.replace("~", "") for l in self._query_literals | self._evidence_literals}

    def _categorical_vars(self) -> set[str]:
        return set(itertools.chain(*self._categoricals))

    @staticmethod
    def _formulas(program, mapper, vars, keep=None):
        """The program's formulas in `mapper`: biconditionals from the rules of the
        derived atoms in `keep` (all, if None) and exactly-one constraints from ADs."""
        semantics = PLPSemantics(mapper, keep)
        semantics.visit(ast.parse(program))
        formulas = semantics.formulas
        if not formulas and vars:
            ## a program of facts alone has no constraints: add a tautology so the
            ## solver still has a formula to build over
            sym = mapper.Symbol(sorted(vars)[0], return_val=True)
            formulas = [mapper.Or(sym, mapper.Not(sym))]
        return formulas
