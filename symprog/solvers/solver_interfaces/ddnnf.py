"""EXPERIMENTAL: compiling CNFs to decision-DNNF circuits by exhaustive DPLL search,
and evaluating them with semirings. Its API may change. It is used by the pysat solver
interface, which warns (with `symprog.ExperimentalWarning`) when it compiles.

The search follows the trace of an exhaustive DPLL search (Huang and Darwiche, *DPLL with a
trace: from SAT to knowledge compilation*, IJCAI 2005), as in the c2d, Dsharp and d4
compilers. Each step of the search becomes a node of the circuit:

- *decide*: branching on a variable gives a deterministic OR of the two branches;
- *propagate*: the literals implied by unit propagation are conjoined with the branch;
- *decompose*: the remaining clauses are split into components that share no variables,
  compiled separately and conjoined (a decomposable AND);
- *cache*: components are cached by their (reduced) clauses, so different search paths
  reaching the same subproblem share one node;
- *prune*: optionally, a CDCL SAT solver checks the current partial assignment, cutting
  off unsatisfiable branches that unit propagation alone does not detect.

The search stops as soon as all clauses are satisfied, so the variables left free are not
in the circuit, and are accounted for by smoothing when evaluating it.
"""
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

__all__ = ["DecisionDNNF", "compile_cnf"]

Clause = tuple[int, ...]

## node kinds
TRUE, FALSE, LIT, AND, OR = "true", "false", "lit", "and", "or"


@dataclass
class DecisionDNNF:
    """A decision-DNNF circuit over integer (DIMACS-style) literals.

    Nodes are stored in a table, in topological order (children before parents), as
    `(kind, payload)` pairs: `(LIT, literal)`, `(AND, children)` and `(OR, children)`
    (a deterministic OR, whose children disagree on the decision variable), and the
    constants `(TRUE, None)` and `(FALSE, None)`.

    Attributes:
        nodes: The node table.
        root: The id of the root node.
        stats: Statistics of the search that built the circuit.
    """
    nodes: list[tuple[str, Any]] = field(default_factory=list)
    root: int = 0
    stats: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.nodes)

    def reachable(self) -> list[int]:
        """The ids of the nodes reachable from the root, in topological order."""
        seen = {self.root}
        stack = [self.root]
        while stack:
            kind, payload = self.nodes[stack.pop()]
            if kind in (AND, OR):
                for child in payload:
                    if child not in seen:
                        seen.add(child)
                        stack.append(child)
        return sorted(seen)

    def size(self) -> int:
        """The number of edges reachable from the root."""
        return sum(
            len(self.nodes[i][1]) for i in self.reachable() if self.nodes[i][0] in (AND, OR)
        )

    def variables(self, ids: Iterable[int] | None = None) -> dict[int, frozenset[int]]:
        """The variables below each node (for the given node ids, in topological order)."""
        out: dict[int, frozenset[int]] = {}
        for i in (self.reachable() if ids is None else ids):
            kind, payload = self.nodes[i]
            if kind == LIT:
                out[i] = frozenset((abs(payload),))
            elif kind in (AND, OR):
                out[i] = frozenset().union(*(out[c] for c in payload))
            else:
                out[i] = frozenset()
        return out

    def evaluate(
        self,
        semiring: Any,
        literal: Callable[[int], Any],
        smooth_vars: Iterable[int] = (),
        smoothing: bool = True,
        trace: dict | None = None,
    ) -> Any:
        """Evaluates the circuit in a semiring.

        Arguments:
            semiring: The semiring instance (with `sum`, `product`, `true` and `false`).
            literal: The semiring value of each (integer) literal.
            smooth_vars: The variables to smooth over: at each OR node, each branch is
                multiplied by the summed weights of the variables (in `smooth_vars`) that
                occur in another branch but not in it, and the root by those of the
                variables that do not occur in the circuit at all. Other variables (e.g.,
                Tseitin variables, which are determined by the others) are not smoothed.
            smoothing: Whether to smooth (not needed by all semirings).
            trace: An optional dict filled with the value of each node (`trace["nodes"]`)
                and of the root (`trace["root"]`).
        """
        ids = self.reachable()
        smooth_vars = frozenset(smooth_vars)
        scope = self.variables(ids) if smoothing else {}
        summed: dict[int, Any] = {}

        def smooth(val: Any, missing: Iterable[int]) -> Any:
            for v in sorted(missing):
                if v not in summed:
                    summed[v] = semiring.sum(literal(-v), literal(v))
                val = semiring.product(val, summed[v])
            return val

        values: dict[int, Any] = {}
        for i in ids:
            kind, payload = self.nodes[i]
            if kind == TRUE:
                val = semiring.true
            elif kind == FALSE:
                val = semiring.false
            elif kind == LIT:
                val = literal(payload)
            elif kind == AND:
                val = values[payload[0]]
                for c in payload[1:]:
                    val = semiring.product(val, values[c])
            else:
                val = None
                for c in payload:
                    branch = values[c]
                    if smoothing:
                        branch = smooth(branch, (scope[i] - scope[c]) & smooth_vars)
                    val = branch if val is None else semiring.sum(val, branch)
            values[i] = val
            if trace is not None:
                trace.setdefault("nodes", {})[i] = val

        out = values[self.root]
        if smoothing:
            out = smooth(out, smooth_vars - scope[self.root])
        if trace is not None:
            trace["root"] = out
        return out


def _propagate(clauses: frozenset[Clause], literals: Iterable[int]):
    """Unit propagation: conditions `clauses` on `literals` and on the literals they imply.

    Returns:
        The implied literals (including `literals`) and the remaining (reduced) clauses,
        or `None` if propagation reaches a conflict.
    """
    assigned = set(literals)
    pending = list(assigned)
    current = clauses
    while pending:
        pending = []
        reduced = set()
        for clause in current:
            if any(l in assigned for l in clause):
                continue
            rest = tuple(l for l in clause if -l not in assigned)
            if not rest:
                return None
            if len(rest) == 1:
                if -rest[0] in assigned:
                    return None
                if rest[0] not in assigned:
                    assigned.add(rest[0])
                    pending.append(rest[0])
                continue
            reduced.add(rest)
        current = frozenset(reduced)
    ## clauses satisfied by literals implied late in the loop are removed above, but a
    ## final pass makes sure that no clause mentions an assigned variable
    return assigned, frozenset(
        c for c in current if not any(l in assigned for l in c)
    )


def _components(clauses: frozenset[Clause]) -> list[frozenset[Clause]]:
    """Splits `clauses` into groups that share no variables (by union-find)."""
    parent: dict[int, int] = {}

    def find(v: int) -> int:
        while parent.setdefault(v, v) != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for clause in clauses:
        first = find(abs(clause[0]))
        for l in clause[1:]:
            other = find(abs(l))
            if other != first:
                parent[other] = first
    groups: dict[int, list[Clause]] = {}
    for clause in clauses:
        groups.setdefault(find(abs(clause[0])), []).append(clause)
    return [frozenset(g) for g in groups.values()]


def elimination_order(
    clauses: Iterable[Clause], heuristic: str = "min-fill", with_width: bool = False
) -> list[int] | tuple[list[int], int]:
    """A greedy elimination order of the primal graph of `clauses` (variables are adjacent
    when they share a clause), eliminating at each step the variable whose elimination adds
    the fewest fill-in edges ("min-fill") or the one with fewest neighbours ("min-degree").

    The variables eliminated last separate the graph (they are near the root of the
    elimination tree), so branching on them first splits the formula into independent
    components early, as with the dtrees of c2d.

    With `with_width`, also returns the width of the order: the largest number of
    neighbours of a variable when it is eliminated (an upper bound on the treewidth of the
    primal graph).
    """
    import heapq

    if heuristic not in ("min-fill", "min-degree"):
        raise ValueError(f"Unknown elimination heuristic: {heuristic!r}")
    adj: dict[int, set[int]] = {}
    for clause in clauses:
        vs = {abs(l) for l in clause}
        for v in vs:
            adj.setdefault(v, set()).update(vs - {v})

    def cost(v: int) -> int:
        if heuristic == "min-degree":
            return len(adj[v])
        nbrs = list(adj[v])
        return sum(1 for i, a in enumerate(nbrs) for b in nbrs[i + 1:] if b not in adj[a])

    current = {v: cost(v) for v in adj}
    heap = [(c, v) for v, c in current.items()]
    heapq.heapify(heap)
    order: list[int] = []
    width = 0
    while heap:
        c, v = heapq.heappop(heap)
        if v not in current or current[v] != c:
            continue  ## stale entry
        del current[v]
        order.append(v)
        nbrs = adj.pop(v)
        width = max(width, len(nbrs))
        for a in nbrs:
            adj[a].discard(v)
            adj[a].update(b for b in nbrs if b != a)
        ## fill-in edges among `nbrs` change the costs of the neighbours and of their
        ## neighbours (min-degree: of the neighbours only)
        affected = set(nbrs)
        if heuristic == "min-fill":
            for a in nbrs:
                affected |= adj[a]
        for u in affected:
            if u in current:
                current[u] = cost(u)
                heapq.heappush(heap, (current[u], u))
    return (order, width) if with_width else order


def _choose_by_rank(clauses: frozenset[Clause], rank: dict[int, int]) -> int:
    """Branching heuristic: the variable of the component that is eliminated last."""
    return max((abs(l) for c in clauses for l in c), key=lambda v: (rank.get(v, -1), -v))


def _choose_by_frequency(clauses: frozenset[Clause], rank: dict[int, int]) -> int:
    """Branching heuristic: the variable occurring in most clauses (shortest clauses
    counting more)."""
    score: dict[int, float] = {}
    for clause in clauses:
        w = 1.0 / len(clause)
        for l in clause:
            score[abs(l)] = score.get(abs(l), 0.0) + 1.0 + w
    return max(score, key=lambda v: (score[v], -v))


def compile_cnf(
    clauses: Iterable[Iterable[int]],
    sat_solver: Any = None,
    branching: str | list[int] = "auto",
) -> DecisionDNNF:
    """Compiles a CNF into a decision-DNNF circuit by exhaustive DPLL search.

    Arguments:
        clauses: The clauses, as lists of non-zero integer literals.
        sat_solver: An optional (pysat) SAT solver loaded with the same clauses, used to
            cut off branches whose partial assignment is unsatisfiable (with
            `solve(assumptions=...)`), which unit propagation alone may not detect. Each
            component is only compiled under a partial assignment the solver found
            satisfiable, so an unsatisfiable branch is unsatisfiable because of the
            component itself (not another one), and its result can be cached.
        branching: How to choose the variable to branch on in a component. "min-fill"
            or "min-degree" branch on the variable eliminated last in such an elimination
            order of the whole CNF (see `elimination_order`), so that components split
            early (as with the dtrees of c2d); "frequency" branches on the variable
            occurring in most clauses of the component; a list of variables gives an
            elimination order directly. "auto" (default) uses the min-degree order when
            its width is at most a tenth of the number of variables (structured formulas,
            e.g., chains, grids and circuits, where it gives much smaller circuits than
            frequency), and frequency otherwise (e.g., random CNFs, where static orders
            are much worse).

    Returns:
        The circuit. Its `stats` count the decisions, the cache hits, the SAT calls and
        the branches pruned by them.
    """
    circuit = DecisionDNNF()
    table: dict[tuple[str, Any], int] = {}
    stats = {"decisions": 0, "cache_hits": 0, "sat_calls": 0, "sat_pruned": 0}

    def node(kind: str, payload: Any = None) -> int:
        if kind == AND:
            payload = tuple(sorted(set(payload)))
            if not payload:
                return node(TRUE)
            if len(payload) == 1:
                return payload[0]
            if any(circuit.nodes[c][0] == FALSE for c in payload):
                return node(FALSE)
        key = (kind, payload)
        if key not in table:
            table[key] = len(circuit.nodes)
            circuit.nodes.append(key)
        return table[key]

    false = node(FALSE)
    cache: dict[frozenset[Clause], int] = {}

    def conj(literals: Iterable[int], residual: frozenset[Clause], path: list[int]) -> int:
        """The node for `literals` ∧ `residual` (whose components are compiled)."""
        children = [node(LIT, l) for l in sorted(literals, key=lambda l: (abs(l), l))]
        for component in _components(residual):
            child = compile_component(component, path)
            if child == false:
                return false
            children.append(child)
        return node(AND, children)

    def compile_component(clauses: frozenset[Clause], path: list[int]) -> int:
        if clauses in cache:
            stats["cache_hits"] += 1
            return cache[clauses]
        var = choose(clauses, rank)
        stats["decisions"] += 1
        branches = []
        for lit in (-var, var):
            result = _propagate(clauses, [lit])
            if result is None:
                continue
            implied, residual = result
            branch_path = path + sorted(implied)
            if sat_solver is not None and residual:
                stats["sat_calls"] += 1
                if not sat_solver.solve(assumptions=branch_path):
                    ## the formula is satisfiable under `path` (which was checked before
                    ## this component was reached), and the other components do not share
                    ## variables with this one, so this component is unsatisfiable under
                    ## `lit`: cutting the branch off (and caching the result) is sound
                    stats["sat_pruned"] += 1
                    continue
            child = conj(implied, residual, branch_path)
            if child != false:
                branches.append(child)
        if not branches:
            out = false
        elif len(branches) == 1:
            out = branches[0]
        else:
            out = node(OR, tuple(branches))
        cache[clauses] = out
        return out

    clauses = frozenset(tuple(sorted(set(c), key=lambda l: (abs(l), l))) for c in clauses)
    ## tautological clauses are always satisfied
    clauses = frozenset(c for c in clauses if not any(-l in c for l in c))
    if branching == "auto":
        order, width = elimination_order(clauses, "min-degree", with_width=True)
        branching = order if width <= 0.1 * max(len(order), 1) else "frequency"
        stats["branching"] = "min-degree" if isinstance(branching, list) else "frequency"
    if branching == "frequency":
        choose, rank = _choose_by_frequency, {}
    else:
        order = branching if isinstance(branching, list) else elimination_order(clauses, branching)
        choose, rank = _choose_by_rank, {v: i for i, v in enumerate(order)}
    def root() -> int:
        if any(len(c) == 0 for c in clauses):
            return false
        result = _propagate(clauses, [])
        if result is None:
            return false
        implied, residual = result
        ## components may only be compiled under paths known to be satisfiable (see the
        ## SAT pruning in `compile_component`)
        if sat_solver is not None and residual:
            stats["sat_calls"] += 1
            if not sat_solver.solve(assumptions=sorted(implied)):
                return false
        return conj(implied, residual, sorted(implied))

    ## the search recurses once per nested decision (with a few frames each)
    limit = sys.getrecursionlimit()
    n_vars = len({abs(l) for c in clauses for l in c})
    sys.setrecursionlimit(max(limit, 4 * n_vars + 1000))
    try:
        circuit.root = root()
    finally:
        sys.setrecursionlimit(limit)
    circuit.stats = stats
    return circuit
