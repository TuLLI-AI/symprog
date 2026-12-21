import os
import tempfile
from typing import Any

try: 
    from dd.autoref import BDD, Function
    import dd.bdd as _bdd
except ImportError:
    BDD = None
    Function = Any

from ..mapper import SymbolicMapper, MapperRegistry, SATOutput, ModelOutput

__all__ = ["BddMapper"]

@MapperRegistry(name = "bdd")
class BddMapper(SymbolicMapper[Function]):
    """Binary decision diagram (BDD) mapper class for 
    translating formulas into BDDs."""
    
    def _init_symbols(self) -> None:
        """Adds the provided weights to the underlying symbol map"""
        self.bdd = BDD() # type: ignore 
        if self.var_list is not None:
            self.bdd.declare(*self.var_list) # type: ignore 

        for v in self.var_list:
            self.add_symbol(v)
            
    def add_symbol(self, symbol: str | int) -> None:
        """Optionally support adding new variables dynamically.

        Arguments: 
            symbol: The symbol to be added to the BDD. 
        """
        name = str(symbol)
        if name in self._sym_map:
            raise ValueError(f"Symbol {name} already exists in the mapper.")
        self.bdd.declare(name)
        node = self.bdd.var(name)
        self._sym_map[name] = node
        self._track_symbol(name)

    def Or(self, obj1: Function, obj2: Function) -> Function:
        """Implementation of logical `Or`.

        Arguments: 
            obj1: The first argument for disjunction. 
            obj2: The second argument for disjunction
        """
        return self.bdd.apply('or', obj1, obj2)

    def And(self, obj1: Function, obj2: Function) -> Function:
        """Implementation of logical `And`.

        Arguments: 
            obj1: The first argument for conjunction. 
            obj2: The second argument for conjunction. 
        """
        return self.bdd.apply('and', obj1, obj2)

    def Implies(self, obj1: Function, obj2: Function) -> Function:
        """Implementation of logical material implication. Uses 
        equivalence between `or(not(obj1), obj2)`. 

        Arguments: 
            obj1: The first argument for implication. 
            obj2: The second argument for implication. 
        """
        not_a = self.bdd.apply('not', obj1)
        return self.bdd.apply('or', not_a, obj2)
    
    def Biconditional(self, obj1: Function, obj2: Function) -> Function:
        """Implementation of the biconditional.
        
        Arguments: 
            obj1: The first argument for implication. 
            obj2: The second argument for implication.
        """
        return self.And(self.Implies(obj1, obj2),self.Implies(obj2, obj1))
    

    def Not(self, expr: Function) -> Function:
        """Implementation of logical negation.

        Arguments: 
            expr: The expression to negate. 
        """
        return self.bdd.apply('not', expr)

    def Symbol(self, name: str, return_val: bool = False):
        """Representation and creation on primitive symbols.

        Arguments: 
            name: The name of the symbol. 
        """
        if name not in self._sym_map:
            raise ValueError(f"Unknown BDD variable: {name}")
        return self._sym_map[name] if return_val else name

    @property
    def false(self) -> Function:
        """Internal representation of the false primitive."""
        return self.bdd.false

    @property
    def true(self) -> Function:
        """Internal representation of the true primitive."""
        return self.bdd.true

    def _to_dot(self, formula) -> str:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'formula.dot')
            self.bdd.dump(path, roots=[formula])
            with open(path, 'r') as f:
                dot_str = f.read()
        return dot_str

    def _model_enumeration(self, formula, **kwargs) -> ModelOutput:
        for model in self.bdd.pick_iter(formula):
            yield model # type: ignore 

    def _sat_interface(self, formula: Function, **kwargs) -> tuple[str, None]:
        """Interface for running SAT solving. Given that SDDs are `canonical`, we 
        can check for satisfiability be seeing if the formula is equal to `sdd.false` (unsat)
        or not. 

        Arguments: 
            formula: The formula to check for satisfiability. 
        """
        sat = "yes" if formula != self.bdd.false else "no"
        details = None 
        return (sat, details)

    def _count_interface(self, formula: Function, **kwargs) -> tuple[int, None]:
        """Model counting with `bdd.count`, over all declared variables (not only those
        in the formula's support), as with the SDD mapper.

        Arguments: 
            formula: The formula whose models to count. 
        """
        count = self.bdd.count(formula, nvars=len(self.bdd.vars))
        return (count, None)
    
    @property
    def _hidden_vars(self) -> set[str]:
        """Auxiliary variables that were quantified out of the formula (none for BDDs, which
        are only built directly; kept for parity with the SDD mapper)."""
        return getattr(self, "_quantified_vars", set())

    def wmc_interface(
        self,
        formula: Function,
        semiring,
        evidence: set[str] | None = None,
        aux_vars: set[str] | None = None,
        conditioning: set[str] | None = None,
        categoricals: set[str] | None = None,
        query: set[str] | None = None,
        incremental_simplify: bool = False,
        simplify_threshold: int = 4,
        **kwargs,
    ):
        """Algebraic weighted model counting over a BDD with a generic semiring, following
        the same conventions as the SDD implementation (evidence, conditioning, queries and
        categoricals are all handled by `semiring.assignment`).

        Each BDD node u, testing variable x at level i, denotes
            f_u = (x ∧ f_high) ∨ (¬x ∧ f_low)
        and is evaluated as
            Val(u) = [w(¬x) ⊗ Gap(i, low) ⊗ Val(low)] ⊕ [w(x) ⊗ Gap(i, high) ⊗ Val(high)]
        where, when smoothing, Gap(i, v) is the product of (w(¬y) ⊕ w(y)) over the variables
        y strictly between level i and the level of v (the variables the edge skips), and
        auxiliary variables are not smoothed over.

        `dd` uses complemented edges: a negative node id is the negation of the node with
        the positive id, and ¬ite(x, h, l) = ite(x, ¬h, ¬l), so negations are pushed down
        to the children during the traversal.

        Arguments:
            formula: The BDD (a `dd.autoref.Function`) to evaluate.
            semiring: The semiring instance that defines the computation.
            evidence: Evidence literals (e.g., "a" or "~a").
            aux_vars: Auxiliary variables, which are not smoothed over.
            conditioning: Conditioning literals.
            categoricals: Variables of categorical (one-of) groups.
            query: Query literals; forces smoothing (as with SDDs).
            incremental_simplify: Whether to simplify symbolic values at nodes near the
                bottom of the diagram (those with at most `simplify_threshold` variables below).
            **kwargs: `smoothing` forces smoothing, `smooth_to_root` (defaults to whether
                smoothing is applied) smooths over the variables above the root, and `trace`
                is an optional dict filled with the semiring value of each node
                (`trace["nodes"]`, by signed node id), the value of each (low, high) branch
                (`trace["elements"]`) and the value at the root (`trace["root"]`).

        Returns:
            The semiring value of the WMC of `formula`.
        """
        def literals(lits):
            return set(
                (1 if "~" not in str(var) else 0, str(var).replace("~", ""))
                for var in (lits or set())
            )
        queries = literals(query)
        asdict = {
            "evidence"     : literals(evidence),
            "conditioning" : literals(conditioning),
            "aux_vars"     : aux_vars or set(),
            "categoricals" : categoricals or set(),
            "query"        : queries,
        }
        smoothing = semiring.requires_smoothing or kwargs.get("smoothing", False) or bool(queries)
        smooth_to_root = kwargs.get("smooth_to_root", smoothing)
        trace = kwargs.get("trace")

        mgr = self.bdd._bdd            ## the underlying `dd.bdd.BDD`
        succ = mgr._succ               ## node -> (level, low, high)
        n_levels = len(mgr.vars)       ## the level of the terminal nodes
        level_var = {level: str(var) for var, level in mgr.vars.items()}
        skip = set(asdict["aux_vars"]) | set(self._hidden_vars)

        def level(u: int) -> int:
            return succ[abs(u)][0]

        ## the value of each literal is fixed for the query, so it is computed once
        literal_weights: dict[tuple[str, int], Any] = {}
        def literal(var: str, pol: int) -> Any:
            if (var, pol) not in literal_weights:
                literal_weights[(var, pol)] = semiring.assignment(var, pol, **asdict)
            return literal_weights[(var, pol)]

        ## sum of the weights of each (non-auxiliary) variable, for smoothing
        smooth_weights: dict[int, Any] = {}
        def smooth_weight(lvl: int) -> Any:
            if lvl not in smooth_weights:
                var = level_var[lvl]
                smooth_weights[lvl] = None if var in skip else semiring.sum(
                    literal(var, 0), literal(var, 1)
                )
            return smooth_weights[lvl]

        ## the value of node u smoothed up to level l (i.e., also over the variables at
        ## levels l, ..., level(u) - 1), cached so that edges skipping to the same node from
        ## different levels share their products
        lifted: dict[tuple[int, int], Any] = {}
        def lift(u: int, top: int) -> Any:
            """The value of node `u` (in `memo`) smoothed over the levels in [top, level(u))."""
            bottom = level(u)
            start = top
            while start < bottom and (u, start) not in lifted:
                start += 1
            val = memo[u] if start == bottom else lifted[(u, start)]
            for lvl in range(start - 1, top - 1, -1):
                w = smooth_weight(lvl)
                if w is not None:
                    val = semiring.product(w, val)
                lifted[(u, lvl)] = val
            return val

        if trace is not None:
            trace.update(nodes={}, elements={})

        root = formula.node
        memo: dict[int, Any] = {}
        ## iterative post-order traversal (BDDs can be deeper than Python's recursion limit)
        stack = [root]
        while stack:
            u = stack[-1]
            if u in memo:
                stack.pop()
                continue
            if u == 1:
                memo[u] = semiring.true
                stack.pop()
                continue
            if u == -1:
                memo[u] = semiring.false
                stack.pop()
                continue

            lvl, low, high = succ[abs(u)]
            if u < 0:
                low, high = -low, -high
            pending = [c for c in (low, high) if c not in memo]
            if pending:
                stack.extend(pending)
                continue
            stack.pop()

            var = level_var[lvl]
            branches = []
            for pol, child in ((0, low), (1, high)):
                child_val = lift(child, lvl + 1) if smoothing else memo[child]
                branches.append(semiring.product(literal(var, pol), child_val))
            val = semiring.sum(branches[0], branches[1])
            if incremental_simplify and n_levels - lvl <= simplify_threshold:
                val = semiring.simplify(val)
            memo[u] = val
            if trace is not None:
                trace["elements"][u] = branches
                trace["nodes"][u] = val

        output = lift(root, 0) if smoothing and smooth_to_root else memo[root]
        if trace is not None:
            trace["nodes"].setdefault(root, memo[root])
            trace["root"] = output
        return output
