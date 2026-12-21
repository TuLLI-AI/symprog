import warnings

from pysat.solvers import Solver
from pysat.formula import Formula, Atom, Implies, Or, And, Neg
from itertools import product
from typing import Any, Optional

from ..solver_utils import ModelOutput, SATOutput
from ..mapper import SymbolicMapper, MapperRegistry
from ...base import ExperimentalWarning

__all__ = ["PysatMapper"]

class _IntCount:
    """Model counting with Python integers (exact, for circuits with many models)."""
    true, false = 1, 0
    sum = staticmethod(lambda x, y: x + y)
    product = staticmethod(lambda x, y: x * y)

@MapperRegistry(name = "pysat")
class PysatMapper(SymbolicMapper[Formula]):
    """Symbolic mapper object that maps into pysat propositional theories."""

    def _init_symbols(self) -> None:
        """Adds the provided weights to the underlying symbol map"""        
        for var in self.var_list:
            self.add_symbol(var)
            #self._sym_map[var] = Atom(var)

    def add_symbol(self, symbol: str | int) -> None:
        """Adds a symbol to the mapper.

        Arguments: 
            symbol: The symbol to be added. 
        """
        name = str(symbol)
        if name in self._sym_map:
            raise ValueError(f"Symbol already in map: {name}")
        self._sym_map[name] = Atom(symbol)
        self._track_symbol(name)

    def Or(self, obj1: Formula, obj2: Formula) -> Formula:
        """Implementation of logical `Or`.

        Arguments: 
            obj1: The first argument for disjunction. 
            obj2: The second argument for disjunction
        """
        return Or(obj1, obj2)
    
    def And(self, obj1: Formula, obj2: Formula) -> Formula:
        """Implementation of logical `And`.

        Arguments: 
            obj1: The first argument for conjunction. 
            obj2: The second argument for conjunction. 
        """
        return And(obj1, obj2)  
    
    def Implies(self, obj1: Formula, obj2: Formula) -> Formula:
        """Implementation of logical material implication. 

        Arguments: 
            obj1: The first argument for implication. 
            obj2: The second argument for implication. 
        """
        return Implies(obj1, obj2)
    
    def Biconditional(self, obj1: Formula, obj2: Formula) -> Formula:
        """Implementation of logical material implication. 

        Arguments: 
            obj1: The first argument for implication. 
            obj2: The second argument for implication. 
        """
        return self.And(self.Implies(obj1, obj2),self.Implies(obj2, obj1))
    
    def Not(self, obj: Formula) -> Formula:
        """Implementation of logical negation.

        Arguments:
            obj: The argument for negation.
        """
        return Neg(obj)
    
    def Symbol(
        self, name: str, return_val: Optional[bool] = False
    ) -> str | Formula:
        """Representation and creation on primitive symbols.

        Arguments: 
            name: The name of the symbol. 
        """
        intn = self._sym_map.get(name, None)
        if intn is None:
            raise ValueError(f'Unknown symbol variables: {name}')
        if return_val:
            return self._sym_map[name]
        return name
    
    @property 
    def false(self) -> Formula:
        """Internal representation of the false primitive."""
        return Atom(False)
    @property 
    def true(self) -> Formula:
        """Internal representation of the true primitive."""
        return Atom(True)
    
    def clausify(self, formula: Formula) -> tuple[list[list[int]], dict[int, str]]:
        """Tseitin clausification of `formula`, memoized over its DAG (pysat's own
        clausification walks the formula as a tree, which takes exponential time on
        formulas with shared subformulas, e.g., chains of XORs), with full equivalences
        for the auxiliary variables (so that each model of the formula extends to exactly
        one model of the clauses, as needed for counting), and constant folding.

        Variable ids are owned by the mapper (not pysat's global pool): the mapper's
        variables are 1, ..., n (in the order they were added), and the auxiliary
        variables follow.

        Arguments:
            formula: The formula to clausify.

        Returns:
            The clauses, and a map from the variable ids to the names of the mapper's
            variables, and to `_tseitin<id>` for the auxiliary variables.
        """
        names = {i + 1: name for i, name in enumerate(self._sym_map)}
        ids = {name: i for i, name in names.items()}
        top = len(names)
        clauses: list[list[int]] = []
        TRUE, FALSE = "true", "false"
        memo: dict[int, Any] = {}

        def lit_of(node):
            return memo[id(node)]

        def negate(l):
            return FALSE if l == TRUE else TRUE if l == FALSE else -l

        def define(kind, lits):
            """A literal equivalent to the AND/OR of `lits` (with constant folding)."""
            nonlocal top
            absorbing, neutral = (FALSE, TRUE) if kind == "and" else (TRUE, FALSE)
            if absorbing in lits:
                return absorbing
            lits = list(dict.fromkeys(l for l in lits if l != neutral))
            if not lits:
                return neutral
            if len(lits) == 1:
                return lits[0]
            if any(-l in lits for l in lits):
                return absorbing
            top += 1
            x = top
            names[x] = f"_tseitin{x}"
            if kind == "and":  ## x ↔ l1 ∧ ... ∧ lk
                clauses.extend([-x, l] for l in lits)
                clauses.append([x] + [-l for l in lits])
            else:              ## x ↔ l1 ∨ ... ∨ lk
                clauses.extend([x, -l] for l in lits)
                clauses.append([-x] + lits)
            return x

        stack = [(formula, False)]
        while stack:
            node, expanded = stack.pop()
            if id(node) in memo:
                continue
            if isinstance(node, Atom):
                obj = node.object
                if obj is True or obj is False:
                    memo[id(node)] = TRUE if obj else FALSE
                else:
                    if str(obj) not in ids:
                        raise ValueError(f"Unknown symbol variable: {obj}")
                    memo[id(node)] = ids[str(obj)]
                continue
            if isinstance(node, Neg):
                children = [node.subformula]
            elif isinstance(node, Implies):
                children = [node.left, node.right]
            elif isinstance(node, (And, Or)):
                children = list(node.subformulas)
            else:
                raise ValueError(f"Unsupported pysat formula: {type(node).__name__}")
            if not expanded:
                stack.append((node, True))
                stack.extend((c, False) for c in children if id(c) not in memo)
                continue
            if isinstance(node, Neg):
                memo[id(node)] = negate(lit_of(node.subformula))
            elif isinstance(node, Implies):
                memo[id(node)] = define("or", [negate(lit_of(node.left)), lit_of(node.right)])
            else:
                kind = "and" if isinstance(node, And) else "or"
                memo[id(node)] = define(kind, [lit_of(c) for c in children])

        root = lit_of(formula)
        if root == FALSE:
            clauses.append([])
        elif root != TRUE:
            clauses.append([root])
        return clauses, names

    def _sat_interface(
        self, 
        formula: Formula, 
        solver_name: str = 'm22',
        include_stats: bool = False,
        **kwargs
    ) -> tuple[str, None | str]:
        """Interface for running SAT solving with pysat. 

        Arguments: 
            formula: The formula to check for satisfiability. 
            solver_name: The name of the pysat solver to use (defaults to `m22`, or minisat).
        """
        clauses, _ = self.clausify(formula)
        if any(len(c) == 0 for c in clauses):
            return ("no", None)
        with Solver(name=solver_name, bootstrap_with=clauses, **kwargs) as solver:
            output = solver.solve()
            sat = "yes" if output else "no"
            details = None
            if include_stats:
                details = str(solver.accum_stats())
            
        return (sat, details)
    
    def _model_enumeration(
        self, formula: Formula, solver_name: Optional[str] = 'm22', **kwargs
    ) -> ModelOutput:
        """Interface for model enumeration.

        Arguments: 
            formula: The formula to enumerate models for. 
        """
        ## the clauses are renumbered compactly, as the SAT solver would otherwise create
        ## (and enumerate the values of) every variable below the largest id
        clauses, names = self.clausify(formula)
        compact = {v: i + 1 for i, v in enumerate(sorted({abs(l) for c in clauses for l in c}))}
        clauses = [[compact[abs(l)] * (1 if l > 0 else -1) for l in c] for c in clauses]
        var_map = {
            compact[vid]: name for vid, name in names.items()
            if name in self._sym_map and vid in compact
        }
        free_vars = [name for name in self._sym_map if name not in var_map.values()]
        if any(len(c) == 0 for c in clauses):
            return
        seen = set()
        with Solver(bootstrap_with=clauses, name=solver_name, **kwargs) as solver: # type: ignore 
            for model in solver.enum_models(): # type: ignore 
                assignment = {var_map[abs(lit)]: (lit > 0) for lit in model if abs(lit) in var_map} # type: ignore 
                for values in product([False, True], repeat=len(free_vars)):
                    full = {**assignment, **dict(zip(free_vars, values))}
                    key = frozenset(full.items())
                    if key not in seen:
                        seen.add(key)
                        yield full

    def _count_interface(self, formula: Formula, **kwargs) -> tuple[int, None]:
        """Interface for model counting, by compiling the formula (see `compile`) and
        counting the models of the circuit, exactly (with Python integers).

        Arguments: 
            formula: The formula to count models for. 
        """
        circuit, names = self.compile(formula)
        count = circuit.evaluate(
            _IntCount(),
            literal=lambda l: 1,
            smooth_vars=[vid for vid, name in names.items() if name in self._sym_map],
        )
        return (count, None)
    
    def compile(
        self,
        formula: Formula,
        sat_prune: bool = False,
        branching: str = "auto",
        solver_name: str = "m22",
    ):
        """EXPERIMENTAL: compiles `formula` into a decision-DNNF circuit, by exhaustive DPLL
        search over its (Tseitin) clausification (see the `ddnnf` module of the solver
        interfaces). The circuit is cached, so that it is compiled once for all queries on
        the formula.

        Arguments:
            formula: The formula to compile.
            sat_prune: Whether to cut off unsatisfiable branches with a CDCL SAT solver
                (off by default: unit propagation catches nearly all of them, so on typical
                problems pruning leaves the circuit unchanged and only adds solver calls).
            branching: The branching heuristic (see `ddnnf.compile_cnf`).
            solver_name: The pysat solver used for pruning.

        Returns:
            A `(circuit, names)` pair, where `names` maps the variable ids of the circuit
            to the names of the mapper's variables, and to `_tseitin<id>` for the
            auxiliary variables of the clausification (see `clausify`).
        """
        from .ddnnf import compile_cnf

        cache = self.__dict__.setdefault("_compiled", {})
        key = (id(formula), sat_prune, branching)
        if key in cache and cache[key][0] is formula:
            return cache[key][1]
        warnings.warn(
            "Compilation with the pysat solver (used for its weighted inference and model "
            "counting) is experimental: it is slower and gives larger circuits than the "
            "sdd solver on many problems, and its API may change.",
            ExperimentalWarning,
            stacklevel=3,
        )

        clauses, names = self.clausify(formula)

        if sat_prune and not any(len(c) == 0 for c in clauses):
            with Solver(name=solver_name, bootstrap_with=clauses) as sat:
                circuit = compile_cnf(clauses, sat_solver=sat, branching=branching)
        else:
            circuit = compile_cnf(clauses, branching=branching)
        cache[key] = (formula, (circuit, names))
        return circuit, names

    def wmc_interface(
        self,
        formula: Formula,
        semiring,
        evidence: set[str] | None = None,
        aux_vars: set[str] | None = None,
        conditioning: set[str] | None = None,
        categoricals: set[str] | None = None,
        query: set[str] | None = None,
        sat_prune: bool = False,
        **kwargs,
    ):
        """EXPERIMENTAL: algebraic weighted model counting by compiling the formula into a
        decision-DNNF circuit with an exhaustive DPLL search (see `compile`),
        then evaluating the circuit in the semiring, with the same conventions as the SDD
        and BDD mappers (evidence, queries, conditioning, auxiliary variables and
        categoricals are handled by `semiring.assignment`).

        The auxiliary (Tseitin) variables of the clausification are determined by the
        mapper's variables, so they are given weight one and are not smoothed over.

        Arguments:
            formula: The formula.
            semiring: The semiring instance that defines the computation.
            evidence: Evidence literals (e.g., "a" or "~a").
            aux_vars: Auxiliary variables, which are not smoothed over.
            conditioning: Conditioning literals.
            categoricals: Variables of categorical (one-of) groups.
            query: Query literals; forces smoothing (as with SDDs).
            sat_prune: Whether the compilation cuts off unsatisfiable branches with a
                CDCL SAT solver (off by default; see `compile`).
            **kwargs: `smoothing` forces smoothing, and `trace` is an optional dict
                filled with the value of each circuit node and of the root.
        """
        circuit, names = self.compile(formula, sat_prune=sat_prune)

        def literals(lits):
            return set(
                (1 if "~" not in str(var) else 0, str(var).replace("~", ""))
                for var in (lits or set())
            )
        queries = literals(query)
        tseitin = {name for name in names.values() if name not in self._sym_map}
        aux = set(aux_vars or set())
        asdict = {
            "evidence"     : literals(evidence),
            "conditioning" : literals(conditioning),
            "aux_vars"     : aux,
            "categoricals" : categoricals or set(),
            "query"        : queries,
        }
        smoothing = semiring.requires_smoothing or kwargs.get("smoothing", False) or bool(queries)

        weights: dict[int, Any] = {}
        def literal(l: int) -> Any:
            if l not in weights:
                name = names[abs(l)]
                ## Tseitin variables are not variables of the program: their literals are
                ## the identity of ⊗ (e.g., they are not part of Viterbi assignments)
                weights[l] = semiring.one() if name in tseitin else semiring.assignment(
                    name, 1 if l > 0 else 0, **asdict
                )
            return weights[l]

        smooth_vars = [
            vid for vid, name in names.items() if name in self._sym_map and name not in aux
        ]
        return circuit.evaluate(
            semiring, literal, smooth_vars=smooth_vars, smoothing=smoothing,
            trace=kwargs.get("trace"),
        )
