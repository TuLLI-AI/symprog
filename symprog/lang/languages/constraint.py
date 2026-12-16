import ast
import itertools
import copy
import re
from platform import node
from unittest.mock import call
import numpy as np
from typing import Any, Callable
from types import ModuleType

from .utils import (
    ALLOWED_CALLS,
    ProgramValidator, 
    extract_cond, 
    make_sampler,
    build_nary_xor,
) 
from ..language import ASTModelingLanguage
from ..language import LanguageRegistry
from ...solvers import Solver

__all__ = ["ConstraintLanguage"]

class GroundingTransformer(ast.NodeTransformer): 
    """A Node transformer for handling the grounding of the constraint program 
    (in the case of first-order constraints). 
    
    For example, it can transform the following input program:
    
    ```
    a: X; b: Y
    Implies(X, Y)
    ```
    to the following output program:
    
    ```
    Implies(a__a, b__a)
    Implies(a__b, b__b)
    ```
    
    where the type variables X and Y are grounded to their respective variable instances.

    Attributes: 
        domains: 
            A dictionary mapping type names to lists of variable names in that type. 
        var_types: 
            A dictionary mapping variable names to their type names. 
        predicate_weights: 
            A dictionary mapping predicate names to their weight tables, where 
            each weight table is a dictionary mapping variable names to weights. 
        function_weights: 
            A dictionary mapping function names to their weight tables, where 
            each weight table is a dictionary mapping variable names to weights. 
        all_predicates: 
            A set of all one-argument predicate names encountered in the program, used 
            for merging predicate and function weight tables.
        relation_atoms: 
            The ground atoms of predicates with several arguments, e.g., `at__r1__c1` for 
            `at(r1, c1)`. These have no weight tables, and get the default weight.
        choices: 
            The groups of ground atoms introduced by `OneOf`, each a single categorical 
            choice: exactly one atom of the group is true.
    
    """
    def __init__(self) -> None:
        self.domains = {}
        self.var_types = {}
        self.predicate_weights = {}
        self.function_weights = {}
        self.all_predicates = set()
        self.relation_atoms = set()
        self.choices = []
        self._emitted_samplers = set()

    def _merged_weights(self) -> dict[str, dict[str, float]]:
        """Merges the predicate and function weight tables, with function weights taking 
        precedence over predicate weights.
        
        Returns: 
            A dictionary mapping predicate names to their merged weight tables.
        """
        merged = {}
        for pred in self.all_predicates:
            table = {}
            table.update(self.predicate_weights.get(pred, {}))
            table.update(self.function_weights.get(pred, {}))
            merged[pred] = table
            
        return merged
    
    def ground_variable_weights(self) -> dict[str, float]:
        """Produces a flat dict of ground variable weights. Defaults to 0.5 
        (uniform model) for any variable without a specified weight. 
        
        Returns: 
            A dictionary mapping ground variable names to their weights.
        """
        merged = self._merged_weights()
        weights = {}
        for pred in self.all_predicates:
            table = merged.get(pred, {})
            for type_name in self.domains:
                for var in self.domains[type_name]:
                    weights[f"{pred}__{var}"] = table.get(var, 0.5)
        for atom in sorted(self.relation_atoms):
            weights[atom] = 0.5
        for group in self.choices:
            weights.update(self._choice_weights(group))
        return weights

    @property
    def categoricals(self) -> set[str]:
        """The ground atoms that are options of a `OneOf` choice."""
        return {atom for group in self.choices for atom in group}

    def _choice_weights(self, group: list[str]) -> dict[str, float]:
        """The probability of each option of a `OneOf` choice. Uniform, unless the 
        program gives a weight to every option.

        Arguments: 
            group: The ground atoms of the choice. 
        Raises: 
            ValueError: If only some options have weights, or the weights do not sum to 1.
        """
        merged = self._merged_weights()
        given = {}
        for atom in group:
            pred, option = atom.split("__", 1)
            if option in merged.get(pred, {}):
                given[atom] = merged[pred][option]
        if not given:
            return {atom: 1.0 / len(group) for atom in group}
        if len(given) < len(group):
            missing = ", ".join(atom for atom in group if atom not in given)
            raise ValueError(f"OneOf needs a weight for every option or for none, missing: {missing}")
        if abs(sum(given.values()) - 1.0) > 1e-6:
            raise ValueError(f"The weights of a OneOf must sum to 1, got {sum(given.values()):g} for: {', '.join(group)}")
        return given

    def add_choice_samplers(self, tree: ast.AST) -> ast.AST:
        """Makes the sampling program draw one option for each `OneOf`, replacing the 
        independent samplers of its atoms. The draws come first in the program, since 
        formulas before the `OneOf` may use its atoms."""
        categoricals = self.categoricals
        if not categoricals:
            return tree
        body = [
            stmt for stmt in tree.body[0].body
            if not (isinstance(stmt, ast.Assign) and stmt.targets[0].id in categoricals)
        ]
        draws = []
        for group in self.choices:
            weights = self._choice_weights(group)
            options = ", ".join(group) + ("," if len(group) == 1 else "")
            probabilities = [weights[atom] for atom in group]
            draws += ast.parse(f"{options} = np.random.multinomial(1, {probabilities}) == 1").body
        start = 1 if ast.get_docstring(tree.body[0]) is not None else 0
        tree.body[0].body = body[:start] + draws + body[start:]
        return tree
    
    def visit_AnnAssign(self, node):
        assert isinstance(node.target, ast.Name)
        name = node.target.id

        # handle condition: before anything else
        if name == "condition":
            ann = node.annotation
            self._reject_nested_choice(ann)
            ## ground exactly like a body formula (so aggregates such as Xor(e(X))
            ## expand over the domain and constants such as s(a) become s__a),
            ## then conjoin the ground instances into a single condition.
            stmts = self.visit_Expr(ast.Expr(value=ann))
            if not isinstance(stmts, list):
                stmts = [stmts]
            samplers = [s for s in stmts if not isinstance(s, ast.Expr)]
            formulas = [s.value for s in stmts if isinstance(s, ast.Expr)]
            test = formulas[0] if len(formulas) == 1 else ast.BoolOp(
                op=ast.And(), values=formulas,
            )
            return samplers + [ast.AnnAssign(
                target=ast.Name(id="condition", ctx=ast.Store()),
                annotation=test,
                value=None,
                simple=1,
            )]
            
        ann = node.annotation

        # a: X  →  register variable in domain
        if isinstance(ann, ast.Name) and ann.id[0].isupper():
            type_name = ann.id
            self.var_types[name] = type_name
            self.domains.setdefault(type_name, []).append(name)
            return None

        # s: {a: 0.9, b: 0.8}  →  predicate weight table
        if isinstance(ann, ast.Dict):
            weights = {}
            for key, val in zip(ann.keys, ann.values):
                assert isinstance(key, ast.Name)
                assert isinstance(val, ast.Constant)
                weights[key.id] = val.value
            self.predicate_weights[name] = weights
            self._emitted_samplers.update(f"{name}__{var}" for var in weights)
            return [
               make_sampler(f"{name}__{var}", w)
                for var, w in weights.items()
            ]
        
        return node
    
    def visit_Assign(self, node):
        target = node.targets[0]
        if (isinstance(target, ast.Call)
                and isinstance(target.func, ast.Name)
                and target.func.id == "w"):
            args = target.args
            assert len(args) == 2
            assert isinstance(args[0], ast.Name)
            assert isinstance(args[1], ast.Name)
            assert isinstance(node.value, ast.Constant)

            pred = args[0].id
            var = args[1].id
            weight = node.value.value

            self.function_weights.setdefault(pred, {})[var] = weight
            self._emitted_samplers.add(f"{pred}__{var}")

            return make_sampler(f"{pred}__{var}", weight)

        return node

    def _is_aggregate(self, node: ast.AST) -> bool:
        """Single-arg call to Xor/And/Or where the arg contains type variables.
        
        This rule allows one to write `And(s(X))` instead of having to manually 
        ground to And(s__a, s__b, ...) for all variables in the domain of X. This 
        is particular useful in the context of exclusive-or constraints `Xor(s(X))`, 
        which are common in constraint problems but can be tedious to ground manually.
        
        """
        if not isinstance(node, ast.Call):
            return False
        if not isinstance(node.func, ast.Name):
            return False
        if node.func.id not in ("Xor", "And", "Or"):
            return False
        if len(node.args) != 1:
            return False
        return bool(self._find_type_vars(node.args[0]))
    
    def _ground_aggregate(self, node):
        """Xor(s(X)) → Xor(s__a, s__b, ...) over domain of X."""
        call = node.value
        inner = call.args[0]
        type_vars = self._find_type_vars(inner)

        ground_args = []
        for substitution in self._enumerate_substitutions(type_vars):
            grounded = _GroundSubstituter(substitution, self).visit(
                copy.deepcopy(inner)
            )
            ground_args.append(grounded)

        # emit samplers for any new ground variables
        stmts = []
        for arg in ground_args:
            for child in ast.walk(arg):
                if isinstance(child, ast.Name) and "__" in child.id:
                    if child.id not in self._emitted_samplers:
                        weight = self._get_weight(child.id)
                        stmts.append(make_sampler(child.id, weight))
                        self._emitted_samplers.add(child.id)

        # rebuild the call with all ground args
        new_call = ast.Call(
            func=call.func,
            args=ground_args,
            keywords=[],
        )
        stmts.append(ast.Expr(value=new_call))
        return stmts


    @staticmethod
    def _is_choice(node: ast.AST) -> bool:
        """Is this a call to `OneOf`?"""
        return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "OneOf"

    def _reject_nested_choice(self, node: ast.AST) -> None:
        """`OneOf` declares a choice, so it cannot be a part of a formula or condition."""
        if any(self._is_choice(child) for child in ast.walk(node)):
            raise ValueError(
                "OneOf declares a choice and must be a statement of its own. Use Xor for "
                "'exactly one' inside formulas and conditions."
            )

    def _ground_choice(self, call: ast.Call) -> list[ast.stmt]:
        """OneOf(at(R, D), D) → Xor(at__r1__d1, at__r1__d2, ...), for each r1 of type R.
        
        The atoms of each group become the options of one categorical choice, rather than
        independent variables.
        """
        valid = (
            len(call.args) == 2 and not call.keywords
            and isinstance(call.args[0], ast.Call)
            and isinstance(call.args[1], ast.Name) and call.args[1].id in self.domains
            and call.args[1].id in self._find_type_vars(call.args[0])
        )
        if not valid:
            raise ValueError(
                "OneOf takes a predicate and the type to choose from, declared beforehand, "
                "e.g., OneOf(color(N, C), C)."
            )
        atom, option_type = call.args[0], call.args[1].id
        self._reject_nested_choice(atom)

        stmts = []
        for substitution in self._enumerate_substitutions(self._find_type_vars(atom) - {option_type}):
            options = [
                _GroundSubstituter({**substitution, option_type: option}, self).visit(copy.deepcopy(atom))
                for option in self.domains[option_type]
            ]
            group = [option.id for option in options]
            repeated = self.categoricals.intersection(group)
            if repeated:
                raise ValueError(
                    f"{sorted(repeated)[0]} is already an option of another OneOf. Use Xor for "
                    "further 'exactly one' constraints."
                )
            self.choices.append(group)
            self._emitted_samplers.update(group)
            stmts.append(ast.Expr(value=ast.Call(
                func=ast.Name(id="Xor", ctx=ast.Load()), args=options, keywords=[],
            )))
        return stmts

    def _get_weight(self, ground_name: str) -> float:
        """Look up weight for a ground variable like s__a, defaults to 0.5 when
        the variable is not found. 
        
        Arguments: 
            ground_name: The name of the ground variable, in the format "predicate__variable".
        """
        parts = ground_name.split("__", 1)
        if len(parts) == 2:
            pred, var = parts
            merged = {**self.predicate_weights.get(pred, {}),
                      **self.function_weights.get(pred, {})}
            return merged.get(var, 0.5)
        return 0.5
    
    def visit_Expr(self, node):
        if not isinstance(node.value, (ast.BoolOp, ast.UnaryOp, ast.Call)):
            return node

        ## declarations of categorical choices
        if self._is_choice(node.value):
            return self._ground_choice(node.value)
        self._reject_nested_choice(node.value)
        
        ## detect aggregates like And(X) and ground them
        if self._is_aggregate(node.value):
            return self._ground_aggregate(node)

        ## with no type variables this runs once with an empty substitution, which
        ## still grounds calls on domain constants (e.g. s(a) → s__a)
        type_vars = self._find_type_vars(node.value)
        ground_stmts = []
        for substitution in self._enumerate_substitutions(type_vars):
            grounded = _GroundSubstituter(substitution, self).visit(
                copy.deepcopy(node.value)
            )

            ## find varibles without samplers 
            for child in ast.walk(grounded):
                if isinstance(child, ast.Name) and "__" in child.id:
                    if child.id not in self._emitted_samplers:
                        weight = self._get_weight(child.id)
                        ground_stmts.append(make_sampler(child.id, weight))
                        self._emitted_samplers.add(child.id)
            ground_stmts.append(ast.Expr(value=grounded))

        return ground_stmts
    
    def _find_type_vars(self, node):
        found = set()
        for child in ast.walk(node):
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Name):
                for arg in child.args:
                    if isinstance(arg, ast.Name) and arg.id in self.domains:
                        found.add(arg.id)
        return found

    def _enumerate_substitutions(self, type_vars):
        vars_list = sorted(type_vars)
        domain_lists = [self.domains[v] for v in vars_list]
        for combo in itertools.product(*domain_lists):
            yield dict(zip(vars_list, combo))

    def visit_Name(self, node):
        if "__" in node.id:
            raise ValueError(
                f"Variable name '{node.id}' contains '__', which is reserved "
                "for ground predicate notation"
            )
        return node
    
class _GroundSubstituter(ast.NodeTransformer):
    """Replaces predicate calls like s(X) with ground variable names like s__a."""

    def __init__(self, substitution, grounding):
        self.substitution = substitution
        self.grounding = grounding

    def visit_Call(self, node):
        self.generic_visit(node)

        if not isinstance(node.func, ast.Name):
            return node

        pred = node.func.id
        grounded_args = []
        has_substitution = False

        for arg in node.args:
            if not isinstance(arg, ast.Name):
                return node
            if arg.id in self.substitution:
                grounded_args.append(self.substitution[arg.id])
                has_substitution = True
            elif arg.id in self.grounding.var_types:
                grounded_args.append(arg.id)
                has_substitution = True
            else:
                grounded_args.append(arg.id)

        if not has_substitution:
            return node

        ground_name = f"{pred}__{'__'.join(grounded_args)}"
        if len(grounded_args) == 1:
            self.grounding.all_predicates.add(pred)
        else:
            self.grounding.relation_atoms.add(ground_name)
        return ast.Name(id=ground_name, ctx=ast.Load())


class ConstraintTransformer(ast.NodeTransformer):
    """A transformer that transforms the AST of a constraint program to a form that 
    can be executed as native Python. 

    For example, it can transform the following input program: 

        ```
        a: 0.9; b: 0.7
        (not a) or b
        a or b 
        ```

    to the following output program: 

        ```python 
            a = np.random.choice([True, False], p=[0.9, 0.1])
            b = np.random.choice([True, False], p=[0.7, 0.3])
            r1 = (not a) or b
            r2 = a or b
    
            if r1 and r2:
                return "True"
            else:
                return "False"
        ```
 
    """
    def __init__(self, variable_weights: dict[str, float] | None = None): 
        self.variable_weights = variable_weights if variable_weights is not None else {}
        self.constraint_counter = 0
        self.constraint_names = []

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        """Transforms variable weight annotations to sampling statements. 

        For example, it can transform the following input program: 
            ```
            a: 0.9; b: 0.7
            ```
        to the following output program: 
            ```
            a = np.random.choice([True, False], p=[0.9, 0.1])
            b = np.random.choice([True, False], p=[0.7, 0.3])
            ```
        """
        if isinstance(node.target, ast.Name) and node.target.id == "condition":
            return ast.Assert(test=self.visit(node.annotation))
    
        ### store the weight 
        assert isinstance(node.target, ast.Name)
        assert isinstance(node.annotation, ast.Constant)
        
        name = node.target.id
        weight = node.annotation.value          # raw float
        if not isinstance(weight, float):
            raise ValueError(f"Variable weight must be a float, got {type(weight)}")
        self.variable_weights[name] = weight
        

        assert isinstance(weight, float)
        return make_sampler(name, weight)
    
    def visit_Call(self, node: ast.Call):
        """Transforms boolean formulas in operator notation to native Python boolean expressions.
        
        e.g., it can transform the following input program:

            ```
            Implies(a, b)
            And(a, b)
            Or(a, b)
            Not(a)
            Biconditional(a, b)
            Xor(a, b)
            ```
        
        to the following output program:
        
            ```
            (not a) or b
            a and b
            a or b
            not a
            (a and b) or (not a and not b)
            (a and not b) or (not a and b)
            ```

        """
        self.generic_visit(node) 
        if not isinstance(node.func, ast.Name):
            return node
        
        args = node.args 
        match node.func.id: 
            case "Implies": 
                return ast.BoolOp(
                    op=ast.Or(),
                    values=[
                        ast.UnaryOp(op=ast.Not(), operand=args[0]), 
                        args[1]
                    ],
                )
            case "And":
                if len(args) == 1:
                    return args[0]
                return ast.BoolOp(op=ast.And(), values=args)
            case "Or":
                if len(args) == 1:
                    return args[0]
                return ast.BoolOp(op=ast.Or(), values=args)
            case "Not":
                assert len(args) == 1, "Wrong number of negation input"
                return ast.UnaryOp(
                    op=ast.Not(), operand=args[0],
                )
            case "Biconditional":
                assert len(args) == 2
                return ast.BoolOp(
                    op=ast.Or(),
                    values=[
                        ast.BoolOp(
                            op=ast.And(),
                            values=[args[0], args[1]],
                        ),
                        ast.BoolOp(
                            op=ast.And(),
                            values=[
                                ast.UnaryOp(op=ast.Not(), operand=args[0]), 
                                ast.UnaryOp(op=ast.Not(), operand=args[1])
                            ],
                        ),
                    ],
                )
            case "Xor":
                if len(args) == 1:
                    return args[0]
                return build_nary_xor(args)
            case _:
                return node

    def visit_Expr(self, node: ast.Expr):
        """Transforms boolean formulas to statements that compute the value of the formula. 

        For example, it can transform the following input program: 

            ```
            (not a) or b
            a or b 
            condition: a or b
            ```

        to the following output program: 

            ```
            r1 = (not a) or b
            r2 = a or b
            assert a or b
            ```

        """
        node.value = self.visit(node.value)

        ## ignore non boolean things
        if not isinstance(node.value, (ast.BoolOp, ast.UnaryOp, ast.Name)):
            return node
        
        self.constraint_counter += 1
        name = f"r{self.constraint_counter}"
        self.constraint_names.append(name)
        return ast.Assign(
            targets=[ast.Name(id=name, ctx=ast.Store())],
            value=node.value,
        )


class ConstraintSemantics(ast.NodeVisitor):
    """A semantics that executes the transformed AST of a constraint program. 
    """
    def __init__(self, mapper): 
        self.mapper = mapper
        self._formulas = []
        self._conditionals = [] 

    @property 
    def formulas(self) -> list[Any]:
        """Returns the list of formulas extracted from the program. 
        """
        return self._formulas
    
    @property 
    def conditionals(self) -> list[Any]:
        """Returns the list of conditionals extracted from the program. 
        """
        return self._conditionals

    def visit_Assign(self, node):
        # r1 = not a or b  →  extract the BoolOp
        # skip sampling assignments (np.random.choice calls)
        if isinstance(node.value, (ast.BoolOp, ast.UnaryOp, ast.Name)):
            formula = extract_cond(
                self.mapper, test=node.value,
            )
            self._formulas.append(formula)

    def visit_Assert(self, node):
        # assert not a or not b  →  conditioning
        formula = extract_cond(
            self.mapper, test=node.test,
        )
        self._conditionals.append(formula)

    def visit_FunctionDef(self, node):
        # descend into the function body
        self.generic_visit(node)

@LanguageRegistry(name="constraint")
class ConstraintLanguage(ASTModelingLanguage):
    """A modeling language for specifying Boolean constraints.

    Below is an example inline program. 

    ```python
        @Parser(language="constraint")
        def my_program():
            a: 0.9; b: 0.7
            (not a) or b
            a or b 
            condition: a or b
    ```
    where: 
        - variable weights are specified on the top as type annotations
        - constraints are specified as boolean formulas in the middle
        - conditioning statements are specified at the end with the "condition:" 
        prefix.

    Variables are independent by default. `OneOf` declares a categorical choice instead, 
    i.e., that exactly one option is true, with probabilities that sum to 1 (uniform, 
    unless given): 

    ```python
        @Parser(language="constraint")
        def my_program():
            n1: N; n2: N
            red: C; blue: C
            OneOf(color(N, C), C)                   # choose a color for each node
            not (color(n1, C) and color(n2, C))     # the nodes have different colors
    ```
    Unlike `Xor`, which asks whether independent variables happen to have exactly one 
    true among them, this does not change the probability of the program.

    Queries and evidence are written as in the program, with `~` for negation: 

    ```python
        my_program.inference(query={"color(n1, red)"}, evidence={"~color(n2, red)"})
    ```
    In the solver (e.g., in `weight_names`), the variable for this atom is `color__n1__red`, 
    which is accepted as well.
    
    """
    def __init__(self, **solver_kwargs) -> None:
        super().__init__(**solver_kwargs) 
        self._variable_weights = {}
        self._choices = []
        self._has_condition = False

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
        return set(self._variable_weights.keys())

    @property
    def _choice_atoms(self) -> set[str]:
        """The ground atoms that are options of a `OneOf` choice."""
        return {atom for group in self._choices for atom in group}

    def normalize_literals(self, literals: str) -> str:
        """Maps ground atoms to their variable names, e.g., `~at(r1, c2)` → `~at__r1__c2`. 

        Arguments: 
            literals: One or more literals, separated by spaces. 
        """
        def ground_name(match: re.Match) -> str:
            pred, args = match.groups()
            if pred in ALLOWED_CALLS:
                return match.group(0)
            return "__".join([pred, *(arg.strip() for arg in args.split(","))])

        return re.sub(r"(\w+)\(\s*(\w+(?:\s*,\s*\w+)*)\s*\)", ground_name, literals)

    def validate_inference(self, evidence: set[str], query: set[str], **kwargs) -> None:
        """Rejects inferences that would be normalized incorrectly for `OneOf` choices.
        
        Evidence replaces the weight of a literal by 1. That conditions on an independent 
        variable or on a chosen option, but ruling out an option also changes the 
        probabilities of the others. This cancels out if there is a query or a `condition:`.

        Arguments: 
            evidence: The evidence literals.
            query: The query literals.
        Raises: 
            ValueError: If the inference is not supported for programs with `OneOf`.
        """
        if not self._choices:
            return
        if kwargs.get("conditional") is not None:
            raise ValueError("Programs with OneOf need their condition in the program (`condition: ...`).")
        ruled_out = {str(e).replace("~", "").strip() for e in evidence if "~" in str(e)} & self._choice_atoms
        if ruled_out and not query and not self._has_condition:
            raise ValueError(
                f"Evidence against an option of a OneOf ({', '.join(sorted(ruled_out))}) is only supported "
                "together with a query. Use `condition: not ...` in the program instead."
            )

    def parse(self, tree: ast.AST) -> ast.AST:
        """Transforms the raw AST of the input program to a Python AST that can be executed. 
        Serves as the foundation of the transformation pipeline for the constraint language.
        
        Arguments: 
            tree: The raw AST of the input program.
        Returns:
            The transformed AST of the input program.
        """
        ## check for unsafe or unsupported syntax 
        ProgramValidator().visit(tree)

        ## ground the program 
        grounder = GroundingTransformer()
        tree = grounder.visit(tree)
        for name, weight in grounder.ground_variable_weights().items():
            self._variable_weights[name] = weight
        self._choices = grounder.choices
        tree = grounder.add_choice_samplers(tree)

        ## transform the program to executable Python
        transformer = ConstraintTransformer(self._variable_weights)
        tree = transformer.visit(tree)

        # find the function body
        func_def = tree.body[0]  # type: ignore

        # append if-then to the function body, not the module
        if len(transformer.constraint_names) == 0:
            func_def.body.append(ast.Return(value=ast.Constant("True")))
            ast.fix_missing_locations(tree)
            return tree
        elif len(transformer.constraint_names) == 1:
            test = ast.Name(id=transformer.constraint_names[0], ctx=ast.Load())
        else:
            test = ast.BoolOp(
                op=ast.And(),
                values=[ast.Name(id=n, ctx=ast.Load()) for n in transformer.constraint_names],
            )

        func_def.body.append(ast.If(
            test=test,
            body=[ast.Return(value=ast.Constant("True"))],
            orelse=[ast.Return(value=ast.Constant("False"))],
        ))

        ast.fix_missing_locations(tree)
        return tree
    
    def semantics(self, program) -> Solver:
        """Executes the transformed AST of the input program and returns the result. 
        
        Arguments: 
            program: 
                The raw python native program to extra semantics from and execute. 
                For the constraint language, this will be a string containing the raw program.
        Returns:
            The result of executing the input program. For the constraint language, 
            this will be a boolean value indicating whether the constraints are satisfied.
        
        """
        var_weights = self.variable_weights
        vars = [str(v) for v in var_weights.keys()]

        ## build the solver and mapper 
        solver_kwargs = dict(self.solver_kwargs)
        categoricals = self._choice_atoms | set(solver_kwargs.pop("categoricals", None) or ())
        solver = Solver.from_kwargs(
            var_list=vars, # type: ignore 
            var_weights=var_weights, # type: ignore 
            categoricals=categoricals or None, # type: ignore
            **solver_kwargs, # type: ignore
        )

        ## build the core formula using solver mapper 
        mapper = solver.solver 
        semantics = ConstraintSemantics(mapper)

        tree = ast.parse(program)
        semantics.visit(tree)
        solver.add(semantics.formulas)

        if semantics.conditionals:
            if len(semantics.conditionals) > 1:
                raise ValueError(
                    "Multiple conditionals not supported yet, manually conjoin."
                )
            ## the options of a `OneOf` are exclusive under the condition as well: without
            ## this, the probability of the condition would count impossible cases
            conditional = semantics.conditionals[0]
            for group in self._choices:
                exactly_one = build_nary_xor([ast.Name(id=atom, ctx=ast.Load()) for atom in group])
                conditional = mapper.And(conditional, extract_cond(mapper, test=exactly_one))
            solver.add_conditional(conditional)
        self._has_condition = bool(semantics.conditionals)

        return solver 
    
        