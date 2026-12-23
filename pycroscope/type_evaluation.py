"""

Implementation of type evaluation.

"""

import ast
import contextlib
import operator
import sys
from collections.abc import Callable, Container, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

from typing_extensions import Sentinel

from .relations import is_assignable_with_reason, is_subtype_with_reason
from .stacked_scopes import (
    Constraint,
    ConstraintType,
    VarnameWithOrigin,
    constrain_value,
)
from .value import (
    NO_RETURN_VALUE,
    BoundsMap,
    CanAssign,
    CanAssignContext,
    CanAssignError,
    KnownValue,
    MultiValuedValue,
    SequenceValue,
    TypeVarMap,
    Value,
    flatten_values,
    unannotate,
    unify_bounds_maps,
    unite_values,
)

ARGS = Sentinel("ARGS")
KWARGS = Sentinel("KWARGS")
DEFAULT = Sentinel("DEFAULT")
UNKNOWN = Sentinel("UNKNOWN")

# How a bound argument was filled: int for a positional arg,
# str for a keyword arg, DEFAULT for a parameter filled from the
# default, ARGS for a parameter filled from *args, KWARGS for **kwargs,
# UNKNOWN if there are multiple possibilities.
Position = int | str | DEFAULT | ARGS | KWARGS | UNKNOWN

VarMap = Mapping[str, Value]


class Condition:
    def display(self, negated: bool = False) -> CanAssignError:
        raise NotImplementedError  # pragma: no cover


class NullCondition(Condition):
    def display(self, negated: bool = False) -> CanAssignError:
        return CanAssignError()  # pragma: no cover


@dataclass
class ConditionList(Condition):
    children: Sequence[Condition]

    def display(self, negated: bool = False) -> CanAssignError:
        return CanAssignError(
            children=[c.display(negated=negated) for c in self.children]
        )


@dataclass
class NotCondition(Condition):
    condition: Condition

    def display(self, negated: bool = False) -> CanAssignError:
        return self.condition.display(negated=not negated)


@dataclass
class ArgumentKindCondition(Condition):
    argument: str
    function: Literal["is_provided", "is_positional", "is_keyword"]

    def display(self, negated: bool = False) -> CanAssignError:
        maybe_not = " not" if negated else ""
        text = f"Argument {self.argument} was{maybe_not} provided"
        if self.function == "is_positional":
            return CanAssignError(f"{text} as a positional argument")
        elif self.function == "is_keyword":
            return CanAssignError(f"{text} as a keyword argument")
        else:
            return CanAssignError(text)


@dataclass
class PlatformCondition(Condition):
    actual: str
    op: type[ast.cmpop]
    expected: object

    def display(self, negated: bool = False) -> CanAssignError:
        if negated:
            op = _OP_TO_DATA[self.op].negation
        else:
            op = self.op
        text = _OP_TO_DATA[op].text
        return CanAssignError(f"Platform ({self.actual}) {text} {self.expected}")


@dataclass
class VersionCondition(Condition):
    actual: tuple[int, ...]
    op: type[ast.cmpop]
    expected: object

    def _display_version(self, version: object) -> str:
        if isinstance(version, tuple):
            return ".".join(map(str, version))
        return str(version)

    def display(self, negated: bool = False) -> CanAssignError:
        if negated:
            op = _OP_TO_DATA[self.op].negation
        else:
            op = self.op
        text = _OP_TO_DATA[op].text
        return CanAssignError(
            f"Platform ({self._display_version(self.actual)})"
            f" {text} {self._display_version(self.expected)}"
        )


@dataclass
class RuntimeEnvironmentCondition(Condition):
    name: str
    actual: object
    op: type[ast.cmpop] | Literal["startswith"]
    expected: object

    def display(self, negated: bool = False) -> CanAssignError:
        if self.op == "startswith":
            maybe_not = " does not" if negated else ""
            return CanAssignError(
                f"{self.name} ({self.actual!r}){maybe_not} starts with {self.expected!r}"
            )
        op = _OP_TO_DATA[self.op].negation if negated else self.op
        text = _OP_TO_DATA[op].text
        return CanAssignError(f"{self.name} ({self.actual!r}) {text} {self.expected!r}")


@dataclass
class IsOfTypeCondition(Condition):
    arg: str
    op: "_Operator"
    original_arg_type: Value
    remaining_type: Value
    expected_type: Value
    exclude_any: bool = True

    def display(self, negated: bool = False) -> CanAssignError:
        positive_text = _OP_TO_DATA[self.op].text
        negative_text = _OP_TO_DATA[_OP_TO_DATA[self.op].negation].text
        if negated:
            positive_text, negative_text = negative_text, positive_text

        original_arg_type = self.original_arg_type
        remaining_type = self.remaining_type
        matched_type = subtract_unions(original_arg_type, remaining_type)

        if remaining_type is NO_RETURN_VALUE:
            text = positive_text
            type_to_show = matched_type
        else:
            assert matched_type is not NO_RETURN_VALUE
            text = f"partially {positive_text}"
            type_to_show = unite_values(matched_type, remaining_type)
        if self.exclude_any:
            epilog = ""
        else:
            epilog = " (using permissive Any semantics)"
        if self.op not in (ast.LtE, ast.Gt) and isinstance(
            self.expected_type, KnownValue
        ):
            expected_type = repr(self.expected_type.val)
        else:
            expected_type = str(self.expected_type)
        return CanAssignError(
            f"Argument {self.arg} (type: {type_to_show}) {text} {expected_type}{epilog}"
        )


def subtract_unions(left: Value, right: Value) -> Value:
    if right is NO_RETURN_VALUE:
        return left
    right_vals = set(flatten_values(right))
    remaining = [
        subval
        for subval in flatten_values(unannotate(left))
        if subval not in right_vals
    ]
    return unite_values(*remaining)


_Operator = type[ast.cmpop] | Literal["is of type", "is not of type"]


@dataclass
class _Comparator:
    text: str
    negation: _Operator
    impl: Callable[[Any, Any], Any]


def _dummy_impl(left: object, right: object) -> object:
    raise NotImplementedError  # pragma: no cover


def _in(left: object, right: Container[object]) -> bool:
    return operator.contains(right, left)


def _not_in(left: object, right: Container[object]) -> bool:
    return not operator.contains(right, left)


_OP_TO_DATA: dict[_Operator, _Comparator] = {
    ast.Is: _Comparator("is", ast.IsNot, operator.is_),
    ast.IsNot: _Comparator("is not", ast.Is, operator.is_not),
    ast.Eq: _Comparator("==", ast.NotEq, operator.eq),
    ast.NotEq: _Comparator("!=", ast.Eq, operator.ne),
    ast.Gt: _Comparator(">", ast.LtE, operator.gt),
    ast.LtE: _Comparator("<=", ast.Gt, operator.le),
    ast.Lt: _Comparator("<", ast.GtE, operator.lt),
    ast.GtE: _Comparator(">=", ast.Lt, operator.ge),
    ast.In: _Comparator("in", ast.NotIn, _in),
    ast.NotIn: _Comparator("not in", ast.In, _not_in),
    "is of type": _Comparator("is of type", "is not of type", _dummy_impl),
    "is not of type": _Comparator("is not of type", "is of type", _dummy_impl),
}


@dataclass
class InvalidEvaluation:
    message: str
    node: ast.AST


@dataclass
class UserRaisedError:
    message: str
    active_conditions: Sequence[Condition]
    argument: str | None = None

    def get_detail(self) -> str | None:
        if self.active_conditions:
            return str(
                CanAssignError(
                    children=[cond.display() for cond in self.active_conditions]
                )
            )
        return None


EvaluateError = InvalidEvaluation | UserRaisedError


@dataclass
class EvalContext:
    variables: VarMap
    positions: Mapping[str, Position]
    can_assign_context: CanAssignContext
    tv_map: TypeVarMap

    @contextmanager
    def narrow_variables(self, varmap: VarMap) -> Generator[None]:
        old_varmap = self.variables
        new_varmap = {**old_varmap, **varmap}
        try:
            self.variables = new_varmap
            yield
        finally:
            self.variables = old_varmap


@dataclass
class Evaluator:
    node: ast.FunctionDef | ast.AsyncFunctionDef
    return_annotation: Value

    def evaluate(self, ctx: EvalContext) -> tuple[Value, Sequence[UserRaisedError]]:
        visitor = EvaluateVisitor(self, ctx)
        result = visitor.run()
        errors = [e for e in visitor.errors if isinstance(e, UserRaisedError)]
        return result, errors

    def validate(self, ctx: EvalContext) -> list[InvalidEvaluation]:
        visitor = EvaluateVisitor(self, ctx, validation_mode=True)
        visitor.run()
        return [
            error for error in visitor.errors if isinstance(error, InvalidEvaluation)
        ]

    def evaluate_type(self, __node: ast.AST) -> Value:
        raise NotImplementedError  # pragma: no cover

    def evaluate_value(self, __node: ast.AST) -> Value:
        raise NotImplementedError  # pragma: no cover

    def evaluate_generic_type(self, __node: ast.AST, __ctx: EvalContext) -> Value:
        typ = self.evaluate_type(__node)
        return typ.substitute_typevars(__ctx.tv_map)


@dataclass
class CombinedReturn:
    children: Sequence[Value | None]

    @classmethod
    def make(cls, *returns: "EvalReturn") -> "EvalReturn":
        if len(returns) == 1:
            return returns[0]
        children = []
        for child in returns:
            if isinstance(child, CombinedReturn):
                children += child.children
            else:
                children.append(child)
        return CombinedReturn(children)


EvalReturn = None | Value | CombinedReturn


@dataclass
class ConditionReturn:
    condition: Condition
    # These are None if there is no match, and a (possibly empty)
    # map of new variable values if there is a match.
    left_varmap: VarMap | None = None
    right_varmap: VarMap | None = None

    def reverse(self) -> "ConditionReturn":
        return ConditionReturn(
            left_varmap=self.right_varmap,
            right_varmap=self.left_varmap,
            condition=NotCondition(self.condition),
        )


def _is_sys_attribute(node: ast.expr, attribute: str) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == attribute
        and isinstance(node.value, ast.Name)
        and node.value.id == "sys"
    )


def _runtime_environment_operand(node: ast.Attribute) -> tuple[str, object] | None:
    if _is_sys_attribute(node, "platform"):
        return "sys.platform", sys.platform
    if _is_sys_attribute(node, "version_info"):
        return "sys.version_info", sys.version_info
    if isinstance(node.value, ast.Attribute) and _is_sys_attribute(
        node.value, "implementation"
    ):
        if node.attr == "name":
            return "sys.implementation.name", sys.implementation.name
        if node.attr == "version":
            return "sys.implementation.version", sys.implementation.version
    return None


@dataclass
class ConditionEvaluator(ast.NodeVisitor):
    evaluator: Evaluator
    ctx: EvalContext
    validation_mode: bool = False
    errors: list[EvaluateError] = field(default_factory=list, init=False)

    def return_invalid(self, message: str, node: ast.AST) -> ConditionReturn:
        self.errors.append(InvalidEvaluation(message, node))
        return ConditionReturn(NullCondition())

    def visit_Call(self, node: ast.Call) -> ConditionReturn:
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "startswith"
            and _is_sys_attribute(node.func.value, "platform")
        ):
            if node.keywords or len(node.args) != 1:
                return self.return_invalid(
                    "sys.platform.startswith() takes one positional argument", node
                )
            prefix = self.evaluate_literal(node.args[0])
            if prefix is None:
                return ConditionReturn(NullCondition())
            if not isinstance(prefix.val, str):
                return self.return_invalid(
                    "sys.platform.startswith() requires a string literal", node.args[0]
                )
            result = sys.platform.startswith(prefix.val)
            condition = RuntimeEnvironmentCondition(
                "sys.platform", sys.platform, "startswith", prefix.val
            )
            if result:
                return ConditionReturn(condition, left_varmap={})
            return ConditionReturn(condition, right_varmap={})
        if not isinstance(node.func, ast.Name):
            return self.return_invalid("Unexpected call", node.func)
        name = node.func.id
        if name in ("is_provided", "is_positional", "is_keyword"):
            if node.keywords or len(node.args) != 1:
                return self.return_invalid(f"{name}() takes a single argument", node)
            if not isinstance(node.args[0], ast.Name):
                return self.return_invalid(
                    f"Argument to {name}() must be a variable", node.args[0]
                )
            variable = node.args[0].id
            try:
                position = self.ctx.positions[variable]
            except KeyError:
                return self.return_invalid(
                    f"{variable} is not a valid variable", node.args[0]
                )
            if name == "is_provided":
                match = position is not DEFAULT and position is not UNKNOWN
            elif name == "is_positional":
                match = position is ARGS or isinstance(position, int)
            else:
                assert name == "is_keyword"
                match = position is KWARGS or isinstance(position, str)
            condition = ArgumentKindCondition(variable, name)
            if match:
                return ConditionReturn(left_varmap={}, condition=condition)
            else:
                return ConditionReturn(
                    right_varmap={}, condition=NotCondition(condition)
                )
        elif name == "is_of_type":
            if len(node.args) != 2:
                return self.return_invalid(
                    "is_of_type() takes two positional arguments", node
                )
            varname_node = node.args[0]
            typ = self.evaluator.evaluate_generic_type(node.args[1], self.ctx)
            exclude_any = True
            for keyword in node.keywords:
                if keyword.arg == "exclude_any":
                    if isinstance(keyword.value, ast.Constant) and isinstance(
                        keyword.value.value, bool
                    ):
                        exclude_any = keyword.value.value
                    else:
                        return self.return_invalid(
                            "exclude_any argument must be a literal bool", keyword.value
                        )
                else:
                    return self.return_invalid(
                        "Invalid keyword argument to is_of_type()", keyword
                    )
            return self.visit_is_of_type(
                varname_node, typ, "is of type", exclude_any=exclude_any
            )
        else:
            return self.return_invalid(f"Invalid function {name}", node.func)

    def visit_is_of_type(
        self,
        varname_node: ast.AST,
        typ: Value,
        op: _Operator,
        *,
        exclude_any: bool = True,
    ) -> ConditionReturn:
        if not isinstance(varname_node, ast.Name):
            return self.return_invalid(
                "First argument to is_of_type() must be a name", varname_node
            )
        val = self.get_name(varname_node)
        if val is None:
            return ConditionReturn(NullCondition())
        can_assign = can_assign_maybe_exclude_any(
            typ, val, self.ctx.can_assign_context, exclude_any
        )
        condition = IsOfTypeCondition(
            varname_node.id, op, val, NO_RETURN_VALUE, typ, exclude_any=exclude_any
        )
        constraint = Constraint(
            VarnameWithOrigin(""), ConstraintType.intersect_with, True, typ
        )
        if isinstance(can_assign, CanAssignError):
            pair = decompose_union(typ, val, self.ctx.can_assign_context, exclude_any)
            if pair is not None:
                _, remaining = pair
                return ConditionReturn(
                    condition=IsOfTypeCondition(
                        varname_node.id,
                        op,
                        val,
                        remaining,
                        typ,
                        exclude_any=exclude_any,
                    ),
                    left_varmap={
                        varname_node.id: constrain_value(
                            val, constraint, ctx=self.ctx.can_assign_context
                        )
                    },
                    right_varmap={varname_node.id: remaining},
                )
            return ConditionReturn(right_varmap={}, condition=NotCondition(condition))
        else:
            return ConditionReturn(
                left_varmap={
                    varname_node.id: constrain_value(
                        val, constraint, ctx=self.ctx.can_assign_context
                    )
                },
                condition=condition,
            )

    def _visit_logical_op(self, node: ast.UnaryOp | ast.BoolOp) -> ConditionReturn:
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return self.visit(node.operand).reverse()
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            return self._visit_and_or(node)
        kind = "unary" if isinstance(node, ast.UnaryOp) else "boolean"
        return self.return_invalid(f"Unsupported {kind} operation", node)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ConditionReturn:
        return self._visit_logical_op(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> ConditionReturn:
        return self._visit_logical_op(node)

    def visit_Compare(self, node: ast.Compare) -> ConditionReturn:
        if len(node.ops) != 1:
            return self.return_invalid("Chained comparison is unsupported", node)
        op = node.ops[0]
        right = node.comparators[0]
        right_operand = self.evaluate_literal(right)
        if right_operand is None:
            return ConditionReturn(NullCondition())
        if isinstance(node.left, ast.Name) and isinstance(
            op, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)
        ):
            ret = self.visit_is_of_type(node.left, right_operand, type(op))
            if isinstance(op, (ast.NotEq, ast.IsNot)):
                return ret.reverse()
            return ret

        if isinstance(node.left, ast.Attribute):
            environment = _runtime_environment_operand(node.left)
            if environment is not None:
                name, left_operand = environment
                data = _OP_TO_DATA[type(op)]
                try:
                    result = data.impl(left_operand, right_operand.val)
                except Exception:
                    return self.return_invalid(f"Invalid {name} comparison", node)
                if name == "sys.platform":
                    condition = PlatformCondition(
                        sys.platform, type(op), right_operand.val
                    )
                elif name == "sys.version_info":
                    condition = VersionCondition(
                        sys.version_info[:2], type(op), right_operand.val
                    )
                else:
                    condition = RuntimeEnvironmentCondition(
                        name, left_operand, type(op), right_operand.val
                    )
                if result:
                    return ConditionReturn(condition, left_varmap={})
                else:
                    return ConditionReturn(condition, right_varmap={})

        return self.return_invalid("Unsupported comparison operator", node)

    def _visit_and_or(self, node: ast.BoolOp) -> ConditionReturn:
        if self.validation_mode:
            for operand in node.values:
                self.visit(operand)
            return ConditionReturn(NullCondition())
        active = []
        is_and = isinstance(node.op, ast.And)
        remaining_varmaps = []
        narrowed_varmap = {}
        stack = contextlib.ExitStack()
        with stack:
            for operand in node.values:
                result = self.visit(operand)
                active.append(result.condition)
                if is_and:
                    if result.left_varmap is None:
                        # Condition returns False
                        return ConditionReturn(
                            right_varmap=result.right_varmap,
                            condition=ConditionList(active),
                        )
                    elif result.right_varmap is None:
                        # Condition returns True
                        narrowed_varmap.update(result.left_varmap)
                        stack.enter_context(
                            self.ctx.narrow_variables(result.left_varmap)
                        )
                    else:
                        # Condition matches partially
                        narrowed_varmap.update(result.left_varmap)
                        stack.enter_context(
                            self.ctx.narrow_variables(result.left_varmap)
                        )
                        remaining_varmaps.append(result.right_varmap)
                else:
                    if result.left_varmap is None:
                        # Condition returns False
                        narrowed_varmap.update(result.right_varmap)
                        stack.enter_context(
                            self.ctx.narrow_variables(result.right_varmap)
                        )
                    elif result.right_varmap is None:
                        # Condition returns True
                        return ConditionReturn(
                            left_varmap=result.left_varmap,
                            condition=ConditionList(active),
                        )
                    else:
                        # Condition partially matches
                        narrowed_varmap.update(result.right_varmap)
                        stack.enter_context(
                            self.ctx.narrow_variables(result.right_varmap)
                        )
                        remaining_varmaps.append(result.left_varmap)

        # We got only partial matches
        if is_and:
            return ConditionReturn(
                ConditionList(active),
                left_varmap=narrowed_varmap,
                right_varmap=unite_varmaps(remaining_varmaps),
            )
        else:
            return ConditionReturn(
                ConditionList(active),
                left_varmap=unite_varmaps(remaining_varmaps),
                right_varmap=narrowed_varmap,
            )

    def evaluate_literal(self, node: ast.expr) -> KnownValue | None:
        val = self.evaluator.evaluate_value(node)
        if isinstance(val, SequenceValue):
            val = val.make_known_value()
        if isinstance(val, KnownValue):
            return val
        self.errors.append(InvalidEvaluation("Only literals supported", node))
        return None

    def get_name(self, node: ast.Name) -> Value | None:
        try:
            return self.ctx.variables[node.id]
        except KeyError:
            self.errors.append(InvalidEvaluation(f"Invalid variable {node.id}", node))
            return None


@dataclass
class EvaluateVisitor(ast.NodeVisitor):
    evaluator: Evaluator
    ctx: EvalContext
    errors: list[EvaluateError] = field(default_factory=list)
    active_conditions: list[Condition] = field(default_factory=list)
    validation_mode: bool = False

    def run(self) -> Value:
        ret = self.visit(self.evaluator.node)
        return self._evaluate_ret(ret, self.evaluator.node)

    def _evaluate_ret(self, ret: EvalReturn, node: ast.AST) -> Value:
        if ret is None:
            return self.evaluator.return_annotation.substitute_typevars(self.ctx.tv_map)
        elif isinstance(ret, CombinedReturn):
            children = [self._evaluate_ret(child, node) for child in ret.children]
            return unite_values(*children)
        else:
            return ret

    def add_invalid(self, message: str, node: ast.AST) -> None:
        error = InvalidEvaluation(message, node)
        self.errors.append(error)

    @contextmanager
    def add_active_condition(self, condition: Condition) -> Generator[None]:
        self.active_conditions.append(condition)
        try:
            yield
        finally:
            popped = self.active_conditions.pop()
            assert popped == condition

    def visit_FunctionDef(self, node: ast.FunctionDef) -> EvalReturn:
        return self.visit_block(node.body)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> EvalReturn:
        return self.visit_block(node.body)

    def visit_block(self, statements: Sequence[ast.stmt]) -> EvalReturn:
        possible_returns = []
        for stmt in statements:
            result = self.visit(stmt)
            if result is None:
                continue
            if isinstance(result, Value):
                return CombinedReturn.make(*possible_returns, result)
            else:
                if all(res is not None for res in result.children):
                    return CombinedReturn.make(*possible_returns, *result.children)
                else:
                    possible_returns += [
                        res for res in result.children if res is not None
                    ]
        return CombinedReturn.make(*possible_returns, None)

    def visit_Pass(self, node: ast.Pass) -> EvalReturn:
        return None

    def visit_Return(self, node: ast.Return) -> EvalReturn:
        if node.value is None:
            self.add_invalid("return statement must have a value", node)
            return KnownValue(None)
        return self.evaluator.evaluate_generic_type(node.value, self.ctx)

    def visit_Expr(self, node: ast.Expr) -> EvalReturn:
        if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name):
            name = node.value.func.id
            if name == "show_error":
                return self.visit_show_error(node.value)
            elif name == "reveal_type":
                return self.visit_reveal_type(node.value)
        self.add_invalid("Invalid statement", node)
        return None

    def visit_reveal_type(self, call: ast.Call) -> EvalReturn:
        if len(call.args) != 1 or call.keywords:
            self.add_invalid(
                "reveal_type() takes exactly one positional argument", call
            )
            return None
        arg = call.args[0]
        if not isinstance(arg, ast.Name):
            self.add_invalid("reveal_type() argument must be a variable name", arg)
            return None
        try:
            val = self.ctx.variables[arg.id]
        except KeyError:
            self.errors.append(InvalidEvaluation(f"Invalid variable {arg.id}", arg))
            return None
        message = (
            f"Type of {arg.id} is {self.ctx.can_assign_context.display_value(val)}"
        )
        self.errors.append(UserRaisedError(message, [], argument=arg.id))
        return None

    def visit_show_error(self, call: ast.Call) -> EvalReturn:
        if len(call.args) != 1:
            self.add_invalid("show_error() takes exactly one positional argument", call)
            return None
        arg = call.args[0]
        if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str):
            self.add_invalid(
                "show_error() message must be a string literal", call.args[0]
            )
            return None
        message = arg.value
        argument = None
        for keyword in call.keywords:
            if keyword.arg == "argument":
                if not isinstance(keyword.value, ast.Name):
                    self.add_invalid("argument must be a name", keyword.value)
                    return None
                argument = keyword.value.id
                if argument not in self.ctx.variables:
                    self.add_invalid(
                        f"{argument} is not a valid argument", keyword.value
                    )
                    return None
            else:
                self.add_invalid("Invalid keyword argument to show_error()", keyword)
                return None
        self.errors.append(
            UserRaisedError(message, list(self.active_conditions), argument)
        )
        return None

    def visit_If(self, node: ast.If) -> EvalReturn:
        visitor = ConditionEvaluator(self.evaluator, self.ctx, self.validation_mode)
        condition = visitor.visit(node.test)
        self.errors += visitor.errors
        if self.validation_mode:
            self.visit_block(node.body)
            self.visit_block(node.orelse)
            return None
        if condition.left_varmap is not None:
            with (
                self.ctx.narrow_variables(condition.left_varmap),
                self.add_active_condition(condition.condition),
            ):
                left_result = self.visit_block(node.body)
        else:
            left_result = None
        if condition.right_varmap is not None:
            with self.ctx.narrow_variables(condition.right_varmap):
                right_result = self.visit_block(node.orelse)
        else:
            right_result = None
        if condition.left_varmap is not None:
            if condition.right_varmap is not None:
                return CombinedReturn.make(left_result, right_result)
            else:
                return left_result
        else:
            if condition.right_varmap is not None:
                return right_result
            else:
                self.add_invalid(
                    "Condition must either match or not match", node
                )  # pragma: no cover
                return None  # pragma: no cover

    def generic_visit(self, node: ast.AST) -> Any:
        self.add_invalid("Invalid code in type evaluator", node)  # pragma: no cover
        return None  # pragma: no cover


def decompose_union(
    expected_type: Value, parent_value: Value, ctx: CanAssignContext, exclude_any: bool
) -> tuple[BoundsMap, Value] | None:
    value = unannotate(parent_value)
    if isinstance(value, MultiValuedValue):
        bounds_maps = []
        remaining_values = []
        for val in value.vals:
            can_assign = can_assign_maybe_exclude_any(
                expected_type, val, ctx, exclude_any
            )
            if isinstance(can_assign, CanAssignError):
                remaining_values.append(val)
            else:
                bounds_maps.append(can_assign)
        if bounds_maps:
            result = unify_bounds_maps(bounds_maps)
            assert (
                remaining_values
            ), f"all union members matched between {expected_type} and {parent_value}"
            return result, unite_values(*remaining_values)
    return None


def can_assign_maybe_exclude_any(
    left: Value, right: Value, ctx: CanAssignContext, exclude_any: bool
) -> CanAssign:
    if exclude_any:
        return is_subtype_with_reason(left, right, ctx)
    else:
        return is_assignable_with_reason(left, right, ctx)


def unite_varmaps(varmaps: Sequence[VarMap]) -> VarMap | None:
    if not varmaps:
        return None
    keys = set.intersection(*[set(m) for m in varmaps])
    return {
        key: unite_values(*[varmap.get(key, NO_RETURN_VALUE) for varmap in varmaps])
        for key in keys
    }
