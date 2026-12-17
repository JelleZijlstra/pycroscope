"""

The :class:`Signature` object and associated functionality. This
provides a way to represent rich callable objects and type check
calls.

"""

import ast
import collections.abc
import enum
import inspect
import itertools
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from types import FunctionType, MethodDescriptorType, MethodType, WrapperDescriptorType
from typing import Any, ClassVar, NamedTuple, TypeVar, get_args, get_origin

from typing_extensions import Self, Sentinel, assert_never

import pycroscope
from pycroscope import relations

from .error_code import Error, ErrorCode
from .input_sig import (
    ActualArguments,
    AnySig,
    FullSignature,
    InputSigValue,
    TypedDictExtraItems,
    assert_input_sig,
    coerce_paramspec_specialization_to_input_sig,
    input_sigs_have_relation,
)
from .maybe_asynq import asynq
from .node_visitor import Replacement
from .options import IntegerOption
from .relations import (
    Relation,
    RelationContext,
    can_assign_and_used_any,
    has_relation,
    has_relation_from_ctx,
    intersect_multi,
)
from .safe import is_instance_of_typing_name, safe_getattr, safe_str
from .stacked_scopes import (
    NULL_CONSTRAINT,
    AbstractConstraint,
    AndConstraint,
    Composite,
    Constraint,
    ConstraintType,
    OrConstraint,
    VarnameWithOrigin,
)
from .type_evaluation import (
    ARGS,
    DEFAULT,
    KWARGS,
    UNKNOWN,
    EvalContext,
    Evaluator,
    Position,
)
from .typevar import resolve_bounds_map
from .value import (
    NO_RETURN_VALUE,
    AddPredicateExtension,
    AnnotatedValue,
    AnySource,
    AnyValue,
    AsyncTaskIncompleteValue,
    Bound,
    BoundsMap,
    CallableValue,
    CanAssign,
    CanAssignContext,
    CanAssignError,
    ClassKey,
    ClassOwner,
    ConstraintExtension,
    DictIncompleteValue,
    GenericValue,
    InferenceVarValue,
    IntersectionValue,
    KnownValue,
    KVPair,
    LowerBound,
    MultiValuedValue,
    NoReturnConstraintExtension,
    NoReturnGuardExtension,
    NotValue,
    ParameterTypeGuardExtension,
    ParamSpecArgsValue,
    ParamSpecKwargsValue,
    ParamSpecParam,
    PartialCallValue,
    PartialValue,
    PartialValueOperation,
    PredicateValue,
    SequenceValue,
    SimpleType,
    SubclassValue,
    SyntheticClassObjectValue,
    SyntheticModuleValue,
    TypedDictValue,
    TypedValue,
    TypeFormValue,
    TypeGuardExtension,
    TypeIsExtension,
    TypeParam,
    TypeVarMap,
    TypeVarParam,
    TypeVarTupleBindingValue,
    TypeVarTupleParam,
    TypeVarTupleValue,
    TypeVarValue,
    UnboundMethodValue,
    UpperBound,
    Value,
    Variance,
    annotate_value,
    concrete_values_from_iterable,
    flatten_values,
    get_tv_map,
    intersect_bounds_maps,
    iter_type_params_in_value,
    iter_typevar_map_items,
    make_inference_typevar_map,
    replace_fallback,
    replace_known_sequence_value,
    stringify_object,
    typevar_map_from_varlike_pairs,
    unannotate,
    unannotate_value,
    unify_bounds_maps,
    unite_values,
)

UNANNOTATED = AnyValue(AnySource.unannotated)
ELLIPSIS = Sentinel("ELLIPSIS")
ELLIPSIS_COMPOSITE = Composite(AnyValue(AnySource.ellipsis_callable))
NO_ARG_SENTINEL = KnownValue(Sentinel("no argument given"))


def _is_staticmethod_callable(func: FunctionType) -> bool:
    module = inspect.getmodule(func)
    if module is None:
        return False
    qualname_parts = func.__qualname__.split(".")
    if len(qualname_parts) < 2:
        return False
    owner: object = module
    for part in qualname_parts[:-1]:
        try:
            owner = getattr(owner, part)
        except AttributeError:
            return False
    attr_name = qualname_parts[-1]
    try:
        member = inspect.getattr_static(owner, attr_name)
    except AttributeError:
        return False
    return isinstance(member, staticmethod)


def _should_widen_constructor_typevar(param: TypeParam) -> bool:
    return isinstance(param, TypeVarParam) and not param.is_self


def _is_identity_typevar_solution(param: TypeParam, value: Value) -> bool:
    match param:
        case ParamSpecParam():
            return (
                isinstance(value, InputSigValue)
                and isinstance(value.input_sig, ParamSpecParam)
                and value.input_sig.param_spec is param.param_spec
            )
        case TypeVarTupleParam():
            return (
                isinstance(value, TypeVarTupleValue) and value.typevar is param.typevar
            )
        case TypeVarParam():
            return (
                isinstance(value, TypeVarValue)
                and value.typevar_param.typevar is param.typevar
            )
        case _:
            assert_never(param)


def _should_widen_constructor_typevar_solutions(
    callable_obj: object | None, return_value: Value
) -> bool:
    if isinstance(callable_obj, MethodType):
        callable_obj = callable_obj.__func__
    return (
        isinstance(return_value, GenericValue)
        and isinstance(callable_obj, FunctionType)
        and callable_obj.__name__ in {"__init__", "__new__"}
    )


def _constructor_origin_from_callee(callee: Value | None) -> ClassKey | None:
    if callee is None:
        return None
    callee = replace_fallback(callee)
    if (
        isinstance(callee, PartialValue)
        and callee.operation is PartialValueOperation.SUBSCRIPT
    ):
        return _constructor_origin_from_callee(callee.root)
    if isinstance(callee, KnownValue):
        origin = get_origin(callee.val)
        if isinstance(origin, type):
            return origin
        if isinstance(callee.val, type):
            return callee.val
        return None
    if isinstance(callee, SyntheticClassObjectValue):
        return callee.class_type.typ
    if isinstance(callee, SubclassValue):
        typ = callee.typ
        if isinstance(typ, GenericValue):
            return typ.typ
        if isinstance(typ, TypedValue):
            return typ.typ
        return None
    return None


def _constructor_should_preserve_strong_return(callee: Value | None) -> bool:
    if callee is None:
        return False
    callee = replace_fallback(callee)
    if (
        isinstance(callee, PartialValue)
        and callee.operation is PartialValueOperation.SUBSCRIPT
    ):
        return _constructor_should_preserve_strong_return(callee.root)
    if isinstance(callee, SubclassValue):
        return not isinstance(callee.typ, (TypedValue, GenericValue))
    return False


def _is_explicitly_specialized_constructor_callee(callee: Value | None) -> bool:
    if callee is None:
        return False
    callee = replace_fallback(callee)
    if (
        isinstance(callee, PartialValue)
        and callee.operation is PartialValueOperation.SUBSCRIPT
    ):
        return _constructor_origin_from_callee(callee.root) is not None
    if isinstance(callee, KnownValue):
        origin = get_origin(callee.val)
        return isinstance(origin, type) and bool(get_args(callee.val))
    return False


def _should_weaken_call_return(
    callable_obj: object | None,
    callee: Value | None,
    return_value: Value,
    ctx: CanAssignContext,
    *,
    has_inferable_typevars: bool,
) -> bool:
    if not has_inferable_typevars:
        return False
    origin = _constructor_origin_from_callee(callee)
    if origin is None or not isinstance(return_value, GenericValue):
        return False
    if return_value.typ != origin:
        return False
    if _constructor_should_preserve_strong_return(callee):
        return False
    if not _generic_has_invariant_type_parameters(return_value, ctx):
        return False
    if _is_explicitly_specialized_constructor_callee(callee):
        return False
    if isinstance(callable_obj, MethodType):
        callable_obj = callable_obj.__func__
    if isinstance(callable_obj, FunctionType):
        return callable_obj.__name__ in {"__init__", "__new__"}
    return True


def _generic_has_invariant_type_parameters(
    value: GenericValue, ctx: CanAssignContext
) -> bool:
    return any(
        type_param.variance is Variance.INVARIANT
        for type_param in ctx.get_type_parameters(value.typ)
    )


def _weaken_call_return(return_value: "Value | ImplReturn") -> "Value | ImplReturn":
    if isinstance(return_value, ImplReturn):
        inner = return_value.return_value
        if isinstance(inner, GenericValue) and not inner.weak:
            inner = GenericValue(inner.typ, inner.args, weak=True)
        return ImplReturn(inner, return_value.constraint, return_value.no_return_unless)
    if isinstance(return_value, GenericValue) and not return_value.weak:
        return GenericValue(return_value.typ, return_value.args, weak=True)
    return return_value


def _get_constructor_literal_runtime_type(bounds: Sequence[Bound]) -> type | None:
    literal_types = {
        type(bound.value.val)
        for bound in bounds
        if isinstance(bound, LowerBound) and isinstance(bound.value, KnownValue)
    }
    if len(literal_types) != 1:
        return None
    runtime_type = next(iter(literal_types))
    if runtime_type in {bool, int, float, complex, str, bytes}:
        return runtime_type
    return None


def promote_constructor_type_arg(value: Value) -> Value:
    if isinstance(value, MultiValuedValue):
        return unite_values(
            *[promote_constructor_type_arg(subval) for subval in value.vals]
        )
    if isinstance(value, TypedValue) and not value.exact:
        if value.typ is float:
            return TypedValue(float) | TypedValue(int)
        if value.typ is complex:
            return TypedValue(complex) | TypedValue(float) | TypedValue(int)
    return value


def _widen_constructor_typevar_solution(
    value: Value, *, literal_runtime_type: type | None = None
) -> Value:
    if literal_runtime_type is not None:
        return promote_constructor_type_arg(TypedValue(literal_runtime_type))
    if isinstance(value, KnownValue):
        return promote_constructor_type_arg(TypedValue(type(value.val)))
    if isinstance(value, MultiValuedValue):
        return unite_values(
            *[_widen_constructor_typevar_solution(subval) for subval in value.vals]
        )
    if isinstance(value, TypedValue):
        value = value.with_exact(False)
    return promote_constructor_type_arg(value)


class MaximumPositionalArgs(IntegerOption):
    """If calls have more than this many positional arguments, attempt to
    turn them into keyword arguments."""

    default_value = 10
    name = "maximum_positional_args"


class InvalidSignature(Exception):
    """Raised when an invalid signature is encountered."""


@dataclass
class PossibleArg:
    # Label used for arguments that may not be present at runtiime.
    name: str | None


# Representation of a single argument to a call. Second member is
# None for positional args, str for keyword args,
# ARGS for *args, KWARGS for **kwargs, PossibleArg for args that may
# be missing, TypeVarValue for a ParamSpec.
Argument = tuple[
    Composite, None | str | PossibleArg | ARGS | KWARGS | ELLIPSIS | ParamSpecParam
]

# Arguments bound to a call
BoundArgs = dict[str, tuple[Position, Composite]]


@dataclass(kw_only=True)
class CheckCallContext:
    visitor: "pycroscope.name_check_visitor.NameCheckVisitor | None"
    can_assign_ctx: CanAssignContext
    node: ast.AST | None = None
    callee: Value | None = None
    use_partial_call: bool = False

    def on_error(
        self,
        message: str,
        /,
        *,
        code: Error = ErrorCode.incompatible_call,
        node: ast.AST | None = None,
        detail: str | None = None,
        replacement: Replacement | None = None,
    ) -> None:
        if node is None:
            node = self.node
        if node is None or self.visitor is None:
            return
        self.visitor.show_error(
            node, message, code, detail=detail, replacement=replacement
        )


@dataclass
class _CanAssignBasedContext(CheckCallContext):
    errors: list[str] = field(default_factory=list)

    def on_error(
        self,
        message: str,
        *,
        code: Error = ErrorCode.incompatible_call,
        node: ast.AST | None = None,
        detail: str | None = None,
        replacement: Replacement | None = None,
    ) -> None:
        self.errors.append(message)


class CallReturn(NamedTuple):
    """Return value of a preprocessed call.

    This returns data that is useful for overload resolution.

    """

    return_value: Value
    """The return value of the function."""
    sig: "Signature"
    """Signature that was used for this call."""
    is_error: bool = False
    """Whether there was an error in this call. Used only for overload resolutioon."""
    used_any_for_match: bool = False
    """Whether Any was used for this match. Used only for overload resolution."""
    remaining_arguments: ActualArguments | None = None
    """Arguments that still need to be processed. Used only for overload resolution."""


class ImplReturn(NamedTuple):
    """Return value of :term:`impl` functions.

    These functions return either a single :class:`pycroscope.value.Value`
    object, indicating what the function returns, or an instance of this class.

    """

    return_value: Value
    """The return value of the function."""
    constraint: AbstractConstraint = NULL_CONSTRAINT
    """A :class:`pycroscope.stacked_scopes.Constraint` indicating things that are true
    if the function returns a truthy value."""
    no_return_unless: AbstractConstraint = NULL_CONSTRAINT
    """A :class:`pycroscope.stacked_scopes.Constraint` indicating things that are true
    unless the function does not return."""

    @classmethod
    def unite_impl_rets(cls, rets: Sequence["ImplReturn"]) -> "ImplReturn":
        if not rets:
            return ImplReturn(NO_RETURN_VALUE)
        return ImplReturn(
            unite_values(*[r.return_value for r in rets]),
            OrConstraint.make([r.constraint for r in rets]),
            OrConstraint.make([r.no_return_unless for r in rets]),
        )

    @classmethod
    def intersect_impl_rets(
        cls, rets: Sequence["ImplReturn"], ctx: CanAssignContext
    ) -> "ImplReturn":
        if not rets:
            return ImplReturn(TypedValue(object))
        return ImplReturn(
            intersect_multi([r.return_value for r in rets], ctx),
            AndConstraint.make([r.constraint for r in rets]),
            AndConstraint.make([r.no_return_unless for r in rets]),
        )


@dataclass
class CallContext:
    """The context passed to an :term:`impl` function."""

    vars: dict[str, Value]
    """Dictionary of variable names passed to the function."""
    visitor: "pycroscope.name_check_visitor.NameCheckVisitor"
    """Using the visitor can allow various kinds of advanced logic
    in impl functions."""
    composites: dict[str, Composite]
    node: ast.AST | None
    """AST node corresponding to the function call. Useful for
    showing errors."""
    sig: "Signature"
    inferred_return_value: Value

    def ast_for_arg(self, arg: str) -> ast.AST | None:
        composite = self.composite_for_arg(arg)
        if composite is not None:
            return composite.node
        return None

    def varname_for_arg(self, arg: str) -> VarnameWithOrigin | None:
        """Return a :term:`varname` corresponding to the given function argument.

        This is useful for creating a :class:`pycroscope.stacked_scopes.Constraint`
        referencing the argument.

        """
        composite = self.composite_for_arg(arg)
        if composite is not None:
            return composite.varname
        return None

    def composite_for_arg(self, arg: str) -> Composite | None:
        composite = self.composites.get(arg)
        if isinstance(composite, Composite):
            return composite
        return None

    def show_error(
        self,
        message: str,
        error_code: Error = ErrorCode.incompatible_call,
        *,
        arg: str | None = None,
        node: ast.AST | None = None,
        detail: str | None = None,
    ) -> None:
        """Show an error.

        If the `arg` parameter is given, we attempt to find the
        AST for that argument to the function and point the error
        to it.

        """
        if node is None and arg is not None:
            node = self.ast_for_arg(arg)
        if node is None:
            node = self.node
        self.visitor.show_error(node, message, error_code=error_code, detail=detail)


Impl = Callable[[CallContext], Value | ImplReturn]


class ParameterKind(enum.Enum):
    """Kinds of parameters."""

    # Values must match inspect._ParameterKind
    POSITIONAL_ONLY = 0
    POSITIONAL_OR_KEYWORD = 1
    VAR_POSITIONAL = 2
    KEYWORD_ONLY = 3
    VAR_KEYWORD = 4
    PARAM_SPEC = 5
    ELLIPSIS = 6  # Callable[..., T]
    """Special kind for `Callable[..., T]`. Such callables are compatible
    with any other callable. There can only be one ELLIPSIS parameter
    and it must be the last one."""


KIND_TO_ALLOWED_PREVIOUS = {
    ParameterKind.POSITIONAL_ONLY: {ParameterKind.POSITIONAL_ONLY},
    ParameterKind.POSITIONAL_OR_KEYWORD: {
        ParameterKind.POSITIONAL_ONLY,
        ParameterKind.POSITIONAL_OR_KEYWORD,
    },
    ParameterKind.VAR_POSITIONAL: {
        ParameterKind.POSITIONAL_OR_KEYWORD,
        ParameterKind.POSITIONAL_ONLY,
    },
    ParameterKind.KEYWORD_ONLY: {
        ParameterKind.POSITIONAL_ONLY,
        ParameterKind.POSITIONAL_OR_KEYWORD,
        ParameterKind.VAR_POSITIONAL,
        ParameterKind.KEYWORD_ONLY,
    },
    ParameterKind.VAR_KEYWORD: {
        ParameterKind.POSITIONAL_ONLY,
        ParameterKind.POSITIONAL_OR_KEYWORD,
        ParameterKind.VAR_POSITIONAL,
        ParameterKind.KEYWORD_ONLY,
    },
    ParameterKind.PARAM_SPEC: {
        ParameterKind.POSITIONAL_ONLY,
        ParameterKind.POSITIONAL_OR_KEYWORD,
    },
    ParameterKind.ELLIPSIS: {ParameterKind.POSITIONAL_ONLY},
}
CAN_HAVE_DEFAULT = {
    ParameterKind.POSITIONAL_ONLY,
    ParameterKind.POSITIONAL_OR_KEYWORD,
    ParameterKind.KEYWORD_ONLY,
}


@dataclass(frozen=True)
class SigParameter:
    """Represents a single parameter to a callable."""

    name: str
    """Name of the parameter."""
    kind: ParameterKind = ParameterKind.POSITIONAL_OR_KEYWORD
    """How the parameter can be passed."""
    default: Value | None = None
    """The default for the parameter, or None if there is no default."""
    annotation: Value = AnyValue(AnySource.unannotated)
    """Type annotation for the parameter."""

    def substitute_typevars(self, typevars: TypeVarMap) -> "SigParameter":
        return SigParameter(
            name=self.name,
            kind=self.kind,
            default=self.default,
            annotation=self.annotation.substitute_typevars(typevars),
        )

    def get_annotation(self) -> Value:
        return self.annotation

    def is_unnamed(self) -> bool:
        return self.name.startswith("@")

    def __str__(self) -> str:
        # Adapted from Parameter.__str__
        kind = self.kind
        if self.is_unnamed():
            if self.default is None:
                formatted = str(self.annotation)
            else:
                formatted = f"{self.annotation} = {self.default}"
        else:
            formatted = self.name

            if self.annotation != UNANNOTATED:
                formatted = f"{formatted}: {self.annotation}"

            if self.default is not None:
                if self.annotation != UNANNOTATED:
                    formatted = f"{formatted} = {self.default}"
                else:
                    formatted = f"{formatted}={self.default}"

        if kind is ParameterKind.VAR_POSITIONAL:
            formatted = "*" + formatted
        elif kind is ParameterKind.VAR_KEYWORD or kind is ParameterKind.PARAM_SPEC:
            formatted = "**" + formatted

        return formatted


def _paramspec_anysig_tail_parameters(
    prefix_len: int,
) -> list[tuple[str, SigParameter]]:
    marker = AnyValue(AnySource.ellipsis_callable)
    var_args_name = f"@{prefix_len}"
    var_kwargs_name = f"@{prefix_len + 1}"
    return [
        (
            var_args_name,
            SigParameter(
                var_args_name,
                kind=ParameterKind.VAR_POSITIONAL,
                annotation=GenericValue(tuple, [marker]),
            ),
        ),
        (
            var_kwargs_name,
            SigParameter(
                var_kwargs_name,
                kind=ParameterKind.VAR_KEYWORD,
                annotation=GenericValue(dict, [TypedValue(str), marker]),
            ),
        ),
    ]


def _is_any_var_positional_annotation_for_tail_marking(annotation: Value) -> bool:
    return isinstance(annotation, AnyValue) or (
        isinstance(annotation, GenericValue)
        and annotation.typ is tuple
        and len(annotation.args) == 1
        and isinstance(annotation.args[0], AnyValue)
    )


def _is_any_var_keyword_annotation_for_tail_marking(annotation: Value) -> bool:
    return isinstance(annotation, AnyValue) or (
        isinstance(annotation, GenericValue)
        and annotation.typ is dict
        and len(annotation.args) == 2
        and annotation.args[0] == TypedValue(str)
        and isinstance(annotation.args[1], AnyValue)
    )


def _mark_ellipsis_style_any_tail_parameters(
    params: Sequence[SigParameter],
) -> list[SigParameter]:
    marked = list(params)
    var_pos_index: int | None = None
    var_kw_index: int | None = None
    for i, param in enumerate(marked):
        if param.kind is ParameterKind.VAR_POSITIONAL:
            var_pos_index = i
        elif param.kind is ParameterKind.VAR_KEYWORD:
            var_kw_index = i
    if var_pos_index is None or var_kw_index is None:
        return marked

    var_pos = marked[var_pos_index]
    var_kw = marked[var_kw_index]
    if not (
        _is_any_var_positional_annotation_for_tail_marking(var_pos.get_annotation())
        and _is_any_var_keyword_annotation_for_tail_marking(var_kw.get_annotation())
    ):
        return marked

    marker = AnyValue(AnySource.ellipsis_callable)
    marked[var_pos_index] = replace(var_pos, annotation=GenericValue(tuple, [marker]))
    marked[var_kw_index] = replace(
        var_kw, annotation=GenericValue(dict, [TypedValue(str), marker])
    )
    return marked


def _has_decomposable_argument(args: Sequence[Argument]) -> bool:
    for composite, _ in args:
        value = unannotate(composite.value)
        if isinstance(value, MultiValuedValue):
            return True
        if value.decompose() is not None:
            return True
    return False


def _typed_dict_as_mapping_receiver(value: TypedDictValue) -> DictIncompleteValue:
    kv_pairs = [
        KVPair(KnownValue(key), entry.typ, is_required=entry.required)
        for key, entry in value.items.items()
        if not (not entry.required and entry.typ is NO_RETURN_VALUE)
    ]
    if value.extra_keys is not None and value.extra_keys is not NO_RETURN_VALUE:
        kv_pairs.append(
            KVPair(TypedValue(str), value.extra_keys, is_many=True, is_required=False)
        )
    return DictIncompleteValue(dict, kv_pairs)


@dataclass(frozen=True)
class Signature:
    """Represents the signature of a Python callable.

    This is used to type check function calls and it powers the
    :class:`pycroscope.value.CallableValue` class.

    """

    _return_key: ClassVar[str] = "%return"

    parameters: dict[str, SigParameter]
    """An ordered mapping of the signature's parameters."""
    return_value: Value
    """What the callable returns."""
    impl: Impl | None = field(default=None, compare=False)
    """:term:`impl` function for this signature."""
    callable: object | None = field(default=None, compare=False)
    """The callable that this signature represents."""
    is_asynq: bool = False
    """Whether this signature represents an asynq function."""
    has_return_annotation: bool = True
    allow_call: bool = False
    """Whether type checking can call the actual function to retrieve a precise return value."""
    allow_partial_call: bool = False
    """Whether the type checker should create a PartialCallValue if not all arguments are
    fully known."""
    evaluator: Evaluator | None = None
    """Type evaluator for this function."""
    deprecated: str | None = None
    """Deprecation message for this callable."""
    bound_receiver_param_name: str | None = field(default=None, repr=False)
    bound_receiver_composite: Composite | None = field(default=None, repr=False)
    typevars_of_params: dict[str, list[TypeParam]] = field(
        init=False, default_factory=dict, repr=False, compare=False, hash=False
    )
    all_typevars: set[TypeParam] = field(
        init=False, default_factory=set, repr=False, compare=False, hash=False
    )
    inferable_typevars: set[TypeParam] = field(
        default_factory=set, repr=False, compare=False, hash=False
    )
    use_default_inferable_typevars: bool = field(
        default=True, repr=False, compare=False, hash=False
    )
    self_param: TypeVarParam | None = field(
        default=None, repr=False, compare=False, hash=False
    )

    def __post_init__(self) -> None:
        for param_name, param in self.parameters.items():
            typevars = list(iter_type_params_in_value(param.annotation))
            if typevars:
                self.typevars_of_params[param_name] = typevars
        return_typevars = list(iter_type_params_in_value(self.return_value))
        if return_typevars:
            self.typevars_of_params[self._return_key] = return_typevars
        self.all_typevars.update(
            {
                typevar
                for tv_list in self.typevars_of_params.values()
                for typevar in tv_list
            }
        )
        if self.use_default_inferable_typevars:
            self.inferable_typevars.update(self.all_typevars)
        self.validate()

    def __hash__(self) -> int:
        return hash(
            (
                tuple(self.parameters.items()),
                self.return_value,
                self.impl,
                self.callable,
                self.is_asynq,
                self.has_return_annotation,
                self.allow_call,
                self.allow_partial_call,
                self.evaluator,
            )
        )

    def validate(self) -> None:
        seen_kinds = set()
        seen_with_default = set()
        for name, param in self.parameters.items():
            if name != param.name:
                raise InvalidSignature(f"names {name} and {param.name} do not match")
            disallowed_previous = seen_kinds - KIND_TO_ALLOWED_PREVIOUS[param.kind]
            if disallowed_previous:
                disallowed_text = ", ".join(kind.name for kind in disallowed_previous)
                raise InvalidSignature(
                    f"param {param} of kind {param.kind.name} may not follow param of"
                    f" kind {disallowed_text} {self.parameters}"
                )
            if param.default is not None and param.kind not in CAN_HAVE_DEFAULT:
                raise InvalidSignature(
                    f"param {param} of kind {param.kind.name} may not have a default"
                )
            if param.default is None:
                if param.kind is ParameterKind.POSITIONAL_ONLY:
                    if ParameterKind.POSITIONAL_ONLY in seen_with_default:
                        raise InvalidSignature(
                            f"param {param} has no default but follows a param with a"
                            " default"
                        )
                elif param.kind is ParameterKind.POSITIONAL_OR_KEYWORD:
                    if seen_with_default & {
                        ParameterKind.POSITIONAL_ONLY,
                        ParameterKind.POSITIONAL_OR_KEYWORD,
                    }:
                        raise InvalidSignature(
                            f"param {param} has no default but follows a param with a"
                            " default"
                        )

            seen_kinds.add(param.kind)
            if param.default is not None:
                seen_with_default.add(param.kind)

    def _get_constrained_typevars(self) -> dict[TypeVarParam, tuple[Value, ...]] | None:
        constrained_typevars: dict[TypeVarParam, tuple[Value, ...]] = {}
        for param_name in self.typevars_of_params:
            if param_name == self._return_key:
                continue
            for subval in self.parameters[param_name].annotation.walk_values():
                if (
                    not isinstance(subval, TypeVarValue)
                    or not subval.typevar_param.constraints
                ):
                    continue
                constraints = tuple(subval.typevar_param.constraints)
                existing = constrained_typevars.get(subval.typevar_param)
                if existing is not None and existing != constraints:
                    return None
                constrained_typevars[subval.typevar_param] = constraints
        return constrained_typevars

    def _specialize_constrained_typevars(self) -> "OverloadedSignature | None":
        constrained_typevars = self._get_constrained_typevars()
        if constrained_typevars is None or not constrained_typevars:
            return None

        typevars = list(constrained_typevars)
        specialized: list[Signature] = []
        for constraint_values in itertools.product(
            *(constrained_typevars[typevar] for typevar in typevars)
        ):
            typevar_map = typevar_map_from_varlike_pairs(
                zip(typevars, constraint_values)
            )
            signature = self.substitute_typevars(typevar_map)
            if not any(existing == signature for existing in specialized):
                specialized.append(signature)

        if len(specialized) <= 1:
            return None
        return OverloadedSignature(specialized)

    def _should_specialize_constrained_typevars_for_args(
        self, args: Sequence[Argument], ctx: CheckCallContext
    ) -> bool:
        constrained_typevars = self._get_constrained_typevars()
        if constrained_typevars is None or not constrained_typevars:
            return False

        actual_args = preprocess_args(args, ctx)
        if actual_args is None:
            return False
        bound_args = self.bind_arguments(actual_args, ctx)
        if bound_args is None:
            return False

        solutions_by_tv: dict[TypeVarParam, list[Value]] = {
            tv: [] for tv in constrained_typevars
        }
        for param_name, (_, composite) in bound_args.items():
            annotation = self.parameters[param_name].annotation
            if not any(
                isinstance(subval, TypeVarValue)
                and subval.typevar_param in constrained_typevars
                for subval in annotation.walk_values()
            ):
                continue
            value = unannotate(composite.value)
            members = list(flatten_values(value, unwrap_annotated=True))
            if len(members) <= 1:
                continue
            for member in members:
                tv_map = get_tv_map(annotation, member, ctx.can_assign_ctx)
                if isinstance(tv_map, CanAssignError):
                    return False
                for tv, constraints in constrained_typevars.items():
                    solution = tv_map.get_value(tv)
                    if solution is None:
                        continue
                    if all(solution != constraint for constraint in constraints):
                        return False
                    existing = solutions_by_tv[tv]
                    if not any(prior == solution for prior in existing):
                        existing.append(solution)

        return any(len(solutions) > 1 for solutions in solutions_by_tv.values())

    def _check_param_type_compatibility(
        self,
        param: SigParameter,
        composite: Composite,
        ctx: CheckCallContext,
        typevar_map: TypeVarMap | None = None,
        is_overload: bool = False,
    ) -> tuple[BoundsMap | None, bool, Value | None]:
        """Check type compatibility for a single parameter.

        Returns a three-tuple:
        - A BoundsMap if the assignment succeeded, or None if there was an error.
        - A bool indicating whether Any was used to succeed in the assignment.
        - A Value or None, used for union decomposition with overloads.

        """
        if param.annotation != UNANNOTATED:
            if typevar_map:
                param_typ = param.annotation.substitute_typevars(typevar_map)
            else:
                param_typ = param.annotation

            if isinstance(composite.value, InputSigValue):
                assert isinstance(param_typ, InputSigValue)
                right = composite.value.input_sig
                left = param_typ.input_sig
                result1 = input_sigs_have_relation(
                    left, right, Relation.SUBTYPE, ctx.can_assign_ctx
                )
                if isinstance(result1, CanAssignError):
                    result2 = input_sigs_have_relation(
                        left, right, Relation.ASSIGNABLE, ctx.can_assign_ctx
                    )
                    bounds_map = result2
                    used_any = True
                else:
                    bounds_map = result1
                    used_any = False
            else:
                value_to_check = composite.value
                first_parameter = next(iter(self.parameters.values()), None)
                is_receiver_parameter = (
                    first_parameter is not None
                    and first_parameter.name == param.name
                    and param.kind
                    in (
                        ParameterKind.POSITIONAL_ONLY,
                        ParameterKind.POSITIONAL_OR_KEYWORD,
                    )
                    and self._is_method_like_typeguard_callable()
                )
                if (
                    is_receiver_parameter
                    and isinstance(param_typ, GenericValue)
                    and param_typ.typ
                    in {dict, collections.abc.Mapping, collections.abc.MutableMapping}
                    and isinstance(
                        receiver_value := replace_fallback(composite.value),
                        TypedDictValue,
                    )
                ):
                    # TypedDict instances support dict methods at runtime; when checking a
                    # bound receiver argument, keep that behavior instead of applying
                    # TypedDict-vs-dict assignment restrictions intended for user-facing
                    # assignment/compatibility checks.
                    value_to_check = _typed_dict_as_mapping_receiver(receiver_value)
                tv_tuple_map = _try_match_typevartuple_var_positional(
                    param, param_typ, value_to_check, ctx.can_assign_ctx
                )
                if tv_tuple_map is None:
                    bounds_map, used_any = can_assign_and_used_any(
                        param_typ, value_to_check, ctx.can_assign_ctx
                    )
                else:
                    bounds_map = tv_tuple_map
                    used_any = False
            if composite.value is param.default:
                used_any = False
            if isinstance(bounds_map, CanAssignError):
                if composite.value is param.default:
                    bounds_map = {}
                else:
                    if is_overload:
                        triple = decompose_union(
                            param_typ, composite.value, ctx.can_assign_ctx
                        )
                        if triple is not None:
                            return triple
                    ctx.on_error(
                        f"Incompatible argument type for {param.name}: expected"
                        f" {param_typ} but got {composite.value}",
                        code=bounds_map.get_error_code()
                        or ErrorCode.incompatible_argument,
                        node=composite.node if composite.node is not None else None,
                        detail=str(bounds_map),
                    )
                    return None, False, None
            return bounds_map, used_any, None
        return {}, False, None

    def _get_positional_parameter(self, index: int) -> SigParameter | None:
        for i, param in enumerate(self.parameters.values()):
            if param.kind in (
                ParameterKind.VAR_KEYWORD,
                ParameterKind.VAR_POSITIONAL,
                ParameterKind.KEYWORD_ONLY,
            ):
                return None
            if i == index:
                return param
        return None

    def _apply_annotated_constraints(
        self,
        raw_return: Value | ImplReturn,
        composites: dict[str, Composite],
        ctx: CheckCallContext,
    ) -> Value:
        if isinstance(raw_return, Value):
            ret = ImplReturn(raw_return)
        else:
            ret = raw_return
        constraints = []
        if ret.constraint is not NULL_CONSTRAINT:
            constraints.append(ret.constraint)
        return_value = ret.return_value
        no_return_unless = ret.no_return_unless
        if isinstance(return_value, AnnotatedValue):
            return_value, ptg = unannotate_value(
                return_value, ParameterTypeGuardExtension
            )
            for guard in ptg:
                if guard.varname in composites:
                    composite = composites[guard.varname]
                    if composite.varname is not None:
                        constraint = Constraint(
                            composite.varname,
                            ConstraintType.is_value_object,
                            True,
                            guard.guarded_type,
                        )
                        constraints.append(constraint)

            return_value, tg = unannotate_value(return_value, TypeGuardExtension)
            for guard in tg:
                varname = self._get_typeguard_varname(composites)
                if varname is not None:
                    constraint = Constraint(
                        varname,
                        ConstraintType.is_value_object,
                        True,
                        guard.guarded_type,
                    )
                    constraints.append(constraint)

            return_value, ti = unannotate_value(return_value, TypeIsExtension)
            for guard in ti:
                varname = self._get_typeguard_varname(composites)
                if varname is not None and ctx.visitor is not None:
                    constraint = Constraint(
                        varname,
                        ConstraintType.precise_intersect_with,
                        True,
                        guard.guarded_type,
                    )
                    constraints.append(constraint)

            return_value, ape = unannotate_value(return_value, AddPredicateExtension)
            for guard in ape:
                if guard.varname in composites:
                    composite = composites[guard.varname]
                    if composite.varname is not None:
                        constraint = Constraint(
                            composite.varname,
                            ConstraintType.intersect_with,
                            True,
                            PredicateValue(guard.predicate),
                        )
                        constraints.append(constraint)

            return_value, nrg = unannotate_value(return_value, NoReturnGuardExtension)
            extra_nru = []
            for guard in nrg:
                if guard.varname in composites:
                    composite = composites[guard.varname]
                    if composite.varname is not None:
                        constraint = Constraint(
                            composite.varname,
                            ConstraintType.is_value_object,
                            True,
                            guard.guarded_type,
                        )
                        extra_nru.append(constraint)
            if extra_nru:
                no_return_unless = AndConstraint.make([no_return_unless, *extra_nru])

        constraint = AndConstraint.make(constraints)
        extensions = []
        if constraint is not NULL_CONSTRAINT:
            extensions.append(ConstraintExtension(constraint))
        if no_return_unless is not NULL_CONSTRAINT:
            extensions.append(NoReturnConstraintExtension(no_return_unless))
        return annotate_value(return_value, extensions)

    def _get_typeguard_varname(
        self, composites: dict[str, Composite]
    ) -> VarnameWithOrigin | None:
        # This might miss some cases where we should use the second argument instead. We'll
        # have to come up with additional heuristics if that comes up.
        if self.bound_receiver_param_name is not None:
            index = 0
        elif self._is_method_like_typeguard_callable():
            index = 1
        else:
            index = 0
        param = self._get_positional_parameter(index)
        if param is not None:
            composite = composites[param.name]
            if composite.varname is not None:
                return composite.varname
        return None

    def _is_method_like_typeguard_callable(self) -> bool:
        if isinstance(
            self.callable, (MethodType, MethodDescriptorType, WrapperDescriptorType)
        ):
            return True
        if not isinstance(self.callable, FunctionType):
            return False
        if self.callable.__name__ == self.callable.__qualname__:
            return False
        if "<locals>" in self.callable.__qualname__:
            return False
        return not _is_staticmethod_callable(self.callable)

    def bind_arguments(
        self, actual_args: ActualArguments, ctx: CheckCallContext
    ) -> BoundArgs | None:
        """Attempt to bind the parameters in the signature to the arguments actually passed in.

        Nomenclature:
        - parameters: the formal parameters of the callable
        - arguments: the arguments passed in in this call
        - bound arguments: the mapping of parameter names to values produced by this call

        """
        positional_index = 0
        keywords_consumed: set[str] = set()
        bound_args: BoundArgs = {}
        star_args_consumed = False
        star_kwargs_consumed = False
        accepts_extra_keywords = False
        param_spec_consumed = False
        has_paramspec_parameter = (
            self.get_param_of_kind(ParameterKind.PARAM_SPEC) is not None
        )

        for parameter_index, param in enumerate(self.parameters.values()):
            if param.kind is ParameterKind.POSITIONAL_ONLY:
                if positional_index < len(actual_args.positionals):
                    definitely_provided, composite = actual_args.positionals[
                        positional_index
                    ]
                    if (
                        not definitely_provided
                        and param.default is None
                        and not actual_args.ellipsis
                    ):
                        self.show_call_error(
                            f"Parameter '{param.name}' may not be provided by this"
                            " call",
                            ctx,
                        )
                        return None
                    bound_args[param.name] = (positional_index, composite)
                    positional_index += 1
                elif actual_args.star_args is not None:
                    if param.default is None:
                        position = ARGS  # either that or the call fails
                    else:
                        position = UNKNOWN  # default or args
                    bound_args[param.name] = position, Composite(actual_args.star_args)
                    star_args_consumed = True
                elif param.default is not None:
                    bound_args[param.name] = DEFAULT, Composite(param.default)
                elif actual_args.ellipsis:
                    bound_args[param.name] = UNKNOWN, ELLIPSIS_COMPOSITE
                else:
                    if param.is_unnamed():
                        message = (
                            "Missing required positional argument at position"
                            f" {parameter_index}"
                        )
                    else:
                        message = f"Missing required positional argument '{param.name}'"
                    self.show_call_error(message, ctx)
                    return None
            elif param.kind is ParameterKind.POSITIONAL_OR_KEYWORD:
                if positional_index < len(actual_args.positionals):
                    definitely_provided, composite = actual_args.positionals[
                        positional_index
                    ]
                    if (
                        not definitely_provided
                        and param.default is None
                        and not actual_args.ellipsis
                    ):
                        self.show_call_error(
                            f"Parameter '{param.name}' may not be provided by this"
                            " call",
                            ctx,
                        )
                        return None
                    bound_args[param.name] = (positional_index, composite)
                    positional_index += 1
                    if param.name in actual_args.keywords:
                        self.show_call_error(
                            f"Parameter '{param.name}' provided as both a"
                            " positional and a keyword argument",
                            ctx,
                        )
                        return None
                elif actual_args.star_args is not None:
                    if param.name in actual_args.keywords:
                        self.show_call_error(
                            f"Parameter '{param.name}' may be filled from both"
                            " *args and a keyword argument",
                            ctx,
                        )
                        return None
                    star_args_consumed = True
                    if param.default is None:
                        position = ARGS
                    else:
                        position = UNKNOWN
                    # It may also come from **kwargs
                    star_kwargs = actual_args.get_star_kwargs(param.name)
                    if star_kwargs is not None:
                        value = unite_values(actual_args.star_args, star_kwargs)
                        star_kwargs_consumed |= actual_args.star_kwargs is not None
                        position = UNKNOWN  # could be either args or kwargs
                    else:
                        value = actual_args.star_args
                    bound_args[param.name] = position, Composite(value)
                elif param.name in actual_args.keywords:
                    if actual_args.param_spec is not None and has_paramspec_parameter:
                        self.show_call_error(
                            f"Parameter '{param.name}' may be filled from both"
                            " ParamSpec and a keyword argument",
                            ctx,
                        )
                        return None
                    definitely_provided, composite = actual_args.keywords[param.name]
                    if (
                        not definitely_provided
                        and param.default is None
                        and not actual_args.ellipsis
                    ):
                        self.show_call_error(
                            f"Parameter '{param.name}' may not be provided by this"
                            " call",
                            ctx,
                        )
                        return None
                    if not definitely_provided and actual_args.typed_dict_extra_items:
                        star_kwargs = actual_args.get_star_kwargs(param.name)
                        if star_kwargs is not None:
                            composite = Composite(
                                unite_values(composite.value, star_kwargs),
                                node=composite.node,
                            )
                    bound_args[param.name] = param.name, composite
                    keywords_consumed.add(param.name)
                elif (
                    star_kwargs := actual_args.get_star_kwargs(
                        param.name, allow_typed_dict_only=param.default is not None
                    )
                ) is not None:
                    position = KWARGS if param.default is None else UNKNOWN
                    bound_args[param.name] = position, Composite(star_kwargs)
                    star_kwargs_consumed |= actual_args.star_kwargs is not None
                elif param.default is not None:
                    bound_args[param.name] = DEFAULT, Composite(param.default)
                elif actual_args.ellipsis:
                    bound_args[param.name] = DEFAULT, ELLIPSIS_COMPOSITE
                else:
                    self.show_call_error(
                        f"Missing required argument '{param.name}'", ctx
                    )
                    return None
            elif param.kind is ParameterKind.KEYWORD_ONLY:
                if param.name in actual_args.keywords:
                    if actual_args.param_spec is not None and has_paramspec_parameter:
                        self.show_call_error(
                            f"Parameter '{param.name}' may be filled from both"
                            " ParamSpec and a keyword argument",
                            ctx,
                        )
                        return None
                    definitely_provided, composite = actual_args.keywords[param.name]
                    if (
                        not definitely_provided
                        and param.default is None
                        and not actual_args.ellipsis
                    ):
                        self.show_call_error(
                            f"Parameter '{param.name}' may not be provided by this"
                            " call",
                            ctx,
                        )
                        return None
                    if not definitely_provided and actual_args.typed_dict_extra_items:
                        star_kwargs = actual_args.get_star_kwargs(param.name)
                        if star_kwargs is not None:
                            composite = Composite(
                                unite_values(composite.value, star_kwargs),
                                node=composite.node,
                            )
                    bound_args[param.name] = param.name, composite
                    keywords_consumed.add(param.name)
                elif (
                    star_kwargs := actual_args.get_star_kwargs(
                        param.name, allow_typed_dict_only=param.default is not None
                    )
                ) is not None:
                    position = KWARGS if param.default is None else UNKNOWN
                    bound_args[param.name] = position, Composite(star_kwargs)
                    star_kwargs_consumed |= actual_args.star_kwargs is not None
                    keywords_consumed.add(param.name)
                elif param.default is not None:
                    bound_args[param.name] = DEFAULT, Composite(param.default)
                elif actual_args.ellipsis:
                    bound_args[param.name] = DEFAULT, ELLIPSIS_COMPOSITE
                else:
                    self.show_call_error(
                        f"Missing required argument '{param.name}'", ctx
                    )
                    return None
            elif param.kind is ParameterKind.VAR_POSITIONAL:
                star_args_consumed = True
                positionals = []
                while positional_index < len(actual_args.positionals):
                    positionals.append(
                        actual_args.positionals[positional_index][1].value
                    )
                    positional_index += 1
                position = ARGS
                if actual_args.ellipsis:
                    star_args_value = GenericValue(
                        tuple, [AnyValue(AnySource.ellipsis_callable)]
                    )
                elif actual_args.star_args is not None:
                    star_args_value = SequenceValue(
                        tuple,
                        [
                            *[(False, pos) for pos in positionals],
                            (True, actual_args.star_args),
                        ],
                    )
                else:
                    star_args_value = SequenceValue(
                        tuple, [(False, pos) for pos in positionals]
                    )
                    if not positionals:
                        # no *args were actually provided
                        position = DEFAULT
                bound_args[param.name] = position, Composite(star_args_value)
            elif param.kind is ParameterKind.VAR_KEYWORD:
                accepts_extra_keywords = True
                star_kwargs_consumed = True
                kv_pairs = []
                for key, (
                    definitely_provided,
                    composite,
                ) in actual_args.keywords.items():
                    if key in keywords_consumed:
                        continue
                    kv_pairs.append(
                        KVPair(
                            KnownValue(key),
                            composite.value,
                            is_required=definitely_provided,
                        )
                    )
                position = KWARGS
                if actual_args.ellipsis:
                    star_kwargs_value = GenericValue(
                        dict, [TypedValue(str), AnyValue(AnySource.ellipsis_callable)]
                    )
                elif (star_kwargs := actual_args.get_star_kwargs()) is not None:
                    kv_pairs.append(
                        KVPair(
                            TypedValue(str),
                            star_kwargs,
                            is_many=True,
                            is_required=actual_args.kwargs_required,
                        )
                    )
                    star_kwargs_value = DictIncompleteValue(dict, kv_pairs)
                else:
                    if not kv_pairs:
                        star_kwargs_value = DictIncompleteValue(dict, [])
                        position = DEFAULT
                    else:
                        star_kwargs_value = DictIncompleteValue(dict, kv_pairs)
                bound_args[param.name] = position, Composite(star_kwargs_value)
            elif param.kind is ParameterKind.ELLIPSIS:
                accepts_extra_keywords = True
                # just take it all
                star_args_consumed = True
                star_kwargs_consumed = True
                param_spec_consumed = True
                val = AnyValue(AnySource.ellipsis_callable)
                bound_args[param.name] = UNKNOWN, Composite(val)
            elif param.kind is ParameterKind.PARAM_SPEC:
                accepts_extra_keywords = True
                if actual_args.param_spec is not None:
                    bound_args[param.name] = KWARGS, Composite(
                        InputSigValue(actual_args.param_spec)
                    )
                    param_spec_consumed = True
                elif (
                    actual_args.star_args is not None
                    and actual_args.star_kwargs is not None
                    and not star_args_consumed
                    and not star_kwargs_consumed
                    and isinstance(actual_args.star_args, ParamSpecArgsValue)
                    and isinstance(actual_args.star_kwargs, ParamSpecKwargsValue)
                    and actual_args.star_args.param_spec
                    is actual_args.star_kwargs.param_spec
                ):
                    star_kwargs_consumed = True
                    star_args_consumed = True
                    sig = ParamSpecParam(actual_args.star_kwargs.param_spec, owner=None)
                    composite = Composite(InputSigValue(sig))
                    bound_args[param.name] = KWARGS, composite
                else:
                    new_actuals = ActualArguments(
                        positionals=actual_args.positionals[positional_index:],
                        star_args=(
                            actual_args.star_args if not star_args_consumed else None
                        ),
                        keywords={
                            key: value
                            for key, value in actual_args.keywords.items()
                            if key not in keywords_consumed
                        },
                        star_kwargs=(
                            actual_args.star_kwargs
                            if not star_kwargs_consumed
                            else None
                        ),
                        kwargs_required=actual_args.kwargs_required,
                        typed_dict_extra_items=actual_args.typed_dict_extra_items,
                        explicit_keywords=actual_args.explicit_keywords
                        - keywords_consumed,
                    )
                    star_args_consumed = True
                    star_kwargs_consumed = True
                    val = InputSigValue(new_actuals)
                    bound_args[param.name] = UNKNOWN, Composite(val)
            else:
                assert False, f"unhandled param {param.kind}"

        if not star_args_consumed and positional_index != len(actual_args.positionals):
            self.show_call_error(
                f"Takes {positional_index} positional arguments but"
                f" {len(actual_args.positionals)} were given",
                ctx,
            )
            return None
        if not star_kwargs_consumed:
            extra_kwargs = [
                key for key in actual_args.keywords if key not in keywords_consumed
            ]
            if extra_kwargs:
                extra_kwargs_str = ", ".join(map(repr, extra_kwargs))
                if len(extra_kwargs) == 1:
                    message = f"Got an unexpected keyword argument {extra_kwargs_str}"
                else:
                    message = f"Got unexpected keyword arguments {extra_kwargs_str}"
                self.show_call_error(message, ctx)
                return None
        if not star_args_consumed and actual_args.star_args:
            self.show_call_error("*args provided but not used", ctx)
            return None
        if (
            not star_kwargs_consumed
            and actual_args.star_kwargs
            and actual_args.kwargs_required
        ):
            self.show_call_error("**kwargs provided but not used", ctx)
            return None
        if not accepts_extra_keywords and actual_args.typed_dict_extra_items:
            self.show_call_error(
                "Cannot unpack a TypedDict with extra items into a callable "
                "that does not accept arbitrary keyword arguments",
                ctx,
            )
            return None
        if not param_spec_consumed and actual_args.param_spec is not None:
            self.show_call_error("ParamSpec provided but not used", ctx)
        return bound_args

    def show_call_error(
        self,
        message: str,
        ctx: CheckCallContext,
        *,
        node: ast.AST | None = None,
        detail: str | None = None,
    ) -> None:
        if self.callable is not None:
            message = f"In call to {stringify_object(self.callable)}: {message}"
        ctx.on_error(message, node=node, detail=detail)

    def get_default_return(self, source: AnySource = AnySource.error) -> CallReturn:
        return_value = self.return_value
        if self._return_key in self.typevars_of_params:
            typevar_values = typevar_map_from_varlike_pairs(
                (tv, AnyValue(source)) for tv in self.all_typevars
            )
            return_value = return_value.substitute_typevars(typevar_values)
        return CallReturn(return_value, is_error=True, sig=self)

    def check_call(self, args: Iterable[Argument], ctx: CheckCallContext) -> Value:
        """Type check a call to this Signature with the given arguments.

        This may call the :term:`impl` function or the underlying callable,
        but normally just uses :meth:`inspect.Signature.bind`.

        """
        args = list(args)
        if _has_decomposable_argument(
            args
        ) and self._should_specialize_constrained_typevars_for_args(args, ctx):
            specialized = self._specialize_constrained_typevars()
            if specialized is not None:
                return specialized.check_call(args, ctx)
        preprocessed = preprocess_args(args, ctx)
        if preprocessed is None:
            return self.get_default_return().return_value
        return self.check_call_preprocessed(
            preprocessed, ctx, original_args=args
        ).return_value

    def maybe_show_too_many_pos_args_error(
        self, *, args: Sequence[Argument], bound_args: BoundArgs, ctx: CheckCallContext
    ) -> None:
        """Show an error if the call to this Signature has too many positional arguments."""
        if ctx.visitor is None or not isinstance(ctx.node, ast.Call):
            return
        if len(ctx.node.args) < ctx.visitor.options.get_value_for(
            MaximumPositionalArgs
        ):
            return
        composite_to_name = {}
        for name, (kind, composite) in bound_args.items():
            if isinstance(kind, int):
                composite_to_name[composite] = name
        node_to_composite = {}
        for unbound_arg, kind in args:
            if kind is None and unbound_arg.node is not None:
                node_to_composite[unbound_arg.node] = unbound_arg

        new_args = []
        new_keywords = []
        for arg in ctx.node.args:
            if arg not in node_to_composite:
                return
            composite = node_to_composite[arg]
            if composite not in composite_to_name:
                return
            name = composite_to_name[composite]
            new_keywords.append(ast.keyword(arg=name, value=arg))
        new_keywords += ctx.node.keywords
        new_node = ast.Call(func=ctx.node.func, args=new_args, keywords=new_keywords)
        ctx.on_error(
            f"Too many positional arguments for {stringify_object(self.callable)}",
            code=ErrorCode.too_many_positional_args,
            replacement=ctx.visitor.replace_node(ctx.node, new_node),
        )

    def check_call_preprocessed(
        self,
        preprocessed: ActualArguments,
        ctx: CheckCallContext,
        *,
        is_overload: bool = False,
        original_args: Sequence[Argument] | None = None,
    ) -> CallReturn:
        expanded = self._expand_typed_dict_kwargs()
        if expanded is not self:
            kwargs_param = self.get_param_of_kind(ParameterKind.VAR_KEYWORD)
            assert kwargs_param is not None
            annotation = kwargs_param.get_annotation()
            # Keep the typo diagnostic for keywords written explicitly at
            # the call site, not for keywords supplied through unpacking.
            if isinstance(annotation, TypedDictValue) and annotation.extra_keys is None:
                for name in sorted(preprocessed.explicit_keywords):
                    param = expanded.parameters.get(name)
                    if param is None or param.kind not in (
                        ParameterKind.POSITIONAL_OR_KEYWORD,
                        ParameterKind.KEYWORD_ONLY,
                    ):
                        self.show_call_error(
                            f"Got an unexpected keyword argument {name!r}", ctx
                        )
                        return self.get_default_return()
            return expanded.check_call_preprocessed(
                preprocessed, ctx, is_overload=is_overload, original_args=original_args
            )
        bound_args = self.bind_arguments(preprocessed, ctx)
        if bound_args is None:
            return self.get_default_return()
        if original_args is not None and isinstance(ctx.node, ast.Call):
            self.maybe_show_too_many_pos_args_error(
                args=original_args, bound_args=bound_args, ctx=ctx
            )
        return self.check_call_with_bound_args(
            preprocessed, bound_args, ctx, is_overload=is_overload
        )

    def check_call_with_bound_args(
        self,
        preprocessed: ActualArguments,
        bound_args: BoundArgs,
        ctx: CheckCallContext,
        *,
        is_overload: bool = False,
    ) -> CallReturn:
        variables = {key: composite.value for key, (_, composite) in bound_args.items()}
        composites = {param: composite for param, (_, composite) in bound_args.items()}
        if (
            self.bound_receiver_param_name is not None
            and self.bound_receiver_composite is not None
            and self.bound_receiver_param_name not in variables
        ):
            variables[self.bound_receiver_param_name] = (
                self.bound_receiver_composite.value
            )
            composites[self.bound_receiver_param_name] = self.bound_receiver_composite

        if self.callable is not None and ctx.visitor is not None:
            call_args = {
                key: pycroscope.suggested_type.CallArg(composite.value, position)
                for key, (position, composite) in bound_args.items()
            }
            if (
                self.bound_receiver_param_name is not None
                and self.bound_receiver_composite is not None
                and self.bound_receiver_param_name not in call_args
            ):
                call_args[self.bound_receiver_param_name] = (
                    pycroscope.suggested_type.CallArg(
                        self.bound_receiver_composite.value,
                        pycroscope.suggested_type.BOUND_RECEIVER,
                    )
                )
            ctx.visitor.record_call(self.callable, call_args)

        return_value = self.return_value
        typevar_values = TypeVarMap()
        if self.inferable_typevars:
            inference_signature = self.freshen_typevars_for_inference()
            bounds_maps = []
            for param_name in inference_signature.typevars_of_params:
                if param_name == self._return_key:
                    continue
                param = inference_signature.parameters[param_name]
                argument = bound_args[param_name][1]
                if self.self_param is not None and param_name == next(
                    iter(self.parameters)
                ):
                    argument = argument._replace(
                        value=self._receiver_for_inference(
                            param.annotation, argument.value
                        )
                    )
                bounds_map, _, _ = self._check_param_type_compatibility(
                    param, argument, ctx
                )
                if bounds_map is None:
                    return self.get_default_return()
                else:
                    bounds_maps.append(bounds_map)
            resolved_bounds_map = unify_bounds_maps(bounds_maps)
            typevar_values, errors = resolve_bounds_map(
                resolved_bounds_map,
                ctx.can_assign_ctx,
                all_typevars=inference_signature.inferable_typevars,
            )
            for param_name, (_position, composite) in bound_args.items():
                param = self.parameters[param_name]
                param_tv_map = relations.get_tv_map(
                    param.annotation,
                    composite.value,
                    Relation.ASSIGNABLE,
                    ctx.can_assign_ctx,
                )
                if isinstance(param_tv_map, CanAssignError):
                    continue
                for typevar, value in iter_typevar_map_items(param_tv_map):
                    if isinstance(
                        typevar, TypeVarTupleParam
                    ) and _is_placeholder_typevartuple_solution(
                        typevar_values.get_value(typevar)
                    ):
                        typevar_values = typevar_values.with_value(typevar, value)
            should_widen_constructor_typevars = ctx.visitor is not None and (
                _should_widen_constructor_typevar_solutions(self.callable, return_value)
                or (
                    self.callable is None
                    and isinstance(return_value, GenericValue)
                    and isinstance(return_value.typ, ClassOwner)
                    and isinstance(ctx.node, ast.Call)
                    # TODO: this is nonsense.
                    and safe_getattr(ctx.visitor, "module", None) is None
                )
            )
            if should_widen_constructor_typevars:
                typevar_values = typevar_map_from_varlike_pairs(
                    (
                        typevar,
                        (
                            _widen_constructor_typevar_solution(
                                value,
                                literal_runtime_type=_get_constructor_literal_runtime_type(
                                    resolved_bounds_map.get(typevar, ())
                                ),
                            )
                            if _should_widen_constructor_typevar(typevar)
                            else value
                        ),
                    )
                    for typevar, value in iter_typevar_map_items(typevar_values)
                )
            if errors:
                self.show_call_error(
                    "Cannot resolve type variables",
                    ctx,
                    detail=str(CanAssignError(children=list(errors))),
                )
                return self.get_default_return()

        if self._return_key in self.typevars_of_params:
            return_value = return_value.substitute_typevars(typevar_values)

        if (
            not self.parameters
            and not self.inferable_typevars
            and self._return_key in self.typevars_of_params
        ):
            zero_arg_defaults = TypeVarMap()
            for typevar in self.typevars_of_params[self._return_key]:
                if not _should_widen_constructor_typevar(typevar):
                    continue
                zero_arg_defaults = zero_arg_defaults.with_value(
                    typevar, AnyValue(AnySource.generic_argument)
                )
            if zero_arg_defaults:
                return_value = return_value.substitute_typevars(zero_arg_defaults)

        param_typevar_values = TypeVarMap(
            typevars={
                typevar: value for typevar, value in typevar_values.iter_typevars()
            }
        )

        had_error = False
        used_any = False
        new_args = None
        for name, (position, composite) in bound_args.items():
            param = self.parameters[name]
            if _should_skip_typevartuple_substitution(param.annotation):
                typevar_map_for_param = param_typevar_values
            else:
                typevar_map_for_param = typevar_values
            tv_map, param_used_any, remaining_value = (
                self._check_param_type_compatibility(
                    param,
                    composite,
                    ctx,
                    typevar_map_for_param,
                    # If position is None we can't narrow so don't bother.
                    is_overload=is_overload and position is not None,
                )
            )
            if tv_map is None:
                had_error = True
            if param_used_any:
                used_any = True
            if remaining_value is not None:
                if isinstance(position, int):
                    new_positionals = list(preprocessed.positionals)
                    existing_required, _ = new_positionals[position]
                    new_positionals[position] = existing_required, Composite(
                        remaining_value
                    )
                    new_args = replace(preprocessed, positionals=new_positionals)
                elif isinstance(position, str):
                    new_kwargs = dict(preprocessed.keywords)
                    existing_required, _ = new_kwargs[position]
                    new_kwargs[position] = existing_required, Composite(remaining_value)
                    new_args = replace(preprocessed, keywords=new_kwargs)
                else:
                    assert False, "position should be set"
                # You only get to do this once per call.
                is_overload = False

        # don't call the implementation function if we had an error, so that
        # the implementation function doesn't have to worry about basic
        # type checking
        if not had_error:
            # Unfortunately we can't make a CallContext out of a _CanAssignBasedContext
            if self.impl is not None and ctx.visitor is not None:
                call_ctx = CallContext(
                    vars=variables,
                    visitor=ctx.visitor,
                    composites=composites,
                    node=ctx.node,
                    sig=self,
                    inferred_return_value=return_value,
                )
                with ctx.visitor.catch_errors() as caught_errors:
                    return_value = self.impl(call_ctx)
                if caught_errors:
                    ctx.visitor.show_caught_errors(caught_errors)
                    had_error = True
            elif self.evaluator is not None:
                varmap = {
                    param: composite.value
                    for param, (_, composite) in bound_args.items()
                }
                positions = {
                    param: position for param, (position, _) in bound_args.items()
                }
                eval_ctx = EvalContext(
                    varmap, positions, ctx.can_assign_ctx, typevar_values
                )
                return_value, errors = self.evaluator.evaluate(eval_ctx)
                for error in errors:
                    had_error = True
                    error_node = None
                    if error.argument is not None:
                        composite = bound_args[error.argument][1]
                        error_node = composite.node
                    self.show_call_error(
                        error.message, ctx, node=error_node, detail=error.get_detail()
                    )

        if self.allow_call:
            runtime_return = self._maybe_perform_call(preprocessed, ctx)
            if runtime_return is not None:
                if isinstance(return_value, ImplReturn):
                    return_value = ImplReturn(
                        runtime_return,
                        return_value.constraint,
                        return_value.no_return_unless,
                    )
                else:
                    return_value = runtime_return
        else:
            runtime_return = None
        if (
            (self.allow_partial_call or ctx.use_partial_call)
            and runtime_return is None
            and not had_error
            and ctx.callee is not None
            and ctx.node is not None
        ):
            partial_return = PartialCallValue(
                callee=ctx.callee,
                arguments=variables,
                runtime_value=(
                    return_value.return_value
                    if isinstance(return_value, ImplReturn)
                    else return_value
                ),
                node=ctx.node,
            )
            if isinstance(return_value, ImplReturn):
                return_value = ImplReturn(
                    partial_return,
                    return_value.constraint,
                    return_value.no_return_unless,
                )
            else:
                return_value = partial_return
        final_return_value = (
            return_value.return_value
            if isinstance(return_value, ImplReturn)
            else return_value
        )
        if _should_weaken_call_return(
            self.callable,
            ctx.callee,
            final_return_value,
            ctx.can_assign_ctx,
            has_inferable_typevars=bool(self.inferable_typevars),
        ):
            return_value = _weaken_call_return(return_value)
        ret = self._apply_annotated_constraints(return_value, composites, ctx)
        return CallReturn(
            ret,
            is_error=had_error,
            used_any_for_match=used_any,
            remaining_arguments=new_args,
            sig=self,
        )

    def _maybe_perform_call(
        self, actual_args: ActualArguments, ctx: CheckCallContext
    ) -> Value | None:
        if (
            self.callable is None
            or not callable(self.callable)
            or actual_args.typed_dict_extra_items
        ):
            return None
        args = []
        kwargs = {}
        for definitely_present, composite in actual_args.positionals:
            if not definitely_present:
                return None
            arg = _extract_known_value(composite.value)
            if arg is None:
                return None
            args.append(arg.val)
        if actual_args.star_args is not None:
            values = concrete_values_from_iterable(
                actual_args.star_args, ctx.can_assign_ctx
            )
            if not isinstance(values, collections.abc.Sequence):
                return None
            for args_val in values:
                arg = _extract_known_value(args_val)
                if arg is None:
                    return None
                args.append(arg.val)
        for kwarg, (required, composite) in actual_args.keywords.items():
            if not required:
                return None
            kwarg_value = _extract_known_value(composite.value)
            if kwarg_value is None:
                return None
            kwargs[kwarg] = kwarg_value.val
        if actual_args.star_kwargs is not None:
            value = replace_known_sequence_value(actual_args.star_kwargs)
            if isinstance(value, DictIncompleteValue):
                for pair in value.kv_pairs:
                    if pair.is_many or not pair.is_required:
                        return None
                    key_val = _extract_known_value(pair.key)
                    value_val = _extract_known_value(pair.value)
                    if (
                        key_val is None
                        or value_val is None
                        or not isinstance(key_val.val, str)
                    ):
                        return None
                    kwargs[key_val.val] = value_val.val
            else:
                return None

        try:
            # Runtime calls are speculative for inference, so suppress deprecations.
            with warnings.catch_warnings(record=False):
                warnings.simplefilter("ignore", DeprecationWarning)
                value = self.callable(*args, **kwargs)
        except Exception as e:
            message = f"Error calling {self}: {safe_str(e)}"
            ctx.on_error(message)
            return None
        else:
            return KnownValue(value)

    def can_assign(
        self, other: "ConcreteSignature", ctx: CanAssignContext
    ) -> CanAssign:
        """Equivalent of :meth:`pycroscope.value.Value.can_assign`. Checks
        whether another ``Signature`` is compatible with this ``Signature``.
        """
        return signatures_have_relation(
            self, other, RelationContext(Relation.ASSIGNABLE, ctx, None)
        )

    def _expand_typed_dict_kwargs(self) -> "Signature":
        params: list[SigParameter] = []
        expanded = False
        for param in self.parameters.values():
            annotation = param.get_annotation()
            if param.kind is ParameterKind.VAR_KEYWORD and isinstance(
                annotation, TypedDictValue
            ):
                expanded = True
                # A positional-only parameter and a keyword may share a name, but
                # the expanded Signature needs a distinct key for each parameter.
                if self.parameters.keys() & annotation.items.keys():
                    used_names = self.parameters.keys() | annotation.items.keys()
                    unnamed_index = 0
                    for index, existing in enumerate(params):
                        if (
                            existing.kind is ParameterKind.POSITIONAL_ONLY
                            and existing.name in annotation.items
                        ):
                            while f"@{unnamed_index}" in used_names:
                                unnamed_index += 1
                            name = f"@{unnamed_index}"
                            used_names.add(name)
                            params[index] = replace(existing, name=name)
                for name, entry in annotation.items.items():
                    params.append(
                        SigParameter(
                            name,
                            ParameterKind.KEYWORD_ONLY,
                            default=(
                                None if entry.required else AnyValue(AnySource.marker)
                            ),
                            annotation=entry.typ,
                        )
                    )
                if (
                    annotation.extra_keys is not None
                    and annotation.extra_keys is not NO_RETURN_VALUE
                ):
                    extra_keys = annotation.extra_keys
                elif annotation.extra_keys is None:
                    extra_keys = TypedValue(object)
                else:
                    extra_keys = None
                if extra_keys is not None:
                    extra_param_name = param.name
                    used_param_names = {existing.name for existing in params}
                    unnamed_index = len(params)
                    while extra_param_name in used_param_names:
                        extra_param_name = f"@{unnamed_index}"
                        unnamed_index += 1
                    params.append(
                        SigParameter(
                            extra_param_name,
                            ParameterKind.VAR_KEYWORD,
                            annotation=GenericValue(
                                dict, [TypedValue(str), extra_keys]
                            ),
                        )
                    )
            else:
                params.append(param)
        if not expanded:
            return self
        return Signature.make(
            params,
            self.return_value,
            impl=self.impl,
            callable=self.callable,
            has_return_annotation=self.has_return_annotation,
            is_asynq=self.is_asynq,
            allow_call=self.allow_call,
            evaluator=self.evaluator,
            deprecated=self.deprecated,
            self_param=self.self_param,
        )

    def get_param_of_kind(self, kind: ParameterKind) -> SigParameter | None:
        for param in self.parameters.values():
            if param.kind is kind:
                return param
        return None

    def substitute_typevars(
        self, typevars: TypeVarMap, *, infer_substituted_typevars: bool = False
    ) -> "Signature":
        params = []
        for name, param in self.parameters.items():
            if param.kind is ParameterKind.PARAM_SPEC:
                input_sig = assert_input_sig(param.annotation)
                if isinstance(input_sig, ParamSpecParam):
                    replacement_value = typevars.get_value(input_sig)
                    if replacement_value is not None:
                        replacement_value = (
                            coerce_paramspec_specialization_to_input_sig(
                                replacement_value
                            )
                        )
                        # Substitute once, just as for ordinary type variables.
                        # The replacement may contain the same ParamSpec, so
                        # applying the map again can recurse indefinitely.
                        new_val = assert_input_sig(replacement_value)
                        if isinstance(new_val, ParamSpecParam):
                            new_param = SigParameter(
                                param.name,
                                param.kind,
                                annotation=InputSigValue(new_val),
                            )
                            params.append((name, new_param))
                        elif isinstance(new_val, AnySig):
                            if not params:
                                params.append((ELLIPSIS_PARAM.name, ELLIPSIS_PARAM))
                            else:
                                params.extend(
                                    _paramspec_anysig_tail_parameters(len(params))
                                )
                        elif isinstance(new_val, ActualArguments):
                            new_param = SigParameter(
                                param.name,
                                ParameterKind.PARAM_SPEC,
                                annotation=InputSigValue(new_val),
                            )
                            params.append((param.name, new_param))
                        elif isinstance(new_val, FullSignature):
                            existing_names = {param_name for param_name, _ in params}
                            next_unnamed_index = len(existing_names)
                            for replacement_param in new_val.sig.parameters.values():
                                replacement_name = replacement_param.name
                                if replacement_name in existing_names:
                                    while True:
                                        candidate = f"@{next_unnamed_index}"
                                        next_unnamed_index += 1
                                        if candidate not in existing_names:
                                            replacement_name = candidate
                                            replacement_param = replace(
                                                replacement_param, name=candidate
                                            )
                                            break
                                existing_names.add(replacement_name)
                                params.append((replacement_name, replacement_param))
                        else:
                            assert_never(new_val)
                    else:
                        params.append((name, param))
                else:
                    params.append((name, param.substitute_typevars(typevars)))
            else:
                substituted = param.substitute_typevars(typevars)
                # TODO: this seems to be a workaround for some poor handling of
                # TypeVarTuple.
                if (
                    substituted.name.startswith("@")
                    and substituted.kind is ParameterKind.POSITIONAL_ONLY
                    and isinstance(substituted.annotation, TypeVarTupleBindingValue)
                    and not any(
                        is_many for is_many, _ in substituted.annotation.binding
                    )
                ):
                    for member in substituted.annotation.binding:
                        expanded_name = f"@expanded{len(params)}"
                        params.append(
                            (
                                expanded_name,
                                replace(
                                    substituted,
                                    name=expanded_name,
                                    annotation=member[1],
                                ),
                            )
                        )
                else:
                    params.append((name, substituted))
        params_dict = dict(params)
        return_value = self.return_value.substitute_typevars(typevars)
        bound_receiver_composite = (
            None
            if self.bound_receiver_composite is None
            else self.bound_receiver_composite.substitute_typevars(typevars)
        )
        # Returning the same object helps the local return value check, which relies
        # on identity of signature objects.
        if (
            return_value == self.return_value
            and params_dict == self.parameters
            and bound_receiver_composite == self.bound_receiver_composite
        ):
            return self
        signature = Signature(
            params_dict,
            return_value,
            impl=self.impl,
            callable=self.callable,
            is_asynq=self.is_asynq,
            has_return_annotation=self.has_return_annotation,
            allow_call=self.allow_call,
            evaluator=self.evaluator,
            deprecated=self.deprecated,
            self_param=self.self_param,
            bound_receiver_param_name=self.bound_receiver_param_name,
            bound_receiver_composite=bound_receiver_composite,
        )
        if infer_substituted_typevars:
            inferable_typevars = set(signature.all_typevars)
        else:
            solved_typevars = {
                typevar
                for typevar, value in iter_typevar_map_items(typevars)
                if not _is_identity_typevar_solution(typevar, value)
            }
            inferable_typevars = {
                typevar
                for typevar in self.inferable_typevars
                if typevar in signature.all_typevars and typevar not in solved_typevars
            }
        if (
            inferable_typevars == signature.inferable_typevars
            and not signature.use_default_inferable_typevars
        ):
            return signature
        return replace(
            signature,
            inferable_typevars=inferable_typevars,
            use_default_inferable_typevars=False,
        )

    def get_annotation_values(self) -> Iterable[Value]:
        """Yield return and parameter annotations without walking their subvalues."""
        yield self.return_value
        for param in self.parameters.values():
            yield param.annotation

    def walk_values(self) -> Iterable[Value]:
        """Yield return and parameter annotations and recursively walk their subvalues."""
        for value in self.get_annotation_values():
            yield from value.walk_values()

    def get_asynq_value(self) -> "Signature":
        """Return the :class:`Signature` for the `.asynq` attribute of an
        :class:`pycroscope.extensions.AsynqCallable`."""
        if asynq is None:
            raise RuntimeError("asynq is not installed")
        if not self.is_asynq:
            raise TypeError("get_asynq_value() is only supported for AsynqCallable")
        return_value = AsyncTaskIncompleteValue(asynq.AsyncTask, self.return_value)
        return Signature.make(
            self.parameters.values(),
            return_value,
            impl=_wrap_asynq_signature(self),
            callable=self.callable,
            has_return_annotation=self.has_return_annotation,
            is_asynq=False,
            allow_call=self.allow_call,
            evaluator=self.evaluator,
            self_param=self.self_param,
        )

    @classmethod
    def make(
        cls,
        parameters: Iterable[SigParameter],
        return_annotation: Value | None = None,
        *,
        impl: Impl | None = None,
        callable: object | None = None,
        has_return_annotation: bool = True,
        is_asynq: bool = False,
        allow_call: bool = False,
        allow_partial_call: bool = False,
        evaluator: Evaluator | None = None,
        deprecated: str | None = None,
        self_param: TypeVarParam | None = None,
        bound_receiver_param_name: str | None = None,
        bound_receiver_composite: Composite | None = None,
    ) -> "Signature":
        """Create a :class:`Signature` object.

        This is more convenient to use than the constructor
        because it abstracts away the creation of the underlying
        :class:`inspect.Signature`.

        """
        if return_annotation is None:
            return_annotation = AnyValue(AnySource.unannotated)
            has_return_annotation = False
        parameters = _mark_ellipsis_style_any_tail_parameters(list(parameters))
        param_dict: dict[str, SigParameter] = {}
        i = 0
        for param in parameters:
            if param.kind is ParameterKind.VAR_POSITIONAL and isinstance(
                param.annotation, SequenceValue
            ):
                simple_members = param.annotation.get_member_sequence()
                if simple_members is None:
                    param_dict[param.name] = param
                    i += 1
                else:
                    for member in simple_members:
                        name = f"@{i}"
                        param_dict[name] = SigParameter(
                            name, ParameterKind.POSITIONAL_ONLY, annotation=member
                        )
                        i += 1
            else:
                param_dict[param.name] = param
                i += 1
        if deprecated is None and callable is not None:
            deprecated = safe_getattr(callable, "__deprecated__", None)
        return Signature(
            param_dict,
            return_value=return_annotation,
            impl=impl,
            callable=callable,
            has_return_annotation=has_return_annotation,
            is_asynq=is_asynq,
            allow_call=allow_call,
            allow_partial_call=allow_partial_call,
            evaluator=evaluator,
            deprecated=deprecated,
            self_param=self_param,
            bound_receiver_param_name=bound_receiver_param_name,
            bound_receiver_composite=bound_receiver_composite,
        )

    def __str__(self) -> str:
        param_str = ", ".join(self._render_parameters())
        asynq_str = "@asynq " if self.is_asynq else ""
        rendered = f"{asynq_str}({param_str}) -> {self.return_value}"
        if self.impl:
            rendered += " (with impl)"
        if self.evaluator:
            rendered += " (with evaluator)"
        return rendered

    def _render_parameters(self) -> Iterable[str]:
        # Adapted from inspect.Signature's __str__
        render_pos_only_separator = False
        render_kw_only_separator = True
        for param in self.parameters.values():
            formatted = str(param)

            kind = param.kind

            if kind == ParameterKind.POSITIONAL_ONLY:
                render_pos_only_separator = True
            elif render_pos_only_separator:
                yield "/"
                render_pos_only_separator = False

            if kind == ParameterKind.VAR_POSITIONAL:
                render_kw_only_separator = False
            elif kind == ParameterKind.KEYWORD_ONLY and render_kw_only_separator:
                yield "*"
                render_kw_only_separator = False

            yield formatted

        if render_pos_only_separator:
            yield "/"

    def _receiver_for_inference(self, annotation: Value, receiver: Value) -> Value:
        # A method annotated with self: T where T is bound to the enclosing
        # class has the same receiver semantics as typing.Self.
        if (
            self.self_param is not None
            and self.bound_receiver_param_name is None
            and isinstance(annotation, TypeVarValue)
            and annotation.typevar_param.bound == self.self_param.bound
            and isinstance(receiver, TypedValue)
        ):
            return receiver.with_exact(False)
        return receiver

    def bind_self(
        self,
        *,
        preserve_impl: bool = False,
        self_annotation_value: Value | None = None,
        self_value: Value | None = None,
        self_composite: Composite | None = None,
        ctx: CanAssignContext,
    ) -> "Signature | None":
        params = list(self.parameters.values())
        if not params:
            return None
        receiver_param_name = params[0].name
        kind = params[0].kind
        if kind in (ParameterKind.ELLIPSIS, ParameterKind.VAR_POSITIONAL):
            new_params = params
            self_tuple_annotation = params[0].annotation
            if (
                isinstance(self_tuple_annotation, GenericValue)
                and self_tuple_annotation.typ is tuple
            ):
                self_annotation = self_tuple_annotation.args[0]
            else:
                self_annotation = AnyValue(AnySource.inference)
        elif kind in (
            ParameterKind.POSITIONAL_ONLY,
            ParameterKind.POSITIONAL_OR_KEYWORD,
        ):
            new_params = params[1:]
            self_annotation = params[0].annotation
        else:
            return None
        if self_annotation_value is not None:
            tv_map = relations.get_tv_map(
                self_annotation,
                self._receiver_for_inference(self_annotation, self_annotation_value),
                Relation.ASSIGNABLE,
                ctx,
            )
            if isinstance(tv_map, CanAssignError):
                return None
        else:
            tv_map = TypeVarMap()
        if self.self_param is not None and tv_map.get_value(self.self_param) is None:
            if self_value is None:
                derived_self = _self_type_from_annotation(self_annotation)
                if derived_self is not None:
                    tv_map = tv_map.with_typevar(self.self_param, derived_self)
            else:
                tv_map = tv_map.with_typevar(self.self_param, self_value)
        if tv_map:
            new_params = {
                param.name: param.substitute_typevars(tv_map) for param in new_params
            }
            return_value = self.return_value.substitute_typevars(tv_map)
        else:
            new_params = {param.name: param for param in new_params}
            return_value = self.return_value
        signature = Signature(
            new_params,
            return_value,
            # We don't carry over the implementation function by default, because it
            # may not work when passed different arguments.
            impl=self.impl if preserve_impl else None,
            callable=self.callable,
            is_asynq=self.is_asynq,
            has_return_annotation=self.has_return_value(),
            allow_call=self.allow_call,
            deprecated=self.deprecated,
            self_param=self.self_param,
            bound_receiver_param_name=receiver_param_name,
            bound_receiver_composite=(
                self_composite
                if self_composite is not None
                else (Composite(self_value) if self_value is not None else None)
            ),
        )
        solved_typevars = {
            typevar
            for typevar, value in iter_typevar_map_items(tv_map)
            if not _is_identity_typevar_solution(typevar, value)
        }
        remaining_param_typevars = {
            type_param
            for param in signature.parameters.values()
            for type_param in iter_type_params_in_value(param.annotation)
        }
        inferable_typevars = {
            typevar
            for typevar in self.inferable_typevars
            if typevar in signature.all_typevars
            and typevar not in solved_typevars
            and (
                tv_map.get_value(typevar) is None or typevar in remaining_param_typevars
            )
        }
        if inferable_typevars == signature.inferable_typevars:
            return signature
        return replace(
            signature,
            inferable_typevars=inferable_typevars,
            use_default_inferable_typevars=False,
        )

    def has_return_value(self) -> bool:
        return self.has_return_annotation or self.evaluator is not None

    def replace_return_value(self, return_value: Value) -> Self:
        return replace(self, return_value=return_value)

    def freshen_typevars_for_inference(self) -> "Signature":
        inference_map = TypeVarMap()
        for value in [
            *(param.annotation for param in self.parameters.values()),
            self.return_value,
        ]:
            for type_param in iter_type_params_in_value(value):
                if (
                    isinstance(type_param, TypeVarParam)
                    and type_param in self.inferable_typevars
                ):
                    if not inference_map.has_typevar(type_param):
                        inference_map = inference_map.with_typevar(
                            type_param, InferenceVarValue(type_param)
                        )
        if not inference_map:
            return self
        return self.substitute_typevars(inference_map, infer_substituted_typevars=True)


ELLIPSIS_PARAM = SigParameter("...", ParameterKind.ELLIPSIS)
ANY_SIGNATURE = Signature.make([ELLIPSIS_PARAM], AnyValue(AnySource.explicit))
""":class:`Signature` that should be compatible with any other
:class:`Signature`."""


def _self_type_from_annotation(annotation: Value) -> Value | None:
    annotation = replace_fallback(annotation)
    if isinstance(annotation, SubclassValue):
        return annotation.typ
    if isinstance(annotation, TypeVarValue) and annotation.typevar_param.is_self:
        return annotation.get_upper_bound_value()
    if isinstance(annotation, TypedValue):
        return annotation
    return None


def preprocess_args(
    args: Iterable[Argument], ctx: CheckCallContext
) -> ActualArguments | None:
    """Preprocess the argument list. Produces an ActualArguments object."""

    # Step 1: Split up args and kwargs if possible.
    processed_args: list[Argument] = []
    kwargs_requireds = []
    typed_dict_extra_items: list[TypedDictExtraItems] = []
    explicit_keywords: set[str] = set()
    param_spec = None
    param_spec_star_arg = None
    seen_param_spec_kwargs = False
    for arg, label in args:
        if label is ARGS:
            if isinstance(arg.value, ParamSpecArgsValue):
                if param_spec is not None:
                    ctx.on_error(
                        "Only a single ParamSpec.args can be passed", node=arg.node
                    )
                param_spec = arg.value.param_spec
                param_spec_star_arg = arg
                processed_args.append(
                    (
                        Composite(
                            InputSigValue(
                                ParamSpecParam(arg.value.param_spec, owner=None)
                            ),
                            arg.varname,
                            arg.node,
                        ),
                        ParamSpecParam(arg.value.param_spec, owner=None),
                    )
                )
                continue
            concrete_values = concrete_values_from_iterable(
                arg.value, ctx.can_assign_ctx
            )
            if isinstance(concrete_values, CanAssignError):
                ctx.on_error(
                    f"{arg.value} is not iterable",
                    detail=str(concrete_values),
                    node=arg.node,
                )
                return None
            elif isinstance(concrete_values, Value):
                # We don't know the precise types. Repack it in a tuple because
                # at this point it doesn't matter what the precise runtime type is.
                new_value = GenericValue(tuple, [concrete_values])
                new_composite = Composite(new_value, arg.varname, arg.node)
                processed_args.append((new_composite, ARGS))
            else:
                # We figured out the exact types. Treat them as separate positional
                # args.
                for subval in concrete_values:
                    processed_args.append((Composite(subval), None))
        elif label is KWARGS:
            if isinstance(arg.value, ParamSpecKwargsValue):
                if param_spec is None:
                    ctx.on_error(
                        "ParamSpec.kwargs cannot be passed without ParamSpec.args",
                        node=arg.node,
                    )
                elif param_spec is not arg.value.param_spec:
                    ctx.on_error(
                        "ParamSpec.args and ParamSpec.kwargs must use the same"
                        " ParamSpec",
                        node=arg.node,
                    )
                elif seen_param_spec_kwargs:
                    ctx.on_error(
                        "Only a single ParamSpec.kwargs can be passed", node=arg.node
                    )
                seen_param_spec_kwargs = True
                continue
            items = {}
            extra_values = []
            typed_dict_alternatives: list[dict[str, tuple[bool, Value]]] = []
            all_typed_dicts = True
            if arg.value is NO_RETURN_VALUE:
                new_value = GenericValue(dict, [TypedValue(str), NO_RETURN_VALUE])
                processed_args.append((Composite(new_value), KWARGS))
                continue

            # Include every keyword that any union member can provide.
            for subval in flatten_values(arg.value, unwrap_annotated=True):
                result = _preprocess_kwargs_no_mvv(subval, ctx)
                if result is None:
                    return None
                new_items, new_value, typed_dict_extra = result
                if new_value is not None:
                    extra_values.append(new_value)
                if typed_dict_extra is not None:
                    typed_dict_extra_items.append(typed_dict_extra)
                if isinstance(subval, TypedDictValue):
                    typed_dict_alternatives.append(new_items)
                else:
                    # Keep the existing approximation for general mappings.
                    all_typed_dicts = False
                for key, (required, value) in new_items.items():
                    if key in items:
                        old_required, old_value = items[key]
                        # If the item is not required in any of the dicts, we treat it as not
                        # required at the end.
                        items[key] = old_required and required, unite_values(
                            old_value, value
                        )
                    else:
                        items[key] = required, value
            for key, (required, value) in items.items():
                if required and (
                    not all_typed_dicts
                    or all(key in keys for keys in typed_dict_alternatives)
                ):
                    processed_args.append((Composite(value), key))
                else:
                    processed_args.append((Composite(value), PossibleArg(key)))
            if extra_values:
                kwargs_requireds.append(not items)
                new_value = GenericValue(
                    dict, [TypedValue(str), unite_values(*extra_values)]
                )
                # don't preserve the varname because we may have mutilated the dict
                new_composite = Composite(new_value)
                processed_args.append((new_composite, KWARGS))
        else:
            if isinstance(label, str):
                explicit_keywords.add(label)
            processed_args.append((arg, label))
    if param_spec_star_arg is not None and not seen_param_spec_kwargs:
        ctx.on_error(
            "ParamSpec.args cannot be passed without ParamSpec.kwargs",
            node=param_spec_star_arg.node,
        )

    # Step 2: enforce invariants about ARGS and KWARGS placement. We dump
    # any single arguments that come after *args into *args, and we merge all *args.
    # But for keywords, we first get all the arguments with known keys, and after that unite
    # all the **kwargs into a single argument.
    more_processed_args: list[tuple[bool, Composite]] = []
    more_processed_kwargs: dict[str, tuple[bool, Composite]] = {}
    star_args: Value | None = None
    star_kwargs: Value | None = None
    is_ellipsis: bool = False
    param_spec = None
    seen_param_spec = False

    for arg, label in processed_args:
        if seen_param_spec and not isinstance(label, ParamSpecParam):
            ctx.on_error("Arguments cannot follow ParamSpec.args", node=arg.node)
            return None
        if label is None or (isinstance(label, PossibleArg) and label.name is None):
            is_required = label is None
            # Should never happen because the parser doesn't let you
            if more_processed_kwargs or star_kwargs is not None:  # pragma: no cover
                ctx.on_error("Positional argument follow keyword arguments")
                return None
            if star_args is not None:
                star_args = unite_values(arg.value, star_args)
            else:
                more_processed_args.append((is_required, arg))
        elif label is ARGS:
            # This is legal: f(x=3, *args)
            # But this is not: f(**kwargs, *args)
            if star_kwargs is not None:  # pragma: no cover
                ctx.on_error("*args follows **kwargs")
                return None
            if star_args is not None:
                assert isinstance(arg.value, GenericValue), repr(processed_args)
                star_args = unite_values(arg.value.args[0], star_args)
            else:
                assert isinstance(arg.value, GenericValue), repr(processed_args)
                star_args = arg.value.args[0]
        elif isinstance(label, (str, PossibleArg)):
            is_required = isinstance(label, str)
            if isinstance(label, PossibleArg):
                assert isinstance(label.name, str), label
                label = label.name
            if label in more_processed_kwargs:
                ctx.on_error(f"Multiple values provided for argument '{label}'")
                return None
            more_processed_kwargs[label] = (is_required, arg)
        elif label is KWARGS:
            assert isinstance(arg.value, GenericValue), repr(processed_args)
            new_kwargs = arg.value.args[1]
            if star_kwargs is None:
                star_kwargs = new_kwargs
            else:
                star_kwargs = unite_values(star_kwargs, new_kwargs)
        elif isinstance(label, ParamSpecParam):
            if param_spec is not None:
                ctx.on_error("Multiple ParamSpecs passed")
                continue
            param_spec = label
            seen_param_spec = True
        elif label is ELLIPSIS:
            is_ellipsis = True
        else:
            assert False, repr(label)

    return ActualArguments(
        more_processed_args,
        star_args,
        more_processed_kwargs,
        star_kwargs,
        kwargs_required=any(kwargs_requireds),
        ellipsis=is_ellipsis,
        param_spec=param_spec,
        typed_dict_extra_items=tuple(typed_dict_extra_items),
        explicit_keywords=frozenset(explicit_keywords),
    )


def _preprocess_kwargs_no_mvv(
    value: Value, ctx: CheckCallContext
) -> (
    tuple[dict[str, tuple[bool, Value]], Value | None, TypedDictExtraItems | None]
    | None
):
    """Preprocess a Value passed as **kwargs.

    Two possible return types:

    - None if there was a blocking error (the passed in type is not a mapping).
    - A tuple of three values:
        - An {argument: (required, Value)} dict if we know the precise arguments (e.g.,
            for a TypedDict).
        - A single Value if the argument is a mapping, but we don't know all the precise keys.
            This is None if all the keys are known. The Value represents the values in the
            mapping (all the keys must be strings).
        - The extra items of a TypedDict, if any. These may supply a value
            for an undeclared key, but never for a key the TypedDict declares.

    """
    value = replace_known_sequence_value(value)
    if isinstance(value, TypedDictValue):
        items = {key: (entry.required, entry.typ) for key, entry in value.items.items()}
        if value.extra_keys is NO_RETURN_VALUE:
            return items, None, None
        extra_value = (
            TypedValue(object) if value.extra_keys is None else value.extra_keys
        )
        return items, None, TypedDictExtraItems(extra_value, frozenset(items))
    elif isinstance(value, DictIncompleteValue):
        result = _preprocess_kwargs_kv_pairs(value.kv_pairs, ctx)
        if result is None:
            return None
        items, extra_value = result
        return items, extra_value, None
    else:
        mapping_tv_map = relations.get_tv_map(
            MappingValue,
            value,
            Relation.ASSIGNABLE,
            ctx.can_assign_ctx,
            inferables=(KParam, VParam),
        )
        if isinstance(mapping_tv_map, CanAssignError):
            ctx.on_error(f"{value} is not a mapping", detail=str(mapping_tv_map))
            return None
        key_type = mapping_tv_map.get_typevar(
            KParam, AnyValue(AnySource.generic_argument)
        )
        value_type = mapping_tv_map.get_typevar(
            VParam, AnyValue(AnySource.generic_argument)
        )
        result = _preprocess_kwargs_kv_pairs(
            [KVPair(key_type, value_type, is_many=True)], ctx
        )
        if result is None:
            return None
        items, extra_value = result
        return items, extra_value, None


def _preprocess_kwargs_kv_pairs(
    items: Sequence[KVPair], ctx: CheckCallContext
) -> tuple[dict[str, tuple[bool, Value]], Value | None] | None:
    out_items: dict[str, tuple[bool, Value]] = {}
    possible_values = []

    def record(name: str, required: bool, value: Value) -> None:
        # An optional write can replace the value but cannot remove the key.
        if not required and name in out_items:
            required, previous = out_items[name]
            value = unite_values(previous, value)
        out_items[name] = (required, value)

    for pair in items:
        if not pair.is_many:
            key = replace_fallback(pair.key)
            if isinstance(key, KnownValue):
                if isinstance(key.val, str):
                    record(key.val, pair.is_required, pair.value)
                    continue
                else:
                    ctx.on_error(
                        f"Dict passed as **kwargs contains non-string key {key.val!r}"
                    )
                    return None

        possible_keys = []
        has_non_literal = False
        for subkey in flatten_values(pair.key, unwrap_annotated=True):
            if isinstance(subkey, KnownValue):
                if isinstance(subkey.val, str):
                    possible_keys.append(subkey.val)
                else:
                    ctx.on_error(
                        "Dict passed as **kwargs contains non-string key"
                        f" {subkey.val!r}"
                    )
                    return None
            else:
                can_assign = has_relation(
                    TypedValue(str), subkey, Relation.ASSIGNABLE, ctx.can_assign_ctx
                )
                if isinstance(can_assign, CanAssignError):
                    ctx.on_error(
                        f"Dict passed as **kwargs contains non-string key {subkey!r}",
                        detail=str(can_assign),
                    )
                    return None
                has_non_literal = True
        if possible_keys and not has_non_literal:
            for key in possible_keys:
                record(key, False, pair.value)
        else:
            possible_values.append(pair.value)
    if possible_values:
        extra_value = unite_values(*possible_values)
    else:
        extra_value = None
    return out_items, extra_value


@dataclass(frozen=True)
class OverloadedSignature:
    """Represent an overloaded function."""

    signatures: tuple[Signature, ...]

    def __init__(self, sigs: Sequence[Signature]) -> None:
        object.__setattr__(self, "signatures", tuple(sigs))

    def check_call(self, args: Iterable[Argument], ctx: CheckCallContext) -> Value:
        """Check a call to an overloaded function.

        The way overloads are handled is not well specified in any PEPs. Useful resources
        include:

        - Michael Lee's `specification
          <https://github.com/python/typing/issues/253#issuecomment-389262904>`_
          of mypy's behavior.
        - Eric Traut's `discussion
          <https://github.com/microsoft/pyright/issues/2521#issuecomment-956823577>`_
          of pyright's behavior.
        - The `documentation
          <https://github.com/microsoft/pyright/blob/main/docs/type-concepts.md#overloads>`_
          for pyright's behavior.

        Our behavior is closer to mypy. The general rule is to pick the first overload that matches
        and return an error otherwise, but there are two twists: ``Any`` and unions.

        Before we do a full check, we first check only whether the argument names and
        numbers match by calling :func:`Signature.bind_arguments` (a trick we picked up
        from pyright). This makes for better error messages.

        If an overload matched only due to ``Any``, we continue looking for more overloads. If there
        are other matching overloads, we return ``Any`` (with
        ``AnySource.multiple_overload_matches``).
        This is different from pyright's behavior: pyright picks the first overload regardless
        of ``Any``, which is unsafe in general. Returning a ``Union`` would be more precise, but
        may lead to false positives according to experience from other type checkers. A match
        "due to ``Any``" is defined as a check that succeeded because ``Any`` was on the right-hand
        side but not the left-hand side of a typecheck.

        This is implemented by setting a flag on the :class:`pycroscope.value.CanAssignContext` when
        a type check succeeds due to ``Any``. This flag gets propagated to
        ``ImplReturn.used_any_for_match``.

        If an overload does not match, but one of the arguments passed was a ``Union``, we try all
        the components of the ``Union`` separately. If some of them match, we subtract them from the
        ``Union`` and try the remaining overloads with a narrower ``Union``. In this case, we return
        a ``Union`` of the return values of all the matching overloads on success.

        The decomposition happens in the private ``_check_param_type_compatibility`` method of
        :class:`Signature`. When we perform decomposition, this method returns a
        :class:`pycroscope.value.Value` representing the remaining union members. This value is
        then used to construct a new ``ActualArguments`` object, which ends up in
        ``ImplReturn.remaining_arguments``.

        An overload that matches without requiring use of ``Any`` or
        union decomposition is called a "clean match".

        """
        args = list(args)
        signatures = self.signatures
        if _has_decomposable_argument(args):
            specialized_sigs: list[Signature] = []
            for sig in signatures:
                if not sig._should_specialize_constrained_typevars_for_args(args, ctx):
                    specialized = None
                else:
                    specialized = sig._specialize_constrained_typevars()
                if specialized is None:
                    new_sigs = [sig]
                else:
                    new_sigs = specialized.signatures
                for new_sig in new_sigs:
                    if not any(existing == new_sig for existing in specialized_sigs):
                        specialized_sigs.append(new_sig)
            if specialized_sigs:
                signatures = tuple(specialized_sigs)

        actual_args = preprocess_args(args, ctx)
        if actual_args is None:
            return AnyValue(AnySource.error)
        return_value = self.check_call_preprocessed(
            actual_args, ctx, signatures=signatures
        )
        assert return_value is not None
        return return_value

    def check_call_preprocessed(
        self,
        actual_args: ActualArguments,
        ctx: CheckCallContext,
        *,
        signatures: Sequence[Signature] | None = None,
        bound_args: Sequence[BoundArgs] | None = None,
        allow_no_match: bool = False,
    ) -> Value | None:
        """Check a preprocessed call to an overloaded function.

        If ``signatures`` is provided, it contains the candidate overload arms.
        If ``bound_args`` is provided, it must contain the corresponding
        bindings for those arms, and they are assumed to have already matched.
        """
        candidates = list(self.signatures if signatures is None else signatures)
        has_explicit_bound_args = bound_args is not None
        if bound_args is None:
            errors_per_overload = []
            sigs = []
            matched_bound_args = []
            for sig in candidates:
                if ctx.visitor is None:
                    sig_bound_args = sig.bind_arguments(actual_args, ctx)
                    caught_errors = []
                else:
                    with ctx.visitor.catch_errors() as caught_errors:
                        sig_bound_args = sig.bind_arguments(actual_args, ctx)
                if sig_bound_args is not None:
                    sigs.append(sig)
                    matched_bound_args.append(sig_bound_args)
                errors_per_overload.append(caught_errors)

            if not sigs:
                if allow_no_match:
                    return None
                detail = self._make_detail(errors_per_overload, candidates)
                ctx.on_error(
                    "Cannot call overloaded function",
                    code=ErrorCode.incompatible_call,
                    detail=str(detail),
                )
                return AnyValue(AnySource.error)
            bound_args = matched_bound_args
        else:
            sigs = candidates
            if not sigs:
                if allow_no_match:
                    return None
                ctx.on_error(
                    "Cannot call overloaded function", code=ErrorCode.incompatible_call
                )
                return AnyValue(AnySource.error)
            assert len(sigs) == len(bound_args)

        if has_explicit_bound_args and _overload_matches_multiple_arms_with_any(
            sigs, bound_args
        ):
            return AnyValue(AnySource.multiple_overload_matches)

        errors_per_overload = []
        any_rets: list[CallReturn] = []
        union_rets: list[CallReturn] = []
        union_and_any_rets: list[CallReturn] = []
        sigs = self._prefer_variadic_matches(sigs, actual_args)
        for i, sig in enumerate(sigs):
            if ctx.visitor is None:
                ret = sig.check_call_preprocessed(
                    actual_args, ctx, is_overload=i != len(sigs) - 1
                )
                caught_errors = []
            else:
                with ctx.visitor.catch_errors() as caught_errors:
                    # We can't use check_call_with_bound_args here because we may
                    # rebind the arguments.
                    ret = sig.check_call_preprocessed(
                        actual_args,
                        ctx,
                        # We set is_overload to False for the last overload
                        # because we can't do union decomposition on the last one:
                        # there's no other overload that could handle the remaining
                        # union members.
                        is_overload=i != len(sigs) - 1,
                    )
            errors_per_overload.append(caught_errors)
            if ret.is_error:
                continue
            elif ret.remaining_arguments is not None:
                if ret.used_any_for_match:
                    # If an overload used both Any and union decomposition,
                    # we treat it differently from either: unlike Any matches
                    # it's not enough to prevent an error later (because it's
                    # not a full match), but unlike union matches it's enough
                    # to trigger an Any return type.
                    union_and_any_rets.append(ret)
                else:
                    union_rets.append(ret)
                actual_args = ret.remaining_arguments
            elif ret.used_any_for_match:
                any_rets.append(ret)
            else:
                # We got a clean match!
                return self._unite_rets(
                    any_rets, union_and_any_rets, union_rets, ret, ctx=ctx
                )

        if any_rets:
            # We don't do this if we have union_rets, because if we got here, we
            # didn't get any clean matches. Therefore, we must have some remaining
            # union members we haven't handled.
            return self._unite_rets(any_rets, union_and_any_rets, union_rets, ctx=ctx)

        # None of the signatures matched
        if allow_no_match:
            return None
        errors = list(itertools.chain.from_iterable(errors_per_overload))
        codes = {error["error_code"] for error in errors}
        if len(codes) == 1:
            (error_code,) = codes
        else:
            error_code = ErrorCode.incompatible_call
        detail = self._make_detail(errors_per_overload, sigs)
        ctx.on_error(
            "Cannot call overloaded function", code=error_code, detail=str(detail)
        )
        return AnyValue(AnySource.error)

    def _unite_rets(
        self,
        any_rets: Sequence[CallReturn],
        union_and_any_rets: Sequence[CallReturn],
        union_rets: Sequence[CallReturn],
        clean_ret: CallReturn | None = None,
        *,
        ctx: CheckCallContext,
    ) -> Value:
        if any_rets or union_and_any_rets:
            deduped = {ret.return_value for ret in any_rets}
            if (
                len(deduped) == 1
                and not union_rets
                and not union_and_any_rets
                and clean_ret is None
            ):
                # All matches agree, so only the first determines deprecation.
                rets = any_rets[:1]
            else:
                return AnyValue(AnySource.multiple_overload_matches)
        elif union_rets:
            if clean_ret is not None:
                rets = [*union_rets, clean_ret]
            else:
                rets = union_rets
        else:
            assert clean_ret is not None
            rets = [clean_ret]
        for ret in rets:
            if ret.sig.deprecated is not None:
                ctx.on_error(
                    f"Use of deprecated overload {ret.sig}: {ret.sig.deprecated}",
                    code=ErrorCode.deprecated,
                )
        return unite_values(*[r.return_value for r in rets])

    def _prefer_variadic_matches(
        self, sigs: Sequence[Signature], actual_args: ActualArguments
    ) -> list[Signature]:
        filtered = list(sigs)
        if actual_args.star_args is not None:
            variadic = [
                sig
                for sig in filtered
                if sig.get_param_of_kind(ParameterKind.VAR_POSITIONAL) is not None
            ]
            if variadic:
                filtered = variadic
        if actual_args.get_star_kwargs() is not None:
            variadic = [
                sig
                for sig in filtered
                if sig.get_param_of_kind(ParameterKind.VAR_KEYWORD) is not None
            ]
            if variadic:
                filtered = variadic
        return filtered

    def _make_detail(
        self,
        errors_per_overload: Sequence[Sequence[dict[str, Any]]],
        sigs: Sequence[Signature],
    ) -> CanAssignError:
        details = []
        for sig, errors in zip(sigs, errors_per_overload):
            for error in errors:
                inner = CanAssignError(
                    error["e"],
                    [CanAssignError(error["detail"])] if error["detail"] else [],
                )
                details.append(CanAssignError(f"In overload {sig}", [inner]))
        return CanAssignError(children=details)

    def substitute_typevars(
        self, typevars: TypeVarMap, *, infer_substituted_typevars: bool = False
    ) -> "OverloadedSignature":
        new_sigs = [
            sig.substitute_typevars(
                typevars, infer_substituted_typevars=infer_substituted_typevars
            )
            for sig in self.signatures
        ]
        if all(sig1 is sig2 for sig1, sig2 in zip(self.signatures, new_sigs)):
            return self
        return OverloadedSignature(new_sigs)

    def bind_self(
        self,
        *,
        preserve_impl: bool = False,
        self_value: Value | None = None,
        self_annotation_value: Value | None = None,
        self_composite: Composite | None = None,
        ctx: CanAssignContext,
    ) -> "ConcreteSignature | None":
        bound_sigs = [
            sig.bind_self(
                preserve_impl=preserve_impl,
                self_value=self_value,
                self_annotation_value=self_annotation_value,
                self_composite=self_composite,
                ctx=ctx,
            )
            for sig in self.signatures
        ]
        bound_sigs = [sig for sig in bound_sigs if isinstance(sig, Signature)]
        if len(bound_sigs) == 1:
            return bound_sigs[0]
        elif bound_sigs:
            return OverloadedSignature(bound_sigs)
        return None

    def has_return_value(self) -> bool:
        return all(sig.has_return_value() for sig in self.signatures)

    def replace_return_value(self, return_value: Value) -> "OverloadedSignature":
        return OverloadedSignature(
            [sig.replace_return_value(return_value) for sig in self.signatures]
        )

    @property
    def return_value(self) -> Value:
        return unite_values(*[sig.return_value for sig in self.signatures])

    def __str__(self) -> str:
        sigs = ", ".join(map(str, self.signatures))
        return f"overloaded ({sigs})"

    def get_annotation_values(self) -> Iterable[Value]:
        """Yield each overload's annotations without walking their subvalues."""
        for sig in self.signatures:
            yield from sig.get_annotation_values()

    def walk_values(self) -> Iterable[Value]:
        """Yield each overload's annotations and recursively walk their subvalues."""
        for value in self.get_annotation_values():
            yield from value.walk_values()

    def get_asynq_value(self) -> "OverloadedSignature":
        return OverloadedSignature([sig.get_asynq_value() for sig in self.signatures])

    @property
    def is_asynq(self) -> bool:
        return all(sig.is_asynq for sig in self.signatures)

    def can_assign(
        self, other: "ConcreteSignature", ctx: CanAssignContext
    ) -> CanAssign:
        return signatures_have_relation(
            self, other, RelationContext(Relation.ASSIGNABLE, ctx, None)
        )


def _overload_matches_multiple_arms_with_any(
    signatures: Sequence[Signature], bound_args: Sequence[BoundArgs]
) -> bool:
    if len(signatures) < 2:
        return False
    if len({signature.return_value for signature in signatures}) == 1:
        return False
    return any(
        isinstance(composite.value, AnyValue)
        for signature_bound_args in bound_args
        for _position, composite in signature_bound_args.values()
    )


ConcreteSignature = Signature | OverloadedSignature


def as_concrete_signature(
    signature: "MaybeSignature", ctx: CanAssignContext | None = None
) -> ConcreteSignature | None:
    if isinstance(signature, BoundMethodSignature):
        if ctx is None:
            return None
        return signature.get_signature(ctx=ctx)
    if isinstance(signature, (Signature, OverloadedSignature)):
        return signature
    return None


def keep_inferable_typevars_from_params(
    signature: ConcreteSignature,
) -> ConcreteSignature:
    if isinstance(signature, OverloadedSignature):
        trimmed_signatures: list[Signature] = []
        for sig in signature.signatures:
            trimmed = keep_inferable_typevars_from_params(sig)
            assert isinstance(trimmed, Signature)
            trimmed_signatures.append(trimmed)
        return OverloadedSignature(trimmed_signatures)

    inferable_from_params = {
        type_param
        for param in signature.parameters.values()
        for type_param in iter_type_params_in_value(param.annotation)
    }
    if signature.inferable_typevars == inferable_from_params:
        return signature
    return replace(
        signature,
        inferable_typevars=inferable_from_params,
        use_default_inferable_typevars=False,
    )


# TODO: This probably shouldn't exist, but removing it still breaks a few tests.
def receiver_to_self_type(self_value: Value) -> Value:
    if isinstance(self_value, KnownValue):
        replaced = replace_known_sequence_value(self_value)
        if not isinstance(replaced, KnownValue):
            return replaced
        return TypedValue(
            replaced.val if isinstance(replaced.val, type) else type(replaced.val)
        )
    return self_value


@dataclass(frozen=True)
class BoundMethodSignature:
    """Signature for a method bound to a particular value."""

    signature: ConcreteSignature
    self_composite: Composite
    return_override: Value | None = None

    def check_call(self, args: Iterable[Argument], ctx: CheckCallContext) -> Value:
        ret = self.signature.check_call([(self.self_composite, None), *args], ctx)
        if self.return_override is not None and not self.signature.has_return_value():
            if isinstance(ret, AnnotatedValue):
                return annotate_value(self.return_override, ret.metadata)
            return self.return_override
        return ret

    def get_signature(
        self,
        *,
        preserve_impl: bool = False,
        ctx: CanAssignContext,
        self_annotation_value: Value | None = None,
    ) -> ConcreteSignature | None:
        if self_annotation_value is None:
            self_annotation_value = receiver_to_self_type(self.self_composite.value)
        return self.signature.bind_self(
            preserve_impl=preserve_impl,
            self_value=self.self_composite.value,
            self_composite=self.self_composite,
            ctx=ctx,
            self_annotation_value=self_annotation_value,
        )

    def has_return_value(self) -> bool:
        if self.return_override is not None:
            return True
        return self.signature.has_return_value()

    @property
    def return_value(self) -> Value:
        if isinstance(self.signature, Signature) and self.signature.has_return_value():
            return self.signature.return_value
        if self.return_override is not None:
            return self.return_override
        return AnyValue(AnySource.unannotated)

    def substitute_typevars(
        self, typevars: TypeVarMap, *, infer_substituted_typevars: bool = False
    ) -> "BoundMethodSignature":
        return BoundMethodSignature(
            self.signature.substitute_typevars(
                typevars, infer_substituted_typevars=infer_substituted_typevars
            ),
            # Not very principled, but this prevents us from replacing Self multiple times
            self.self_composite,
            (
                self.return_override.substitute_typevars(typevars)
                if self.return_override is not None
                else None
            ),
        )

    def __str__(self) -> str:
        return f"{self.signature} bound to {self.self_composite.value}"


MaybeSignature = None | Signature | BoundMethodSignature | OverloadedSignature


def _wrap_asynq_signature(sig: Signature) -> Impl:
    def wrapped(ctx: CallContext) -> Value | ImplReturn:
        if ctx.visitor is None:
            return AsyncTaskIncompleteValue(asynq.AsyncTask, sig.return_value)
        args: list[Argument] = []
        for param in sig.parameters.values():
            composite = ctx.composites.get(param.name)
            if composite is None:
                continue
            if param.kind is ParameterKind.VAR_POSITIONAL:
                args.append((composite, ARGS))
            elif param.kind is ParameterKind.VAR_KEYWORD:
                args.append((composite, KWARGS))
            elif param.kind is ParameterKind.KEYWORD_ONLY:
                args.append((composite, param.name))
            else:
                args.append((composite, None))
        inner_ctx = CheckCallContext(
            visitor=ctx.visitor, can_assign_ctx=ctx.visitor, node=ctx.node
        )
        result = sig.check_call(args, inner_ctx)
        return AsyncTaskIncompleteValue(asynq.AsyncTask, result)

    return wrapped


def make_bound_method(
    argspec: MaybeSignature,
    self_composite: Composite,
    return_override: Value | None = None,
    *,
    ctx: CanAssignContext,
) -> BoundMethodSignature | None:
    if argspec is None:
        return None
    if isinstance(argspec, (Signature, OverloadedSignature)):
        return BoundMethodSignature(argspec, self_composite, return_override)
    elif isinstance(argspec, BoundMethodSignature):
        if return_override is None:
            return_override = argspec.return_override
        sig = argspec.get_signature(ctx=ctx)
        if sig is None:
            return None
        return BoundMethodSignature(sig, self_composite, return_override)
    else:
        assert_never(argspec)


def _make_mapping_value() -> tuple[GenericValue, TypeVarParam, TypeVarParam]:
    K = TypeVar("K")
    V = TypeVar("V")
    MappingValue = Sentinel("MappingValue")
    KParam = TypeVarParam(K, owner=MappingValue)
    VParam = TypeVarParam(V, owner=MappingValue)

    return (
        GenericValue(
            collections.abc.Mapping, [TypeVarValue(KParam), TypeVarValue(VParam)]
        ),
        KParam,
        VParam,
    )


MappingValue, KParam, VParam = _make_mapping_value()


def decompose_union(
    expected_type: Value, parent_value: Value, ctx: CanAssignContext
) -> tuple[BoundsMap, bool, Value] | None:
    value = unannotate(parent_value)
    if not isinstance(value, MultiValuedValue):
        decomposed = value.decompose()
        if decomposed is not None:
            value = unite_values(*decomposed)
    if isinstance(value, MultiValuedValue):
        bounds_maps = []
        remaining_values = []
        union_used_any = False
        for val in value.vals:
            can_assign, subval_used_any = can_assign_and_used_any(
                expected_type, val, ctx
            )
            if isinstance(can_assign, CanAssignError):
                remaining_values.append(val)
            else:
                if subval_used_any:
                    union_used_any = True
                bounds_maps.append(can_assign)
        if bounds_maps:
            bounds_map = unify_bounds_maps(bounds_maps)
            assert (
                remaining_values
            ), f"all union members matched between {expected_type} and {parent_value}"
            return bounds_map, union_used_any, unite_values(*remaining_values)
    return None


def check_call_preprocessed(
    sig: ConcreteSignature, args: ActualArguments, ctx: CanAssignContext
) -> CanAssign:
    if isinstance(sig, Signature):
        check_ctx = _CanAssignBasedContext(visitor=None, can_assign_ctx=ctx)
        sig.check_call_preprocessed(args, check_ctx)
        if check_ctx.errors:
            return CanAssignError(
                "Incompatible callable", [CanAssignError(e) for e in check_ctx.errors]
            )
        return {}
    else:
        return CanAssignError("Overloads are not supported")


def _extract_known_value(val: Value) -> KnownValue | None:
    val = replace_fallback(val)
    if isinstance(val, KnownValue):
        return val
    return None


def _typevartuple_param_index(params: Sequence[SigParameter]) -> int | None:
    indices = [
        i
        for i, param in enumerate(params)
        if _callable_typevartuple_marker(param.annotation) is not None
    ]
    if len(indices) == 1:
        return indices[0]
    return None


def _callable_typevartuple_marker(annotation: Value) -> TypeVarTupleValue | None:
    if isinstance(annotation, TypeVarTupleValue):
        return annotation
    if (
        isinstance(annotation, TypeVarTupleBindingValue)
        and len(annotation.binding) == 1
        and annotation.binding[0][0]
        and isinstance(annotation.binding[0][1], TypeVarTupleValue)
    ):
        return annotation.binding[0][1]
    return None


def _widen_typevartuple_inferred_value(value: Value) -> Value:
    value = replace_known_sequence_value(value)
    if isinstance(value, MultiValuedValue):
        return unite_values(
            *[_widen_typevartuple_inferred_value(subval) for subval in value.vals]
        )
    if isinstance(value, IntersectionValue):
        return IntersectionValue(
            tuple(_widen_typevartuple_inferred_value(member) for member in value.vals)
        )
    return _widen_typevartuple_inferred_simple_value(value)


def _widen_typevartuple_inferred_simple_value(value: SimpleType) -> Value:
    if isinstance(value, SequenceValue):
        if value.typ is tuple:
            return SequenceValue(
                tuple,
                [
                    (is_many, _widen_typevartuple_inferred_value(member))
                    for is_many, member in value.members
                ],
            )
        return value
    elif isinstance(value, (KnownValue, TypedValue)):
        return relations.widen_inferred_literal_or_exact(value)
    elif isinstance(
        value,
        (
            AnyValue,
            SubclassValue,
            SyntheticClassObjectValue,
            SyntheticModuleValue,
            UnboundMethodValue,
            TypeFormValue,
            PredicateValue,
            NotValue,
        ),
    ):
        return value
    else:
        assert_never(value)


def _is_placeholder_typevartuple_solution(value: Value | None) -> bool:
    if value is None:
        return False
    if isinstance(value, TypeVarTupleBindingValue):
        members = value.binding
    else:
        value = replace_known_sequence_value(value)
        if not isinstance(value, SequenceValue) or value.typ is not tuple:
            return False
        members = value.members
    return len(members) == 1 and members[0][0] and isinstance(members[0][1], AnyValue)


def _try_typevartuple_callable_relation(
    left: Signature, right: Signature, relation_ctx: RelationContext
) -> CanAssign | None:
    left_inference_map = make_inference_typevar_map(
        [param.annotation for param in left.parameters.values()]
    )
    if left_inference_map:
        left = left.substitute_typevars(left_inference_map)

    for template_sig, concrete_sig in ((left, right), (right, left)):
        template_inference_map = make_inference_typevar_map(
            [param.annotation for param in template_sig.parameters.values()]
        )
        if template_inference_map:
            template_sig = template_sig.substitute_typevars(template_inference_map)
        template_params = list(template_sig.parameters.values())
        if len(template_params) != 1:
            continue
        template_param = template_params[0]
        if template_param.kind is not ParameterKind.VAR_POSITIONAL:
            continue
        expected_members = _extract_var_positional_members(template_param.annotation)
        if expected_members is None:
            continue

        concrete_params = list(concrete_sig.parameters.values())
        if any(
            param.kind
            not in (ParameterKind.POSITIONAL_ONLY, ParameterKind.POSITIONAL_OR_KEYWORD)
            for param in concrete_params
        ):
            continue

        def _match_callable_member(expected: Value, actual: Value) -> CanAssign:
            if isinstance(expected, InferenceVarValue):
                return {
                    expected.typevar_param: [
                        UpperBound(expected.typevar_param, actual),
                        *expected.get_inherent_bounds(),
                    ]
                }
            return has_relation(
                actual,
                expected,
                relation_ctx.relation,
                relation_ctx.ctx,
                relation_ctx.inferables,
            )

        tuple_pattern_tv_map = _match_typevartuple_members(
            expected_members=expected_members,
            actual_members=[param.get_annotation() for param in concrete_params],
            match_member=_match_callable_member,
            incompatible_message=lambda index: (
                f"type of parameter {concrete_params[index].name!r} is incompatible"
            ),
            length_error="callable has too few parameters",
        )
        if tuple_pattern_tv_map is not None:
            return tuple_pattern_tv_map

    left_params = list(left.parameters.values())
    right_params = list(right.parameters.values())

    if any(
        param.kind
        not in (ParameterKind.POSITIONAL_ONLY, ParameterKind.POSITIONAL_OR_KEYWORD)
        for param in left_params
    ):
        return None
    if any(
        param.kind
        not in (ParameterKind.POSITIONAL_ONLY, ParameterKind.POSITIONAL_OR_KEYWORD)
        for param in right_params
    ):
        return None

    left_idx = _typevartuple_param_index(left_params)
    right_idx = _typevartuple_param_index(right_params)
    if left_idx is None and right_idx is None:
        return None
    if left_idx is not None and right_idx is not None:
        return None

    if left_idx is not None:
        marker_index = left_idx
        marker_param = left_params[left_idx]
        if not all(param.name.startswith("@") for param in left_params):
            return None
        if len(right_params) < len(left_params) - 1:
            return CanAssignError("callable has too few parameters")
        prefix = marker_index
        suffix = len(left_params) - marker_index - 1
        middle = right_params[prefix : len(right_params) - suffix]
    else:
        assert right_idx is not None
        marker_index = right_idx
        marker_param = right_params[right_idx]
        if not all(param.name.startswith("@") for param in right_params):
            return None
        if len(left_params) < len(right_params) - 1:
            return CanAssignError("callable has too few parameters")
        prefix = marker_index
        suffix = len(right_params) - marker_index - 1
        middle = left_params[prefix : len(left_params) - suffix]

    captured_bounds_maps: list[BoundsMap] = []
    for i in range(prefix):
        left_param = left_params[i]
        right_param = right_params[i]
        if left_param.default is not None and right_param.default is None:
            return CanAssignError(f"param {left_param.name!r} has no default")
        left_annotation = left_param.get_annotation()
        right_annotation = right_param.get_annotation()
        if isinstance(left_annotation, InferenceVarValue):
            tv_map = {
                left_annotation.typevar_param: [
                    UpperBound(left_annotation.typevar_param, right_annotation),
                    *left_annotation.get_inherent_bounds(),
                ]
            }
        else:
            tv_map = has_relation_from_ctx(
                right_annotation, left_annotation, relation_ctx
            )
        if isinstance(tv_map, CanAssignError):
            return CanAssignError(
                f"type of parameter {left_param.name!r} is incompatible", [tv_map]
            )
        captured_bounds_maps.append(tv_map)

    for i in range(1, suffix + 1):
        left_param = left_params[-i]
        right_param = right_params[-i]
        if left_param.default is not None and right_param.default is None:
            return CanAssignError(f"param {left_param.name!r} has no default")
        left_annotation = left_param.get_annotation()
        right_annotation = right_param.get_annotation()
        if isinstance(left_annotation, InferenceVarValue):
            tv_map = {
                left_annotation.typevar_param: [
                    UpperBound(left_annotation.typevar_param, right_annotation),
                    *left_annotation.get_inherent_bounds(),
                ]
            }
        else:
            tv_map = has_relation_from_ctx(
                right_annotation, left_annotation, relation_ctx
            )
        if isinstance(tv_map, CanAssignError):
            return CanAssignError(
                f"type of parameter {left_param.name!r} is incompatible", [tv_map]
            )
        captured_bounds_maps.append(tv_map)

    marker_annotation = _callable_typevartuple_marker(marker_param.annotation)
    assert marker_annotation is not None, marker_param.annotation
    captured_members = [
        (False, _widen_typevartuple_inferred_value(param.get_annotation()))
        for param in middle
    ]
    captured = SequenceValue(tuple, captured_members)
    marker_bound: Bound
    if left_idx is not None:
        marker_bound = UpperBound(marker_annotation.typevar_tuple_param, captured)
    else:
        marker_bound = LowerBound(marker_annotation.typevar_tuple_param, captured)
    captured_bounds_maps.append({marker_annotation.typevar_tuple_param: [marker_bound]})

    return unify_bounds_maps(captured_bounds_maps)


def _try_match_typevartuple_var_positional(
    param: SigParameter, annotation: Value, value_to_check: Value, ctx: CanAssignContext
) -> CanAssign | None:
    if param.kind is not ParameterKind.VAR_POSITIONAL:
        return None
    expected_members = _extract_var_positional_members(annotation)
    if expected_members is None:
        return None
    value_to_check = replace_known_sequence_value(value_to_check)
    if not isinstance(value_to_check, SequenceValue) or value_to_check.typ is not tuple:
        return None
    actual_members = value_to_check.get_member_sequence()
    if actual_members is None:
        return None

    if all(not is_many for is_many, _ in expected_members):
        if len(actual_members) != len(expected_members):
            return CanAssignError(f"parameter {param.name!r} is not accepted")
        bounds_maps: list[BoundsMap] = []
        for (_is_many, expected), actual in zip(expected_members, actual_members):
            tv_map = has_relation(
                expected,
                _widen_typevartuple_inferred_value(actual),
                Relation.ASSIGNABLE,
                ctx,
            )
            if isinstance(tv_map, CanAssignError):
                return CanAssignError(
                    f"type of parameter {param.name!r} is incompatible", [tv_map]
                )
            bounds_maps.append(tv_map)
        return unify_bounds_maps(bounds_maps)

    # Handle *args: tuple[<element>] where <element> includes a TypeVarTuple.
    # In this form, every runtime argument must match the same element type, so
    # we accumulate constraints from each positional argument.
    if (
        len(expected_members) == 1
        and expected_members[0][0]
        and not isinstance(expected_members[0][1], TypeVarTupleValue)
        and _contains_typevartuple(expected_members[0][1])
    ):
        expected = expected_members[0][1]
        repeated_members = _extract_var_positional_members(expected)
        if repeated_members is None:
            return None
        tv_entries = [
            member
            for is_many, member in repeated_members
            if is_many and isinstance(member, TypeVarTupleValue)
        ]
        if len(tv_entries) != 1:
            return None
        repeated_bounds_maps: list[BoundsMap] = []
        for actual_member in actual_members:
            actual_member = replace_known_sequence_value(actual_member)
            if (
                not isinstance(actual_member, SequenceValue)
                or actual_member.typ is not tuple
            ):
                return CanAssignError(
                    f"type of parameter {param.name!r} is incompatible"
                )
            actual_tuple_members = actual_member.get_member_sequence()
            if actual_tuple_members is None:
                return None
            tv_map = _match_typevartuple_var_positional_members(
                param_name=param.name,
                expected_members=repeated_members,
                actual_members=actual_tuple_members,
                ctx=ctx,
            )
            if tv_map is None:
                return None
            if isinstance(tv_map, CanAssignError):
                return tv_map
            repeated_bounds_maps.append(tv_map)
        return unify_bounds_maps(repeated_bounds_maps)

    return _match_typevartuple_var_positional_members(
        param_name=param.name,
        expected_members=expected_members,
        actual_members=actual_members,
        ctx=ctx,
    )


def _match_typevartuple_var_positional_members(
    *,
    param_name: str,
    expected_members: tuple[tuple[bool, Value], ...],
    actual_members: Sequence[Value],
    ctx: CanAssignContext,
) -> CanAssign | None:
    def _match_member(expected: Value, actual: Value) -> CanAssign:
        actual = _widen_typevartuple_inferred_value(actual)
        return has_relation(expected, actual, Relation.ASSIGNABLE, ctx)

    return _match_typevartuple_members(
        expected_members=expected_members,
        actual_members=actual_members,
        match_member=_match_member,
        incompatible_message=lambda _index: f"type of parameter {param_name!r} is incompatible",
        length_error=f"parameter {param_name!r} is not accepted",
    )


def _match_typevartuple_members(
    *,
    expected_members: tuple[tuple[bool, Value], ...],
    actual_members: Sequence[Value],
    match_member: Callable[[Value, Value], CanAssign],
    incompatible_message: Callable[[int], str],
    length_error: str,
) -> CanAssign | None:
    tv_entries = [
        (i, member)
        for i, (is_many, member) in enumerate(expected_members)
        if is_many and isinstance(member, TypeVarTupleValue)
    ]
    if len(tv_entries) != 1:
        return None
    if any(
        is_many
        for i, (is_many, _member) in enumerate(expected_members)
        if i != tv_entries[0][0]
    ):
        return None

    marker_index, marker_member = tv_entries[0]
    prefix = marker_index
    suffix = len(expected_members) - marker_index - 1
    if len(actual_members) < prefix + suffix:
        return CanAssignError(length_error)

    bounds_maps: list[BoundsMap] = []
    for i in range(prefix):
        tv_map = match_member(expected_members[i][1], actual_members[i])
        if isinstance(tv_map, CanAssignError):
            return CanAssignError(incompatible_message(i), [tv_map])
        bounds_maps.append(tv_map)

    for i in range(1, suffix + 1):
        actual_index = len(actual_members) - i
        tv_map = match_member(expected_members[-i][1], actual_members[actual_index])
        if isinstance(tv_map, CanAssignError):
            return CanAssignError(incompatible_message(actual_index), [tv_map])
        bounds_maps.append(tv_map)

    middle_start = prefix
    middle_end = len(actual_members) - suffix
    captured = SequenceValue(
        tuple,
        [
            (False, _widen_typevartuple_inferred_value(member))
            for member in actual_members[middle_start:middle_end]
        ],
    )
    bounds_maps.append(
        {
            marker_member.typevar_tuple_param: [
                LowerBound(marker_member.typevar_tuple_param, captured)
            ]
        }
    )
    return unify_bounds_maps(bounds_maps)


def _contains_typevartuple(value: Value) -> bool:
    return any(isinstance(subval, TypeVarTupleValue) for subval in value.walk_values())


def _extract_var_positional_members(
    annotation: Value,
) -> tuple[tuple[bool, Value], ...] | None:
    if isinstance(annotation, AnnotatedValue):
        annotation = annotation.value
    if isinstance(annotation, TypeVarTupleValue):
        return ((True, annotation),)
    if isinstance(annotation, TypeVarTupleBindingValue):
        return annotation.binding
    annotation = replace_known_sequence_value(annotation)
    if isinstance(annotation, SequenceValue) and annotation.typ is tuple:
        return annotation.members
    if (
        isinstance(annotation, GenericValue)
        and annotation.typ is tuple
        and len(annotation.args) == 1
    ):
        return ((True, annotation.args[0]),)
    if (
        isinstance(annotation, PartialValue)
        and annotation.operation is PartialValueOperation.SUBSCRIPT
        and isinstance(annotation.root, KnownValue)
        and is_instance_of_typing_name(annotation.root.val, "Unpack")
        and len(annotation.members) == 1
    ):
        inner = replace_known_sequence_value(annotation.members[0])
        if isinstance(inner, SequenceValue) and inner.typ is tuple:
            return inner.members
        if isinstance(inner, TypeVarTupleBindingValue):
            return inner.binding
        if isinstance(inner, TypeVarTupleValue):
            return ((True, inner),)
        if (
            isinstance(inner, GenericValue)
            and inner.typ is tuple
            and len(inner.args) == 1
        ):
            return ((True, inner.args[0]),)
    if (
        isinstance(annotation, PartialValue)
        and annotation.operation is PartialValueOperation.UNPACK
    ):
        inner = replace_known_sequence_value(annotation.root)
        if isinstance(inner, SequenceValue) and inner.typ is tuple:
            return inner.members
        if isinstance(inner, TypeVarTupleBindingValue):
            return inner.binding
        if isinstance(inner, TypeVarTupleValue):
            return ((True, inner),)
        if (
            isinstance(inner, GenericValue)
            and inner.typ is tuple
            and len(inner.args) == 1
        ):
            return ((True, inner.args[0]),)
    return None


def _signature_has_standalone_typevartuple_param(sig: ConcreteSignature) -> bool:
    if isinstance(sig, OverloadedSignature):
        return any(
            _signature_has_standalone_typevartuple_param(overload)
            for overload in sig.signatures
        )
    return any(
        isinstance(param.annotation, TypeVarTupleValue)
        for param in sig.parameters.values()
    )


def _should_skip_typevartuple_substitution(annotation: Value) -> bool:
    if isinstance(annotation, CallableValue):
        return _signature_has_standalone_typevartuple_param(annotation.signature)
    if isinstance(annotation, InputSigValue):
        input_sig = annotation.input_sig
        if isinstance(input_sig, FullSignature):
            return _signature_has_standalone_typevartuple_param(input_sig.sig)
    return False


def _is_ellipsis_style_any(value: Value) -> bool:
    return isinstance(value, AnyValue) and value.source is AnySource.ellipsis_callable


def mark_ellipsis_style_any_tail_parameters(
    params: Sequence[SigParameter],
) -> list[SigParameter]:
    """Mark ``*args: Any, **kwargs: Any`` tails as gradual-call tails.

    We encode this with ``AnySource.ellipsis_callable`` so it remains distinct
    from tails that become ``Any`` only after TypeVar substitution.
    """

    marked = list(params)
    var_pos_index: int | None = None
    var_kw_index: int | None = None
    for i, param in enumerate(marked):
        if param.kind is ParameterKind.VAR_POSITIONAL:
            var_pos_index = i
        elif param.kind is ParameterKind.VAR_KEYWORD:
            var_kw_index = i
    if var_pos_index is None or var_kw_index is None:
        return marked

    var_pos = marked[var_pos_index]
    var_kw = marked[var_kw_index]
    if not (
        _is_any_var_positional_annotation(var_pos.get_annotation())
        and _is_any_var_keyword_annotation(var_kw.get_annotation())
    ):
        return marked

    marker = AnyValue(AnySource.ellipsis_callable)
    marked[var_pos_index] = replace(var_pos, annotation=GenericValue(tuple, [marker]))
    marked[var_kw_index] = replace(
        var_kw, annotation=GenericValue(dict, [TypedValue(str), marker])
    )
    return marked


def _is_ellipsis_style_var_positional(param: SigParameter) -> bool:
    annotation = param.get_annotation()
    return (
        param.kind is ParameterKind.VAR_POSITIONAL
        and isinstance(annotation, GenericValue)
        and annotation.typ is tuple
        and len(annotation.args) == 1
        and _is_ellipsis_style_any(annotation.args[0])
    )


def _is_ellipsis_style_var_keyword(param: SigParameter) -> bool:
    annotation = param.get_annotation()
    return (
        param.kind is ParameterKind.VAR_KEYWORD
        and isinstance(annotation, GenericValue)
        and annotation.typ is dict
        and len(annotation.args) == 2
        and annotation.args[0] == TypedValue(str)
        and _is_ellipsis_style_any(annotation.args[1])
    )


def _is_unannotated_any(value: Value) -> bool:
    return isinstance(value, AnyValue) and value.source is AnySource.unannotated


def _is_unannotated_any_var_positional(annotation: Value) -> bool:
    return _is_unannotated_any(annotation) or (
        isinstance(annotation, GenericValue)
        and annotation.typ is tuple
        and len(annotation.args) == 1
        and _is_unannotated_any(annotation.args[0])
    )


def _is_unannotated_any_var_keyword(annotation: Value) -> bool:
    return _is_unannotated_any(annotation) or (
        isinstance(annotation, GenericValue)
        and annotation.typ is dict
        and len(annotation.args) == 2
        and annotation.args[0] == TypedValue(str)
        and _is_unannotated_any(annotation.args[1])
    )


def _is_any_var_positional_annotation(annotation: Value) -> bool:
    return isinstance(annotation, AnyValue) or (
        isinstance(annotation, GenericValue)
        and annotation.typ is tuple
        and len(annotation.args) == 1
        and isinstance(annotation.args[0], AnyValue)
    )


def _is_any_var_keyword_annotation(annotation: Value) -> bool:
    return isinstance(annotation, AnyValue) or (
        isinstance(annotation, GenericValue)
        and annotation.typ is dict
        and len(annotation.args) == 2
        and annotation.args[0] == TypedValue(str)
        and isinstance(annotation.args[1], AnyValue)
    )


def _has_ellipsis_style_tail(signature: ConcreteSignature) -> bool:
    if not isinstance(signature, Signature):
        return False
    args = signature.get_param_of_kind(ParameterKind.VAR_POSITIONAL)
    kwargs = signature.get_param_of_kind(ParameterKind.VAR_KEYWORD)
    return (
        args is not None
        and kwargs is not None
        and (
            (
                _is_ellipsis_style_var_positional(args)
                and _is_ellipsis_style_var_keyword(kwargs)
            )
            or (
                _is_unannotated_any_var_positional(args.get_annotation())
                and _is_unannotated_any_var_keyword(kwargs.get_annotation())
            )
        )
    )


def signatures_have_relation(
    left: ConcreteSignature, right: ConcreteSignature, relation_ctx: RelationContext
) -> CanAssign:
    if isinstance(left, OverloadedSignature):
        # A signature can be assigned if it can be assigned to all the component signatures.
        bounds_maps = []
        for sig in left.signatures:
            can_assign = signatures_have_relation(sig, right, relation_ctx)
            if isinstance(can_assign, CanAssignError):
                return CanAssignError(
                    f"{right} is not {relation_ctx.relation.description} overload {sig}",
                    [can_assign],
                )
            bounds_maps.append(can_assign)
        return unify_bounds_maps(bounds_maps)
    if isinstance(right, OverloadedSignature):
        # An overloaded signature can be assigned if any of the component signatures
        # can be assigned. Preserve all successful bounds maps so later TypeVar solving
        # can use constraints from other arguments to choose among viable overloads.
        errors = []
        bounds_maps = []
        for sig in right.signatures:
            can_assign = signatures_have_relation(left, sig, relation_ctx)
            if isinstance(can_assign, CanAssignError):
                errors.append(
                    CanAssignError(f"overload {sig} is incompatible", [can_assign])
                )
            else:
                bounds_maps.append(can_assign)
        if bounds_maps:
            return (
                bounds_maps[0]
                if len(bounds_maps) == 1
                else intersect_bounds_maps(bounds_maps)
            )
        return CanAssignError("overloaded function is incompatible", errors)

    left = left.freshen_typevars_for_inference()
    right = right.freshen_typevars_for_inference()

    # Callable[..., Any] is compatible with an asynq callable too.
    if (
        left.is_asynq
        and not right.is_asynq
        and not any(
            param.kind is ParameterKind.ELLIPSIS for param in right.parameters.values()
        )
    ):
        return CanAssignError("callable is not asynq")

    my_kwargs = left.get_param_of_kind(ParameterKind.VAR_KEYWORD)
    their_kwargs = right.get_param_of_kind(ParameterKind.VAR_KEYWORD)
    their_ellipsis = right.get_param_of_kind(ParameterKind.ELLIPSIS)
    my_kwargs_annotation = my_kwargs.get_annotation() if my_kwargs is not None else None
    if isinstance(my_kwargs_annotation, TypedDictValue):
        accepts_arbitrary_keywords = (
            their_kwargs is not None
            or their_ellipsis is not None
            or right.get_param_of_kind(ParameterKind.PARAM_SPEC) is not None
        )
        if (
            my_kwargs_annotation.extra_keys is not NO_RETURN_VALUE
            and not accepts_arbitrary_keywords
        ):
            return CanAssignError(
                f"{right} does not accept arbitrary keyword arguments"
            )
    left = left._expand_typed_dict_kwargs()
    right = right._expand_typed_dict_kwargs()

    their_return = right.return_value
    my_return = left.return_value
    return_tv_map = has_relation_from_ctx(my_return, their_return, relation_ctx)
    if isinstance(return_tv_map, CanAssignError):
        return CanAssignError("return annotation is not compatible", [return_tv_map])

    typevartuple_tv_map = _try_typevartuple_callable_relation(left, right, relation_ctx)
    if typevartuple_tv_map is not None:
        if isinstance(typevartuple_tv_map, CanAssignError):
            return typevartuple_tv_map
        return unify_bounds_maps([return_tv_map, typevartuple_tv_map])

    tv_maps = [return_tv_map]
    left_has_ellipsis_style_tail = _has_ellipsis_style_tail(left)
    right_has_ellipsis_style_tail = _has_ellipsis_style_tail(right)
    their_params = list(right.parameters.values())
    their_args = right.get_param_of_kind(ParameterKind.VAR_POSITIONAL)
    if their_args is not None:
        their_args_index = their_params.index(their_args)
        args_annotation = their_args.get_annotation()
    else:
        their_args_index = -1
        args_annotation = None
    their_kwargs = right.get_param_of_kind(ParameterKind.VAR_KEYWORD)
    if their_kwargs is not None:
        kwargs_annotation = their_kwargs.get_annotation()
    else:
        kwargs_annotation = None
    their_ellipsis = right.get_param_of_kind(ParameterKind.ELLIPSIS)
    their_paramspec = right.get_param_of_kind(ParameterKind.PARAM_SPEC)
    right_has_anysig_paramspec = (
        their_paramspec is not None
        and isinstance(their_paramspec.get_annotation(), InputSigValue)
        and isinstance(assert_input_sig(their_paramspec.get_annotation()), AnySig)
    )
    if (
        their_ellipsis is not None
        or right_has_anysig_paramspec
        or right_has_ellipsis_style_tail
    ):
        args_annotation = kwargs_annotation = AnyValue(AnySource.ellipsis_callable)
    consumed_positional = set()
    consumed_required_pos_only = set()
    consumed_keyword = set()
    consumed_paramspec = False
    for i, my_param in enumerate(left.parameters.values()):
        my_annotation = my_param.get_annotation()
        if my_param.kind is ParameterKind.POSITIONAL_ONLY:
            if i < len(their_params) and their_params[i].kind in (
                ParameterKind.POSITIONAL_ONLY,
                ParameterKind.POSITIONAL_OR_KEYWORD,
            ):
                if my_param.default is not None and their_params[i].default is None:
                    return CanAssignError(
                        f"positional-only param {my_param.name!r} has no default"
                    )

                their_annotation = their_params[i].get_annotation()
                tv_map = has_relation_from_ctx(
                    their_annotation, my_annotation, relation_ctx
                )
                if isinstance(tv_map, CanAssignError):
                    return CanAssignError(
                        "type of positional-only parameter"
                        f" {my_param.name!r} is incompatible",
                        [tv_map],
                    )
                tv_maps.append(tv_map)
                consumed_positional.add(their_params[i].name)
                if their_params[i].default is None:
                    consumed_required_pos_only.add(their_params[i].name)
            elif args_annotation is not None:
                new_tv_maps = has_relation_var_positional(
                    my_param, args_annotation, i - their_args_index, relation_ctx
                )
                if isinstance(new_tv_maps, CanAssignError):
                    return new_tv_maps
                tv_maps += new_tv_maps
            else:
                return CanAssignError(f"positional-only parameter {i} is not accepted")
        elif my_param.kind is ParameterKind.POSITIONAL_OR_KEYWORD:
            if (
                i < len(their_params)
                and their_params[i].kind is ParameterKind.POSITIONAL_OR_KEYWORD
            ):
                if my_param.name != their_params[i].name:
                    return CanAssignError(
                        f"param name {their_params[i].name!r} does not match"
                        f" {my_param.name!r}"
                    )
                if my_param.default is not None and their_params[i].default is None:
                    return CanAssignError(f"param {my_param.name!r} has no default")
                their_annotation = their_params[i].get_annotation()
                tv_map = has_relation_from_ctx(
                    their_annotation, my_annotation, relation_ctx
                )
                if isinstance(tv_map, CanAssignError):
                    return CanAssignError(
                        f"type of parameter {my_param.name!r} is incompatible", [tv_map]
                    )
                tv_maps.append(tv_map)
                consumed_positional.add(their_params[i].name)
                consumed_keyword.add(their_params[i].name)
            elif (
                i < len(their_params)
                and their_params[i].kind is ParameterKind.POSITIONAL_ONLY
            ):
                return CanAssignError(
                    f"parameter {my_param.name!r} is not accepted as a keyword argument"
                )
            elif args_annotation is not None and kwargs_annotation is not None:
                new_tv_maps = has_relation_var_positional(
                    my_param, args_annotation, i - their_args_index, relation_ctx
                )
                if isinstance(new_tv_maps, CanAssignError):
                    return new_tv_maps
                tv_maps += new_tv_maps
                new_tv_maps = has_relation_var_keyword(
                    my_param, kwargs_annotation, relation_ctx
                )
                if isinstance(new_tv_maps, CanAssignError):
                    return new_tv_maps
                tv_maps += new_tv_maps
            else:
                return CanAssignError(f"parameter {my_param.name!r} is not accepted")
        elif my_param.kind is ParameterKind.KEYWORD_ONLY:
            their_param = right.parameters.get(my_param.name)
            if their_param is not None and their_param.kind in (
                ParameterKind.POSITIONAL_OR_KEYWORD,
                ParameterKind.KEYWORD_ONLY,
            ):
                if my_param.default is not None and their_param.default is None:
                    return CanAssignError(
                        f"keyword-only param {my_param.name!r} has no default"
                    )
                their_annotation = their_param.get_annotation()
                tv_map = has_relation_from_ctx(
                    their_annotation, my_annotation, relation_ctx
                )
                if isinstance(tv_map, CanAssignError):
                    return CanAssignError(
                        f"type of parameter {my_param.name!r} is incompatible", [tv_map]
                    )
                tv_maps.append(tv_map)
                consumed_keyword.add(their_param.name)
            elif kwargs_annotation is not None:
                new_tv_maps = has_relation_var_keyword(
                    my_param, kwargs_annotation, relation_ctx
                )
                if isinstance(new_tv_maps, CanAssignError):
                    return new_tv_maps
                tv_maps += new_tv_maps
            else:
                return CanAssignError(f"parameter {my_param.name!r} is not accepted")
        elif my_param.kind is ParameterKind.VAR_POSITIONAL:
            if left_has_ellipsis_style_tail and _is_any_var_positional_annotation(
                my_annotation
            ):
                consumed_paramspec = True
                continue
            if args_annotation is None:
                return CanAssignError("*args are not accepted")
            tv_map = has_relation_from_ctx(args_annotation, my_annotation, relation_ctx)
            if isinstance(tv_map, CanAssignError):
                return CanAssignError("type of *args is incompatible", [tv_map])
            tv_maps.append(tv_map)
            extra_positional = [
                param
                for param in their_params
                if param.name not in consumed_positional
                and param.kind
                in (ParameterKind.POSITIONAL_ONLY, ParameterKind.POSITIONAL_OR_KEYWORD)
            ]
            for extra_param in extra_positional:
                tv_map = has_relation_from_ctx(
                    extra_param.get_annotation(), my_annotation, relation_ctx
                )
                if isinstance(tv_map, CanAssignError):
                    return CanAssignError(
                        f"type of param {extra_param.name!r} is incompatible"
                        " with *args type",
                        [tv_map],
                    )
                tv_maps.append(tv_map)
        elif my_param.kind is ParameterKind.VAR_KEYWORD:
            if left_has_ellipsis_style_tail and _is_any_var_keyword_annotation(
                my_annotation
            ):
                consumed_paramspec = True
                continue
            if kwargs_annotation is None:
                return CanAssignError("**kwargs are not accepted")
            my_kwargs_value = _get_var_keyword_value_type(my_annotation, relation_ctx)
            their_kwargs_value = _get_var_keyword_value_type(
                kwargs_annotation, relation_ctx
            )
            if my_kwargs_value is not None and their_kwargs_value is not None:
                tv_map = has_relation_from_ctx(
                    their_kwargs_value, my_kwargs_value, relation_ctx
                )
            else:
                tv_map = has_relation_from_ctx(
                    kwargs_annotation, my_annotation, relation_ctx
                )
            if isinstance(tv_map, CanAssignError):
                return CanAssignError("type of **kwargs is incompatible", [tv_map])
            tv_maps.append(tv_map)
            extra_keyword = [
                param
                for param in their_params
                if param.name not in consumed_keyword
                and param.kind
                in (ParameterKind.KEYWORD_ONLY, ParameterKind.POSITIONAL_OR_KEYWORD)
                and param.name not in consumed_required_pos_only
            ]
            for extra_param in extra_keyword:
                if my_kwargs_value is not None:
                    tv_map = has_relation_from_ctx(
                        extra_param.get_annotation(), my_kwargs_value, relation_ctx
                    )
                else:
                    tv_map = has_relation_from_ctx(
                        extra_param.get_annotation(), my_annotation, relation_ctx
                    )
                if isinstance(tv_map, CanAssignError):
                    return CanAssignError(
                        f"type of param {extra_param.name!r} is incompatible"
                        " with **kwargs type",
                        [tv_map],
                    )
                tv_maps.append(tv_map)
        elif my_param.kind is ParameterKind.PARAM_SPEC:
            remaining = [
                param
                for param in right.parameters.values()
                if param.name not in consumed_positional
                and param.name not in consumed_keyword
            ]
            new_sig = Signature.make(remaining)
            my_annotation = assert_input_sig(my_annotation)
            if isinstance(my_annotation, AnySig):
                # Concatenate[...,] uses AnySig to represent the open-ended tail.
                consumed_paramspec = True
                continue
            if not isinstance(my_annotation, ParamSpecParam):
                return CanAssignError(f"invalid ParamSpec annotation {my_annotation!r}")
            tv_maps.append(
                {
                    my_annotation: [
                        LowerBound(my_annotation, InputSigValue(FullSignature(new_sig)))
                    ]
                }
            )
            consumed_paramspec = True
        elif my_param.kind is ParameterKind.ELLIPSIS:
            if (
                relation_ctx.relation is Relation.ASSIGNABLE
                or their_ellipsis is not None
            ):
                consumed_paramspec = True
            elif relation_ctx.relation is Relation.SUBTYPE:
                return CanAssignError(
                    f"{left} accepts arbitrary arguments but {right} does not"
                )
            elif relation_ctx.relation in (Relation.CONSISTENT, Relation.EQUIVALENT):
                raise RuntimeError(
                    "unexpected relation for signature compatibility check"
                )
            else:
                assert_never(relation_ctx.relation)
        else:
            return CanAssignError(f"unsupported parameter kind {my_param.kind!r}")

    if not consumed_paramspec:
        for param in their_params:
            if (
                param.kind is ParameterKind.VAR_POSITIONAL
                or param.kind is ParameterKind.VAR_KEYWORD
            ):
                continue  # ok if they have extra *args or **kwargs
            elif param.default is not None:
                continue
            elif param.kind is ParameterKind.POSITIONAL_ONLY:
                if param.name not in consumed_positional:
                    return CanAssignError(
                        f"takes extra positional-only parameter {param.name!r}"
                    )
            elif param.kind is ParameterKind.POSITIONAL_OR_KEYWORD:
                if (
                    param.name not in consumed_positional
                    and param.name not in consumed_keyword
                ):
                    return CanAssignError(f"takes extra parameter {param.name!r}")
            elif param.kind is ParameterKind.KEYWORD_ONLY:
                if param.name not in consumed_keyword:
                    return CanAssignError(f"takes extra parameter {param.name!r}")
            elif param.kind is ParameterKind.PARAM_SPEC:
                return CanAssignError(f"takes extra ParamSpec {param!r}")
            elif param.kind is ParameterKind.ELLIPSIS:
                match relation_ctx.relation:
                    case Relation.SUBTYPE:
                        return CanAssignError(
                            f"{left} does not accept arbitrary arguments but {right} does"
                        )
                    case Relation.ASSIGNABLE:
                        continue
                    case Relation.EQUIVALENT | Relation.CONSISTENT:
                        raise ValueError(
                            "unexpected relation for signature compatibility check"
                        )
                    case _:
                        assert_never(relation_ctx.relation)
            else:
                assert_never(param.kind)

    return unify_bounds_maps(tv_maps)


def has_relation_var_positional(
    my_param: SigParameter,
    args_annotation: Value,
    idx: int,
    relation_ctx: RelationContext,
) -> list[BoundsMap] | CanAssignError:
    my_annotation = my_param.get_annotation()
    if isinstance(args_annotation, SequenceValue):
        members = args_annotation.get_member_sequence()
        if members is not None:
            length = len(members)
            if idx >= length:
                return CanAssignError(
                    f"parameter {my_param.name!r} is not accepted;"
                    f" {args_annotation} only accepts {length} values"
                )
            their_annotation = members[idx]
            can_assign = has_relation_from_ctx(
                their_annotation, my_annotation, relation_ctx
            )
            if isinstance(can_assign, CanAssignError):
                return CanAssignError(
                    f"type of parameter {my_param.name!r} is incompatible:"
                    f" *args[{idx}] type is incompatible",
                    [can_assign],
                )
            return [can_assign]

    iterable_arg = relations.is_iterable(
        args_annotation, relation_ctx.relation, relation_ctx.ctx
    )
    if isinstance(iterable_arg, CanAssignError):
        return CanAssignError(
            f"{args_annotation} is not an iterable type", [iterable_arg]
        )
    bounds_map = has_relation_from_ctx(iterable_arg, my_annotation, relation_ctx)
    if isinstance(bounds_map, CanAssignError):
        return CanAssignError(
            f"type of parameter {my_param.name!r} is incompatible: "
            "*args type is incompatible",
            [bounds_map],
        )
    return [bounds_map]


def has_relation_var_keyword(
    my_param: SigParameter, kwargs_annotation: Value, relation_ctx: RelationContext
) -> list[BoundsMap] | CanAssignError:
    my_annotation = my_param.get_annotation()
    bounds_maps = []
    if isinstance(kwargs_annotation, TypedDictValue):
        if my_param.name not in kwargs_annotation.items:
            return CanAssignError(
                f"parameter {my_param.name!r} is not accepted by {kwargs_annotation}"
            )
        their_annotation = kwargs_annotation.items[my_param.name].typ
        can_assign = has_relation_from_ctx(
            their_annotation, my_annotation, relation_ctx
        )
        if isinstance(can_assign, CanAssignError):
            return CanAssignError(
                f"type of parameter {my_param.name!r} is incompatible:"
                f" *kwargs[{my_param.name!r}] type is incompatible",
                [can_assign],
            )
        bounds_maps.append(can_assign)
    else:
        mapping_tv_map = relations.get_tv_map_from_ctx(
            MappingValue,
            kwargs_annotation,
            relation_ctx.with_inferables((KParam, VParam)),
        )
        if isinstance(mapping_tv_map, CanAssignError):
            return CanAssignError(
                f"{kwargs_annotation} is not a mapping type", [mapping_tv_map]
            )
        key_arg = mapping_tv_map.get_typevar(
            KParam, AnyValue(AnySource.generic_argument)
        )
        can_assign = has_relation_from_ctx(
            key_arg, KnownValue(my_param.name), relation_ctx
        )
        if isinstance(can_assign, CanAssignError):
            return CanAssignError(
                f"parameter {my_param.name!r} is not accepted by **kwargs type",
                [can_assign],
            )
        bounds_maps.append(can_assign)
        value_arg = mapping_tv_map.get_typevar(
            VParam, AnyValue(AnySource.generic_argument)
        )
        can_assign = has_relation_from_ctx(value_arg, my_annotation, relation_ctx)
        if isinstance(can_assign, CanAssignError):
            return CanAssignError(
                f"type of parameter {my_param.name!r} is incompatible: **kwargs"
                " type is incompatible",
                [can_assign],
            )
        bounds_maps.append(can_assign)
    return bounds_maps


def _get_var_keyword_value_type(
    annotation: Value, relation_ctx: RelationContext
) -> Value | None:
    if isinstance(annotation, TypedDictValue):
        return None
    mapping_tv_map = relations.get_tv_map_from_ctx(
        MappingValue, annotation, relation_ctx.with_inferables((KParam, VParam))
    )
    if isinstance(mapping_tv_map, CanAssignError):
        return None
    return mapping_tv_map.get_typevar(VParam, AnyValue(AnySource.generic_argument))
