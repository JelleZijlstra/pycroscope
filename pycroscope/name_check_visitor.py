"""

The core of the pycroscope type checker.

:class:`NameCheckVisitor` is the AST visitor that powers pycroscope's
type inference. It is the central object that invokes other parts of
the system.

"""

import abc
import ast
import asyncio
import builtins
import collections
import collections.abc
import contextlib
import dataclasses
import enum
import inspect
import itertools
import logging
import operator
import os
import pickle
import sys
import time
import traceback
import types
import typing
from abc import abstractmethod
from argparse import SUPPRESS, ArgumentParser
from collections.abc import Callable, Container, Generator, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from dataclasses import replace as dataclass_replace
from functools import partial
from itertools import chain
from pathlib import Path
from types import GenericAlias
from typing import (
    Annotated,
    Any,
    ClassVar,
    Literal,
    Optional,
    TypeGuard,
    TypeVar,
    Union,
    get_args,
    get_origin,
)
from unittest.mock import ANY

import typeshed_client
import typing_extensions
from typing_extensions import Protocol, Sentinel, assert_never, is_typeddict

from . import attributes, format_strings, importer, node_visitor, type_evaluation
from . import dataclass as dataclass_helpers
from .analysis_lib import (
    get_attribute_path,
    get_subclasses_recursively,
    is_cython_class,
    object_from_string,
    override,
    set_inferred_value,
)
from .annotated_types import Ge, Gt, Le, Lt
from .annotations import (
    AnnotationExpr,
    Context,
    DefaultContext,
    Qualifier,
    SyntheticEvaluator,
    annotation_expr_from_annotations,
    annotation_expr_from_ast,
    annotation_expr_from_runtime,
    annotation_expr_from_value,
    has_invalid_paramspec_usage,
    is_context_manager_type,
    is_instance_of_typing_name,
    is_typevarlike,
    is_typing_name,
    make_type_param,
    make_type_param_from_value,
    normalize_paramspec_generic_args,
    specialize_type_alias_value,
    type_from_value,
    type_generic_args_from_members,
    value_from_ast,
)

if sys.version_info >= (3, 12):
    from .annotations import has_invalid_typevar_default_kind
from .arg_spec import (
    ArgSpecCache,
    IgnoredCallees,
    UnwrapClass,
    is_asynq_asyncio_method,
    is_dot_asynq_function,
)
from .asynq_checker import AsynqChecker
from .boolability import Boolability, get_boolability
from .checker import Checker, CheckerAttrContext
from .error_code import Error, ErrorCode
from .extensions import (
    AsynqCallable,
    ParameterTypeGuard,
    assert_error,
    evaluated,
    overload,
    patch_typing_overload,
    real_overload,
)
from .extensions import reveal_type as runtime_reveal_type
from .find_unused import UnusedObjectFinder, is_marked_used, used
from .functions import (
    IMPLICIT_CLASSMETHODS,
    AsyncFunctionKind,
    AsyncProxyDecorators,
    AsynqDecorators,
    DecoratorValues,
    FunctionDecorator,
    FunctionDefNode,
    FunctionInfo,
    FunctionNode,
    FunctionResult,
    GeneratorValue,
    ParamInfo,
    ReturnParam,
    SendParam,
    YieldParam,
    compute_parameters,
    compute_value_of_function,
)
from .input_sig import InputSigValue
from .maybe_asynq import asynq, qcore
from .options import (
    BooleanOption,
    ConcatenatedOption,
    ConfigOption,
    IntegerOption,
    InvalidConfigOption,
    Options,
    PyObjectSequenceOption,
    StringSequenceOption,
    add_arguments,
)
from .patma import PatmaVisitor
from .predicates import EqualsPredicate, InPredicate
from .reexport import ImplicitReexportTracker
from .relations import (
    Relation,
    RelationContext,
    check_hashability,
    get_tv_map,
    has_relation,
    intersect_multi,
    intersect_values,
    is_equivalent,
    is_subtype,
)
from .safe import (
    hasattr_static,
    is_dataclass_type,
    is_deprecated_decorator,
    is_hashable,
    is_namedtuple_class,
    is_private_module_member_name,
    is_typing_name,
    safe_getattr,
    safe_hasattr,
    safe_isinstance,
    safe_issubclass,
)
from .shared_options import (
    EnforceNoUnused,
    EnforceNoUnusedAttributes,
    EnforceNoUnusedCallPatterns,
    ImportPaths,
    Paths,
)
from .signature import (
    ANY_SIGNATURE,
    ARGS,
    KWARGS,
    Argument,
    BoundMethodSignature,
    CheckCallContext,
    ConcreteSignature,
    InvalidSignature,
    MaybeSignature,
    OverloadedSignature,
    ParameterKind,
    Signature,
    SigParameter,
    promote_constructor_type_arg,
)
from .stacked_scopes import (
    EMPTY_ORIGIN,
    FALSY_CONSTRAINT,
    LEAVES_LOOP,
    LEAVES_SCOPE,
    NULL_CONSTRAINT,
    TRUTHY_CONSTRAINT,
    AbstractConstraint,
    AndConstraint,
    Composite,
    CompositeIndex,
    Constraint,
    ConstraintType,
    DeferredAssignment,
    EquivalentConstraint,
    FunctionScope,
    ModuleScope,
    OrConstraint,
    PredicateProvider,
    Scope,
    ScopeType,
    StackedScopes,
    SubScope,
    TypeOfConstraint,
    Varname,
    VarnameOrigin,
    VarnameWithOrigin,
    VisitorState,
    annotate_with_constraint,
    constrain_value,
    extract_constraints,
)
from .suggested_type import (
    CallArgs,
    display_suggested_type,
    prepare_type,
    should_suggest_type,
)
from .type_object import (
    AttributePolicy,
    NamedTupleField,
    TypeObject,
    TypeObjectAttribute,
    can_assign_to_base_callable,
    class_key_from_value,
    class_keys_match,
    direct_bases_from_values,
    get_mro,
    is_compatible_attribute,
    is_definitely_class_object_value,
    is_nonmethod_descriptor,
    iter_base_type_objects,
    lookup_declared_symbol_with_owner,
    receiver_key_from_value,
    typevar_map_from_generic_args,
)
from .type_params import (
    ActiveTypeParams,
    TypeParamIdentity,
    find_incompatible_callable_type_param_variances,
    infer_type_param_variances_from_class_api,
)
from .typeshed import TypeshedFinder
from .value import (
    NO_RETURN_VALUE,
    SYS_IMPLEMENTATION_NAME_EXTENSION,
    SYS_IMPLEMENTATION_VERSION_EXTENSION,
    SYS_PLATFORM_EXTENSION,
    SYS_VERSION_INFO_EXTENSION,
    UNINITIALIZED_VALUE,
    VOID,
    AliasOwner,
    AlwaysPresentExtension,
    AnnotatedValue,
    AnySource,
    AnyValue,
    AssertErrorExtension,
    AsyncTaskIncompleteValue,
    CallableValue,
    CanAssign,
    CanAssignError,
    ClassKey,
    ClassOwner,
    ClassSymbol,
    ConstraintExtension,
    CustomCheckExtension,
    DataclassFieldInfo,
    DataclassInfo,
    DataclassTransformDecoratorExtension,
    DataclassTransformExtension,
    DataclassTransformInfo,
    DefiniteValueExtension,
    DeprecatedExtension,
    DictIncompleteValue,
    FunctionOwner,
    GenericBases,
    GenericValue,
    IntersectionValue,
    KnownValue,
    KnownValueWithTypeVars,
    KVPair,
    MultiValuedValue,
    NewTypeValue,
    NoReturnConstraintExtension,
    NotValue,
    OverlapMode,
    ParamSpecArgsValue,
    ParamSpecKwargsValue,
    ParamSpecParam,
    PartialCallValue,
    PartialValue,
    PartialValueOperation,
    PredicateValue,
    PropertyAccessKind,
    PropertyInfo,
    ReferencingValue,
    RuntimeEnvironment,
    RuntimeEnvironmentExtension,
    SelfOwnerExtension,
    SequenceValue,
    SimpleType,
    SkipDeprecatedExtension,
    SubclassValue,
    SyntheticClassObjectValue,
    SyntheticModuleValue,
    SyntheticTypeFormValue,
    TypeAlias,
    TypeAliasValue,
    TypedDictEntry,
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
    Value,
    Variance,
    annotate_value,
    bound_self_type_from_class_key,
    class_owner_from_key,
    class_owner_from_qualname,
    concrete_values_from_iterable,
    flatten_values,
    get_self_param,
    get_type_alias_root,
    get_type_param_variance,
    get_typevartuple_members,
    is_async_iterable,
    is_iterable,
    is_property_initializer,
    is_union,
    iter_type_params_in_value,
    iter_typevar_map_items,
    kv_pairs_from_mapping,
    make_coro_type,
    replace_fallback,
    replace_known_sequence_value,
    stringify_object,
    tuple_members_from_value,
    type_param_to_value,
    unannotate,
    unannotate_value,
    unite_and_simplify,
    unite_values,
    unpack_values,
)
from .yield_checker import YieldChecker

if sys.version_info >= (3, 14):
    from string.templatelib import Interpolation, Template

_UNSET = object()

_AST_TYPE_ALIAS = getattr(ast, "TypeAlias", None)
_AST_COALESCE = getattr(ast, "Coalesce", None)

_TValueResult = TypeVar("_TValueResult")

if sys.version_info >= (3, 11):
    TryNode = ast.Try | ast.TryStar
else:  # pragma: no cover
    TryNode = ast.Try

if sys.version_info >= (3, 12):
    TypeAliasTypeVal = TypedValue(typing.TypeAliasType) | TypedValue(
        typing_extensions.TypeAliasType
    )
else:
    TypeAliasTypeVal = TypedValue(typing_extensions.TypeAliasType)
NewTypeVal = TypedValue(typing.NewType)

TYPE_CHECKING_MODULES: frozenset[str] = frozenset({"typing", "typing_extensions"})


def _strip_predicate_intersection(value: Value) -> Value:
    """Remove predicate-only refinements when invoking runtime dunder methods."""
    if not isinstance(value, IntersectionValue):
        return value
    vals = [subval for subval in value.vals if not isinstance(subval, PredicateValue)]
    if not vals or len(vals) == len(value.vals):
        return value
    if len(vals) == 1:
        return vals[0]
    return IntersectionValue(tuple(vals))


def _consistent_value_result(
    value: Value,
    evaluator: Callable[[Value], _TValueResult | None],
    *,
    ignore_none: bool = False,
) -> _TValueResult | None:
    value = replace_fallback(value)
    if isinstance(value, (MultiValuedValue, IntersectionValue)):
        results: list[object | None] = []
        for subval in value.vals:
            result = _consistent_value_result(
                subval, evaluator, ignore_none=ignore_none
            )
            if result is None and ignore_none:
                continue
            if not any(existing == result for existing in results):
                results.append(result)
        if len(results) == 1:
            return typing.cast("_TValueResult | None", results[0])
        return None
    return evaluator(value)


def _drop_uninitialized_value(value: Value) -> Value:
    if value is UNINITIALIZED_VALUE:
        return value
    if isinstance(value, AnnotatedValue):
        inner = _drop_uninitialized_value(value.value)
        if inner is UNINITIALIZED_VALUE:
            return UNINITIALIZED_VALUE
        return annotate_value(inner, value.metadata)
    if isinstance(value, MultiValuedValue):
        vals = [
            subval
            for subval in (_drop_uninitialized_value(subval) for subval in value.vals)
            if subval is not UNINITIALIZED_VALUE
        ]
        if not vals:
            return UNINITIALIZED_VALUE
        return unite_values(*vals)
    elif isinstance(value, IntersectionValue):
        vals = [
            subval
            for subval in (_drop_uninitialized_value(subval) for subval in value.vals)
            if subval is not UNINITIALIZED_VALUE
        ]
        if not vals:
            return UNINITIALIZED_VALUE
        if len(vals) == 1:
            return vals[0]
        return IntersectionValue(tuple(vals))
    return value


def _runtime_union_operand_from_value(value: Value) -> object | None:
    if isinstance(value, AnnotatedValue):
        if value.has_metadata_of_type(SelfOwnerExtension):
            return None
        return _runtime_union_operand_from_value(value.value)
    value = replace_fallback(value)
    if isinstance(value, KnownValue):
        return value.val
    if isinstance(value, TypedValue) and isinstance(value.typ, type):
        return value.typ
    return None


T = TypeVar("T")
T_co = TypeVar("T_co", covariant=True)
U_co = TypeVar("U_co", covariant=True)

AwaitableParam = TypeVarParam(
    T, owner=AliasOwner(__name__, "AwaitableValue", Sentinel("AwaitableValue"))
)
AwaitableValue = GenericValue(collections.abc.Awaitable, [TypeVarValue(AwaitableParam)])
KnownNone = KnownValue(None)
ExceptionValue = TypedValue(BaseException) | SubclassValue(TypedValue(BaseException))
ExceptionOrNone = ExceptionValue | KnownNone


class _SupportsDescriptorGet(Protocol):
    def __get__(
        self, instance: object, owner: type[object] | None = None, /
    ) -> object: ...


def _is_known_none_annotation(value: Value) -> bool:
    return replace_fallback(value) == KnownNone


BINARY_OPERATION_TO_DESCRIPTION_AND_METHOD = {
    ast.Add: ("addition", "__add__", "__iadd__", "__radd__"),
    ast.Sub: ("subtraction", "__sub__", "__isub__", "__rsub__"),
    ast.Mult: ("multiplication", "__mul__", "__imul__", "__rmul__"),
    ast.Div: ("division", "__truediv__", "__itruediv__", "__rtruediv__"),
    ast.Mod: ("modulo", "__mod__", "__imod__", "__rmod__"),
    ast.Pow: ("exponentiation", "__pow__", "__ipow__", "__rpow__"),
    ast.LShift: ("left-shifting", "__lshift__", "__ilshift__", "__rlshift__"),
    ast.RShift: ("right-shifting", "__rshift__", "__irshift__", "__rrshift__"),
    ast.BitOr: ("bitwise OR", "__or__", "__ior__", "__ror__"),
    ast.BitXor: ("bitwise XOR", "__xor__", "__ixor__", "__rxor__"),
    ast.BitAnd: ("bitwise AND", "__and__", "__iand__", "__rand__"),
    ast.FloorDiv: ("floor division", "__floordiv__", "__ifloordiv__", "__rfloordiv__"),
    ast.MatMult: ("matrix multiplication", "__matmul__", "__imatmul__", "__rmatmul__"),
    ast.Eq: ("equality", "__eq__", None, "__eq__"),
    ast.NotEq: ("inequality", "__ne__", None, "__ne__"),
    ast.Lt: ("less than", "__lt__", None, "__gt__"),
    ast.LtE: ("less than or equal", "__le__", None, "__ge__"),
    ast.Gt: ("greater than", "__gt__", None, "__lt__"),
    ast.GtE: ("greater than or equal", "__ge__", None, "__le__"),
    ast.In: ("contains", "__contains__", None, None),
    ast.NotIn: ("contains", "__contains__", None, None),
}

# Certain special methods are expected to return NotImplemented if they
# can't handle a particular argument, so that the interpreter can
# try some other call. To support thiis, such methods are allowed to
# return NotImplemented, even if their return annotation says otherwise.
# This is pieced together from the CPython source code, including:
# - Methods defined as SLOT1BIN in Objects/typeobject.c
# - Objects/abstract.c also does the binops
# - Rich comparison in object.c and typeobject.c
METHODS_ALLOWING_NOTIMPLEMENTED = {
    *[
        method
        for method in itertools.chain.from_iterable(
            data[1:] for data in BINARY_OPERATION_TO_DESCRIPTION_AND_METHOD.values()
        )
        if method is not None
    ],
    "__eq__",
    "__ne__",
    "__lt__",
    "__le__",
    "__gt__",
    "__ge__",
    "__length_hint__",  # Objects/abstract.c
    "__subclasshook__",  # Modules/_abc.c
}

UNARY_OPERATION_TO_DESCRIPTION_AND_METHOD = {
    ast.Invert: ("inversion", "__invert__"),
    ast.UAdd: ("unary positive", "__pos__"),
    ast.USub: ("unary negation", "__neg__"),
}


def _in(a: object, b: Container[object]) -> bool:
    return operator.contains(b, a)


def _not_in(a: object, b: Container[object]) -> bool:
    return not operator.contains(b, a)


COMPARATOR_TO_OPERATOR = {
    ast.Eq: (operator.eq, operator.ne, None),
    ast.NotEq: (operator.ne, operator.eq, None),
    ast.Lt: (operator.lt, operator.ge, Lt),
    ast.LtE: (operator.le, operator.gt, Le),
    ast.Gt: (operator.gt, operator.le, Gt),
    ast.GtE: (operator.ge, operator.lt, Ge),
    ast.Is: (operator.is_, operator.is_not, None),
    ast.IsNot: (operator.is_not, operator.is_, None),
    ast.In: (_in, _not_in, None),
    ast.NotIn: (_not_in, _in, None),
}

_RUNTIME_STRING_CONTAINERS = (tuple, list, set, frozenset)


def _runtime_environment_value(environment: RuntimeEnvironment) -> object:
    match environment:
        case RuntimeEnvironment.sys_platform:
            return sys.platform
        case RuntimeEnvironment.sys_version_info:
            return sys.version_info
        case RuntimeEnvironment.sys_implementation:
            return sys.implementation
        case RuntimeEnvironment.sys_implementation_name:
            return sys.implementation.name
        case RuntimeEnvironment.sys_implementation_version:
            return sys.implementation.version
        case _:
            assert_never(environment)


def _runtime_environment_from_value(value: Value) -> RuntimeEnvironment | None:
    if isinstance(value, AnnotatedValue):
        extensions = value.get_metadata_of_type(RuntimeEnvironmentExtension)
        for extension in extensions:
            return extension.environment
    return None


def _known_string_container(value: Value) -> tuple[str, ...] | None:
    value = replace_fallback(value)
    if isinstance(value, KnownValue):
        if not isinstance(value.val, _RUNTIME_STRING_CONTAINERS):
            return None
        if all(isinstance(member, str) for member in value.val):
            return tuple(value.val)
        return None
    if isinstance(value, SequenceValue):
        if value.typ not in _RUNTIME_STRING_CONTAINERS:
            return None
        members = value.get_member_sequence()
        if members is None:
            return None
        strings = []
        for member in members:
            member = replace_fallback(member)
            if not isinstance(member, KnownValue) or not isinstance(member.val, str):
                return None
            strings.append(member.val)
        return tuple(strings)
    return None


def _evaluate_runtime_environment_comparison(
    environment: RuntimeEnvironment, op: ast.cmpop, rhs: Value
) -> bool | None:
    if environment in (
        RuntimeEnvironment.sys_platform,
        RuntimeEnvironment.sys_implementation_name,
    ):
        actual = _runtime_environment_value(environment)
        assert isinstance(actual, str)
        if isinstance(op, (ast.Eq, ast.NotEq)):
            rhs = replace_fallback(rhs)
            if not isinstance(rhs, KnownValue) or not isinstance(rhs.val, str):
                return None
            if isinstance(op, ast.Eq):
                return actual == rhs.val
            return actual != rhs.val
        elif isinstance(op, (ast.In, ast.NotIn)):
            container = _known_string_container(rhs)
            if container is None:
                return None
            if isinstance(op, ast.In):
                return actual in container
            return actual not in container
        else:
            return None
    if environment is RuntimeEnvironment.sys_implementation:
        return None

    rhs = replace_fallback(rhs)
    if not (
        isinstance(rhs, KnownValue)
        and isinstance(rhs.val, tuple)
        and all(isinstance(member, int) for member in rhs.val)
    ):
        return None
    actual_version = _runtime_environment_value(environment)
    assert isinstance(actual_version, tuple)
    if isinstance(op, ast.Gt):
        return actual_version > rhs.val
    if isinstance(op, ast.GtE):
        return actual_version >= rhs.val
    if isinstance(op, ast.Lt):
        return actual_version < rhs.val
    if isinstance(op, ast.LtE):
        return actual_version <= rhs.val
    return None


def _evaluate_runtime_environment_call(
    callee: Value,
    args: Sequence[Composite],
    keywords: Sequence[tuple[str | None, Composite]],
) -> bool | None:
    if (
        not isinstance(callee, UnboundMethodValue)
        or callee.attr_name != "startswith"
        or callee.secondary_attr_name is not None
        or len(args) != 1
        or keywords
    ):
        return None
    environment = _runtime_environment_from_value(callee.composite.value)
    if environment is not RuntimeEnvironment.sys_platform:
        return None
    prefix = replace_fallback(args[0].value)
    if not isinstance(prefix, KnownValue) or not isinstance(prefix.val, str):
        return None
    return sys.platform.startswith(prefix.val)


_NEG_OPERATOR_TO_AST = {
    neg_op: node_cls for node_cls, (_, neg_op, _) in COMPARATOR_TO_OPERATOR.items()
}
AST_TO_REVERSE = {
    node_cls: _NEG_OPERATOR_TO_AST[op]
    for node_cls, (op, _, _) in COMPARATOR_TO_OPERATOR.items()
}

SAFE_DECORATORS_FOR_ARGSPEC_TO_RETVAL = [KnownValue(property)]
if sys.version_info < (3, 11):
    SAFE_DECORATORS_FOR_ARGSPEC_TO_RETVAL.append(
        KnownValue(asyncio.coroutine)
    )  # pragma: no cover
if asynq is not None:
    SAFE_DECORATORS_FOR_ARGSPEC_TO_RETVAL.append(KnownValue(asynq.asynq))


class _AsyncGeneratorDetector(ast.NodeVisitor):
    """Detect whether an async function body contains a yield."""

    is_generator: bool = False

    def visit_Yield(self, node: ast.Yield) -> None:
        self.is_generator = True

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        return

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        return

    def visit_Lambda(self, node: ast.Lambda) -> None:
        return


def _is_async_generator(node: ast.AsyncFunctionDef) -> bool:
    detector = _AsyncGeneratorDetector()
    for stmt in node.body:
        detector.visit(stmt)
        if detector.is_generator:
            return True
    return False


class CustomContextManager(Protocol[T_co, U_co]):
    def __enter__(self) -> T_co:
        raise NotImplementedError

    def __exit__(
        self,
        __exc_type: type[BaseException] | None,
        __exc_value: BaseException | None,
        __traceback: types.TracebackType | None,
    ) -> U_co:
        raise NotImplementedError


class AsyncCustomContextManager(Protocol[T_co, U_co]):
    async def __aenter__(self) -> T_co:
        raise NotImplementedError

    async def __aexit__(
        self,
        __exc_type: type[BaseException] | None,
        __exc_value: BaseException | None,
        __traceback: types.TracebackType | None,
    ) -> U_co:
        raise NotImplementedError


def _contains_unpack_annotation_value(value: Value) -> bool:
    if isinstance(value, PartialValue):
        if value.operation is PartialValueOperation.UNPACK:
            return True
        if (
            value.operation is PartialValueOperation.SUBSCRIPT
            and isinstance(value.root, KnownValue)
            and is_typing_name(value.root.val, "Unpack")
        ):
            return True
        return _contains_unpack_annotation_value(value.root) or any(
            _contains_unpack_annotation_value(member) for member in value.members
        )
    if isinstance(value, SequenceValue):
        if any(is_many for is_many, _ in value.members):
            return True
        return any(
            _contains_unpack_annotation_value(member) for _, member in value.members
        )
    if isinstance(value, KnownValue):
        origin = get_origin(value.val)
        if is_typing_name(origin, "Unpack"):
            return True
        if isinstance(value.val, (tuple, list)):
            return any(
                _contains_unpack_annotation_value(KnownValue(member))
                for member in value.val
            )
    return False


def _contains_unpack_annotation_syntax(node: ast.AST) -> bool:
    for subnode in ast.walk(node):
        if isinstance(subnode, ast.Starred):
            return True
        if isinstance(subnode, ast.Subscript) and (
            isinstance(subnode.value, ast.Name)
            and subnode.value.id == "Unpack"
            or isinstance(subnode.value, ast.Attribute)
            and subnode.value.attr == "Unpack"
        ):
            return True
    return False


def _is_typevartuple_annotation_value(value: Value) -> bool:
    if isinstance(value, TypeVarTupleValue):
        return True
    return is_typing_object(value, "TypeVarTuple")


def _count_typevartuple_type_param_arg(value: Value) -> tuple[int, int]:
    if isinstance(value, PartialValue):
        if (
            value.operation is PartialValueOperation.UNPACK
            and _is_typevartuple_annotation_value(value.root)
        ):
            return (0, 1)
        if (
            value.operation is PartialValueOperation.SUBSCRIPT
            and isinstance(value.root, KnownValue)
            and is_typing_name(value.root.val, "Unpack")
            and len(value.members) == 1
            and _is_typevartuple_annotation_value(value.members[0])
        ):
            return (0, 1)
    if _is_typevartuple_annotation_value(value):
        return (1, 0)
    return (0, 0)


def _is_runtime_class_for_attribute_tracking(obj: object) -> TypeGuard[type]:
    return safe_isinstance(obj, type) and not isinstance(obj, GenericAlias)


@dataclass(init=False)
class _AttrContext(CheckerAttrContext):
    visitor: "NameCheckVisitor"
    node: ast.AST | None
    ignore_none: bool = False
    record_reads: bool = True
    self_value: Value | None = None

    # Needs to be implemented explicitly to work around Cython limitations
    def __init__(
        self,
        root_composite: Composite,
        attr: str,
        visitor: "NameCheckVisitor",
        *,
        node: ast.AST | None,
        ignore_none: bool = False,
        record_reads: bool = True,
        self_value: Value | None = None,
    ) -> None:
        super().__init__(root_composite, attr, visitor.options, checker=visitor.checker)
        self.node = node
        self.visitor = visitor
        self.ignore_none = ignore_none
        self.record_reads = record_reads
        self.self_value = self_value

    def record_usage(self, obj: object, val: Value) -> None:
        self.visitor._maybe_record_usage(obj, self.attr, val)

    def record_attr_read(self, obj: type) -> None:
        if self.record_reads and self.node is not None:
            self.visitor._record_type_attr_read(obj, self.attr, self.node)

    def record_private_module_member_access(self, module_name: str, attr: str) -> None:
        if self.node is not None:
            self.visitor._show_private_import_error(self.node, module_name, attr)

    def get_self_value(self) -> Value:
        if self.self_value is not None:
            return self.self_value
        return self.root_composite.value

    def get_type_object_attribute_policy(
        self, *, on_class: bool, receiver: Value
    ) -> AttributePolicy:
        is_dunder = self.attr.startswith("__") and self.attr.endswith("__")
        is_special_lookup = (
            self.self_value is not None
            and _attribute_root_class_info(self.self_value).is_class_object is True
            and is_dunder
        )
        return AttributePolicy(
            on_class=on_class,
            is_special_lookup=is_special_lookup,
            receiver=receiver,
            self_value=self.self_value if is_dunder else None,
            visitor=self.visitor,
            node=self.node,
            receiver_composite=self.root_composite,
        )

    def should_ignore_none_attributes(self) -> bool:
        return self.ignore_none

    def clone_for_attribute_lookup(
        self, root_composite: Composite, attr: str
    ) -> "_AttrContext":
        return _AttrContext(
            root_composite,
            attr,
            self.visitor,
            node=self.node,
            ignore_none=self.ignore_none,
            record_reads=self.record_reads,
            self_value=self.self_value,
        )


@dataclass
class _SyntheticTypedDictContext:
    total: bool
    bases: list[TypedDictValue]
    inherited_extra_keys: Value | None
    inherited_extra_keys_readonly: bool
    extra_keys: Value | None
    extra_keys_readonly: bool
    local_items: dict[str, tuple[TypedDictEntry, ast.AST]] = dataclass_field(
        default_factory=dict
    )


@dataclass
class _CurrentNamedTupleField:
    name: str
    has_default: bool


@dataclass
class _CurrentNamedTupleInfo:
    is_direct: bool
    base_field_names: frozenset[str]
    saw_default: bool = False
    is_valid: bool = True
    fields: list[_CurrentNamedTupleField] = dataclass_field(default_factory=list)


class ComprehensionLengthInferenceLimit(IntegerOption):
    """If we iterate over something longer than this, we don't try to infer precise
    types for comprehensions. Increasing this can hurt performance."""

    default_value = 25
    name = "comprehension_length_inference_limit"


class UnionSimplificationLimit(IntegerOption):
    """We may simplify unions with more than this many values."""

    default_value = 100
    name = "union_simplification_limit"


class OutputFormatOption(ConfigOption[node_visitor.OutputFormat]):
    """Output format for reported errors (`\"detailed\"` or `\"concise\"`)."""

    default_value = "detailed"
    name = "output_format"

    @classmethod
    def parse(cls, data: object, source_path: Path) -> node_visitor.OutputFormat:
        if data == "concise":
            return "concise"
        if data == "detailed":
            return "detailed"
        raise InvalidConfigOption.from_parser(  # pragma: no cover
            cls, "'concise' or 'detailed'", data
        )

    @classmethod
    def create_command_line_option(cls, parser: ArgumentParser) -> None:
        parser.add_argument(
            "--output-format",
            choices=["concise", "detailed"],
            default=SUPPRESS,
            help=cls.__doc__,
            action="store",
        )


class DisallowCallsToDunders(StringSequenceOption):
    """Set of dunder methods (e.g., '{"__lshift__"}') that pycroscope is not allowed to call on
    objects."""

    name = "disallow_calls_to_dunders"


class DisallowedImports(StringSequenceOption):
    """List of imports that will trigger an error.

    Entries may name modules, submodules, or module attributes. For example,
    "os.getcwd" forbids both `from os import getcwd` and `os.getcwd`, even
    when `os` is imported under an alias.

    """

    name = "disallowed_imports"


class ForLoopAlwaysEntered(BooleanOption):
    """If True, we assume that for loops are always entered at least once,
    which affects the potentially_undefined_name check. This will miss
    some bugs but also remove some annoying false positives."""

    name = "for_loop_always_entered"


class IgnoreNoneAttributes(BooleanOption):
    """If True, we ignore None when type checking attribute access on a Union
    type."""

    name = "ignore_none_attributes"


class UnimportableModules(StringSequenceOption):
    """Do not attempt to import these modules if they are imported within a function."""

    default_value = []
    name = "unimportable_modules"


class ExtraBuiltins(StringSequenceOption):
    """Even if these variables are undefined, no errors are shown."""

    name = "extra_builtins"
    default_value = ["__IPYTHON__"]  # special global defined in IPython


class IgnoredPaths(ConcatenatedOption[Sequence[str]]):
    """Attribute accesses on these do not result in errors."""

    name = "ignored_paths"
    default_value = ()

    # too complicated and this option isn't too useful anyway
    should_create_command_line_option = False

    @classmethod
    def parse(  # pragma: no cover
        cls, data: object, source_path: Path
    ) -> Sequence[Sequence[str]]:
        if not isinstance(data, (list, tuple)):
            raise InvalidConfigOption.from_parser(
                cls, "sequence", data
            )  # pragma: no cover
        for sublist in data:
            if not isinstance(sublist, (list, tuple)):
                raise InvalidConfigOption.from_parser(  # pragma: no cover
                    cls, "sequence", sublist
                )
            for elt in sublist:
                if not isinstance(elt, str):
                    raise InvalidConfigOption.from_parser(  # pragma: no cover
                        cls, "string", elt
                    )
        return data


class IgnoredEndOfReference(StringSequenceOption):
    """When these attributes are accessed but they don't exist, the error is ignored."""

    name = "ignored_end_of_reference"
    default_value = [
        # these are created by the mock module
        "call_count",
        "assert_has_calls",
        "reset_mock",
        "called",
        "assert_called_once",
        "assert_called_once_with",
        "assert_called_with",
        "count",
        "assert_any_call",
        "assert_not_called",
    ]


class IgnoredForIncompatibleOverride(StringSequenceOption):
    """These attributes are not checked for incompatible overrides."""

    name = "ignored_for_incompatible_overrides"
    default_value = ["__eq__", "__ne__"]


_IGNORED_OVERRIDE_METADATA_ATTRIBUTES = {
    # Exempt from LSP
    "__init__",
    "__new__",
    "__init_subclass__",
    # TODO: do we really need this?
    "__hash__",
    # __slots__ is cumulative across inheritance, so subclasses may add
    # slot names even when the literal value differs from the base class.
    "__slots__",
    # type attributes
    "__annotations__",
    "__module__",
    "__name__",
    "__qualname__",
}


class IgnoredUnusedAttributes(StringSequenceOption):
    """When these attributes are unused, they are not listed as such by the unused attribute
    finder."""

    name = "ignored_unused_attributes"
    default_value = [
        # ABCs
        "_abc_cache",
        "_abc_negative_cache",
        "__abstractmethods__",
        "_abc_negative_cache_version",
        "_abc_registry",
        # Python core
        "__module__",
        "__doc__",
        "__init__",
        "__dict__",
        "__weakref__",
        "__enter__",
        "__exit__",
        "__metaclass__",
    ]


class IgnoredUnusedAttributePaths(StringSequenceOption):
    """Fully-qualified attribute paths to suppress in unused-attribute results.

    Each entry should look like ``package.module.ClassName.attribute``.

    """

    name = "ignored_unused_attribute_paths"
    default_value = []


class IgnoredUnusedClassAttributes(ConcatenatedOption[tuple[type, set[str]]]):
    """List of pairs of (class, set of attribute names). When these attribute names are seen as
    unused on a child or base class of the class, they are not listed."""

    name = "ignored_unused_class_attributes"
    default_value = []
    should_create_command_line_option = False  # too complicated

    @classmethod
    def parse(  # pragma: no cover
        cls, data: object, source_path: Path
    ) -> Sequence[tuple[type, set[str]]]:
        if not isinstance(data, (list, tuple)):
            raise InvalidConfigOption.from_parser(  # pragma: no cover
                cls, "sequence of (type, [attribute]) pairs", data
            )
        final = []
        for elt in data:
            if not isinstance(elt, (list, tuple)) or len(elt) != 2:
                raise InvalidConfigOption.from_parser(  # pragma: no cover
                    cls, "sequence of (type, [attribute]) pairs", elt
                )
            typ, attrs = elt
            try:
                obj = object_from_string(typ)
            except Exception:
                raise InvalidConfigOption.from_parser(  # pragma: no cover
                    cls, "path to Python object", typ
                ) from None
            if not isinstance(obj, type):
                raise InvalidConfigOption.from_parser(
                    cls, "type", obj
                )  # pragma: no cover
            if not isinstance(attrs, (list, tuple)):
                raise InvalidConfigOption.from_parser(  # pragma: no cover
                    cls, "sequence of attributes", attrs
                )
            for attr in attrs:
                if not isinstance(attr, str):
                    raise InvalidConfigOption.from_parser(  # pragma: no cover
                        cls, "attribute string", attr
                    )
            final.append((obj, set(attrs)))
        return final


_IgnoreUnusedAttributePredicate = Callable[[type, str], bool]


class IgnoreUnusedAttributePredicates(
    PyObjectSequenceOption[_IgnoreUnusedAttributePredicate]
):
    """Predicates that suppress specific unused class-attribute reports.

    Each predicate receives the declaring class and attribute name. If it returns
    ``True``, the unused-attribute report is skipped.

    """

    name = "ignore_unused_attribute_predicates"
    default_value = []
    should_create_command_line_option = False


@dataclass(frozen=True)
class UnusedClassAttribute:
    typ: type
    attr_name: str
    is_method: bool

    def __str__(self) -> str:
        kind = "method" if self.is_method else "attribute"
        return f"Unused {kind}: {self.typ!r}.{self.attr_name}"


class CheckForDuplicateValues(PyObjectSequenceOption[type]):
    """For subclasses of these classes, we error if multiple attributes have the same
    value. This is used for the duplicate_enum check."""

    name = "check_for_duplicate_values"
    default_value = [enum.Enum]


class AllowDuplicateValues(PyObjectSequenceOption[type]):
    """For subclasses of these classes, we do not error if multiple attributes have the same
    value. This overrides CheckForDuplicateValues."""

    name = "allow_duplicate_values"
    default_value = []


def should_check_for_duplicate_values(cls: object, options: Options) -> bool:
    if not isinstance(cls, type):
        return False
    positive_list = tuple(options.get_value_for(CheckForDuplicateValues))
    if not safe_issubclass(cls, positive_list):
        return False
    negative_list = tuple(options.get_value_for(AllowDuplicateValues))
    if safe_issubclass(cls, negative_list):
        return False
    return True


def _ignore_unused_ast_visit_methods(typ: type, attr_name: str) -> bool:
    return (
        attr_name == "generic_visit" or attr_name.startswith("visit_")
    ) and safe_issubclass(typ, ast.NodeVisitor)


def _ignore_unused_test_helper_attributes(typ: type, attr_name: str) -> bool:
    module_name = safe_getattr(typ, "__module__", None)
    return isinstance(module_name, str) and (
        module_name.startswith("pycroscope.test_")
        or module_name in {"pycroscope.tests", "pycroscope.asynq_tests"}
    )


def _anything_to_any(obj: object) -> Value | None:
    if obj is ANY:
        return AnyValue(AnySource.explicit)
    if qcore is not None and obj is qcore.testing.Anything:
        return AnyValue(AnySource.explicit)
    return None


class TransformGlobals(PyObjectSequenceOption[Callable[[object], Value | None]]):
    """Transform global variables."""

    name = "transform_globals"
    default_value = [_anything_to_any]


class IgnoredTypesForAttributeChecking(PyObjectSequenceOption[type]):
    """Used in the check for object attributes that are accessed but not set. In general, the check
    will only alert about attributes that don't exist when it has visited all the base classes of
    the class with the possibly missing attribute. However, these classes are never going to be
    visited (since they're builtin), but they don't set any attributes that we rely on.
    """

    name = "ignored_types_for_attribute_checking"
    default_value = [object, abc.ABC]


class ClassAttributeChecker:
    """Helper class to keep track of attributes that are read and set on instances."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        should_check_unused_attributes: bool = False,
        should_serialize: bool = False,
        options: Options = Options.from_option_list(),
        ts_finder: TypeshedFinder | None = None,
    ) -> None:
        self.options = options
        # we might not have examined all parent classes when looking for attributes set
        # we dump them here. in case the callers want to extend coverage.
        self.unexamined_base_classes = set()
        self.modules_examined = set()
        self.enabled = enabled
        self.should_check_unused_attributes = should_check_unused_attributes
        self.should_serialize = should_serialize
        self.all_failures = []
        self.types_with_dynamic_attrs = set()
        self.unused_attributes: list[UnusedClassAttribute] = []
        self.filename_to_visitor = {}
        self.class_body_attributes = collections.defaultdict(set)
        self.protocol_implementations = collections.defaultdict(set)
        # Dictionary from type to list of (attr_name, node, filename) tuples
        self.attributes_read = collections.defaultdict(list)
        # Dictionary from type to set of attributes that are set on that class
        self.attributes_set = collections.defaultdict(set)
        # Synthetic attribute writes (for example from hasattr()) suppress
        # undefined-attribute errors but should not count as declarations for
        # unused-attribute reporting.
        self.inferred_attributes_set = collections.defaultdict(set)
        # Used for attribute value inference
        self.attribute_values = collections.defaultdict(dict)
        # Classes that we have examined the AST for
        self.classes_examined = {
            self.serialize_type(typ)
            for typ in self.options.get_value_for(IgnoredTypesForAttributeChecking)
        }
        self.ts_finder = ts_finder

    def __enter__(self) -> Optional["ClassAttributeChecker"]:
        if self.enabled:
            return self
        else:
            return None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        exc_traceback: types.TracebackType | None,
    ) -> None:
        if exc_type is None and self.enabled:
            self.check_attribute_reads()

            if self.should_check_unused_attributes:
                self.check_unused_attributes()

    def record_attribute_read(
        self, typ: type, attr_name: str, node: ast.AST, visitor: "NameCheckVisitor"
    ) -> None:
        """Records that attribute attr_name was accessed on type typ."""
        self.filename_to_visitor[visitor.filename] = visitor
        serialized = self.serialize_type(typ)
        if serialized is not None:
            self.attributes_read[serialized].append((attr_name, node, visitor.filename))

    def record_attribute_set(
        self,
        typ: ClassKey,
        attr_name: str,
        node: ast.AST | None,
        value: Value,
        *,
        is_synthetic: bool = False,
    ) -> None:
        """Records that attribute attr_name was set on type typ."""
        serialized = self.serialize_type(typ)
        if serialized is None:
            return
        self.attributes_set[serialized].add(attr_name)
        if is_synthetic:
            self.inferred_attributes_set[serialized].add(attr_name)
        self.merge_attribute_value(serialized, attr_name, value)

    def record_class_body_attribute(self, typ: ClassKey, attr_name: str) -> None:
        serialized = self.serialize_type(typ)
        if serialized is not None:
            self.class_body_attributes[serialized].add(attr_name)

    def is_instance_only_attribute(
        self, class_keys: Iterable[ClassKey], attr_name: str
    ) -> bool:
        serialized_keys = [
            serialized
            for class_key in class_keys
            if (serialized := self.serialize_type(class_key)) is not None
        ]
        if any(
            attr_name in self.class_body_attributes[serialized]
            for serialized in serialized_keys
        ):
            return False
        return any(
            attr_name in self.attributes_set[serialized]
            for serialized in serialized_keys
        )

    def merge_attribute_value(
        self, serialized: object, attr_name: str, value: Value
    ) -> None:
        try:
            pickle.loads(pickle.dumps(value))
        except Exception:
            # If we can't serialize it, don't attempt to store it.
            value = AnyValue(AnySource.inference)
        scope = self.attribute_values[serialized]
        if attr_name not in scope:
            scope[attr_name] = value
        elif scope[attr_name] == value:
            pass
        else:
            scope[attr_name] = unite_values(scope[attr_name], value)

    def record_type_has_dynamic_attrs(self, typ: ClassKey) -> None:
        serialized = self.serialize_type(typ)
        if serialized is not None:
            self.types_with_dynamic_attrs.add(serialized)

    def record_class_examined(self, cls: type) -> None:
        """Records that we examined the attributes of class cls."""
        serialized = self.serialize_type(cls)
        if serialized is not None:
            self.classes_examined.add(serialized)

    def record_module_examined(self, module_name: str) -> None:
        self.modules_examined.add(module_name)

    def record_protocol_implementation(
        self, protocol: type[object], implementing_class: type[object]
    ) -> None:
        serialized_protocol = self.serialize_type(protocol)
        serialized_implementer = self.serialize_type(implementing_class)
        if serialized_protocol is None or serialized_implementer is None:
            return
        self.protocol_implementations[serialized_protocol].add(serialized_implementer)

    def serialize_type(self, typ: ClassKey) -> object:
        """Serialize a type so it is pickleable.

        We do this to make it possible to pass ClassAttributeChecker objects around
        to parallel workers.

        """
        if not self.should_serialize:
            try:
                hash(typ)
            except Exception:
                return None  # ignore non-hashable types
            else:
                return typ
        if isinstance(typ, ClassOwner):
            return ("", str(typ))
        if isinstance(safe_getattr(typ, "__module__", None), str) and isinstance(
            safe_getattr(typ, "__name__", None), str
        ):
            module = typ.__module__
            name = typ.__name__
            if module not in sys.modules:
                return None
            actual = safe_getattr(sys.modules[module], name, None)
            if UnwrapClass.unwrap(actual, self.options) is typ:
                return (module, name)
        return None

    def unserialize_type(self, serialized: Any) -> object:
        if not self.should_serialize:
            return serialized
        module, name = serialized
        if module == "":
            return class_owner_from_key(name)
        if module not in sys.modules:
            __import__(module)
        try:
            actual = getattr(sys.modules[module], name)
            return UnwrapClass.unwrap(actual, self.options)
        except AttributeError:
            # We've seen this happen when we import different modules under the same name.
            return None

    def get_attribute_value(self, typ: type, attr_name: str) -> Value:
        """Gets the current recorded value of the attribute."""
        for base_typ in get_mro(typ):
            serialized_base = self.serialize_type(base_typ)
            if serialized_base is None:
                continue
            value = self.attribute_values[serialized_base].get(attr_name)
            if value is not None:
                return value
        return AnyValue(AnySource.inference)

    def check_attribute_reads(self) -> None:
        """Checks that all recorded attribute reads refer to valid attributes.

        This is done by checking for each read whether the class has the attribute or whether any
        code sets the attribute on a class instance, among other conditions.

        """
        for serialized, attrs_read in sorted(
            self.attributes_read.items(), key=self._cls_sort
        ):
            typ = self.unserialize_type(serialized)
            if not safe_isinstance(typ, type):
                continue
            # we setattr on it with an unresolved value, so we don't know what attributes this may
            # have
            if any(
                self.serialize_type(base_cls) in self.types_with_dynamic_attrs
                for base_cls in get_mro(typ)
            ):
                continue

            for attr_name, node, filename in sorted(
                attrs_read, key=lambda data: data[0]
            ):
                self._check_attribute_read(
                    typ, attr_name, node, self.filename_to_visitor[filename]
                )

    def check_unused_attributes(self) -> None:
        """Attempts to find attributes.

        This is still approximate, but it reasons about inheritance by resolving each
        recorded read against the receiver class and all examined subclasses.
        """
        self.unused_attributes = list(self.get_unused_attributes())
        for unused_attribute in self.unused_attributes:
            print(unused_attribute)

    def get_unused_attributes(self) -> Iterable[UnusedClassAttribute]:
        ignored_everywhere = set(self.options.get_value_for(IgnoredUnusedAttributes))
        ignored_by_class = collections.defaultdict(set)
        for typ, attrs in self.options.get_value_for(IgnoredUnusedClassAttributes):
            for candidate in self._iter_related_classes(typ):
                serialized = self.serialize_type(candidate)
                if serialized is not None:
                    ignored_by_class[serialized] |= attrs

        declared_by_class = {}
        for serialized in sorted(self.classes_examined, key=self._cls_sort):
            typ = self.unserialize_type(serialized)
            if typ is None or not isinstance(typ, type):
                continue
            declared = self._get_declared_attributes(typ)
            if declared:
                declared_by_class[serialized] = declared

        used_pairs = set()
        for serialized, attrs_read in self.attributes_read.items():
            typ = self.unserialize_type(serialized)
            if typ is None or not isinstance(typ, type):
                continue
            for attr_name, _, _ in attrs_read:
                for runtime_cls in self._iter_runtime_classes(typ):
                    owner = self._find_declaring_class(
                        runtime_cls, attr_name, declared_by_class
                    )
                    if owner is None:
                        continue
                    owner_serialized = self.serialize_type(owner)
                    if owner_serialized is not None:
                        used_pairs.add((owner_serialized, attr_name))

        for serialized in sorted(declared_by_class, key=self._cls_sort):
            typ = self.unserialize_type(serialized)
            if not safe_isinstance(typ, type):
                continue
            if any(
                self.serialize_type(base_cls) in self.types_with_dynamic_attrs
                for base_cls in get_mro(typ)
            ):
                continue
            ignored_for_class = ignored_everywhere | ignored_by_class[serialized]
            for attr_name in sorted(declared_by_class[serialized]):
                if attr_name in ignored_for_class:
                    continue
                if self._should_ignore_unused_attribute(typ, attr_name):
                    continue
                if (serialized, attr_name) in used_pairs:
                    continue
                yield UnusedClassAttribute(
                    typ, attr_name, self._is_method_attribute(typ, attr_name)
                )

    def _iter_related_classes(self, typ: type) -> Iterable[type]:
        seen = set()
        for candidate in itertools.chain(
            get_mro(typ),
            get_subclasses_recursively(typ),
            self._iter_protocol_implementations(typ, include_subclasses=True),
        ):
            serialized = self.serialize_type(candidate)
            if serialized is None or serialized in seen:
                continue
            seen.add(serialized)
            yield candidate

    def _iter_runtime_classes(self, typ: type) -> Iterable[type]:
        seen = set()
        for candidate in itertools.chain(
            [typ],
            get_subclasses_recursively(typ),
            self._iter_protocol_implementations(typ, include_subclasses=True),
        ):
            serialized = self.serialize_type(candidate)
            if (
                serialized is not None
                and serialized in self.classes_examined
                and serialized not in seen
            ):
                seen.add(serialized)
                yield candidate

    def _iter_protocol_implementations(
        self, typ: type, *, include_subclasses: bool
    ) -> Iterable[type]:
        serialized = self.serialize_type(typ)
        if serialized is None:
            return
        seen = set()
        for implementer_serialized in self.protocol_implementations.get(serialized, ()):
            implementer = self.unserialize_type(implementer_serialized)
            if implementer is None or not isinstance(implementer, type):
                continue
            if implementer_serialized not in seen:
                seen.add(implementer_serialized)
                yield implementer
            if not include_subclasses:
                continue
            for child_cls in get_subclasses_recursively(implementer):
                child_serialized = self.serialize_type(child_cls)
                if child_serialized is None or child_serialized in seen:
                    continue
                seen.add(child_serialized)
                yield child_cls

    def _find_declaring_class(
        self, typ: type, attr_name: str, declared_by_class: Mapping[object, set[str]]
    ) -> type | None:
        for base_cls in get_mro(typ):
            serialized = self.serialize_type(base_cls)
            if serialized is None:
                continue
            if attr_name in declared_by_class.get(serialized, ()):
                return base_cls
        return None

    def _get_declared_attributes(self, typ: type) -> set[str]:
        serialized = self.serialize_type(typ)
        if serialized is None:
            return set()
        declared = set(self.attributes_set[serialized])
        declared -= set(self.inferred_attributes_set[serialized])
        declared |= set(self.class_body_attributes[serialized])
        return declared

    def _should_ignore_unused_attribute(self, typ: type, attr_name: str) -> bool:
        if attr_name.startswith("__") and attr_name.endswith("__"):
            return True
        if is_typeddict(typ):
            return True
        if _is_runtime_initvar_attribute(typ, attr_name):
            return True
        if _unused_attribute_path(typ, attr_name) in self.options.get_value_for(
            IgnoredUnusedAttributePaths
        ):
            return True
        if attr_name in {
            "__annotations__",
            "__dict__",
            "__doc__",
            "__module__",
            "__weakref__",
        }:
            return True
        for predicate in self.options.get_value_for(IgnoreUnusedAttributePredicates):
            if predicate(typ, attr_name):
                return True
        if self._should_ignore_test_attribute(typ, attr_name):
            return True
        if safe_getattr(safe_getattr(typ, attr_name, None), "server_call", False):
            return True
        return False

    def _is_method_attribute(self, typ: type, attr_name: str) -> bool:
        raw_value = typ.__dict__.get(attr_name)
        if isinstance(raw_value, (staticmethod, classmethod)):
            return True
        return inspect.isfunction(raw_value) or (
            inspect.ismethoddescriptor(raw_value)
            and hasattr_static(raw_value, "__objclass__")
        )

    def _should_ignore_test_attribute(self, typ: type, attr_name: str) -> bool:
        if not self._is_method_attribute(typ, attr_name):
            return False
        if attr_name in {
            "setUp",
            "tearDown",
            "setup_class",
            "setup_method",
            "teardown_class",
            "teardown_method",
        }:
            return True
        module_name = safe_getattr(typ, "__module__", "")
        if not isinstance(module_name, str):
            return False
        is_test_module = any(part.startswith("test") for part in module_name.split("."))
        if is_test_module and attr_name.startswith("test"):
            return True
        return typ.__name__.startswith("Test") and attr_name.startswith("test")

    # sort by module + name in order to get errors in a reasonable order
    def _cls_sort(self, pair: Any) -> tuple[str, ...]:
        typ = pair[0] if isinstance(pair, tuple) else pair
        if hasattr(typ, "__name__") and isinstance(typ.__name__, str):
            return (str(typ.__module__), str(typ.__name__))
        else:
            return (str(typ), "")

    def _check_attribute_read(
        self, typ: type, attr_name: str, node: ast.AST, visitor: "NameCheckVisitor"
    ) -> None:
        # class itself has the attribute
        if hasattr(typ, attr_name):
            return
        # the attribute is in __annotations__, e.g. a dataclass
        if _has_annotation_for_attr(typ, attr_name) or attributes.get_attrs_attribute(
            typ,
            attributes.AttrContext(
                Composite(TypedValue(typ)), attr_name, visitor.options
            ),
        ):
            return

        # name mangling
        if attr_name.startswith("__") and hasattr(typ, f"_{typ.__name__}{attr_name}"):
            return

        # can't be sure whether it exists if class has __getattr__
        if hasattr(typ, "__getattr__") or (
            typ.__getattribute__ is not object.__getattribute__
        ):
            return

        # instances of old-style classes have __class__ available, even though the class doesn't
        if attr_name == "__class__":
            return

        serialized = self.serialize_type(typ)

        # it was set on an instance of the class
        if attr_name in self.attributes_set[serialized]:
            return

        # web browser test classes
        if attr_name == "browser" and hasattr(typ, "_pre_setup"):
            return

        base_classes_examined = {typ}
        any_base_classes_unexamined = False
        for base_cls in get_mro(typ):
            # the attribute is in __annotations__, e.g. a dataclass
            if _has_annotation_for_attr(base_cls, attr_name):
                return

            if self._should_reject_unexamined(base_cls):
                self.unexamined_base_classes.add(base_cls)
                any_base_classes_unexamined = True
                continue

            # attribute was set on the base class
            if attr_name in self.attributes_set[
                self.serialize_type(base_cls)
            ] or hasattr(base_cls, attr_name):
                return

            base_classes_examined.add(base_cls)

        if any_base_classes_unexamined:
            return

        # if it's on a child class it's also ok
        for child_cls in get_subclasses_recursively(typ):
            # also check the child classes' base classes, because mixins sometimes use attributes
            # defined on other parents of their child classes
            for base_cls in get_mro(child_cls):
                if base_cls in base_classes_examined:
                    continue

                if attr_name in self.attributes_set[
                    self.serialize_type(base_cls)
                ] or hasattr(base_cls, attr_name):
                    return

                if self._should_reject_unexamined(base_cls):
                    visitor.log(
                        logging.INFO,
                        "Rejecting because of unexamined child base class",
                        (typ, base_cls, attr_name),
                    )
                    return

                base_classes_examined.add(base_cls)

        # If the class has only known attributes, we already reported the error.
        if _has_only_known_attributes(self.ts_finder, typ):
            return

        message = visitor.show_error(
            node,
            f"Attribute {attr_name} of type {typ} probably does not exist",
            ErrorCode.attribute_is_never_set,
        )
        # message can be None if the error is intercepted by error code settings or ignore
        # directives
        if message is not None:
            self.all_failures.append(message)

    def _should_reject_unexamined(self, base_cls: type) -> bool:
        """Whether an undefined attribute should be ignored because base_cls was not examined.

        This is to keep the script from concluding that an attribute does not exist because it was
        defined on a base class whose AST was not examined.

        In two cases we still want to throw an error for undefined components even if a base class
        was not examined:
        - If the base class's module was examined, it is probably a wrapper class created by a
          decorator that does not set additional attributes.
        - If the base class is a Cython class, it should not set any attributes that are not defined
          on the class.

        """
        result = (
            self.serialize_type(base_cls) not in self.classes_examined
            and base_cls.__module__ not in self.modules_examined
            and not is_cython_class(base_cls)
        )
        if not result:
            self.unexamined_base_classes.add(base_cls)
        return result


_AstType = type[ast.AST] | tuple[type[ast.AST], ...]


class StackedContexts:
    """Object to keep track of a stack of states.

    This is used to indicate all the AST node types that are parents of the node being examined.

    """

    contexts: list[ast.AST]

    def __init__(self) -> None:
        self.contexts = []

    def includes(self, typ: _AstType) -> bool:
        return any(isinstance(val, typ) for val in self.contexts)

    def nth_parent(self, n: int) -> ast.AST | None:
        return self.contexts[-n] if len(self.contexts) >= n else None

    def nearest_enclosing(self, typ: _AstType) -> ast.AST | None:
        for node in reversed(self.contexts):
            if isinstance(node, typ):
                return node
        return None


@dataclass(frozen=True)
class _PendingOverload:
    node: FunctionDefNode
    signature: ConcreteSignature | None
    decorator_kinds: frozenset[FunctionDecorator]
    dataclass_transform_info: DataclassTransformInfo | None = None


@dataclass
class _SelfBaseDetectionContext(Context):
    node: ast.AST

    def show_error(
        self,
        message: str,
        error_code: Error = ErrorCode.invalid_annotation,
        node: ast.AST | None = None,
    ) -> None:
        if self.should_suppress_errors:
            return
        if self.visitor is not None:
            self.visitor.show_error(node or self.node, message, error_code)

    def get_error_node(self) -> ast.AST | None:
        return self.node

    def get_name(self, node: ast.Name) -> Value:
        if self.visitor is not None:
            value, _ = self.visitor.resolve_name(
                node, error_node=self.node, suppress_errors=True
            )
            return value
        return AnyValue(AnySource.error)


@dataclass
class _PendingOverloadBlock:
    name: str
    scope: Scope
    overloads: list[_PendingOverload] = dataclass_field(default_factory=list)


@dataclass
class _EnumMemberTracker:
    by_value: dict[object, str] = dataclass_field(default_factory=dict)
    by_name: dict[str, object] = dataclass_field(default_factory=dict)


@dataclass(frozen=True)
class _DataclassFieldCallOptions:
    init: bool | None = None
    kw_only: bool | None = None
    alias: str | None = None
    default: Value | None = None
    default_factory: Value | None = None
    converter_value: Value | None = None
    converter_input_type: Value | None = None


@dataclass(frozen=True)
class _BaseTypeParamVarianceInfo:
    type_param_polarities: dict[object, set[int]]
    is_variance_declaration_base: bool


@used  # exposed as an API
class CallSiteCollector:
    """Class to record function calls with their origin."""

    def __init__(self) -> None:
        self.map = collections.defaultdict(list)

    def record_call(self, caller: object, callee: object) -> None:
        try:
            self.map[callee].append(caller)
        except TypeError:
            # Unhashable callee. This is mostly calls to bound versions of list.append. We could get
            # the unbound method, but that doesn't seem very useful, so we just ignore it.
            pass


class NameCheckVisitor(node_visitor.ReplacingNodeVisitor):
    """Visitor class that infers the type and value of Python objects and detects errors."""

    error_code_enum = ErrorCode
    config_filename: ClassVar[str | None] = None
    """Path (relative to this class's file) to a pyproject.toml config file."""

    _argspec_to_retval: dict[int, tuple[Value, MaybeSignature]]
    _pending_overload_blocks: dict[int, _PendingOverloadBlock]
    _function_decorator_kinds_by_node: dict[
        ast.FunctionDef | ast.AsyncFunctionDef, frozenset[FunctionDecorator]
    ]
    _function_returns_self_by_node: dict[ast.FunctionDef | ast.AsyncFunctionDef, bool]
    _type_alias_unguarded_refs_by_scope: dict[int, dict[str, set[str]]]
    _method_cache: dict[type[ast.AST], Callable[[Any], Value | None]]
    _name_node_to_statement: dict[ast.AST, ast.AST | None] | None
    _statement_types: set[type[ast.AST]]
    ann_assign_type: tuple[Value | None, bool] | None
    annotate: bool
    arg_spec_cache: ArgSpecCache
    async_kind: AsyncFunctionKind
    asynq_checker: AsynqChecker
    attribute_checker: ClassAttributeChecker | None
    being_assigned: Value | None
    checker: Checker
    collector: CallSiteCollector | None
    # TODO: Harmonize current_class/current_class_key/current_tobj. We still
    # carry both a runtime-facing "current class" for body-time lookups and a
    # canonical class key/type object for synthetic overlays and type metadata.
    current_class: ClassKey | None
    current_tobj: TypeObject | None
    current_dataclass_info: DataclassInfo | None
    current_dataclass_kw_only_active: bool
    current_class_key: ClassKey | None
    active_type_params: ActiveTypeParams
    in_type_alias_definition: bool
    current_enum_members: _EnumMemberTracker | None
    current_function: object | None
    current_function_info: FunctionInfo | None
    current_function_is_direct_method: bool
    current_function_name: str | None
    current_namedtuple_info: _CurrentNamedTupleInfo | None
    current_synthetic_typeddict: _SyntheticTypedDictContext | None
    error_for_implicit_any: bool
    expected_return_value: Value | None
    future_imports: set[str]
    in_annotation: bool
    _treat_type_param_names_as_types: bool
    in_comprehension_body: bool
    _skipped_scope: Scope | None = None
    in_union_decomposition: bool
    import_name_to_node: dict[str, ast.Import | ast.ImportFrom]
    is_async_def: bool
    is_compiled: bool
    is_generator: bool
    match_subject: Composite
    module: types.ModuleType | None
    node_context: StackedContexts
    options: Options
    prefer_static_module_assignments: bool
    reexport_tracker: ImplicitReexportTracker
    return_values: list[Value | None]
    scopes: StackedScopes
    state: VisitorState
    unused_finder: UnusedObjectFinder | None
    final_members_initialized_in_init: dict[ClassKey, set[str]]
    final_members_requiring_init: dict[ClassKey, dict[str, ast.AST]]
    enum_class_keys: set[ClassKey]
    yield_checker: YieldChecker

    def __init__(
        self,
        filename: str,
        contents: str,
        tree: ast.Module,
        *,
        settings: Mapping[Error, bool] | None = None,
        fail_after_first: bool = False,
        verbosity: int = logging.CRITICAL,
        unused_finder: UnusedObjectFinder | None = None,
        module: types.ModuleType | None = None,
        attribute_checker: ClassAttributeChecker | None = None,
        collector: CallSiteCollector | None = None,
        annotate: bool = False,
        add_ignores: bool = False,
        checker: Checker,
        is_code_only: bool = False,
    ) -> None:
        super().__init__(
            filename,
            contents,
            tree,
            settings,
            fail_after_first=fail_after_first,
            verbosity=verbosity,
            add_ignores=add_ignores,
            is_code_only=is_code_only,
        )
        self.checker = checker

        # State (to use in with override())
        self.state = VisitorState.collect_names
        # value currently being assigned
        self.being_assigned = AnyValue(AnySource.inference)
        self.ann_assign_type = None
        # current match target
        self.match_subject = Composite(AnyValue(AnySource.inference))
        # current class (for inferring the type of cls and self arguments)
        self.current_class = None
        self.current_tobj = None
        self.current_dataclass_info = None
        self.current_dataclass_kw_only_active = False
        self.current_class_key = None
        self.active_type_params = ActiveTypeParams(self)
        self.in_type_alias_definition = False
        self.current_namedtuple_info = None
        self.current_synthetic_typeddict = None
        self.current_function_name = None
        self.current_function_info = None
        self.current_function_is_direct_method = False

        # async
        self.async_kind = AsyncFunctionKind.non_async
        self.is_generator = False  # set to True if this function is a generator
        # if true, we annotate each node we visit with its inferred value
        self.annotate = annotate
        # true if we're in the body of a comprehension's loop
        self.in_comprehension_body = False
        self.prefer_static_module_assignments = False
        self.options = checker.options

        if module is not None:
            self.module = module
            self.is_compiled = False
        else:
            self.module, self.is_compiled = self._load_module()

        if self.module is not None and hasattr(self.module, "__name__"):
            module_path = tuple(self.module.__name__.split("."))
            self.options = checker.options.for_module(module_path)
        self.output_format = self.options.get_value_for(OutputFormatOption)

        # Data storage objects
        self.unused_finder = unused_finder
        self.attribute_checker = attribute_checker
        self.arg_spec_cache = checker.arg_spec_cache
        self.reexport_tracker = checker.reexport_tracker
        if (
            self.attribute_checker is not None
            and self.module is not None
            and not self.is_compiled
        ):
            self.attribute_checker.record_module_examined(self.module.__name__)

        self.scopes = build_stacked_scopes(
            self.module,
            simplification_limit=self.options.get_value_for(UnionSimplificationLimit),
            options=self.options,
        )
        self.node_context = StackedContexts()
        self.asynq_checker = AsynqChecker(
            self.options, self.show_error, self.replace_node
        )
        self.yield_checker = YieldChecker(self)
        self.current_function = None
        self.expected_return_value = None
        self.current_enum_members = None
        self.is_async_def = False
        self.in_annotation = False
        self._treat_type_param_names_as_types = False
        self.in_union_decomposition = False
        self.collector = collector
        self.import_name_to_node = {}
        self.future_imports = set()  # active future imports in this file
        self._class_annotation_values: dict[ast.ClassDef, dict[Varname, Value]] = {}
        self.return_values = []
        self.error_for_implicit_any = self.options.is_error_code_enabled(
            ErrorCode.implicit_any
        )

        self._name_node_to_statement = None
        # Cache the return values of functions within this file, so that we can use them to
        # infer types. Previously, we cached this globally, but that makes things non-
        # deterministic because we'll start depending on the order modules are checked.
        self._argspec_to_retval = {}
        self._pending_overload_blocks = {}
        self._function_decorator_kinds_by_node = {}
        self._function_returns_self_by_node = {}
        self._type_alias_unguarded_refs_by_scope = {}
        self._method_cache = {}
        self._statement_types = set()
        self.final_members_initialized_in_init = {}
        self.final_members_requiring_init = {}
        self.enum_class_keys = set()
        self._fill_method_cache()

    def get_local_return_value(self, sig: MaybeSignature) -> Value | None:
        val, saved_sig = self._argspec_to_retval.get(id(sig), (None, None))
        if sig is not saved_sig:
            return None
        return val

    @property
    def current_class_type_params(self) -> Sequence[TypeParam] | None:
        return self.active_type_params.current_class_type_params()

    def make_type_object(self, typ: ClassKey) -> TypeObject:
        return self.checker.make_type_object(typ)

    def can_assume_compatibility(self, left: TypeObject, right: TypeObject) -> bool:
        return self.checker.can_assume_compatibility(left, right)

    def assume_compatibility(
        self, left: TypeObject, right: TypeObject
    ) -> AbstractContextManager[None]:
        return self.checker.assume_compatibility(left, right)

    def can_aliases_assume_compatibility(
        self, left: TypeAliasValue, right: TypeAliasValue
    ) -> bool:
        return self.checker.can_aliases_assume_compatibility(left, right)

    def aliases_assume_compatibility(
        self, left: TypeAliasValue, right: TypeAliasValue
    ) -> AbstractContextManager[None]:
        return self.checker.aliases_assume_compatibility(left, right)

    def get_relation_cache(self) -> dict[object, object] | None:
        return self.checker.get_relation_cache()

    def has_active_relation_assumptions(self) -> bool:
        return self.checker.has_active_relation_assumptions()

    def get_type_alias_cache(self) -> dict[object, TypeAlias]:
        return self.checker.get_type_alias_cache()

    def get_type_alias_source(self, key: object) -> TypeAlias | None:
        return self.checker.get_type_alias_source(key)

    def is_collecting_type_alias_source(self, key: object) -> bool:
        return (
            self._is_collecting()
            and self.module is not None
            and safe_getattr(key, "__module__", None) == self.module.__name__
        )

    def record_any_used(self) -> None:
        """Record that Any was used to secure a match."""
        pass

    def record_protocol_implementation(
        self, protocol: type[object], implementing_class: type[object]
    ) -> None:
        if self.attribute_checker is not None:
            self.attribute_checker.record_protocol_implementation(
                protocol, implementing_class
            )

    def is_instance_only_attribute(self, typ: ClassKey, attribute: str) -> bool:
        if self.attribute_checker is None:
            return False
        if isinstance(typ, type) and safe_hasattr(typ, attribute):
            return False
        class_keys = [
            entry.tobj.typ
            for entry in self.checker.make_type_object(typ).get_mro()
            if not entry.is_any and entry.tobj is not None
        ]
        return self.attribute_checker.is_instance_only_attribute(class_keys, attribute)

    def get_generic_bases(
        self, typ: ClassKey, generic_args: Sequence[Value] = ()
    ) -> GenericBases:
        return self.checker.get_generic_bases(typ, generic_args)

    def get_type_parameters(self, typ: ClassKey) -> Sequence[TypeParam]:
        return self.checker.get_type_parameters(typ)

    def get_signature(
        self, obj: object, is_asynq: bool = False
    ) -> ConcreteSignature | None:
        return self.checker.get_signature(obj, is_asynq=is_asynq)

    def __reduce_ex__(self, proto: object) -> tuple[type[object], tuple[object, ...]]:
        # Only pickle the attributes needed to get error reporting working
        return self.__class__, (self.filename, self.contents, self.tree, self.settings)

    def _get_import_failure_lineno(self, error: BaseException) -> int | None:
        target_filename = _maybe_normalize_filename(self.filename)

        tb = error.__traceback__
        lineno = None
        while tb is not None:
            frame_filename = _maybe_normalize_filename(tb.tb_frame.f_code.co_filename)
            if frame_filename == target_filename:
                lineno = tb.tb_lineno
            tb = tb.tb_next
        if lineno is not None:
            return lineno

        lineno = getattr(error, "lineno", None)
        if not isinstance(lineno, int) or lineno <= 0:
            return None

        error_filename = getattr(error, "filename", None)
        if error_filename is None:
            return lineno
        if _maybe_normalize_filename(error_filename) == target_filename:
            return lineno
        return None

    def _get_import_failure_node(
        self, error: BaseException
    ) -> ast.AST | node_visitor.FakeNode | None:
        lineno = self._get_import_failure_lineno(error)
        if lineno is not None:
            return node_visitor.FakeNode(lineno=lineno, col_offset=0)
        if self.tree is not None and self.tree.body:
            return self.tree.body[0]
        return None

    def _load_module(self) -> tuple[types.ModuleType | None, bool]:
        """Sets the module_path and module for this file."""
        if not self.filename:
            return None, False
        self.log(logging.INFO, "Checking file", (self.filename, os.getpid()))
        if self.is_code_only:
            mod = types.ModuleType(self.filename)
            mod.__file__ = self.filename
            previous_module = sys.modules.get(self.filename, _UNSET)
            sys.modules[self.filename] = mod
            try:
                exec(compile(self.contents, self.filename, "exec"), mod.__dict__)
            except KeyboardInterrupt:
                if previous_module is _UNSET:
                    sys.modules.pop(self.filename, None)
                else:
                    sys.modules[self.filename] = previous_module
                raise
            except BaseException as e:
                if previous_module is _UNSET:
                    sys.modules.pop(self.filename, None)
                else:
                    sys.modules[self.filename] = previous_module
                node = self._get_import_failure_node(e)
                self.show_error(
                    node,
                    f"Failed to execute code due to {e!r}",
                    error_code=ErrorCode.import_failed,
                )
                return None, False
            return mod, False
        import_paths = self.options.get_value_for(ImportPaths)

        try:
            return importer.load_module_from_file(
                self.filename, import_paths=[str(p) for p in import_paths]
            )
        except KeyboardInterrupt:  # pragma: no cover
            raise
        except BaseException as e:
            # don't re-raise the error, just proceed without a module object
            # this can happen with scripts that aren't intended to be imported
            if not self.has_file_level_ignore():
                node = self._get_import_failure_node(e)
                failure = self.show_error(
                    node,
                    f"Failed to import {self.filename} due to {e!r}",
                    error_code=ErrorCode.import_failed,
                )
                if failure is not None:
                    # Don't print a traceback if the error was suppressed.
                    traceback.print_exc()
            return None, False

    def check(self, ignore_missing_module: bool = False) -> list[node_visitor.Failure]:
        """Run the visitor on this module."""
        start_time = time.time()
        try:
            if self.is_compiled:  # pragma: no cover
                # skip compiled (Cythonized) files because pycroscope will misinterpret the
                # AST in some cases (for example, if a function was cdefed)
                return []
            if self.tree is None:  # pragma: no cover
                return self.all_failures
            if self.module is None and not ignore_missing_module:
                # Keep checking so we can surface non-import-related issues too.
                self.log(
                    logging.INFO,
                    "Continuing check despite missing module",
                    self.filename,
                )
            with override(self, "state", VisitorState.collect_names):
                self.visit(self.tree)
            self._pending_overload_blocks.clear()
            module_scope = self.scopes.module_scope()
            if isinstance(module_scope, ModuleScope):
                module_scope.start_check_phase()
            relation_cache = self.checker.get_relation_cache()
            if relation_cache is not None:
                # Collect-phase annotation evaluation may intentionally treat
                # later-defined names as unknowns, so relation results from that
                # phase are not always valid once the full module scope exists.
                relation_cache.clear()
            with override(self, "state", VisitorState.check_names):
                self.visit(self.tree)
                self._flush_pending_overload_blocks()
            self._pending_overload_blocks.clear()
            # This doesn't deal correctly with errors from the attribute checker. Therefore,
            # leaving this check disabled by default for now.
            self.show_errors_for_unused_ignores(ErrorCode.unused_ignore)
            self.show_errors_for_bare_ignores(ErrorCode.bare_ignore)
            if (
                self.module is not None
                and self.unused_finder is not None
                and not self.has_file_level_ignore()
            ):
                self.unused_finder.record_module_visited(self.module)
            if self.module is not None and self.module.__name__ is not None:
                self.reexport_tracker.record_module_completed(self.module.__name__)
        except node_visitor.VisitorError:
            raise
        except Exception as e:
            self.show_error(
                None,
                f"{traceback.format_exc()}\nInternal error: {e!r}",
                error_code=ErrorCode.internal_error,
            )
        # Recover memory used for the AST. We keep the visitor object around later in order
        # to show ClassAttributeChecker errors, but those don't need the full AST.
        # This is intentionally unsafe.
        self.tree = None  # static analysis: ignore[incompatible_assignment]
        self._argspec_to_retval.clear()
        end_time = time.time()
        message = f"{self.filename} took {end_time - start_time:.2f} s"
        self.logger.log(logging.INFO, message)
        return self.all_failures

    def visit(self, node: ast.AST) -> Value:
        """Visit a node and return the :class:`pycroscope.value.Value` corresponding
        to the node."""
        # inline self.node_context.add and the superclass's visit() for performance
        node_type = type(node)
        method = self._method_cache[node_type]
        self.node_context.contexts.append(node)
        try:
            # This part inlines ReplacingNodeVisitor.visit
            if node_type in self._statement_types:
                # inline override here
                old_statement = self.current_statement
                try:
                    # TODO: if we narrow on the "if node_type in ..." this should be accepted
                    # static analysis: ignore[incompatible_assignment]
                    self.current_statement = node
                    ret = method(node)
                finally:
                    self.current_statement = old_statement
            else:
                ret = method(node)
        except node_visitor.VisitorError:
            raise
        except Exception as e:
            self.show_error(
                node,
                f"{traceback.format_exc()}\nInternal error: {e!r}",
                error_code=ErrorCode.internal_error,
            )
            ret = AnyValue(AnySource.error)
        finally:
            self.node_context.contexts.pop()
        if ret is None:
            ret = VOID
        ret = self._postprocess_inferred_value(ret)
        if self.annotate:
            set_inferred_value(node, ret)
        if self.error_for_implicit_any:
            for val in ret.walk_values():
                if isinstance(val, AnyValue) and val.source is not AnySource.explicit:
                    self._show_error_if_checking(
                        node,
                        f"Inferred value contains Any: {ret}",
                        ErrorCode.implicit_any,
                    )
        return ret

    def _postprocess_inferred_value(self, value: Value) -> Value:
        if self.current_class_key is None:
            return value
        if not _is_literal_self_expression_value(value):
            return value
        return annotate_value(value, [SelfOwnerExtension(self.current_class_key)])

    def generic_visit(self, node: ast.AST) -> None:
        # Inlined version of ast.Visitor.generic_visit for performance.
        for _, value in ast.iter_fields(node):
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, ast.AST):
                        self.visit(item)
            elif isinstance(value, ast.AST):
                self.visit(value)

    def _fill_method_cache(self) -> None:
        for typ in get_subclasses_recursively(ast.AST):
            method = "visit_" + typ.__name__
            visitor = getattr(self, method, self.generic_visit)
            self._method_cache[typ] = visitor
            if issubclass(typ, ast.stmt):
                self._statement_types.add(typ)

    def _is_collecting(self) -> bool:
        return self.state == VisitorState.collect_names

    def _is_checking(self) -> bool:
        return self.state == VisitorState.check_names

    def _show_error_if_checking(
        self,
        node: ast.AST,
        msg: str | None = None,
        error_code: Error | None = None,
        *,
        replacement: node_visitor.Replacement | None = None,
        detail: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> None:
        """We usually should show errors only in the check_names state to avoid duplicate errors."""
        if self._is_checking():
            self.show_error(
                node,
                msg,
                error_code=error_code,
                replacement=replacement,
                detail=detail,
                extra_metadata=extra_metadata,
            )

    def _set_name_in_scope(
        self,
        varname: str,
        node: ast.AST,
        value: Value | None = AnyValue(AnySource.inference),
        *,
        private: bool = False,
        lookup_node: object = None,
        synthetic_initializer: Value | None | Literal[_UNSET] = _UNSET,
        record_synthetic_symbol: bool = True,
        check_incompatible_override: bool = True,
    ) -> tuple[Value, VarnameOrigin]:
        if lookup_node is None:
            lookup_node = node

        current_scope = self.scopes.current_scope()
        if self.ann_assign_type is not None:
            expected_type, is_final = self.ann_assign_type
            if not current_scope.set_declared_type(
                varname, expected_type, is_final, node
            ):
                self._show_error_if_checking(
                    node, f"{varname} already declared", ErrorCode.already_declared
                )

        else:
            declared_type = current_scope.get_declared_type(varname)
            if (
                declared_type is not None
                and value is not None
                and not (
                    self.in_type_alias_definition
                    and isinstance(declared_type, TypeAliasValue)
                )
            ):
                can_assign = has_relation(
                    declared_type, value, Relation.ASSIGNABLE, self
                )
                if isinstance(can_assign, CanAssignError):
                    self._show_error_if_checking(
                        node,
                        f"Incompatible assignment: expected {declared_type}, got {value}",
                        error_code=ErrorCode.incompatible_assignment,
                        detail=can_assign.display(),
                    )
            if current_scope.is_final(varname):
                self._show_error_if_checking(
                    node,
                    f"Cannot assign to final name {varname}",
                    ErrorCode.incompatible_assignment,
                )

        if (
            current_scope is self._skipped_scope
            and isinstance(node, ast.Name)
            and value is not None
        ):
            # Keep writes visible to subsequent reads in unreachable code
            # without propagating them to global or nonlocal bindings.
            if isinstance(current_scope, FunctionScope):
                current_scope.record_skipped_local(varname)
                return value, current_scope.set_in_subscope(varname, value, lookup_node)
            return value, EMPTY_ORIGIN

        scope_type = current_scope.scope_type
        if scope_type == ScopeType.module_scope:
            if (
                self._is_checking()
                and self.module is None
                and value is not None
                and isinstance(current_scope, ModuleScope)
            ):
                current_scope.mark_name_bound_in_check(varname)
            if (
                self.module is not None
                and self.module.__name__ is not None
                and not private
            ):
                self.reexport_tracker.record_exported_attribute(
                    self.module.__name__, varname
                )
            if varname in current_scope.variables:
                existing, _ = current_scope.get_local(
                    varname, lookup_node, self.state, can_assign_ctx=self
                )
                if self._is_checking() and value is not None:
                    if self.prefer_static_module_assignments:
                        current_scope.variables[varname] = value
                        return value, EMPTY_ORIGIN
                    if self.module is None:
                        # If module import failed, collected module-scope values are
                        # provisional. Prefer check-pass static inference, but keep
                        # declared types for annotated names.
                        declared_type = current_scope.get_declared_type(varname)
                        if declared_type is not None:
                            stored_value = (
                                value
                                if isinstance(value, SyntheticTypeFormValue)
                                else declared_type
                            )
                            current_scope.variables[varname] = stored_value
                            return stored_value, EMPTY_ORIGIN
                        current_scope.variables[varname] = value
                        return value, EMPTY_ORIGIN
                    if isinstance(value, AnnotatedValue) and value.has_metadata_of_type(
                        DefiniteValueExtension
                    ):
                        current_scope.variables[varname] = value
                        return value, EMPTY_ORIGIN
                    # Runtime module loading can populate values that differ from
                    # static typing semantics for typing helper calls.
                    if isinstance(existing, KnownValue) and isinstance(
                        value, TypeFormValue
                    ):
                        current_scope.variables[varname] = value
                        return value, EMPTY_ORIGIN
                    if isinstance(existing, KnownValue) and isinstance(
                        value, PartialCallValue
                    ):
                        if (
                            is_typing_object(existing, "TypeVar")
                            or is_typing_object(existing, "ParamSpec")
                            or is_typing_object(existing, "TypeVarTuple")
                        ) and (
                            is_typing_object(value, "TypeVar")
                            or is_typing_object(value, "ParamSpec")
                            or is_typing_object(value, "TypeVarTuple")
                        ):
                            current_scope.variables[varname] = value
                            return value, EMPTY_ORIGIN
                    if isinstance(existing, TypeAliasValue) and not isinstance(
                        value, TypeAliasValue
                    ):
                        # Keep explicit TypeAlias declarations usable at runtime
                        # (e.g. ListAlias()) while still preserving alias metadata
                        # in declared_types for annotation contexts.
                        current_scope.variables[varname] = value
                        return value, EMPTY_ORIGIN
                    # Generic aliases like list[int]() evaluate at runtime to plain
                    # instances (e.g. []), so preserve static generic information.
                    if isinstance(existing, KnownValue) and isinstance(
                        value, GenericValue
                    ):
                        if (
                            isinstance(value.typ, type)
                            and isinstance(existing.val, value.typ)
                        ) or (
                            isinstance(value.typ, ClassOwner)
                            and stringify_object(type(existing.val)) == str(value.typ)
                        ):
                            current_scope.variables[varname] = value
                            return value, EMPTY_ORIGIN
                    # Runtime module loading can execute later statements before
                    # analysis and leave stale concrete dataclass instances in
                    # module scope. Prefer static constructor result types for
                    # local dataclass instances so late runtime side effects
                    # don't leak into earlier annotation checks.
                    if isinstance(existing, KnownValue) and isinstance(
                        value, TypedValue
                    ):
                        if (
                            isinstance(value.typ, type)
                            and is_dataclass_type(value.typ)
                            and safe_isinstance(existing.val, value.typ)
                            and self.module is not None
                            and value.typ.__module__ == self.module.__name__
                        ):
                            current_scope.variables[varname] = value
                            return value, EMPTY_ORIGIN
                    if isinstance(value, AnnotatedValue) and value.has_metadata_of_type(
                        DataclassTransformExtension
                    ):
                        current_scope.variables[varname] = value
                        return value, EMPTY_ORIGIN
                if (
                    scope_type == ScopeType.class_scope
                    and self._is_checking()
                    and value is not None
                    and record_synthetic_symbol
                ):
                    resolved_synthetic_initializer = (
                        value
                        if synthetic_initializer is _UNSET
                        else synthetic_initializer
                    )
                    self._set_synthetic_class_attribute(
                        varname,
                        initializer=resolved_synthetic_initializer,
                        node=node,
                        force_nonmember=(
                            isinstance(self.current_statement, ast.AnnAssign)
                            and self.current_statement.value is None
                            and self.current_class_key is not None
                            and self._is_enum_class_key(self.current_class_key)
                        ),
                    )
                return existing, EMPTY_ORIGIN
        synthetic_symbol_recorded = False
        if (
            scope_type == ScopeType.class_scope
            and value is not None
            and record_synthetic_symbol
        ):
            resolved_synthetic_initializer = (
                value if synthetic_initializer is _UNSET else synthetic_initializer
            )
            self._set_synthetic_class_attribute(
                varname,
                initializer=resolved_synthetic_initializer,
                node=node,
                force_nonmember=(
                    isinstance(self.current_statement, ast.AnnAssign)
                    and self.current_statement.value is None
                    and self.current_class_key is not None
                    and self._is_enum_class_key(self.current_class_key)
                ),
            )
            synthetic_symbol_recorded = True
        if scope_type == ScopeType.class_scope:
            if value is not None and check_incompatible_override:
                self._check_for_incompatible_overrides(varname, node, value)
            self._check_for_class_variable_redefinition(varname, node)
        if value is None:
            return AnyValue(AnySource.inference), EMPTY_ORIGIN
        if (
            current_scope.annotation_values is not None
            and self._is_collecting()
            and not (
                isinstance(self.current_statement, ast.AnnAssign)
                and self.current_statement.value is None
            )
        ):
            # Annotation-only declarations do not bind names in the class namespace.
            current_scope.annotation_values[varname] = value
        origin = current_scope.set(varname, value, lookup_node, self.state)
        if (
            scope_type == ScopeType.class_scope
            and record_synthetic_symbol
            and not synthetic_symbol_recorded
        ):
            resolved_synthetic_initializer = (
                value if synthetic_initializer is _UNSET else synthetic_initializer
            )
            self._set_synthetic_class_attribute(
                varname,
                initializer=resolved_synthetic_initializer,
                node=node,
                force_nonmember=(
                    isinstance(self.current_statement, ast.AnnAssign)
                    and self.current_statement.value is None
                    and self.current_class_key is not None
                    and self._is_enum_class_key(self.current_class_key)
                ),
            )
        return value, origin

    def _current_synthetic_overlay_type_object(self) -> TypeObject | None:
        # This is intentionally narrower than self.current_tobj: current_tobj tracks
        # the class currently being analyzed, while this helper answers whether that
        # class currently has a synthetic overlay. Callers that mutate synthetic
        # symbols must preserve that distinction until we can remove overlays
        # entirely.
        current_class = self.current_class
        if current_class is None:
            return None
        synthetic_class = self.checker.get_synthetic_class(current_class)
        if synthetic_class is None:
            return None
        return synthetic_class.get_type_object(self.checker)

    def _get_declared_symbol_initializer(
        self, type_object: TypeObject, name: str
    ) -> Value | None:
        symbol = type_object.get_synthetic_declared_symbols().get(name)
        if symbol is None:
            return None
        return symbol.initializer

    def _prepare_synthetic_class_binding(
        self,
        name: str,
        initializer: Value | None,
        *,
        node: ast.AST | None = None,
        force_nonmember: bool = False,
    ) -> tuple[str, Value | None, bool]:
        synthetic_name = name
        synthetic_initializer = initializer
        enum_member_is_method = False
        if isinstance(
            self.current_class, (type, ClassOwner)
        ) and self._is_enum_class_key(self.current_class):
            class_name = self._current_class_name_from_context()
            if class_name is not None:
                mangled = _mangle_private_enum_name(class_name, name)
                if mangled is not None:
                    synthetic_name = mangled
                    if isinstance(synthetic_initializer, KnownValue):
                        synthetic_initializer = TypedValue(
                            type(synthetic_initializer.val)
                        )
            if (
                synthetic_name == name
                and self.current_function_name is None
                and not synthetic_name.startswith("_")
                and synthetic_initializer is not None
            ):
                unwrapped, forced_member, forced_nonmember = (
                    _unwrap_enum_member_wrapper(synthetic_initializer)
                )
                forced_nonmember = forced_nonmember or force_nonmember
                if forced_member or (
                    not forced_nonmember
                    and not _is_nonmember_enum_assignment_value(unwrapped, self)
                ):
                    synthetic_initializer = (
                        self._get_enclosing_class_value_for_method()
                        or TypedValue(self.current_class)
                    )
                    enum_member_is_method = isinstance(
                        node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                    )
                elif forced_nonmember:
                    synthetic_initializer = unwrapped
        return synthetic_name, synthetic_initializer, enum_member_is_method

    def _set_complete_synthetic_class_symbol(
        self,
        name: str,
        *,
        type_object: TypeObject | None = None,
        initializer: Value | None = None,
        node: ast.AST | None = None,
        annotation: Value | None = None,
        qualifiers: frozenset[Qualifier] = frozenset(),
        function_decorators: frozenset[FunctionDecorator] = frozenset(),
        is_instance_only: bool = False,
        is_method: bool = False,
        deprecation_message: str | None = None,
        property_info: PropertyInfo | None = None,
        dataclass_field: DataclassFieldInfo | None = None,
        force_nonmember: bool = False,
    ) -> None:
        if type_object is None:
            type_object = self._current_synthetic_overlay_type_object()
        if type_object is None:
            return
        synthetic_name, synthetic_initializer, enum_member_is_method = (
            self._prepare_synthetic_class_binding(
                name, initializer, node=node, force_nonmember=force_nonmember
            )
        )
        if enum_member_is_method:
            is_method = False
        if property_info is not None and (
            synthetic_initializer is None
            or not is_property_initializer(synthetic_initializer)
        ):
            synthetic_initializer = None
        type_object.set_declared_symbol(
            synthetic_name,
            ClassSymbol(
                annotation=annotation,
                qualifiers=qualifiers,
                is_instance_only=is_instance_only,
                is_method=is_method,
                function_decorators=function_decorators,
                deprecation_message=deprecation_message,
                property_info=property_info,
                initializer=synthetic_initializer,
                dataclass_field=dataclass_field,
            ),
        )

    def _should_add_class_body_method_to_synthetic_overlay(
        self,
        synthetic_type: TypeObject,
        method_name: str,
        dataclass_semantics: DataclassInfo | None,
    ) -> bool:
        if not isinstance(synthetic_type.typ, type):
            return True
        if dataclass_semantics is None:
            return True
        return method_name in dataclass_helpers.DATACLASS_MANAGED_METHODS

    def _apply_synthetic_method_symbol_flags(
        self,
        synthetic_type: TypeObject,
        node: ast.ClassDef,
        dataclass_semantics: DataclassInfo | None = None,
    ) -> None:
        for method_name, (
            function_decorators
        ) in self._get_synthetic_method_symbol_flags(node).items():
            if not self._should_add_class_body_method_to_synthetic_overlay(
                synthetic_type, method_name, dataclass_semantics
            ):
                continue
            existing = synthetic_type.get_declared_symbol(method_name)
            if existing is not None and not existing.is_method:
                continue
            initializer = self._get_declared_symbol_initializer(
                synthetic_type, method_name
            ) or AnyValue(AnySource.from_another)
            synthetic_type.add_declared_symbol(
                method_name,
                ClassSymbol(
                    is_method=True,
                    function_decorators=function_decorators,
                    initializer=initializer,
                ),
            )

    def _populate_synthetic_class_from_scope(
        self,
        node: ast.ClassDef,
        synthetic_class: SyntheticClassObjectValue,
        class_scope_values: Mapping[str, Value],
        dataclass_semantics: DataclassInfo | None,
        *,
        class_key: ClassKey | None = None,
    ) -> None:
        synthetic_type = synthetic_class.get_type_object(self.checker)
        for name, attr_value in class_scope_values.items():
            if name.startswith("%"):
                continue
            synthetic_name = name
            if class_key is not None and self._is_enum_class_key(class_key):
                mangled = _mangle_private_enum_name(node.name, name)
                if mangled is not None:
                    synthetic_name = mangled
            if synthetic_type.get_declared_symbol(synthetic_name) is not None:
                continue
            self._set_synthetic_member_on_type_object(
                synthetic_type, synthetic_name, initializer=attr_value
            )
        self._apply_synthetic_method_symbol_flags(
            synthetic_type, node, dataclass_semantics
        )
        dataclass_helpers.apply_synthetic_attributes(
            dataclass_semantics,
            type_object=synthetic_type,
            get_slot_names=self._dataclass_slot_names_from_type,
            get_field_parameters=self.checker.get_synthetic_dataclass_field_parameters,
        )
        self._apply_synthetic_enum_semantics(node, synthetic_type)
        self.checker.register_synthetic_class(synthetic_class)

    def _make_updated_synthetic_symbol(
        self,
        existing: ClassSymbol | None,
        *,
        annotation: Value | None = None,
        add_qualifiers: Iterable[Qualifier] = (),
        is_instance_only: bool | None = None,
        is_method: bool | None = None,
        function_decorators: frozenset[FunctionDecorator],
        deprecation_message: str | None = None,
        property_info: PropertyInfo | None = None,
        initializer: Value | None | Literal[_UNSET] = _UNSET,
        preserve_existing_initializer: bool = True,
        property_initializer_must_be_property: bool = False,
    ) -> ClassSymbol:
        base = existing or ClassSymbol()
        qualifiers = set(existing.qualifiers if existing is not None else ())
        qualifiers.update(add_qualifiers)
        annotation = annotation if annotation is not None else base.annotation
        deprecation_message = (
            base.deprecation_message
            if deprecation_message is None
            else deprecation_message
        )
        is_instance_only = (
            base.is_instance_only if is_instance_only is None else is_instance_only
        )
        dataclass_field = base.dataclass_field
        resolved_property_info = (
            property_info
            if property_info is not None
            else existing.property_info if existing is not None else None
        )
        if resolved_property_info is not None:
            if initializer is _UNSET:
                resolved_initializer = (
                    base.initializer if base.property_info is not None else None
                )
            elif initializer is not None and (
                not property_initializer_must_be_property
                or is_property_initializer(initializer)
            ):
                resolved_initializer = initializer
            else:
                resolved_initializer = (
                    base.initializer if base.property_info is not None else None
                )
            return ClassSymbol(
                annotation=annotation,
                qualifiers=frozenset(qualifiers),
                is_instance_only=is_instance_only,
                is_method=False if is_method is None else is_method,
                function_decorators=function_decorators,
                deprecation_message=deprecation_message,
                property_info=resolved_property_info,
                initializer=resolved_initializer,
                dataclass_field=dataclass_field,
            )
        return ClassSymbol(
            annotation=annotation,
            qualifiers=frozenset(qualifiers),
            is_instance_only=is_instance_only,
            is_method=base.is_method if is_method is None else is_method,
            function_decorators=base.function_decorators | function_decorators,
            deprecation_message=deprecation_message,
            property_info=None,
            initializer=(
                base.initializer
                if initializer is _UNSET and preserve_existing_initializer
                else None if initializer is _UNSET else initializer
            ),
            dataclass_field=dataclass_field,
        )

    def _update_synthetic_declared_symbol(
        self,
        name: str,
        *,
        annotation: Value | None = None,
        add_qualifiers: Iterable[Qualifier] = (),
        is_instance_only: bool | None = None,
        is_method: bool | None = None,
        function_decorators: frozenset[FunctionDecorator] = frozenset(),
        deprecation_message: str | None = None,
        property_info: PropertyInfo | None = None,
        initializer: Value | None | Literal[_UNSET] = _UNSET,
    ) -> None:
        type_object = self.current_tobj
        if type_object is None:
            return
        type_object.set_declared_symbol(
            name,
            self._make_updated_synthetic_symbol(
                type_object.get_synthetic_declared_symbols().get(name),
                annotation=annotation,
                add_qualifiers=add_qualifiers,
                is_instance_only=is_instance_only,
                is_method=is_method,
                function_decorators=function_decorators,
                deprecation_message=deprecation_message,
                property_info=property_info,
                initializer=initializer,
            ),
        )

    def _set_synthetic_member_on_type_object(
        self,
        type_object: TypeObject,
        name: str,
        *,
        initializer: Value | None = None,
        annotation: Value | None = None,
        is_method: bool | None = None,
        function_decorators: frozenset[FunctionDecorator] = frozenset(),
        property_info: PropertyInfo | None = None,
    ) -> None:
        type_object.set_declared_symbol(
            name,
            self._make_updated_synthetic_symbol(
                type_object.get_synthetic_declared_symbols().get(name),
                annotation=annotation,
                is_method=is_method,
                function_decorators=function_decorators,
                property_info=property_info,
                initializer=initializer,
                preserve_existing_initializer=False,
                property_initializer_must_be_property=True,
            ),
        )

    def _set_synthetic_class_attribute(
        self,
        name: str,
        *,
        initializer: Value | None = None,
        node: ast.AST | None = None,
        annotation: Value | None = None,
        force_nonmember: bool = False,
    ) -> None:
        declared_annotation = annotation
        if self.ann_assign_type is not None and self.ann_assign_type[0] is not None:
            declared_annotation = self.ann_assign_type[0]
        if self._initializer_needs_runtime_synthetic_overlay(initializer):
            type_object = self.current_tobj
        else:
            type_object = self._current_synthetic_overlay_type_object()
        if type_object is None:
            return
        synthetic_name, synthetic_initializer, enum_member_is_method = (
            self._prepare_synthetic_class_binding(
                name, initializer, node=node, force_nonmember=force_nonmember
            )
        )
        is_method = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        if enum_member_is_method:
            is_method = False
        function_decorators: frozenset[FunctionDecorator] = frozenset()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function_decorators = self._synthetic_method_symbol_flags(node)
        has_initializer = True
        if (
            isinstance(node, ast.AnnAssign)
            and node.value is None
            and declared_annotation is not None
        ):
            has_initializer = False
        self._set_synthetic_member_on_type_object(
            type_object,
            synthetic_name,
            initializer=synthetic_initializer,
            annotation=declared_annotation,
            is_method=is_method,
            function_decorators=function_decorators,
        )
        if not has_initializer:
            self._update_synthetic_declared_symbol(synthetic_name, initializer=None)
        symbol = type_object.get_declared_symbol(synthetic_name)
        if (
            force_nonmember
            and isinstance(node, ast.AnnAssign)
            and node.value is None
            and symbol is not None
            and not symbol.is_classvar
        ):
            self._update_synthetic_declared_symbol(
                synthetic_name, is_instance_only=True
            )
        elif symbol is None or symbol.dataclass_field is None or symbol.is_classvar:
            self._update_synthetic_declared_symbol(
                synthetic_name, is_instance_only=False
            )

    def _initializer_needs_runtime_synthetic_overlay(self, value: Value | None) -> bool:
        if value is None:
            return False
        value = replace_fallback(value)
        if isinstance(value, AnnotatedValue):
            return self._initializer_needs_runtime_synthetic_overlay(value.value)
        if isinstance(
            value,
            (
                GenericValue,
                SequenceValue,
                DictIncompleteValue,
                TypedDictValue,
                TypeVarValue,
                TypeVarTupleValue,
                PartialValue,
            ),
        ):
            return True
        if isinstance(value, (MultiValuedValue, IntersectionValue)):
            return any(
                self._initializer_needs_runtime_synthetic_overlay(subval)
                for subval in value.vals
            )
        return False

    def _record_complete_synthetic_function_symbol(
        self, node: FunctionDefNode, info: FunctionInfo, function_value: Value
    ) -> None:
        if self.scopes.scope_type() is not ScopeType.class_scope:
            return
        class_name = self._current_class_name_from_context()
        if class_name is None:
            return
        synthetic_type = self._current_synthetic_overlay_type_object()
        function_is_descriptor = self._is_decorated_descriptor_result(
            info, function_value
        )
        if synthetic_type is None and function_is_descriptor:
            synthetic_type = self.current_tobj
        if synthetic_type is None:
            return
        if not self._should_add_class_body_method_to_synthetic_overlay(
            synthetic_type, node.name, self.current_dataclass_info
        ):
            return

        deprecation_message = self._deprecation_message_from_value(
            function_value
        ) or self._deprecation_message_from_decorators(info.decorators)
        if self._is_property_getter(info):
            getter = self._property_accessor_function_value(info, function_value)
            fget = info.get_symbol(getter, deprecation_message)
            self._set_complete_synthetic_class_symbol(
                node.name,
                node=node,
                initializer=TypedValue(property),
                is_instance_only=False,
                property_info=PropertyInfo(fget=fget),
            )
            return

        mutator = _property_mutator(node)
        if mutator is None:
            self._set_complete_synthetic_class_symbol(
                node.name,
                type_object=synthetic_type,
                initializer=function_value,
                node=node,
                is_instance_only=False,
                is_method=not function_is_descriptor,
                function_decorators=info.decorator_kinds,
                deprecation_message=deprecation_message,
            )
            return

        accessor_kind, target_name = mutator
        mangled_target = _mangle_class_attribute_name(class_name, target_name)
        accessor_value = self._property_accessor_function_value(info, function_value)
        accessor_symbol = info.get_symbol(accessor_value, deprecation_message)
        existing = synthetic_type.get_declared_symbol(mangled_target)
        existing_property_info = (
            existing.property_info if existing is not None else None
        )
        property_info = existing_property_info or PropertyInfo(fget=None)
        property_info = property_info.with_accessor(accessor_kind, accessor_symbol)
        self._set_complete_synthetic_class_symbol(
            target_name,
            node=node,
            initializer=(
                existing.initializer if existing is not None else TypedValue(property)
            ),
            qualifiers=existing.qualifiers if existing is not None else frozenset(),
            is_instance_only=(
                existing.is_instance_only if existing is not None else False
            ),
            property_info=property_info,
        )

    def _is_property_getter(self, info: FunctionInfo) -> bool:
        return any(
            isinstance(unapplied, KnownValue) and unapplied.val is property
            for unapplied, _, _ in info.decorators
        )

    def _is_decorated_descriptor_result(self, info: FunctionInfo, value: Value) -> bool:
        return (
            bool(info.decorators)
            and FunctionDecorator.classmethod not in info.decorator_kinds
            and FunctionDecorator.staticmethod not in info.decorator_kinds
            and is_nonmethod_descriptor(value, self)
        )

    def _property_accessor_function_value(
        self, info: FunctionInfo, function_value: Value
    ) -> Value:
        function_fallback = replace_fallback(function_value)
        if isinstance(function_fallback, CallableValue) and isinstance(
            function_fallback.signature, OverloadedSignature
        ):
            return function_value
        return self._undecorated_function_value(info)

    def _property_access_kind(self, info: FunctionInfo) -> PropertyAccessKind | None:
        if self._is_property_getter(info):
            return PropertyAccessKind.read
        mutator = _property_mutator(info.node)
        if mutator is None:
            return None
        return mutator[0]

    def _undecorated_function_value(self, info: FunctionInfo) -> Value:
        return compute_value_of_function(replace(info, decorators=[]), self)

    def _deprecation_message_from_value(self, value: Value) -> str | None:
        value = replace_fallback(value)
        if isinstance(value, AnnotatedValue):
            for metadata in value.get_metadata_of_type(DeprecatedExtension):
                return metadata.deprecation_message
            return self._deprecation_message_from_value(value.value)
        if isinstance(value, CallableValue):
            if isinstance(value.signature, Signature):
                return value.signature.deprecated
            return None
        if isinstance(value, KnownValue):
            deprecated = safe_getattr(value.val, "__deprecated__", None)
            if safe_isinstance(deprecated, str):
                return deprecated
        return None

    def _deprecation_message_from_decorators(
        self, decorators: DecoratorValues
    ) -> str | None:
        for unapplied, _, node in decorators:
            if not (
                isinstance(unapplied, KnownValue)
                and is_deprecated_decorator(unapplied.val)
                and isinstance(node, ast.Call)
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                continue
            return node.args[0].value
        return None

    def _is_instance_only_symbol(self, symbol: ClassSymbol | None) -> bool:
        return (
            symbol is not None
            and symbol.is_instance_only
            and not symbol.is_classvar
            and not symbol.is_initvar
        )

    def _get_type_object_attribute_match_for_class_key(
        self, class_key: ClassKey, attr_name: str
    ) -> tuple[str, TypeObjectAttribute] | None:
        type_object = self.checker.make_type_object(class_key)
        class_name = (
            class_key.__name__
            if isinstance(class_key, type)
            else class_key.qualname.rsplit(".", maxsplit=1)[-1]
        )
        for candidate in self._property_attr_candidates(attr_name, class_name):
            attribute = type_object.get_attribute(
                candidate, AttributePolicy(receiver=TypedValue(class_key), visitor=self)
            )
            if attribute is not None:
                return candidate, attribute
        return None

    def _is_classvar_member_for_initialization(
        self, class_key: ClassKey, attr_name: str
    ) -> bool:
        symbol = self.checker.make_type_object(class_key).get_declared_symbol_from_mro(
            attr_name, self
        )
        return symbol is not None and symbol.is_classvar

    def _is_readonly_member_for_initialization(
        self, class_key: ClassKey, attr_name: str
    ) -> bool:
        type_object = self.checker.make_type_object(class_key)
        if type_object.is_protocol():
            return False
        symbol = type_object.get_declared_symbol_from_mro(attr_name, self)
        return symbol is not None and symbol.is_readonly

    def _is_instance_only_member(self, class_key: ClassKey, attr_name: str) -> bool:
        match = self._get_type_object_attribute_match_for_class_key(
            class_key, attr_name
        )
        return match is not None and self._is_instance_only_symbol(match[1].symbol)

    def _contains_classvar_type_parameter(self, value: Value) -> bool:
        for subval in value.walk_values():
            if isinstance(subval, TypeVarValue):
                if subval.typevar_param.is_self:
                    continue
                return True
            if isinstance(subval, InputSigValue) and isinstance(
                subval.input_sig, ParamSpecParam
            ):
                return True
        return False

    def _bound_type_param_identities_for_function(
        self, info: FunctionInfo | None
    ) -> set[object]:
        if info is None:
            return set()
        identities: set[object] = {
            type_param.typevar
            for type_param in info.type_params
            if isinstance(type_param, TypeVarParam)
        }
        for param_info in info.params:
            identities.update(
                self._type_param_identities_in_value(param_info.param.annotation)
            )
        if info.return_annotation is not None:
            identities.update(
                self._type_param_identities_in_value(info.return_annotation)
            )
        return identities

    def _type_param_identities_in_value(self, value: Value) -> set[object]:
        if isinstance(value, TypeAliasValue):
            return set()
        identities: set[object] = set()
        for subval in value.walk_unique_values():
            if isinstance(subval, TypeAliasValue):
                continue
            type_param = _type_param_value_from_value(subval, self)
            if isinstance(type_param, TypeVarParam) and not type_param.is_self:
                identities.add(type_param.typevar)
        return identities

    def _node_contains_type_param_reference(self, node: ast.AST) -> bool:
        for subnode, _ in _iter_loaded_name_nodes(node):
            resolved, _ = self.resolve_name(
                subnode, error_node=subnode, suppress_errors=True
            )
            for subval in flatten_values(resolved, unwrap_annotated=True):
                identity = _type_param_identity(subval, self)
                if identity is not None and is_instance_of_typing_name(
                    identity, "TypeVar"
                ):
                    return True
        return False

    def _class_body_type_alias_disallowed_type_param_identities(
        self,
    ) -> set[object] | None:
        if self.scopes.scope_type() != ScopeType.class_scope:
            return None
        identities = self.active_type_params.current_annotation_identities()
        result: set[object] = set()
        for identity in identities:
            result.add(identity)
        return result or None

    def _evaluate_type_alias_node(
        self,
        value_node: ast.AST,
        *,
        suppress_errors: bool,
        disallowed_type_param_identities: set[object] | None = None,
    ) -> Value:
        with (
            override(self, "in_annotation", True),
            override(self, "in_type_alias_definition", True),
            self.active_type_params.disallow(disallowed_type_param_identities or ()),
        ):
            return annotation_expr_from_ast(
                value_node, visitor=self, suppress_errors=suppress_errors
            ).to_value(allow_qualifiers=True, allow_empty=True)

    def _has_base_attribute(self, varname: str, node: ast.AST) -> bool:
        if self.current_tobj is None:
            return False
        if self.current_tobj.has_any_base():
            return True
        for base_value in self.current_tobj.get_direct_bases():
            if isinstance(base_value, AnyValue):
                return True
            base_tobj = self.checker.make_type_object(base_value.typ)
            attr = base_tobj.get_attribute(
                varname, AttributePolicy(receiver=base_value, visitor=self, node=node)
            )
            if attr is not None:
                return True
        return False

    def _check_for_incompatible_overrides(
        self,
        varname: str,
        node: ast.AST,
        value: Value,
        *,
        allow_collecting: bool = False,
    ) -> None:
        if self.current_tobj is None or self.current_class is None:
            return
        if varname == "__post_init__" and self.current_tobj.is_dataclass():
            # Dataclasses synthesize the expected __post_init__ contract from InitVar
            # fields, so generic override rules are too strict here.
            return
        if varname == "_ignore_" and self.current_tobj.is_enum():
            # Enum consumes this directive while constructing the class. Its runtime
            # accepts iterable forms that are intentionally broader than the stub for
            # Enum._ignore_, so it is not an ordinary override.
            return
        if varname in self.options.get_value_for(IgnoredForIncompatibleOverride):
            return
        if varname.startswith("__") and not varname.endswith("__"):
            return
        policy = AttributePolicy(
            receiver=TypedValue(self.current_class),
            visitor=self,
            node=node,
            prefer_symbolic=True,
        )
        synthetic_child_type = self._current_synthetic_overlay_type_object()
        child_type_object = (
            synthetic_child_type
            if synthetic_child_type is not None
            and synthetic_child_type.get_declared_symbol(varname) is not None
            else self.current_tobj
        )
        with self.catch_errors():
            child_attr = child_type_object.get_attribute(varname, policy)
        if child_attr is None:
            return
        if (
            varname in _IGNORED_OVERRIDE_METADATA_ATTRIBUTES
            and FunctionDecorator.override not in child_attr.symbol.function_decorators
        ):
            return

        for base_value in self.current_tobj.get_direct_bases():
            if isinstance(base_value, AnyValue):
                continue
            base_tobj = self.checker.make_type_object(base_value.typ)
            with self.catch_errors():
                base_attr = base_tobj.get_attribute(
                    varname,
                    AttributePolicy(
                        receiver=base_value,
                        visitor=self,
                        node=node,
                        prefer_symbolic=True,
                    ),
                )
            if base_attr is None:
                continue
            if base_attr.symbol.is_final:
                self._show_error_if_checking(
                    node,
                    f"Cannot override final attribute {varname}",
                    ErrorCode.incompatible_override,
                )
                continue
            can_assign = is_compatible_attribute(
                varname, base_attr, child_attr, Relation.ASSIGNABLE, self
            )
            if isinstance(can_assign, CanAssignError):
                error_args = (
                    node,
                    f"Value of {varname} incompatible with base class {base_attr.owner}",
                    ErrorCode.incompatible_override,
                )
                if allow_collecting and self._is_collecting():
                    self.show_error(*error_args, detail=str(can_assign))
                else:
                    self._show_error_if_checking(*error_args, detail=str(can_assign))

    def display_value(self, value: Value) -> str:
        return self.checker.display_value(value)

    def _check_for_class_variable_redefinition(
        self, varname: str, node: ast.AST
    ) -> None:
        # Loops revisit their bindings during collection. Report duplicates only
        # during the checking pass, when each class statement is processed once.
        if self._is_collecting():
            return
        current_scope = self.scopes.current_scope()
        if varname not in current_scope.variables:
            return

        # Exclude cases where we do @<property>.setter. During synthetic class
        # analysis current_class can be a string, so inspect the existing scope
        # value directly rather than accessing current_class.__dict__.
        existing_value = replace_fallback(current_scope.variables[varname])
        for subval in flatten_values(existing_value):
            if isinstance(subval, KnownValue) and isinstance(subval.val, property):
                return
            if isinstance(subval, TypedValue) and subval.typ is property:
                return

        # allow augmenting an attribute
        if isinstance(self.current_statement, ast.AugAssign):
            return

        if isinstance(self.current_statement, ast.ClassDef):
            for subval in flatten_values(existing_value):
                if (
                    isinstance(subval, SyntheticClassObjectValue)
                    and subval.name == self.current_statement.name
                ):
                    return

        self.show_error(
            node,
            f"Name {varname} is already defined",
            error_code=ErrorCode.class_variable_redefinition,
        )

    def resolve_name(
        self,
        node: ast.Name,
        *,
        error_node: ast.AST | None = None,
        suppress_errors: bool = False,
        from_annotation: bool = False,
    ) -> tuple[Value, VarnameOrigin]:
        """Resolves a Name node to a value.

        :param node: Node to resolve the name from
        :type node: ast.AST

        :param error_node: If given, this AST node is used instead of `node`
                           for displaying errors.
        :type error_node: Optional[ast.AST]

        :param suppress_errors: If True, do not produce errors if the name is
                                undefined.
        :type suppress_errors: bool

        :param from_annotation: Use completed scopes for an explicitly stringified
                                annotation, even without the annotations future import.

        """
        if error_node is None:
            error_node = node
        value, defining_scope, origin = self.scopes.get_with_scope(
            node.id,
            node,
            self.state,
            can_assign_ctx=self,
            from_annotation=from_annotation
            or (
                self.in_annotation
                and not self.in_type_alias_definition
                and (
                    "annotations" in self.future_imports or sys.version_info >= (3, 14)
                )
            ),
        )
        if defining_scope is not None:
            if defining_scope.scope_type in (
                ScopeType.module_scope,
                ScopeType.class_scope,
            ):
                if defining_scope.scope_object is not None:
                    self._maybe_record_usage(
                        defining_scope.scope_object, node.id, value
                    )
            if self.in_annotation:
                declared_type = defining_scope.get_declared_type(node.id)
                if isinstance(declared_type, TypeAliasValue) and not (
                    isinstance(value, SyntheticTypeFormValue)
                ):
                    value = declared_type
        if value is UNINITIALIZED_VALUE:
            if suppress_errors or node.id in self.options.get_value_for(ExtraBuiltins):
                self.log(logging.INFO, "ignoring undefined name", node.id)
            else:
                self._show_error_if_checking(
                    error_node, f"Undefined name: {node.id}", ErrorCode.undefined_name
                )
            return AnyValue(AnySource.error), origin
        self.active_type_params.observe_value(error_node, value)
        if (
            defining_scope is not None
            and defining_scope.scope_type is ScopeType.annotation_scope
            and not self.in_annotation
            and not self._treat_type_param_names_as_types
            and not self.active_type_params.has_variance_collection()
        ):
            type_param = self.get_type_param_from_value(value)
            if type_param is not None:
                value = SyntheticTypeFormValue(
                    type_param_to_value(type_param),
                    TypedValue(type(type_param.typevar)),
                    node,
                )
        assert not isinstance(value, (TypeVarParam, ParamSpecParam, TypeVarTupleParam))
        if isinstance(value, (InputSigValue, TypeVarTupleBindingValue)):
            # ParamSpecs are stored as InputSigValues and cannot be converted to a
            # gradual fallback. TypeVarTuple bindings also are not gradual values.
            value_for_subvals = value
        else:
            value_for_subvals = replace_fallback(value)
        if isinstance(value_for_subvals, MultiValuedValue):
            subvals = value_for_subvals.vals
        else:
            subvals = None

        if subvals is not None:
            if any(subval is UNINITIALIZED_VALUE for subval in subvals):
                self._show_error_if_checking(
                    error_node,
                    f"{node.id} may be used uninitialized",
                    ErrorCode.possibly_undefined_name,
                )
                new_mvv = MultiValuedValue(
                    [
                        (
                            AnyValue(AnySource.error)
                            if subval is UNINITIALIZED_VALUE
                            else subval
                        )
                        for subval in subvals
                    ]
                )
                if isinstance(value, AnnotatedValue):
                    return AnnotatedValue(new_mvv, value.metadata), origin
                else:
                    return new_mvv, origin
        return value, origin

    def _generic_visit_list(
        self, lst: Iterable[ast.AST], *, unreachable_already_reported: bool = False
    ) -> list[Value]:
        values = []
        is_unreachable = False
        has_reported_unreachable = unreachable_already_reported
        for node in lst:
            if is_unreachable and not has_reported_unreachable:
                self._show_error_if_checking(node, error_code=ErrorCode.unreachable)
                has_reported_unreachable = True
            had_leaves_scope = self._current_scope_has_leaves_scope()
            values.append(self.visit(node))
            if not had_leaves_scope and self._current_scope_has_leaves_scope():
                is_unreachable = True
        return values

    def _warn_unreachable_nodes(self, nodes: Iterable[ast.AST]) -> None:
        for node in nodes:
            self._show_error_if_checking(node, error_code=ErrorCode.unreachable)
            break

    def _current_scope_has_leaves_scope(self) -> bool:
        scope = self.scopes.current_scope()
        if isinstance(scope, FunctionScope):
            return LEAVES_SCOPE in scope.name_to_current_definition_nodes
        return LEAVES_SCOPE in scope

    def _is_write_ctx(self, ctx: ast.AST) -> bool:
        return isinstance(ctx, ast.Store)

    def _is_read_ctx(self, ctx: ast.AST) -> bool:
        return isinstance(ctx, (ast.Load, ast.Del))

    def _is_enum_class_key(self, class_key: ClassKey | None) -> bool:
        if class_key is None:
            return False
        if class_key in self.enum_class_keys:
            return True
        if isinstance(class_key, type):
            return safe_issubclass(class_key, enum.Enum)
        return False

    @contextlib.contextmanager
    def _set_current_class(self, current_class: ClassKey | None) -> Generator[None]:
        should_track_members = should_check_for_duplicate_values(
            current_class, self.options
        )
        if not should_track_members and self._is_enum_class_key(current_class):
            should_track_members = True
        if should_track_members:
            current_enum_members = _EnumMemberTracker()
        else:
            current_enum_members = None
        with (
            override(self, "current_class", current_class),
            override(self.asynq_checker, "current_class", current_class),
            override(self, "current_enum_members", current_enum_members),
        ):
            yield

    def visit_decorator_list(self, decorators: list[ast.expr]) -> DecoratorValues:
        result = []
        for decorator in decorators:
            if isinstance(decorator, ast.Call):
                callee = self.visit(decorator.func)
                value = self.visit_Call(decorator, callee=callee)
                if self.annotate:
                    set_inferred_value(decorator, value)
            else:
                callee = value = self.visit(decorator)
            result.append((callee, value, decorator))
        return result

    def _visit_bases(
        self, node: ast.ClassDef, tobj: TypeObject
    ) -> tuple[list[Value], list[_BaseTypeParamVarianceInfo], bool]:
        base_values = []
        base_type_param_variance_infos: list[_BaseTypeParamVarianceInfo] = []
        is_direct_namedtuple = False
        for base_node in node.bases:
            local_type_param_polarities: dict[object, set[int]] = {}
            with (
                self.active_type_params.collect_variance(
                    local_type_param_polarities, polarity=1
                ),
                self.active_type_params.allow_variance_outside_annotations(),
            ):
                base_value = self.visit(base_node)
            is_variance_declaration_base = self._is_type_parameter_base(base_value)
            base_values.append(base_value)
            base_type_param_variance_infos.append(
                _BaseTypeParamVarianceInfo(
                    local_type_param_polarities,
                    is_variance_declaration_base=is_variance_declaration_base,
                )
            )
            if _is_namedtuple_marker_base(base_value):
                is_direct_namedtuple = True
            self._check_for_invalid_base(base_node, base_value)
        if base_values:
            if not any(
                isinstance(base, KnownValue) and is_typing_name(base.val, "TypedDict")
                for base in base_values
            ) and isinstance(tobj.typ, ClassOwner):
                tobj.set_direct_bases(
                    direct_bases_from_values(base_values, self.checker, owner=tobj.typ)
                )
        elif isinstance(tobj.typ, ClassOwner):
            tobj.set_direct_bases([TypedValue(object)])
        return base_values, base_type_param_variance_infos, is_direct_namedtuple

    def _check_for_invalid_base(self, base_node: ast.AST, base_value: Value) -> None:
        if is_subtype(TypeAliasTypeVal, base_value, self):
            self._show_error_if_checking(
                base_node,
                "Type alias cannot be used as a base class",
                error_code=ErrorCode.invalid_base,
            )
        elif is_subtype(NewTypeVal, base_value, self):
            self._show_error_if_checking(
                base_node,
                "NewType cannot be used as a base class",
                error_code=ErrorCode.invalid_base,
            )
        elif self._is_final_base_value(base_value):
            self._show_error_if_checking(
                base_node, "Cannot inherit from final class", ErrorCode.invalid_base
            )

    def _process_metaclass(
        self, keyword_values: Sequence[tuple[ast.keyword, Value]], tobj: TypeObject
    ) -> None:
        for keyword, value in keyword_values:
            if keyword.arg != "metaclass":
                continue

            if isinstance(value, AnyValue):
                cooked_metaclass = value
            elif isinstance(value, KnownValue) and safe_isinstance(value.val, type):
                cooked_metaclass = TypedValue(value.val)
            elif isinstance(value, SyntheticClassObjectValue):
                cooked_metaclass = value.class_type
            elif value is None:
                cooked_metaclass = TypedValue(type)
            else:
                if isinstance(tobj.typ, ClassOwner):
                    self._show_error_if_checking(
                        keyword.value,
                        "Cannot determine metaclass",
                        error_code=ErrorCode.invalid_metaclass,
                    )
                cooked_metaclass = AnyValue(AnySource.error)
            tobj.set_metaclass(cooked_metaclass)
            if isinstance(replace_fallback(value), GenericValue) or (
                isinstance(value, PartialValue)
                and value.operation is PartialValueOperation.SUBSCRIPT
                and value.runtime_value == TypedValue(types.GenericAlias)
            ):
                self._show_error_if_checking(
                    keyword.value,
                    "Generic metaclasses are not supported",
                    error_code=ErrorCode.invalid_metaclass,
                )
            return

    def visit_ClassDef(self, node: ast.ClassDef) -> Value:
        decorator_values = self.visit_decorator_list(node.decorator_list)
        class_obj = self._get_current_class_object(node)
        class_key: ClassKey = (
            class_obj if class_obj is not None else self._get_synthetic_class_key(node)
        )
        tobj = self.checker.make_type_object(class_key)
        if isinstance(class_key, ClassOwner):
            synthetic_class = self.checker.make_synthetic_class(class_key)
        else:
            synthetic_class = None
        if any(
            self._is_final_decorator_value(value) for _, value, _ in decorator_values
        ):
            tobj.mark_final()
        disjoint_base_decorators = [
            decorator
            for _, value, decorator in decorator_values
            if self._is_disjoint_base_decorator_value(value)
        ]
        if disjoint_base_decorators:
            tobj.set_is_disjoint_base(True)
        is_pep695_generic = sys.version_info >= (3, 12) and node.type_params

        if is_pep695_generic:
            ctx = self.scopes.add_scope(
                ScopeType.annotation_scope, scope_node=node, scope_object=class_obj
            )
        else:
            ctx = contextlib.nullcontext()
        with self.active_type_params.push_scope(class_key), ctx:
            legacy_type_param_ctx: AbstractContextManager[set[object] | None] = (
                contextlib.nullcontext(None)
            )
            if self._is_checking() and is_pep695_generic:
                legacy_type_param_ctx = (
                    self.active_type_params.reject_legacy_type_params(
                        "Class definition cannot combine old-style TypeVar declarations"
                        " with type parameter syntax"
                    )
                )
            with legacy_type_param_ctx as allowed_legacy_identities:
                if sys.version_info >= (3, 12) and node.type_params:
                    type_param_values = list(
                        self.visit_type_param_values(
                            node.type_params,
                            legacy_allowed_identities=allowed_legacy_identities,
                        )
                    )
                else:
                    assert allowed_legacy_identities is None
                    type_param_values = []

                disallowed_type_params = (
                    self.active_type_params.current_annotation_identities()
                    - self.active_type_params.current_native_pep695_identities()
                )
                with self.active_type_params.disallow(disallowed_type_params):
                    (
                        base_values,
                        base_type_param_variance_infos,
                        is_direct_namedtuple,
                    ) = self._visit_bases(node, tobj)
            if self._is_checking():
                self._check_typevartuple_usage_in_type_parameter_bases(
                    node, base_values
                )
                self._check_type_parameter_base_argument_validity(node, base_values)
                self._check_type_parameter_base_coverage(node, base_values)
                if is_pep695_generic:
                    self._check_pep695_type_parameter_base_compatibility(
                        node, base_values
                    )
                self._check_duplicate_type_params_in_generic_bases(node, base_values)
                self._check_inconsistent_generic_base_specialization(node, base_values)
                self._check_protocol_base_validity(node, base_values)
                self._check_protocol_generic_base_combination(node, base_values)
                # TODO: clean up this extra AST walk
                for base_node in node.bases:
                    parsed_base_value = value_from_ast(
                        base_node,
                        ctx=_SelfBaseDetectionContext(
                            base_node, visitor=self, self_key=class_key
                        ),
                        error_on_unrecognized=False,
                    )
                    if _base_expression_contains_self(parsed_base_value):
                        self._show_error_if_checking(
                            base_node,
                            self._self_error_message(
                                "cannot be used in base class expressions"
                            ),
                            error_code=ErrorCode.invalid_base,
                        )
            if any(
                is_subtype(SubclassValue(TypedValue(enum.Enum)), base, self)
                for base in base_values
            ):
                self.enum_class_keys.add(class_key)
            with self.active_type_params.disallow(disallowed_type_params):
                keyword_values = [(kw, self.visit(kw.value)) for kw in node.keywords]
            self._process_metaclass(keyword_values, tobj)
            dataclass_semantics = self._get_class_dataclass_semantics(
                node,
                class_obj=class_obj,
                base_values=base_values,
                keyword_values=keyword_values,
                decorator_values=decorator_values,
            )
            direct_dataclass_transform_info = self._get_direct_dataclass_transform_info(
                decorator_values
            )
            dataclass_transform_info = self._get_class_transform_provider_info(
                class_obj=class_obj,
                base_values=base_values,
                keyword_values=keyword_values,
                direct_dataclass_transform_info=direct_dataclass_transform_info,
            )
            if self._is_checking() and dataclass_semantics is not None:
                self._check_dataclass_inheritance(
                    node, base_values, dataclass_semantics.frozen
                )
                self._check_dataclass_slots_definition(node, dataclass_semantics)
            synthetic_typeddict = self._make_synthetic_typeddict_context(
                node, base_values, keyword_values
            )
            runtime_enum_fallback_class: type | None = None
            is_namedtuple_synthetic = any(
                _is_namedtuple_like_base_value(base_value, self.checker)
                for base_value in base_values
            )
            if (
                class_obj is None
                and synthetic_typeddict is None
                and self._is_checking()
                and not node.keywords
            ):
                if is_namedtuple_synthetic:
                    self._check_namedtuple_related_fallback_bases(node, base_values)
                if not is_namedtuple_synthetic:
                    runtime_enum_fallback_class = (
                        self._make_enum_related_fallback_class(node, base_values)
                    )
            class_scope_object: ClassKey | None = class_obj
            dataclass_metadata_class: SyntheticClassObjectValue | None = None
            dataclass_check_type: TypeObject | None = None
            namedtuple_base_fields = _namedtuple_base_fields_from_base_values(
                base_values, self.checker
            )
            namedtuple_info = (
                _CurrentNamedTupleInfo(
                    is_direct=is_direct_namedtuple,
                    base_field_names=frozenset(namedtuple_base_fields),
                )
                if is_direct_namedtuple or namedtuple_base_fields
                else None
            )
            if synthetic_typeddict is not None:
                self._validate_typeddict_class_syntax(node)
            elif class_obj is None or is_namedtuple_synthetic:
                if runtime_enum_fallback_class is not None:
                    synthetic_class_type = TypedValue(runtime_enum_fallback_class)
                    class_scope_object = runtime_enum_fallback_class
                elif class_obj is not None:
                    synthetic_class_type = TypedValue(class_obj)
                    class_scope_object = class_obj
                else:
                    synthetic_owner = self._get_synthetic_class_key(node)
                    synthetic_class_type = TypedValue(synthetic_owner)
                    class_scope_object = synthetic_owner
                synthetic_class = self.checker.make_synthetic_class(
                    synthetic_class_type.typ
                )
                tobj.clear_declared_symbols()
                tobj.set_is_direct_namedtuple(is_direct_namedtuple)
                tobj.set_dataclass_info(dataclass_semantics)
                tobj.set_dataclass_transform_info(dataclass_transform_info)
                self._apply_synthetic_method_symbol_flags(
                    tobj, node, dataclass_semantics
                )
                dataclass_metadata_class = synthetic_class
                if self._is_checking():
                    # Bind the class name while checking its body so references
                    # like "return C.attr" or string annotations mentioning C
                    # resolve even when no runtime class object exists.
                    prebound_class_value: Value = (
                        KnownValue(class_obj)
                        if class_obj is not None
                        else synthetic_class
                    )
                    self._set_name_in_scope(node.name, node, prebound_class_value)
            elif (
                dataclass_semantics is not None or dataclass_transform_info is not None
            ):
                existing = self.checker.make_synthetic_class(class_obj)
                tobj.clear_declared_symbols()
                tobj.set_dataclass_info(dataclass_semantics)
                tobj.set_dataclass_transform_info(dataclass_transform_info)
                dataclass_metadata_class = existing
            generic_class_key = (
                class_scope_object
                if isinstance(class_scope_object, (type, ClassOwner))
                else class_key
            )
            runtime_class_for_type_params = (
                class_scope_object if isinstance(class_scope_object, type) else None
            )
            is_protocol_class = self._is_protocol_class(base_values, class_scope_object)
            if disjoint_base_decorators and (
                synthetic_typeddict is not None or is_protocol_class
            ):
                target_kind = (
                    "TypedDict" if synthetic_typeddict is not None else "Protocol"
                )
                self._show_error_if_checking(
                    disjoint_base_decorators[0],
                    f"disjoint_base cannot be applied to a {target_kind}",
                    error_code=ErrorCode.invalid_disjoint_base,
                )
            effective_type_param_values = (
                type_param_values
                if type_param_values
                else self._type_params_from_base_values(
                    [
                        self._canonicalize_generic_base_value(base)
                        for base in base_values
                    ]
                )
            )
            annotation_type_param_values = (
                self._type_params_from_base_annotations_for_default_rules(node.bases)
            )
            effective_type_param_values = (
                self._merge_type_params_using_declared_identities(
                    effective_type_param_values,
                    annotation_type_param_values,
                    append_unmatched_declared=True,
                )
            )
            if (
                not type_param_values
                and self.module is None
                and effective_type_param_values
            ):
                # Runtime-derived base values can be only partially specialized in
                # static-fallback mode (for example losing ``Unpack[Ts]``). Merge
                # against base annotation order so we keep the full declared set.
                effective_type_param_values = (
                    self._order_type_params_by_base_annotation_appearance(
                        node.bases, effective_type_param_values
                    )
                )
            raw_registered_type_param_values = tuple(effective_type_param_values)
            registered_type_param_values = raw_registered_type_param_values
            if not type_param_values:
                registered_type_param_values = (
                    self._align_type_params_with_runtime_class(
                        runtime_class_for_type_params, registered_type_param_values
                    )
                )
            prebound_registered_type_param_values = tuple(registered_type_param_values)
            type_param_alias_identities: list[set[TypeParamIdentity]] = []
            raw_type_param_aliases: list[set[object]] = []
            for raw_type_param, prebound_type_param in zip(
                raw_registered_type_param_values, prebound_registered_type_param_values
            ):
                aliases: set[object] = {raw_type_param.typevar}
                if raw_type_param.typevar is not prebound_type_param.typevar:
                    aliases.add(prebound_type_param.typevar)
                raw_type_param_aliases.append(aliases)
            binding_result = self.active_type_params.bind_all(
                registered_type_param_values,
                generic_class_key,
                aliases=raw_type_param_aliases,
                normalize_value=self._normalize_type_param_identities_in_value,
            )
            registered_type_param_values = binding_result.type_params
            raw_type_params_by_identity: dict[object, TypeParam] = {}
            for param_aliases, registered_type_param in zip(
                binding_result.aliases, registered_type_param_values
            ):
                type_param_alias_identities.append(set(param_aliases))
                for identity in param_aliases:
                    raw_type_params_by_identity[identity] = registered_type_param
            if registered_type_param_values:
                tobj.set_declared_type_params(tuple(registered_type_param_values))
            else:
                tobj.clear_declared_type_params()
            class_scope_type_params = tuple(registered_type_param_values)
            should_register_generic_bases = synthetic_typeddict is None and (
                isinstance(generic_class_key, ClassOwner)
                or bool(registered_type_param_values)
            )
            base_values_for_registration = (
                base_values
                if (base_values or class_obj is not None)
                else [KnownValue(object)]
            )
            if self.module is None and node.bases:
                # In static fallback mode, runtime subscripting of class bases can lose
                # generic information. Recover base values from annotation syntax.
                base_values_for_registration = list(
                    self._base_values_for_generic_analysis(node, base_values)
                )
            elif any(
                _base_conversion_is_imprecise(
                    base, self.checker, owner=generic_class_key
                )
                for base in base_values
            ):
                analyzed_bases = self._base_values_for_generic_analysis(
                    node, base_values
                )
                if any(
                    not _base_conversion_is_imprecise(
                        base, self.checker, owner=generic_class_key
                    )
                    for base in analyzed_bases
                ):
                    base_values_for_registration = list(analyzed_bases)
            if raw_type_params_by_identity:
                base_values_for_registration = [
                    self._normalize_type_param_identities_in_value(
                        base, raw_type_params_by_identity
                    )
                    for base in base_values_for_registration
                ]
            base_values_for_registration = [
                self._canonicalize_generic_base_value(base)
                for base in base_values_for_registration
            ]
            if should_register_generic_bases:
                self.checker.register_synthetic_type_bases(
                    generic_class_key,
                    base_values_for_registration,
                    declared_type_params=registered_type_param_values,
                )
            if isinstance(class_scope_object, (type, ClassOwner)):
                self._record_class_body_attributes(node, class_scope_object)
            class_annotation_identities: set[object] = {
                type_param.typevar for type_param in class_scope_type_params
            }
            for alias_identities in type_param_alias_identities:
                class_annotation_identities.update(alias_identities)
            with (
                self.active_type_params.push_pep695_scope(
                    class_scope_type_params,
                    aliases=type_param_alias_identities,
                    is_native=is_pep695_generic,
                ),
                self.active_type_params.allow_in_annotations(
                    class_annotation_identities
                ),
                self.active_type_params.disallow(disallowed_type_params),
                override(self, "current_synthetic_typeddict", synthetic_typeddict),
                override(self, "current_tobj", tobj),
                override(self, "current_class_key", class_key),
                override(self, "current_dataclass_info", dataclass_semantics),
                override(
                    self,
                    "current_dataclass_kw_only_active",
                    (
                        dataclass_semantics.kw_only_default
                        if dataclass_semantics is not None
                        else False
                    ),
                ),
                override(self, "current_namedtuple_info", namedtuple_info),
                self.active_type_params.push_class_type_params(class_scope_type_params),
            ):
                value, class_scope_values = self._visit_class_and_get_value(
                    node, class_scope_object
                )
            if synthetic_typeddict is None:
                inferred_registration_type_params: Sequence[TypeParam] | None = None
                if class_scope_type_params:
                    inferred_registration_type_params = (
                        infer_type_param_variances_from_class_api(tobj, self)
                    )

                if inferred_registration_type_params is not None:
                    self.checker.register_synthetic_type_bases(
                        generic_class_key,
                        base_values_for_registration,
                        declared_type_params=inferred_registration_type_params,
                    )
            if self._is_checking() and synthetic_typeddict is None:
                declared_type_params = (
                    type_param_values
                    if type_param_values
                    else effective_type_param_values
                )
                if raw_type_params_by_identity:
                    declared_type_params = tuple(
                        self.active_type_params.normalize_type_param_identities(
                            type_param,
                            raw_type_params_by_identity,
                            normalize_value=self._normalize_type_param_identities_in_value,
                        )
                        for type_param in declared_type_params
                    )
                annotation_declared_type_params = (
                    self._type_params_from_base_annotations_for_default_rules(
                        node.bases
                    )
                )
                if raw_type_params_by_identity:
                    annotation_declared_type_params = tuple(
                        self.active_type_params.normalize_type_param_identities(
                            type_param,
                            raw_type_params_by_identity,
                            normalize_value=self._normalize_type_param_identities_in_value,
                        )
                        for type_param in annotation_declared_type_params
                    )
                if annotation_declared_type_params:
                    declared_type_params = (
                        self._merge_type_params_using_declared_identities(
                            declared_type_params,
                            annotation_declared_type_params,
                            append_unmatched_declared=False,
                        )
                    )
                self._check_class_type_param_default_rules(node, declared_type_params)
                self._check_class_base_type_param_variances(
                    node,
                    declared_type_params,
                    base_values,
                    class_scope_object,
                    base_type_param_variance_infos,
                )
                self._check_protocol_type_param_variances(node, tobj)
            if (
                runtime_enum_fallback_class is not None
                and class_scope_values is not None
            ):
                _populate_runtime_enum_fallback_class(
                    runtime_enum_fallback_class, class_scope_values
                )
            if (
                namedtuple_info is not None
                and namedtuple_info.is_direct
                and namedtuple_info.is_valid
                and isinstance(class_key, ClassOwner)
            ):
                namedtuple_fields = []
                for field in namedtuple_info.fields:
                    symbol = tobj.get_declared_symbol(field.name)
                    if symbol is None or symbol.annotation is None:
                        continue
                    namedtuple_fields.append(
                        NamedTupleField(
                            field.name,
                            symbol.annotation,
                            symbol.initializer if field.has_default else None,
                        )
                    )
                if namedtuple_fields:
                    tobj.set_namedtuple_fields(namedtuple_fields)
            if synthetic_typeddict is not None:
                typeddict_value = self._build_synthetic_typeddict_value(
                    synthetic_typeddict, node
                )
                if class_obj is None:
                    value = SyntheticClassObjectValue(
                        node.name, typeddict_value, class_key=class_key
                    )
            elif synthetic_class is not None:
                if class_scope_values is None:
                    # In importable mode we may have populated the synthetic class
                    # incrementally while visiting method bodies. Refresh the cached
                    # TypeObject views now that class analysis is complete.
                    self.checker.register_synthetic_class(synthetic_class)
                    value = synthetic_class
                else:
                    # Keep the prebound synthetic class object and fill in the
                    # discovered class attributes on that same object so
                    # references captured during class analysis (including bases
                    # of later synthetic classes) see the enriched attributes.
                    self._populate_synthetic_class_from_scope(
                        node,
                        synthetic_class,
                        class_scope_values,
                        dataclass_semantics,
                        class_key=class_key,
                    )
                    value = synthetic_class
                if dataclass_semantics is not None:
                    dataclass_check_type = synthetic_class.get_type_object(self.checker)
            elif (
                dataclass_metadata_class is not None
                and class_scope_values is not None
                and class_obj is not None
            ):
                self._populate_synthetic_class_from_scope(
                    node,
                    dataclass_metadata_class,
                    class_scope_values,
                    dataclass_semantics,
                )
                if dataclass_semantics is not None:
                    dataclass_check_type = dataclass_metadata_class.get_type_object(
                        self.checker
                    )
            if (
                self._is_checking()
                and dataclass_semantics is not None
                and dataclass_check_type is not None
            ):
                self._check_dataclass_field_default_order(
                    node, dataclass_check_type, decorator_values
                )
                self._check_dataclass_post_init_signature(node, dataclass_check_type)
                if (
                    dataclass_semantics.init
                    and class_scope_values is not None
                    and "__init__" not in class_scope_values
                    and self._get_dataclass_decorator_options(decorator_values)
                    is not None
                ):
                    dataclass_check_type.set_dataclass_info(
                        dataclass_replace(dataclass_semantics, has_generated_init=True)
                    )
        value_to_store: Value | None = value
        if (
            self._is_checking()
            and isinstance(synthetic_class, SyntheticClassObjectValue)
            and self.checker.make_type_object(
                synthetic_class.class_type.typ
            ).is_namedtuple_like()
        ):
            value_to_store = synthetic_class
        if (
            class_obj is None
            and self._is_collecting()
            and self.scopes.scope_type() == ScopeType.module_scope
            and synthetic_typeddict is None
        ):
            current_scope = self.scopes.current_scope()
            if isinstance(current_scope, ModuleScope) and synthetic_class is not None:
                current_scope.set_future_value(node.name, synthetic_class)
            # In the collect phase we don't always visit top-level class bodies.
            # Avoid storing placeholder values that later get unioned with the
            # check-phase result.
            value_to_store = None
        value, _ = self._set_name_in_scope(node.name, node, value_to_store)
        self._finalize_synthetic_abstract_members(
            node, class_key, is_protocol_class=is_protocol_class
        )
        if (
            self._is_checking()
            and synthetic_typeddict is None
            and tobj.get_inherited_disjoint_base() is None
        ):
            self._show_error_if_checking(
                node,
                "Class has incompatible disjoint bases",
                error_code=ErrorCode.invalid_base,
            )
        self._check_for_uninitialized_final_members(class_key)
        return value

    def _make_synthetic_typeddict_context(
        self,
        node: ast.ClassDef,
        base_values: Sequence[Value],
        keyword_values: Sequence[tuple[ast.keyword, Value]],
    ) -> _SyntheticTypedDictContext | None:
        has_typeddict_base = False
        bases = []
        invalid_non_typeddict_bases = []
        for base_node, base_value in zip(node.bases, base_values):
            if _is_typeddict_marker_base(base_value):
                has_typeddict_base = True
                continue
            base_typed_dict = self._typed_dict_base_value(base_value, base_node)
            if base_typed_dict is not None:
                has_typeddict_base = True
                bases.append(base_typed_dict)
                continue
            if self._is_typeddict_generic_base(base_value):
                continue
            invalid_non_typeddict_bases.append(base_node)
        if not has_typeddict_base:
            return None
        for base_node in invalid_non_typeddict_bases:
            self._show_error_if_checking(
                base_node,
                "TypedDict classes may only inherit from TypedDict types and Generic",
                error_code=ErrorCode.invalid_base,
            )
        inherited_extra_keys: Value | None = None
        inherited_extra_keys_readonly = False
        for base in bases:
            if base.extra_keys is None:
                continue
            inherited_extra_keys = base.extra_keys
            inherited_extra_keys_readonly = base.extra_keys_readonly
            break
        total = True
        closed: bool | None = None
        explicit_extra_keys: Value | None = None
        explicit_extra_keys_readonly = False
        for keyword, _ in keyword_values:
            if keyword.arg == "total":
                bool_value = _get_bool_literal(keyword.value)
                if bool_value is None:
                    self._show_error_if_checking(
                        keyword.value,
                        "TypedDict total= argument must be a bool literal",
                        error_code=ErrorCode.invalid_typeddict,
                    )
                else:
                    total = bool_value
                continue
            if keyword.arg == "closed":
                bool_value = _get_bool_literal(keyword.value)
                if bool_value is None:
                    self._show_error_if_checking(
                        keyword.value,
                        'Argument to "closed" must be a literal True or False',
                        error_code=ErrorCode.invalid_typeddict,
                    )
                else:
                    closed = bool_value
                continue
            if keyword.arg == "extra_items":
                extra_items_expr = annotation_expr_from_ast(keyword.value, visitor=self)
                extra_items_value, qualifiers = extra_items_expr.unqualify(
                    {Qualifier.ReadOnly, Qualifier.Required, Qualifier.NotRequired},
                    mutually_exclusive_qualifiers=(
                        (Qualifier.Required, Qualifier.NotRequired),
                    ),
                    qualifier_error_code=ErrorCode.invalid_qualifier,
                )
                if Qualifier.Required in qualifiers:
                    self._show_error_if_checking(
                        keyword.value,
                        "'extra_items' value cannot be 'Required[...]'",
                        error_code=ErrorCode.invalid_qualifier,
                    )
                if Qualifier.NotRequired in qualifiers:
                    self._show_error_if_checking(
                        keyword.value,
                        "'extra_items' value cannot be 'NotRequired[...]'",
                        error_code=ErrorCode.invalid_qualifier,
                    )
                explicit_extra_keys = extra_items_value
                explicit_extra_keys_readonly = Qualifier.ReadOnly in qualifiers
                continue
            if keyword.arg == "metaclass":
                self._show_error_if_checking(
                    keyword,
                    "TypedDict definitions cannot specify a metaclass",
                    error_code=ErrorCode.invalid_typeddict,
                )
            else:
                if keyword.arg is None:
                    message = "TypedDict definitions do not support **kwargs"
                else:
                    message = f"Unexpected keyword argument {keyword.arg!r} in TypedDict definition"
                self._show_error_if_checking(
                    keyword, message, error_code=ErrorCode.invalid_typeddict
                )

        if closed is False and inherited_extra_keys is not None:
            self._show_error_if_checking(
                node,
                "Cannot set 'closed=False' when superclass is closed or has 'extra_items'",
                error_code=ErrorCode.invalid_typeddict,
            )

        if (
            closed is True
            and inherited_extra_keys is not None
            and inherited_extra_keys is not NO_RETURN_VALUE
            and not inherited_extra_keys_readonly
        ):
            self._show_error_if_checking(
                node,
                "Cannot set 'closed=True' when superclass has non-read-only 'extra_items'",
                error_code=ErrorCode.invalid_typeddict,
            )

        if (
            explicit_extra_keys is not None
            and inherited_extra_keys is not None
            and inherited_extra_keys is not NO_RETURN_VALUE
            and not inherited_extra_keys_readonly
        ):
            left_to_right = has_relation(
                inherited_extra_keys, explicit_extra_keys, Relation.ASSIGNABLE, self
            )
            right_to_left = has_relation(
                explicit_extra_keys, inherited_extra_keys, Relation.ASSIGNABLE, self
            )
            if isinstance(left_to_right, CanAssignError) or isinstance(
                right_to_left, CanAssignError
            ):
                self._show_error_if_checking(
                    node,
                    "Cannot change 'extra_items' type unless it is 'ReadOnly' in the superclass",
                    error_code=ErrorCode.invalid_typeddict,
                )

        if explicit_extra_keys is None:
            if closed is True:
                extra_keys = NO_RETURN_VALUE
                extra_keys_readonly = False
            elif closed is False:
                extra_keys = None
                extra_keys_readonly = False
            else:
                extra_keys = inherited_extra_keys
                extra_keys_readonly = inherited_extra_keys_readonly
        else:
            extra_keys = explicit_extra_keys
            extra_keys_readonly = explicit_extra_keys_readonly

        return _SyntheticTypedDictContext(
            total=total,
            bases=bases,
            inherited_extra_keys=inherited_extra_keys,
            inherited_extra_keys_readonly=inherited_extra_keys_readonly,
            extra_keys=extra_keys,
            extra_keys_readonly=extra_keys_readonly,
        )

    def _validate_typeddict_class_syntax(self, node: ast.ClassDef) -> None:
        for statement in node.body:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._show_error_if_checking(
                    statement,
                    "Methods are not allowed in TypedDict definitions",
                    error_code=ErrorCode.invalid_typeddict,
                )

    def _is_typeddict_generic_base(self, base_value: Value) -> bool:
        if isinstance(base_value, MultiValuedValue):
            return all(
                self._is_typeddict_generic_base(subval) for subval in base_value.vals
            )
        if (
            isinstance(base_value, PartialValue)
            and base_value.operation is PartialValueOperation.SUBSCRIPT
        ):
            return self._is_typeddict_generic_base_root(base_value.root)
        if isinstance(base_value, TypeAliasValue):
            return self._is_typeddict_generic_base(base_value.get_value())
        if isinstance(base_value, GenericValue):
            return is_typing_name(base_value.typ, "Generic") and bool(base_value.args)
        if isinstance(base_value, KnownValue):
            origin = safe_getattr(base_value.val, "__origin__", None)
            return origin is not None and is_typing_name(origin, "Generic")
        return False

    def _is_typeddict_generic_base_root(self, base_value: Value) -> bool:
        if isinstance(base_value, TypeAliasValue):
            return self._is_typeddict_generic_base_root(base_value.get_value())
        if isinstance(base_value, GenericValue):
            return is_typing_name(base_value.typ, "Generic")
        return isinstance(base_value, KnownValue) and is_typing_name(
            base_value.val, "Generic"
        )

    def _is_namedtuple_generic_base(self, base_value: Value) -> bool:
        if isinstance(base_value, MultiValuedValue):
            return all(
                self._is_namedtuple_generic_base(subval) for subval in base_value.vals
            )
        if (
            isinstance(base_value, PartialValue)
            and base_value.operation is PartialValueOperation.SUBSCRIPT
        ):
            return self._is_namedtuple_generic_base(base_value.root)
        if isinstance(base_value, TypeAliasValue):
            return self._is_namedtuple_generic_base(base_value.get_value())
        if isinstance(base_value, GenericValue):
            return is_typing_name(base_value.typ, "Generic")
        if isinstance(base_value, KnownValue):
            if is_typing_name(base_value.val, "Generic"):
                return True
            origin = safe_getattr(base_value.val, "__origin__", None)
            return origin is not None and is_typing_name(origin, "Generic")
        return False

    def _check_namedtuple_related_fallback_bases(
        self, node: ast.ClassDef, base_values: Sequence[Value]
    ) -> None:
        has_namedtuple_marker_base = False
        invalid_non_generic_bases: list[ast.expr] = []
        for base_node, base_value in zip(node.bases, base_values):
            if _is_namedtuple_marker_base(base_value):
                has_namedtuple_marker_base = True
                continue
            if has_namedtuple_marker_base and self._is_namedtuple_generic_base(
                base_value
            ):
                continue
            if has_namedtuple_marker_base and not self._is_namedtuple_generic_base(
                base_value
            ):
                invalid_non_generic_bases.append(base_node)

        if not has_namedtuple_marker_base:
            return

        if invalid_non_generic_bases:
            for base_node in invalid_non_generic_bases:
                self._show_error_if_checking(
                    base_node,
                    "NamedTuple classes may only inherit from NamedTuple and Generic",
                    error_code=ErrorCode.invalid_base,
                )

    def _record_namedtuple_class_field(self, node: ast.AnnAssign) -> None:
        info = self.current_namedtuple_info
        if info is None or not isinstance(node.target, ast.Name) or not node.simple:
            return
        field_name = node.target.id
        if info.is_direct:
            if field_name.startswith("_"):
                info.is_valid = False
                self._show_error_if_checking(
                    node.target,
                    "NamedTuple field names cannot start with an underscore",
                    error_code=ErrorCode.invalid_namedtuple,
                )
            has_default = node.value is not None
            if info.saw_default and not has_default:
                info.is_valid = False
                self._show_error_if_checking(
                    node,
                    "NamedTuple fields without defaults cannot follow fields with defaults",
                    error_code=ErrorCode.invalid_namedtuple,
                )
            info.saw_default = info.saw_default or has_default
            info.fields.append(_CurrentNamedTupleField(field_name, has_default))
        elif field_name in info.base_field_names:
            self._show_error_if_checking(
                node.target,
                f"Field {field_name!r} conflicts with base NamedTuple field",
                error_code=ErrorCode.incompatible_override,
            )

    def _make_enum_related_fallback_class(
        self, node: ast.ClassDef, base_values: Sequence[Value]
    ) -> type | None:
        runtime_bases = self._runtime_enum_bases_from_values(
            base_values, allow_synthetic_class_base=False
        )
        if runtime_bases is None:
            return None

        statements = self._flatten_static_if_class_body(node.body)
        if statements is None:
            return None

        members: dict[str, object] = {}
        for statement in statements:
            if isinstance(statement, ast.Expr):
                if isinstance(statement.value, ast.Constant) and isinstance(
                    statement.value.value, str
                ):
                    continue
                return None
            if isinstance(statement, ast.Pass):
                continue
            if isinstance(statement, ast.Assign):
                if len(statement.targets) != 1 or not isinstance(
                    statement.targets[0], ast.Name
                ):
                    return None
                member_name = statement.targets[0].id
                if member_name.startswith("_"):
                    continue
                with self.catch_errors() as errors:
                    initializer = self.visit(statement.value)
                if errors:
                    return None
            elif isinstance(statement, ast.AnnAssign):
                if (
                    not isinstance(statement.target, ast.Name)
                    or statement.value is None
                    or not statement.simple
                ):
                    return None
                member_name = statement.target.id
                if member_name.startswith("_"):
                    continue
                with self.catch_errors() as errors:
                    initializer = self.visit(statement.value)
                if errors:
                    return None
            else:
                return None
            if not isinstance(initializer, KnownValue):
                return None
            members[member_name] = initializer.val

        if not members:
            return None

        module_name = self.module.__name__ if self.module is not None else self.filename
        qualname = self._get_class_qualname_from_name(node.name)

        def exec_body(ns: dict[str, object]) -> None:
            ns["__module__"] = module_name
            ns["__qualname__"] = qualname
            for name, value in members.items():
                ns[name] = value

        try:
            return types.new_class(node.name, tuple(runtime_bases), {}, exec_body)
        except Exception:
            self.log(logging.INFO, "unable to synthesize enum runtime class", node.name)
            return None

    def _statically_active_if_branch(
        self, statement: ast.If
    ) -> Sequence[ast.stmt] | None:
        # If ``statement.test`` is statically known to be true, return the body;
        # if statically false, return the else-branch; if the value cannot be
        # determined statically, return None.
        #
        # The typical case we care about is ``sys.version_info >= (3, 12)``,
        # which the comparison visitor folds to a known boolean.
        with self.catch_errors() as errors:
            val, _ = self.constraint_from_condition(
                statement.test, check_boolability=False
            )
        if errors:
            return None
        definite_value = _extract_definite_value(val)
        if definite_value is True:
            return statement.body
        if definite_value is False:
            return statement.orelse
        return None

    def _flatten_static_if_class_body(
        self, statements: Sequence[ast.stmt]
    ) -> list[ast.stmt] | None:
        # Return ``statements`` with each ``ast.If`` replaced by the active
        # branch's body (recursing into nested ifs). Returns None if any
        # ``ast.If`` has a test that we cannot statically resolve, since in
        # that case we cannot tell which members would exist at runtime.
        out: list[ast.stmt] = []
        for statement in statements:
            if isinstance(statement, ast.If):
                branch = self._statically_active_if_branch(statement)
                if branch is None:
                    return None
                inner = self._flatten_static_if_class_body(branch)
                if inner is None:
                    return None
                out.extend(inner)
            else:
                out.append(statement)
        return out

    def _runtime_base_from_value(
        self, base_value: Value, *, allow_synthetic_class_base: bool
    ) -> type | None:
        if isinstance(base_value, AnnotatedValue):
            return self._runtime_base_from_value(
                base_value.value, allow_synthetic_class_base=allow_synthetic_class_base
            )
        base = replace_fallback(base_value)
        if allow_synthetic_class_base and isinstance(base, SyntheticClassObjectValue):
            class_type = base.class_type
            if isinstance(class_type.typ, type):
                return class_type.typ
            return None
        if isinstance(base, KnownValue) and isinstance(base.val, type):
            return base.val
        if isinstance(base, TypedValue) and isinstance(base.typ, type):
            return base.typ
        if isinstance(base, GenericValue) and isinstance(base.typ, type):
            return base.typ
        return None

    def _runtime_enum_bases_from_values(
        self, base_values: Sequence[Value], *, allow_synthetic_class_base: bool
    ) -> list[type] | None:
        runtime_bases: list[type] = []
        has_enum_base = False
        for base_value in base_values:
            runtime_base = self._runtime_base_from_value(
                base_value, allow_synthetic_class_base=allow_synthetic_class_base
            )
            if runtime_base is None:
                return None
            if safe_issubclass(runtime_base, enum.Enum):
                has_enum_base = True
            runtime_bases.append(runtime_base)
        if not has_enum_base:
            return None
        return runtime_bases

    def _apply_synthetic_enum_semantics(
        self, node: ast.ClassDef, synthetic_type: TypeObject
    ) -> None:
        class_key = synthetic_type.typ
        if not self._is_enum_class_key(class_key):
            return
        synthetic_class = self.checker.make_synthetic_class(class_key)
        enum_value_type = self._get_declared_enum_value_type(class_key)
        ignore_names = _enum_ignore_names(
            self._get_declared_symbol_initializer(synthetic_type, "_ignore_")
        )
        member_literal_values: dict[str, object] = {}
        member_order: list[str] = []
        missing: Value | None = None

        def _set_enum_declared_symbol(name: str, value: Value) -> None:
            self._set_synthetic_member_on_type_object(
                synthetic_type, name, initializer=value, is_method=False
            )

        for member_name, statement in _iter_enum_assignment_candidates(
            node, visitor=self
        ):
            stmt_forced_member, stmt_forced_nonmember = (
                _enum_statement_member_decorators(statement)
            )
            call_forced_member, call_forced_nonmember = (
                _enum_statement_member_wrapper_call(statement)
            )
            stmt_forced_member = stmt_forced_member or call_forced_member
            stmt_forced_nonmember = stmt_forced_nonmember or call_forced_nonmember
            value = self._get_declared_symbol_initializer(synthetic_type, member_name)
            inferred_value = _enum_statement_precise_value(statement, self)
            if inferred_value is not None:
                value = inferred_value
            if value is None:
                value = missing
            if value is missing:
                if stmt_forced_nonmember:
                    continue
                if (
                    isinstance(
                        statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                    )
                    and not stmt_forced_member
                ):
                    continue
                value = AnyValue(AnySource.inference)
                unwrapped = value
                forced_member = stmt_forced_member
                forced_nonmember = False
            else:
                assert value is not None
                unwrapped, forced_member, forced_nonmember = (
                    _unwrap_enum_member_wrapper(value)
                )

            if member_name in ignore_names:
                continue
            if member_name.startswith("_"):
                continue
            if member_name.startswith("__") and not member_name.endswith("__"):
                continue
            if isinstance(statement, ast.AnnAssign) and statement.value is None:
                continue
            if stmt_forced_nonmember:
                continue
            if (
                isinstance(
                    statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                )
                and not stmt_forced_member
            ):
                continue
            if forced_nonmember:
                _set_enum_declared_symbol(member_name, unwrapped)
                continue
            if not forced_member and _is_nonmember_enum_assignment_value(
                unwrapped, self
            ):
                continue
            _set_enum_declared_symbol(member_name, synthetic_class.class_type)
            if isinstance(statement, ast.AnnAssign):
                self._show_error_if_checking(
                    statement.target,
                    "Enum members should not be explicitly annotated",
                    error_code=ErrorCode.invalid_annotation,
                )

            if (
                isinstance(statement, (ast.Assign, ast.AnnAssign))
                and isinstance(statement.value, ast.Name)
                and statement.value.id in member_literal_values
            ):
                literal_value = member_literal_values[statement.value.id]
            else:
                literal_value = _runtime_object_for_enum_member(unwrapped)
            if literal_value is Ellipsis:
                literal_value = object()
            member_literal_values[member_name] = literal_value
            member_order.append(member_name)

            if (
                enum_value_type is not None
                and isinstance(unwrapped, KnownValue)
                and not isinstance(unwrapped.val, tuple)
            ):
                self._check_declared_enum_value_type(
                    enum_value_type, unwrapped, statement
                )
        runtime_enum = self._make_synthetic_enum_runtime_class(
            node,
            tuple(synthetic_type.get_direct_bases()),
            member_literal_values,
            member_order,
        )
        if runtime_enum is None:
            return

        old_class_key = synthetic_class.class_type.typ
        # TODO: Stop mutating the synthetic class in place here. Instead, build the
        # final runtime-backed synthetic class directly so checker caches do not need
        # to be rekeyed after the fact.
        object.__setattr__(synthetic_class, "class_type", TypedValue(runtime_enum))
        self.checker.rekey_synthetic_class(synthetic_class, old_class_key)
        for member_name in member_order:
            try:
                initializer = KnownValue(getattr(runtime_enum, member_name))
                _set_enum_declared_symbol(member_name, initializer)
            except Exception:
                continue
        for member_name, statement in _iter_enum_assignment_candidates(
            node, visitor=self
        ):
            if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
                continue
            if not isinstance(statement.value, ast.Name):
                continue
            target_symbol = synthetic_type.get_declared_symbol(statement.value.id)
            if target_symbol is None or target_symbol.initializer is None:
                continue
            synthetic_type.set_declared_symbol(member_name, target_symbol)

    def _check_declared_enum_value_type(
        self, expected_type: Value, actual_value: Value, node: ast.AST
    ) -> None:
        can_assign = has_relation(
            expected_type, actual_value, Relation.ASSIGNABLE, self
        )
        if isinstance(can_assign, CanAssignError):
            self._show_error_if_checking(
                node,
                f"Enum member value must be assignable to {expected_type}",
                error_code=ErrorCode.invalid_annotation,
                detail=can_assign.display(),
            )

    def _get_declared_enum_value_type(self, class_key: ClassKey | None) -> Value | None:
        if class_key is None or not self._is_enum_class_key(class_key):
            return None
        symbol = self.make_type_object(class_key).get_declared_symbol("_value_")
        if symbol is None or symbol.annotation is None:
            return None
        return symbol.annotation

    def _make_synthetic_enum_runtime_class(
        self,
        node: ast.ClassDef,
        base_values: Sequence[Value],
        member_literal_values: Mapping[str, object],
        member_order: Sequence[str],
    ) -> type | None:
        runtime_bases = self._runtime_enum_bases_from_values(
            base_values, allow_synthetic_class_base=True
        )
        if runtime_bases is None:
            return None

        members = {name: member_literal_values[name] for name in member_order}
        module_name = self.module.__name__ if self.module is not None else self.filename
        qualname = self._get_class_qualname_from_name(node.name)

        def exec_body(ns: dict[str, object]) -> None:
            ns["__module__"] = module_name
            ns["__qualname__"] = qualname
            for name, value in members.items():
                ns[name] = value

        try:
            return types.new_class(node.name, tuple(runtime_bases), {}, exec_body)
        except Exception:
            self.log(
                logging.INFO,
                "unable to synthesize enum runtime class from static analysis",
                node.name,
            )
            return None

    def _typed_dict_base_value(
        self, base_value: Value, base_node: ast.AST
    ) -> TypedDictValue | None:
        if isinstance(base_value, MultiValuedValue):
            typeddict_values = [
                typed_dict
                for subval in base_value.vals
                if (typed_dict := self._typed_dict_base_value(subval, base_node))
                is not None
            ]
            if typeddict_values:
                return max(
                    typeddict_values,
                    key=lambda value: (
                        len(value.items),
                        int(value.extra_keys is not None),
                    ),
                )
            return None
        if isinstance(base_value, SyntheticClassObjectValue) and isinstance(
            base_value.class_type, TypedDictValue
        ):
            return base_value.class_type
        if isinstance(base_value, KnownValue):
            if isinstance(base_value.val, type) and is_typeddict(base_value.val):
                typed_dict_type = type_from_value(base_value, self, base_node)
                if isinstance(typed_dict_type, TypedDictValue):
                    return typed_dict_type
        return None

    def _get_dataclass_decorator_options(
        self, decorator_values: DecoratorValues
    ) -> dict[str, bool] | None:
        for decorator, _, expr in decorator_values:
            if _is_known_decorator(decorator, dataclasses.dataclass):
                options = {}
                if isinstance(expr, ast.Call):
                    for kw in expr.keywords:
                        if kw.arg is None:
                            continue
                        value = _get_bool_literal(kw.value)
                        if value is None:
                            continue
                        options[kw.arg] = value
                return options
        return None

    def _get_direct_dataclass_transform_info(
        self, decorator_values: DecoratorValues
    ) -> DataclassTransformInfo | None:
        infos: list[DataclassTransformInfo] = []
        for _, value, _ in decorator_values:
            _, exts = unannotate_value(value, DataclassTransformDecoratorExtension)
            if exts:
                for ext in exts:
                    infos.append(ext.info)
        if not infos:
            return None
        return _merge_dataclass_transform_infos(infos)

    def _get_dataclass_transform_info_from_runtime_object(
        self, obj: object
    ) -> DataclassTransformInfo | None:
        raw = safe_getattr(obj, "__dataclass_transform__", None)
        if not isinstance(raw, Mapping):
            return None

        eq_default = raw.get("eq_default", True)
        if not isinstance(eq_default, bool):
            eq_default = True
        frozen_default = raw.get("frozen_default", False)
        if not isinstance(frozen_default, bool):
            frozen_default = False
        kw_only_default = raw.get("kw_only_default", False)
        if not isinstance(kw_only_default, bool):
            kw_only_default = False
        order_default = raw.get("order_default", False)
        if not isinstance(order_default, bool):
            order_default = False

        field_specifier_values: list[Value] = []
        raw_field_specifiers = raw.get("field_specifiers", ())
        if isinstance(raw_field_specifiers, (tuple, list, set, frozenset)):
            for field_specifier in raw_field_specifiers:
                value = KnownValue(field_specifier)
                if value not in field_specifier_values:
                    field_specifier_values.append(value)

        return DataclassTransformInfo(
            eq_default=eq_default,
            frozen_default=frozen_default,
            kw_only_default=kw_only_default,
            order_default=order_default,
            field_specifiers=tuple(field_specifier_values),
        )

    def _get_dataclass_transform_info_from_class_key(
        self, class_key: ClassKey
    ) -> DataclassTransformInfo | None:
        info = self.make_type_object(class_key).get_direct_dataclass_transform_info()
        if info is not None or isinstance(class_key, ClassOwner):
            return info
        return self._get_dataclass_transform_info_from_runtime_object(class_key)

    def _get_dataclass_transform_info_from_value(
        self, value: Value
    ) -> DataclassTransformInfo | None:
        if value is UNINITIALIZED_VALUE:
            return None
        if isinstance(value, (ReferencingValue, InputSigValue)):
            return None
        if isinstance(value, AnnotatedValue):
            infos = [
                extension.info
                for extension in value.get_metadata_of_type(DataclassTransformExtension)
            ]
            if (
                value_info := self._get_dataclass_transform_info_from_value(value.value)
            ) is not None:
                infos.append(value_info)
            if not infos:
                return None
            return _merge_dataclass_transform_infos(infos)
        if isinstance(value, PartialValue):
            if (
                info := self._get_dataclass_transform_info_from_value(
                    value.runtime_value
                )
            ) is not None:
                return info
            return self._get_dataclass_transform_info_from_value(value.root)
        value = replace_fallback(value)
        if isinstance(value, MultiValuedValue):
            infos = [
                info
                for subval in value.vals
                if (info := self._get_dataclass_transform_info_from_value(subval))
                is not None
            ]
            if not infos:
                return None
            return _merge_dataclass_transform_infos(infos)
        if isinstance(value, SyntheticClassObjectValue):
            return self._get_dataclass_transform_info_from_class_key(
                value.class_type.typ
            )
        if isinstance(value, KnownValue):
            if isinstance(value.val, type):
                if (
                    info := self._get_dataclass_transform_info_from_class_key(value.val)
                ) is not None:
                    return info
            if (
                info := self._get_dataclass_transform_info_from_runtime_object(
                    value.val
                )
            ) is not None:
                return info
            origin = safe_getattr(value.val, "__origin__", None)
            if isinstance(origin, type):
                return self._get_dataclass_transform_info_from_class_key(origin)
            return None
        if isinstance(value, SubclassValue) and isinstance(value.typ, TypedValue):
            return self._get_dataclass_transform_info_from_value(value.typ)
        if isinstance(value, TypedValue):
            return self._get_dataclass_transform_info_from_class_key(value.typ)
        return None

    def _get_class_transform_provider_info(
        self,
        *,
        class_obj: type | None,
        base_values: Sequence[Value],
        keyword_values: Sequence[tuple[ast.keyword, Value]],
        direct_dataclass_transform_info: DataclassTransformInfo | None,
    ) -> DataclassTransformInfo | None:
        infos = [
            info
            for base_value in base_values
            if (info := self._get_dataclass_transform_info_from_value(base_value))
            is not None
        ]
        metaclass_transform_info = next(
            (
                info
                for keyword, value in keyword_values
                if keyword.arg == "metaclass"
                and (info := self._get_dataclass_transform_info_from_value(value))
                is not None
            ),
            None,
        )
        if metaclass_transform_info is not None:
            infos.append(metaclass_transform_info)
        if direct_dataclass_transform_info is not None:
            infos.append(direct_dataclass_transform_info)
        if (
            class_obj is not None
            and (
                runtime_transform_info := self._get_dataclass_transform_info_from_runtime_object(
                    class_obj
                )
            )
            is not None
        ):
            infos.append(runtime_transform_info)
        if not infos:
            return None
        return _merge_dataclass_transform_infos(infos)

    def _get_class_dataclass_semantics(
        self,
        node: ast.ClassDef,
        *,
        class_obj: type | None,
        base_values: Sequence[Value],
        keyword_values: Sequence[tuple[ast.keyword, Value]],
        decorator_values: DecoratorValues,
    ) -> DataclassInfo | None:
        final_info: DataclassInfo | None = None
        dataclass_options = self._get_dataclass_decorator_options(decorator_values)
        if dataclass_options is not None:
            final_info = DataclassInfo(
                init=dataclass_options.get("init", True),
                eq=dataclass_options.get("eq", True),
                frozen=dataclass_options.get("frozen", False),
                unsafe_hash=dataclass_options.get("unsafe_hash", False),
                match_args=dataclass_options.get("match_args", True),
                order=dataclass_options.get("order", False),
                slots=dataclass_options.get("slots", False),
                kw_only_default=dataclass_options.get("kw_only", False),
                field_specifiers=(KnownValue(dataclass_field),),
            )

        for target_value, _, decorator in decorator_values:
            info = self._get_dataclass_transform_info_from_value(target_value)
            if info is None:
                continue
            if final_info is not None:
                self._show_error_if_checking(
                    decorator,
                    "Multiple dataclass transforms on the same class are not supported",
                    ErrorCode.multiple_dataclass_transform,
                )
                continue
            if isinstance(decorator, ast.Call):
                keywords = _extract_keywords(decorator.keywords)
            else:
                keywords = {}
            final_info = _dataclass_info_from_transform_info_and_options(info, keywords)

        base_transform_infos = [
            info
            for base_value in base_values
            if (info := self._get_dataclass_transform_info_from_value(base_value))
            is not None
        ]
        metaclass_transform_info = next(
            (
                info
                for keyword, value in keyword_values
                if keyword.arg == "metaclass"
                and (info := self._get_dataclass_transform_info_from_value(value))
                is not None
            ),
            None,
        )

        if base_transform_infos or metaclass_transform_info:
            class_keywords = _extract_keywords(node.keywords)
        else:
            class_keywords = {}

        for base_transform_info in base_transform_infos:
            if final_info is not None:
                self._show_error_if_checking(
                    node,
                    "Cannot combine dataclass transform from base class with dataclass decorator",
                    ErrorCode.multiple_dataclass_transform,
                )
                continue
            final_info = _dataclass_info_from_transform_info_and_options(
                base_transform_info, class_keywords
            )

        if metaclass_transform_info is not None:
            if final_info is not None:
                self._show_error_if_checking(
                    node,
                    "Cannot combine dataclass transform from metaclass with "
                    "dataclass decorator or base class transform",
                    ErrorCode.multiple_dataclass_transform,
                )
            else:
                final_info = _dataclass_info_from_transform_info_and_options(
                    metaclass_transform_info, class_keywords
                )
                if "frozen" not in class_keywords:
                    # Per the typing spec, a class that directly specifies a
                    # dataclass_transform-decorated metaclass is considered neither frozen
                    # nor non-frozen for inheritance checks.
                    final_info = replace(final_info, frozen=None)

        if (
            final_info is None
            and class_obj is not None
            and is_dataclass_type(class_obj)
        ):
            dataclass_params = safe_getattr(class_obj, "__dataclass_params__", None)
            init = safe_getattr(dataclass_params, "init", None)
            if not isinstance(init, bool):
                init = True
            eq = safe_getattr(dataclass_params, "eq", None)
            if not isinstance(eq, bool):
                eq = True
            frozen = safe_getattr(dataclass_params, "frozen", None)
            if not isinstance(frozen, bool):
                frozen = False
            unsafe_hash = safe_getattr(dataclass_params, "unsafe_hash", None)
            if not isinstance(unsafe_hash, bool):
                unsafe_hash = False
            match_args = "__match_args__" in class_obj.__dict__
            order = safe_getattr(dataclass_params, "order", None)
            if not isinstance(order, bool):
                order = True
            slots = "__slots__" in class_obj.__dict__
            return DataclassInfo(
                init=init,
                eq=eq,
                frozen=frozen,
                unsafe_hash=unsafe_hash,
                match_args=match_args,
                order=order,
                slots=slots,
                kw_only_default=False,
                field_specifiers=(KnownValue(dataclass_field),),
            )

        return final_info

    def _check_dataclass_slots_definition(
        self, node: ast.ClassDef, semantics: DataclassInfo
    ) -> None:
        if semantics.slots is not True:
            return
        if not _class_body_defines_slots(node):
            return
        self._show_error_if_checking(
            node,
            "Class cannot define __slots__ when dataclass slots=True",
            error_code=ErrorCode.invalid_dataclass,
        )

    def _dataclass_slot_names_from_type(self, typ: ClassKey) -> tuple[str, ...] | None:
        tobj = self.make_type_object(typ)
        if tobj.get_direct_dataclass_info() is None:
            return None
        direct_fields = tobj.get_direct_dataclass_fields()
        slot_names: list[str] = []
        for record in direct_fields:
            symbol = tobj.get_declared_symbol(record.field_name)
            if symbol is not None and symbol.is_initvar:
                continue
            slot_names.append(record.field_name)
        return tuple(slot_names)

    def _is_dataclass_field_callee(self, callee: Value) -> bool:
        if isinstance(callee, KnownValue) and callee.val is dataclass_field:
            return True
        if self.current_dataclass_info is None:
            return False
        return any(
            is_equivalent(callee, field_specifier, self)
            for field_specifier in self.current_dataclass_info.field_specifiers
        )

    def _infer_dataclass_field_call_options(
        self, result: Value
    ) -> _DataclassFieldCallOptions | None:
        if not isinstance(result, PartialCallValue):
            return None
        if not self._is_dataclass_field_callee(result.callee):
            return None

        if isinstance(result.node, ast.Call):
            actual_kwargs = {
                kw.arg for kw in result.node.keywords if kw.arg is not None
            }
        else:
            actual_kwargs = set()

        init_val = result.arguments.get("init", KnownValue(True))
        kw_only_val = (
            result.arguments.get("kw_only", KnownValue(None))
            if "kw_only" in actual_kwargs
            else KnownValue(None)
        )

        default_likes = {
            key
            for key in ("default", "default_factory", "factory")
            if key in actual_kwargs
            and key in result.arguments
            and not _is_absent_dataclass_default_value(result.arguments[key])
        }
        if len(default_likes) > 1:
            self._show_error_if_checking(
                result.node,
                "Cannot specify more than one of default, default_factory, and factory",
                error_code=ErrorCode.invalid_dataclass,
            )

        default_val = result.arguments.get("default")
        if (
            default_val is not None
            and "default" in actual_kwargs
            and not _is_absent_dataclass_default_value(default_val)
        ):
            default = default_val
        else:
            default = None

        default_factory = None
        for key in ("default_factory", "factory"):
            if key not in actual_kwargs:
                continue
            default_factory = result.arguments.get(key)
            if default_factory is None or _is_absent_dataclass_default_value(
                default_factory
            ):
                continue

        alias_val = result.arguments.get("alias")
        match alias_val:
            case KnownValue(val=str()):
                alias = alias_val.val
            case _:
                alias = None

        converter_input_type = None
        converter_value = result.arguments.get("converter")
        if (
            converter_value is not None
            and "converter" in actual_kwargs
            and not _is_absent_dataclass_default_value(converter_value)
        ):
            converter_sig = self.signature_from_value(converter_value, result.node)
            converter_input_type = _callable_first_positional_parameter_type(
                converter_sig, visitor=self
            )
            if converter_input_type is None:
                self._show_error_if_checking(
                    result.node,
                    "Dataclass converter must accept a positional argument",
                    error_code=ErrorCode.invalid_dataclass,
                )

        return _DataclassFieldCallOptions(
            init=_get_bool_value(init_val, self),
            kw_only=_get_bool_value(kw_only_val, self),
            alias=alias,
            default=default,
            default_factory=default_factory,
            converter_value=converter_value,
            converter_input_type=converter_input_type,
        )

    def _slot_state_for_type(
        self, typ: ClassKey, *, seen: set[ClassKey] | None = None
    ) -> tuple[frozenset[str], bool] | None:
        tobj = self.make_type_object(typ)
        class_key = tobj.typ
        if seen is None:
            seen = set()
        if class_key in seen:
            return frozenset(), False
        seen.add(class_key)

        if class_key is object:
            return frozenset(), False
        if isinstance(class_key, type) and attributes.may_have_dynamic_attributes(
            class_key
        ):
            return frozenset(), True

        slot_names: set[str] = set()
        has_dict = False
        slot_symbol = tobj.get_declared_symbol("__slots__")
        slot_value = None if slot_symbol is None else slot_symbol.initializer
        if slot_value is not None:
            names = _known_string_sequence_values(slot_value)
            if names is None:
                return None
            normalized_names, has_dict = _normalize_slot_names(names)
            slot_names.update(normalized_names)
        else:
            dataclass_info = tobj.get_direct_dataclass_info()
            if dataclass_info is not None and dataclass_info.slots is True:
                dataclass_slot_names = self._dataclass_slot_names_from_type(class_key)
                if dataclass_slot_names is None:
                    return None
                slot_names.update(dataclass_slot_names)
            else:
                has_dict = True

        for base_tobj in tobj.get_direct_base_type_objects():
            base_state = self._slot_state_for_type(base_tobj.typ, seen=seen)
            if base_state is None:
                return None
            base_slots, base_has_dict = base_state
            slot_names.update(base_slots)
            has_dict = has_dict or base_has_dict
        return frozenset(slot_names), has_dict

    def _get_dataclass_status_for_type(self, typ: ClassKey) -> tuple[bool, bool | None]:
        return self.make_type_object(typ).get_dataclass_frozen_status()

    def _get_dataclass_order_status_for_type(
        self, typ: ClassKey
    ) -> tuple[bool, bool | None]:
        return self.make_type_object(typ).get_dataclass_order_status()

    def _get_dataclass_status_for_class_value(
        self, value: Value
    ) -> tuple[bool, bool | None]:
        return _consistent_value_result(
            value, self._get_dataclass_status_for_class_leaf
        ) or (False, None)

    def _get_dataclass_status_for_class_leaf(
        self, value: Value
    ) -> tuple[bool, bool | None]:
        root_info = _attribute_root_class_info(value)
        if root_info.is_class_object is not True or root_info.class_key is None:
            return False, None
        return self._get_dataclass_status_for_type(root_info.class_key)

    def _get_dataclass_order_info_for_instance_value(
        self, value: Value
    ) -> tuple[ClassKey, bool | None] | None:
        return _consistent_value_result(
            value, self._get_dataclass_order_info_for_instance_leaf, ignore_none=True
        )

    def _get_dataclass_order_info_for_instance_leaf(
        self, value: Value
    ) -> tuple[ClassKey, bool | None] | None:
        root_info = _attribute_root_class_info(value)
        if root_info.is_class_object is True or root_info.class_key is None:
            return None
        is_dataclass, order = self._get_dataclass_order_status_for_type(
            root_info.class_key
        )
        if not is_dataclass:
            return None
        return root_info.class_key, order

    def _check_dataclass_order_comparison(
        self, op: ast.cmpop, lhs: Value, rhs: Value, parent_node: ast.AST
    ) -> None:
        if not isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
            return
        lhs_info = self._get_dataclass_order_info_for_instance_value(lhs)
        rhs_info = self._get_dataclass_order_info_for_instance_value(rhs)
        if lhs_info is None or rhs_info is None:
            return
        lhs_type, lhs_order = lhs_info
        rhs_type, rhs_order = rhs_info
        if lhs_order is not True or rhs_order is not True or lhs_type != rhs_type:
            description, _, _, _ = BINARY_OPERATION_TO_DESCRIPTION_AND_METHOD[type(op)]
            self._show_error_if_checking(
                parent_node,
                f"Unsupported operands for {description}: {lhs_type} and {rhs_type}",
                error_code=ErrorCode.unsupported_operation,
            )

    def _check_dataclass_inheritance(
        self,
        node: ast.ClassDef,
        base_values: Sequence[Value],
        frozen_dataclass: bool | None,
    ) -> None:
        if frozen_dataclass is None:
            return
        for base_value in base_values:
            is_base_dataclass, base_frozen = self._get_dataclass_status_for_class_value(
                base_value
            )
            if not is_base_dataclass or base_frozen is None:
                continue
            if base_frozen == frozen_dataclass:
                continue
            if frozen_dataclass:
                message = "Frozen dataclass cannot inherit from a non-frozen dataclass"
            else:
                message = "Non-frozen dataclass cannot inherit from a frozen dataclass"
            self._show_error_if_checking(
                node, message, error_code=ErrorCode.invalid_base
            )
            return

    def _check_dataclass_post_init_signature(
        self, node: ast.ClassDef, dataclass_type: TypeObject
    ) -> None:
        post_init_node = _get_dataclass_post_init_node(node)
        if post_init_node is None:
            return
        post_init_value = self._get_declared_symbol_initializer(
            dataclass_type, "__post_init__"
        )
        if post_init_value is None:
            return
        post_init_params = self.checker.get_synthetic_dataclass_post_init_parameters(
            dataclass_type.typ
        )
        expected_params = [
            SigParameter(
                "self",
                ParameterKind.POSITIONAL_ONLY,
                annotation=AnyValue(AnySource.inference),
            ),
            *post_init_params,
        ]
        try:
            expected_signature = Signature.make(
                expected_params, AnyValue(AnySource.inference)
            )
        except InvalidSignature:
            return
        expected_value = CallableValue(expected_signature)
        relation_ctx = RelationContext(Relation.ASSIGNABLE, self)
        can_assign = can_assign_to_base_callable(
            expected_value, post_init_value, relation_ctx
        )
        if isinstance(can_assign, CanAssignError):
            self._show_error_if_checking(
                post_init_node,
                "Dataclass __post_init__ is incompatible with InitVar fields",
                error_code=ErrorCode.incompatible_override,
                detail=can_assign.display(),
            )

    def _check_dataclass_field_default_order(
        self,
        node: ast.ClassDef,
        dataclass_type: TypeObject,
        decorator_values: DecoratorValues,
    ) -> None:
        dataclass_info = dataclass_type.get_direct_dataclass_info()
        if dataclass_info is not None and not dataclass_info.init:
            return
        error_node = next(
            (
                deco_node
                for deco_value, _, deco_node in decorator_values
                if deco_value == KnownValue(dataclass)
            ),
            node,
        )

        field_records = dataclass_type.get_dataclass_fields()
        if not field_records:
            return

        saw_default = False
        for record in field_records:
            field = record.field_info
            if field is not None and (not field.init or field.kw_only):
                continue
            if field is not None and field.has_default:
                saw_default = True
                continue
            if saw_default:
                self._show_error_if_checking(
                    error_node,
                    "Dataclass fields without defaults cannot follow fields with defaults",
                    error_code=ErrorCode.invalid_dataclass,
                )
                return

    def _type_params_for_variance_class_key(
        self, class_key: ClassKey, arity: int
    ) -> Sequence[TypeParam] | None:
        type_params = self.make_type_object(class_key).get_declared_type_params()
        if len(type_params) == arity:
            return type_params
        return None

    def _type_parameter_class_key(self, value: Value) -> ClassKey | None:
        candidate = replace_fallback(value)
        class_key = receiver_key_from_value(candidate)
        if class_key is None:
            return None
        if isinstance(candidate, KnownValue):
            origin = typing.get_origin(candidate.val)
            if not isinstance(candidate.val, type) and not isinstance(origin, type):
                return None
        elif not isinstance(
            candidate, (GenericValue, SyntheticClassObjectValue, TypedValue)
        ):
            return None
        return class_key

    def _value_for_variance_annotation(self, annotation: ast.expr) -> Value:
        annotation_expr = annotation_expr_from_ast(
            annotation, self, suppress_errors=True
        )
        value, _ = annotation_expr.maybe_unqualify(
            {
                Qualifier.ClassVar,
                Qualifier.Final,
                Qualifier.ReadOnly,
                Qualifier.Required,
                Qualifier.NotRequired,
                Qualifier.Unpack,
                Qualifier.InitVar,
                Qualifier.TypeAlias,
            }
        )
        if value is None:
            return AnyValue(AnySource.inference)
        return value

    def _check_protocol_type_param_variances(
        self, node: ast.ClassDef, tobj: TypeObject
    ) -> None:
        if sys.version_info >= (3, 12) and node.type_params:
            # PEP 695 class type parameters infer variance, so explicit
            # protocol variance checks for legacy TypeVars don't apply.
            return
        if not tobj.is_protocol():
            return
        type_params = tobj.get_declared_type_params()
        if not type_params:
            return
        checked_type_params = list(type_params)
        if not checked_type_params:
            return
        inferred_type_params = infer_type_param_variances_from_class_api(
            tobj, self, infer_variance_only=False
        )
        if inferred_type_params is None:
            return
        inferred_type_params_by_identity = {
            type_param.typevar: type_param for type_param in inferred_type_params
        }
        for declared_type_param in checked_type_params:
            inferred_type_param = inferred_type_params_by_identity.get(
                declared_type_param.typevar
            )
            if inferred_type_param is None:
                continue
            if declared_type_param.variance is inferred_type_param.variance:
                continue
            type_param_name = safe_getattr(
                declared_type_param.typevar,
                "__name__",
                str(declared_type_param.typevar),
            )
            self._show_error_if_checking(
                node,
                f"{type_param_name} should be {inferred_type_param.variance.display_name()}",
                error_code=ErrorCode.invalid_protocol,
            )

    def _check_class_base_type_param_variances(
        self,
        node: ast.ClassDef,
        type_params: Sequence[TypeParam],
        base_values: Sequence[Value],
        class_scope_object: ClassKey | None,
        base_type_param_variance_infos: Sequence[_BaseTypeParamVarianceInfo],
    ) -> None:
        if self._is_protocol_class(base_values, class_scope_object):
            return
        typevars_to_check = {type_param.typevar for type_param in type_params}
        for base_variance_info in base_type_param_variance_infos:
            for typevar in base_variance_info.type_param_polarities:
                if (
                    is_instance_of_typing_name(typevar, "TypeVar")
                    or is_instance_of_typing_name(typevar, "ParamSpec")
                    or is_instance_of_typing_name(typevar, "TypeVarTuple")
                ):
                    typevars_to_check.add(typevar)
        if not typevars_to_check:
            return

        sorted_typevars = sorted(typevars_to_check, key=str)
        for base_node, base_variance_info in zip(
            node.bases, base_type_param_variance_infos
        ):
            if base_variance_info.is_variance_declaration_base:
                continue
            for typevar in sorted_typevars:
                used_polarities = base_variance_info.type_param_polarities.get(
                    typevar, set()
                )
                variance = get_type_param_variance(typevar)
                if _variance_is_compatible_with_usage(variance, used_polarities):
                    continue
                type_param_name = safe_getattr(typevar, "__name__", str(typevar))
                self._show_error_if_checking(
                    base_node,
                    f"{type_param_name} has incompatible variance in base class",
                    error_code=ErrorCode.invalid_base,
                )
                break

    def _is_protocol_class(
        self, base_values: Sequence[Value], class_scope_object: ClassKey | None
    ) -> bool:
        if isinstance(class_scope_object, (type, ClassOwner)):
            if self.checker.make_type_object(class_scope_object).is_protocol():
                return True
        return any(
            self._is_protocol_type_parameter_base(base_value)
            for base_value in base_values
        )

    def _align_type_params_with_runtime_class(
        self, class_obj: type | None, type_params: Sequence[TypeParam]
    ) -> Sequence[TypeParam]:
        if class_obj is None:
            return type_params
        runtime_type_params = safe_getattr(class_obj, "__type_params__", ())
        if not runtime_type_params:
            runtime_type_params = safe_getattr(class_obj, "__parameters__", ())
        if not isinstance(runtime_type_params, (tuple, list)):
            return type_params
        if len(runtime_type_params) != len(type_params):
            return type_params
        remaining_runtime_type_params = list(runtime_type_params)
        aligned = []
        for type_param in type_params:
            matched_index = next(
                (
                    i
                    for i, runtime_type_param in enumerate(
                        remaining_runtime_type_params
                    )
                    if self._runtime_type_param_matches(type_param, runtime_type_param)
                ),
                None,
            )
            if matched_index is None:
                aligned = []
                break
            runtime_type_param = remaining_runtime_type_params.pop(matched_index)
            if isinstance(type_param, TypeVarParam):
                aligned.append(replace(type_param, typevar=runtime_type_param))
            elif isinstance(type_param, ParamSpecParam):
                aligned.append(replace(type_param, param_spec=runtime_type_param))
            else:
                aligned.append(replace(type_param, typevar_tuple=runtime_type_param))
        if aligned and not remaining_runtime_type_params:
            return aligned
        aligned = []
        for type_param, runtime_type_param in zip(type_params, runtime_type_params):
            if isinstance(type_param, TypeVarParam):
                aligned.append(replace(type_param, typevar=runtime_type_param))
            elif isinstance(type_param, ParamSpecParam):
                aligned.append(replace(type_param, param_spec=runtime_type_param))
            else:
                aligned.append(replace(type_param, typevar_tuple=runtime_type_param))
        return aligned

    def _runtime_type_param_matches(
        self, type_param: TypeParam, runtime_type_param: object
    ) -> bool:
        if isinstance(type_param, TypeVarParam):
            if not is_instance_of_typing_name(runtime_type_param, "TypeVar"):
                return False
        elif isinstance(type_param, ParamSpecParam):
            if not is_instance_of_typing_name(runtime_type_param, "ParamSpec"):
                return False
        else:
            if not is_instance_of_typing_name(runtime_type_param, "TypeVarTuple"):
                return False
        if (
            runtime_type_param is type_param.typevar
            or runtime_type_param == type_param.typevar
        ):
            return True
        return safe_getattr(runtime_type_param, "__name__", None) == safe_getattr(
            type_param.typevar, "__name__", None
        )

    def _merge_type_params_using_declared_identities(
        self,
        declared_type_params: Sequence[TypeParam],
        ordered_type_params: Sequence[TypeParam],
        *,
        append_unmatched_declared: bool,
    ) -> Sequence[TypeParam]:
        if not ordered_type_params:
            return list(declared_type_params)
        by_identity = {
            type_param.typevar: type_param for type_param in declared_type_params
        }
        merged = []
        for ordered_type_param in ordered_type_params:
            declared = by_identity.get(ordered_type_param.typevar)
            if declared is None:
                merged.append(ordered_type_param)
            elif isinstance(ordered_type_param, TypeVarParam) and isinstance(
                declared, TypeVarParam
            ):
                merged.append(
                    replace(
                        ordered_type_param,
                        typevar=declared.typevar,
                        owner=declared.owner,
                        variance=declared.variance,
                    )
                )
            elif type(declared) is type(ordered_type_param):
                merged.append(declared)
            else:
                merged.append(ordered_type_param)
        if append_unmatched_declared:
            seen = {type_param.typevar for type_param in merged}
            for declared in declared_type_params:
                if declared.typevar not in seen:
                    merged.append(declared)
        return merged

    def _walk_values_for_type_param_collection(
        self, value: Value
    ) -> Iterable[TypeParam]:
        if (
            isinstance(value, PartialValue)
            and value.operation is PartialValueOperation.SUBSCRIPT
        ):
            if self._is_class_object_attribute_root(value.root) is not True:
                yield from self._walk_values_for_type_param_collection(value.root)

            # For class specializations like Base[int, T], the root contributes
            # unsubstituted type params from Base that should not be inherited.
            for member in value.members:
                yield from self._walk_values_for_type_param_collection(member)
            yield from self._walk_values_for_type_param_collection(value.runtime_value)
            return
        yield from iter_type_params_in_value(value)

    def _check_class_type_param_default_rules(
        self, node: ast.ClassDef, type_params: Sequence[TypeParam]
    ) -> None:
        seen_default = False
        previous_was_typevartuple = False
        visible_type_params: set[object] = set()
        visible_type_param_names: set[tuple[type[TypeParam], str]] = set()
        for type_param in type_params:
            has_default = type_param.default is not None
            is_typevartuple = isinstance(type_param, TypeVarTupleParam)
            is_typevar = isinstance(type_param, TypeVarParam)
            if type_param.default is not None:
                for subval in type_param.default.walk_values():
                    identity = _type_param_identity(subval, self)
                    if identity is None or identity in visible_type_params:
                        continue
                    referenced_type_param = self.get_type_param_from_value(subval)
                    referenced_name = (
                        None
                        if referenced_type_param is None
                        else safe_getattr(
                            referenced_type_param.typevar, "__name__", None
                        )
                    )
                    if (
                        isinstance(referenced_name, str)
                        and referenced_type_param is not None
                        and (type(referenced_type_param), referenced_name)
                        in visible_type_param_names
                    ):
                        continue
                    self._show_error_if_checking(
                        node,
                        "Type parameter defaults can reference only earlier type"
                        " parameters from the same class",
                        error_code=ErrorCode.invalid_type_parameter_default,
                    )
                    return
            if seen_default and not has_default:
                self._show_error_if_checking(
                    node,
                    "non-default TypeVars cannot follow ones with defaults",
                    error_code=ErrorCode.invalid_type_parameter_default,
                )
                return
            if previous_was_typevartuple and has_default and is_typevar:
                self._show_error_if_checking(
                    node,
                    "TypeVars with defaults cannot follow TypeVarTuples",
                    error_code=ErrorCode.invalid_type_parameter_default,
                )
                return
            seen_default = seen_default or has_default
            previous_was_typevartuple = is_typevartuple
            visible_type_params.add(type_param.typevar)
            type_param_name = safe_getattr(type_param.typevar, "__name__", None)
            if isinstance(type_param_name, str):
                visible_type_param_names.add((type(type_param), type_param_name))

    def _type_param_from_expr_for_default_rules(
        self, node: ast.expr
    ) -> TypeParam | None:
        if isinstance(node, ast.Starred):
            return self._type_param_from_expr_for_default_rules(node.value)
        if isinstance(node, ast.Subscript):
            if (
                isinstance(node.value, ast.Name)
                and node.value.id == "Unpack"
                or isinstance(node.value, ast.Attribute)
                and node.value.attr == "Unpack"
            ):
                unpacked = node.slice
                if isinstance(unpacked, ast.Tuple) and len(unpacked.elts) == 1:
                    unpacked = unpacked.elts[0]
                return self._type_param_from_expr_for_default_rules(unpacked)
            return None
        if not isinstance(node, ast.Name):
            return None
        value = self.scopes.get(node.id, node, self.state, can_assign_ctx=self)
        return _type_param_value_from_value(value, self)

    def _type_params_from_base_annotations_for_default_rules(
        self, base_nodes: Sequence[ast.expr]
    ) -> Sequence[TypeParam]:
        seen: set[object] = set()
        type_params: list[TypeParam] = []

        def _collect_from_base_slice(base_slice: ast.expr) -> None:
            maybe_members: Sequence[ast.expr] = (
                base_slice.elts if isinstance(base_slice, ast.Tuple) else [base_slice]
            )
            for member in maybe_members:
                maybe_type_param = self._type_param_from_expr_for_default_rules(member)
                if maybe_type_param is None:
                    continue
                if maybe_type_param.typevar in seen:
                    continue
                seen.add(maybe_type_param.typevar)
                type_params.append(maybe_type_param)

        # Generic[...] / Protocol[...] bases control declaration order.
        for base_node in base_nodes:
            if not isinstance(base_node, ast.Subscript):
                continue
            root_value = safe_getattr(base_node.value, "inferred_value", None)
            if root_value is None:
                root_value = value_from_ast(
                    base_node.value, visitor=self, error_on_unrecognized=False
                )
            if not self._is_type_parameter_base(root_value):
                continue
            _collect_from_base_slice(base_node.slice)
            break

        for base_node in base_nodes:
            if not isinstance(base_node, ast.Subscript):
                continue
            _collect_from_base_slice(base_node.slice)
        return type_params

    def _type_params_from_base_values(
        self, base_values: Sequence[Value]
    ) -> Sequence[TypeParam]:
        seen: set[object] = set()
        type_params = list(
            self._type_params_from_protocol_shorthand_base_values(base_values)
        )
        for type_param in type_params:
            seen.add(type_param.typevar)
        for base in base_values:
            for subval in flatten_values(base):
                for type_param in self._walk_values_for_type_param_collection(subval):
                    if isinstance(type_param, TypeVarParam) and type_param.is_self:
                        continue
                    if type_param.typevar in seen:
                        continue
                    seen.add(type_param.typevar)
                    type_params.append(type_param)
        return type_params

    def _normalize_type_param_identities_in_value(
        self, value: Value, replacements: Mapping[object, TypeParam]
    ) -> Value:
        type_param = _type_param_value_from_value(value, self)
        if type_param is not None:
            replacement = replacements.get(type_param.typevar)
            if replacement is not None:
                return type_param_to_value(replacement)
            return value
        if isinstance(value, AnnotatedValue):
            normalized = self._normalize_type_param_identities_in_value(
                value.value, replacements
            )
            if normalized is value.value:
                return value
            return replace(value, value=normalized)
        if isinstance(value, SequenceValue):
            normalized_members = tuple(
                (
                    is_many,
                    self._normalize_type_param_identities_in_value(
                        member, replacements
                    ),
                )
                for is_many, member in value.members
            )
            if normalized_members == value.members:
                return value
            return SequenceValue(value.typ, normalized_members, exact=value.exact)
        if isinstance(value, GenericValue):
            normalized_args = tuple(
                self._normalize_type_param_identities_in_value(arg, replacements)
                for arg in value.args
            )
            if normalized_args == value.args:
                return value
            return GenericValue(
                value.typ, normalized_args, weak=value.weak, exact=value.exact
            )
        if isinstance(value, PartialValue):
            normalized_root = self._normalize_type_param_identities_in_value(
                value.root, replacements
            )
            normalized_members = tuple(
                self._normalize_type_param_identities_in_value(member, replacements)
                for member in value.members
            )
            normalized_runtime_value = self._normalize_type_param_identities_in_value(
                value.runtime_value, replacements
            )
            if (
                normalized_root is value.root
                and normalized_members == value.members
                and normalized_runtime_value is value.runtime_value
            ):
                return value
            return replace(
                value,
                root=normalized_root,
                members=normalized_members,
                runtime_value=normalized_runtime_value,
            )
        if isinstance(value, SubclassValue):
            normalized_typ = self._normalize_type_param_identities_in_value(
                value.typ, replacements
            )
            if normalized_typ is value.typ:
                return value
            return SubclassValue.make(normalized_typ)
        if isinstance(value, MultiValuedValue):
            normalized_vals = tuple(
                self._normalize_type_param_identities_in_value(subval, replacements)
                for subval in value.vals
            )
            if normalized_vals == value.vals:
                return value
            return MultiValuedValue(normalized_vals)
        if isinstance(value, IntersectionValue):
            normalized_vals = tuple(
                self._normalize_type_param_identities_in_value(subval, replacements)
                for subval in value.vals
            )
            if normalized_vals == value.vals:
                return value
            return IntersectionValue(normalized_vals)
        return value

    def _order_type_params_by_base_annotation_appearance(
        self, base_nodes: Sequence[ast.expr], type_params: Sequence[TypeParam]
    ) -> Sequence[TypeParam]:
        annotation_order = self._type_params_from_base_annotations_for_default_rules(
            base_nodes
        )
        if not annotation_order:
            return type_params
        by_identity = {type_param.typevar: type_param for type_param in type_params}
        merged = [
            by_identity.get(type_param.typevar, type_param)
            for type_param in annotation_order
        ]
        seen = {type_param.typevar for type_param in merged}
        for type_param in type_params:
            if type_param.typevar in seen:
                continue
            seen.add(type_param.typevar)
            merged.append(type_param)
        return merged

    def _type_params_from_protocol_shorthand_base_values(
        self, base_values: Sequence[Value]
    ) -> Sequence[TypeParam]:
        """Return type parameters from a shorthand type-parameter base.

        ``Protocol[...]`` controls parameter ordering per spec.
        """
        seen: set[object] = set()
        type_params: list[TypeParam] = []
        for base in base_values:
            for subval in flatten_values(base):
                maybe_type_params: list[TypeParam] = []
                if isinstance(subval, GenericValue) and is_typing_name(
                    subval.typ, "Protocol"
                ):
                    for arg in subval.args:
                        maybe_type_param = _type_param_value_from_value(arg, self)
                        if maybe_type_param is not None:
                            maybe_type_params.append(maybe_type_param)
                for maybe_type_param in maybe_type_params:
                    if maybe_type_param.typevar in seen:
                        continue
                    seen.add(maybe_type_param.typevar)
                    type_params.append(maybe_type_param)
                if type_params:
                    return type_params
        return type_params

    def _base_values_for_generic_analysis(
        self, node: ast.ClassDef, base_values: Sequence[Value]
    ) -> Sequence[Value]:
        if not any(isinstance(base_node, ast.Subscript) for base_node in node.bases):
            return base_values
        if (
            node.bases
            and all(
                isinstance(base_node, ast.Subscript)
                and self._is_type_parameter_base(base_value)
                for base_node, base_value in zip(node.bases, base_values)
            )
            and all(
                self._type_parameter_base_has_runtime_args(base_value)
                for base_value in base_values
            )
        ):
            # Generic[T] / Protocol[T] bases usually preserve enough runtime
            # information in either module mode.
            return base_values
        analyzed_bases = [
            self._value_for_variance_annotation(base_node) for base_node in node.bases
        ]
        return analyzed_bases

    def _canonicalize_generic_base_value(self, value: Value) -> Value:
        if (
            not isinstance(value, PartialValue)
            or value.operation is not PartialValueOperation.SUBSCRIPT
            or self._is_type_parameter_base(value)
        ):
            return value
        normalized = type_from_value(value, self, value.node, suppress_errors=True)
        if isinstance(normalized, AnyValue):
            return value
        return normalized

    def _check_duplicate_type_params_in_generic_bases(
        self, node: ast.ClassDef, base_values: Sequence[Value]
    ) -> None:
        analyzed_bases = self._base_values_for_generic_analysis(node, base_values)
        for base_node, base_value in zip(node.bases, analyzed_bases):
            if not isinstance(base_node, ast.Subscript):
                continue
            if not self._is_generic_type_parameter_base(base_value):
                continue
            seen: set[object] = set()
            for arg_value in self._type_param_base_arg_values(base_node.slice):
                type_param = _type_param_identity(arg_value, self)
                if type_param is None:
                    continue
                if type_param in seen:
                    self._show_error_if_checking(
                        base_node.slice,
                        "Type parameter list cannot contain duplicate type variables",
                        error_code=ErrorCode.invalid_base,
                    )
                    return
                seen.add(type_param)

    def _check_type_parameter_base_argument_validity(
        self, node: ast.ClassDef, base_values: Sequence[Value]
    ) -> None:
        analyzed_bases = self._base_values_for_generic_analysis(node, base_values)
        for base_node, base_value in zip(node.bases, analyzed_bases):
            if not isinstance(base_node, ast.Subscript):
                continue
            if not self._is_type_parameter_base(base_value):
                continue
            arg_nodes: Sequence[ast.expr] = (
                base_node.slice.elts
                if isinstance(base_node.slice, ast.Tuple)
                else [base_node.slice]
            )
            for arg_node in arg_nodes:
                if self._type_param_from_expr_for_default_rules(arg_node) is not None:
                    continue
                self._show_error_if_checking(
                    base_node.slice,
                    "All arguments to Generic or Protocol must be type variables",
                    error_code=ErrorCode.invalid_base,
                )
                return

    def _check_type_parameter_base_coverage(
        self, node: ast.ClassDef, base_values: Sequence[Value]
    ) -> None:
        analyzed_bases = self._base_values_for_generic_analysis(node, base_values)
        explicit_type_params: set[object] = set()
        explicit_base: ast.Subscript | None = None
        for base_node, base_value in zip(node.bases, analyzed_bases):
            if not isinstance(base_node, ast.Subscript):
                continue
            if not self._is_type_parameter_base(base_value):
                continue
            if explicit_base is None:
                explicit_base = base_node
            arg_nodes: Sequence[ast.expr] = (
                base_node.slice.elts
                if isinstance(base_node.slice, ast.Tuple)
                else [base_node.slice]
            )
            for arg_node in arg_nodes:
                maybe_type_param = self._type_param_from_expr_for_default_rules(
                    arg_node
                )
                if maybe_type_param is None:
                    continue
                explicit_type_params.add(maybe_type_param.typevar)
        if explicit_base is None:
            return
        all_class_type_params = {
            type_param.typevar
            for type_param in self._type_params_from_base_values(analyzed_bases)
        }
        if all_class_type_params <= explicit_type_params:
            return
        self._show_error_if_checking(
            explicit_base,
            "All type parameters for the class must appear within Generic or Protocol",
            error_code=ErrorCode.invalid_base,
        )

    def _check_inconsistent_generic_base_specialization(
        self, node: ast.ClassDef, base_values: Sequence[Value]
    ) -> None:
        analyzed_bases = self._base_values_for_generic_analysis(node, base_values)
        seen_mappings: dict[ClassKey, TypeVarMap] = {}
        for base_node, base_value in zip(node.bases, analyzed_bases):
            for subval in flatten_values(replace_fallback(base_value)):
                converted: Value = subval
                if isinstance(converted, KnownValue):
                    converted = self.arg_spec_cache._type_from_base(
                        converted.val, object
                    )
                elif isinstance(converted, SyntheticClassObjectValue):
                    converted = converted.class_type
                if not isinstance(converted, TypedValue):
                    continue
                base_typ = converted.typ
                generic_args = (
                    converted.args if isinstance(converted, GenericValue) else ()
                )
                for gb_typ, tv_map in self.checker.get_generic_bases(
                    base_typ, generic_args
                ).items():
                    existing_map = seen_mappings.setdefault(gb_typ, TypeVarMap())
                    for type_param, value in iter_typevar_map_items(tv_map):
                        existing = existing_map.get_value(type_param)
                        if existing is None:
                            existing_map = existing_map.with_value(type_param, value)
                        elif (
                            existing != value
                            and not isinstance(existing, AnyValue)
                            and not isinstance(value, AnyValue)
                        ):
                            existing_identity = _type_param_identity(existing, self)
                            value_identity = _type_param_identity(value, self)
                            if (
                                existing_identity is None
                                or value_identity is None
                                or existing_identity == value_identity
                            ):
                                continue
                            self._show_error_if_checking(
                                base_node,
                                "Inconsistent type variable order in base classes",
                                error_code=ErrorCode.invalid_base,
                            )
                            return
                    seen_mappings[gb_typ] = existing_map

    def _check_typevartuple_usage_in_type_parameter_bases(
        self, node: ast.ClassDef, base_values: Sequence[Value]
    ) -> None:
        for base, base_value in zip(node.bases, base_values):
            if not isinstance(base, ast.Subscript):
                continue
            if self._is_type_parameter_base(base_value):
                is_type_param_base = True
            else:
                root_value = safe_getattr(base.value, "inferred_value", None)
                if root_value is None:
                    root_value = value_from_ast(
                        base.value, visitor=self, error_on_unrecognized=False
                    )
                is_type_param_base = self._is_type_parameter_base(root_value)
            if not is_type_param_base:
                continue
            arg_values = self._type_param_base_arg_values(base.slice)
            bare_count = 0
            unpacked_count = 0
            for arg_value in arg_values:
                bare, unpacked = _count_typevartuple_type_param_arg(arg_value)
                bare_count += bare
                unpacked_count += unpacked
            bare_count = max(bare_count, self._count_typevartuple_name_args(base.slice))
            starred_count = _count_starred_type_param_args(base.slice)
            if bare_count:
                self._show_error_if_checking(
                    base.slice,
                    "TypeVarTuple must be unpacked",
                    error_code=ErrorCode.invalid_base,
                )
            if unpacked_count > 1 or starred_count > 1:
                self._show_error_if_checking(
                    base.slice,
                    "Only one TypeVarTuple can be used in a type parameter list",
                    error_code=ErrorCode.invalid_base,
                )

    def _check_pep695_type_parameter_base_compatibility(
        self, node: ast.ClassDef, base_values: Sequence[Value]
    ) -> None:
        analyzed_bases = self._base_values_for_generic_analysis(node, base_values)
        for base_node, base_value in zip(node.bases, analyzed_bases):
            if not isinstance(base_node, ast.Subscript):
                continue
            if not self._is_type_parameter_base(base_value):
                continue
            self._show_error_if_checking(
                base_node,
                "Class definition cannot specialize Generic or Protocol bases"
                " when using type parameter syntax",
                error_code=ErrorCode.invalid_base,
            )
            return

    def _type_param_base_arg_values(self, slice_node: ast.AST) -> Sequence[Value]:
        args = safe_getattr(slice_node, "inferred_value", None)
        if args is None:
            args = value_from_ast(slice_node, visitor=self, error_on_unrecognized=False)
        if isinstance(args, SequenceValue) and args.typ is tuple:
            members = args.get_member_sequence()
            if members is not None:
                return members
            return [member for _, member in args.members]
        return [args]

    def _count_typevartuple_name_args(self, slice_node: ast.AST) -> int:
        if isinstance(slice_node, ast.Tuple):
            arg_nodes: Sequence[ast.AST] = slice_node.elts
        else:
            arg_nodes = [slice_node]
        count = 0
        for arg_node in arg_nodes:
            if not isinstance(arg_node, ast.Name):
                continue
            resolved, _ = self.resolve_name(arg_node, suppress_errors=True)
            if _is_typevartuple_annotation_value(resolved):
                count += 1
        return count

    def _is_type_parameter_base(self, value: Value) -> bool:
        for candidate, _ in self._iter_type_parameter_base_candidates(value):
            if is_typing_name(candidate, "Generic") or is_typing_name(
                candidate, "Protocol"
            ):
                return True
        return False

    def _type_parameter_base_has_runtime_args(self, value: Value) -> bool:
        for candidate, args in self._iter_type_parameter_base_candidates(value):
            if (
                is_typing_name(candidate, "Generic")
                or is_typing_name(candidate, "Protocol")
            ) and args:
                return True
        return False

    def get_type_param_from_value(self, value: Value) -> TypeParam | None:
        return _type_param_value_from_value(value, self)

    def _is_generic_type_parameter_base(self, value: Value) -> bool:
        for candidate, _ in self._iter_type_parameter_base_candidates(value):
            if is_typing_name(candidate, "Generic"):
                return True
        return False

    def _is_protocol_type_parameter_base(self, value: Value) -> bool:
        for candidate, _ in self._iter_type_parameter_base_candidates(value):
            if is_typing_name(candidate, "Protocol"):
                return True
        return False

    def _iter_type_parameter_base_candidates(
        self, value: Value
    ) -> Iterable[tuple[object, Sequence[object]]]:
        for subval in flatten_values(value):
            candidate = self._type_parameter_base_candidate(subval)
            if candidate is not None:
                yield candidate
                continue
            fallback = replace_fallback(subval)
            if fallback is subval:
                continue
            candidate = self._type_parameter_base_candidate(fallback)
            if candidate is not None:
                yield candidate

    def _type_parameter_base_candidate(
        self, value: Value
    ) -> tuple[object, Sequence[object]] | None:
        if (
            isinstance(value, PartialValue)
            and value.operation is PartialValueOperation.SUBSCRIPT
        ):
            root_candidate = self._type_parameter_base_candidate(value.root)
            if root_candidate is not None:
                candidate, _ = root_candidate
                return candidate, value.members
        if isinstance(value, SyntheticClassObjectValue):
            value = value.class_type
        if isinstance(value, GenericValue):
            candidate: object = value.typ
            args: Sequence[object] = value.args
        elif isinstance(value, TypedValue):
            candidate = value.typ
            args = ()
        elif isinstance(value, KnownValue):
            candidate = value.val
            args = ()
        else:
            return None
        origin = get_origin(candidate)
        if origin is not None:
            return origin, get_args(candidate)
        return candidate, args

    def _check_protocol_base_validity(
        self, node: ast.ClassDef, base_values: Sequence[Value]
    ) -> None:
        if not any(
            self._is_protocol_type_parameter_base(base_value)
            for base_value in base_values
        ):
            return
        for base_node, base_value in zip(node.bases, base_values):
            if self._is_protocol_type_parameter_base(base_value):
                continue
            if self._is_valid_non_protocol_base_for_protocol(base_value):
                continue
            self._show_error_if_checking(
                base_node,
                "Protocols can only inherit from protocol bases",
                error_code=ErrorCode.invalid_base,
            )

    def _check_protocol_generic_base_combination(
        self, node: ast.ClassDef, base_values: Sequence[Value]
    ) -> None:
        analyzed_bases = self._base_values_for_generic_analysis(node, base_values)
        has_protocol_shorthand = any(
            self._is_protocol_type_parameter_base(base_value)
            and self._type_parameter_base_has_runtime_args(base_value)
            for base_value in analyzed_bases
        )
        if not has_protocol_shorthand or not any(
            self._is_generic_type_parameter_base(base_value)
            for base_value in analyzed_bases
        ):
            return
        self._show_error_if_checking(
            node,
            "Protocol type parameter shorthand cannot be combined with Generic",
            error_code=ErrorCode.invalid_base,
        )

    def _is_valid_non_protocol_base_for_protocol(self, base_value: Value) -> bool:
        for candidate, _ in self._iter_type_parameter_base_candidates(base_value):
            if is_typing_name(candidate, "Generic"):
                return True
            if isinstance(candidate, ClassOwner):
                return self.checker.make_type_object(candidate).is_protocol()
            if isinstance(candidate, type):
                # For runtime classes, let runtime semantics decide.
                return True
        return True

    def _get_local_object(self, name: str, node: ast.AST) -> Value:
        value = None
        if self.scopes.scope_type() == ScopeType.module_scope:
            value = self.scopes.get(name, node, self.state, can_assign_ctx=self)
        elif (
            self.scopes.scope_type() == ScopeType.class_scope
            and self.current_class is not None
            and hasattr(self.current_class, "__dict__")
        ):
            runtime_obj = self.current_class.__dict__.get(name)
            if isinstance(runtime_obj, type):
                value = KnownValue(runtime_obj)
        if value is not None:
            if isinstance(value, KnownValue):
                mod = safe_getattr(value.val, "__module__", None)
                if (
                    mod is not None
                    and self.module is not None
                    and mod != self.module.__name__
                ):
                    return AnyValue(AnySource.inference)
            return value
        return AnyValue(AnySource.inference)

    def _get_current_class_object(self, node: ast.ClassDef) -> type | None:
        cls_obj = self._get_local_object(node.name, node)

        module = self.module
        if isinstance(cls_obj, MultiValuedValue) and module is not None:
            # if there are multiple, see if there is only one that matches this module
            possible_values = [
                val
                for val in cls_obj.vals
                if isinstance(val, KnownValue)
                and isinstance(val.val, type)
                and safe_getattr(val.val, "__module__", None) == module.__name__
            ]
            if len(possible_values) == 1:
                cls_obj = possible_values[0]

        if isinstance(cls_obj, KnownValue):
            cls_obj = KnownValue(UnwrapClass.unwrap(cls_obj.val, self.options))
            current_class = cls_obj.val
            if isinstance(current_class, type):
                self._record_class_examined(current_class)
                return current_class
            else:
                return None

        if isinstance(self.current_class, type):
            nested_runtime_class = safe_getattr(self.current_class, node.name, None)
            if isinstance(nested_runtime_class, type):
                self._record_class_examined(nested_runtime_class)
                return nested_runtime_class

        if self.current_function_name is None and self.module is not None:
            module_runtime_class = safe_getattr(self.module, node.name, None)
            if (
                isinstance(module_runtime_class, type)
                and safe_getattr(module_runtime_class, "__module__", None)
                == self.module.__name__
            ):
                self._record_class_examined(module_runtime_class)
                return module_runtime_class

        return None

    def _get_synthetic_class_key(self, node: ast.ClassDef) -> ClassOwner:
        module_name = self._type_param_owner_module_name()
        qualname = self._get_class_qualname_from_name(node.name)
        identity = ".".join((module_name, qualname)) if module_name else qualname
        return class_owner_from_qualname(module_name, qualname, identity=identity)

    def _get_synthetic_class_fq_name(self, node: ast.ClassDef) -> str:
        return self._get_synthetic_class_fq_name_from_name(node.name)

    def _get_synthetic_class_fq_name_from_name(self, name: str) -> str:
        return self._get_synthetic_class_fq_name_from_name_and_contexts(
            name, self.node_context.contexts
        )

    def _get_referenced_synthetic_class_fq_name(self, name: str) -> str:
        contexts = list(self.node_context.contexts)
        if self.scopes.scope_type() is not ScopeType.class_scope:
            for i in range(len(contexts) - 1, -1, -1):
                if isinstance(contexts[i], ast.ClassDef):
                    del contexts[i]
                    break
        return self._get_synthetic_class_fq_name_from_name_and_contexts(name, contexts)

    def _get_synthetic_class_fq_name_from_name_and_contexts(
        self, name: str, contexts: Sequence[ast.AST]
    ) -> str:
        module_name = self._type_param_owner_module_name()

        qualname = self._get_class_qualname_from_name(name, contexts=contexts)
        if module_name:
            return ".".join((module_name, qualname))
        return qualname

    def _type_param_owner_module_name(self) -> str:
        if self.module is not None and hasattr(self.module, "__name__"):
            return self.module.__name__
        return self.filename

    def _function_owner_from_node(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        identity: object | None = None,
    ) -> FunctionOwner:
        module_name = self._type_param_owner_module_name()
        qualname = self._get_class_qualname_from_name(node.name)
        return FunctionOwner(
            module_name, qualname, node if identity is None else identity
        )

    def _alias_owner_from_name(
        self, name: str, *, identity: object | None = None
    ) -> AliasOwner:
        module_name = self._type_param_owner_module_name()
        qualname = self._get_class_qualname_from_name(name)
        return AliasOwner(
            module_name, qualname, qualname if identity is None else identity
        )

    def _get_class_qualname_from_name(
        self, name: str, *, contexts: Sequence[ast.AST] | None = None
    ) -> str:
        if contexts is None:
            contexts = self.node_context.contexts
        qualname_parts = []
        for context in contexts:
            if isinstance(context, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qualname_parts.extend((context.name, "<locals>"))
            elif isinstance(context, ast.Lambda):
                qualname_parts.extend(("<lambda>", "<locals>"))
            elif isinstance(context, ast.ClassDef):
                qualname_parts.append(context.name)
        if not qualname_parts or qualname_parts[-1] != name:
            qualname_parts.append(name)
        return ".".join(qualname_parts)

    def _synthetic_method_symbol_flags(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> frozenset[FunctionDecorator]:
        return self._function_decorator_kinds_by_node.get(node, frozenset())

    def _get_synthetic_method_symbol_flags(
        self, node: ast.ClassDef
    ) -> dict[str, frozenset[FunctionDecorator]]:
        method_attributes = {}
        for stmt in node.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                method_attributes[
                    _mangle_class_attribute_name(node.name, stmt.name)
                ] = self._synthetic_method_symbol_flags(stmt)
        return method_attributes

    def _self_error_message(self, detail: str) -> str:
        return f"Self {detail}"

    def _class_key_is_type_subclass(
        self, class_key: ClassKey | None, seen: set[ClassKey] | None = None
    ) -> bool:
        if class_key is None:
            return False
        if seen is None:
            seen = set()
        if class_key in seen:
            return False
        seen.add(class_key)
        if isinstance(class_key, type):
            return safe_issubclass(class_key, type)
        return any(
            self._class_key_is_type_subclass(class_key_from_value(base_value), seen)
            for base_value in self.checker.make_type_object(
                class_key
            ).get_direct_bases()
        )

    def _current_class_forbids_self(self) -> bool:
        return self._class_key_is_type_subclass(self.current_class)

    def invalid_self_annotation_message(self, annotation: ast.AST) -> str | None:
        function_node = self.node_context.nearest_enclosing(
            (ast.FunctionDef, ast.AsyncFunctionDef)
        )
        if isinstance(function_node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            function_node.returns is annotation
            or any(
                arg.annotation is annotation
                for arg in (
                    *function_node.args.posonlyargs,
                    *function_node.args.args,
                    *function_node.args.kwonlyargs,
                    function_node.args.vararg,
                    function_node.args.kwarg,
                )
                if arg is not None
            )
        ):
            return None
        statement = self.node_context.nearest_enclosing(ast.stmt)
        if _AST_TYPE_ALIAS is not None and isinstance(statement, _AST_TYPE_ALIAS):
            return self._self_error_message("cannot be used in type aliases")
        if isinstance(statement, ast.AnnAssign) and statement.value is annotation:
            expr = annotation_expr_from_ast(
                statement.annotation, visitor=self, suppress_errors=True
            )
            _, qualifiers = expr.maybe_unqualify({Qualifier.TypeAlias})
            if Qualifier.TypeAlias in qualifiers:
                return self._self_error_message("cannot be used in type aliases")
        if self.scopes.scope_type() != ScopeType.class_scope:
            return self._self_error_message(
                "can only be used in class attribute annotations"
            )
        if self._current_class_forbids_self():
            return self._self_error_message("cannot be used in metaclass definitions")
        return None

    def _check_function_self_usage(self, info: FunctionInfo) -> bool:
        if not _function_signature_contains_self(info):
            return False
        if not info.is_nested_in_class:
            self._show_error_if_checking(
                info.node,
                self._self_error_message(
                    "can only be used in annotations within a class body"
                ),
                error_code=ErrorCode.invalid_self_usage,
            )
            return True
        if self._current_class_forbids_self():
            self._show_error_if_checking(
                info.node,
                self._self_error_message("cannot be used in metaclass definitions"),
                error_code=ErrorCode.invalid_self_usage,
            )
            return True
        if self.current_class is not None:
            if FunctionDecorator.staticmethod in info.decorator_kinds:
                self._show_error_if_checking(
                    info.node,
                    self._self_error_message(
                        "cannot be used in staticmethod signatures"
                    ),
                    error_code=ErrorCode.invalid_self_usage,
                )
                return True
            receiver = next((param for param in info.params if param.is_self), None)
            if receiver is None:
                self._show_error_if_checking(
                    info.node,
                    self._self_error_message(
                        "methods using Self must have a receiver parameter"
                    ),
                    error_code=ErrorCode.invalid_self_usage,
                )
                return True
            if receiver.node is not None and isinstance(receiver.node, ast.arg):
                receiver_annotation = receiver.param.annotation
                if receiver.node.annotation is not None and not _value_contains_self(
                    receiver_annotation
                ):
                    self._show_error_if_checking(
                        info.node,
                        self._self_error_message(
                            "methods using Self must annotate the receiver with Self"
                            " or leave it unannotated"
                        ),
                        error_code=ErrorCode.invalid_self_usage,
                    )
                    return True
        return False

    def _runtime_class_or_bases_use_self_annotations(self, typ: type) -> bool:
        if typ in self.checker.runtime_class_self_annotation_cache:
            return self.checker.runtime_class_self_annotation_cache[typ]
        result = self._type_object_or_bases_use_self_annotations(
            self.make_type_object(typ)
        )
        self.checker.runtime_class_self_annotation_cache[typ] = result
        return result

    # TODO: We should not branch behavior on wheter an object contains Self
    def _type_object_or_bases_use_self_annotations(
        self, tobj: TypeObject, seen: set[ClassKey] | None = None
    ) -> bool:
        if seen is None:
            seen = set()
        if tobj.typ in seen:
            return False
        seen.add(tobj.typ)
        if any(
            _symbol_contains_self(symbol)
            for symbol in tobj.get_declared_symbols().values()
        ):
            return True
        for base_tobj in tobj.get_direct_base_type_objects():
            if self._type_object_or_bases_use_self_annotations(base_tobj, seen):
                return True
        return False

    def _current_class_name_from_context(self) -> str | None:
        for context in reversed(self.node_context.contexts):
            if isinstance(context, ast.ClassDef):
                return context.name
        return None

    def _current_class_bases_use_self_annotations(self) -> bool:
        if self.current_class_key is None:
            return False
        for base_tobj in self.make_type_object(
            self.current_class_key
        ).get_direct_base_type_objects():
            if self._type_object_or_bases_use_self_annotations(base_tobj):
                return True
        return False

    def _is_current_class_dataclass(self) -> bool:
        return self.current_dataclass_info is not None

    def _visit_class_and_get_value(
        self, node: ast.ClassDef, current_class: ClassKey | None
    ) -> tuple[Value, Mapping[str, Value] | None]:
        if self._is_collecting():
            # Collect class bindings even at module level so deferred annotations
            # can see later definitions without changing ordinary expression lookup.
            with (
                self.scopes.add_scope(
                    ScopeType.class_scope, scope_node=node, scope_object=current_class
                ),
                self._set_current_class(current_class),
            ):
                scope = self.scopes.current_scope()
                scope.annotation_values = {}
                self._generic_visit_list(node.body)
                self._class_annotation_values[node] = scope.annotation_values
            return (
                (
                    KnownValue(current_class)
                    if isinstance(current_class, type)
                    else AnyValue(AnySource.inference)
                ),
                None,
            )
        else:
            with (
                self.scopes.add_scope(
                    ScopeType.class_scope, scope_node=None, scope_object=current_class
                ),
                self._set_current_class(current_class),
            ):
                self.scopes.current_scope().annotation_values = (
                    self._class_annotation_values.get(node)
                )
                self._generic_visit_list(node.body)
                self._flush_pending_overload_block_for_scope(
                    self.scopes.current_scope()
                )
                class_scope_values = {
                    name: value
                    for name, value in self.scopes.current_scope().variables.items()
                    if isinstance(name, str)
                }

            if isinstance(current_class, type):
                return KnownValue(current_class), class_scope_values
            return AnyValue(AnySource.inference), class_scope_values

    def _build_synthetic_typeddict_value(
        self, context: _SyntheticTypedDictContext, node: ast.ClassDef
    ) -> TypedDictValue:
        items: dict[str, TypedDictEntry] = {}
        for base in context.bases:
            for key, incoming in base.items.items():
                if key not in items:
                    items[key] = incoming
                    continue
                merged = self._merge_typeddict_base_entries(
                    key, items[key], incoming, node
                )
                if merged is not None:
                    items[key] = merged

        for key, (entry, entry_node) in context.local_items.items():
            if key in items:
                if not self._is_valid_typeddict_override(key, items[key], entry):
                    self._show_error_if_checking(
                        entry_node,
                        f"Incompatible TypedDict override for key {key!r}",
                        error_code=ErrorCode.invalid_typeddict,
                    )
                items[key] = entry
            else:
                base_extra_keys = context.inherited_extra_keys
                if base_extra_keys is NO_RETURN_VALUE:
                    self._show_error_if_checking(
                        entry_node,
                        f'"{node.name}" is a closed TypedDict; extra key {key!r} not allowed',
                        error_code=ErrorCode.invalid_typeddict,
                    )
                elif base_extra_keys is not None:
                    if context.inherited_extra_keys_readonly:
                        can_assign = has_relation(
                            base_extra_keys, entry.typ, Relation.ASSIGNABLE, self
                        )
                        if isinstance(can_assign, CanAssignError):
                            self._show_error_if_checking(
                                entry_node,
                                f"{entry.typ} is not assignable to 'extra_items'"
                                f" type {base_extra_keys}",
                                error_code=ErrorCode.invalid_typeddict,
                            )
                    else:
                        if entry.required:
                            self._show_error_if_checking(
                                entry_node,
                                f"Required key {key!r} is not known to base TypedDict",
                                error_code=ErrorCode.invalid_typeddict,
                            )
                        base_to_entry = has_relation(
                            base_extra_keys, entry.typ, Relation.ASSIGNABLE, self
                        )
                        entry_to_base = has_relation(
                            entry.typ, base_extra_keys, Relation.ASSIGNABLE, self
                        )
                        if isinstance(base_to_entry, CanAssignError) or isinstance(
                            entry_to_base, CanAssignError
                        ):
                            self._show_error_if_checking(
                                entry_node,
                                f"{entry.typ} is not consistent with 'extra_items'"
                                f" type {base_extra_keys}",
                                error_code=ErrorCode.invalid_typeddict,
                            )
                items[key] = entry

        return TypedDictValue(
            items=items,
            extra_keys=context.extra_keys,
            extra_keys_readonly=context.extra_keys_readonly,
        )

    def _merge_typeddict_base_entries(
        self, key: str, left: TypedDictEntry, right: TypedDictEntry, node: ast.AST
    ) -> TypedDictEntry | None:
        if left.readonly != right.readonly:
            self._show_error_if_checking(
                node,
                f"TypedDict base classes define key {key!r} with incompatible mutability",
                error_code=ErrorCode.invalid_base,
            )
            return None

        if left.readonly:
            if left.required != right.required:
                self._show_error_if_checking(
                    node,
                    f"TypedDict base classes define key {key!r} with incompatible requiredness",
                    error_code=ErrorCode.invalid_base,
                )
                return None
            if isinstance(
                has_relation(left.typ, right.typ, Relation.ASSIGNABLE, self),
                CanAssignError,
            ):
                if isinstance(
                    has_relation(right.typ, left.typ, Relation.ASSIGNABLE, self),
                    CanAssignError,
                ):
                    self._show_error_if_checking(
                        node,
                        f"TypedDict base classes define key {key!r} with incompatible types",
                        error_code=ErrorCode.invalid_base,
                    )
                    return None
                return right
            return left

        if left.required != right.required:
            self._show_error_if_checking(
                node,
                f"TypedDict base classes define key {key!r} with incompatible requiredness",
                error_code=ErrorCode.invalid_base,
            )
            return None
        if isinstance(
            has_relation(left.typ, right.typ, Relation.ASSIGNABLE, self), CanAssignError
        ) or isinstance(
            has_relation(right.typ, left.typ, Relation.ASSIGNABLE, self), CanAssignError
        ):
            self._show_error_if_checking(
                node,
                f"TypedDict base classes define key {key!r} with incompatible types",
                error_code=ErrorCode.invalid_base,
            )
            return None
        return left

    def _is_valid_typeddict_override(
        self, key: str, base: TypedDictEntry, override_entry: TypedDictEntry
    ) -> bool:
        if not base.readonly:
            if override_entry.readonly:
                return False
            if base.required != override_entry.required:
                return False
            if isinstance(
                has_relation(base.typ, override_entry.typ, Relation.ASSIGNABLE, self),
                CanAssignError,
            ):
                return False
            if isinstance(
                has_relation(override_entry.typ, base.typ, Relation.ASSIGNABLE, self),
                CanAssignError,
            ):
                return False
            return True

        if base.required and not override_entry.required:
            return False
        if isinstance(
            has_relation(base.typ, override_entry.typ, Relation.SUBTYPE, self),
            CanAssignError,
        ):
            return False
        return True

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> Value:
        return self.visit_FunctionDef(node)

    @contextlib.contextmanager
    def compute_function_info(
        self,
        node: FunctionNode,
        *,
        is_nested_in_class: bool = False,
        enclosing_class: TypedValue | None = None,
        potential_function: object | None = None,
    ) -> Generator[FunctionInfo, None, None]:
        """Visits a function's decorator list."""
        async_kind = AsyncFunctionKind.non_async
        decorator_kinds: set[FunctionDecorator] = set()
        decorators = []
        for decorator in [] if isinstance(node, ast.Lambda) else node.decorator_list:
            # We have to descend into the Call node because the result of
            # asynq.asynq() is a one-off function that we can't test against.
            # This means that the decorator will be visited more than once, which seems OK.
            if isinstance(decorator, ast.Call):
                decorator_value = self.visit_expression(decorator)
                callee = self.visit_expression(decorator.func)
                if isinstance(callee, KnownValue):
                    if AsynqDecorators.contains(callee.val, self.options):
                        if any(kw.arg == "pure" for kw in decorator.keywords):
                            async_kind = AsyncFunctionKind.pure
                        else:
                            async_kind = AsyncFunctionKind.normal
                    elif AsyncProxyDecorators.contains(callee.val, self.options):
                        # @async_proxy(pure=True) is a noop, so don't treat it specially
                        if not any(kw.arg == "pure" for kw in decorator.keywords):
                            async_kind = AsyncFunctionKind.async_proxy
                decorators.append((callee, decorator_value, decorator))
            else:
                decorator_value = self.visit_expression(decorator)
                if isinstance(decorator_value, KnownValue):
                    val = decorator_value.val
                    if val is classmethod:
                        decorator_kinds.add(FunctionDecorator.classmethod)
                    elif val is staticmethod:
                        decorator_kinds.add(FunctionDecorator.staticmethod)
                    elif sys.version_info < (3, 11) and val is (
                        asyncio.coroutine  # static analysis: ignore[undefined_attribute]
                    ):
                        decorator_kinds.add(FunctionDecorator.decorated_coroutine)
                    elif val is real_overload or val is overload:
                        decorator_kinds.add(FunctionDecorator.overload)
                    elif val is abstractmethod:
                        decorator_kinds.add(FunctionDecorator.abstractmethod)
                    elif val is evaluated:
                        decorator_kinds.add(FunctionDecorator.evaluated)
                    elif is_typing_name(val, "override"):
                        decorator_kinds.add(FunctionDecorator.override)
                    elif is_typing_name(val, "final"):
                        decorator_kinds.add(FunctionDecorator.final)
                decorators.append((decorator_value, decorator_value, decorator))
        if (
            sys.version_info >= (3, 12)
            and not isinstance(node, ast.Lambda)
            and node.type_params
        ):
            function_owner = self._function_owner_from_node(
                node, identity=potential_function
            )
            ctx = self.scopes.add_scope(
                ScopeType.annotation_scope,
                scope_node=node,
                scope_object=potential_function,
            )
            type_param_scope = self.active_type_params.push_scope(function_owner)
        else:
            ctx = contextlib.nullcontext()
            type_param_scope = contextlib.nullcontext()
        with ctx, type_param_scope:
            legacy_type_param_ctx: AbstractContextManager[set[object] | None] = (
                contextlib.nullcontext(None)
            )
            if (
                self._is_checking()
                and sys.version_info >= (3, 12)
                and not isinstance(node, ast.Lambda)
                and node.type_params
            ):
                legacy_type_param_ctx = (
                    self.active_type_params.reject_legacy_type_params(
                        "Function definition cannot combine old-style TypeVar"
                        " declarations with type parameter syntax"
                    )
                )
            with legacy_type_param_ctx as allowed_legacy_identities:
                if (
                    sys.version_info >= (3, 12)
                    and not isinstance(node, ast.Lambda)
                    and node.type_params
                ):
                    declared_type_params = node.type_params
                    type_params = self.visit_type_param_values(
                        declared_type_params,
                        legacy_allowed_identities=allowed_legacy_identities,
                    )
                else:
                    assert allowed_legacy_identities is None
                    type_params = []
            legacy_annotation_ctx: AbstractContextManager[set[object] | None] = (
                contextlib.nullcontext(None)
            )
            if (
                self._is_checking()
                and sys.version_info >= (3, 12)
                and not isinstance(node, ast.Lambda)
                and node.type_params
            ):
                legacy_annotation_ctx = (
                    self.active_type_params.reject_legacy_type_params(
                        "Function definition cannot combine old-style TypeVar"
                        " declarations with type parameter syntax"
                    )
                )
            with legacy_annotation_ctx as allowed_legacy_identities:
                if allowed_legacy_identities is not None:
                    allowed_legacy_identities.update(
                        type_param.typevar for type_param in type_params
                    )
                params = compute_parameters(
                    node,
                    enclosing_class,
                    self,
                    is_nested_in_class=is_nested_in_class,
                    is_classmethod=FunctionDecorator.classmethod in decorator_kinds,
                    is_staticmethod=FunctionDecorator.staticmethod in decorator_kinds,
                    declared_type_params=type_params,
                )
                if isinstance(node, ast.Lambda) or node.returns is None:
                    return_annotation = None
                else:
                    return_annotation = self.value_of_annotation(node.returns)
                    if isinstance(return_annotation, InputSigValue):
                        if isinstance(return_annotation.input_sig, ParamSpecParam):
                            self.show_error(
                                node.returns,
                                "ParamSpec cannot be used in this annotation context",
                                error_code=ErrorCode.invalid_paramspec_usage,
                            )
                        else:
                            self.show_error(
                                node.returns,
                                f"Unrecognized annotation {return_annotation}",
                                error_code=ErrorCode.invalid_annotation,
                            )
                        return_annotation = AnyValue(AnySource.error)
            if not type_params:
                params, return_annotation, type_params = (
                    self._legacy_function_type_params_from_annotations(
                        node,
                        params,
                        return_annotation,
                        potential_function=potential_function,
                    )
                )
            runtime_current_class = (
                self.current_class if isinstance(self.current_class, type) else None
            )
            if (
                enclosing_class is not None
                and params
                and params[0].is_self
                and isinstance(params[0].node, ast.arg)
                and params[0].node.annotation is None
            ):
                self_instance_value = bound_self_type_from_class_key(
                    enclosing_class.typ
                )
                uses_self_annotation = (
                    _value_contains_self(return_annotation)
                    or any(
                        _value_contains_self(param_info.param.annotation)
                        for param_info in params[1:]
                    )
                    or (
                        runtime_current_class is not None
                        and self._runtime_class_or_bases_use_self_annotations(
                            runtime_current_class
                        )
                    )
                    or (
                        runtime_current_class is None
                        and isinstance(enclosing_class.typ, ClassOwner)
                        and (
                            self._type_object_or_bases_use_self_annotations(
                                self.make_type_object(enclosing_class.typ)
                            )
                            or self._current_class_bases_use_self_annotations()
                        )
                    )
                )
                is_implicit_classmethod = (
                    isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.name in IMPLICIT_CLASSMETHODS
                )
                if uses_self_annotation:
                    inferred_self = self_instance_value
                else:
                    inferred_self = enclosing_class
                if (
                    FunctionDecorator.classmethod in decorator_kinds
                    or is_implicit_classmethod
                ):
                    inferred_self = SubclassValue(inferred_self)
                params = [
                    replace(
                        params[0],
                        param=replace(params[0].param, annotation=inferred_self),
                    ),
                    *params[1:],
                ]
            if (
                not isinstance(node, ast.Lambda)
                and node.name not in {"__init__", "__new__"}
                and self.scopes.scope_type() is ScopeType.class_scope
                and self.current_class_type_params
            ):
                first_checked_index = (
                    0 if FunctionDecorator.staticmethod in decorator_kinds else 1
                )
                incompatible_type_params = (
                    find_incompatible_callable_type_param_variances(
                        self.current_class_type_params,
                        [
                            param_info.param.annotation
                            for param_info in params[first_checked_index:]
                        ],
                        return_annotation,
                        self,
                    )
                )
                if incompatible_type_params:
                    type_param_names = ", ".join(
                        safe_getattr(
                            type_param.typevar, "__name__", str(type_param.typevar)
                        )
                        for type_param in incompatible_type_params
                    )
                    self._show_error_if_checking(
                        node,
                        f"{type_param_names} has incompatible variance in method",
                        error_code=ErrorCode.invalid_annotation,
                    )
            yield FunctionInfo(
                async_kind=async_kind,
                decorator_kinds=frozenset(decorator_kinds),
                is_nested_in_class=is_nested_in_class,
                decorators=decorators,
                node=node,
                params=params,
                return_annotation=return_annotation,
                is_async_generator=(
                    _is_async_generator(node)
                    if isinstance(node, ast.AsyncFunctionDef)
                    else False
                ),
                potential_function=potential_function,
                type_params=type_params,
                self_param=(
                    get_self_param(enclosing_class.typ)
                    if enclosing_class is not None
                    and FunctionDecorator.staticmethod not in decorator_kinds
                    else None
                ),
            )

    def visit_FunctionDef(self, node: FunctionDefNode) -> Value:
        is_direct_method = self.scopes.scope_type() is ScopeType.class_scope
        potential_function = self._get_potential_function(node)
        with (
            self.compute_function_info(
                node,
                # If we set the current_class in the collecting phase,
                # the self argument of nested methods with an unannotated
                # first argument is incorrectly inferred.
                enclosing_class=self._get_enclosing_class_value_for_method(),
                is_nested_in_class=self.node_context.includes(ast.ClassDef),
                potential_function=potential_function,
            ) as info,
        ):
            has_invalid_self_usage = (
                False
                if isinstance(node, ast.Lambda)
                else self._check_function_self_usage(info)
            )
            decorator_kinds = info.decorator_kinds
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._function_returns_self_by_node[node] = _value_contains_self(
                    info.return_annotation
                )
                if node.name in IMPLICIT_CLASSMETHODS:
                    decorator_kinds |= {FunctionDecorator.classmethod}
            self._function_decorator_kinds_by_node[node] = decorator_kinds
            self.yield_checker.reset_yield_checks()

            direct_dataclass_transform_info: DataclassTransformInfo | None = None
            if not isinstance(node, ast.Lambda):
                direct_dataclass_transform_info = (
                    self._get_direct_dataclass_transform_info(info.decorators)
                )

            if FunctionDecorator.final in info.decorator_kinds:
                in_class = self.node_context.includes(ast.ClassDef)
                if not in_class:
                    self._show_error_if_checking(
                        node,
                        "@final is not allowed on non-method functions",
                        error_code=ErrorCode.invalid_final,
                    )
                elif (
                    FunctionDecorator.overload in info.decorator_kinds
                    and not self.filename.endswith(".pyi")
                ):
                    self._show_error_if_checking(
                        node,
                        "@final should be applied only to the overload implementation",
                        error_code=ErrorCode.invalid_final,
                    )

            if node.returns is None:
                self._show_error_if_checking(
                    node, error_code=ErrorCode.missing_return_annotation
                )

            disjoint_base_decorators = [
                decorator
                for value, _, decorator in info.decorators
                if self._is_disjoint_base_decorator_value(value)
            ]
            if disjoint_base_decorators:
                self._show_error_if_checking(
                    disjoint_base_decorators[0],
                    "disjoint_base cannot be applied to a function",
                    error_code=ErrorCode.invalid_disjoint_base,
                )

            decorators = [
                decorator
                for decorator in info.decorators
                if not self._is_overload_decorator(decorator[0])
                and not self._is_disjoint_base_decorator_value(decorator[0])
            ]
            info_for_computed_value = (
                replace(info, decorators=decorators)
                if len(decorators) != len(info.decorators)
                else info
            )
            computed_function = compute_value_of_function(info_for_computed_value, self)
            static_overload_signature: OverloadedSignature | None = None
            overload_dataclass_transform_info: DataclassTransformInfo | None = None
            if (
                FunctionDecorator.overload not in info.decorator_kinds
                and FunctionDecorator.evaluated not in info.decorator_kinds
            ):
                static_overload_signature = self._get_pending_overload_signature(node)
                overload_dataclass_transform_info = (
                    self._get_pending_overload_dataclass_transform_info(node)
                )
            self._check_overload_implementation_consistency(
                node,
                info,
                computed_function,
                direct_dataclass_transform_info=direct_dataclass_transform_info,
            )
            is_property_accessor = self._property_access_kind(info) is not None
            use_runtime_function_value = potential_function is not None
            if (
                use_runtime_function_value
                and self._deprecation_message_from_decorators(
                    info_for_computed_value.decorators
                )
                is not None
            ):
                # typing_extensions.deprecated wraps callables with a runtime object that
                # loses the original callable signature; preserve the static signature.
                use_runtime_function_value = False
            if not use_runtime_function_value:
                if static_overload_signature is not None and not is_property_accessor:
                    val = CallableValue(static_overload_signature, types.FunctionType)
                else:
                    val = computed_function
            else:
                val = KnownValue(potential_function)
            synthetic_function_value = val
            if self._is_decorated_descriptor_result(info, computed_function):
                # Runtime lookup erases a descriptor's static type arguments.
                # Keep the decorator-applied static value in the synthetic
                # symbol so descriptor binding behaves the same in both module
                # modes.
                synthetic_function_value = computed_function
            if static_overload_signature is not None and is_property_accessor:
                # A runtime property exposes only its concrete accessor function.
                # Preserve the statically collected overload set in property
                # metadata, while leaving the property itself bound in scope.
                synthetic_function_value = CallableValue(
                    static_overload_signature, types.FunctionType
                )
            if (
                FunctionDecorator.overload not in info.decorator_kinds
                and FunctionDecorator.evaluated not in info.decorator_kinds
            ):
                merged_dataclass_transform_info = direct_dataclass_transform_info
                if overload_dataclass_transform_info is not None:
                    if merged_dataclass_transform_info is None:
                        merged_dataclass_transform_info = (
                            overload_dataclass_transform_info
                        )
                    else:
                        merged_dataclass_transform_info = (
                            _merge_dataclass_transform_infos(
                                [
                                    merged_dataclass_transform_info,
                                    overload_dataclass_transform_info,
                                ]
                            )
                        )
                if merged_dataclass_transform_info is not None:
                    val = annotate_value(
                        val,
                        [DataclassTransformExtension(merged_dataclass_transform_info)],
                    )
                name_scope_ctx = (
                    self.scopes.ignore_topmost_scope()
                    if sys.version_info >= (3, 12) and node.type_params
                    else contextlib.nullcontext()
                )
                with name_scope_ctx:
                    self._set_name_in_scope(
                        node.name,
                        node,
                        val,
                        record_synthetic_symbol=False,
                        check_incompatible_override=False,
                    )
                    self._record_complete_synthetic_function_symbol(
                        node, info, synthetic_function_value
                    )
                    self._check_for_incompatible_overrides(node.name, node, val)

            if (
                node.name in METHODS_ALLOWING_NOTIMPLEMENTED
                and info.return_annotation is not None
            ):
                expected_return = info.return_annotation | KnownValue(NotImplemented)
            else:
                expected_return = info.return_annotation
            if isinstance(expected_return, AnnotatedValue):
                expected_return, _ = unannotate_value(expected_return, TypeIsExtension)
                expected_return, _ = unannotate_value(
                    expected_return, TypeGuardExtension
                )
            function_annotation_identities = (
                self._bound_type_param_identities_for_function(info)
            )

            with (
                self.asynq_checker.set_func_name(
                    node.name,
                    is_native_async=isinstance(node, ast.AsyncFunctionDef),
                    async_kind=info.async_kind,
                    is_classmethod=FunctionDecorator.classmethod
                    in info.decorator_kinds,
                ),
                self.active_type_params.push_pep695_scope(
                    info.type_params,
                    is_native=(
                        sys.version_info >= (3, 12)
                        and not isinstance(node, ast.Lambda)
                        and bool(node.type_params)
                    ),
                ),
                self.active_type_params.allow_in_annotations(
                    function_annotation_identities
                ),
                override(self, "yield_checker", YieldChecker(self)),
                override(self, "is_async_def", isinstance(node, ast.AsyncFunctionDef)),
                override(self, "current_function_name", node.name),
                override(self, "current_function", potential_function),
                override(self, "expected_return_value", expected_return),
                override(self, "current_function_info", info),
                override(self, "current_function_is_direct_method", is_direct_method),
            ):
                result = self._visit_function_body(info)

        # The function was bound before checking its body for recursion.
        # Attach its writes now so aliases carry them to the call site.
        scope = self.scopes.current_scope()
        if result.deferred_assignments and isinstance(scope, FunctionScope):
            scope.defer_assignments(node, result.deferred_assignments)

        self.check_typeis(info)

        if (
            not result.has_return
            and not self._allow_missing_return(info)
            and not has_invalid_self_usage
            and node.returns is not None
            and (
                info.return_annotation is None
                or self._return_annotation_has_invalid_error(node.returns)
                or not (
                    self._generator_return_annotation_allows_implicit_none(info)
                    if result.is_generator
                    and info.async_kind is AsyncFunctionKind.non_async
                    else self._return_annotation_allows_implicit_none(
                        info.return_annotation
                    )
                )
            )
        ):
            if info.return_annotation is NO_RETURN_VALUE:
                self._show_error_if_checking(
                    node, error_code=ErrorCode.no_return_may_return
                )
            else:
                self._show_error_if_checking(node, error_code=ErrorCode.missing_return)

        if (
            FunctionDecorator.override in info.decorator_kinds
            and FunctionDecorator.overload not in info.decorator_kinds
        ):
            if self.scopes.scope_type() is not ScopeType.class_scope:
                self._show_error_if_checking(
                    node, error_code=ErrorCode.invalid_override_decorator
                )
            else:
                if not self._has_base_attribute(node.name, node):
                    self._show_error_if_checking(
                        node, error_code=ErrorCode.override_does_not_override
                    )
        if info.return_annotation is not None:
            assert node.returns is not None
            if result.is_generator:
                if isinstance(node, ast.FunctionDef):
                    if info.async_kind is AsyncFunctionKind.non_async:
                        synthetic_generator_type = GenericValue(
                            collections.abc.Generator,
                            [
                                AnyValue(AnySource.inference),
                                AnyValue(AnySource.inference),
                                AnyValue(AnySource.inference),
                            ],
                        )
                        can_assign = has_relation(
                            info.return_annotation,
                            synthetic_generator_type,
                            Relation.ASSIGNABLE,
                            self,
                        )
                        if isinstance(can_assign, CanAssignError):
                            self._show_error_if_checking(
                                node.returns,
                                "Generator function must return an iterable",
                                error_code=ErrorCode.generator_return,
                                detail=can_assign.display(),
                            )
                else:
                    synthetic_async_generator_type = GenericValue(
                        collections.abc.AsyncGenerator,
                        [AnyValue(AnySource.inference), AnyValue(AnySource.inference)],
                    )
                    can_assign = has_relation(
                        info.return_annotation,
                        synthetic_async_generator_type,
                        Relation.ASSIGNABLE,
                        self,
                    )
                    if isinstance(can_assign, CanAssignError):
                        self._show_error_if_checking(
                            node.returns,
                            "Async generator function must return an async iterable",
                            error_code=ErrorCode.generator_return,
                            detail=can_assign.display(),
                        )

        if node.returns is None:
            if (
                result.has_return
                and FunctionDecorator.overload not in info.decorator_kinds
                and FunctionDecorator.abstractmethod not in info.decorator_kinds
            ):
                prepared = prepare_type(result.return_value, self)
                if should_suggest_type(prepared):
                    detail, metadata = display_suggested_type(
                        prepared, self.scopes, self
                    )
                    self._show_error_if_checking(
                        node,
                        error_code=ErrorCode.suggested_return_type,
                        detail=detail,
                        extra_metadata=metadata,
                    )

            if info.async_kind == AsyncFunctionKind.normal and _is_asynq_future(
                result.return_value
            ):
                self._show_error_if_checking(
                    node, error_code=ErrorCode.task_needs_yield
                )

        self._set_argspec_to_retval(val, info, result)
        return val

    def _get_enclosing_class_value_for_method(self) -> TypedValue | None:
        if self.current_class is None or not self._is_checking():
            return None
        class_value: TypedValue = TypedValue(self.current_class)
        type_params = (
            list(self.current_class_type_params)
            if self.current_class_type_params
            else []
        )
        if not type_params:
            type_params = list(self.checker.get_type_parameters(self.current_class))
        if type_params:
            return GenericValue(
                self.current_class,
                [type_param_to_value(type_param) for type_param in type_params],
            )
        return class_value

    def get_self_key(self) -> ClassKey | None:
        return self.current_class_key

    def _get_pending_overload_signature(
        self, node: FunctionDefNode
    ) -> OverloadedSignature | None:
        if not self._is_checking():
            return None
        current_scope = self.scopes.current_scope()
        scope_key = id(current_scope)
        pending_block = self._pending_overload_blocks.get(scope_key)
        if pending_block is not None and pending_block.scope is not current_scope:
            self._pending_overload_blocks.pop(scope_key, None)
            pending_block = None
        if pending_block is None or pending_block.name != node.name:
            return None
        signatures: list[Signature] = []
        for pending in pending_block.overloads:
            if pending.signature is None:
                continue
            if isinstance(pending.signature, Signature):
                signatures.append(pending.signature)
            else:
                signatures.extend(pending.signature.signatures)
        if signatures:
            return OverloadedSignature(signatures)
        return None

    def _get_pending_overload_dataclass_transform_info(
        self, node: FunctionDefNode
    ) -> DataclassTransformInfo | None:
        if not self._is_checking():
            return None
        current_scope = self.scopes.current_scope()
        scope_key = id(current_scope)
        pending_block = self._pending_overload_blocks.get(scope_key)
        if pending_block is not None and pending_block.scope is not current_scope:
            self._pending_overload_blocks.pop(scope_key, None)
            pending_block = None
        if pending_block is None or pending_block.name != node.name:
            return None
        infos = [
            pending.dataclass_transform_info
            for pending in pending_block.overloads
            if pending.dataclass_transform_info is not None
        ]
        if not infos:
            return None
        return _merge_dataclass_transform_infos(infos)

    def _flush_pending_overload_blocks(self) -> None:
        if not self._is_checking():
            return
        for scope_key, pending_block in list(self._pending_overload_blocks.items()):
            self._finalize_pending_overload_block(pending_block, implementation=None)
            self._pending_overload_blocks.pop(scope_key, None)

    def _flush_pending_overload_block_for_scope(self, scope: Scope) -> None:
        if not self._is_checking():
            return
        scope_key = id(scope)
        pending_block = self._pending_overload_blocks.get(scope_key)
        if pending_block is None or pending_block.scope is not scope:
            return
        self._pending_overload_blocks.pop(scope_key, None)
        self._finalize_pending_overload_block(pending_block, implementation=None)

    def _check_overload_implementation_consistency(
        self,
        node: FunctionDefNode,
        info: FunctionInfo,
        computed_function: Value,
        *,
        direct_dataclass_transform_info: DataclassTransformInfo | None,
    ) -> None:
        if not self._is_checking():
            return
        current_scope = self.scopes.current_scope()
        scope_key = id(current_scope)
        pending_block = self._pending_overload_blocks.get(scope_key)
        if pending_block is not None and pending_block.scope is not current_scope:
            # A scope exited with a dangling overload block and a new scope reused
            # its id(); discard the stale block.
            self._pending_overload_blocks.pop(scope_key, None)
            pending_block = None
        signature = self._signature_for_overload_consistency(info, computed_function)

        if pending_block is not None and (
            pending_block.name != node.name
            or FunctionDecorator.overload not in info.decorator_kinds
        ):
            self._pending_overload_blocks.pop(scope_key, None)
            implementation = None
            if (
                pending_block.name == node.name
                and FunctionDecorator.overload not in info.decorator_kinds
            ):
                implementation = (node, info, signature)
            self._finalize_pending_overload_block(pending_block, implementation)
            pending_block = None
            if implementation is not None:
                return

        if FunctionDecorator.overload not in info.decorator_kinds:
            return

        if pending_block is None:
            pending_block = _PendingOverloadBlock(node.name, current_scope)
            self._pending_overload_blocks[scope_key] = pending_block
        pending_block.overloads.append(
            _PendingOverload(
                node=node,
                signature=signature,
                decorator_kinds=info.decorator_kinds,
                dataclass_transform_info=direct_dataclass_transform_info,
            )
        )

    def _finalize_pending_overload_block(
        self,
        pending_block: _PendingOverloadBlock,
        implementation: (
            tuple[FunctionDefNode, FunctionInfo, ConcreteSignature | None] | None
        ),
    ) -> None:
        if not pending_block.overloads:
            return
        if implementation is None:
            self._materialize_overload_block_value(pending_block)
        should_check_consistency = self._validate_overload_block(
            pending_block, implementation
        )
        if not should_check_consistency or implementation is None:
            return
        node, _, implementation_signature = implementation
        assert implementation_signature is not None

        for pending in pending_block.overloads:
            if pending.signature is None:
                continue
            parameter_error = self._check_overload_parameter_compatibility(
                pending.signature, implementation_signature
            )
            return_error = self._check_overload_return_compatibility(
                pending.signature, implementation_signature
            )
            if parameter_error is not None or return_error is not None:
                detail_lines = []
                if parameter_error is not None:
                    detail_lines.append(
                        "Implementation signature does not accept all overload inputs."
                    )
                    detail_lines.append(parameter_error.display())
                if return_error is not None:
                    detail_lines.append(
                        "Implementation return type does not include all overload returns."
                    )
                    detail_lines.append(return_error.display())
                detail = "\n".join(detail_lines)
                self._show_error_if_checking(
                    pending.node,
                    f"Overload for {node.name!r} is inconsistent with implementation",
                    error_code=ErrorCode.inconsistent_overload,
                    detail=detail,
                )

    def _materialize_overload_block_value(
        self, pending_block: _PendingOverloadBlock
    ) -> None:
        signatures: list[Signature] = []
        transform_infos: list[DataclassTransformInfo] = []
        function_decorators: set[FunctionDecorator] = set()
        for pending in pending_block.overloads:
            signature = pending.signature
            if isinstance(signature, Signature):
                signatures.append(signature)
            elif isinstance(signature, OverloadedSignature):
                signatures.extend(signature.signatures)
            if pending.dataclass_transform_info is not None:
                transform_infos.append(pending.dataclass_transform_info)
            pending_decorators = set(pending.decorator_kinds)
            pending_decorators.discard(FunctionDecorator.overload)
            function_decorators.update(pending_decorators)
        if signatures:
            value: Value = CallableValue(
                OverloadedSignature(signatures), types.FunctionType
            )
            if transform_infos:
                value = annotate_value(
                    value,
                    [
                        DataclassTransformExtension(
                            _merge_dataclass_transform_infos(transform_infos)
                        )
                    ],
                )
            pending_block.scope.variables[pending_block.name] = value
            if pending_block.scope.scope_type is ScopeType.class_scope:
                type_object = self._current_synthetic_overlay_type_object()
                if type_object is None:
                    type_object = self.current_tobj
                if type_object is None:
                    return
                self._set_synthetic_member_on_type_object(
                    type_object,
                    pending_block.name,
                    initializer=value,
                    is_method=True,
                    function_decorators=frozenset(function_decorators),
                )

    def _validate_overload_block(
        self,
        pending_block: _PendingOverloadBlock,
        implementation: (
            tuple[FunctionDefNode, FunctionInfo, ConcreteSignature | None] | None
        ),
    ) -> bool:
        overloads = pending_block.overloads
        impl_node: FunctionDefNode | None
        impl_info: FunctionInfo | None
        impl_signature: ConcreteSignature | None
        if implementation is None:
            impl_node = None
            impl_info = None
            impl_signature = None
        else:
            impl_node, impl_info, impl_signature = implementation

        should_check_consistency = (
            implementation is not None
            and impl_signature is not None
            and any(pending.signature is not None for pending in overloads)
        )

        if len(overloads) < 2:
            should_check_consistency = False
            self._show_error_if_checking(
                overloads[0].node,
                "At least two overload signatures are required",
                error_code=ErrorCode.invalid_overload,
            )

        class_scope_object = pending_block.scope.scope_object
        in_protocol_class = (
            pending_block.scope.scope_type is ScopeType.class_scope
            and isinstance(class_scope_object, (type, ClassOwner))
            and self.checker.make_type_object(class_scope_object).is_protocol()
        )
        needs_implementation = (
            not self.filename.endswith(".pyi")
            and not in_protocol_class
            and not all(
                FunctionDecorator.abstractmethod in pending.decorator_kinds
                for pending in overloads
            )
        )
        if implementation is None and needs_implementation:
            should_check_consistency = False
            self._show_error_if_checking(
                overloads[0].node,
                "Overloaded function is missing an implementation",
                error_code=ErrorCode.invalid_overload,
            )

        overload_kinds = {
            FunctionDecorator.method_kind_for(pending.decorator_kinds)
            for pending in overloads
        }
        kind_mismatch = False
        if len(overload_kinds) > 1:
            kind_mismatch = True
            self._show_error_if_checking(
                overloads[0].node,
                "@staticmethod/@classmethod usage must be consistent across overloads",
                error_code=ErrorCode.invalid_overload,
            )
        elif impl_info is not None:
            (overload_kind,) = overload_kinds
            impl_kind = FunctionDecorator.method_kind_for(impl_info.decorator_kinds)
            if impl_kind != overload_kind:
                kind_mismatch = True
                self._show_error_if_checking(
                    impl_node if impl_node is not None else overloads[0].node,
                    "Overload implementation has incompatible @staticmethod/@classmethod decorator",
                    error_code=ErrorCode.invalid_overload,
                )
        if kind_mismatch:
            should_check_consistency = False

        overload_final_positions = [
            i
            for i, pending in enumerate(overloads)
            if FunctionDecorator.final in pending.decorator_kinds
        ]
        overload_override_positions = [
            i
            for i, pending in enumerate(overloads)
            if FunctionDecorator.override in pending.decorator_kinds
        ]

        placement_error = False
        if impl_info is not None:
            if overload_final_positions:
                placement_error = True
                self._show_error_if_checking(
                    overloads[overload_final_positions[0]].node,
                    "@final should be applied only to the overload implementation",
                    error_code=ErrorCode.invalid_final,
                )
            if overload_override_positions:
                placement_error = True
                self._show_error_if_checking(
                    overloads[overload_override_positions[0]].node,
                    error_code=ErrorCode.invalid_override_decorator,
                )
        else:
            if overload_final_positions:
                if overload_final_positions != [0]:
                    placement_error = True
                    idx = overload_final_positions[0]
                    if idx == 0 and len(overload_final_positions) > 1:
                        idx = overload_final_positions[1]
                    self._show_error_if_checking(
                        overloads[idx].node,
                        "@final should appear only on the first overload",
                        error_code=ErrorCode.invalid_final,
                    )
            if overload_override_positions:
                if overload_override_positions != [0]:
                    placement_error = True
                    idx = overload_override_positions[0]
                    if idx == 0 and len(overload_override_positions) > 1:
                        idx = overload_override_positions[1]
                    self._show_error_if_checking(
                        overloads[idx].node,
                        error_code=ErrorCode.invalid_override_decorator,
                    )
        if placement_error:
            should_check_consistency = False

        return should_check_consistency

    def _signature_for_overload_consistency(
        self, info: FunctionInfo, computed_function: Value
    ) -> ConcreteSignature | None:
        is_property_accessor = self._property_access_kind(info) is not None
        if is_property_accessor:
            computed_function = self._undecorated_function_value(info)
        elif FunctionDecorator.overload in info.decorator_kinds:
            decorators = [
                decorator
                for decorator in info.decorators
                if not self._is_overload_decorator(decorator[0])
            ]
            if len(decorators) != len(info.decorators):
                info = replace(info, decorators=decorators)
                computed_function = compute_value_of_function(info, self)

        signature = self.signature_from_value(computed_function)
        if isinstance(signature, BoundMethodSignature):
            signature = signature.get_signature(ctx=self)
        if isinstance(signature, Signature) and is_property_accessor:
            deprecated = self._deprecation_message_from_decorators(info.decorators)
            if deprecated is not None:
                signature = replace(signature, deprecated=deprecated)
        if isinstance(signature, (Signature, OverloadedSignature)):
            return signature
        return None

    def _check_overload_parameter_compatibility(
        self,
        overload_signature: ConcreteSignature,
        implementation_signature: ConcreteSignature,
    ) -> CanAssignError | None:
        any_return = AnyValue(AnySource.marker)
        can_assign = overload_signature.replace_return_value(any_return).can_assign(
            implementation_signature.replace_return_value(any_return), self
        )
        if isinstance(can_assign, CanAssignError):
            return can_assign
        return None

    def _check_overload_return_compatibility(
        self,
        overload_signature: ConcreteSignature,
        implementation_signature: ConcreteSignature,
    ) -> CanAssignError | None:
        can_assign = self.get_tv_map(
            implementation_signature.return_value, overload_signature.return_value
        )
        if isinstance(can_assign, CanAssignError):
            return can_assign
        return None

    def _is_overload_decorator(self, value: Value) -> bool:
        return isinstance(value, KnownValue) and value.val in (real_overload, overload)

    def _is_final_decorator_value(self, value: Value) -> bool:
        return isinstance(value, KnownValue) and is_typing_name(value.val, "final")

    def _is_disjoint_base_decorator_value(self, value: Value) -> bool:
        return isinstance(value, KnownValue) and is_typing_name(
            value.val, "disjoint_base"
        )

    def _finalize_synthetic_abstract_members(
        self, node: ast.ClassDef, class_key: ClassKey, *, is_protocol_class: bool
    ) -> None:
        if not self._is_checking() or not isinstance(class_key, ClassOwner):
            return

        required = self._required_abstract_members_for_base(class_key)
        if is_protocol_class:
            required |= self._protocol_required_members_from_class_body(node)

        type_object = self.checker.make_type_object(class_key)
        for name, symbol in list(type_object.get_synthetic_declared_symbols().items()):
            decorators = set(symbol.function_decorators)
            if name in required:
                decorators.add(FunctionDecorator.abstractmethod)
            else:
                decorators.discard(FunctionDecorator.abstractmethod)
            updated = replace(symbol, function_decorators=frozenset(decorators))
            if updated != symbol:
                type_object.set_declared_symbol(name, updated)

    def _required_abstract_members_for_base(self, class_key: ClassKey) -> set[str]:
        if isinstance(class_key, type):
            abstract_methods = safe_getattr(class_key, "__abstractmethods__", ())
            if not isinstance(abstract_methods, (set, frozenset, tuple, list)):
                return set()
            return {name for name in abstract_methods if isinstance(name, str)}

        if self.checker.get_synthetic_class(class_key) is None:
            return {
                name
                for name, symbol in (
                    self.checker.make_type_object(class_key)
                    .get_declared_symbols()
                    .items()
                )
                if FunctionDecorator.abstractmethod in symbol.function_decorators
            }

        direct_abstract = set()
        for name, symbol in (
            self.checker.make_type_object(class_key).get_declared_symbols().items()
        ):
            if FunctionDecorator.abstractmethod in symbol.function_decorators:
                direct_abstract.add(name)

        required = set(direct_abstract)
        for base_key in self.checker.get_generic_bases(class_key):
            if base_key == class_key:
                continue
            required |= self._required_abstract_members_for_base(base_key)
        required -= self._concrete_member_names_for_base(class_key)
        return required

    def _concrete_member_names_for_base(self, class_key: ClassKey) -> set[str]:
        if isinstance(class_key, type):
            provided = set(
                self.checker.make_type_object(class_key).get_declared_symbols()
            )
            return provided - self._required_abstract_members_for_base(class_key)

        provided = {
            name
            for name, symbol in (
                self.checker.make_type_object(class_key).get_declared_symbols().items()
            )
            if FunctionDecorator.abstractmethod not in symbol.function_decorators
        }
        for base_key in self.checker.get_generic_bases(class_key):
            if base_key == class_key:
                continue
            provided |= self._concrete_member_names_for_base(base_key)
        return provided

    def _protocol_required_members_from_class_body(
        self, node: ast.ClassDef
    ) -> set[str]:
        required = set(self._uninitialized_classvar_names_from_class_body(node))
        for statement in node.body:
            if not isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            decorator_kinds = self._function_decorator_kinds_by_node.get(
                statement, frozenset()
            )
            if (
                FunctionDecorator.abstractmethod in decorator_kinds
                or self._has_only_docstring_and_stub(statement)
            ):
                required.add(statement.name)
        return required

    def _uninitialized_classvar_names_from_class_body(
        self, node: ast.ClassDef
    ) -> set[str]:
        classvars = set()
        for statement in node.body:
            if (
                isinstance(statement, ast.AnnAssign)
                and statement.value is None
                and isinstance(statement.target, ast.Name)
                and self._annotation_has_classvar_qualifier(statement.annotation)
            ):
                classvars.add(statement.target.id)
        return classvars

    def _annotation_has_classvar_qualifier(self, annotation: ast.expr) -> bool:
        try:
            annotation_expr = annotation_expr_from_ast(
                annotation, visitor=self, suppress_errors=True
            )
        except Exception:
            return False
        _, qualifiers = annotation_expr.maybe_unqualify(set(Qualifier))
        return Qualifier.ClassVar in qualifiers

    def _is_final_base_value(self, base_value: Value) -> bool:
        return any(
            tobj.is_final()
            for tobj in _iter_type_objects_from_base_value(base_value, self.checker)
        )

    def _check_for_uninitialized_final_members(self, class_key: ClassKey) -> None:
        if not self._is_checking():
            self.final_members_requiring_init.pop(class_key, None)
            self.final_members_initialized_in_init.pop(class_key, None)
            return
        required = self.final_members_requiring_init.pop(class_key, {})
        initialized = self.final_members_initialized_in_init.pop(class_key, set())
        for name, node in required.items():
            if name in initialized:
                continue
            self._show_error_if_checking(
                node,
                "Final class attributes without initializers must be assigned in __init__",
                error_code=ErrorCode.invalid_qualifier,
            )

    def _is_allowed_instance_final_annotation_target(
        self, target: ast.Attribute, root_value: Value
    ) -> bool:
        return (
            self.current_function_name == "__init__"
            and self._is_current_method_receiver_node(target.value)
            and self._is_class_object_attribute_root(root_value) is False
        )

    def _is_allowed_readonly_annotation_target(self, target: ast.expr) -> bool:
        if (
            isinstance(target, ast.Name)
            and self.scopes.scope_type() == ScopeType.class_scope
        ):
            return True
        return (
            isinstance(target, ast.Attribute)
            and self.current_class_key is not None
            and self.current_function_name == "__init__"
            and self._is_current_method_receiver_node(target.value)
        )

    def _current_method_receiver_name(self) -> str | None:
        info = self.current_function_info
        if info is None:
            return None
        for param_info in info.params:
            if param_info.is_self:
                return param_info.param.name
        return None

    def _is_current_method_receiver_node(self, node: ast.AST) -> bool:
        if not isinstance(node, ast.Name):
            return False
        receiver_name = self._current_method_receiver_name()
        return receiver_name is not None and node.id == receiver_name

    def _class_key_for_attribute_target(
        self, node: ast.Attribute, root_value: Value
    ) -> ClassKey | None:
        class_key = self._class_key_from_attribute_root_value(root_value)
        if class_key is not None:
            return class_key
        if (
            self.current_class_key is not None
            and self._is_current_method_receiver_node(node.value)
        ):
            return self.current_class_key
        return None

    def _class_key_from_attribute_root_value(
        self, root_value: Value
    ) -> ClassKey | None:
        return _attribute_root_class_info(root_value).class_key

    def _is_allowed_readonly_attribute_initialization(
        self, node: ast.Attribute, root_value: Value
    ) -> bool:
        if (
            self.current_class_key is None
            or not self._is_readonly_member_for_initialization(
                self.current_class_key, node.attr
            )
        ):
            return False
        class_object_status = self._is_class_object_attribute_root(root_value)
        if self.current_function_name == "__init__":
            return (
                self._is_current_method_receiver_node(node.value)
                and class_object_status is not True
            )
        if self.current_function_name == "__init_subclass__":
            return (
                self._is_current_method_receiver_node(node.value)
                and class_object_status is not False
                and self._is_classvar_member_for_initialization(
                    self.current_class_key, node.attr
                )
            )
        function_info = self.current_function_info
        is_factory_method = self.current_function_is_direct_method and (
            self.current_function_name == "__new__"
            or (
                function_info is not None
                and FunctionDecorator.classmethod in function_info.decorator_kinds
            )
        )
        if not is_factory_method or class_object_status is not False:
            return False
        root_class_key = self._class_key_from_attribute_root_value(root_value)
        if root_class_key is None:
            return False
        # PEP 767 explicitly permits the simpler implementation choice of allowing
        # writes to any appropriately typed instance in __new__ and classmethods,
        # without tracking whether the instance came from an approved __new__ call.
        return self.checker.make_type_object(root_class_key).is_in_mro(
            self.current_class_key
        )

    def _is_allowed_init_subclass_class_attribute_initialization(
        self, node: ast.Attribute, root_value: Value, attr: TypeObjectAttribute
    ) -> bool:
        if self.current_function_name != "__init_subclass__":
            return False
        if self.current_class_key is None or not self._is_current_method_receiver_node(
            node.value
        ):
            return False
        if self._is_class_object_attribute_root(root_value) is False:
            return False
        if not class_keys_match(attr.owner.typ, self.current_class_key):
            return False
        return (
            attr.symbol.annotation is not None
            and attr.symbol.is_instance_only
            and not attr.symbol.is_initvar
            and not attr.symbol.is_method
        )

    def _is_class_object_attribute_root(self, value: Value) -> bool | None:
        return _attribute_root_class_info(value).is_class_object

    def _class_key_from_type_call_expr(
        self, call_expr: ast.AST | None
    ) -> ClassKey | None:
        call_node = call_expr
        if (
            not isinstance(call_node, ast.Call)
            or len(call_node.args) != 1
            or call_node.keywords
        ):
            return None
        is_builtin_type_name = (
            isinstance(call_node.func, ast.Name) and call_node.func.id == "type"
        )
        with self.catch_errors():
            callee_value = replace_fallback(
                self.composite_from_node(call_node.func).value
            )
        is_type_callee = (
            (isinstance(callee_value, KnownValue) and callee_value.val is type)
            or (isinstance(callee_value, TypedValue) and callee_value.typ is type)
            or (
                isinstance(callee_value, SubclassValue)
                and isinstance(callee_value.typ, TypedValue)
                and callee_value.typ.typ is type
            )
        )
        if not is_type_callee and not is_builtin_type_name:
            return None
        with self.catch_errors():
            argument_value = self.composite_from_node(call_node.args[0]).value
        return self._class_key_from_attribute_root_value(argument_value)

    def _specialized_self_value_from_generic_alias_partial(
        self, value: PartialValue
    ) -> Value | None:
        if (
            value.operation is not PartialValueOperation.SUBSCRIPT
            or value.runtime_value != TypedValue(types.GenericAlias)
        ):
            return None
        normalized_members: list[Value] = []
        for member in value.members:
            if isinstance(member, (InputSigValue, TypeVarTupleBindingValue)):
                normalized = member
            else:
                normalized = type_from_value(
                    member, self, value.node, suppress_errors=True
                )
            if (
                isinstance(normalized, AnyValue)
                and normalized.source is AnySource.error
            ):
                sequence_normalized = replace_known_sequence_value(member)
                if sequence_normalized != member:
                    normalized = sequence_normalized
                elif isinstance(member, TypedValue):
                    normalized = member
            normalized_members.append(normalized)
        members = tuple(normalized_members)
        root = replace_fallback(value.root)
        if isinstance(root, SyntheticClassObjectValue):
            return replace(root, class_type=GenericValue(root.class_type.typ, members))
        if isinstance(root, KnownValue) and isinstance(root.val, type):
            tobj = self.checker.make_type_object(root.val)
            params = tobj.get_declared_type_params()
            tv_map = typevar_map_from_generic_args(params, members)
            return KnownValueWithTypeVars(root.val, tv_map)
        if isinstance(root, TypedValue):
            return GenericValue(root.typ, members)
        return None

    def _should_check_plain_class_object_instance_member_access(
        self, class_key: ClassKey
    ) -> bool:
        if self._is_enum_class_key(class_key):
            return False
        is_dataclass, _ = self._get_dataclass_status_for_type(class_key)
        if is_dataclass:
            return False
        return True

    def _is_instance_member_accessed_through_class(
        self, root_composite: Composite, attr_name: str, node: ast.AST | None = None
    ) -> bool:
        if attr_name in {
            "__name__",
            "__qualname__",
            "__module__",
            "__doc__",
            "__annotations__",
        }:
            return False
        call_expr: ast.AST | None = root_composite.node
        if isinstance(node, ast.Attribute):
            call_expr = node.value
        type_call_key = self._class_key_from_type_call_expr(call_expr)
        if type_call_key is not None and self._is_instance_only_member(
            type_call_key, attr_name
        ):
            return True
        concrete_root = replace_fallback(root_composite.value)
        if isinstance(concrete_root, KnownValue) and isinstance(
            concrete_root.val, type
        ):
            marker = object()
            if safe_getattr(concrete_root.val, attr_name, marker) is not marker:
                return False
        if (
            isinstance(concrete_root, TypedValue)
            and isinstance(concrete_root.typ, type)
            and safe_issubclass(concrete_root.typ, type)
        ):
            # A bare metatype instance such as ``type`` or a custom metaclass
            # annotation represents instances of that metaclass, not a specific
            # class whose instance-only members should be rejected via plain
            # class-object lookup rules.
            return False
        root_info = _attribute_root_class_info(root_composite.value)
        if not root_info.is_subscripted_class_alias:
            if (
                root_info.class_key is None
                or root_info.is_class_object is not True
                or not self._should_check_plain_class_object_instance_member_access(
                    root_info.class_key
                )
            ):
                return False
            return self._is_instance_only_member(root_info.class_key, attr_name)
        return root_info.class_key is not None and self._is_instance_only_member(
            root_info.class_key, attr_name
        )

    def _maybe_replace_tuple_subtype_with_tuple_sequence(self, value: Value) -> Value:
        if isinstance(value, TypeAliasValue):
            return value
        root_value = replace_fallback(value)
        if isinstance(root_value, SyntheticClassObjectValue):
            return value
        if isinstance(root_value, KnownValue) and isinstance(root_value.val, type):
            return value
        class_key = class_key_from_value(root_value)
        if class_key is not None:
            getitem = lookup_declared_symbol_with_owner(class_key, "__getitem__", self)
            if getitem is not None and getitem[0] is not tuple:
                return value
        members = tuple_members_from_value(value, self)
        if members is None:
            return value
        return SequenceValue(tuple, members)

    def _is_final_imported_name(self, source_module: Value, alias_name: str) -> bool:
        if not isinstance(source_module, KnownValue):
            return False
        module = source_module.val
        if not isinstance(module, types.ModuleType):
            return False
        annotations = safe_getattr(module, "__annotations__", None)
        if not isinstance(annotations, Mapping) or alias_name not in annotations:
            return False
        try:
            expr = annotation_expr_from_runtime(
                annotations[alias_name],
                visitor=self,
                globals=module.__dict__,
                suppress_errors=True,
            )
        except Exception:
            return False
        _, qualifiers = expr.maybe_unqualify({Qualifier.Final})
        return Qualifier.Final in qualifiers

    def _is_forbidden_annotated_call(self, callee: Value) -> bool:
        if not isinstance(callee, KnownValue):
            return False
        if is_typing_name(callee.val, "Annotated"):
            return True
        return is_typing_name(get_origin(callee.val), "Annotated")

    def _allow_missing_return(self, info: FunctionInfo) -> bool:
        if (
            FunctionDecorator.overload in info.decorator_kinds
            or FunctionDecorator.evaluated in info.decorator_kinds
        ):
            return True
        node = info.node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return False
        if not self._has_only_docstring_and_stub(node):
            return False
        if FunctionDecorator.abstractmethod in info.decorator_kinds:
            return True
        return (
            self.current_class is not None
            and self.checker.make_type_object(self.current_class).is_protocol()
        )

    def _return_annotation_allows_implicit_none(self, value: Value) -> bool:
        if _is_known_none_annotation(value):
            return True
        can_assign = has_relation(value, KnownNone, Relation.ASSIGNABLE, self)
        return not isinstance(can_assign, CanAssignError)

    def _generator_return_annotation_allows_implicit_none(
        self, info: FunctionInfo
    ) -> bool:
        return_annotation = info.get_generator_return_type(self)
        can_assign = has_relation(
            return_annotation, KnownNone, Relation.ASSIGNABLE, self
        )
        return not isinstance(can_assign, CanAssignError)

    def _return_annotation_has_invalid_error(self, annotation: ast.expr) -> bool:
        return any(
            (subnode, ErrorCode.invalid_annotation) in self.seen_errors
            for subnode in ast.walk(annotation)
        )

    def _has_only_docstring_and_stub(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> bool:
        body = node.body
        if not body:
            return False
        if len(body) == 1:
            candidate = body[0]
        elif (
            len(body) == 2
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            candidate = body[1]
        else:
            return False
        if isinstance(candidate, ast.Pass):
            return True
        return (
            isinstance(candidate, ast.Expr)
            and isinstance(candidate.value, ast.Constant)
            and candidate.value.value is Ellipsis
        )

    def check_typeis(self, info: FunctionInfo) -> None:
        if info.return_annotation is None:
            return
        assert isinstance(info.node, (ast.FunctionDef, ast.AsyncFunctionDef))
        assert info.node.returns is not None
        _, ti = unannotate_value(info.return_annotation, TypeIsExtension)
        for type_is in ti:
            param = self._get_typeis_parameter(info)
            if param is None:
                self._show_error_if_checking(
                    info.node,
                    "TypeIs must be used on a function taking at least one positional parameter",
                    error_code=ErrorCode.invalid_typeguard,
                )
                continue
            can_assign = has_relation(
                param.annotation, type_is.guarded_type, Relation.ASSIGNABLE, self
            )
            if isinstance(can_assign, CanAssignError):
                self._show_error_if_checking(
                    info.node.returns,
                    f"TypeIs narrowed type {type_is.guarded_type} is incompatible "
                    f"with parameter {param.name}",
                    error_code=ErrorCode.typeis_must_be_subtype,
                    detail=can_assign.display(),
                )
        _, tg = unannotate_value(info.return_annotation, TypeGuardExtension)
        for _ in tg:
            param = self._get_typeis_parameter(info)
            if param is None:
                self._show_error_if_checking(
                    info.node,
                    "TypeGuard must be used on a function taking at least one positional parameter",
                    error_code=ErrorCode.invalid_typeguard,
                )

    def _get_typeis_parameter(self, info: FunctionInfo) -> SigParameter | None:
        index = 0
        if FunctionDecorator.classmethod in info.decorator_kinds or (
            info.is_nested_in_class
            and FunctionDecorator.classmethod not in info.decorator_kinds
            and FunctionDecorator.staticmethod not in info.decorator_kinds
        ):
            index = 1
        if len(info.params) <= index:
            return None
        param = info.params[index].param
        if param.kind not in (
            ParameterKind.POSITIONAL_ONLY,
            ParameterKind.POSITIONAL_OR_KEYWORD,
        ):
            return None
        return param

    def _set_argspec_to_retval(
        self, val: Value, info: FunctionInfo, result: FunctionResult
    ) -> None:
        if isinstance(info.node, ast.Lambda) or info.node.returns is not None:
            return
        if info.async_kind == AsyncFunctionKind.async_proxy:
            # Don't attempt to infer the return value of async_proxy functions, since it will be
            # set within the Future returned. Without this, we'll incorrectly infer the return
            # value to be the Future instead of the Future's value.
            return
        if info.node.decorator_list:
            if len(info.decorators) != 1:
                return  # With decorators we don't know what it will return
            unapplied_decorator, _, _ = next(iter(info.decorators))
            if unapplied_decorator not in SAFE_DECORATORS_FOR_ARGSPEC_TO_RETVAL:
                return  # With decorators we don't know what it will return
        return_value = result.return_value

        if result.is_generator and return_value == KnownNone:
            return_value = AnyValue(AnySource.inference)

        # pure async functions are otherwise incorrectly inferred as returning whatever the
        # underlying function returns
        if info.async_kind == AsyncFunctionKind.pure:
            task_cls = get_task_cls(info.potential_function)
            return_value = AsyncTaskIncompleteValue(task_cls, return_value)

        if isinstance(info.node, ast.AsyncFunctionDef) or (
            FunctionDecorator.decorated_coroutine in info.decorator_kinds
        ):
            return_value = make_coro_type(return_value)

        if isinstance(val, KnownValue) and isinstance(val.val, property):
            fget = val.val.fget
            if fget is None:
                return
            val = KnownValue(fget)

        sig = self.signature_from_value(val)
        if sig is None or sig.has_return_value():
            return
        self._argspec_to_retval[id(sig)] = (return_value, sig)

    def _get_potential_function(self, node: FunctionDefNode) -> object | None:
        scope_type = self.scopes.scope_type()
        if scope_type == ScopeType.module_scope and self.module is not None:
            potential_function = safe_getattr(self.module, node.name, None)
        elif scope_type == ScopeType.class_scope and isinstance(
            self.current_class, type
        ):
            potential_function = safe_getattr(self.current_class, node.name, None)
        else:
            potential_function = None

        if potential_function is not None and self._should_track_callable_usage():
            if is_marked_used(potential_function):
                return potential_function
            sig = self.signature_from_value(KnownValue(potential_function))
            if isinstance(sig, Signature):
                self.checker.callable_tracker.record_callable(
                    node,
                    potential_function,
                    sig,
                    scopes=self.scopes,
                    ctx=self,
                    receiver_param_name=self._get_callable_receiver_param_name(node),
                    owner_type=(
                        self.current_class
                        if isinstance(self.current_class, type)
                        else None
                    ),
                    method_name=node.name,
                )
        return potential_function

    def record_call(self, callable: object, arguments: CallArgs) -> None:
        if self._should_track_callable_usage():
            self.checker.callable_tracker.record_call(callable, arguments)

    def _should_track_callable_usage(self) -> bool:
        return (
            self.options.is_error_code_enabled_anywhere(
                ErrorCode.suggested_parameter_type
            )
            or self.checker.should_check_unused_call_patterns
        )

    def _get_callable_receiver_param_name(self, node: FunctionDefNode) -> str | None:
        if self.scopes.scope_type() != ScopeType.class_scope:
            return None
        if any(
            self._is_staticmethod_decorator(decorator)
            for decorator in node.decorator_list
        ):
            return None
        params = [*node.args.posonlyargs, *node.args.args]
        if not params:
            return None
        return params[0].arg

    def _is_staticmethod_decorator(self, node: ast.AST) -> bool:
        path = get_attribute_path(node)
        return path is not None and path[-1] == "staticmethod"

    def visit_Lambda(self, node: ast.Lambda) -> Value:
        with self.asynq_checker.set_func_name("<lambda>"):
            with self.compute_function_info(node) as info:
                with override(self, "current_function_info", info):
                    result = self._visit_function_body(info)
            return compute_value_of_function(info, self, result=result.return_value)

    def _visit_function_body(self, function_info: FunctionInfo) -> FunctionResult:
        is_collecting = self._is_collecting()
        node = function_info.node

        class_ctx = (
            contextlib.nullcontext()
            if not self.scopes.is_nested_function()
            else override(self, "current_class", None)
        )
        with class_ctx:
            self._check_method_first_arg(node, function_info=function_info)
        infos = function_info.params
        params = [info.param for info in infos]

        if is_collecting and not self.scopes.contains_scope_of_type(
            ScopeType.function_scope
        ):
            return FunctionResult()

        if FunctionDecorator.evaluated in function_info.decorator_kinds:
            if self._is_collecting() or isinstance(node, ast.Lambda):
                return FunctionResult()
            with self.scopes.allow_only_module_scope():
                # The return annotation doesn't actually matter for validation.
                evaluator = SyntheticEvaluator.from_visitor(
                    node, self, AnyValue(AnySource.marker)
                )
                ctx = type_evaluation.EvalContext(
                    variables={param.name: param.annotation for param in params},
                    positions={param.name: type_evaluation.DEFAULT for param in params},
                    can_assign_context=self,
                    tv_map=TypeVarMap(),
                )
                for error in evaluator.validate(ctx):
                    self.show_error(
                        error.node, error.message, error_code=ErrorCode.bad_evaluator
                    )
                if self.annotate:
                    with (
                        self.catch_errors(),
                        self.scopes.add_scope(
                            ScopeType.function_scope, scope_node=node
                        ),
                    ):
                        self._generic_visit_list(node.body)
            return FunctionResult()

        # We pass in the node to add_scope() and visit the body once in collecting
        # mode if in a nested function, so that constraints on nonlocals in the outer
        # scope propagate into this scope. This means that we'll use the constraints
        # of the place where the function is defined, not those of where the function
        # is called, which is strictly speaking wrong but should be fine in practice.
        with (
            self.scopes.add_scope(ScopeType.function_scope, scope_node=node),
            override(self, "is_generator", False),
            override(self, "async_kind", function_info.async_kind),
            override(self, "_name_node_to_statement", {}),
        ):
            scope = self.scopes.current_scope()
            assert isinstance(scope, FunctionScope)

            def value_for_param_scope(param: SigParameter) -> Value:
                if param.kind is not ParameterKind.VAR_POSITIONAL:
                    return param.annotation
                annotation = param.annotation
                if isinstance(annotation, TypeVarTupleBindingValue):
                    return SequenceValue(tuple, list(annotation.binding))
                if isinstance(annotation, TypeVarTupleValue):
                    return SequenceValue(tuple, [(True, annotation)])
                return param.annotation

            for info in infos:
                scope.set_declared_type(
                    info.param.name, info.param.annotation, False, info.node
                )
                if info.is_self:
                    # we need this for the implementation of super()
                    self.scopes.set(
                        "%first_arg",
                        info.param.annotation,
                        "%first_arg",
                        VisitorState.check_names,
                    )
                self.scopes.set(
                    info.param.name,
                    value_for_param_scope(info.param),
                    info.node,
                    VisitorState.check_names,
                )

            with (
                override(self, "state", VisitorState.collect_names),
                override(self, "return_values", []),
                self.yield_checker.set_function_node(node),
            ):
                if isinstance(node, ast.Lambda):
                    self.visit(node.body)
                else:
                    self._generic_visit_list(node.body)
                scope.get_local(LEAVES_SCOPE, node, self.state, can_assign_ctx=self)
            assignments = scope.nonlocal_assignments()
            if is_collecting:
                return FunctionResult(
                    is_generator=self.is_generator, deferred_assignments=assignments
                )

            # otherwise we may end up using results from the last yield (generated during the
            # collect state) to evaluate the first one visited during the check state
            scope.name_to_current_definition_nodes.pop(LEAVES_SCOPE, None)
            scope.name_to_current_definition_nodes.pop(LEAVES_LOOP, None)
            self.yield_checker.reset_yield_checks()

            with (
                override(self, "current_class", None),
                override(self, "state", VisitorState.check_names),
                override(self, "return_values", []),
                self.yield_checker.set_function_node(node),
            ):
                if isinstance(node, ast.Lambda):
                    return_values = [self.visit(node.body)]
                else:
                    self._generic_visit_list(node.body)
                    return_values = self.return_values
                return_set, _ = scope.get_local(
                    LEAVES_SCOPE, node, self.state, can_assign_ctx=self
                )

            self._check_function_unused_vars(scope)
            result = self._compute_return_type(
                node, return_values, return_set, function_info, params
            )
            result.deferred_assignments = assignments
            return result

    def _compute_return_type(
        self,
        node: FunctionNode,
        return_values: Sequence[Value | None],
        return_set: Value,
        info: FunctionInfo,
        params: Sequence[SigParameter],
    ) -> FunctionResult:
        # Ignore generators for now.
        if (
            isinstance(return_set, AnyValue)
            or return_set is NO_RETURN_VALUE
            or (
                self.is_generator
                and info.async_kind
                in (AsyncFunctionKind.async_proxy, AsyncFunctionKind.pure)
            )
        ):
            has_return = True
        elif return_set is UNINITIALIZED_VALUE:
            has_return = False
        else:
            assert False, return_set
        # if the return value was never set, the function returns None
        if not return_values:
            return FunctionResult(
                KnownNone, has_return=has_return, is_generator=self.is_generator
            )
        # None is added to return_values if the function raises an error.
        return_values = [val for val in return_values if val is not None]
        # If it only ever raises an error, we don't know what it returns. Strictly
        # this should perhaps be NoReturnValue, but that leads to issues because
        # in practice this condition often occurs in abstract methods that just
        # raise NotImplementedError.
        if not return_values:
            ret = AnyValue(AnySource.inference)
        else:
            ret = unite_values(*return_values)
        return FunctionResult(
            ret, has_return=has_return, is_generator=self.is_generator
        )

    def _check_function_unused_vars(
        self, scope: FunctionScope, enclosing_statement: ast.stmt | None = None
    ) -> None:
        """Shows errors for any unused variables in the function."""
        all_def_nodes = set(
            chain.from_iterable(scope.name_to_all_definition_nodes.values())
        )
        all_used_def_nodes = set(
            chain.from_iterable(scope.usage_to_definition_nodes.values())
        )
        all_unused_nodes = all_def_nodes - all_used_def_nodes
        for unused in all_unused_nodes:
            # Ignore names not defined through a Name node (e.g., function arguments)
            if not isinstance(unused, ast.Name) or not self._is_write_ctx(unused.ctx):
                continue
            # Ignore names that are meant to be ignored
            if unused.id.startswith("_"):
                continue
            # Ignore names involved in global and similar declarations
            if unused.id in scope.accessed_from_special_nodes:
                continue
            replacement = None
            if self._name_node_to_statement is not None:
                # Ignore some names defined in unpacking assignments. This should behave as follows:
                #   a, b = c()  # error only if a and b are both unused
                #   a, b = yield c.asynq()  # same
                #   a, b = yield (func1.asynq(), func2.asynq())  # error if either a or b is unused
                #   [None for i in range(3)]  # error
                #   [a for a, b in pairs]  # no error
                #   [None for a, b in pairs]  # error
                statement = self._name_node_to_statement.get(unused)
                if isinstance(statement, ast.Assign):
                    # it's an assignment
                    if not (
                        isinstance(statement.value, ast.Yield)
                        and isinstance(statement.value.value, ast.Tuple)
                    ):
                        # but not an assignment originating from yielding a tuple (which is
                        # probably an async yield)

                        # We need to loop over the targets to handle code like "a, b = c = func()".
                        # If the target containing our unused variable is a tuple and some of its
                        # members are not unused, ignore it.
                        partly_used_target = False
                        for target in statement.targets:
                            if (
                                isinstance(target, (ast.List, ast.Tuple))
                                and _contains_node(target.elts, unused)
                                and not _all_names_unused(target.elts, all_unused_nodes)
                            ):
                                partly_used_target = True
                                break
                        if partly_used_target:
                            continue
                    if len(statement.targets) == 1 and not isinstance(
                        statement.targets[0], (ast.List, ast.Tuple)
                    ):
                        replacement = self.remove_node(unused, statement)
                elif isinstance(statement, ast.comprehension):
                    if isinstance(statement.target, ast.Tuple):
                        if not _all_names_unused(
                            statement.target.elts, all_unused_nodes
                        ):
                            continue
                    else:
                        replacement = self.replace_node(
                            unused,
                            ast.Name(id="_", ctx=ast.Store()),
                            enclosing_statement,
                        )
                elif isinstance(statement, ast.AnnAssign):
                    # Ignore bare annotations (`x: int`), which don't assign a value.
                    # But treat `x: int = value` like a regular assignment for
                    # unused-variable reporting.
                    if statement.value is None:
                        continue
                    replacement = self.remove_node(unused, statement)
            if all(
                node in all_unused_nodes
                for node in scope.name_to_all_definition_nodes[unused.id]
            ):
                self._show_error_if_checking(
                    unused,
                    f"Variable {unused.id} is never accessed",
                    error_code=ErrorCode.unused_variable,
                    replacement=replacement,
                )
            else:
                self._show_error_if_checking(
                    unused,
                    f"Assigned value of {unused.id} is never accessed",
                    error_code=ErrorCode.unused_assignment,
                    replacement=replacement,
                )

    def value_of_annotation(self, node: ast.expr) -> Value:
        expr = self.expr_of_annotation(node)
        val, _ = expr.unqualify(qualifier_error_code=ErrorCode.invalid_qualifier)
        if isinstance(val, TypeAliasValue):
            return val.get_value()
        return val

    def expr_of_annotation(self, node: ast.expr) -> AnnotationExpr:
        with override(self, "state", VisitorState.collect_names):
            annotated_type = self._visit_annotation(node)
        return self._expr_of_annotation_type(annotated_type, node)

    def _visit_annotation(self, node: ast.AST) -> Value:
        with override(self, "in_annotation", True):
            if self.active_type_params.has_variance_collection() and isinstance(
                node, ast.Constant
            ):
                parsed_string_annotation = _parse_string_annotation_expr(
                    node.value, node
                )
                if parsed_string_annotation is not None:
                    with self.catch_errors():
                        self.visit(parsed_string_annotation)
            if _contains_unpack_annotation_syntax(node):
                if self.annotate:
                    with self.catch_errors():
                        self.visit(node)
                val = value_from_ast(node, visitor=self)
                if self.annotate:
                    set_inferred_value(node, val)
            else:
                val = self.visit(node)
            if self._is_invalid_generic_annotation_node(node):
                self._show_error_if_checking(
                    node,
                    "Generic[...] is valid only as a base class",
                    error_code=ErrorCode.invalid_annotation,
                )
            self.check_for_missing_generic_params(node, val)
            return val

    def _is_invalid_generic_annotation_node(self, node: ast.AST) -> bool:
        target = node.value if isinstance(node, ast.Subscript) else node
        value = value_from_ast(target, visitor=self, error_on_unrecognized=False)
        for subval in flatten_values(replace_fallback(value)):
            candidate: object
            if isinstance(subval, SyntheticClassObjectValue):
                subval = subval.class_type
            if isinstance(subval, KnownValue):
                candidate = subval.val
            elif isinstance(subval, TypedValue):
                candidate = subval.typ
            else:
                continue
            if is_typing_name(candidate, "Generic"):
                return True
        return False

    def check_for_missing_generic_params(self, node: ast.AST, value: Value) -> None:
        display_value: object
        val: ClassKey | None
        if isinstance(value, KnownValue):
            display_value = value.val
            val_obj = value.val
            if not safe_isinstance(val_obj, type):
                args = get_args(val_obj)
                if args:
                    return
                val_obj = get_origin(val_obj)
                if not safe_isinstance(val_obj, type):
                    return
                if val_obj is tuple and value.val is not tuple:
                    # tuple[()]
                    return
            if isinstance(val_obj, GenericAlias):
                return
            val = val_obj
        elif isinstance(value, SyntheticClassObjectValue):
            if not isinstance(node, (ast.Name, ast.Attribute)):
                return
            if type(value.class_type) is TypedValue:
                if not self._is_local_synthetic_class_key(value.class_type.typ):
                    return
                display_value = value.class_type.typ
                val = value.class_type.typ
            elif value.class_key is not None:
                display_value = value.class_key
                val = value.class_key
            else:
                return
        else:
            return
        generic_params = self.checker.get_type_parameters(val)
        if not generic_params or all(
            type_param.default is not None for type_param in generic_params
        ):
            return
        self.show_error(
            node,
            f"Missing type parameters for generic type {stringify_object(display_value)}",
            error_code=ErrorCode.missing_generic_parameters,
        )

    def _expr_of_annotation_type(self, val: Value, node: ast.AST) -> AnnotationExpr:
        """Given a value encountered in a type annotation, return a type."""
        return annotation_expr_from_value(
            val, visitor=self, node=node, suppress_errors=self._is_collecting()
        )

    def _is_local_synthetic_class_key(self, typ: ClassKey) -> bool:
        if not isinstance(typ, ClassOwner):
            return False
        if self.module is not None and self.module.__name__:
            return str(typ).startswith(f"{self.module.__name__}.")
        return str(typ).startswith(f"{self.filename}.")

    def _check_method_first_arg(
        self, node: FunctionNode, function_info: FunctionInfo
    ) -> None:
        """Makes sure the first argument to a method is self or cls."""
        if not isinstance(self.current_class, (type, ClassOwner)):
            return
        # staticmethods have no restrictions
        if FunctionDecorator.staticmethod in function_info.decorator_kinds:
            return
        # try to confirm that it's actually a method
        if isinstance(node, ast.Lambda):
            return
        if isinstance(self.current_class, type) and not hasattr(
            self.current_class, node.name
        ):
            return
        if node.name in IMPLICIT_CLASSMETHODS:
            return
        first_must_be = (
            "cls"
            if FunctionDecorator.classmethod in function_info.decorator_kinds
            else "self"
        )
        positional_args = [*node.args.posonlyargs, *node.args.args]
        if len(positional_args) < 1 or len(node.args.defaults) == len(positional_args):
            self.show_error(
                node,
                "Method must have at least one non-keyword argument",
                ErrorCode.method_first_arg,
            )
        elif positional_args[0].arg != first_must_be:
            self.show_error(
                node,
                f"First argument to method should be {first_must_be}",
                ErrorCode.method_first_arg,
            )

    def visit_Global(self, node: ast.Global) -> None:
        if self.scopes.scope_type() != ScopeType.function_scope:
            self._show_error_if_checking(node, error_code=ErrorCode.bad_global)
            return

        module_scope = self.scopes.module_scope()
        for name in node.names:
            if self.unused_finder is not None and module_scope.scope_object is not None:
                assert isinstance(module_scope.scope_object, types.ModuleType)
                self.unused_finder.record(
                    module_scope.scope_object, name, module_scope.scope_object.__name__
                )
            with (
                override(self, "ann_assign_type", (None, True))
                if module_scope.is_final(name)
                else contextlib.nullcontext()
            ):
                self._set_name_in_scope(
                    name, node, ReferencingValue(module_scope, name)
                )

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        if self.scopes.scope_type() != ScopeType.function_scope:
            self._show_error_if_checking(node, error_code=ErrorCode.bad_nonlocal)
            return

        for name in node.names:
            defining_scope = self.scopes.get_nonlocal_scope(
                name, self.scopes.current_scope()
            )
            if defining_scope is None:
                # this is a SyntaxError, so it might be impossible to reach this branch
                self._show_error_if_checking(
                    node,
                    f"nonlocal name {name} does not exist in any enclosing scope",
                    error_code=ErrorCode.bad_nonlocal,
                )
                defining_scope = self.scopes.module_scope()
            with (
                override(self, "ann_assign_type", (None, True))
                if defining_scope.is_final(name)
                else contextlib.nullcontext()
            ):
                self._set_name_in_scope(
                    name, node, ReferencingValue(defining_scope, name)
                )

    def check_deprecation(self, node: ast.AST | None, value: Value) -> bool:
        if isinstance(value, AnnotatedValue):
            if value.has_metadata_of_type(SkipDeprecatedExtension):
                return False
            for metadata in value.get_metadata_of_type(DeprecatedExtension):
                if node is not None:
                    self._show_error_if_checking(
                        node,
                        f"{value} is deprecated: {metadata.deprecation_message}",
                        error_code=ErrorCode.deprecated,
                    )
                return True
            return self.check_deprecation(node, value.value)
        if isinstance(
            value,
            (
                InputSigValue,
                PartialCallValue,
                TypeVarTupleBindingValue,
                TypeVarTupleValue,
                TypeVarValue,
                ParamSpecArgsValue,
                ParamSpecKwargsValue,
            ),
        ):
            return False
        value = replace_fallback(value)
        if isinstance(value, UnboundMethodValue):
            method = value.get_method()
            if method is None:
                return False
            return self.check_deprecation(node, KnownValue(method))
        if isinstance(value, CallableValue):
            if not isinstance(value.signature, Signature):
                return False
            if value.signature.deprecated is None:
                return False
            deprecated = value.signature.deprecated
        elif isinstance(value, KnownValue):
            deprecated = safe_getattr(value.val, "__deprecated__", None)
            if deprecated is None:
                return False
        else:
            return False
        if not safe_isinstance(deprecated, str):
            # happens with Mock objects
            return False
        if node is not None:
            self._show_error_if_checking(
                node,
                f"{value} is deprecated: {deprecated}",
                error_code=ErrorCode.deprecated,
            )
        return True

    # Imports

    def check_for_disallowed_import(
        self, node: ast.AST, name: str, *, check_parents: bool = True
    ) -> None:
        disallowed = self.options.get_value_for(DisallowedImports)
        parts = name.split(".") if check_parents else [name]
        for i in range(len(parts)):
            name_to_check = ".".join(parts[: i + 1])
            if name_to_check in disallowed:
                self._show_error_if_checking(
                    node,
                    f"Disallowed import of module {name!r}",
                    error_code=ErrorCode.disallowed_import,
                )
                break

    def visit_Import(self, node: ast.Import) -> None:
        self.generic_visit(node)
        if self.scopes.scope_type() == ScopeType.module_scope:
            for name in node.names:
                self.import_name_to_node[name.name] = node

        for alias in node.names:
            self.check_for_disallowed_import(node, alias.name)
            self._try_to_import(alias.name)
            if (
                sys.version_info >= (3, 15)
                and node.is_lazy
                and alias.asname is None
                and "." in alias.name
            ):
                # A lazy import of a missing submodule fails only on first use.
                self._get_module(alias.name, node)
            # "import a.b" sets the name "a", but "import a.b as c" sets "c" to the value "a.b"
            varname = (
                alias.name if alias.asname is not None else alias.name.split(".")[0]
            )
            mod = self._get_module(varname, node)
            self._set_alias_in_scope(alias, mod, node=node)

    def _set_alias_in_scope(
        self,
        alias: ast.alias,
        value: Value,
        *,
        force_public: bool = False,
        is_final: bool = False,
        node: ast.AST,
    ) -> None:
        if self.check_deprecation(alias, value):
            value = annotate_value(value, [SkipDeprecatedExtension()])
        annotation_ctx = (
            override(self, "ann_assign_type", (None, True))
            if is_final
            else contextlib.nullcontext()
        )
        with annotation_ctx:
            if alias.asname is not None:
                self._set_name_in_scope(
                    alias.asname,
                    alias,
                    value,
                    private=not force_public and alias.asname != alias.name,
                )
            else:
                self._set_name_in_scope(
                    alias.name.split(".")[0], alias, value, private=not force_public
                )

    def _maybe_annotate_type_checking_value(
        self, value: Value, *, module_name: str | None, attribute_name: str
    ) -> Value:
        if attribute_name == "TYPE_CHECKING" and module_name in TYPE_CHECKING_MODULES:
            return annotate_value(value, [DefiniteValueExtension(True)])
        return value

    def _resolve_name_from_typeshed_module(
        self, module_name: str, attribute_name: str
    ) -> Value | None:
        finder = self.checker.ts_finder
        if not self._typeshed_module_exists(module_name):
            return None
        value = finder.resolve_name_if_present(module_name, attribute_name)
        if value is None:
            return None
        return self._maybe_annotate_type_checking_value(
            value, module_name=module_name, attribute_name=attribute_name
        )

    def _typeshed_module_exists(self, module_name: str) -> bool:
        path = typeshed_client.ModulePath(tuple(module_name.split(".")))
        return self.checker.ts_finder.resolver.get_module(path).exists

    def _get_module(self, name: str, node: ast.AST) -> Value:
        if name not in sys.modules:
            self._try_to_import(name)
        if name in sys.modules:
            # import a.b.c only succeeds if a.b.c is a module that
            # exists, but it doesn't return the module a.b.c, it
            # follows the attribute chain. But this isn't true for
            # ImportFrom.
            if isinstance(node, ast.ImportFrom):
                return KnownValue(sys.modules[name])
            pieces = name.split(".")
            base_module = sys.modules.get(pieces[0])
            for piece in pieces[1:]:
                if not safe_hasattr(base_module, piece):
                    self._show_error_if_checking(
                        node,
                        f"Cannot import {name} because {piece} is not an attribute"
                        f" of {base_module!r}",
                        error_code=ErrorCode.import_failed,
                    )
                    return AnyValue(AnySource.unresolved_import)
                base_module = getattr(base_module, piece)
            return KnownValue(base_module)
        else:
            # TODO: Maybe get the module from stubs?
            self._show_error_if_checking(
                node, f"Cannot import {name}", error_code=ErrorCode.import_failed
            )
            return AnyValue(AnySource.unresolved_import)

    def _try_to_import(self, module_name: str) -> None:
        try:
            __import__(module_name)
        except Exception:
            self._try_to_import_stub(module_name)

    def _try_to_import_stub(self, module_name: str) -> None:
        parts = module_name.split(".")
        search_paths = [
            *[Path(path) for path in self.options.get_value_for(ImportPaths)],
            Path.cwd(),
        ]
        for entry in sys.path:
            try:
                search_paths.append(Path(entry))
            except TypeError:
                continue
        for base in search_paths:
            module_file = base.joinpath(*parts).with_suffix(".pyi")
            package_file = base.joinpath(*parts, "__init__.pyi")
            for candidate in (module_file, package_file):
                if not candidate.exists():
                    continue
                try:
                    importer.import_module(module_name, candidate.resolve())
                except Exception:
                    continue
                return

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.generic_visit(node)
        # this is used to decide where to add additional imports (after the first import), so
        # exclude __future__ imports
        if (
            self.scopes.scope_type() == ScopeType.module_scope
            and node.module
            and node.module != "__future__"
        ):
            self.import_name_to_node[node.module] = node
        if node.module == "__future__":
            for name in node.names:
                self.future_imports.add(name.name)

        if node.module is not None and node.level == 0:
            self.check_for_disallowed_import(node, node.module)
            for alias in node.names:
                self.check_for_disallowed_import(
                    alias, f"{node.module}.{alias.name}", check_parents=False
                )

        self._maybe_record_usages_from_import(node)

        # See if we can get the names from the stub instead
        if (
            node.module is not None
            and node.level == 0
            # pycroscope.extensions has a stub only for the purpose of other stubs
            # it shouldn't be used for runtime imports
            and node.module != "pycroscope.extensions"
        ):
            unresolved_aliases: list[ast.alias] = []
            if self._typeshed_module_exists(node.module):
                for alias in node.names:
                    val = self._resolve_name_from_typeshed_module(
                        node.module, alias.name
                    )
                    if val is None:
                        unresolved_aliases.append(alias)
                    else:
                        self._maybe_show_private_from_import_error(alias, node.module)
                        self._set_alias_in_scope(alias, val, node=node)
                if not unresolved_aliases:
                    return
            else:
                unresolved_aliases = list(node.names)
        else:
            unresolved_aliases = list(node.names)

        is_init = self.filename.endswith("/__init__.py")
        source_module = self._get_import_from_module(node)

        # from .a import b implicitly sets a in the parent module's namespace.
        # We allow relying on this behavior.
        if (
            is_init
            and node.module is not None
            and "." not in node.module
            and node.level == 1
        ):
            self._set_name_in_scope(node.module, node, source_module, private=False)

        for alias in unresolved_aliases:
            if alias.name == "*":
                if isinstance(source_module, KnownValue) and isinstance(
                    source_module.val, types.ModuleType
                ):
                    for name, val in list(source_module.val.__dict__.items()):
                        if name.startswith("_"):
                            continue
                        with (
                            override(self, "ann_assign_type", (None, True))
                            if self._is_final_imported_name(source_module, name)
                            else contextlib.nullcontext()
                        ):
                            self._set_name_in_scope(
                                name, alias, KnownValue(val), private=False
                            )
                else:
                    self._show_error_if_checking(
                        node,
                        f"Cannot import * from unresolved module {node.module!r}",
                        ErrorCode.invalid_import,
                    )
                continue
            val = self._get_import_from_value(source_module, alias.name, node)
            self._maybe_show_private_from_import_error(
                alias, self._imported_module_name(source_module)
            )
            val = self._maybe_annotate_type_checking_value(
                val, module_name=node.module, attribute_name=alias.name
            )
            self._set_alias_in_scope(
                alias,
                val,
                force_public=is_init and node.level == 1,
                is_final=self._is_final_imported_name(source_module, alias.name),
                node=node,
            )

    def _get_import_from_value(
        self, source_module: Value, alias_name: str, node: ast.ImportFrom
    ) -> Value:
        val = self.get_attribute_from_value(source_module, alias_name)
        if val is not UNINITIALIZED_VALUE:
            return val
        if isinstance(source_module, KnownValue) and isinstance(
            source_module.val, types.ModuleType
        ):
            name = f"{source_module.val.__name__}.{alias_name}"
            self._try_to_import(name)
            val = self.get_attribute_from_value(source_module, alias_name)
            if val is not UNINITIALIZED_VALUE:
                return val
            self._try_to_import_stub(source_module.val.__name__)
            refreshed_source_module = self._get_module(source_module.val.__name__, node)
            val = self.get_attribute_from_value(refreshed_source_module, alias_name)
            if val is not UNINITIALIZED_VALUE:
                return val

        self._show_error_if_checking(
            node,
            f"Cannot import name {alias_name!r} from {node.module!r}",
            ErrorCode.import_failed,
        )
        return AnyValue(AnySource.error)

    def _imported_module_name(self, source_module: Value) -> str | None:
        if isinstance(source_module, KnownValue) and isinstance(
            source_module.val, types.ModuleType
        ):
            return source_module.val.__name__
        if isinstance(source_module, SyntheticModuleValue):
            return ".".join(source_module.module_path)
        return None

    def _show_private_import_error(
        self, node: ast.AST, module_name: str | None, attr: str
    ) -> None:
        if not is_private_module_member_name(attr):
            return
        if (
            module_name is not None
            and self.module is not None
            and module_name == self.module.__name__
        ):
            return
        if module_name is None:
            message = f"Use of private module member {attr!r}"
        else:
            message = f"Use of private module member {module_name}.{attr}"
        self._show_error_if_checking(node, message, error_code=ErrorCode.private_import)

    def _maybe_show_private_from_import_error(
        self, alias: ast.alias, module_name: str | None
    ) -> None:
        if alias.name != "*":
            self._show_private_import_error(alias, module_name, alias.name)

    def _get_import_from_module(self, node: ast.ImportFrom) -> Value:
        if node.level > 0:
            if self.module is None:
                return AnyValue(AnySource.unresolved_import)
            level = node.level
            if self.filename.endswith("/__init__.py"):
                level -= 1

            current_module_path = [
                str(part) for part in self.module.__name__.split(".")
            ]
            if level >= len(current_module_path):
                self._show_error_if_checking(
                    node,
                    "Attempted relative import beyond top-level package",
                    error_code=ErrorCode.invalid_import,
                )
                return AnyValue(AnySource.error)
            if level:
                current_module_path = current_module_path[:-level]
            if node.module is not None:
                current_module_path.append(node.module)
            module_name = ".".join(current_module_path)
        else:
            # Should be disallowed by the AST
            if node.module is None:
                self._show_error_if_checking(
                    node,
                    "Attempted absolute import without module name",
                    error_code=ErrorCode.invalid_import,
                )
                return AnyValue(AnySource.error)
            module_name = node.module
        return self._get_module(module_name, node)

    def _maybe_record_usages_from_import(self, node: ast.ImportFrom) -> None:
        if self.unused_finder is None or self.module is None:
            return
        if self._is_unimportable_module(node):
            return
        if node.level == 0:
            module_name = node.module
        else:
            if self.filename.endswith("/__init__.py"):
                this_module_name = self.module.__name__ + ".__init__"
            else:
                this_module_name = self.module.__name__
            parent_module_name = this_module_name.rsplit(".", maxsplit=node.level)[0]
            if node.module is not None:
                module_name = parent_module_name + "." + node.module
            else:
                module_name = parent_module_name
        if module_name is None:
            return
        module = sys.modules.get(module_name)
        if module is None:
            try:
                module = __import__(module_name)
            except Exception:
                return
        for alias in node.names:
            if alias.name == "*":
                self.unused_finder.record_import_star(module, self.module)
            else:
                self.unused_finder.record(module, alias.name, self.module.__name__)

    def _is_unimportable_module(self, node: ast.Import | ast.ImportFrom) -> bool:
        unimportable = self.options.get_value_for(UnimportableModules)
        if isinstance(node, ast.ImportFrom):
            # the split is needed for cases like "from foo.bar import baz" if foo is unimportable
            return node.module is not None and node.module.split(".")[0] in unimportable
        else:
            # need the split if the code is "import foo.bar as bar" if foo is unimportable
            return any(name.name.split(".")[0] in unimportable for name in node.names)

    # Comprehensions

    def visit_DictComp(self, node: ast.DictComp) -> Value:
        return self._visit_sequence_comp(node, dict)

    def visit_ListComp(self, node: ast.ListComp) -> Value:
        return self._visit_sequence_comp(node, list)

    def visit_SetComp(self, node: ast.SetComp) -> Value:
        return self._visit_sequence_comp(node, set)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> Value:
        return self._visit_sequence_comp(node, types.GeneratorType)

    def visit_comprehension(
        self,
        node: ast.comprehension,
        iterable_type: Value | Sequence[Value] | None = None,
        *,
        stack: contextlib.ExitStack | None = None,
    ) -> None:
        if iterable_type is None:
            iterable_type, _ = self._member_value_of_iterator(
                node.iter, bool(node.is_async)
            )
        if isinstance(iterable_type, Value):
            target, present = unannotate_value(iterable_type, AlwaysPresentExtension)
            entered = True if present else None
        else:
            entered = bool(iterable_type)
            target = unite_and_simplify(
                *iterable_type,
                limit=self.options.get_value_for(UnionSimplificationLimit),
            )
        # Each iterator and filter can skip all remaining clauses and the
        # element. Only the outer binding scope survives the comprehension.
        binding = self._containing_function_scope()
        if stack is not None and binding is not None:
            if entered is False:
                stack.enter_context(self._discard_writes())
            elif entered is None:
                stack.enter_context(
                    binding.short_circuit_scope(NULL_CONSTRAINT, node, self.state)
                )
        with override(self, "in_comprehension_body", True):
            with override(self, "being_assigned", target):
                self.visit(node.target)
            for cond in node.ifs:
                value, constraint = self.constraint_from_condition(cond)
                self.add_constraint(cond, constraint)
                if stack is not None:
                    truth = _extract_definite_value(value)
                    if truth is None:
                        truth = self._branch_truth(value)
                    if truth is False or value is NO_RETURN_VALUE:
                        stack.enter_context(self._discard_writes())
                    elif truth is None and binding is not None:
                        stack.enter_context(
                            binding.short_circuit_scope(
                                NULL_CONSTRAINT, cond, self.state
                            )
                        )

    def _visit_sequence_comp(
        self,
        node: ast.ListComp | ast.SetComp | ast.GeneratorExp | ast.DictComp,
        typ: type,
    ) -> Value:
        # the iteree of the first generator is executed in the enclosing scope
        is_async = bool(node.generators[0].is_async)
        iterable_type, _ = self._member_value_of_iterator(
            node.generators[0].iter, is_async
        )
        if self.state == VisitorState.collect_names:
            # Visit it once to get usage nodes for usage of nested variables. This enables
            # us to inherit constraints on nested variables.
            # Strictly speaking this is unsafe to do for generator expressions, which may
            # be evaluated at a different place in the function than where they are defined,
            # but that is unlikely to be an issue in practice.
            with (
                self.scopes.add_scope(ScopeType.function_scope, scope_node=node),
                override(self, "_name_node_to_statement", {}),
            ):
                return self._visit_comprehension_inner(node, typ, iterable_type)

        with (
            self.scopes.add_scope(ScopeType.function_scope, scope_node=node),
            override(self, "_name_node_to_statement", {}),
        ):
            scope = self.scopes.current_scope()
            assert isinstance(scope, FunctionScope)
            for state in (VisitorState.collect_names, VisitorState.check_names):
                with override(self, "state", state):
                    ret = self._visit_comprehension_inner(node, typ, iterable_type)
            stmt = self.node_context.nearest_enclosing(ast.stmt)
            assert isinstance(stmt, ast.stmt)
            self._check_function_unused_vars(scope, enclosing_statement=stmt)
        return ret

    def _visit_comprehension_inner(
        self,
        node: ast.ListComp | ast.SetComp | ast.GeneratorExp | ast.DictComp,
        typ: type,
        iterable_type: Value | Sequence[Value],
    ) -> Value:
        if not isinstance(iterable_type, Value):
            # If it is a simple comprehension (only one generator, no ifs) and we know
            # the exact iterated values, we try to infer an IncompleteValue instead.
            if (
                len(node.generators) == 1
                and not node.generators[0].ifs
                and 0
                < len(iterable_type)
                <= self.options.get_value_for(ComprehensionLengthInferenceLimit)
            ):
                generator = node.generators[0]
                if isinstance(node, ast.DictComp):
                    items = []
                    self.node_context.contexts.append(generator)
                    try:
                        for val in iterable_type:
                            self.visit_comprehension(generator, iterable_type=val)
                            with override(self, "in_comprehension_body", True):
                                # PEP 572 mandates that the key be evaluated first.
                                key = self.visit(node.key)
                                if node.value is None:
                                    pairs = self._unpack_mapping(node.key, key)
                                    if pairs is None:
                                        return TypedValue(dict)
                                    items.extend(pairs)
                                else:
                                    items.append(KVPair(key, self.visit(node.value)))
                    finally:
                        self.node_context.contexts.pop()
                    return DictIncompleteValue(typ, items)
                elif isinstance(node, (ast.ListComp, ast.SetComp)):
                    elts = []
                    self.node_context.contexts.append(generator)
                    try:
                        for val in iterable_type:
                            self.visit_comprehension(generator, iterable_type=val)
                            with override(self, "in_comprehension_body", True):
                                elts.extend(
                                    self._sequence_members(
                                        self.visit(node.elt), typ, node.elt
                                    )
                                )
                    finally:
                        self.node_context.contexts.pop()
                    return SequenceValue(typ, elts)

        if isinstance(node, ast.GeneratorExp):
            binding = self._containing_function_scope()
            if binding is not None:
                # The first iterable was already evaluated. Save the body's
                # writes both at a yield and after joining the zero-item path.
                with (
                    binding.subscope() as consumed,
                    override(self, "_skipped_scope", binding),
                ):
                    with contextlib.ExitStack() as stack:
                        result = self._visit_comprehension_clauses(
                            node, typ, iterable_type, stack
                        )
                        yielded = dict(binding.name_to_current_definition_nodes)
                return annotate_value(
                    result, binding.generator_assignments(consumed, yielded)
                )

        with contextlib.ExitStack() as stack:
            return self._visit_comprehension_clauses(node, typ, iterable_type, stack)

    def _visit_comprehension_clauses(
        self,
        node: ast.ListComp | ast.SetComp | ast.GeneratorExp | ast.DictComp,
        typ: type,
        iterable_type: Value | Sequence[Value],
        stack: contextlib.ExitStack,
    ) -> Value:
        # need to visit the generator expression first so that we know of variables
        # created in them
        for i, generator in enumerate(node.generators):
            # for generators after the first one, compute the iterable_type inside
            # the comprehension's scope
            self.node_context.contexts.append(generator)
            try:
                self.visit_comprehension(
                    generator,
                    iterable_type=iterable_type if i == 0 else None,
                    stack=stack,
                )
            finally:
                self.node_context.contexts.pop()

        if isinstance(node, ast.DictComp):
            with override(self, "in_comprehension_body", True):
                key_value = self.visit(node.key)
                if node.value is None:
                    pairs = self._unpack_mapping(node.key, key_value)
                    if pairs is None:
                        return TypedValue(dict)
                    return DictIncompleteValue(
                        dict, [replace(pair, is_required=False) for pair in pairs]
                    )
                value_value = self.visit(node.value)

                hashability = check_hashability(key_value, self)
                if isinstance(hashability, CanAssignError):
                    self._show_error_if_checking(
                        node.key,
                        "Dictionary key is not hashable",
                        ErrorCode.unhashable_key,
                        detail=str(hashability),
                    )
                    key_value = AnyValue(AnySource.error)
            return DictIncompleteValue(
                dict, [KVPair(key_value, value_value, is_many=True)]
            )

        with override(self, "in_comprehension_body", True):
            members = self._sequence_members(self.visit(node.elt), typ, node.elt)
            initializer = unite_values(*(value for _, value in members))

        if typ is types.GeneratorType:
            return GenericValue(typ, [initializer, KnownValue(None), KnownValue(None)])
        # Returning a SequenceValue here instead of a GenericValue allows
        # later code to modify this container.
        return SequenceValue(typ, [(True, initializer)])

    # Literals and displays

    def _is_literal_string_compatible(self, val: Value) -> bool:
        return is_subtype(TypedValue(str, literal_only=True), val, self)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> Value:
        elements = self._generic_visit_list(node.values)
        if all(self._is_literal_string_compatible(elt) for elt in elements):
            fallback = TypedValue(str, literal_only=True)
        else:
            fallback = TypedValue(str)
        limit = self.options.get_value_for(UnionSimplificationLimit)
        possible_values: list[list[str]] = [[]]
        for elt in elements:
            subvals = list(flatten_values(elt))
            # Bail out if the list of possible values gets too long.
            if len(possible_values) * len(subvals) > limit:
                return TypedValue(str)
            to_add = []
            for subval in subvals:
                if not isinstance(subval, KnownValue):
                    return fallback
                if not isinstance(subval.val, str):
                    return fallback
                to_add.append(subval.val)
            possible_values = [
                lst + [new_elt] for lst in possible_values for new_elt in to_add
            ]
        return unite_values(*[KnownValue("".join(lst)) for lst in possible_values])

    if sys.version_info >= (3, 14):

        def visit_TemplateStr(self, node: ast.TemplateStr) -> Value:
            self._generic_visit_list(node.values)
            return TypedValue(Template)

        def visit_Interpolation(self, node: ast.Interpolation) -> Value:
            self.visit(node.value)
            if node.format_spec is not None:
                self.visit(node.format_spec)
            return TypedValue(Interpolation)

    def visit_FormattedValue(self, node: ast.FormattedValue) -> Value:
        val = self.visit(node.value)
        value_is_literal_string = self._is_literal_string_compatible(val)
        format_spec_val = (
            self.visit(node.format_spec) if node.format_spec else KnownValue("")
        )
        format_spec_is_literal_string = (
            self._is_literal_string_compatible(format_spec_val)
            if node.format_spec
            else True
        )
        if isinstance(format_spec_val, KnownValue) and isinstance(
            format_spec_val.val, str
        ):
            format_spec = format_spec_val.val
            possible_vals = []
            for subval in flatten_values(val):
                possible_vals.append(
                    self._visit_single_formatted_value(subval, node, format_spec)
                )
            result = unite_and_simplify(
                *possible_vals,
                limit=self.options.get_value_for(UnionSimplificationLimit),
            )
        else:
            # TODO: statically check whether the format specifier is valid.
            result = TypedValue(str)

        if not (value_is_literal_string and format_spec_is_literal_string):
            return TypedValue(str)

        if all(
            isinstance(subval, KnownValue) and isinstance(subval.val, str)
            for subval in flatten_values(result)
        ):
            return result
        return TypedValue(str, literal_only=True)

    def _visit_single_formatted_value(
        self, val: Value, node: ast.FormattedValue, format_spec: str
    ) -> Value:
        if not isinstance(val, KnownValue):
            return TypedValue(str)
        output = val.val
        if node.conversion != -1:
            unsupported_conversion = False
            try:
                if node.conversion == ord("a"):
                    output = ascii(output)
                elif node.conversion == ord("s"):
                    output = str(output)
                elif node.conversion == ord("r"):
                    output = repr(output)
                else:
                    unsupported_conversion = True
            except Exception:
                # str/repr/ascii failed
                return TypedValue(str)
            if unsupported_conversion:
                raise NotImplementedError(
                    f"Unsupported conversion specifier {node.conversion}"
                )
        try:
            output = format(output, format_spec)
        except Exception:
            # format failed
            return TypedValue(str)
        return KnownValue(output)

    def visit_Constant(self, node: ast.Constant) -> Value:
        if isinstance(node.value, str):
            self._maybe_show_missing_f_error(node, node.value)
        return KnownValue(node.value)

    def _maybe_show_missing_f_error(self, node: ast.AST, s: str | bytes) -> None:
        """Show an error if this string was probably meant to be an f-string."""
        if isinstance(s, bytes):
            return
        if "{" not in s:
            return
        f_str = "f" + repr(s)
        try:
            f_str_ast = ast.parse(f_str)
        except SyntaxError:
            return
        names = {
            subnode.id
            for subnode in ast.walk(f_str_ast)
            if isinstance(subnode, ast.Name)
        }
        # TODO:
        # - use nearest_enclosing() to find the Call node
        # - don't suggest this if there's (a lot of?) stuff after :
        # - some false positives with SQL queries
        # - if there are implicitly concatenated strings, the errors are correct, but
        #   we point to the wrong line and give wrong suggested fixes because the AST is weird
        if names and all(self._name_exists(name) for name in names):
            parent = self.node_context.nth_parent(2)
            if parent is not None:
                # the string is immediately .format()ed, probably doesn't need to be an f-string
                if isinstance(parent, ast.Attribute) and parent.attr == "format":
                    return
                # probably a docstring
                elif isinstance(parent, ast.Expr):
                    return
                # Probably a function that does template-like interpolation itself. In practice
                # this covers our translation API (translate("hello {user}", user=...)).
                elif isinstance(parent, ast.Call):
                    keywords = {kw.arg for kw in parent.keywords if kw.arg is not None}
                    if names <= keywords:
                        return
            stmt = f_str_ast.body[0]
            assert isinstance(stmt, ast.Expr), f"unexpected ast {ast.dump(f_str_ast)}"
            self._show_error_if_checking(
                node,
                error_code=ErrorCode.missing_f,
                replacement=self.replace_node(node, stmt.value),
            )

    def _name_exists(self, name: str) -> bool:
        try:
            val = self.scopes.get(
                name, None, VisitorState.check_names, can_assign_ctx=self
            )
        except KeyError:
            return False
        else:
            return val is not UNINITIALIZED_VALUE

    def _unpack_mapping(self, node: ast.expr, value: Value) -> Sequence[KVPair] | None:
        pairs = kv_pairs_from_mapping(value, self)
        if isinstance(pairs, CanAssignError):
            self._show_error_if_checking(
                node,
                f"{value} is not a mapping",
                ErrorCode.unsupported_operation,
                detail=str(pairs),
            )
            return None
        return pairs

    def visit_Dict(self, node: ast.Dict) -> Value:
        ret = {}
        all_pairs: list[KVPair] = []
        has_non_literal = False
        for key_node, value_node in zip(node.keys, node.values):
            value_val = self.visit(value_node)
            # ** unpacking
            if key_node is None:
                has_non_literal = True
                new_pairs = self._unpack_mapping(value_node, value_val)
                if new_pairs is None:
                    return TypedValue(dict)
                all_pairs += new_pairs
                continue
            key_val = self.visit(key_node)

            hashability = check_hashability(key_val, self)
            if isinstance(hashability, CanAssignError):
                self._show_error_if_checking(
                    key_node,
                    "Dictionary key is not hashable",
                    ErrorCode.unhashable_key,
                    detail=str(hashability),
                )

            all_pairs.append(KVPair(key_val, value_val))
            if not isinstance(key_val, KnownValue) or not isinstance(
                value_val, KnownValue
            ):
                has_non_literal = True
            value = value_val.val if isinstance(value_val, KnownValue) else None

            if not isinstance(key_val, KnownValue):
                continue

            key = key_val.val

            try:
                already_exists = key in ret
            except TypeError:
                continue

            if already_exists:
                self._show_error_if_checking(
                    key_node,
                    f"Duplicate dictionary key {key!r}",
                    ErrorCode.duplicate_dict_key,
                )
            ret[key] = value

        if has_non_literal:
            return DictIncompleteValue(dict, all_pairs)
        else:
            return KnownValue(ret)

    def visit_Set(self, node: ast.Set) -> Value:
        return self._visit_display_read(node, set)

    def visit_List(self, node: ast.List) -> Value | None:
        return self._visit_display(node, list)

    def visit_Tuple(self, node: ast.Tuple) -> Value | None:
        return self._visit_display(node, tuple)

    def _visit_display(self, node: ast.List | ast.Tuple, typ: type) -> Value | None:
        if self._is_write_ctx(node.ctx):
            target_length = 0
            post_starred_length = None
            for target in node.elts:
                if isinstance(target, ast.Starred):
                    if post_starred_length is not None:
                        # This is a SyntaxError at runtime so it should never happen
                        self.show_error(
                            node,
                            "Two starred expressions in assignment",
                            error_code=ErrorCode.unexpected_node,
                        )
                        with override(
                            self, "being_assigned", AnyValue(AnySource.error)
                        ):
                            return self.generic_visit(node)
                    else:
                        post_starred_length = 0
                elif post_starred_length is not None:
                    post_starred_length += 1
                else:
                    target_length += 1

            assert (
                self.being_assigned is not None
            ), "annotated assignment can only have a single target"
            being_assigned = unpack_values(
                self.being_assigned, self, target_length, post_starred_length
            )
            if isinstance(being_assigned, CanAssignError):
                self.show_error(
                    node,
                    f"Cannot unpack {self.being_assigned}",
                    ErrorCode.bad_unpack,
                    detail=str(being_assigned),
                )
                with override(self, "being_assigned", AnyValue(AnySource.error)):
                    return self.generic_visit(node)

            for target, value in zip(node.elts, being_assigned):
                with override(self, "being_assigned", value):
                    self.visit(target)
            return None
        else:
            return self._visit_display_read(node, typ)

    def _visit_display_read(
        self, node: ast.Set | ast.List | ast.Tuple, typ: type
    ) -> Value:
        with self.active_type_params.consume_subscript_arg_polarities(
            len(node.elts)
        ) as subscript_arg_polarities:
            if subscript_arg_polarities is not None:
                elts = []
                for elt, (polarity, is_callable_arg_list) in zip(
                    node.elts, subscript_arg_polarities
                ):
                    if is_callable_arg_list and isinstance(elt, (ast.List, ast.Tuple)):
                        with self.active_type_params.push_subscript_arg_polarities(
                            [(-1, False)] * len(elt.elts)
                        ):
                            val = self.visit(elt)
                    else:
                        with self.active_type_params.compose_variance(polarity):
                            val = self.visit(elt)
                    if typ is tuple:
                        self.check_for_missing_generic_params(elt, val)
                    elts.append(val)
            elif self.in_annotation and typ is tuple:
                elts = []
                for elt in node.elts:
                    val = self.visit(elt)
                    self.check_for_missing_generic_params(elt, val)
                    elts.append(val)
            else:
                elts = [self.visit(elt) for elt in node.elts]
        return self._maybe_make_sequence(typ, elts, node, elt_nodes=node.elts)

    def _maybe_make_sequence(
        self,
        typ: type,
        elts: Sequence[Value],
        node: ast.AST,
        elt_nodes: Sequence[ast.AST] | None = None,
    ) -> Value:
        values = []
        for i, elt in enumerate(elts):
            elt_node = elt_nodes[i] if elt_nodes else node
            values.extend(self._sequence_members(elt, typ, elt_node))
        result = SequenceValue.make_or_known(typ, values)
        if typ is tuple and isinstance(result, SequenceValue):
            return result.with_exact(True)
        return result

    def _sequence_members(
        self, elt: Value, typ: type, node: ast.AST
    ) -> list[tuple[bool, Value]]:
        members: list[tuple[bool, Value]]
        if (
            isinstance(elt, PartialValue)
            and elt.operation is PartialValueOperation.UNPACK
        ):
            vals = concrete_values_from_iterable(elt.root, self)
            if isinstance(vals, CanAssignError):
                self._show_error_if_checking(
                    elt.node,
                    f"{elt.root} is not iterable",
                    ErrorCode.unsupported_operation,
                    detail=str(vals),
                )
                members = [(True, AnyValue(AnySource.error))]
            elif isinstance(vals, Value):
                members = [(True, vals)]
            else:
                members = [(False, val) for val in vals]
        else:
            members = [(False, elt)]
        if typ is set:
            checked: list[tuple[bool, Value]] = []
            for is_many, val in members:
                hashability = check_hashability(val, self)
                if isinstance(hashability, CanAssignError):
                    self._show_error_if_checking(
                        node,
                        "Set element is not hashable",
                        ErrorCode.unhashable_key,
                        detail=str(hashability),
                    )
                    val = AnyValue(AnySource.error)
                checked.append((is_many, val))
            return checked
        return members

    # Operations

    def _collecting_loop(self) -> bool:
        # The first pass hasn't seen assignments that may change a variable
        # on later iterations. Keep both paths for variable-dependent tests.
        scope = self.scopes.current_scope()
        return (
            self._is_collecting()
            and isinstance(scope, FunctionScope)
            and bool(scope.current_loop_scopes)
        )

    def _branch_truth(self, value: Value) -> bool | None:
        truth = _extract_unreachable_condition_value(value)
        if (
            truth is not None
            and self._collecting_loop()
            and extract_constraints(value) is not NULL_CONSTRAINT
        ):
            return None
        return truth

    def _branch_scopes(self) -> tuple[Scope, ...]:
        # Walruses in comprehensions bind outside the comprehension. Both
        # scopes must follow the same branches, even for nested comprehensions.
        current = self.scopes.current_scope()
        binding = self._containing_function_scope()
        if binding is not None and binding is not current:
            return current, binding
        return (current,)

    def _enter_short_circuit(
        self,
        stack: contextlib.ExitStack,
        condition: ast.AST,
        continuation: AbstractConstraint,
    ) -> None:
        for scope in self._branch_scopes():
            if isinstance(scope, FunctionScope):
                stack.enter_context(
                    scope.short_circuit_scope(continuation, condition, self.state)
                )
            continuation = NULL_CONSTRAINT

    @contextlib.contextmanager
    def _discard_writes(self) -> Generator[None]:
        scopes = self._branch_scopes()
        with (
            contextlib.ExitStack() as stack,
            override(self, "_skipped_scope", scopes[-1]),
        ):
            for scope in scopes:
                stack.enter_context(scope.subscope())
            yield

    def _visit_coalesce(self, node: ast.BoolOp) -> Value:
        values = []
        skipped = False
        with contextlib.ExitStack() as stack:
            for i, operand in enumerate(node.values):
                item = self.composite_from_node(operand)
                if i == len(node.values) - 1:
                    if not skipped:
                        values.append(item.value)
                    break

                # Only None continues to the next operand. The selected
                # value need not support a truth test.
                is_none = Constraint(
                    item.varname, ConstraintType.intersect_with, True, KnownNone
                )
                if skipped:
                    self.add_constraint(operand, is_none)
                    continue

                may_change = item.varname is not None and self._collecting_loop()
                if (
                    not may_change
                    and constrain_value(item.value, is_none, ctx=self)
                    is NO_RETURN_VALUE
                ):
                    values.append(item.value)
                    skipped = True
                    stack.enter_context(self._discard_writes())
                    self.add_constraint(operand, is_none)
                    self._show_error_if_checking(
                        node.values[i + 1], error_code=ErrorCode.unreachable
                    )
                    continue

                selected = constrain_value(item.value, is_none.invert(), ctx=self)
                if not may_change and selected is NO_RETURN_VALUE:
                    self.add_constraint(operand, is_none)
                else:
                    values.append(selected)
                    self._enter_short_circuit(stack, operand, is_none)
        return unite_values(*values, ctx=self)

    def visit_BoolOp(self, node: ast.BoolOp) -> Value:
        if _AST_COALESCE is not None and isinstance(node.op, _AST_COALESCE):
            return self._visit_coalesce(node)

        is_and = isinstance(node.op, ast.And)
        out_constraints = []
        values = []
        definite_value = None
        all_operands_definite = True
        # Each uncertain operand forks off one exit. Unwind these scopes
        # from right to left so each join sees the effects of its entire RHS.
        with contextlib.ExitStack() as stack:
            for i, condition in enumerate(node.values):
                is_last = i == len(node.values) - 1
                value, constraint = self.constraint_from_condition(
                    condition, check_boolability=not is_last
                )
                out_constraints.append(constraint)
                definite = _extract_definite_value(value)
                if definite is None:
                    all_operands_definite = False
                elif definite is not is_and:
                    definite_value = definite
                if is_last:
                    values.append(value)
                    break

                # AND continues on truth, OR on falsity.
                continuation = constraint if is_and else constraint.invert()
                truth = definite
                if truth is None:
                    truth = self._branch_truth(value)
                if truth is is_and:
                    self.add_constraint(condition, continuation)
                    continue
                if truth is not None or value is NO_RETURN_VALUE:
                    values.append(value)
                    self._visit_skipped_operands(
                        node.values[i + 1 :],
                        continuation,
                        is_and=is_and,
                        warn=definite is None,
                    )
                    break

                values.append(
                    constrain_value(
                        value,
                        FALSY_CONSTRAINT if is_and else TRUTHY_CONSTRAINT,
                        ctx=self,
                    )
                )
                self._enter_short_circuit(stack, condition, continuation)

        out = unite_values(*values)
        if definite_value is None and all_operands_definite:
            definite_value = is_and
        if definite_value is not None:
            out = annotate_value(out, [DefiniteValueExtension(definite_value)])
        if is_and:
            constraint = AndConstraint.make(out_constraints)
            return annotate_with_constraint(out, constraint)
        else:
            # For OR conditions, no need to add a constraint here; we'll
            # return a Union and extract_constraints() will combine them.
            return out

    def _visit_skipped_operands(
        self,
        operands: Sequence[ast.expr],
        continuation: AbstractConstraint,
        *,
        is_and: bool,
        warn: bool,
    ) -> None:
        # Still visit for lexical bindings, generator detection and diagnostics.
        # Static guards (e.g. sys.version_info) suppress errors in their tails.
        if warn:
            self._show_error_if_checking(operands[0], error_code=ErrorCode.unreachable)
        with (
            self._discard_writes(),
            contextlib.nullcontext() if warn else self.catch_errors(),
        ):
            for operand in operands:
                self.add_constraint(operand, continuation)
                _, constraint = self.constraint_from_condition(
                    operand, check_boolability=operand is not operands[-1]
                )
                continuation = constraint if is_and else constraint.invert()

    def _composite_from_possible_constraint(self, node: ast.AST) -> Composite:
        if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
            composite = self.composite_from_node(node)
            if composite.varname is None:
                return composite
            constraint = Constraint(
                composite.varname, ConstraintType.is_truthy, True, None
            )
            existing = extract_constraints(composite.value)
            new_value, _ = unannotate_value(composite.value, ConstraintExtension)
            return Composite(
                annotate_with_constraint(
                    new_value, EquivalentConstraint.make([constraint, existing])
                ),
                composite.varname,
                composite.node,
            )
        return Composite(self.visit(node), None, node)

    def visit_Compare(self, node: ast.Compare) -> Value:
        lhs_node = node.left
        lhs = self._composite_from_possible_constraint(lhs_node)
        results = []
        constraints = []
        skipped = False
        with contextlib.ExitStack() as stack:
            for i, (op, rhs_node) in enumerate(zip(node.ops, node.comparators)):
                # Evaluate the middle operand once, before deciding whether
                # to continue to the next comparison.
                rhs = self._composite_from_possible_constraint(rhs_node)
                result = self._visit_single_compare(
                    lhs_node, lhs, op, rhs_node, rhs, node
                )
                constraint = extract_constraints(result)
                previous = lhs
                lhs_node, lhs = rhs_node, rhs
                if skipped:
                    self.add_constraint(rhs_node, constraint)
                    continue
                constraints.append(constraint)
                result, _ = unannotate_value(result, ConstraintExtension)
                if i == len(node.ops) - 1:
                    results.append(result)
                    break
                definite = _extract_definite_value(result)
                truth = definite
                if truth is None:
                    truth = _extract_unreachable_condition_value(result)
                if truth is None and result is not NO_RETURN_VALUE:
                    known = self._evaluate_chained_comparison(
                        previous.value, op, rhs.value
                    )
                    if known is not None:
                        result = known
                        truth = _extract_unreachable_condition_value(result)
                if truth is True:
                    self.add_constraint(rhs_node, constraint)
                elif truth is False or result is NO_RETURN_VALUE:
                    results.append(result)
                    skipped = True
                    stack.enter_context(self._discard_writes())
                    self.add_constraint(rhs_node, constraint)
                    if definite is not None:
                        stack.enter_context(self.catch_errors())
                    else:
                        self._show_error_if_checking(
                            node.comparators[i + 1], error_code=ErrorCode.unreachable
                        )
                else:
                    results.append(constrain_value(result, FALSY_CONSTRAINT, ctx=self))
                    self._enter_short_circuit(stack, rhs_node, constraint)
        return annotate_with_constraint(
            unite_values(*results), AndConstraint.make(constraints)
        )

    def _evaluate_chained_comparison(
        self, lhs: Value, op: ast.cmpop, rhs: Value
    ) -> KnownValue | None:
        lhs = unannotate(lhs)
        rhs = unannotate(rhs)
        if not isinstance(lhs, KnownValue) or not isinstance(rhs, KnownValue):
            return None
        if isinstance(op, (ast.Is, ast.IsNot)):
            # Identity of inferred literals can depend on interning.
            if lhs.val is not None and rhs.val is not None:
                return None
        else:
            _, method, _, reflected = BINARY_OPERATION_TO_DESCRIPTION_AND_METHOD[
                type(op)
            ]
            disabled = self.options.get_value_for(DisallowCallsToDunders)
            if method in disabled or (reflected is not None and reflected in disabled):
                return None
            if isinstance(op, (ast.In, ast.NotIn)) and not safe_hasattr(
                type(rhs.val), method
            ):
                # Don't consume an iterator via the membership fallback.
                return None
        # Use the operator so Python handles reflected methods and
        # NotImplemented, and preserve non-boolean comparison results.
        compare, _, _ = COMPARATOR_TO_OPERATOR[type(op)]
        try:
            return KnownValue(compare(lhs.val, rhs.val))
        except Exception:
            return None

    def check_for_unsafe_comparison(
        self, op: ast.cmpop, lhs: Value, rhs: Value, parent_node: ast.AST
    ) -> None:
        if lhs == KnownNone or rhs == KnownNone:
            return
        if isinstance(op, (ast.Eq, ast.NotEq)):
            mode = OverlapMode.EQ
        elif isinstance(op, (ast.Is, ast.IsNot)):
            mode = OverlapMode.IS
        else:
            return
        if self._is_enum_value_for_unsafe_comparison(
            lhs
        ) and self._is_enum_value_for_unsafe_comparison(rhs):
            return
        if KnownNone.is_assignable(lhs, self) or KnownNone.is_assignable(rhs, self):
            return
        error = lhs.can_overlap(rhs, self, mode)
        if error is None:
            return
        lhs_shown = lhs
        rhs_shown = rhs
        for ignored_extension in (
            RuntimeEnvironmentExtension,
            ConstraintExtension,
            DefiniteValueExtension,
        ):
            lhs_shown, _ = unannotate_value(lhs_shown, ignored_extension)
            rhs_shown, _ = unannotate_value(rhs_shown, ignored_extension)
        self._show_error_if_checking(
            msg=f"Comparison between objects that do not overlap: {lhs_shown} and {rhs_shown}",
            error_code=ErrorCode.unsafe_comparison,
            detail=str(error),
            node=parent_node,
        )

    def _is_enum_value_for_unsafe_comparison(self, value: Value) -> bool:
        value = replace_fallback(value)
        if isinstance(value, AnnotatedValue):
            return self._is_enum_value_for_unsafe_comparison(value.value)
        if isinstance(value, MultiValuedValue):
            return all(
                self._is_enum_value_for_unsafe_comparison(subval)
                for subval in value.vals
            )
        if isinstance(value, SyntheticClassObjectValue):
            return self._is_enum_value_for_unsafe_comparison(value.class_type)
        if isinstance(value, KnownValue):
            return safe_isinstance(value.val, enum.Enum)
        if isinstance(value, TypedValue):
            if isinstance(value.typ, type):
                return safe_issubclass(value.typ, enum.Enum)
            elif isinstance(value.typ, ClassOwner):
                return self._is_enum_class_key(value.typ)
            else:
                assert_never(value.typ)
        if isinstance(value, SubclassValue):
            return self._is_enum_value_for_unsafe_comparison(value.typ)
        return False

    def _contains_newtype_value_for_unsafe_comparison(self, value: Value) -> bool:
        return any(isinstance(subval, NewTypeValue) for subval in value.walk_values())

    def _visit_single_compare(
        self,
        lhs_node: ast.expr,
        lhs_composite: Composite,
        op: ast.cmpop,
        rhs_node: ast.expr,
        rhs_composite: Composite,
        parent_node: ast.AST,
    ) -> Value:
        lhs = lhs_composite.value
        rhs = rhs_composite.value
        self._check_dataclass_order_comparison(op, lhs, rhs, parent_node)

        lhs_for_unsafe = lhs
        rhs_for_unsafe = rhs
        lhs_constraint = extract_constraints(lhs)
        rhs_constraint = extract_constraints(rhs)
        rhs = replace_fallback(rhs)
        definite_value = None
        environment = _runtime_environment_from_value(lhs)
        if environment is not None:
            definite_value = _evaluate_runtime_environment_comparison(
                environment, op, rhs
            )
        lhs = replace_fallback(lhs)
        type_constraint = None
        if isinstance(op, (ast.Is, ast.IsNot)):
            for source, target in ((lhs_constraint, rhs), (rhs_constraint, lhs)):
                if not isinstance(source, TypeOfConstraint):
                    continue
                if isinstance(target, KnownValue) and isinstance(target.val, type):
                    key = target.val
                elif isinstance(target, SyntheticClassObjectValue):
                    key = target.class_type.typ
                elif (
                    isinstance(target, SubclassValue)
                    and isinstance(target.typ, TypedValue)
                    and target.typ.exact
                ):
                    # Runtime identity establishes only the class, not its arguments.
                    key = target.typ.typ
                else:
                    continue
                type_constraint = Constraint(
                    source.varname,
                    ConstraintType.is_exact,
                    isinstance(op, ast.Is),
                    TypedValue(key, exact=True),
                )
                break
        if type_constraint is not None:
            constraint = type_constraint
        elif isinstance(lhs_constraint, PredicateProvider) and isinstance(
            rhs, KnownValue
        ):
            constraint = self._constraint_from_predicate_provider(
                lhs_constraint, rhs.val, op
            )
        elif isinstance(rhs_constraint, PredicateProvider) and isinstance(
            lhs, KnownValue
        ):
            constraint = self._constraint_from_predicate_provider(
                rhs_constraint, lhs.val, op
            )
        elif isinstance(rhs, KnownValue):
            constraint = self._constraint_from_compare_op(
                lhs_node, rhs.val, op, is_right=True
            )
        elif isinstance(lhs, KnownValue):
            constraint = self._constraint_from_compare_op(
                rhs_node, lhs.val, op, is_right=False
            )
        elif isinstance(op, ast.Is):
            constraint = self._constraint_from_identity_compare(
                lhs_composite.varname, rhs_composite.varname, rhs_node
            )
        else:
            constraint = NULL_CONSTRAINT
        if isinstance(op, (ast.Is, ast.IsNot)):
            # is and is not always return a boolean and don't forward to a dunder.
            val = TypedValue(bool)
        elif isinstance(op, (ast.In, ast.NotIn)):
            self._visit_binop_internal(
                rhs_node,
                Composite(rhs),
                op,
                lhs_node,
                Composite(lhs),
                parent_node,
                allow_call=False,
            )
            # These always return a bool, regardless of what the dunder does.
            val = TypedValue(bool)
        else:
            val = self._visit_binop_internal(
                lhs_node,
                Composite(lhs),
                op,
                rhs_node,
                Composite(rhs),
                parent_node,
                allow_call=False,
            )
            if (
                isinstance(op, (ast.Eq, ast.NotEq))
                and isinstance(lhs_node, ast.Attribute)
                and not isinstance(
                    has_relation(TypedValue(bool), val, Relation.ASSIGNABLE, self),
                    CanAssignError,
                )
            ):
                _, method_name, _, _ = BINARY_OPERATION_TO_DESCRIPTION_AND_METHOD[
                    type(op)
                ]
                explicit_dunder = self.get_attribute(
                    Composite(lhs),
                    method_name,
                    lhs_node,
                    ignore_none=self.options.get_value_for(IgnoreNoneAttributes),
                )
                if explicit_dunder is not UNINITIALIZED_VALUE:
                    with self.catch_errors() as explicit_errors:
                        explicit_result = self.check_call(
                            parent_node,
                            explicit_dunder,
                            [Composite(rhs)],
                            allow_call=False,
                        )
                    if not explicit_errors and isinstance(
                        has_relation(
                            TypedValue(bool), explicit_result, Relation.ASSIGNABLE, self
                        ),
                        CanAssignError,
                    ):
                        val = explicit_result

        if (
            isinstance(op, (ast.Is, ast.IsNot))
            or not isinstance(
                has_relation(TypedValue(bool), val, Relation.ASSIGNABLE, self),
                CanAssignError,
            )
            or (
                isinstance(op, (ast.Eq, ast.NotEq))
                and (
                    self._contains_newtype_value_for_unsafe_comparison(lhs_for_unsafe)
                    or self._contains_newtype_value_for_unsafe_comparison(
                        rhs_for_unsafe
                    )
                )
            )
        ):
            self.check_for_unsafe_comparison(
                op, lhs_for_unsafe, rhs_for_unsafe, parent_node
            )
        if definite_value is not None:
            val = annotate_value(val, [DefiniteValueExtension(definite_value)])
        return annotate_with_constraint(val, constraint)

    def _constraint_from_identity_compare(
        self,
        lhs_varname: VarnameWithOrigin | None,
        rhs_varname: VarnameWithOrigin | None,
        rhs_node: ast.AST,
    ) -> AbstractConstraint:
        if lhs_varname is None or rhs_varname is None:
            return NULL_CONSTRAINT

        def predicate_func(value: Value, positive: bool) -> Value | None:
            if not positive:
                return value
            value = _drop_uninitialized_value(value)
            if value is UNINITIALIZED_VALUE:
                return None
            other_value, _, _ = self.scopes.peek_with_scope(
                rhs_varname.get_varname(), rhs_node, self.state, can_assign_ctx=self
            )
            other_value, _ = unannotate_value(other_value, ConstraintExtension)
            other_value = _drop_uninitialized_value(other_value)
            if other_value is UNINITIALIZED_VALUE:
                return value
            intersected = intersect_values(value, other_value, self)
            if intersected is NO_RETURN_VALUE:
                return None
            return intersected

        return Constraint(lhs_varname, ConstraintType.predicate, True, predicate_func)

    def _constraint_from_compare_op(
        self, constrained_node: ast.AST, other_val: Any, op: ast.AST, *, is_right: bool
    ) -> AbstractConstraint:
        varname = self.composite_from_node(constrained_node).varname
        if varname is None:
            return NULL_CONSTRAINT
        if isinstance(op, (ast.Is, ast.IsNot)):
            predicate = EqualsPredicate(other_val, self, use_is=True)
            positive = isinstance(op, ast.Is)
            return Constraint(varname, ConstraintType.predicate, positive, predicate)
        elif isinstance(op, (ast.Eq, ast.NotEq)):
            predicate = EqualsPredicate(other_val, self)
            positive = isinstance(op, ast.Eq)
            return Constraint(varname, ConstraintType.predicate, positive, predicate)
        elif isinstance(op, (ast.In, ast.NotIn)) and is_right:
            try:
                predicate_vals = list(other_val)
                predicate_types = {type(val) for val in predicate_vals}
                if len(predicate_types) == 1:
                    pattern_type = next(iter(predicate_types))
                else:
                    pattern_type = object
            except Exception:
                return NULL_CONSTRAINT
            predicate = InPredicate(other_val, pattern_type, self)
            positive = isinstance(op, ast.In)
            return Constraint(varname, ConstraintType.predicate, positive, predicate)
        else:
            positive_operator, negative_operator, ext = COMPARATOR_TO_OPERATOR[type(op)]

            def predicate_func(value: Value, positive: bool) -> Value | None:
                op = positive_operator if positive else negative_operator
                if isinstance(value, KnownValue):
                    try:
                        if is_right:
                            result = op(value.val, other_val)
                        else:
                            result = op(other_val, value.val)
                    except Exception:
                        pass
                    else:
                        if not result:
                            return None
                    return value
                if ext is not None and positive:
                    return annotate_value(value, [CustomCheckExtension(ext(other_val))])
                return value

            return Constraint(varname, ConstraintType.predicate, True, predicate_func)

    def _constraint_from_predicate_provider(
        self, pred: PredicateProvider, other_val: Any, op: ast.AST
    ) -> Constraint:
        positive_operator, negative_operator, _ = COMPARATOR_TO_OPERATOR[type(op)]

        def predicate_func(value: Value, positive: bool) -> Value | None:
            predicate_value = pred.provider(value)
            if isinstance(predicate_value, KnownValue):
                operator = positive_operator if positive else negative_operator
                try:
                    result = operator(predicate_value.val, other_val)
                except Exception:
                    pass
                else:
                    if not result:
                        return None
            if pred.value_transformer is not None:
                op_cls = type(op)
                if not positive:
                    if op_cls in AST_TO_REVERSE:
                        op_cls = AST_TO_REVERSE[op_cls]
                    else:
                        return value
                return pred.value_transformer(value, op_cls, other_val, self)
            return value

        return Constraint(pred.varname, ConstraintType.predicate, True, predicate_func)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Value:
        if isinstance(node.op, ast.Not):
            # not doesn't have its own special method
            val, constraint = self.constraint_from_condition(node.operand)
            definite_value = _extract_definite_value(val)
            boolability = get_boolability(val)
            if boolability.is_safely_true():
                val = KnownValue(False)
            elif boolability.is_safely_false():
                val = KnownValue(True)
            else:
                val = TypedValue(bool)
            if definite_value is not None:
                val = annotate_value(val, [DefiniteValueExtension(not definite_value)])
            return annotate_with_constraint(val, constraint.invert())
        else:
            operand = self.composite_from_node(node.operand)
            _, method = UNARY_OPERATION_TO_DESCRIPTION_AND_METHOD[type(node.op)]
            val, _ = self._check_dunder_call(node, operand, method, [], allow_call=True)
            return val

    def visit_BinOp(self, node: ast.BinOp) -> Value:
        left = self.composite_from_node(node.left)
        right = self.composite_from_node(node.right)
        return self._visit_binop_internal(
            node.left, left, node.op, node.right, right, node
        )

    def _visit_binop_internal(
        self,
        left_node: ast.expr,
        left_composite: Composite,
        op: ast.AST,
        right_node: ast.expr,
        right_composite: Composite,
        source_node: ast.AST,
        is_inplace: bool = False,
        allow_call: bool = True,
    ) -> Value:
        left = left_composite.value
        right = right_composite.value
        if self.in_annotation and isinstance(op, ast.BitOr):
            # Accept PEP 604 (int | None) in annotations
            self.check_for_missing_generic_params(left_node, left)
            self.check_for_missing_generic_params(right_node, right)
            if isinstance(left, KnownValue) and isinstance(right, KnownValue):
                return KnownValue(Union[left.val, right.val])  # noqa: UP007
            # In static fallback mode class objects may be synthetic and cannot
            # be OR'd at runtime. Preserve both sides for annotation evaluation.
            return unite_values(left, right)
        if (
            isinstance(op, ast.BitOr)
            and _is_valid_implicit_type_alias_name_value(left)
            and _is_valid_implicit_type_alias_name_value(right)
        ):
            # Preserve type-form expressions in value position (for example
            # assert_type(x, A | B)) instead of relying only on runtime
            # __or__/__ror__ behavior, which can lose class-object information.
            left_runtime = _runtime_union_operand_from_value(left)
            right_runtime = _runtime_union_operand_from_value(right)
            if left_runtime is not None and right_runtime is not None:
                try:
                    runtime_lhs: Any = left_runtime
                    return KnownValue(runtime_lhs | right_runtime)
                except Exception:
                    runtime_value = AnyValue(AnySource.inference)
            else:
                # Symbolic type-form operands such as ``Self`` should keep the
                # partial union shape instead of falling back to runtime
                # ``__or__``/``__ror__`` calls, which can bind them incorrectly.
                runtime_value = AnyValue(AnySource.inference)
            return PartialValue(
                PartialValueOperation.BITOR, left, source_node, (right,), runtime_value
            )

        if (
            isinstance(op, ast.Mod)
            and isinstance(left, KnownValue)
            and isinstance(left.val, (bytes, str))
        ):
            value, replacement_node = format_strings.check_string_format(
                left_node,
                left.val,
                right_node,
                right,
                self._show_error_if_checking,
                self,
            )
            if replacement_node is not None and isinstance(source_node, ast.BinOp):
                replacement = self.replace_node(source_node, replacement_node)
                self._show_error_if_checking(
                    source_node,
                    error_code=ErrorCode.use_fstrings,
                    replacement=replacement,
                )
            return value

        _, method, imethod, _ = BINARY_OPERATION_TO_DESCRIPTION_AND_METHOD[type(op)]
        allow_call = allow_call and method not in self.options.get_value_for(
            DisallowCallsToDunders
        )
        same_tv_constraints = _same_constrained_typevar_constraints(left, right)
        if same_tv_constraints is not None:
            left_typevar = _as_typevar_value(left)
            preserves_typevar = left_typevar is not None
            possibilities = []
            for constraint in same_tv_constraints:
                constrained_left = Composite(
                    constraint, left_composite.varname, left_composite.node
                )
                constrained_right = Composite(
                    constraint, right_composite.varname, right_composite.node
                )
                with self.catch_errors() as primary_errors:
                    result = self._visit_binop_no_mvv(
                        constrained_left, op, constrained_right, source_node, allow_call
                    )
                if primary_errors:
                    with self.catch_errors() as retry_errors:
                        retry_result = self._visit_binop_no_mvv(
                            Composite(constraint),
                            op,
                            Composite(constraint),
                            source_node,
                            allow_call,
                        )
                    if retry_errors:
                        self.show_caught_errors(primary_errors)
                    else:
                        result = retry_result
                possibilities.append(result)
                if preserves_typevar and result != constraint:
                    preserves_typevar = False
            if preserves_typevar and left_typevar is not None:
                return left_typevar
            return unite_values(*possibilities)

        if is_inplace:
            assert imethod is not None, f"no inplace method available for {op}"
            with self.catch_errors() as inplace_errors:
                # Not _check_dunder_call_or_catch because if the call doesn't
                # typecheck it normally returns NotImplemented and we try the
                # non-inplace method next.
                inplace_result, _ = self._check_dunder_call(
                    source_node,
                    left_composite,
                    imethod,
                    [right_composite],
                    allow_call=allow_call,
                )
            if not inplace_errors:
                if isinstance(inplace_result, AnyValue) and not isinstance(
                    left, AnyValue
                ):
                    # ``__iadd__`` and friends can come from synthetic fallback
                    # classes and return imprecise Any. Fall back to normal
                    # binary handling to recover better type/deprecation info.
                    pass
                else:
                    return inplace_result

        possibilities = []
        for subval in flatten_values(left):
            result = self._visit_binop_no_mvv(
                Composite(subval, left_composite.varname, left_composite.node),
                op,
                right_composite,
                source_node,
                allow_call,
            )
            if (
                is_inplace
                and isinstance(result, AnyValue)
                and not isinstance(subval, AnyValue)
            ):
                # ``x += y`` falls back to ``x.__add__(y)`` when ``__iadd__`` is
                # unavailable. Keep the original type when the fallback return is Any.
                result = subval
            possibilities.append(result)
        return unite_values(*possibilities)

    def _visit_binop_no_mvv(
        self,
        left_composite: Composite,
        op: ast.AST,
        right_composite: Composite,
        source_node: ast.AST,
        allow_call: bool = True,
    ) -> Value:
        left = left_composite.value
        right = right_composite.value
        description, method, _, rmethod = BINARY_OPERATION_TO_DESCRIPTION_AND_METHOD[
            type(op)
        ]
        if rmethod is None:
            # "in" falls back to __iter__ and then to __getitem__ if __contains__ is not defined
            if method == "__contains__":
                contains_result_or_errors = self._check_dunder_call_or_catch(
                    source_node,
                    left_composite,
                    method,
                    [right_composite],
                    allow_call=allow_call,
                )
                if isinstance(contains_result_or_errors, Value):
                    return contains_result_or_errors

                iterable_type = is_iterable(left, self)
                if isinstance(iterable_type, Value):
                    can_assign = has_relation(
                        iterable_type, right, Relation.ASSIGNABLE, self
                    )
                    if isinstance(can_assign, CanAssignError):
                        self._show_error_if_checking(
                            source_node,
                            "Unsupported operand for 'in'",
                            ErrorCode.incompatible_argument,
                            detail=str(can_assign),
                        )
                        return TypedValue(bool)
                    else:
                        return TypedValue(bool)

                getitem_result = self._check_dunder_call_or_catch(
                    source_node,
                    left_composite,
                    "__getitem__",
                    [right_composite],
                    allow_call=allow_call,
                )
                if isinstance(getitem_result, Value):
                    return TypedValue(bool)  # Always returns a bool
                self.show_caught_errors(contains_result_or_errors)
                return TypedValue(bool)

            result, _ = self._check_dunder_call(
                source_node,
                left_composite,
                method,
                [right_composite],
                allow_call=allow_call,
            )
            return result

        with self.catch_errors() as left_errors:
            left_result, _ = self._check_dunder_call(
                source_node,
                left_composite,
                method,
                [right_composite],
                allow_call=allow_call,
            )

        # After a successful left call, only an Any operand can change
        # the result. Keep checking user-defined reflected methods for
        # deprecation diagnostics, even when their results are unused.
        if (
            not left_errors
            and isinstance(right, MultiValuedValue)
            and all(
                isinstance(val, KnownValue)
                and any(type(val.val) is typ for typ in (int, str, bytes, bool))
                for val in right.vals
            )
        ):
            return left_result

        with self.catch_errors() as right_errors:
            right_result, _ = self._check_dunder_call(
                source_node,
                right_composite,
                rmethod,
                [left_composite],
                allow_call=allow_call,
            )
        if left_errors:
            if right_errors:
                self.show_error(
                    source_node,
                    f"Unsupported operands for {description}: {left} and {right}",
                    error_code=ErrorCode.unsupported_operation,
                )
                return AnyValue(AnySource.error)
            return right_result
        else:
            if right_errors:
                return left_result
            # The interesting case: neither threw an error. Naively we might
            # want to return the left result, but that fails in a case like
            # this:
            #     df: Any
            #     1 + df
            # because this would return "int" (which is what int.__add__ returns),
            # and "df" might be an object that implements __radd__.
            # Instead, we return Any if right is Any.
            if isinstance(right, AnyValue):
                return AnyValue(AnySource.from_another)
            return left_result

    # Indexing

    def visit_Slice(self, node: ast.Slice) -> Value:
        lower = self.visit(node.lower) if node.lower is not None else None
        upper = self.visit(node.upper) if node.upper is not None else None
        step = self.visit(node.step) if node.step is not None else None

        if all(
            val is None or isinstance(val, KnownValue) for val in (lower, upper, step)
        ):
            return KnownValue(
                slice(
                    lower.val if isinstance(lower, KnownValue) else None,
                    upper.val if isinstance(upper, KnownValue) else None,
                    step.val if isinstance(step, KnownValue) else None,
                )
            )
        else:
            return TypedValue(slice)

    # These two are unused in 3.9 and higher

    # Control flow

    def visit_Await(self, node: ast.Await) -> Value:
        composite = self.composite_from_node(node.value)
        return_value = self.unpack_awaitable(composite, node.value)
        if return_value is NO_RETURN_VALUE:
            self._set_name_in_scope(LEAVES_SCOPE, node, AnyValue(AnySource.marker))
        return return_value

    def unpack_awaitable(self, composite: Composite, node: ast.AST) -> Value:
        tv_map = self.get_tv_map(AwaitableValue, composite.value)
        if isinstance(tv_map, CanAssignError):
            result, _ = self._check_dunder_call(node, composite, "__await__", [])
            return result
        else:
            return tv_map.get_typevar(
                AwaitableParam, AnyValue(AnySource.generic_argument)
            )

    def visit_YieldFrom(self, node: ast.YieldFrom) -> Value:
        self.is_generator = True
        value = self.visit(node.value)
        tv_map = self.get_tv_map(GeneratorValue, value)
        if isinstance(tv_map, CanAssignError):
            can_assign = self.get_tv_map(AwaitableValue, value)
            if not isinstance(can_assign, CanAssignError):
                tv_map = TypeVarMap(
                    typevars={
                        ReturnParam: can_assign.get_typevar(
                            AwaitableParam, AnyValue(AnySource.generic_argument)
                        )
                    }
                )
            else:
                iterable_type = is_iterable(value, self)
                if isinstance(iterable_type, CanAssignError):
                    self._show_error_if_checking(
                        node,
                        f"Cannot use {value} in yield from",
                        error_code=ErrorCode.bad_yield_from,
                        detail=can_assign.display(),
                    )
                    tv_map = TypeVarMap(
                        typevars={ReturnParam: AnyValue(AnySource.error)}
                    )
                else:
                    tv_map = TypeVarMap(typevars={YieldParam: iterable_type})

        if self.current_function_info is not None:
            expected_yield = self.current_function_info.get_generator_yield_type(self)
            yield_type = tv_map.get_typevar(
                YieldParam, AnyValue(AnySource.generic_argument)
            )
            can_assign = has_relation(
                expected_yield, yield_type, Relation.ASSIGNABLE, self
            )
            if isinstance(can_assign, CanAssignError):
                self._show_error_if_checking(
                    node,
                    f"Cannot yield from {value} (expected {expected_yield})",
                    error_code=ErrorCode.incompatible_yield,
                    detail=can_assign.display(),
                )

            expected_send = self.current_function_info.get_generator_send_type(self)
            send_type = tv_map.get_typevar(
                SendParam, AnyValue(AnySource.generic_argument)
            )
            can_assign = has_relation(
                send_type, expected_send, Relation.ASSIGNABLE, self
            )
            if isinstance(can_assign, CanAssignError):
                self._show_error_if_checking(
                    node,
                    f"Cannot send {send_type} to a generator (expected {expected_send})",
                    error_code=ErrorCode.incompatible_yield,
                    detail=can_assign.display(),
                )

        return tv_map.get_typevar(ReturnParam, AnyValue(AnySource.generic_argument))

    def visit_Yield(self, node: ast.Yield) -> Value:
        if self._is_checking():
            if self.in_comprehension_body:
                self._show_error_if_checking(
                    node, error_code=ErrorCode.yield_in_comprehension
                )

            ctx = self.yield_checker.check_yield(node, self.current_statement)
        else:
            ctx = contextlib.nullcontext()
        with ctx:
            if node.value is not None:
                value = self.visit(node.value)
            else:
                value = KnownValue(None)

        if node.value is None and self.async_kind in (
            AsyncFunctionKind.normal,
            AsyncFunctionKind.pure,
        ):
            self._show_error_if_checking(node, error_code=ErrorCode.yield_without_value)
        self.is_generator = True

        # unwrap the results of async yields
        if self.async_kind != AsyncFunctionKind.non_async:
            return self._unwrap_yield_result(node, value)
        if self.current_function_info is None:
            return AnyValue(AnySource.inference)
        yield_type = self.current_function_info.get_generator_yield_type(self)
        can_assign = has_relation(yield_type, value, Relation.ASSIGNABLE, self)
        if isinstance(can_assign, CanAssignError):
            self._show_error_if_checking(
                node,
                f"Cannot assign value of type {value} to yield expression of type {yield_type}",
                error_code=ErrorCode.incompatible_yield,
                detail=can_assign.display(),
            )
        return self.current_function_info.get_generator_send_type(self)

    def _unwrap_yield_result(self, node: ast.AST, value: Value) -> Value:
        assert asynq is not None
        value = replace_fallback(value)
        if isinstance(value, AsyncTaskIncompleteValue):
            return value.value
        elif isinstance(value, TypedValue) and (
            # asynq only supports exactly list and tuple, not subclasses
            # https://github.com/quora/asynq/blob/b07682d8b11e53e4ee5c585020cc9033e239c7eb/asynq/async_task.py#L446
            value.typ
            in {list, tuple}
        ):
            if isinstance(value, SequenceValue) and isinstance(value.typ, type):
                values = [
                    (is_many, self._unwrap_yield_result(node, member))
                    for is_many, member in value.members
                ]
                return SequenceValue.make_or_known(value.typ, values)
            elif isinstance(value, GenericValue):
                initializer = self._unwrap_yield_result(node, value.get_arg(0))
                return GenericValue(value.typ, [initializer])
            else:
                return TypedValue(value.typ)
        elif isinstance(value, TypedValue) and value.typ is dict:
            if isinstance(value, DictIncompleteValue):
                pairs = [
                    KVPair(
                        pair.key,
                        self._unwrap_yield_result(node, pair.value),
                        pair.is_many,
                        pair.is_required,
                    )
                    for pair in value.kv_pairs
                ]
                return DictIncompleteValue(value.typ, pairs)
            elif isinstance(value, GenericValue):
                val = self._unwrap_yield_result(node, value.get_arg(1))
                return GenericValue(value.typ, [value.get_arg(0), val])
            else:
                return TypedValue(dict)
        elif isinstance(value, KnownValue) and isinstance(value.val, asynq.ConstFuture):
            return KnownValue(value.val.value())
        elif isinstance(value, KnownValue) and value.val is None:
            return value  # we're allowed to yield None
        elif isinstance(value, KnownValue) and isinstance(value.val, (list, tuple)):
            values = [
                self._unwrap_yield_result(node, KnownValue(elt)) for elt in value.val
            ]
            return KnownValue(values)
        elif isinstance(value, AnyValue):
            return AnyValue(AnySource.from_another)
        elif isinstance(value, MultiValuedValue):
            return unite_values(
                *[self._unwrap_yield_result(node, val) for val in value.vals]
            )
        elif _is_asynq_future(value):
            return AnyValue(AnySource.inference)
        else:
            self._show_error_if_checking(
                node,
                f"Invalid value yielded: {value}",
                error_code=ErrorCode.bad_async_yield,
            )
            return AnyValue(AnySource.error)

    def visit_Return(self, node: ast.Return) -> None:
        if node.value is None:
            value = KnownNone
        else:
            value = self.visit(node.value)
        self.return_values.append(value)
        if self._is_collecting() and self.scopes.is_nested_function():
            scope = self.scopes.current_scope()
            assert isinstance(scope, FunctionScope)
            if scope is not self._skipped_scope:
                scope.record_return()
        self._set_name_in_scope(LEAVES_SCOPE, node, AnyValue(AnySource.marker))
        if (
            self.expected_return_value is NO_RETURN_VALUE
            and value is not NO_RETURN_VALUE
        ):
            self._show_error_if_checking(
                node, error_code=ErrorCode.no_return_may_return
            )
        elif self.is_generator and self.async_kind == AsyncFunctionKind.non_async:
            if self.current_function_info is not None:
                expected = self.current_function_info.get_generator_return_type(self)
                can_assign = has_relation(expected, value, Relation.ASSIGNABLE, self)
                if isinstance(can_assign, CanAssignError):
                    self._show_error_if_checking(
                        node,
                        f"Incompatible return type: expected {expected}, got {value}",
                        error_code=ErrorCode.incompatible_return_value,
                        detail=can_assign.display(),
                    )
        elif self.expected_return_value is not None:
            can_assign = has_relation(
                self.expected_return_value, value, Relation.ASSIGNABLE, self
            )
            expected_return_values = tuple(self.expected_return_value.walk_values())
            contains_self_typevar = any(
                isinstance(subval, TypeVarValue) and subval.typevar_param.is_self
                for subval in expected_return_values
            )
            # TODO: I think all this is a workaround for not using inferable/noninferable
            # typevars correctly.
            should_retry_with_tv_map = isinstance(can_assign, CanAssignError) and (
                any(
                    isinstance(subval, TypeVarValue)
                    for subval in expected_return_values
                )
                and (
                    not contains_self_typevar
                    or (
                        node.value is not None
                        and (
                            self._is_current_method_receiver_node(node.value)
                            or _value_carries_self_binding(value)
                        )
                    )
                )
            )
            if should_retry_with_tv_map:
                maybe_inferred = self.get_tv_map(self.expected_return_value, value)
                if not isinstance(maybe_inferred, CanAssignError):
                    can_assign = maybe_inferred
            if isinstance(can_assign, CanAssignError):
                self._show_error_if_checking(
                    node,
                    f"Incompatible return type: expected {self.expected_return_value}, got {value}",
                    error_code=ErrorCode.incompatible_return_value,
                    detail=can_assign.display(),
                )
        if (
            self.expected_return_value == KnownNone
            and value != KnownNone
            and value is not NO_RETURN_VALUE
        ):
            self._show_error_if_checking(
                node,
                "Function declared as returning None may not return a value",
                error_code=ErrorCode.incompatible_return_value,
            )

    def visit_Raise(self, node: ast.Raise) -> None:
        # we need to record this in the return value so that functions that always raise
        # NotImplementedError aren't inferred as returning None
        self.return_values.append(None)
        self._set_name_in_scope(LEAVES_SCOPE, node, AnyValue(AnySource.marker))

        raised_expr = node.exc

        if raised_expr is not None:
            raised_value = self.visit(raised_expr)
            can_assign = has_relation(
                ExceptionValue, raised_value, Relation.ASSIGNABLE, self
            )
            if isinstance(can_assign, CanAssignError):
                self._show_error_if_checking(
                    node, error_code=ErrorCode.bad_exception, detail=str(can_assign)
                )

        if node.cause is not None:
            cause_value = self.visit(node.cause)
            can_assign = has_relation(
                ExceptionOrNone, cause_value, Relation.ASSIGNABLE, self
            )
            if isinstance(can_assign, CanAssignError):
                self._show_error_if_checking(
                    node,
                    "Invalid object in raise from",
                    error_code=ErrorCode.bad_exception,
                    detail=str(can_assign),
                )

    def visit_Assert(self, node: ast.Assert) -> None:
        test = self._visit_possible_constraint(node.test)
        constraint = extract_constraints(test)
        if node.msg is not None:
            with self.scopes.subscope():
                self.add_constraint(node, constraint.invert())
                self.visit(node.msg)
        self.add_constraint(node, constraint)
        # code after an assert False is unreachable
        boolability = get_boolability(test)
        if boolability is Boolability.value_always_false:
            self._set_name_in_scope(LEAVES_SCOPE, node, AnyValue(AnySource.marker))
        # We don't check value_always_true here; it's fine to have an assertion
        # that the type checker statically thinks is True.
        self._check_boolability(test, node, disabled={ErrorCode.value_always_true})

    def add_constraint(self, node: object, constraint: AbstractConstraint) -> None:
        if constraint is NULL_CONSTRAINT:
            return  # save some work
        self.scopes.current_scope().add_constraint(constraint, node, self.state)

    def _visit_possible_constraint(self, node: ast.AST) -> Value:
        return self._composite_from_possible_constraint(node).value

    def visit_Break(self, node: ast.Break) -> None:
        self._set_name_in_scope(LEAVES_LOOP, node, AnyValue(AnySource.marker))

    def visit_Continue(self, node: ast.Continue) -> None:
        self._set_name_in_scope(LEAVES_LOOP, node, AnyValue(AnySource.marker))

    def visit_For(self, node: ast.For | ast.AsyncFor) -> None:
        iterated_value, on_yield = self._member_value_of_iterator(
            node.iter, is_async=isinstance(node, ast.AsyncFor)
        )
        if not isinstance(iterated_value, Value) and not iterated_value:
            with self._discard_writes(), self.scopes.loop_scope():
                with override(self, "being_assigned", NO_RETURN_VALUE):
                    self.visit(node.target)
                self._generic_visit_list(node.body)
            self._generic_visit_list(node.orelse)
            return
        if self.options.get_value_for(ForLoopAlwaysEntered):
            always_entered = True
        elif isinstance(iterated_value, Value):
            iterated_value, present = unannotate_value(
                iterated_value, AlwaysPresentExtension
            )
            always_entered = bool(present)
        else:
            always_entered = len(iterated_value) > 0
        if not isinstance(iterated_value, Value):
            iterated_value = unite_and_simplify(
                *iterated_value,
                limit=self.options.get_value_for(UnionSimplificationLimit),
            )
        with self.scopes.subscope() as body_scope:
            with self.scopes.loop_scope():
                self.add_constraint(node, on_yield)
                with override(self, "being_assigned", iterated_value):
                    # assume that node.target is not affected by variable assignments in the body
                    # one could write some contortion like
                    # for (a if a[0] == 1 else b)[0] in range(2):
                    #   b = [1]
                    # but that doesn't seem worth supporting
                    self.visit(node.target)
                self._generic_visit_list(node.body)
        self._handle_loop_else(node.orelse, body_scope, always_entered)

        # in loops, variables may have their first read before their first write
        # see e.g. test_stacked_scopes.TestLoop.test_conditional_in_loop
        # to get all the definition nodes in that case, visit the body twice in the collecting
        # phase
        if self.state == VisitorState.collect_names:
            with self.scopes.subscope():
                self.add_constraint((node, 2), on_yield)
                with override(self, "being_assigned", iterated_value):
                    self.visit(node.target)
                self._generic_visit_list(node.body)

    visit_AsyncFor = visit_For

    def visit_While(self, node: ast.While) -> None:
        # see comments under For for discussion

        # We don't check boolability here because "while True" is legitimate and common.
        test, constraint = self.constraint_from_condition(
            node.test, check_boolability=False
        )
        truth = _extract_unreachable_condition_value(test)
        definite = _extract_definite_value(test)
        if definite is False:
            self._visit_skipped_branch(node.body)
            self._generic_visit_list(node.orelse)
            return
        if truth is False:
            with self._discard_writes(), self.scopes.loop_scope():
                self.add_constraint(node, constraint)
                self._warn_unreachable_nodes(node.body)
                self._generic_visit_list(node.body, unreachable_already_reported=True)
            self.add_constraint(node, constraint.invert())
            self._generic_visit_list(node.orelse)
            return
        always_entered = definite is True or truth is True
        with self.scopes.subscope() as body_scope:
            with self.scopes.loop_scope() as loop_scopes:
                self.add_constraint((node, 1), constraint)
                self._generic_visit_list(node.body)
        if definite is True:
            self.scopes.combine_subscopes([body_scope])
            self._visit_skipped_branch(node.orelse)
        else:
            self._handle_loop_else(
                node.orelse, body_scope, always_entered, dead_else=truth is True
            )

        if self.state == VisitorState.collect_names:
            test, constraint = self.constraint_from_condition(
                node.test, check_boolability=False
            )
            with self.scopes.subscope():
                self.add_constraint((node, 2), constraint)
                self._generic_visit_list(node.body)

        if always_entered and all(LEAVES_LOOP not in scope for scope in loop_scopes):
            # This means the code following the loop is unreachable.
            self._set_name_in_scope(LEAVES_SCOPE, node, AnyValue(AnySource.marker))

    def _handle_loop_else(
        self,
        orelse: list[ast.stmt],
        body_scope: SubScope,
        always_entered: bool,
        *,
        dead_else: bool = False,
    ) -> None:
        if always_entered:
            self.scopes.combine_subscopes([body_scope])
            # Replace body_scope with a dummy scope, because body_scope
            # should always execute and has already been combined in.
            with self.scopes.subscope() as body_scope:
                pass
        if dead_else:
            with self._discard_writes():
                self._warn_unreachable_nodes(orelse)
                self._generic_visit_list(orelse, unreachable_already_reported=True)
            return
        with self.scopes.subscope() as else_scope:
            self._generic_visit_list(orelse)
        self.scopes.combine_subscopes([body_scope, else_scope])

    def _apply_deferred_assignments(
        self, value: Value, *, at_call: bool
    ) -> AbstractConstraint:
        if not isinstance(value, (AnnotatedValue, MultiValuedValue)):
            return NULL_CONSTRAINT
        alternatives = [
            (
                list(member.get_metadata_of_type(DeferredAssignment))
                if isinstance(member, AnnotatedValue)
                else []
            )
            for member in flatten_values(value)
        ]
        if not any(alternatives):
            return NULL_CONSTRAINT
        binding = self._containing_function_scope()
        if binding is None:
            return NULL_CONSTRAINT

        return binding.apply_deferred_assignments(alternatives, at_call=at_call)

    def _member_value_of_iterator(
        self, node: ast.AST, is_async: bool = False
    ) -> tuple[Value | Sequence[Value], AbstractConstraint]:
        """Return the element type or exact elements, and facts true on a yield."""
        composite = self.composite_from_node(node)
        if is_async:
            value = is_async_iterable(composite.value, self)
            if isinstance(value, CanAssignError):
                self._show_error_if_checking(
                    node,
                    f"{composite.value} is not async iterable",
                    ErrorCode.unsupported_operation,
                    detail=str(value),
                )
                return AnyValue(AnySource.error), NULL_CONSTRAINT
            return value, NULL_CONSTRAINT
        iterated = composite.value
        on_yield = self._apply_deferred_assignments(iterated, at_call=False)
        result = concrete_values_from_iterable(iterated, self)
        if isinstance(result, CanAssignError):
            self._show_error_if_checking(
                node,
                f"{iterated} is not iterable",
                ErrorCode.unsupported_operation,
                detail=str(result),
            )
            return AnyValue(AnySource.error), NULL_CONSTRAINT
        return result, on_yield

    def visit_With(self, node: ast.With) -> None:
        if len(node.items) == 1:
            with self.scopes.subscope():
                context = self.visit(node.items[0].context_expr)
            if isinstance(context, AnnotatedValue) and context.has_metadata_of_type(
                AssertErrorExtension
            ):
                self._visit_assert_errors_block(node)
                return

        self.visit_single_cm(node.items, node.body, is_async=False)

    def _visit_assert_errors_block(self, node: ast.With) -> None:
        with self.catch_errors() as caught:
            self._generic_visit_list(node.body)
        if not caught:
            self._show_error_if_checking(
                node,
                "No errors found in assert_error() block",
                error_code=ErrorCode.inference_failure,
            )

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self.visit_single_cm(node.items, node.body, is_async=True)

    def visit_single_cm(
        self,
        items: list[ast.withitem],
        body: Iterable[ast.AST],
        *,
        is_async: bool = False,
    ) -> None:
        if len(items) == 0:
            self._generic_visit_list(body)
            return
        first_item = items[0]
        can_suppress = self.visit_withitem(first_item, is_async)
        if can_suppress:
            with self.scopes.suppressing_subscope():
                self.visit_single_cm(items[1:], body, is_async=is_async)
        else:
            self.visit_single_cm(items[1:], body, is_async=is_async)

    def visit_withitem(self, node: ast.withitem, is_async: bool = False) -> bool:
        context = self.visit(node.context_expr)
        if is_async:
            protocol = AsyncCustomContextManager
        else:
            protocol = CustomContextManager
        inferred_context = self._infer_context_manager_types(context, protocol=protocol)
        if isinstance(inferred_context, CanAssignError):
            self._show_error_if_checking(
                node.context_expr,
                f"{context} is not a context manager",
                detail=str(inferred_context),
                error_code=ErrorCode.invalid_context_manager,
            )
            assigned = AnyValue(AnySource.error)
            can_suppress = False
        else:
            assigned, exit_assigned = inferred_context
            exit_boolability = get_boolability(exit_assigned)
            exit_is_bool_subtype = not isinstance(
                has_relation(
                    TypedValue(bool), exit_assigned, Relation.ASSIGNABLE, self
                ),
                CanAssignError,
            )
            can_suppress = (
                exit_is_bool_subtype and not exit_boolability.is_safely_false()
            )
            if isinstance(exit_assigned, AnyValue) or (
                isinstance(context, TypedValue) and is_context_manager_type(context.typ)
            ):
                # cannot easily infer what the context manager will do,
                # assume it does not suppress exceptions.
                can_suppress = False
        if node.optional_vars is not None:
            with override(self, "being_assigned", assigned):
                self.visit(node.optional_vars)
        return can_suppress

    def _infer_context_manager_types(
        self, context: Value, *, protocol: type[object]
    ) -> tuple[Value, Value] | CanAssignError:
        members = list(flatten_values(context, unwrap_annotated=True))
        if not members:
            members = [context]
        inferred: list[tuple[Value, Value]] = []
        errors: list[CanAssignError] = []
        for member in members:
            val = GenericValue(
                protocol,
                [
                    TypeVarValue(TypeVarParam(T_co, owner=None)),
                    TypeVarValue(TypeVarParam(U_co, owner=None)),
                ],
            )
            can_assign = self.get_tv_map(val, member)
            if isinstance(can_assign, CanAssignError):
                errors.append(can_assign)
                continue
            inferred.append(
                (
                    can_assign.get_typevar(
                        TypeVarParam(T_co, owner=None),
                        AnyValue(AnySource.generic_argument),
                    ),
                    can_assign.get_typevar(
                        TypeVarParam(U_co, owner=None),
                        AnyValue(AnySource.generic_argument),
                    ),
                )
            )
        if errors:
            return CanAssignError(children=errors)
        return (
            unite_values(*(assigned for assigned, _ in inferred)),
            unite_values(*(exit_assigned for _, exit_assigned in inferred)),
        )

    def visit_try_except(self, node: TryNode, *, is_try_star: bool = False) -> None:
        with self.scopes.subscope():
            with self.scopes.subscope() as dummy_scope:
                pass

            with self.scopes.subscope() as failure_scope:
                with self.scopes.suppressing_subscope() as success_scope:
                    self._generic_visit_list(node.body)

            with self.scopes.subscope() as else_scope:
                self.yield_checker.reset_yield_checks()
                self.scopes.combine_subscopes([success_scope])
                self._generic_visit_list(node.orelse)

            except_scopes = []
            for handler in node.handlers:
                with self.scopes.subscope() as except_scope:
                    except_scopes.append(except_scope)
                    # reset yield checks between branches to avoid incorrect errors when we yield
                    # both in the try and the except block
                    self.yield_checker.reset_yield_checks()
                    # With except*, multiple except* blocks may run, so we need
                    # to combine not just the failure scope, but also the previous
                    # except_scopes.
                    if is_try_star:
                        subscopes = [dummy_scope, failure_scope, *except_scopes]
                    else:
                        subscopes = [dummy_scope, failure_scope]
                    self.scopes.combine_subscopes(subscopes)
                    self.visit(handler)

        self.scopes.combine_subscopes([else_scope, *except_scopes])

    def visit_Try(self, node: TryNode, *, is_try_star: bool = False) -> None:
        if node.finalbody:
            with self.scopes.subscope() as failure_scope:
                with self.scopes.suppressing_subscope() as success_scope:
                    self.visit_try_except(node, is_try_star=is_try_star)

            # If the try block fails
            with self.scopes.subscope():
                self.scopes.combine_subscopes([failure_scope])
                self._generic_visit_list(node.finalbody)

            # For the case where execution continues after the try-finally
            self.scopes.combine_subscopes([success_scope])
            self._generic_visit_list(node.finalbody)
        else:
            # Life is much simpler without finally
            self.visit_try_except(node, is_try_star=is_try_star)
        self.yield_checker.reset_yield_checks()

    if sys.version_info >= (3, 11):

        def visit_TryStar(self, node: ast.TryStar) -> None:
            self.visit_Try(node, is_try_star=True)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.type is not None:
            typ = self.visit(node.type)
            is_try_star = not isinstance(self.node_context.contexts[-2], ast.Try)
            possible_types = self._extract_exception_types(
                typ, node, is_try_star=is_try_star
            )
            if node.name is not None:
                to_assign = unite_values(*[typ for _, typ in possible_types])
                if is_try_star and sys.version_info >= (3, 11):
                    if all(is_exception for is_exception, _ in possible_types):
                        base = ExceptionGroup
                    else:
                        base = BaseExceptionGroup
                    to_assign = GenericValue(base, [to_assign])
                self._set_name_in_scope(node.name, node, value=to_assign, private=True)

        self._generic_visit_list(node.body)

    def _extract_exception_types(
        self, typ: Value, node: ast.AST, is_try_star: bool = False
    ) -> list[tuple[bool, Value]]:
        possible_types = []
        for subval in flatten_values(typ, unwrap_annotated=True):
            subval = replace_known_sequence_value(subval)
            if isinstance(subval, SequenceValue) and subval.typ is tuple:
                for _, elt in subval.members:
                    possible_types += self._extract_exception_types(
                        elt, node, is_try_star=is_try_star
                    )
                continue
            elif isinstance(subval, GenericValue) and subval.typ is tuple:
                possible_types += self._extract_exception_types(
                    subval.args[0], node, is_try_star=is_try_star
                )
                continue
            elif (
                isinstance(subval, SubclassValue)
                and isinstance(subval.typ, TypedValue)
                and isinstance(subval.typ.typ, type)
            ):
                subval = KnownValue(subval.typ.typ)
            if isinstance(subval, KnownValue):
                if isinstance(subval.val, type) and issubclass(
                    subval.val, BaseException
                ):
                    if (
                        is_try_star
                        and sys.version_info >= (3, 11)
                        and issubclass(subval.val, BaseExceptionGroup)
                    ):
                        self._show_error_if_checking(
                            node,
                            "ExceptionGroup cannot be used as the type in an"
                            f" except* clause: {subval.val!r}",
                            error_code=ErrorCode.bad_except_handler,
                        )
                    is_exception = issubclass(subval.val, Exception)
                    possible_types.append((is_exception, TypedValue(subval.val)))
                else:
                    self._show_error_if_checking(
                        node,
                        f"{subval!r} is not an exception class",
                        error_code=ErrorCode.bad_except_handler,
                    )
                    possible_types.append((False, TypedValue(BaseException)))
            else:
                # TODO consider raising an error for except classes
                # that cannot be statically resolved.
                possible_types.append((False, TypedValue(BaseException)))
        return possible_types

    def visit_If(self, node: ast.If) -> None:
        val, constraint = self.constraint_from_condition(node.test)
        definite_value = _extract_definite_value(val)
        unreachable_condition_value = self._branch_truth(val)
        # reset yield checks to avoid incorrect errors when we yield in both the condition and one
        # of the blocks
        self.yield_checker.reset_yield_checks()
        if definite_value is True:
            with (
                self.scopes.subscope() as body_scope,
                override(self, "prefer_static_module_assignments", True),
            ):
                self.add_constraint(node, constraint)
                self._generic_visit_list(node.body)
            self.scopes.combine_subscopes([body_scope])
            self._visit_skipped_branch(node.orelse)
        elif definite_value is False:
            self._visit_skipped_branch(node.body)
            with (
                self.scopes.subscope() as else_scope,
                override(self, "prefer_static_module_assignments", True),
            ):
                self.add_constraint(node, constraint.invert())
                self._generic_visit_list(node.orelse)
            self.scopes.combine_subscopes([else_scope])
        else:
            branches = []
            for truth, block, branch_constraint in (
                (True, node.body, constraint),
                (False, node.orelse, constraint.invert()),
            ):
                if not truth:
                    self.yield_checker.reset_yield_checks()
                if (
                    unreachable_condition_value is not None
                    and truth is not unreachable_condition_value
                ):
                    with self._discard_writes():
                        self.add_constraint(node, branch_constraint)
                        self._warn_unreachable_nodes(block)
                        self._generic_visit_list(
                            block, unreachable_already_reported=True
                        )
                else:
                    with self.scopes.subscope() as branch:
                        self.add_constraint(node, branch_constraint)
                        self._generic_visit_list(block)
                    branches.append(branch)
            self.scopes.combine_subscopes(branches)
        self.yield_checker.reset_yield_checks()

    def visit_IfExp(self, node: ast.IfExp) -> Value:
        val, constraint = self.constraint_from_condition(node.test)
        definite = _extract_definite_value(val)
        if definite is not None:
            selected, skipped = (
                (node.body, node.orelse) if definite else (node.orelse, node.body)
            )
            with override(self, "prefer_static_module_assignments", True):
                self.add_constraint(
                    node, constraint if definite else constraint.invert()
                )
                result = self.visit(selected)
            self._visit_skipped_branch([skipped])
            return result

        truth = self._branch_truth(val)
        scopes = self._branch_scopes()
        branches: list[list[SubScope]] = [[] for _ in scopes]
        values = []
        for positive, expr, branch_constraint in (
            (True, node.body, constraint),
            (False, node.orelse, constraint.invert()),
        ):
            if truth is not None and positive is not truth:
                with self._discard_writes():
                    self.add_constraint(node, branch_constraint)
                    self._show_error_if_checking(expr, error_code=ErrorCode.unreachable)
                    self.visit(expr)
            else:
                with contextlib.ExitStack() as stack:
                    for scope, paths in zip(scopes, branches):
                        paths.append(stack.enter_context(scope.subscope()))
                    self.add_constraint(node, branch_constraint)
                    values.append(self.visit(expr))
        for scope, paths in zip(scopes, branches):
            scope.combine_subscopes(paths)
        return unite_values(*values)

    def _visit_skipped_branch(self, nodes: Sequence[ast.AST]) -> None:
        # A static guard can prevent evaluation, but cannot change which
        # names belong to this function or whether it is a generator.
        if self._is_collecting() and nodes:
            scope = self._containing_function_scope()
            if scope is not None:
                for node in nodes:
                    self._collect_skipped_bindings(node, scope)
        if not self.annotate:
            return
        for node in nodes:
            for subnode in ast.walk(node):
                if not (hasattr(subnode, "lineno") and hasattr(subnode, "col_offset")):
                    continue
                if hasattr(subnode, "inferred_value"):
                    continue
                set_inferred_value(subnode, AnyValue(AnySource.inference))

    def _collect_skipped_bindings(self, node: ast.AST, scope: FunctionScope) -> None:
        # Only descend into expressions evaluated in the surrounding scope.
        # In particular, parameters and nested bodies have their own scope.
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope.record_skipped_local(node.name)
            for decorator in node.decorator_list:
                self._collect_skipped_bindings(decorator, scope)
            if isinstance(node, ast.ClassDef):
                for base in node.bases:
                    self._collect_skipped_bindings(base, scope)
                for keyword in node.keywords:
                    self._collect_skipped_bindings(keyword.value, scope)
            else:
                self._collect_skipped_bindings(node.args, scope)
            return
        if isinstance(node, ast.Lambda):
            self._collect_skipped_bindings(node.args, scope)
            return
        if isinstance(node, ast.comprehension):
            # The iteration target is local to the comprehension.
            self._collect_skipped_bindings(node.iter, scope)
            for condition in node.ifs:
                self._collect_skipped_bindings(condition, scope)
            return
        if isinstance(node, ast.Global):
            self.visit_Global(node)
        elif isinstance(node, ast.Nonlocal):
            self.visit_Nonlocal(node)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            scope.record_skipped_local(node.id)
        elif isinstance(node, ast.alias):
            scope.record_skipped_local(node.asname or node.name.partition(".")[0])
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
            if node.name is not None:
                scope.record_skipped_local(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest is not None:
            scope.record_skipped_local(node.rest)
        elif isinstance(node, (ast.Yield, ast.YieldFrom)):
            self.is_generator = True
        for child in ast.iter_child_nodes(node):
            self._collect_skipped_bindings(child, scope)

    def constraint_from_condition(
        self, node: ast.AST, check_boolability: bool = True
    ) -> tuple[Value, AbstractConstraint]:
        condition = self._visit_possible_constraint(node)
        constraint = extract_constraints(condition)
        if self._is_collecting():
            return condition, constraint
        if check_boolability:
            disabled = set()
            if _extract_definite_value(condition) is not None:
                disabled = {ErrorCode.type_always_true, ErrorCode.value_always_true}
        else:
            disabled = {ErrorCode.type_always_true, ErrorCode.value_always_true}
        self._check_boolability(condition, node, disabled=disabled)
        return condition, constraint

    def _check_boolability(
        self, value: Value, node: ast.AST, *, disabled: Container[Error] = frozenset()
    ) -> None:
        boolability = get_boolability(value)
        if boolability is Boolability.erroring_bool:
            if ErrorCode.type_does_not_support_bool not in disabled:
                self.show_error(
                    node,
                    f"{value} does not support bool()",
                    error_code=ErrorCode.type_does_not_support_bool,
                )
        elif boolability is Boolability.type_always_true:
            if ErrorCode.type_always_true not in disabled:
                self._show_error_if_checking(
                    node,
                    f"{value} is always True because it does not provide __bool__",
                    error_code=ErrorCode.type_always_true,
                )
        elif boolability in (
            Boolability.value_always_true,
            Boolability.value_always_true_mutable,
        ):
            if ErrorCode.value_always_true not in disabled:
                self.show_error(
                    node,
                    f"{value} is always True",
                    error_code=ErrorCode.value_always_true,
                )

    def visit_Expr(self, node: ast.Expr) -> Value:
        value = self.visit(node.value)
        self._validate_runtime_type_expression(node.value)
        if _is_asynq_future(value):
            new_node = ast.Expr(value=ast.Yield(value=node.value))
            replacement = self.replace_node(node, new_node)
            self._show_error_if_checking(
                node, error_code=ErrorCode.task_needs_yield, replacement=replacement
            )
        # If the value is an awaitable or is assignable to asyncio.Future, show
        # an error about a missing await.
        elif value.is_type(collections.abc.Awaitable) or value.is_type(asyncio.Future):
            if self.is_async_def:
                new_node = ast.Expr(value=ast.Await(value=node.value))
            else:
                new_node = ast.Expr(value=ast.YieldFrom(value=node.value))
            replacement = self.replace_node(node, new_node)
            self._show_error_if_checking(
                node, error_code=ErrorCode.missing_await, replacement=replacement
            )
        elif value.is_type(collections.abc.Generator) or value.is_type(
            collections.abc.AsyncGenerator
        ):
            self._show_error_if_checking(
                node,
                f"Must use {value} (for example, by iterating over it)",
                error_code=ErrorCode.must_use,
            )
        return value

    # Assignments
    def _containing_function_scope(self) -> FunctionScope | None:
        # Walrus targets in a comprehension bind in the containing scope.
        scope: Scope | None = self.scopes.current_scope()
        while isinstance(scope, FunctionScope) and isinstance(
            scope.scope_node,
            (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp),
        ):
            scope = scope.parent_scope
        return scope if isinstance(scope, FunctionScope) else None

    def visit_NamedExpr(self, node: ast.NamedExpr) -> Value:
        composite = self.composite_from_walrus(node)
        return composite.value

    def composite_from_walrus(self, node: ast.NamedExpr) -> Composite:
        rhs = self.visit(node.value)
        with override(self, "being_assigned", rhs):
            with contextlib.ExitStack() as stack:
                while isinstance(
                    self.scopes.current_scope().scope_node,
                    (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp),
                ):
                    stack.enter_context(self.scopes.ignore_topmost_scope())
                return self.composite_from_node(node.target)

    def visit_Assign(self, node: ast.Assign) -> None:
        is_yield = isinstance(node.value, ast.Yield)
        implicit_type_alias_assignment_value = (
            self._make_implicit_type_alias_assignment_value(node)
        )
        looks_like_implicit_type_alias = (
            len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and self.current_synthetic_typeddict is None
            and self.current_enum_members is None
            and self.scopes.scope_type()
            in (ScopeType.module_scope, ScopeType.class_scope)
            and not isinstance(node.value, ast.Call)
            and not (
                isinstance(node.value, ast.JoinedStr)
                or isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            )
            and _looks_like_implicit_type_alias_expr(node.value)
            and _contains_implicit_type_alias_syntax(node.value)
        )
        runtime_type_alias_value = self._make_runtime_type_alias_assignment_value(node)
        if runtime_type_alias_value is not None:
            if self.annotate:
                with (
                    self.catch_errors(),
                    override(self, "in_type_alias_definition", True),
                ):
                    self.visit(node.value)
            value = runtime_type_alias_value
        elif (
            self.current_enum_members is not None
            and self.current_function_name is None
            and isinstance(node.value, ast.Name)
            and node.value.id in self.current_enum_members.by_name
        ):
            value = KnownValue(self.current_enum_members.by_name[node.value.id])
        else:
            if looks_like_implicit_type_alias:
                with self.catch_errors():
                    with override(self, "in_type_alias_definition", True):
                        value = self.visit(node.value)
            else:
                value = self.visit(node.value)

        with (
            override(self, "being_assigned", value),
            override(
                self,
                "in_type_alias_definition",
                self.in_type_alias_definition
                or implicit_type_alias_assignment_value is not None,
            ),
            self.yield_checker.check_yield_result_assignment(is_yield),
        ):
            # syntax like 'x = y = 0' results in multiple targets
            self._generic_visit_list(node.targets)

        if (
            self.current_enum_members is not None
            and self.current_function_name is None
            and isinstance(value, KnownValue)
            and is_hashable(value.val)
        ):
            names = [
                target.id for target in node.targets if isinstance(target, ast.Name)
            ]
            is_alias = isinstance(node.value, ast.Name) and (
                node.value.id in self.current_enum_members.by_name
            )
            if value.val in self.current_enum_members.by_value and not is_alias:
                self._show_error_if_checking(
                    node,
                    "Duplicate enum member: {} is used for both {} and {}".format(
                        value.val,
                        self.current_enum_members.by_value[value.val],
                        ", ".join(names),
                    ),
                    error_code=ErrorCode.duplicate_enum_member,
                )
            else:
                for name in names:
                    self.current_enum_members.by_name[name] = value.val
                    self.current_enum_members.by_value.setdefault(value.val, name)

        if implicit_type_alias_assignment_value is not None:
            name, alias_value = implicit_type_alias_assignment_value
            self.scopes.current_scope().set_declared_type(
                name, alias_value, False, node
            )

        enum_value_type = self._get_declared_enum_value_type(self.current_class_key)
        if (
            enum_value_type is not None
            and self.current_function_name is None
            and isinstance(value, Value)
        ):
            unwrapped, forced_member, forced_nonmember = _unwrap_enum_member_wrapper(
                value
            )
            stmt_forced_member, stmt_forced_nonmember = (
                _enum_statement_member_wrapper_call(node)
            )
            forced_member = forced_member or stmt_forced_member
            forced_nonmember = forced_nonmember or stmt_forced_nonmember
            if (
                not forced_nonmember
                and (
                    forced_member
                    or not _is_nonmember_enum_assignment_value(unwrapped, self)
                )
                and isinstance(unwrapped, KnownValue)
                and not isinstance(unwrapped.val, tuple)
            ):
                self._check_declared_enum_value_type(enum_value_type, unwrapped, node)
        if (
            enum_value_type is not None
            and self.current_function_name is not None
            and isinstance(value, Value)
        ):
            for target in node.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and target.attr == "_value_"
                    and self._is_current_method_receiver_node(target.value)
                ):
                    self._check_declared_enum_value_type(enum_value_type, value, node)

    def _validate_runtime_type_expression(self, node: ast.AST) -> None:
        if self.in_type_alias_definition:
            return
        if isinstance(node, ast.Call):
            self._validate_runtime_type_expression(node.func)
            return
        if not isinstance(node, ast.Subscript):
            return
        has_unpack = False
        for subnode in ast.walk(node.slice):
            if isinstance(subnode, ast.Starred):
                has_unpack = True
                break
            if isinstance(subnode, ast.Name) and subnode.id == "Unpack":
                has_unpack = True
                break
            if isinstance(subnode, ast.Attribute) and subnode.attr == "Unpack":
                has_unpack = True
                break
        if not has_unpack and not self._node_contains_type_param_reference(node.slice):
            return
        with override(self, "in_annotation", True):
            annotation_expr_from_ast(
                node, visitor=self, suppress_errors=self._is_collecting()
            )
        if has_unpack:
            return

    def _implicit_type_form_error(self, node: ast.expr, value: Value) -> str | None:
        if _contains_unpack_annotation_syntax(node):
            return f"{value} is not a TypeForm"
        for subnode in ast.walk(node):
            if not isinstance(subnode, (ast.Name, ast.Attribute)):
                continue
            type_param = _type_param_value_from_value(
                self.composite_from_node(subnode).value, self
            )
            if type_param is not None and type_param.owner is None:
                return f"{value} is not a TypeForm"
        return None

    def is_in_typeddict_definition(self) -> bool:
        return (
            is_instance_of_typing_name(self.current_class, "_TypedDictMeta")
            or self.current_synthetic_typeddict is not None
        )

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        explicit_type_alias_assignment_value = None
        if self.current_synthetic_typeddict is None:
            annotation = self._visit_annotation(node.annotation)
            if (
                self._is_current_class_dataclass()
                and _is_dataclass_kw_only_marker_value(annotation)
            ):
                self.current_dataclass_kw_only_active = True
                if node.value is not None:
                    self._show_error_if_checking(
                        node,
                        "dataclasses.KW_ONLY marker cannot have a default value",
                        error_code=ErrorCode.invalid_dataclass,
                    )
                if self.annotate:
                    set_inferred_value(node.target, AnyValue(AnySource.inference))
                return
            if self._is_subscripted_type_alias_annotation(node.annotation):
                expr = annotation_expr_from_ast(
                    node.annotation, visitor=self, suppress_errors=self._is_collecting()
                )
            else:
                expr = self._expr_of_annotation_type(annotation, node.annotation)
        else:
            # Still visit the annotation node so ast_annotator can attach
            # inferred values to all annotation expressions.
            self._visit_annotation(node.annotation)
            expr = annotation_expr_from_ast(
                node.annotation, visitor=self, suppress_errors=self._is_collecting()
            )
        if self.is_in_typeddict_definition():
            expected_type, qualifiers = expr.unqualify(
                {Qualifier.Required, Qualifier.NotRequired, Qualifier.ReadOnly},
                mutually_exclusive_qualifiers=(
                    (Qualifier.Required, Qualifier.NotRequired),
                ),
                qualifier_error_code=ErrorCode.invalid_qualifier,
            )
        else:
            allowed_qualifiers = {
                Qualifier.Final,
                Qualifier.ClassVar,
                Qualifier.TypeAlias,
                Qualifier.InitVar,
            }
            if self._is_allowed_readonly_annotation_target(node.target):
                allowed_qualifiers.add(Qualifier.ReadOnly)
            expected_type, qualifiers = expr.maybe_unqualify(
                allowed_qualifiers,
                mutually_exclusive_qualifiers=((Qualifier.Final, Qualifier.ReadOnly),),
                qualifier_error_code=ErrorCode.invalid_qualifier,
            )
            if (
                node.value is None
                and Qualifier.ClassVar in qualifiers
                and expected_type is None
            ):
                expected_type = AnyValue(AnySource.unannotated)
        if Qualifier.TypeAlias in qualifiers and node.value is not None:
            if isinstance(node.target, ast.Name):
                if self._is_collecting():
                    self._record_type_alias_structure(node.target.id, node, node.value)
                if self._is_checking() and self._type_alias_has_unguarded_cycle(
                    node.target.id
                ):
                    self._show_error_if_checking(
                        node,
                        f"Type alias {node.target.id} has a circular definition",
                        error_code=ErrorCode.invalid_type_alias,
                    )
            disallowed_type_params = (
                self._class_body_type_alias_disallowed_type_param_identities()
            )
            with (
                override(self, "in_annotation", True),
                override(self, "in_type_alias_definition", True),
                self.active_type_params.disallow(disallowed_type_params or ()),
            ):
                alias_expr = annotation_expr_from_ast(
                    node.value, self, suppress_errors=self._is_collecting()
                )
                alias_type, alias_qualifiers = alias_expr.maybe_unqualify(
                    set(Qualifier), qualifier_error_code=ErrorCode.invalid_qualifier
                )
            if Qualifier.ClassVar in alias_qualifiers:
                self._show_error_if_checking(
                    node.value,
                    "ClassVar cannot be used in type aliases",
                    error_code=ErrorCode.invalid_qualifier,
                )
            if isinstance(alias_type, InputSigValue):
                if isinstance(alias_type.input_sig, ParamSpecParam):
                    message = "ParamSpec cannot be used in this annotation context"
                    error_code = ErrorCode.invalid_paramspec_usage
                else:
                    message = f"Unrecognized annotation {alias_type}"
                    error_code = ErrorCode.invalid_annotation
                self._show_error_if_checking(node.value, message, error_code=error_code)
            elif alias_type is not None and has_invalid_paramspec_usage(
                alias_type, self
            ):
                self._show_error_if_checking(
                    node.value,
                    "ParamSpec cannot be used in this annotation context",
                    error_code=ErrorCode.invalid_paramspec_usage,
                )
            if isinstance(node.target, ast.Name) and alias_type is not None:
                type_params = self._infer_type_alias_type_params(node.value, alias_type)
                alias_evaluator = partial(
                    self._evaluate_type_alias_node,
                    node.value,
                    suppress_errors=True,
                    disallowed_type_param_identities=disallowed_type_params,
                )

                alias_root = TypeAliasValue(
                    node.target.id,
                    self.module.__name__ if self.module is not None else "",
                    TypeAlias(
                        alias_evaluator, lambda type_params=type_params: type_params
                    ),
                )
                explicit_type_alias_assignment_value = SyntheticTypeFormValue(
                    inner_type=alias_root,
                    runtime_type=AnyValue(
                        AnySource.inference
                    ),  # will be replaced later
                    node=node,
                )
            # `TypeAlias` marks this assignment as an alias declaration, not a
            # variable declaration of the marker type itself.
            expected_type = None
        if self.current_synthetic_typeddict is not None and isinstance(
            node.target, ast.Name
        ):
            self._record_synthetic_typeddict_item(
                node.target.id, expected_type, qualifiers, node
            )
        if isinstance(expected_type, InputSigValue):
            if isinstance(expected_type.input_sig, ParamSpecParam):
                self._show_error_if_checking(
                    node.annotation,
                    "ParamSpec cannot be used in this annotation context",
                    error_code=ErrorCode.invalid_paramspec_usage,
                )
            else:
                self._show_error_if_checking(
                    node.annotation,
                    f"Unrecognized annotation {expected_type}",
                    error_code=ErrorCode.invalid_annotation,
                )
            expected_type = AnyValue(AnySource.error)
        elif expected_type is not None and has_invalid_paramspec_usage(
            expected_type, self
        ):
            self._show_error_if_checking(
                node.annotation,
                "ParamSpec cannot be used in this annotation context",
                error_code=ErrorCode.invalid_paramspec_usage,
            )
            expected_type = AnyValue(AnySource.error)

        if self.scopes.scope_type() is ScopeType.class_scope:
            self._record_namedtuple_class_field(node)

        is_final = Qualifier.Final in qualifiers
        has_classvar = Qualifier.ClassVar in qualifiers
        if has_classvar and self.scopes.scope_type() != ScopeType.class_scope:
            self._show_error_if_checking(
                node.annotation,
                "ClassVar can only be used for assignments in class body",
                error_code=ErrorCode.invalid_qualifier,
            )
        if (
            has_classvar
            and self.current_tobj is not None
            and self.current_tobj.is_direct_namedtuple()
        ):
            self._show_error_if_checking(
                node.annotation,
                "ClassVar cannot be used for NamedTuple fields",
                error_code=ErrorCode.invalid_qualifier,
            )
        if (
            has_classvar
            and expected_type is not None
            and self._contains_classvar_type_parameter(expected_type)
        ):
            self._show_error_if_checking(
                node.annotation,
                "ClassVar type cannot include type parameters",
                error_code=ErrorCode.classvar_type_parameters,
            )
        readonly_name: str | None = None
        if Qualifier.ReadOnly in qualifiers:
            if self.scopes.scope_type() == ScopeType.class_scope and isinstance(
                node.target, ast.Name
            ):
                readonly_name = node.target.id
            elif self._is_allowed_readonly_annotation_target(
                node.target
            ) and isinstance(node.target, ast.Attribute):
                readonly_name = node.target.attr
        readonly_protocol_initializer = (
            readonly_name is not None
            and node.value is not None
            and isinstance(node.target, ast.Name)
            and self.scopes.scope_type() == ScopeType.class_scope
            and self.current_tobj is not None
            and self.current_tobj.is_protocol()
        )
        if readonly_protocol_initializer:
            self._show_error_if_checking(
                node.value,
                "Read-only protocol attributes cannot have an initializer",
                error_code=ErrorCode.incompatible_assignment,
            )
        if (
            readonly_name is None
            and self.scopes.scope_type() == ScopeType.class_scope
            and isinstance(node.target, ast.Name)
            and not has_classvar
        ):
            current_tobj = self.current_tobj
            if current_tobj is not None and current_tobj.is_direct_namedtuple():
                readonly_name = node.target.id
        is_current_class_dataclass = self._is_current_class_dataclass()
        dataclass_field_info: DataclassFieldInfo | None = None
        default_factory_return: Value | None = None
        dataclass_converter_input_type: Value | None = None
        dataclass_field_name: str | None = None
        field_options = None
        if (
            is_current_class_dataclass
            and self.scopes.scope_type() == ScopeType.class_scope
            and isinstance(node.target, ast.Name)
            and not has_classvar
        ):
            dataclass_field_name = node.target.id
        if (
            has_classvar
            and is_final
            and not (is_current_class_dataclass and _is_dataclass_classvar_final(expr))
        ):
            self._show_error_if_checking(
                node.annotation,
                "Final cannot be combined with ClassVar",
                error_code=ErrorCode.invalid_qualifier,
            )
        if is_final and node.value is None and expected_type is None:
            self._show_error_if_checking(
                node.annotation,
                "Final annotation without assignment requires an explicit type",
                error_code=ErrorCode.invalid_qualifier,
            )

        if is_final and self.scopes.scope_type() == ScopeType.class_scope:
            class_key = self.current_class_key
            if class_key is not None and isinstance(node.target, ast.Name):
                if node.value is None and (
                    has_classvar or not is_current_class_dataclass
                ):
                    self.final_members_requiring_init.setdefault(class_key, {})[
                        node.target.id
                    ] = node

        allowed_instance_final_annotation_target = False
        if is_final and isinstance(node.target, ast.Attribute):
            target_root_value = self.composite_from_node(node.target.value).value
            allowed_instance_final_annotation_target = (
                self._is_allowed_instance_final_annotation_target(
                    node.target, target_root_value
                )
            )
            if not allowed_instance_final_annotation_target:
                self._show_error_if_checking(
                    node.annotation,
                    "Final instance attributes may be declared only in __init__",
                    error_code=ErrorCode.invalid_qualifier,
                )

        is_class_annotation_without_value = (
            node.value is None
            and self.current_synthetic_typeddict is None
            and isinstance(node.target, ast.Name)
            and self.scopes.scope_type() == ScopeType.class_scope
        )
        if node.value is not None:
            if explicit_type_alias_assignment_value is not None:
                runtime_value = explicit_type_alias_assignment_value.runtime_type
                with (
                    self.catch_errors(),
                    override(self, "in_type_alias_definition", True),
                ):
                    evaluated_runtime_value = self.visit(node.value)
                if evaluated_runtime_value != AnyValue(AnySource.error):
                    runtime_value = evaluated_runtime_value
                explicit_type_alias_assignment_value = dataclass_replace(
                    explicit_type_alias_assignment_value, runtime_type=runtime_value
                )
                is_yield = False
                value = explicit_type_alias_assignment_value
                initializer_value = value
            else:
                is_yield = isinstance(node.value, ast.Yield)
                value = self.visit(node.value)
                if dataclass_field_name is not None:
                    field_options = self._infer_dataclass_field_call_options(value)
                    if field_options is not None:
                        dataclass_converter_input_type = (
                            field_options.converter_input_type
                        )

                initializer_value = value

                if expected_type is not None:
                    if (
                        is_current_class_dataclass
                        and field_options is not None
                        and field_options.converter_value is not None
                    ):
                        converter_sig = self.signature_from_value(
                            field_options.converter_value
                        )
                        specialized_converter_input_type = (
                            _callable_first_positional_parameter_type_for_return(
                                converter_sig, expected_type, visitor=self
                            )
                        )
                        if specialized_converter_input_type is not None:
                            dataclass_converter_input_type = (
                                specialized_converter_input_type
                            )

                    implicit_type_form_error = None
                    if isinstance(expected_type, TypeFormValue):
                        implicit_type_form_error = self._implicit_type_form_error(
                            node.value, value
                        )
                    if not (is_current_class_dataclass and field_options is not None):
                        can_assign: CanAssign | CanAssignError
                        if implicit_type_form_error is not None:
                            can_assign = CanAssignError(implicit_type_form_error)
                        else:
                            can_assign = has_relation(
                                expected_type, value, Relation.ASSIGNABLE, self
                            )
                        if isinstance(can_assign, CanAssignError):
                            self._show_error_if_checking(
                                node,
                                f"Incompatible assignment: expected {expected_type}, got {value}",
                                error_code=ErrorCode.incompatible_assignment,
                                detail=can_assign.display(),
                            )
                    # We set the declared type on initial assignment, so that the
                    # annotation can be used to adjust pycroscope's type inference.
                    value = expected_type

                    if (
                        is_current_class_dataclass
                        and field_options is not None
                        and field_options.default is not None
                    ):
                        expected_factory_type = (
                            dataclass_converter_input_type
                            if dataclass_converter_input_type is not None
                            else expected_type
                        )
                        can_assign_default = has_relation(
                            expected_factory_type,
                            field_options.default,
                            Relation.ASSIGNABLE,
                            self,
                        )
                        if isinstance(can_assign_default, CanAssignError):
                            self._show_error_if_checking(
                                node,
                                "Dataclass default value is incompatible with field type"
                                f" {expected_factory_type}",
                                error_code=(
                                    ErrorCode.incompatible_call
                                    if field_options.converter_value is not None
                                    else ErrorCode.incompatible_assignment
                                ),
                                detail=can_assign_default.display(),
                            )
                    if (
                        is_current_class_dataclass
                        and field_options is not None
                        and field_options.default_factory is not None
                    ):
                        expected_factory_type = (
                            dataclass_converter_input_type
                            if dataclass_converter_input_type is not None
                            else expected_type
                        )
                        default_factory_return = _default_factory_return_value(
                            field_options.default_factory, checker=self
                        )
                        if default_factory_return is not None:
                            can_assign_return = has_relation(
                                expected_factory_type,
                                default_factory_return,
                                Relation.ASSIGNABLE,
                                self,
                            )
                            if isinstance(can_assign_return, CanAssignError):
                                self._show_error_if_checking(
                                    node,
                                    "Dataclass default_factory return type is incompatible"
                                    f" with field type {expected_factory_type}",
                                    error_code=(
                                        ErrorCode.incompatible_call
                                        if field_options.converter_value is not None
                                        else ErrorCode.incompatible_assignment
                                    ),
                                    detail=can_assign_return.display(),
                                )

        else:
            is_yield = False
            value = None
            initializer_value = None

        if dataclass_field_name is not None:
            if field_options is None:
                dataclass_field_info = DataclassFieldInfo(
                    has_default=node.value is not None,
                    default_value=initializer_value,
                    kw_only=self.current_dataclass_kw_only_active,
                )
            else:
                dataclass_field_info = DataclassFieldInfo(
                    has_default=field_options.default is not None
                    or field_options.default_factory is not None,
                    default_value=(
                        field_options.default
                        if field_options.default is not None
                        else default_factory_return
                    ),
                    init=field_options.init if field_options.init is not None else True,
                    kw_only=(
                        field_options.kw_only
                        if field_options.kw_only is not None
                        else self.current_dataclass_kw_only_active
                    ),
                    alias=field_options.alias,
                    converter_input_type=dataclass_converter_input_type,
                )

        ann_assign_declared_type = expected_type
        if explicit_type_alias_assignment_value is not None:
            ann_assign_declared_type = explicit_type_alias_assignment_value.inner_type
        if self.scopes.scope_type() == ScopeType.class_scope and isinstance(
            node.target, ast.Name
        ):
            symbol_qualifiers = set(qualifiers)
            if readonly_name == node.target.id:
                symbol_qualifiers.add(Qualifier.ReadOnly)
            if is_final:
                symbol_qualifiers.add(Qualifier.Final)
            if (
                self.current_tobj is not None
                and self.current_tobj.is_direct_frozen_dataclass()
            ):
                symbol_qualifiers.add(Qualifier.ReadOnly)
            is_instance_only = False
            if dataclass_field_info is not None:
                has_dataclass_class_binding = node.value is not None and (
                    field_options is None or field_options.default is not None
                )
                is_instance_only = (
                    Qualifier.ClassVar not in symbol_qualifiers
                    and (Qualifier.InitVar not in symbol_qualifiers)
                    and not has_dataclass_class_binding
                )
            elif is_class_annotation_without_value and not has_classvar:
                is_instance_only = True
            elif readonly_protocol_initializer:
                is_instance_only = True
            self._set_complete_synthetic_class_symbol(
                node.target.id,
                initializer=(
                    None if readonly_protocol_initializer else initializer_value
                ),
                node=node,
                annotation=ann_assign_declared_type,
                qualifiers=frozenset(symbol_qualifiers),
                is_instance_only=is_instance_only,
                dataclass_field=dataclass_field_info,
                force_nonmember=(
                    node.value is None
                    and self.current_class_key is not None
                    and self._is_enum_class_key(self.current_class_key)
                ),
            )
            if readonly_protocol_initializer:
                self._update_synthetic_declared_symbol(
                    node.target.id,
                    annotation=ann_assign_declared_type,
                    add_qualifiers={Qualifier.ReadOnly},
                    is_instance_only=True,
                    initializer=None,
                )

        with (
            override(self, "being_assigned", value),
            self.yield_checker.check_yield_result_assignment(is_yield),
            override(self, "ann_assign_type", (ann_assign_declared_type, is_final)),
        ):
            if self.scopes.scope_type() == ScopeType.class_scope and isinstance(
                node.target, ast.Name
            ):
                name_value = value
                if name_value is None and ann_assign_declared_type is not None:
                    name_value = ann_assign_declared_type
                if name_value is None and has_classvar:
                    name_value = AnyValue(AnySource.inference)
                if self._name_node_to_statement is not None:
                    statement = self.node_context.nearest_enclosing(
                        (ast.stmt, ast.comprehension)
                    )
                    self._name_node_to_statement[node.target] = statement
                if name_value is not None:
                    self.yield_checker.record_assignment(node.target.id)
                assigned_value, origin = self._set_name_in_scope(
                    node.target.id,
                    node.target,
                    value=name_value,
                    synthetic_initializer=initializer_value,
                    record_synthetic_symbol=False,
                )
                if self.annotate:
                    varname = VarnameWithOrigin(node.target.id, origin)
                    constraint = Constraint(
                        varname, ConstraintType.is_truthy, True, None
                    )
                    set_inferred_value(
                        node.target,
                        annotate_with_constraint(assigned_value, constraint),
                    )
            else:
                self.visit(node.target)
        if is_final and allowed_instance_final_annotation_target:
            assert isinstance(node.target, ast.Attribute)
            self._update_synthetic_declared_symbol(
                node.target.attr, add_qualifiers={Qualifier.Final}
            )
        is_instance_attribute_declaration = (
            ann_assign_declared_type is not None
            and isinstance(node.target, ast.Attribute)
            and self._is_allowed_readonly_annotation_target(node.target)
        )
        if is_instance_attribute_declaration:
            assert isinstance(node.target, ast.Attribute)
            self._update_synthetic_declared_symbol(
                node.target.attr,
                annotation=ann_assign_declared_type,
                add_qualifiers=(
                    {Qualifier.ReadOnly} if readonly_name == node.target.attr else ()
                ),
                is_instance_only=True,
                initializer=initializer_value,
            )
            self._check_for_incompatible_overrides(
                node.target.attr, node, ann_assign_declared_type, allow_collecting=True
            )
        elif readonly_name is not None and not (
            self.scopes.scope_type() == ScopeType.class_scope
            and isinstance(node.target, ast.Name)
        ):
            self._update_synthetic_declared_symbol(
                readonly_name, add_qualifiers={Qualifier.ReadOnly}
            )

    def _record_synthetic_typeddict_item(
        self,
        key: str,
        expected_type: Value | None,
        qualifiers: Container[Qualifier],
        node: ast.AST,
    ) -> None:
        context = self.current_synthetic_typeddict
        if context is None:
            return
        required = context.total
        readonly = Qualifier.ReadOnly in qualifiers
        if Qualifier.Required in qualifiers:
            required = True
        if Qualifier.NotRequired in qualifiers:
            required = False
        context.local_items[key] = (
            TypedDictEntry(
                typ=expected_type or AnyValue(AnySource.error),
                required=required,
                readonly=readonly,
            ),
            node,
        )

    def _is_subscripted_type_alias_annotation(self, node: ast.expr) -> bool:
        if not isinstance(node, ast.Subscript):
            return False
        if not isinstance(node.value, ast.Name):
            return False
        resolved, _ = self.resolve_name(
            node.value, error_node=node.value, suppress_errors=True
        )
        for subval in flatten_values(resolved, unwrap_annotated=True):
            if isinstance(subval, TypeAliasValue):
                return True
            if isinstance(subval, KnownValue) and (
                is_typing_name(subval.val, "TypeAliasType")
                or is_instance_of_typing_name(subval.val, "TypeAliasType")
            ):
                return True
        return False

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        is_yield = isinstance(node.value, ast.Yield)
        rhs = self.composite_from_node(node.value)

        if isinstance(node.target, ast.Name):
            lhs = self.composite_from_name(node.target, force_read=True)
        else:
            lhs = Composite(AnyValue(AnySource.inference), None, node.target)

        value = self._visit_binop_internal(
            node.target, lhs, node.op, node.value, rhs, node, is_inplace=True
        )

        with (
            override(self, "being_assigned", value),
            self.yield_checker.check_yield_result_assignment(is_yield),
        ):
            # syntax like 'x = y = 0' results in multiple targets
            self.visit(node.target)

    def visit_type_param_values(
        self,
        type_params: Sequence[ast.AST],
        *,
        legacy_allowed_identities: set[object] | None = None,
    ) -> Sequence[TypeParam]:
        type_param_values = []
        first_typevartuple: TypeVarTupleParam | None = None
        for index, param in enumerate(type_params):
            name = getattr(param, "name", None)
            if (
                isinstance(name, str)
                and self.active_type_params.get_type_param_by_name(name) is not None
            ):
                self._show_error_if_checking(
                    param,
                    f"Type parameter {name!r} is already in use by an outer scope",
                    error_code=ErrorCode.invalid_type_parameter,
                )

            later_names = {
                later_name
                for later_param in type_params[index + 1 :]
                if isinstance((later_name := getattr(later_param, "name", None)), str)
            }
            bound = getattr(param, "bound", None)
            references_later_param = bound is not None and any(
                name_node.id in later_names
                for name_node, _ in _iter_loaded_name_nodes(
                    bound, allow_string_parse=True
                )
            )
            if references_later_param:
                self._show_error_if_checking(
                    param,
                    "Type parameter bound cannot reference a later type parameter",
                    error_code=ErrorCode.invalid_type_parameter,
                )
                with self.catch_errors():
                    value = self.visit(param)
            else:
                value = self.visit(param)
            extracted = _type_param_value_from_value(value, self)
            if extracted is None:
                assert False, f"unexpected type parameter value: {value!r}"
            type_param_values.append(extracted)
            if isinstance(extracted, TypeVarTupleParam):
                if first_typevartuple is None:
                    first_typevartuple = extracted
                else:
                    self._show_error_if_checking(
                        param,
                        "Only one TypeVarTuple may appear in a type parameter list",
                        error_code=ErrorCode.invalid_type_parameter,
                    )
            if legacy_allowed_identities is not None:
                legacy_allowed_identities.add(extracted.typevar)
        return type_param_values

    def _record_type_alias_structure(
        self, name: str, alias_node: ast.AST, value_node: ast.AST
    ) -> None:
        scope_key = id(self.scopes.current_scope())
        refs_by_name = self._type_alias_unguarded_refs_by_scope.setdefault(
            scope_key, {}
        )
        refs_by_name.setdefault(name, set()).update(
            _collect_unguarded_type_alias_refs(value_node)
        )

    def _type_alias_has_unguarded_cycle(self, name: str) -> bool:
        scope_refs = self._type_alias_unguarded_refs_by_scope.get(
            id(self.scopes.current_scope()), {}
        )
        if name not in scope_refs:
            return False
        visited: set[str] = set()

        def reaches_target(current: str) -> bool:
            if current == name:
                return True
            if current in visited:
                return False
            visited.add(current)
            for dep in scope_refs.get(current, ()):
                if dep in scope_refs and reaches_target(dep):
                    return True
            return False

        return any(
            dep in scope_refs and reaches_target(dep)
            for dep in scope_refs.get(name, ())
        )

    def _infer_type_alias_type_params(
        self, value_node: ast.AST, value: Value, *, owner: AliasOwner | None = None
    ) -> tuple[TypeParam, ...]:
        type_params: list[TypeParam] = []
        seen_identities: set[object] = set()
        extracted_type_params = tuple(dict.fromkeys(iter_type_params_in_value(value)))
        extracted_by_name: dict[str, list[TypeParam]] = {}
        for type_param in extracted_type_params:
            name = getattr(type_param.typevar, "__name__", None)
            if isinstance(name, str):
                extracted_by_name.setdefault(name, []).append(type_param)

        def record_type_param(type_param: TypeParam) -> None:
            identity = type_param.typevar
            if identity in seen_identities:
                return
            seen_identities.add(identity)
            type_params.append(type_param)

        def record_from_resolved(resolved: Value, node: ast.AST) -> bool:
            found_type_param = False
            direct_type_param = make_type_param_from_value(
                resolved, visitor=self, node=node
            )
            if direct_type_param is not None:
                record_type_param(direct_type_param)
                found_type_param = True
            for extracted in iter_type_params_in_value(resolved):
                record_type_param(extracted)
                found_type_param = True
            if found_type_param:
                return True
            for subval in flatten_values(resolved, unwrap_annotated=True):
                identity = _type_param_identity(subval, self)
                if identity is None:
                    continue
                if identity in seen_identities:
                    return True
                if isinstance(subval, KnownValue) and is_typevarlike(subval.val):
                    seen_identities.add(identity)
                    type_params.append(
                        make_type_param(subval.val, visitor=self, node=node)
                    )
                return True
            return False

        for node, _ in _iter_loaded_name_nodes(value_node, allow_string_parse=True):
            resolved, _ = self.resolve_name(node, error_node=node, suppress_errors=True)
            if record_from_resolved(resolved, node):
                continue
            for type_param in extracted_by_name.get(node.id, ()):
                record_type_param(type_param)
                break
        for type_param in extracted_type_params:
            record_type_param(type_param)
        if owner is None:
            return tuple(type_params)
        return self.active_type_params.bind_all(
            type_params,
            owner,
            normalize_value=self._normalize_type_param_identities_in_value,
        ).type_params

    def _legacy_function_type_params_from_annotations(
        self,
        node: FunctionDefNode | ast.Lambda,
        params: Sequence[ParamInfo],
        return_annotation: Value | None,
        *,
        potential_function: object | None,
    ) -> tuple[Sequence[ParamInfo], Value | None, Sequence[TypeParam]]:
        if isinstance(node, ast.Lambda):
            return params, return_annotation, ()
        owner = self._function_owner_from_node(node, identity=potential_function)
        current_class_type_params = tuple(self.current_class_type_params or ())
        current_class_identities = {
            type_param.typevar for type_param in current_class_type_params
        }
        if current_class_type_params:
            current_class_type_param_set = set(current_class_type_params)
            for (
                identity,
                type_param,
            ) in self.active_type_params.current_pep695_type_params().items():
                if type_param in current_class_type_param_set:
                    current_class_identities.add(identity)
        raw_type_params: list[TypeParam] = []
        seen: set[object] = set()
        for param_info in params:
            for type_param in iter_type_params_in_value(param_info.param.annotation):
                if isinstance(type_param, TypeVarParam) and type_param.is_self:
                    continue
                if type_param.typevar in current_class_identities:
                    continue
                if type_param.owner is not None and type_param.owner != owner:
                    continue
                if type_param.typevar in seen:
                    continue
                seen.add(type_param.typevar)
                raw_type_params.append(type_param)
        if return_annotation is not None:
            for type_param in iter_type_params_in_value(return_annotation):
                if isinstance(type_param, TypeVarParam) and type_param.is_self:
                    continue
                if type_param.typevar in current_class_identities:
                    continue
                if type_param.owner is not None and type_param.owner != owner:
                    continue
                if type_param.typevar in seen:
                    continue
                seen.add(type_param.typevar)
                raw_type_params.append(type_param)
        if not raw_type_params:
            return params, return_annotation, ()
        binding_result = self.active_type_params.bind_all(
            raw_type_params,
            owner,
            normalize_value=self._normalize_type_param_identities_in_value,
        )
        bound_type_params = binding_result.type_params
        substitutions = binding_result.substitutions
        rebound_params = tuple(
            replace(
                param_info,
                param=replace(
                    param_info.param,
                    annotation=param_info.param.annotation.substitute_typevars(
                        substitutions
                    ),
                ),
            )
            for param_info in params
        )
        rebound_return = (
            None
            if return_annotation is None
            else return_annotation.substitute_typevars(substitutions)
        )
        return rebound_params, rebound_return, bound_type_params

    def _resolve_call_target_value(self, node: ast.expr) -> Value:
        if isinstance(node, ast.Name):
            resolved, _ = self.resolve_name(node, error_node=node, suppress_errors=True)
            return resolved
        if isinstance(node, ast.Attribute):
            root_value = self._resolve_call_target_value(node.value)
            if root_value is UNINITIALIZED_VALUE or any(
                subval is UNINITIALIZED_VALUE
                for subval in flatten_values(root_value, unwrap_annotated=True)
            ):
                return AnyValue(AnySource.inference)
            if isinstance(root_value, AnyValue) and root_value == AnyValue(
                AnySource.error
            ):
                return root_value
            resolved = self.get_attribute(Composite(root_value), node.attr, None)
            if resolved is UNINITIALIZED_VALUE:
                return AnyValue(AnySource.inference)
            return resolved
        return AnyValue(AnySource.inference)

    def _is_typealiastype_call(self, node: ast.Call) -> bool:
        return _is_typealiastype_value(self._resolve_call_target_value(node.func))

    def _extract_runtime_type_alias_type_params(
        self, node: ast.Call
    ) -> Sequence[TypeParam]:
        type_params_keyword = next(
            (keyword for keyword in node.keywords if keyword.arg == "type_params"), None
        )
        if type_params_keyword is None:
            return []
        if not isinstance(type_params_keyword.value, ast.Tuple):
            self._show_error_if_checking(
                type_params_keyword.value,
                "type_params argument to TypeAliasType must be a literal tuple",
                error_code=ErrorCode.invalid_type_alias,
            )
            return []
        params: list[TypeParam] = []
        for elt in type_params_keyword.value.elts:
            value = self.visit(elt)
            extracted = _type_param_value_from_value(value, self)
            if extracted is not None:
                params.append(extracted)
                continue
            self._show_error_if_checking(
                elt,
                "TypeAliasType type_params must contain only type parameters",
                error_code=ErrorCode.invalid_type_alias,
            )
        return params

    def _make_implicit_type_alias_assignment_value(
        self, node: ast.Assign
    ) -> tuple[str, TypeAliasValue] | None:
        if (
            len(node.targets) != 1
            or not isinstance(node.targets[0], ast.Name)
            or self.current_synthetic_typeddict is not None
            or self.current_enum_members is not None
            or self.scopes.scope_type()
            not in (ScopeType.module_scope, ScopeType.class_scope)
            or isinstance(node.value, ast.Call)
        ):
            return None
        if isinstance(node.value, ast.JoinedStr) or (
            isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
        ):
            return None
        target_name = node.targets[0].id
        if isinstance(node.value, ast.Name):
            resolved, _ = self.resolve_name(
                node.value, error_node=node.value, suppress_errors=True
            )
            if not _is_valid_implicit_type_alias_name_value(resolved):
                return None
        disallowed_type_params = (
            self._class_body_type_alias_disallowed_type_param_identities()
        )
        with self.catch_errors() as alias_errors:
            with (
                override(self, "in_annotation", True),
                override(self, "in_type_alias_definition", True),
                self.active_type_params.disallow(disallowed_type_params or ()),
            ):
                alias_expr = annotation_expr_from_ast(
                    node.value, visitor=self, suppress_errors=False
                )
                alias_type = alias_expr.to_value(
                    allow_qualifiers=True, allow_empty=True
                )
        invalid_annotation_errors = [
            caught
            for caught in alias_errors
            if caught["error_code"] == ErrorCode.invalid_annotation
        ]
        if invalid_annotation_errors:
            if alias_expr.qualifiers or _is_qualifier_like_implicit_type_alias_expr(
                node.value, self
            ):
                return None
            if (
                self._is_checking()
                and _looks_like_implicit_type_alias_expr(node.value)
                and _contains_implicit_type_alias_syntax(node.value)
                and _implicit_type_alias_expr_could_be_type(node.value, self)
            ):
                self.show_caught_errors(invalid_annotation_errors)
            return None
        if alias_expr.qualifiers:
            return None
        if isinstance(alias_type, InputSigValue):
            return None
        if _value_contains_self(alias_type):
            self._show_error_if_checking(
                node.value,
                self._self_error_message("cannot be used in type aliases"),
                error_code=ErrorCode.invalid_self_usage,
            )
            return None
        if isinstance(alias_type, AnyValue):
            if alias_type.source is not AnySource.explicit:
                return None
            if not _is_explicit_any_alias_expr(node.value):
                return None
        if isinstance(alias_type, SubclassValue):
            return None
        type_params = tuple(
            type_param
            for type_param in self._infer_type_alias_type_params(
                node.value, alias_type, owner=self._alias_owner_from_name(target_name)
            )
            if _is_valid_inferred_type_alias_type_param(type_param)
        )
        if not type_params and not isinstance(alias_type, TypeAliasValue):
            return None

        alias = TypeAlias(
            partial(
                self._evaluate_type_alias_node,
                node.value,
                suppress_errors=True,
                disallowed_type_param_identities=disallowed_type_params,
            ),
            lambda type_params=tuple(type_params): type_params,
        )
        return (
            target_name,
            TypeAliasValue(
                target_name,
                self.module.__name__ if self.module is not None else "",
                alias,
            ),
        )

    def _make_runtime_type_alias_assignment_value(
        self, node: ast.Assign
    ) -> Value | None:
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            return None
        if not isinstance(node.value, ast.Call) or not self._is_typealiastype_call(
            node.value
        ):
            return None
        value_node = _get_runtime_type_alias_value_node(node.value)
        if value_node is None:
            return None
        name = node.targets[0].id
        existing_value = self._get_local_object(name, node)
        runtime_existing = (
            existing_value.runtime_type
            if (isinstance(existing_value, SyntheticTypeFormValue))
            else existing_value
        )
        if isinstance(runtime_existing, KnownValue) and is_instance_of_typing_name(
            type(runtime_existing.val), "TypeAliasType"
        ):
            alias_obj = runtime_existing.val
        else:
            alias_obj = None
        alias_owner = self._alias_owner_from_name(name, identity=alias_obj)
        if self._is_collecting():
            self._record_type_alias_structure(name, node, value_node)
        type_params = self.active_type_params.bind_all(
            self._extract_runtime_type_alias_type_params(node.value),
            alias_owner,
            normalize_value=self._normalize_type_param_identities_in_value,
        ).type_params
        declared_type_params = list(type_params)
        if self.current_class_type_params is not None:
            declared_type_params.extend(self.current_class_type_params)
        declared_type_params = list(dict.fromkeys(declared_type_params))
        has_circular_definition = False
        if _runtime_type_alias_self_reference(value_node, name):
            has_circular_definition = True
        if self._type_alias_has_unguarded_cycle(name):
            has_circular_definition = True
        evaluated_value = annotation_expr_from_ast(
            value_node, visitor=self, suppress_errors=True
        ).to_value(allow_qualifiers=True, allow_empty=True)
        if self._is_checking():
            if _value_contains_self(evaluated_value):
                self._show_error_if_checking(
                    value_node,
                    self._self_error_message("cannot be used in type aliases"),
                    error_code=ErrorCode.invalid_self_usage,
                )
            if has_circular_definition:
                self._show_error_if_checking(
                    node,
                    f"Type alias {name} has a circular definition",
                    error_code=ErrorCode.invalid_type_alias,
                )
        legacy_type_param_ctx: AbstractContextManager[set[object] | None] = (
            contextlib.nullcontext(None)
        )
        if self._is_checking():
            if type_params:
                legacy_message = (
                    "Type alias cannot combine old-style TypeVar declarations"
                    " with type statement parameters"
                )
            else:
                legacy_message = (
                    "Type alias must declare type parameters in the type statement"
                )
            legacy_type_param_ctx = self.active_type_params.reject_legacy_type_params(
                legacy_message,
                error_code=ErrorCode.invalid_type_alias,
                include_active_pep695=False,
            )
        with (
            override(self, "in_annotation", True),
            override(self, "in_type_alias_definition", True),
            legacy_type_param_ctx as allowed_legacy_identities,
        ):
            if allowed_legacy_identities is not None:
                allowed_legacy_identities.update(
                    type_param.typevar for type_param in declared_type_params
                )
            annotation_expr_from_ast(
                value_node,
                visitor=self,
                suppress_errors=self._is_collecting() or has_circular_definition,
            )
        if has_circular_definition:
            evaluator = lambda: AnyValue(AnySource.error)
        else:
            evaluator = lambda value_node=value_node: self._evaluate_type_alias_node(
                value_node, suppress_errors=True
            )

        alias_root = TypeAliasValue(
            name,
            self.module.__name__ if self.module is not None else "",
            TypeAlias(evaluator, lambda: tuple(type_params)),
        )
        runtime_value = _runtime_value_for_pep695_alias(alias_root, alias_obj)
        return SyntheticTypeFormValue(alias_root, runtime_value, node.value)

    if sys.version_info >= (3, 12):

        def _pep695_type_param_expr_needs_string_forward_ref(
            self, node: ast.expr
        ) -> bool:
            root: ast.expr = node
            while isinstance(root, ast.Subscript):
                root = root.value
            while isinstance(root, ast.Attribute):
                root = root.value
            if not isinstance(root, ast.Name):
                return False
            resolved, _ = self.resolve_name(root, error_node=root, suppress_errors=True)
            return isinstance(resolved, AnyValue) and resolved.source is AnySource.error

        def _type_from_pep695_type_param_expr(
            self, node: ast.expr, *, suppress_errors: bool = False
        ) -> Value:
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                return type_from_value(
                    KnownValue(node.value), self, node, suppress_errors=True
                )
            if self._pep695_type_param_expr_needs_string_forward_ref(node):
                return type_from_value(
                    KnownValue(ast.unparse(node)), self, node, suppress_errors=True
                )
            with override(self, "_treat_type_param_names_as_types", True):
                value = self.visit(node)
            return type_from_value(value, self, node, suppress_errors=suppress_errors)

        def _paramspec_default_from_pep695_expr(self, node: ast.expr) -> Value:
            if isinstance(node, ast.Constant) and node.value is Ellipsis:
                return KnownValue(Ellipsis)
            if isinstance(node, ast.List):
                members: list[tuple[bool, Value]] = []
                for member_node in node.elts:
                    member = self._type_from_pep695_type_param_expr(
                        member_node, suppress_errors=True
                    )
                    if (
                        isinstance(member, AnyValue)
                        and member.source is AnySource.error
                    ) or has_invalid_typevar_default_kind(member):
                        self._show_error_if_checking(
                            member_node,
                            "Invalid type in ParamSpec default",
                            error_code=ErrorCode.invalid_type_parameter_default,
                        )
                        member = AnyValue(AnySource.error)
                    members.append((False, member))
                return SequenceValue(list, members)
            default = self._type_from_pep695_type_param_expr(node, suppress_errors=True)
            if isinstance(default, InputSigValue) and isinstance(
                default.input_sig, ParamSpecParam
            ):
                return default
            self._show_error_if_checking(
                node,
                "ParamSpec default must be a list of types, ellipsis, or ParamSpec",
                error_code=ErrorCode.invalid_type_parameter_default,
            )
            return AnyValue(AnySource.error)

        def _typevartuple_default_from_pep695_expr(self, node: ast.expr) -> Value:
            if not isinstance(node, ast.Starred):
                self._show_error_if_checking(
                    node,
                    "TypeVarTuple default must be an unpacked tuple or TypeVarTuple",
                    error_code=ErrorCode.invalid_type_parameter_default,
                )
                return AnyValue(AnySource.error)
            unpacked = self._type_from_pep695_type_param_expr(
                node.value, suppress_errors=True
            )
            members = (
                None
                if isinstance(unpacked, AnyValue) and unpacked.source is AnySource.error
                else get_typevartuple_members(unpacked)
            )
            if members is None:
                self._show_error_if_checking(
                    node,
                    "TypeVarTuple default must be an unpacked tuple or TypeVarTuple",
                    error_code=ErrorCode.invalid_type_parameter_default,
                )
                return AnyValue(AnySource.error)
            return TypeVarTupleBindingValue(tuple(members))

        def _pep695_type_param_expr_contains_type_param(self, node: ast.AST) -> bool:
            for subnode, _ in _iter_loaded_name_nodes(node):
                resolved, _ = self.resolve_name(
                    subnode, error_node=subnode, suppress_errors=True
                )
                if _type_param_identity(resolved, self) is not None:
                    return True
            return False

        def visit_TypeAlias(self, node: ast.TypeAlias) -> Value:
            assert isinstance(node.name, ast.Name)
            name = node.name.id
            if self._is_collecting():
                self._record_type_alias_structure(name, node, node.value)
            alias_val = self._get_local_object(name, node)
            alias_runtime = (
                alias_val.runtime_type
                if (isinstance(alias_val, SyntheticTypeFormValue))
                else alias_val
            )
            if isinstance(alias_runtime, KnownValue) and isinstance(
                alias_runtime.val, typing.TypeAliasType
            ):
                alias_obj = alias_runtime.val
            else:
                alias_obj = None
            type_param_values = []
            if self._is_checking() or alias_obj is not None:
                if self._type_alias_has_unguarded_cycle(name):
                    self._show_error_if_checking(
                        node,
                        f"Type alias {name} has a circular definition",
                        error_code=ErrorCode.invalid_type_alias,
                    )
                if node.type_params:
                    legacy_param_message = (
                        "Type alias cannot combine old-style TypeVar declarations"
                        " with type statement parameters"
                    )
                else:
                    legacy_param_message = (
                        "Type alias must declare type parameters in the type statement"
                    )
                with (
                    self.scopes.add_scope(
                        ScopeType.annotation_scope,
                        scope_node=node,
                        scope_object=alias_obj,
                    ),
                    self.active_type_params.push_scope(
                        self._alias_owner_from_name(name, identity=alias_obj)
                    ),
                    self.active_type_params.reject_legacy_type_params(
                        legacy_param_message,
                        error_code=ErrorCode.invalid_type_alias,
                        include_active_pep695=False,
                    ) as allowed_legacy_identities,
                ):
                    if node.type_params:
                        type_param_values = self.visit_type_param_values(
                            node.type_params,
                            legacy_allowed_identities=allowed_legacy_identities,
                        )
                        with (
                            self.scopes.add_scope(
                                ScopeType.annotation_scope,
                                scope_node=node,
                                scope_object=alias_obj,
                            ),
                            override(self, "in_annotation", True),
                            override(self, "in_type_alias_definition", True),
                        ):
                            value = self.visit(node.value)
                    else:
                        with (
                            override(self, "in_annotation", True),
                            override(self, "in_type_alias_definition", True),
                        ):
                            value = self.visit(node.value)
                if _value_contains_self(value):
                    self._show_error_if_checking(
                        node.value,
                        self._self_error_message("cannot be used in type aliases"),
                        error_code=ErrorCode.invalid_self_usage,
                    )
            else:
                value = None
            if value is not None:
                source = TypeAlias(
                    lambda: type_from_value(value, self, node),
                    lambda: tuple(type_param_values),
                )
                if alias_obj is not None:
                    self.checker.type_alias_sources[alias_obj] = source
                else:
                    alias_root = TypeAliasValue(
                        name,
                        self.module.__name__ if self.module is not None else "",
                        source,
                    )
                    alias_val = SyntheticTypeFormValue(
                        alias_root,
                        _runtime_value_for_pep695_alias(alias_root, alias_obj),
                        node.value,
                    )
            elif alias_obj is None:
                alias_val = AnyValue(AnySource.inference)
            set_value, _ = self._set_name_in_scope(name, node, alias_val)
            return set_value

        def _get_runtime_type_param_for_current_scope(
            self, name: str, *, expected_kind: str
        ) -> object | None:
            scope_object = self.scopes.current_scope().scope_object
            runtime_type_params = safe_getattr(scope_object, "__type_params__", ())
            for runtime_type_param in runtime_type_params:
                if (
                    safe_getattr(runtime_type_param, "__name__", None) == name
                    and type(runtime_type_param).__name__ == expected_kind
                ):
                    return runtime_type_param
            return None

        def visit_TypeVar(self, node: ast.TypeVar) -> Value:
            owner = self.active_type_params.current_owner()
            bound = constraints = default = None
            if node.bound is not None:
                if isinstance(node.bound, ast.Tuple):
                    constraints = [
                        self._type_from_pep695_type_param_expr(elt)
                        for elt in node.bound.elts
                    ]
                    if len(constraints) < 2:
                        self._show_error_if_checking(
                            node.bound,
                            "TypeVar constraints must contain at least two types",
                            error_code=ErrorCode.invalid_annotation,
                        )
                    for elt, constraint in zip(node.bound.elts, constraints):
                        message = self._typevar_invalid_bound_message(
                            constraint, is_constraint=True
                        )
                        if (
                            message is None
                            and self._pep695_type_param_expr_contains_type_param(elt)
                        ):
                            message = "TypeVar constraint cannot be parameterized by type variables"
                        if message is not None:
                            self._show_error_if_checking(
                                elt, message, error_code=ErrorCode.invalid_annotation
                            )
                else:
                    bound = self._type_from_pep695_type_param_expr(node.bound)
                    message = self._typevar_invalid_bound_message(bound)
                    if (
                        message is None
                        and self._pep695_type_param_expr_contains_type_param(node.bound)
                    ):
                        message = (
                            "TypeVar bound cannot be parameterized by type variables"
                        )
                    if message is not None:
                        self._show_error_if_checking(
                            node.bound, message, error_code=ErrorCode.invalid_annotation
                        )
            if sys.version_info >= (3, 13):
                if node.default_value is not None:
                    default = self._type_from_pep695_type_param_expr(
                        node.default_value, suppress_errors=True
                    )
                    if (
                        isinstance(default, AnyValue)
                        and default.source is AnySource.error
                    ) or has_invalid_typevar_default_kind(default):
                        self._show_error_if_checking(
                            node.default_value,
                            "TypeVar default must be a type or TypeVar",
                            error_code=ErrorCode.invalid_type_parameter_default,
                        )
                        default = AnyValue(AnySource.error)
            maybe_runtime_typevar = self._get_runtime_type_param_for_current_scope(
                node.name, expected_kind="TypeVar"
            )
            if maybe_runtime_typevar is None:
                tv = typing.cast(Any, TypeVar(node.name))
            else:
                tv = typing.cast(Any, maybe_runtime_typevar)
            typevar = TypeVarValue(
                TypeVarParam(
                    tv,
                    owner=owner,
                    bound=bound,
                    constraints=tuple(constraints) if constraints is not None else (),
                    default=default if default is not None else None,
                    variance=Variance.INFERRED,
                )
            )
            self._check_typevar_default_constraints(typevar, node)
            self._set_name_in_scope(node.name, node, typevar)
            return typevar

        def visit_ParamSpec(self, node: ast.ParamSpec) -> Value:
            owner = self.active_type_params.current_owner()
            default = None
            if sys.version_info >= (3, 13) and node.default_value is not None:
                default = self._paramspec_default_from_pep695_expr(node.default_value)
            maybe_runtime_param_spec = self._get_runtime_type_param_for_current_scope(
                node.name, expected_kind="ParamSpec"
            )
            if maybe_runtime_param_spec is None:
                ps = typing.ParamSpec(node.name)
            else:
                ps = typing.cast(Any, maybe_runtime_param_spec)
            typevar = InputSigValue(
                ParamSpecParam(
                    ps, owner=owner, default=default, variance=Variance.INFERRED
                )
            )
            self._set_name_in_scope(node.name, node, typevar)
            return typevar

        def visit_TypeVarTuple(self, node: ast.TypeVarTuple) -> Value:
            owner = self.active_type_params.current_owner()
            default = None
            if sys.version_info >= (3, 13) and node.default_value is not None:
                default = self._typevartuple_default_from_pep695_expr(
                    node.default_value
                )
            maybe_runtime_typevar_tuple = (
                self._get_runtime_type_param_for_current_scope(
                    node.name, expected_kind="TypeVarTuple"
                )
            )
            if maybe_runtime_typevar_tuple is None:
                tv = typing.cast(Any, getattr(typing, "TypeVarTuple"))(node.name)
            else:
                tv = typing.cast(Any, maybe_runtime_typevar_tuple)
            typevar = TypeVarTupleValue(
                TypeVarTupleParam(
                    tv, owner=owner, default=default, variance=Variance.INFERRED
                )
            )
            self._set_name_in_scope(node.name, node, typevar)
            return typevar

    def visit_Name(self, node: ast.Name, force_read: bool = False) -> Value:
        return self.composite_from_name(node, force_read=force_read).value

    def composite_from_name(
        self, node: ast.Name, force_read: bool = False
    ) -> Composite:
        if force_read or self._is_read_ctx(node.ctx):
            self.yield_checker.record_usage(node.id, node)
            value, origin = self.resolve_name(node)
            varname_value = self.checker.maybe_get_variable_name_value(node.id)
            if varname_value is not None and self._should_use_varname_value(value):
                value = varname_value
            self.check_deprecation(node, value)
            return Composite(value, VarnameWithOrigin(node.id, origin), node)
        elif self._is_write_ctx(node.ctx):
            if self._name_node_to_statement is not None:
                statement = self.node_context.nearest_enclosing(
                    (ast.stmt, ast.comprehension)
                )
                self._name_node_to_statement[node] = statement

            value = self.being_assigned
            if (
                value is None
                and self.scopes.current_scope().scope_type == ScopeType.class_scope
                and self.ann_assign_type is not None
            ):
                ann_assign_type, _ = self.ann_assign_type
                if ann_assign_type is not None:
                    value = ann_assign_type
            if value is not None:
                self.yield_checker.record_assignment(node.id)
            value, origin = self._set_name_in_scope(node.id, node, value=value)
            varname = VarnameWithOrigin(node.id, origin)
            constraint = Constraint(varname, ConstraintType.is_truthy, True, None)
            value = annotate_with_constraint(value, constraint)
            return Composite(value, varname, node)
        else:
            # not sure when (if ever) the other contexts can happen
            self.show_error(node, f"Bad context: {node.ctx}", ErrorCode.unexpected_node)
            return Composite(AnyValue(AnySource.error), None, node)

    def visit_Starred(self, node: ast.Starred) -> Value:
        val = self.visit(node.value)
        return PartialValue(
            PartialValueOperation.UNPACK, val, node, (), AnyValue(AnySource.inference)
        )

    def visit_arg(self, node: ast.arg) -> None:
        self.yield_checker.record_assignment(node.arg)
        # it's none only for AnnAssign nodes without a value
        assert self.being_assigned is not None, "should not happen"
        self._set_name_in_scope(node.arg, node, value=self.being_assigned)

    def _should_use_varname_value(self, value: Value) -> bool:
        """Returns whether a value should be replaced with VariableNameValue.

        VariableNameValues are used for things like uids that are represented as integers, but
        in places where we don't necessarily have precise annotations. Therefore, we replace
        only AnyValue.

        """
        return (
            isinstance(value, AnyValue) and value.source is not AnySource.variable_name
        )

    def visit_Subscript(self, node: ast.Subscript) -> Value:
        return self.composite_from_subscript(node).value

    def composite_from_subscript(self, node: ast.Subscript) -> Composite:
        if self.annotate and not hasattr(node, "inferred_value"):
            set_inferred_value(node, AnyValue(AnySource.inference))
        root_composite = self.composite_from_node(node.value)
        index_composite = self._composite_from_subscript_index(
            node.value, node.slice, root_composite.value
        )
        index = index_composite.value
        self.check_for_missing_generic_params(node.slice, index)
        if (
            root_composite.varname is not None
            and isinstance(index, KnownValue)
            and is_hashable(index.val)
        ):
            varname = self._extend_composite(root_composite, index, node)
        else:
            varname = None
        if isinstance(root_composite.value, MultiValuedValue):
            values = [
                self._composite_from_subscript_no_mvv(
                    node,
                    Composite(val, root_composite.varname, root_composite.node),
                    index_composite,
                    varname,
                )
                for val in root_composite.value.vals
            ]
            return_value = unite_values(*values)
        else:
            return_value = self._composite_from_subscript_no_mvv(
                node, root_composite, index_composite, varname
            )
        composite = Composite(return_value, varname, node)
        if self.annotate:
            set_inferred_value(node, composite.value)
        return composite

    def _composite_from_subscript_index(
        self, root_node: ast.expr, slice_node: ast.expr, root_value: Value
    ) -> Composite:
        if not self.active_type_params.has_variance_collection():
            return self.composite_from_node(slice_node)
        arg_polarities = self._get_subscript_argument_polarities(
            root_node, root_value, slice_node
        )
        if arg_polarities is None:
            return self.composite_from_node(slice_node)
        if isinstance(slice_node, ast.Tuple):
            with self.active_type_params.push_subscript_arg_polarities(arg_polarities):
                return self.composite_from_node(slice_node)
        if len(arg_polarities) != 1:
            return self.composite_from_node(slice_node)
        polarity, _ = arg_polarities[0]
        with self.active_type_params.compose_variance(polarity):
            return self.composite_from_node(slice_node)

    def _get_subscript_argument_polarities(
        self, root_node: ast.expr, root_value: Value, slice_node: ast.expr
    ) -> Sequence[tuple[int, bool]] | None:
        callable_polarities = self._get_callable_subscript_argument_polarities(
            root_value, slice_node
        )
        if callable_polarities is not None:
            return callable_polarities
        type_params = self._type_params_for_variance_root(
            root_node, root_value, slice_node
        )
        if type_params is None:
            return None
        return [
            (_variance_to_observed_polarity(type_param.variance), False)
            for type_param in type_params
        ]

    def _get_callable_subscript_argument_polarities(
        self, root_value: Value, slice_node: ast.expr
    ) -> Sequence[tuple[int, bool]] | None:
        root_value = replace_fallback(root_value)
        candidate: object | None = None
        if isinstance(root_value, KnownValue):
            candidate = root_value.val
        elif isinstance(root_value, TypedValue):
            candidate = root_value.typ
        elif isinstance(root_value, GenericValue):
            candidate = root_value.typ
        if candidate is None:
            return None
        if not (
            is_typing_name(candidate, "Callable")
            or candidate is collections.abc.Callable
        ):
            return None
        elements = (
            list(slice_node.elts) if isinstance(slice_node, ast.Tuple) else [slice_node]
        )
        if len(elements) != 2:
            return None
        return [(-1, True), (1, False)]

    def _type_params_for_variance_root(
        self,
        root_node: ast.expr,
        root_value: Value,
        slice_node: ast.expr,
        *,
        allow_ast_fallback: bool = True,
    ) -> Sequence[TypeParam] | None:
        arity = len(slice_node.elts) if isinstance(slice_node, ast.Tuple) else 1
        if (
            isinstance(root_value, PartialValue)
            and root_value.operation is PartialValueOperation.SUBSCRIPT
        ):
            return self._type_params_for_variance_root(
                root_node,
                root_value.root,
                slice_node,
                allow_ast_fallback=allow_ast_fallback,
            )
        if isinstance(root_value, TypeAliasValue):
            type_params = root_value.alias.get_type_params()
            return type_params if len(type_params) == arity else None
        candidate = replace_fallback(root_value)
        if isinstance(candidate, SubclassValue):
            return self._type_params_for_variance_root(
                root_node,
                candidate.typ,
                slice_node,
                allow_ast_fallback=allow_ast_fallback,
            )
        class_key = self._type_parameter_class_key(candidate)
        if class_key is not None:
            type_params = self._type_params_for_variance_class_key(class_key, arity)
            if type_params is not None:
                return type_params
        if isinstance(root_node, ast.Name):
            synthetic_name = self._get_referenced_synthetic_class_fq_name(root_node.id)
            type_params = self._type_params_for_variance_class_key(
                class_owner_from_key(synthetic_name), arity
            )
            if type_params is not None:
                return type_params
        if allow_ast_fallback:
            fallback_root_value = value_from_ast(
                root_node, visitor=self, error_on_unrecognized=False
            )
            if fallback_root_value != root_value:
                return self._type_params_for_variance_root(
                    root_node, fallback_root_value, slice_node, allow_ast_fallback=False
                )
        return None

    def _composite_from_subscript_no_mvv(
        self,
        node: ast.Subscript,
        root_composite: Composite,
        index_composite: Composite,
        composite_var: VarnameWithOrigin | None,
    ) -> Value:
        value = root_composite.value
        index = index_composite.value
        if (
            isinstance(index, (InputSigValue, TypeVarTupleBindingValue))
            or isinstance(value, IntersectionValue)
            or not TypedValue(slice).is_assignable(index, self)
        ):
            value = self._maybe_replace_tuple_subtype_with_tuple_sequence(value)
        root_composite = Composite(value, root_composite.varname, root_composite.node)

        if isinstance(node.ctx, ast.Store):
            if self.ann_assign_type is not None:
                self._show_error_if_checking(
                    node, error_code=ErrorCode.invalid_annotated_assignment
                )
            if self.being_assigned is None:
                assert (
                    self.ann_assign_type is not None
                ), "should only happen in AnnAssign"
                return AnyValue(AnySource.inference)
            if (
                composite_var is not None
                and self.scopes.scope_type() == ScopeType.function_scope
            ):
                self.scopes.set(
                    composite_var.get_varname(), self.being_assigned, node, self.state
                )
            self._check_dunder_call(
                node.value,
                root_composite,
                "__setitem__",
                [index_composite, Composite(self.being_assigned, None, node)],
            )
            return self.being_assigned
        elif isinstance(node.ctx, ast.Load):
            if value == KnownValue(type):
                # "type[int]" is legal, but neither
                # type.__getitem__ nor type.__class_getitem__ exists at runtime. Support
                # it directly instead.
                if isinstance(index, KnownValue):
                    return_value = KnownValue(type[index.val])
                else:
                    return_value = PartialValue(
                        PartialValueOperation.SUBSCRIPT,
                        value,
                        node,
                        (index,),
                        TypedValue(types.GenericAlias),
                    )
            else:
                stripped_value = _strip_predicate_intersection(value)
                stripped_root = (
                    root_composite
                    if stripped_value is value
                    else Composite(
                        stripped_value, root_composite.varname, root_composite.node
                    )
                )
                runtime_type_alias: Value | None = None
                if not self.in_annotation:
                    runtime_type_alias = self._get_value_position_type_alias_symbol(
                        stripped_root, node.value
                    )
                if runtime_type_alias is not None:
                    # Value-position specialization of a declared type alias should
                    # use the recorded alias metadata rather than the raw runtime
                    # GenericAlias object, which may not support further specialization.
                    annotation_ctx = DefaultContext(visitor=self, node=node)
                    members = self._maybe_unpack_tuple(index, node)
                    if isinstance(
                        runtime_type_alias, SyntheticTypeFormValue
                    ) and isinstance(runtime_type_alias.inner_type, TypeAliasValue):
                        new_alias = specialize_type_alias_value(
                            runtime_type_alias.inner_type,
                            members,
                            annotation_ctx,
                            node=node,
                        )
                        new_runtime_type = self._composite_from_subscript_no_mvv(
                            node,
                            Composite(runtime_type_alias.runtime_type, None, None),
                            index_composite,
                            None,
                        )
                        return SyntheticTypeFormValue(new_alias, new_runtime_type, node)
                    assert isinstance(runtime_type_alias, TypeAliasValue)
                    return specialize_type_alias_value(
                        runtime_type_alias, members, annotation_ctx, node=node
                    )
                should_use_static_annotation_subscript = self.in_annotation and (
                    get_type_alias_root(stripped_root.value) is not None
                    or (
                        self.module is None
                        and _should_use_static_annotation_subscript_on_import_failure(
                            stripped_root.value
                        )
                    )
                    or (
                        isinstance(stripped_root.value, KnownValue)
                        and (
                            is_typing_name(stripped_root.value.val, "TypeAliasType")
                            or is_instance_of_typing_name(
                                stripped_root.value.val, "TypeAliasType"
                            )
                        )
                    )
                    or (
                        isinstance(stripped_root.value, KnownValue)
                        and is_typing_name(stripped_root.value.val, "Literal")
                        and not _is_runtime_literal_index(index)
                    )
                    or (
                        isinstance(stripped_root.value, KnownValue)
                        and isinstance(stripped_root.value.val, type)
                        and not is_typeddict(stripped_root.value.val)
                        and bool(
                            type_params := self.checker.get_type_parameters(
                                stripped_root.value.val
                            )
                        )
                        and not (
                            len(type_params) == 1
                            and isinstance(type_params[0], ParamSpecParam)
                        )
                    )
                    or (
                        isinstance(stripped_root.value, SyntheticClassObjectValue)
                        and type(stripped_root.value.class_type) is TypedValue
                        and self._is_local_synthetic_class_key(
                            stripped_root.value.class_type.typ
                        )
                        and bool(
                            type_params := self.checker.get_type_parameters(
                                stripped_root.value.class_type.typ
                            )
                        )
                        and not (
                            len(type_params) == 1
                            and isinstance(type_params[0], ParamSpecParam)
                        )
                    )
                    or (
                        isinstance(stripped_root.value, SyntheticClassObjectValue)
                        and isinstance(stripped_root.value.class_type, TypedDictValue)
                        and stripped_root.value.class_key is not None
                        and bool(
                            type_params := self.checker.get_type_parameters(
                                stripped_root.value.class_key
                            )
                        )
                        and not (
                            len(type_params) == 1
                            and isinstance(type_params[0], ParamSpecParam)
                        )
                    )
                    or _contains_unpack_annotation_value(index)
                    or not _is_runtime_literal_index(index)
                    or (
                        isinstance(index, KnownValue)
                        and index.val == ()
                        and self._has_single_typevartuple_parameter(stripped_root.value)
                    )
                    or _should_use_static_annotation_subscript(stripped_root.value)
                )
                # Recursive aliases without runtime objects can still be
                # inference Any while their source is being checked. Preserve
                # that uncertainty rather than constructing an invalid annotation.
                if (
                    should_use_static_annotation_subscript
                    and self.in_type_alias_definition
                    and stripped_root.value == AnyValue(AnySource.inference)
                ):
                    return stripped_root.value
                if should_use_static_annotation_subscript:
                    return_value = PartialValue(
                        PartialValueOperation.SUBSCRIPT,
                        stripped_root.value,
                        node,
                        self._maybe_unpack_tuple(index, node),
                        TypedValue(types.GenericAlias),
                    )
                else:
                    synthetic_subscript = self._maybe_subscript_synthetic_class(
                        stripped_root.value, index, node
                    )
                    if synthetic_subscript is not None:
                        return_value = synthetic_subscript
                    else:
                        runtime_class_getitem: Value | None = None
                        if runtime_class_getitem is not None:
                            return_value = self.check_call(
                                node.value,
                                runtime_class_getitem,
                                [index_composite],
                                allow_call=True,
                            )
                        else:
                            with self.catch_errors():
                                getitem = self._get_dunder(
                                    node.value, stripped_root, "__getitem__"
                                )
                            if getitem is not UNINITIALIZED_VALUE:
                                resolved_getitem = replace_fallback(getitem)
                                if (
                                    isinstance(resolved_getitem, KnownValue)
                                    and safe_getattr(
                                        resolved_getitem.val, "__self__", None
                                    )
                                    is not None
                                ) or isinstance(getitem, UnboundMethodValue):
                                    call_args = [index_composite]
                                else:
                                    call_args = [stripped_root, index_composite]
                                return_value = self.check_call(
                                    node.value, getitem, call_args, allow_call=True
                                )
                            else:
                                # If there was no __getitem__, try __class_getitem__ in 3.7+
                                cgi = self.get_attribute(
                                    Composite(stripped_root.value),
                                    "__class_getitem__",
                                    node.value,
                                )
                                if cgi is UNINITIALIZED_VALUE:
                                    self._show_error_if_checking(
                                        node,
                                        f"Object {value} does not support subscripting",
                                        error_code=ErrorCode.unsupported_operation,
                                    )
                                    return_value = AnyValue(AnySource.error)
                                else:
                                    runtime_return_value = self.check_call(
                                        node.value,
                                        cgi,
                                        [index_composite],
                                        allow_call=True,
                                    )
                                    if isinstance(runtime_return_value, KnownValue):
                                        return_value = runtime_return_value
                                    else:
                                        return_value = PartialValue(
                                            PartialValueOperation.SUBSCRIPT,
                                            value,
                                            node,
                                            self._maybe_unpack_tuple(index),
                                            runtime_return_value,
                                        )

                if (
                    self._should_use_varname_value(return_value)
                    and isinstance(index, KnownValue)
                    and isinstance(index.val, str)
                ):
                    varname_value = self.checker.maybe_get_variable_name_value(
                        index.val
                    )
                    if varname_value is not None:
                        return_value = varname_value

            if (
                composite_var is not None
                and self.scopes.scope_type() == ScopeType.function_scope
            ):
                local_value = self._get_composite(
                    composite_var.get_varname(), node, return_value
                )
                if local_value is not UNINITIALIZED_VALUE:
                    return_value = local_value
            return return_value
        elif isinstance(node.ctx, ast.Del):
            result, _ = self._check_dunder_call(
                node.value, root_composite, "__delitem__", [index_composite]
            )
            return result
        else:
            self.show_error(
                node,
                f"Unexpected subscript context: {node.ctx}",
                ErrorCode.unexpected_node,
            )
            return AnyValue(AnySource.error)

    def _maybe_unpack_tuple(
        self, value: Value, node: ast.AST | None = None
    ) -> tuple[Value, ...]:
        if isinstance(value, SequenceValue) and value.typ is tuple:
            members = value.get_member_sequence()
            if members is not None:
                return tuple(members)
            if node is not None and self.in_annotation:
                unpacked_members = []
                for is_many, member in value.members:
                    if is_many:
                        unpacked_members.append(
                            PartialValue(
                                PartialValueOperation.UNPACK,
                                member,
                                node,
                                (),
                                AnyValue(AnySource.inference),
                            )
                        )
                    else:
                        unpacked_members.append(member)
                return tuple(unpacked_members)
            return (AnyValue(AnySource.inference),)
        elif isinstance(value, KnownValue) and isinstance(value.val, tuple):
            return tuple(KnownValue(member) for member in value.val)
        return (value,)

    def _has_single_typevartuple_parameter(self, value: Value) -> bool:
        class_key = self._type_parameter_class_key(value)
        if class_key is None:
            return False
        type_parameters = self.make_type_object(class_key).get_declared_type_params()
        return len(type_parameters) == 1 and isinstance(
            type_parameters[0], TypeVarTupleParam
        )

    def _maybe_subscript_synthetic_class(
        self, value: Value, index: Value, node: ast.Subscript
    ) -> Value | None:
        if isinstance(value, GenericValue) and value.typ is not type:
            # Generic instances should use __getitem__; this path is for class
            # specialization (C[T]).
            return None

        def _normalize_member(member: Value) -> Value:
            if (
                isinstance(member, PartialValue)
                and member.operation is PartialValueOperation.UNPACK
            ):
                unpacked = _normalize_member(member.root)
                unpacked_members = get_typevartuple_members(unpacked)
                if unpacked_members is not None:
                    return TypeVarTupleBindingValue(unpacked_members)
            normalized = type_from_value(member, self, node, suppress_errors=True)
            if (
                isinstance(normalized, AnyValue)
                and normalized.source is AnySource.error
            ):
                sequence_normalized = replace_known_sequence_value(member)
                if sequence_normalized != member:
                    return sequence_normalized
                if isinstance(member, TypedValue):
                    return member
            return normalized

        synthetic_typ: ClassKey
        root_for_partial: Value
        if isinstance(value, KnownValue) and isinstance(value.val, type):
            if is_typeddict(value.val):
                return None
            synthetic_class = self.checker.get_synthetic_class(value.val)
            if synthetic_class is None:
                return None
            synthetic_typ = synthetic_class.class_type.typ
            root_for_partial = synthetic_class
        elif isinstance(value, SyntheticClassObjectValue):
            if type(value.class_type) is not TypedValue:
                return None
            synthetic_typ = value.class_type.typ
            root_for_partial = value
        else:
            return None

        members = self._maybe_unpack_tuple(index)
        normalized_members_list = [_normalize_member(member) for member in members]
        slice_nodes = (
            list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
        )
        if len(slice_nodes) == len(normalized_members_list):
            for i, slice_member in enumerate(slice_nodes):
                if not isinstance(slice_member, ast.Starred):
                    continue
                unpacked = normalized_members_list[i]
                if (
                    isinstance(unpacked, TypeVarTupleBindingValue)
                    and len(unpacked.binding) == 1
                    and not unpacked.binding[0][0]
                ):
                    unpacked = unpacked.binding[0][1]
                unpacked_members = get_typevartuple_members(unpacked)
                if unpacked_members is not None:
                    normalized_members_list[i] = TypeVarTupleBindingValue(
                        unpacked_members
                    )
        normalized_members = tuple(normalized_members_list)
        tobj = self.checker.make_type_object(synthetic_typ)
        type_parameters = tobj.get_declared_type_params()
        has_explicit_class_getitem = "__class_getitem__" in tobj.get_declared_symbols()
        if (
            not type_parameters
            and not has_explicit_class_getitem
            and self._is_enum_class_key(synthetic_typ)
        ):
            return None
        if type_parameters:
            normalized_members = tuple(
                normalize_paramspec_generic_args(
                    type_parameters, list(normalized_members), self, node=node
                )
            )
        if (
            not type_parameters
            and normalized_members
            and not has_explicit_class_getitem
        ):
            meta_getitem = tobj.get_attribute(
                "__getitem__",
                AttributePolicy(
                    receiver=value,
                    on_class=True,
                    is_special_lookup=True,
                    visitor=self,
                    node=node,
                ),
            )
            if meta_getitem is not None:
                synthetic_class = self.checker.get_synthetic_class(synthetic_typ)
                if synthetic_class is not None:
                    return self.check_call(
                        node, meta_getitem.value, [Composite(index, None, node)]
                    )
            self._show_error_if_checking(
                node,
                f"{stringify_object(synthetic_typ)} cannot be further subscripted",
                error_code=ErrorCode.invalid_specialization,
            )
            return AnyValue(AnySource.error)
        variadic_type_param_indexes = [
            i
            for i, type_param in enumerate(type_parameters)
            if isinstance(type_param, TypeVarTupleParam)
        ]
        if len(variadic_type_param_indexes) > 1:
            return None
        expected_len: int | None
        minimum_required_len = sum(
            1
            for i, type_param in enumerate(type_parameters)
            if i not in variadic_type_param_indexes and type_param.default is None
        )
        if variadic_type_param_indexes:
            # A TypeVarTuple can absorb any number of type arguments.
            expected_len = len(type_parameters) - 1
            is_valid_type_arg_count = len(normalized_members) >= minimum_required_len
        else:
            expected_len = len(type_parameters)
            is_valid_type_arg_count = (
                minimum_required_len <= len(normalized_members) <= expected_len
            )

        if type_parameters and not is_valid_type_arg_count:
            if variadic_type_param_indexes:
                expected_type_arg_message = (
                    f"Expected at least {minimum_required_len} type arguments for "
                    f"{stringify_object(synthetic_typ)}"
                )
            else:
                if len(normalized_members) < minimum_required_len:
                    expected_type_arg_message = (
                        f"Expected at least {minimum_required_len} type arguments for "
                        f"{stringify_object(synthetic_typ)}"
                    )
                elif minimum_required_len == expected_len:
                    expected_type_arg_message = (
                        f"Expected {expected_len} type arguments for "
                        f"{stringify_object(synthetic_typ)}"
                    )
                else:
                    expected_type_arg_message = (
                        f"Expected at most {expected_len} type arguments for "
                        f"{stringify_object(synthetic_typ)}"
                    )
            self._show_error_if_checking(
                node,
                expected_type_arg_message,
                error_code=ErrorCode.invalid_specialization,
            )
            return AnyValue(AnySource.error)
        return PartialValue(
            PartialValueOperation.SUBSCRIPT,
            root_for_partial,
            node,
            members,
            TypedValue(types.GenericAlias),
        )

    def _get_value_position_type_alias_symbol(
        self, root_composite: Composite, node: ast.expr
    ) -> Value | None:
        # Only the alias symbol itself should preserve type-alias specialization
        # behavior in value position. Ordinary values annotated with an alias type
        # should behave like their underlying runtime values.
        if _is_type_alias_specialization_symbol_composite(root_composite):
            return root_composite.value
        return None

    def _get_dunder(
        self, node: ast.AST | None, callee: Composite | Value, method_name: str
    ) -> Value:
        callee_composite = (
            callee if isinstance(callee, Composite) else Composite(callee)
        )
        callee_val = callee_composite.value
        synthetic_lookup_val = callee_val
        resolved_self_value = callee_val
        if isinstance(callee_val, TypeVarValue):
            fallback_value = callee_val.get_fallback_value()
            fallback_lookup_val = fallback_value.get_type_value(self)
            if (
                callee_val.typevar_param.bound is None
                and not callee_val.typevar_param.constraints
            ):
                resolved_self_value = fallback_lookup_val
        elif isinstance(callee_val, TypedValue):
            fallback_lookup_val = SubclassValue.make(callee_val)
        elif isinstance(callee_val, KnownValueWithTypeVars):
            fallback_lookup_val = callee_val
        else:
            fallback_lookup_val = callee_val.get_type_value(self)
        if isinstance(synthetic_lookup_val, TypedValue) and isinstance(
            synthetic_lookup_val.typ, ClassOwner
        ):
            synthetic_class = self.checker.get_synthetic_class(synthetic_lookup_val.typ)
            if synthetic_class is not None:
                method_object = self.get_attribute(
                    Composite(synthetic_class),
                    method_name,
                    node,
                    ignore_none=self.options.get_value_for(IgnoreNoneAttributes),
                    record_reads=False,
                    self_value=callee_val,
                )
                if method_object is not UNINITIALIZED_VALUE:
                    synthetic_typevars = self._get_synthetic_instance_typevars(
                        synthetic_lookup_val
                    )
                    if synthetic_typevars:
                        method_object = method_object.substitute_typevars(
                            synthetic_typevars
                        )
                    return method_object

        method_object = self.get_attribute(
            Composite(
                fallback_lookup_val, callee_composite.varname, callee_composite.node
            ),
            method_name,
            node,
            ignore_none=self.options.get_value_for(IgnoreNoneAttributes),
            record_reads=False,
            self_value=resolved_self_value,
        )
        if method_object is UNINITIALIZED_VALUE:
            self.show_error(
                node,
                f"Object of type {callee_val} does not support {method_name!r}",
                error_code=ErrorCode.unsupported_operation,
            )
        return method_object

    def _get_synthetic_instance_typevars(self, value: TypedValue) -> TypeVarMap:
        if not isinstance(value.typ, ClassOwner):
            return TypeVarMap()
        if not isinstance(value, GenericValue):
            return TypeVarMap()
        generic_args = value.args
        declared_type_params = self.checker.get_type_parameters(value.typ)
        if not declared_type_params:
            return TypeVarMap()
        substitutions = TypeVarMap()
        for type_param, generic_arg in zip(declared_type_params, generic_args):
            substitutions = substitutions.with_value(type_param, generic_arg)
        return substitutions

    def _check_dunder_call_or_catch(
        self,
        node: ast.AST,
        callee_composite: Composite,
        method_name: str,
        args: Iterable[Composite],
        allow_call: bool = False,
    ) -> Value | list[node_visitor.Error]:
        """Use this for checking a dunder call that may fall back to another.

        There are three cases:
        - The dunder does not exist. We want to defer the error, in case the fallback
          exists.
        - The dunder exists and the call typechecks. We want to return its result.
        - The dunder exists, but the call doesn't typecheck. We want to show the error
          immediately and return Any.

        """
        with self.catch_errors() as errors:
            result, exists = self._check_dunder_call(
                node, callee_composite, method_name, args, allow_call=allow_call
            )
        if not errors:
            return result
        elif exists:
            # Inplace method exists, but it doesn't accept these arguments
            self.show_caught_errors(errors)
            return result
        else:
            return errors

    def _check_dunder_call(
        self,
        node: ast.AST | None,
        callee_composite: Composite,
        method_name: str,
        args: Iterable[Composite],
        allow_call: bool = False,
    ) -> tuple[Value, bool]:
        val = replace_fallback(callee_composite.value)
        if isinstance(val, MultiValuedValue):
            composites = [
                Composite(subval, callee_composite.varname, callee_composite.node)
                for subval in val.vals
            ]
            with override(self, "in_union_decomposition", True):
                values_and_exists = [
                    self._check_dunder_call_no_mvv(
                        node, composite, method_name, args, allow_call
                    )
                    for composite in composites
                ]
            values = [value for value, _ in values_and_exists]
            # TODO: We should do something more complex when unions are involved.
            exists = all(exists for _, exists in values_and_exists)
            return (
                unite_and_simplify(
                    *values, limit=self.options.get_value_for(UnionSimplificationLimit)
                ),
                exists,
            )
        return self._check_dunder_call_no_mvv(
            node, callee_composite, method_name, args, allow_call
        )

    def _check_dunder_call_no_mvv(
        self,
        node: ast.AST | None,
        callee_composite: Composite,
        method_name: str,
        args: Iterable[Composite],
        allow_call: bool = False,
    ) -> tuple[Value, bool]:
        stripped_value = _strip_predicate_intersection(callee_composite.value)
        stripped_callee = (
            callee_composite
            if stripped_value is callee_composite.value
            else Composite(
                stripped_value, callee_composite.varname, callee_composite.node
            )
        )
        method_object = self._get_dunder(node, stripped_callee, method_name)
        if method_object is UNINITIALIZED_VALUE:
            return AnyValue(AnySource.error), False
        with override(self, "caught_errors", None):
            self.check_deprecation(node, method_object)
        resolved_method = replace_fallback(method_object)
        call_args: list[Composite]
        if (
            (
                isinstance(resolved_method, KnownValue)
                and safe_getattr(resolved_method.val, "__self__", None) is not None
            )
            or (
                isinstance(stripped_callee.value, KnownValueWithTypeVars)
                and not isinstance(method_object, UnboundMethodValue)
            )
            or isinstance(method_object, UnboundMethodValue)
        ):
            call_args = list(args)
        else:
            call_args = [stripped_callee, *args]
        return_value = self.check_call(
            node, method_object, call_args, allow_call=allow_call
        )
        return return_value, True

    def _get_composite(self, composite: Varname, node: ast.AST, value: Value) -> Value:
        local_value = self.scopes.get(
            composite, node, self.state, fallback_value=value, can_assign_ctx=self
        )
        if isinstance(local_value, MultiValuedValue):
            vals = [val for val in local_value.vals if val is not UNINITIALIZED_VALUE]
            if vals:
                return unite_values(*vals)
            else:
                return NO_RETURN_VALUE
        return local_value

    def _get_locally_narrowed_composite(
        self, composite: Composite, node: ast.Attribute
    ) -> Composite:
        if (
            node.attr == "startswith"
            and _runtime_environment_from_value(composite.value)
            is RuntimeEnvironment.sys_platform
        ):
            platform = replace_fallback(composite.value)
            if isinstance(platform, KnownValue) and isinstance(platform.val, str):
                # A narrowed string literal yields a bound builtin, losing the
                # receiver marker needed by _evaluate_runtime_environment_call.
                receiver = annotate_value(TypedValue(str), [SYS_PLATFORM_EXTENSION])
                return Composite(receiver, composite.varname, composite.node)
        if (
            composite.varname is None
            or self.scopes.scope_type() != ScopeType.function_scope
        ):
            return composite
        lookup_node = composite.node if composite.node is not None else node
        local_value = self._get_composite(
            composite.varname.get_varname(), lookup_node, composite.value
        )
        if local_value is UNINITIALIZED_VALUE:
            return composite
        return Composite(local_value, composite.varname, composite.node)

    def visit_Attribute(self, node: ast.Attribute) -> Value:
        return self.composite_from_attribute(node).value

    def _extend_composite(
        self, root_composite: Composite, index: CompositeIndex, node: ast.AST
    ) -> VarnameWithOrigin | None:
        varname = root_composite.get_extended_varname(index)
        if varname is None:
            return None
        origin = self.scopes.current_scope().get_origin(varname, node, self.state)
        return root_composite.get_extended_varname_with_origin(index, origin)

    def composite_from_attribute(self, node: ast.Attribute) -> Composite:
        if isinstance(node.value, ast.Name):
            attr_str = f"{node.value.id}.{node.attr}"
            if self._is_write_ctx(node.ctx):
                self.yield_checker.record_assignment(attr_str)
            else:
                self.yield_checker.record_usage(attr_str, node)

        root_composite = self.composite_from_node(node.value)
        composite = self._extend_composite(root_composite, node.attr, node)
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            # TODO: We should do something here if we're in an AnnAssign, e.g.
            # note the type in the class's namespace.
            if self.being_assigned is None:
                assert (
                    self.ann_assign_type is not None
                ), "should only happen in AnnAssign"
                return Composite(AnyValue(AnySource.inference), composite, node)
            self._check_attribute_write(
                node, root_composite.value, is_deletion=isinstance(node.ctx, ast.Del)
            )
            if (
                composite is not None
                and self.scopes.scope_type() == ScopeType.function_scope
            ):
                local_value = self.being_assigned
                if not isinstance(node.ctx, ast.Del):
                    tracked_attr_value = (
                        self._get_attribute_value_for_local_tracking_after_write(
                            node, root_composite.value
                        )
                    )
                    if tracked_attr_value is not None:
                        local_value = tracked_attr_value
                self.scopes.set(composite.get_varname(), local_value, node, self.state)
            return Composite(self.being_assigned, composite, node)
        elif isinstance(node.ctx, ast.Load):
            root_composite = self._get_locally_narrowed_composite(root_composite, node)
            if self._is_checking():
                module_name = self._imported_module_name(root_composite.value)
                if module_name is not None:
                    self.check_for_disallowed_import(
                        node, f"{module_name}.{node.attr}", check_parents=False
                    )
            paramspec_component = self._paramspec_component(
                root_composite.value, node.attr
            )
            if paramspec_component is not None:
                return Composite(paramspec_component, composite, node)
            if self.in_annotation and isinstance(root_composite.value, KnownValue):
                try:
                    attr_value = getattr(root_composite.value.val, node.attr)
                except AttributeError:
                    pass
                else:
                    # Annotation metadata may need the exact runtime object. The
                    # normal attribute path can intentionally widen class attrs.
                    return Composite(KnownValue(attr_value), composite, node)
            if self._is_checking():
                if (
                    isinstance(root_composite.value, KnownValue)
                    and isinstance(root_composite.value.val, types.ModuleType)
                    and root_composite.value.val.__name__ is not None
                ):
                    self.reexport_tracker.record_attribute_accessed(
                        root_composite.value.val.__name__, node.attr, node, self
                    )
            value = self.get_attribute(
                root_composite,
                node.attr,
                node,
                use_fallback=True,
                ignore_none=self.options.get_value_for(IgnoreNoneAttributes),
            )
            self._check_deprecated_property_accessor(
                node, root_composite.value, PropertyAccessKind.read
            )
            self.check_deprecation(node, value)
            if self._should_use_varname_value(value):
                varname_value = self.checker.maybe_get_variable_name_value(node.attr)
                if varname_value is not None:
                    return Composite(varname_value, composite, node)
            if (
                composite is not None
                and self.scopes.scope_type() == ScopeType.function_scope
            ):
                local_value = self._get_composite(composite.get_varname(), node, value)
                if local_value is not UNINITIALIZED_VALUE:
                    value = local_value
            if root_composite.value == KnownValue(sys):
                if node.attr == "platform":
                    value = annotate_value(value, [SYS_PLATFORM_EXTENSION])
                elif node.attr == "version_info":
                    value = annotate_value(value, [SYS_VERSION_INFO_EXTENSION])
                elif node.attr == "implementation":
                    value = annotate_value(
                        value,
                        [
                            RuntimeEnvironmentExtension(
                                RuntimeEnvironment.sys_implementation
                            )
                        ],
                    )
            elif (
                _runtime_environment_from_value(root_composite.value)
                is RuntimeEnvironment.sys_implementation
            ):
                if node.attr == "name":
                    value = annotate_value(value, [SYS_IMPLEMENTATION_NAME_EXTENSION])
                elif node.attr == "version":
                    value = annotate_value(
                        value, [SYS_IMPLEMENTATION_VERSION_EXTENSION]
                    )
            elif isinstance(root_composite.value, KnownValue) and isinstance(
                root_composite.value.val, types.ModuleType
            ):
                value = self._maybe_annotate_type_checking_value(
                    value,
                    module_name=root_composite.value.val.__name__,
                    attribute_name=node.attr,
                )
            return Composite(value, composite, node)
        else:
            self.show_error(node, "Unknown context", ErrorCode.unexpected_node)
            return Composite(AnyValue(AnySource.error), composite, node)

    def _paramspec_component(self, value: Value, attr: str) -> Value | None:
        if attr not in ("args", "kwargs"):
            return None
        if isinstance(value, InputSigValue) and isinstance(
            value.input_sig, ParamSpecParam
        ):
            type_param = value.input_sig
        elif isinstance(value, PartialCallValue):
            runtime_value = replace_fallback(value.runtime_value)
            if not (
                isinstance(runtime_value, TypedValue)
                and is_typing_name(runtime_value.typ, "ParamSpec")
            ):
                return None
            type_param = make_type_param_from_value(value, visitor=self)
        else:
            return None
        if not isinstance(type_param, ParamSpecParam):
            return None
        if attr == "args":
            return ParamSpecArgsValue(type_param.param_spec)
        return ParamSpecKwargsValue(type_param.param_spec)

    def _normalize_expected_attribute_type_for_assignment(self, value: Value) -> Value:
        # TODO: this should be unnecessary if we get better at
        # treating these as descriptors.
        if isinstance(value, KnownValue) and safe_isinstance(
            value.val,
            (
                types.GetSetDescriptorType,
                types.MemberDescriptorType,
                types.WrapperDescriptorType,
            ),
        ):
            value = TypedValue(object)
        return value

    def _get_transformed_attribute_types(
        self, raw_value: Value | None
    ) -> tuple[Value, Value] | None:
        # TODO: Centralize transformed-attribute typing in type_object.py so
        # NameCheckVisitor does not need to duplicate lookup logic here.
        if raw_value is None:
            return None
        raw_value = replace_fallback(raw_value)
        if isinstance(raw_value, AnnotatedValue):
            return self._get_transformed_attribute_types(raw_value.value)
        if isinstance(raw_value, MultiValuedValue):
            transformed = {
                subval_transform
                for subval in raw_value.vals
                if (subval_transform := self._get_transformed_attribute_types(subval))
                is not None
            }
            if len(transformed) == 1:
                return next(iter(transformed))
            return None
        if isinstance(raw_value, KnownValue):
            return attributes.ClassAttributeTransformer.transform_attribute_types(
                raw_value.val, self.options
            )
        return None

    def _get_attribute_value_for_local_tracking_after_write(
        self, node: ast.Attribute, root: Value
    ) -> Value | None:
        root = replace_fallback(root)
        match root:
            case AnyValue() | TypeFormValue() | UnboundMethodValue() | PredicateValue():
                tobj, on_class = self.checker.make_type_object(object), False
            case SyntheticModuleValue():
                tobj, on_class = self.checker.make_type_object(types.ModuleType), False
            case KnownValue(val) if safe_isinstance(val, type):
                tobj, on_class = self.checker.make_type_object(val), True
            case KnownValue(val=val):
                tobj, on_class = self.checker.make_type_object(type(val)), False
            case SyntheticClassObjectValue(class_type=TypedValue(typ)):
                tobj, on_class = self.checker.make_type_object(typ), True
            case TypedValue(typ=typ):
                tobj, on_class = self.checker.make_type_object(typ), False
            case SubclassValue(TypedValue(typ)):
                tobj, on_class = self.checker.make_type_object(typ), True
            case SubclassValue(TypeVarValue() as tv):
                if tv.typevar_param.is_self and self.current_class_key is not None:
                    tobj = self.checker.make_type_object(self.current_class_key)
                else:
                    tobj = self.checker.make_type_object(object)
                on_class = True
            case _:
                return None
        attr = tobj.get_attribute(
            node.attr,
            AttributePolicy(on_class=on_class, receiver=root, visitor=self, node=node),
        )
        if attr is None:
            return None
        transformed_attribute_types = self._get_transformed_attribute_types(
            attr.raw_value
        )
        has_precise_attribute_type = (
            attr.symbol.annotation is not None
            or transformed_attribute_types is not None
            or attr.value != attr.declared_value
        )
        if not has_precise_attribute_type:
            return None
        if attr.symbol.property_info is not None:
            # Assignment calls the setter, but a subsequent read still has the
            # getter's type; do not narrow the property to the assigned value.
            return attr.value
        if self.being_assigned is None:
            return attr.value
        if transformed_attribute_types is not None:
            _, expected_type = transformed_attribute_types
            if expected_type is NO_RETURN_VALUE:
                return attr.value
        else:
            expected_type = self._normalize_expected_attribute_type_for_assignment(
                attr.value
            )
        if (
            attr.symbol.dataclass_field is not None
            and attr.symbol.dataclass_field.converter_input_type is not None
        ):
            expected_type = attr.symbol.dataclass_field.converter_input_type
        can_assign = has_relation(
            expected_type, self.being_assigned, Relation.ASSIGNABLE, self
        )
        if isinstance(can_assign, CanAssignError):
            return attr.value
        return self.being_assigned

    def _check_attribute_write(
        self, node: ast.Attribute, value: Value, *, is_deletion: bool = False
    ) -> None:
        if (
            isinstance(value, PartialValue)
            and value.operation == PartialValueOperation.SUBSCRIPT
            and value.runtime_value == TypedValue(types.GenericAlias)
        ):
            value = value.root
        elif (
            self.current_class_key is not None
            and isinstance(value, TypeVarValue)
            and value.typevar_param.is_self
        ):
            value = TypedValue(self.current_class_key)
        value = replace_fallback(value)
        match value:
            case MultiValuedValue(vals=union_members):
                for subval in union_members:
                    self._check_attribute_write(node, subval, is_deletion=is_deletion)
            case IntersectionValue(vals=intersection_members):
                errors_lists = []
                success = False
                for subval in intersection_members:
                    with self.catch_errors() as errors:
                        self._check_attribute_write(
                            node, subval, is_deletion=is_deletion
                        )
                    if not errors:
                        success = True
                        break
                    errors_lists.append(errors)
                if not success:
                    for errors in errors_lists:
                        self.show_caught_errors(errors)
            case _:
                self._check_attribute_write_on_simple_type(
                    node, value, is_deletion=is_deletion
                )

    def _is_dynamic_function_attribute_target(self, root: SimpleType) -> bool:
        return (
            isinstance(root, CallableValue)
            or (
                isinstance(root, KnownValue)
                and isinstance(
                    root.val, (types.FunctionType, types.BuiltinFunctionType)
                )
            )
            or (
                isinstance(root, TypedValue)
                and root.typ in {types.FunctionType, types.BuiltinFunctionType}
            )
        )

    def _is_enum_value_assignment_on_current_receiver(
        self, node: ast.Attribute, root: SimpleType
    ) -> bool:
        return (
            node.attr == "_value_"
            and self.current_class_key is not None
            and self._get_declared_enum_value_type(self.current_class_key) is not None
            and self._is_enum_class_key(self.current_class_key)
            and self._is_current_method_receiver_node(node.value)
            and (class_key := self._class_key_for_attribute_target(node, root))
            is not None
            and class_keys_match(class_key, self.current_class_key)
        )

    def _check_attribute_write_on_simple_type(
        self, node: ast.Attribute, root: SimpleType, *, is_deletion: bool = False
    ) -> None:
        wording = "delete" if is_deletion else "assign to"
        property_access_kind = (
            PropertyAccessKind.delete if is_deletion else PropertyAccessKind.write
        )
        if isinstance(root, AnyValue):
            return  # always ok
        elif isinstance(root, UnboundMethodValue):
            self._show_error_if_checking(
                node,
                f"Cannot {wording} attribute {node.attr} of method {root}",
                error_code=ErrorCode.incompatible_assignment,
            )
            return
        elif isinstance(root, TypeFormValue):
            self._show_error_if_checking(
                node,
                f"Cannot {wording} attribute {node.attr} of type form {root}",
                error_code=ErrorCode.incompatible_assignment,
            )
            return
        tobj, on_class = self.checker.get_type_object_for_value(
            root, self.current_class_key
        )
        if tobj.is_direct_frozen_dataclass():
            self._show_error_if_checking(
                node,
                f"Cannot {wording} attribute {node.attr} of frozen dataclass {tobj.typ}",
                error_code=ErrorCode.incompatible_assignment,
            )
            return
        slots_state = self._slot_state_for_type(tobj.typ)
        if slots_state is not None:
            slots, has_dict = slots_state
            if not has_dict and node.attr not in slots:
                is_abstract_with_empty_slots = not slots and bool(
                    self._required_abstract_members_for_base(tobj.typ)
                )
                if not is_abstract_with_empty_slots:
                    self._show_error_if_checking(
                        node,
                        f"Cannot {wording} attribute {node.attr!r}; "
                        f"it is not in __slots__ for {tobj.typ}",
                        error_code=ErrorCode.incompatible_assignment,
                    )
                    return
        attr = tobj.get_attribute(
            node.attr,
            AttributePolicy(
                on_class=on_class,
                receiver=root,
                visitor=self,
                node=node,
                property_access=property_access_kind,
            ),
        )
        if attr is None:
            if (
                self.current_class_key is not None
                and self._is_current_method_receiver_node(node.value)
                and class_keys_match(tobj.typ, self.current_class_key)
                and not self._is_protocol_base_member_assignment(
                    self.current_class_key, node.attr
                )
            ):
                self._record_type_attr_set_for_value(
                    root, node.attr, node, self.being_assigned
                )
                self._record_synthetic_attr_set(node, root)
                return
            if tobj.is_protocol():
                self._show_error_if_checking(
                    node,
                    f"{root} has no attribute {node.attr!r}",
                    ErrorCode.undefined_attribute,
                )
                return
            self._record_type_attr_set_for_value(
                root, node.attr, node, self.being_assigned
            )
            self._record_synthetic_attr_set(node, root)
            if (
                isinstance(root, SyntheticModuleValue)
                or (
                    isinstance(root, KnownValue)
                    and safe_isinstance(root.val, types.ModuleType)
                )
                or on_class
                or self._is_dynamic_function_attribute_target(root)
            ):
                return
            self._get_attribute_fallback(root, node.attr, node)
            return
        if attr.is_property and on_class and not attr.is_metaclass_owner:
            self._show_error_if_checking(
                node,
                f"Cannot {wording} property {node.attr!r} via class object",
                error_code=ErrorCode.incompatible_assignment,
            )
            return
        if attr.symbol.property_info is not None:
            accessor = attr.symbol.property_info.get_accessor(property_access_kind)
            if accessor is None:
                message = (
                    f"Cannot delete property {node.attr!r} without a deleter"
                    if is_deletion
                    else f"Cannot assign to read-only property {node.attr!r}"
                )
                self._show_error_if_checking(
                    node, message, error_code=ErrorCode.incompatible_assignment
                )
                return
        self._check_deprecated_property_accessor(node, root, property_access_kind)
        if (
            attr.symbol.is_readonly
            and not self._is_allowed_readonly_attribute_initialization(node, root)
        ):
            self._show_error_if_checking(
                node,
                f"Cannot {wording} read-only attribute {node.attr!r}",
                error_code=ErrorCode.incompatible_assignment,
            )
            return
        if attr.symbol.is_classvar and not on_class:
            self._show_error_if_checking(
                node,
                f"Cannot {wording} class variable {node.attr!r} via instance",
                error_code=ErrorCode.incompatible_assignment,
            )
            return
        if attr.symbol.is_instance_only and on_class and not attr.is_metaclass_owner:
            if not self._is_allowed_init_subclass_class_attribute_initialization(
                node, root, attr
            ):
                self._show_error_if_checking(
                    node,
                    f"Cannot {wording} instance attribute {node.attr!r} via class object",
                    error_code=ErrorCode.incompatible_assignment,
                )
                return
        if self._check_final_attribute_assignment(node, attr, wording):
            return
        if is_deletion:
            if attr.is_property:
                self.get_call_result(attr.value, (root,), node=node)
                return
            self._show_error_if_checking(
                node,
                f"Cannot delete attribute {node.attr!r}",
                error_code=ErrorCode.incompatible_assignment,
            )
            return
        if attr.is_property:
            if self.being_assigned is not None:
                self.get_call_result(attr.value, (root, self.being_assigned), node=node)
                self._record_type_attr_set_for_value(
                    root, node.attr, node, self.being_assigned
                )
                self._record_synthetic_attr_set(node, root)
            return
        if (
            self.ann_assign_type is not None
            and self._is_allowed_readonly_annotation_target(node)
        ):
            # The initializer was already checked against this declaration's
            # annotation in visit_AnnAssign. Do not compare the annotation again
            # with the synthetic attribute created from the same declaration;
            # doing so can incorrectly compare Self with its current class.
            self._record_type_attr_set_for_value(
                root, node.attr, node, self.being_assigned
            )
            self._record_synthetic_attr_set(node, root)
            return
        transformed_attribute_types = self._get_transformed_attribute_types(
            attr.raw_value
        )
        has_precise_attribute_type = (
            attr.symbol.annotation is not None
            or transformed_attribute_types is not None
            or attr.value != attr.declared_value
        )
        if (
            self._is_enum_value_assignment_on_current_receiver(node, root)
            or not has_precise_attribute_type
        ):
            self._record_type_attr_set_for_value(
                root, node.attr, node, self.being_assigned
            )
            self._record_synthetic_attr_set(node, root)
            return
        if self.being_assigned is not None:
            if transformed_attribute_types is not None:
                _, expected_type = transformed_attribute_types
                if expected_type is NO_RETURN_VALUE:
                    self._show_error_if_checking(
                        node,
                        f"Cannot {wording} transformed attribute {node.attr!r}",
                        error_code=ErrorCode.incompatible_assignment,
                    )
                    return
            else:
                expected_type = self._normalize_expected_attribute_type_for_assignment(
                    attr.value
                )
            if (
                not on_class
                and attr.symbol.dataclass_field is not None
                and attr.symbol.dataclass_field.converter_input_type is not None
            ):
                expected_type = attr.symbol.dataclass_field.converter_input_type
            can_assign = has_relation(
                expected_type, self.being_assigned, Relation.ASSIGNABLE, self
            )
            if isinstance(can_assign, CanAssignError):
                self._show_error_if_checking(
                    node,
                    f"Incompatible types in assignment to attribute {node.attr!r}: "
                    f"expected {expected_type}, got {self.being_assigned}",
                    error_code=ErrorCode.incompatible_assignment,
                    detail=str(can_assign),
                )
            else:
                self._record_type_attr_set_for_value(
                    root, node.attr, node, self.being_assigned
                )
                if self._is_allowed_init_subclass_class_attribute_initialization(
                    node, root, attr
                ):
                    self._update_synthetic_declared_symbol(
                        node.attr,
                        add_qualifiers={Qualifier.ClassVar},
                        is_instance_only=False,
                        initializer=self.being_assigned,
                    )
                else:
                    self._record_synthetic_attr_set(node, root)

    def _check_final_attribute_assignment(
        self, node: ast.Attribute, attr: TypeObjectAttribute, wording: str
    ) -> bool:
        """Return true if we should reject the assignment."""
        if not attr.symbol.is_final:
            return False
        if self.current_function_name == "__init__" and self.being_assigned is not None:
            required = self.final_members_requiring_init.get(attr.owner.typ)
            if required is not None and node.attr in required:
                self.final_members_initialized_in_init.setdefault(
                    attr.owner.typ, set()
                ).add(node.attr)
                return False
        if self.ann_assign_type is not None and self.ann_assign_type[1]:
            return False
        self._show_error_if_checking(
            node,
            f"Cannot {wording} final name {node.attr}",
            error_code=ErrorCode.incompatible_assignment,
        )
        return True

    # TODO: move relevant information into the type object
    def _check_deprecated_property_accessor(
        self, node: ast.Attribute, root_value: Value, access_kind: PropertyAccessKind
    ) -> None:
        if self._is_class_object_attribute_root(root_value) is True:
            return
        message = self._property_deprecation_message(
            root_value, node.attr, access_kind=access_kind
        )
        if message is None:
            return
        self._show_error_if_checking(
            node,
            f"Property {access_kind.value} {node.attr!r} is deprecated: {message}",
            error_code=ErrorCode.deprecated,
        )

    def _iter_distinct_attribute_root_class_keys(
        self, root_value: Value
    ) -> Iterable[ClassKey]:
        seen_keys: set[ClassKey] = set()
        for subvalue in flatten_values(
            replace_fallback(root_value), unwrap_annotated=True
        ):
            class_key = self._class_key_from_attribute_root_value(subvalue)
            if class_key is None or class_key in seen_keys:
                continue
            seen_keys.add(class_key)
            yield class_key

    def _deprecation_message_for_attribute(
        self,
        root_value: Value,
        attr_name: str,
        *,
        property_access_kind: PropertyAccessKind | None,
    ) -> str | None:
        for class_key in self._iter_distinct_attribute_root_class_keys(root_value):
            match = self._get_type_object_attribute_match_for_class_key(
                class_key, attr_name
            )
            if match is None:
                continue
            _, attribute = match
            symbol = attribute.symbol
            if property_access_kind is not None:
                if symbol.property_info is None:
                    continue
                accessor = symbol.property_info.get_accessor(property_access_kind)
                if accessor is None:
                    return None
                return accessor.deprecation_message
            if symbol.property_info is not None:
                continue
            if symbol.deprecation_message is not None:
                return symbol.deprecation_message
            value = symbol.initializer or attribute.value
            return self._deprecation_message_from_value(value)
        return None

    def _method_deprecation_message(
        self, root_value: Value, attr_name: str
    ) -> str | None:
        return self._deprecation_message_for_attribute(
            root_value, attr_name, property_access_kind=None
        )

    def _property_deprecation_message(
        self, root_value: Value, attr_name: str, *, access_kind: PropertyAccessKind
    ) -> str | None:
        return self._deprecation_message_for_attribute(
            root_value, attr_name, property_access_kind=access_kind
        )

    def _property_attr_candidates(
        self, attr_name: str, class_name: str
    ) -> tuple[str, ...]:
        if attr_name.startswith("__") and not attr_name.endswith("__"):
            return (attr_name, f"_{class_name}{attr_name}")
        return (attr_name,)

    def _is_protocol_base_member_assignment(
        self, class_key: ClassKey, member_name: str
    ) -> bool:
        for base_key in self.checker.get_generic_bases(class_key):
            if base_key == class_key:
                continue
            type_object = self.checker.make_type_object(base_key)
            if member_name in type_object.get_protocol_members():
                return True
        return False

    def get_tv_map(
        self, left: Value, right: Value, relation: Relation = Relation.ASSIGNABLE
    ) -> TypeVarMap | CanAssignError:
        return get_tv_map(left, right, relation, self)

    def get_attribute(
        self,
        root_composite: Composite,
        attr: str,
        node: ast.AST | None = None,
        *,
        ignore_none: bool = False,
        use_fallback: bool = False,
        record_reads: bool = True,
        self_value: Value | None = None,
    ) -> Value:
        """Get an attribute of this value.

        Returns :data:`pycroscope.value.UNINITIALIZED_VALUE` if the attribute cannot be found.

        """
        resolved_self_value = self_value
        is_special_lookup = (
            self_value is not None and attr.startswith("__") and attr.endswith("__")
        )
        paramspec_component = self._paramspec_component(root_composite.value, attr)
        if paramspec_component is not None:
            return paramspec_component
        if (
            isinstance(root_composite.value, PartialValue)
            and root_composite.value.operation is PartialValueOperation.SUBSCRIPT
            and root_composite.value.runtime_value == TypedValue(types.GenericAlias)
        ):
            specialized_self_value = (
                self._specialized_self_value_from_generic_alias_partial(
                    root_composite.value
                )
            )
            if resolved_self_value is None:
                resolved_self_value = specialized_self_value
        if root_composite.value is NO_RETURN_VALUE:
            return NO_RETURN_VALUE
        fallback_root = replace_fallback(root_composite.value)
        if isinstance(fallback_root, IntersectionValue) and not isinstance(
            root_composite.value, IntersectionValue
        ):
            root_composite = Composite(
                value=fallback_root,
                varname=root_composite.varname,
                node=root_composite.node,
            )
        if not is_special_lookup and self._is_instance_member_accessed_through_class(
            root_composite, attr, node
        ):
            if node is not None:
                self._show_error_if_checking(
                    node,
                    f"{root_composite.value} has no attribute {attr!r}",
                    ErrorCode.undefined_attribute,
                )
                return AnyValue(AnySource.error)
            return UNINITIALIZED_VALUE
        if is_union(root_composite.value):
            results = []
            for subval in flatten_values(root_composite.value):
                subval_basic = replace_fallback(subval)
                composite = Composite(
                    subval, root_composite.varname, root_composite.node
                )
                subresult = self.get_attribute(
                    composite,
                    attr,
                    node,
                    ignore_none=ignore_none,
                    use_fallback=use_fallback,
                    record_reads=record_reads,
                )
                subresult = _drop_uninitialized_value(subresult)
                if (
                    subresult is UNINITIALIZED_VALUE
                    and use_fallback
                    and node is not None
                    and not isinstance(subval_basic, IntersectionValue)
                ):
                    subresult = self._get_attribute_fallback(subval, attr, node)
                if subresult is UNINITIALIZED_VALUE and not use_fallback:
                    continue
                results.append(subresult)
            if not results:
                if use_fallback and node is not None:
                    self._show_error_if_checking(
                        node,
                        f"{root_composite.value} has no attribute {attr!r}",
                        ErrorCode.undefined_attribute,
                    )
                    return AnyValue(AnySource.error)
                return UNINITIALIZED_VALUE
            if use_fallback and node is not None:
                present = [val for val in results if val is not UNINITIALIZED_VALUE]
                if not present:
                    self._show_error_if_checking(
                        node,
                        f"{root_composite.value} has no attribute {attr!r}",
                        ErrorCode.undefined_attribute,
                    )
                    return AnyValue(AnySource.error)
                if len(present) != len(results):
                    results = present
            return unite_values(*results)
        elif isinstance(root_composite.value, IntersectionValue):
            # If the value is an intersection, we need to get the attribute from each
            # of the intersection's values.
            results = []
            nonexistent_errors = []
            for subval in root_composite.value.vals:
                composite = Composite(
                    subval, root_composite.varname, root_composite.node
                )
                subresult = self.get_attribute(
                    composite,
                    attr,
                    node,
                    ignore_none=ignore_none,
                    use_fallback=False,
                    record_reads=False,
                )
                subresult = _drop_uninitialized_value(subresult)
                if subresult is not UNINITIALIZED_VALUE:
                    if record_reads and node is not None:
                        self._record_attr_read_for_value(subval, attr, node)
                    results.append(subresult)
                else:
                    attr_ctx = _AttrContext(
                        composite,
                        attr,
                        self,
                        node=node,
                        ignore_none=ignore_none,
                        record_reads=False,
                    )
                    missing = attributes.get_attribute_result(attr_ctx)
                    if isinstance(missing, attributes.NonexistentAttribute):
                        nonexistent_errors.append(
                            missing.error
                            or CanAssignError(f"{subval} has no attribute {attr!r}")
                        )
            if nonexistent_errors:
                if node is not None:
                    self._show_error_if_checking(
                        node,
                        f"Intersection value {root_composite.value} has no attribute {attr!r}",
                        ErrorCode.undefined_attribute,
                        detail=str(
                            CanAssignError(
                                "Some members of intersection definitely have no such attribute",
                                children=nonexistent_errors,
                            )
                        ),
                    )
                return AnyValue(AnySource.error)
            if not results and use_fallback and node is not None:
                for subval in root_composite.value.vals:
                    subresult = self._get_attribute_fallback(
                        subval, attr, node, allow_error=False
                    )
                    subresult = _drop_uninitialized_value(subresult)
                    if subresult is not UNINITIALIZED_VALUE:
                        if record_reads:
                            self._record_attr_read_for_value(subval, attr, node)
                        results.append(subresult)
            if not results:
                if node is not None:
                    self._show_error_if_checking(
                        node,
                        f"Intersection value {root_composite.value} has no attribute {attr!r}",
                        ErrorCode.undefined_attribute,
                    )
                return AnyValue(AnySource.error)
            return intersect_multi(results, self)
        ctx = _AttrContext(
            root_composite,
            attr,
            self,
            node=node,
            ignore_none=ignore_none,
            record_reads=record_reads,
            self_value=resolved_self_value,
        )
        result = attributes.get_attribute_result(ctx)
        if not isinstance(result, Value):
            result = UNINITIALIZED_VALUE
        root_info = _attribute_root_class_info(root_composite.value)
        if (
            result is UNINITIALIZED_VALUE
            and self.current_class_key is not None
            and root_info.is_class_object is True
            and (current_class_name := self._current_class_name_from_context())
            is not None
            and (root_class_key := root_info.class_key) is not None
            and class_keys_match(root_class_key, self.current_class_key)
        ):
            mangled_attr = _mangle_class_attribute_name(current_class_name, attr)
            if mangled_attr != attr:
                mangled_ctx = _AttrContext(
                    root_composite,
                    mangled_attr,
                    self,
                    node=node,
                    ignore_none=ignore_none,
                    record_reads=record_reads,
                    self_value=resolved_self_value,
                )
                result = attributes.get_attribute_result(mangled_ctx)
                if not isinstance(result, Value):
                    result = UNINITIALIZED_VALUE
        if result is UNINITIALIZED_VALUE and use_fallback and node is not None:
            return self._get_attribute_fallback(root_composite.value, attr, node)
        return result

    def get_attribute_from_value(self, root_value: Value, attribute: str) -> Value:
        return self.get_attribute(Composite(root_value), attribute)

    def _get_attribute_fallback(
        self, root_value: Value, attr: str, node: ast.AST, *, allow_error: bool = True
    ) -> Value:
        # We don't throw an error in many
        # cases where we're not quite sure whether an attribute
        # will exist.
        root_value = replace_fallback(root_value)
        if isinstance(root_value, UnboundMethodValue):
            if self._should_ignore_val(node):
                return AnyValue(AnySource.error)
        elif isinstance(root_value, KnownValue):
            # Ignore objects that override __getattr__.
            # typing alias objects expose __getattr__ but still should not be
            # treated as having arbitrary attributes.
            has_dynamic_getattr = _static_hasattr(root_value.val, "__getattr__")
            if has_dynamic_getattr and _is_typing_alias_value(root_value.val):
                has_dynamic_getattr = False
            if not _has_only_known_attributes(
                self.checker.ts_finder, root_value.val
            ) and (has_dynamic_getattr or self._should_ignore_val(node)):
                return AnyValue(AnySource.inference)
        elif isinstance(root_value, TypedValue):
            root_type = root_value.typ
            if isinstance(root_type, type) and not _has_only_known_attributes(
                self.checker.ts_finder, root_type
            ):
                if not self._is_dataclass_initvar_attribute(root_type, attr):
                    return self._maybe_get_attr_value(root_type, attr)
        elif isinstance(root_value, SyntheticClassObjectValue):
            tobj = self.checker.make_type_object(root_value.class_type.typ)
            if tobj.has_any_base():
                return AnyValue(AnySource.inference)
        elif isinstance(root_value, SubclassValue):
            if isinstance(root_value.typ, TypedValue):
                root_type = root_value.typ.typ
                if isinstance(root_type, type) and not _has_only_known_attributes(
                    self.checker.ts_finder, root_type
                ):
                    if not self._is_dataclass_initvar_attribute(root_type, attr):
                        return self._maybe_get_attr_value(root_type, attr)
            else:
                return AnyValue(AnySource.inference)
        elif isinstance(root_value, MultiValuedValue):
            return unite_values(
                *[
                    self._get_attribute_fallback(
                        val, attr, node, allow_error=allow_error
                    )
                    for val in root_value.vals
                ]
            )
        if allow_error:
            self._show_error_if_checking(
                node,
                f"{root_value} has no attribute {attr!r}",
                ErrorCode.undefined_attribute,
            )
            return AnyValue(AnySource.error)
        else:
            return UNINITIALIZED_VALUE

    def composite_from_node(self, node: ast.AST) -> Composite:
        if isinstance(node, ast.Attribute):
            composite = self.composite_from_attribute(node)
        elif isinstance(node, ast.Name):
            composite = self.composite_from_name(node)
        elif isinstance(node, ast.Subscript):
            composite = self.composite_from_subscript(node)
        elif isinstance(node, ast.Slice):
            # These don't have a .lineno attribute, which would otherwise cause trouble.
            composite = Composite(self.visit(node), None, None)
        elif isinstance(node, ast.NamedExpr):
            composite = self.composite_from_walrus(node)
        else:
            composite = Composite(self.visit(node), None, node)
        composite = Composite(
            self._postprocess_inferred_value(composite.value),
            composite.varname,
            composite.node,
        )
        if self.annotate:
            set_inferred_value(node, composite.value)
        return composite

    def varname_for_constraint(self, node: ast.AST) -> VarnameWithOrigin | None:
        """Given a node, returns a variable name that could be used in a local scope."""
        composite = self.composite_from_node(node)
        return composite.varname

    def varname_for_self_constraint(
        self, node: ast.AST | None
    ) -> VarnameWithOrigin | None:
        """Helper for constraints on self from method calls.

        Given an ``ast.Call`` node representing a method call, return the variable name
        to be used for a constraint on the self object.

        """
        if not isinstance(node, ast.Call):
            return None
        if isinstance(node.func, ast.Attribute):
            return self.varname_for_constraint(node.func.value)
        else:
            return None

    def _should_ignore_val(self, node: ast.AST) -> bool:
        if node is not None:
            path = get_attribute_path(node)
            if path is not None:
                ignored_paths = self.options.get_value_for(IgnoredPaths)
                for ignored_path in ignored_paths:
                    if path[: len(ignored_path)] == ignored_path:
                        return True
                if path[-1] in self.options.get_value_for(IgnoredEndOfReference):
                    self.log(logging.INFO, "Ignoring end of reference", path)
                    return True
        return False

    # Call nodes

    def visit_Call(self, node: ast.Call, *, callee: Value | None = None) -> Value:
        callee_wrapped = callee if callee is not None else self.visit(node.func)
        self._check_call_target_deprecation(node.func, callee_wrapped)
        args = [self.composite_from_node(arg) for arg in node.args]
        if node.keywords:
            keywords = [
                (kw.arg, self.composite_from_node(kw.value)) for kw in node.keywords
            ]
        else:
            keywords = []

        if self._is_forbidden_annotated_call(callee_wrapped):
            self._show_error_if_checking(
                node, "Annotated cannot be called", error_code=ErrorCode.not_callable
            )
            return AnyValue(AnySource.error)

        self._check_unsafe_super_protocol_call(node)

        return_value = self.check_call(
            node, callee_wrapped, args, keywords, allow_call=self.in_annotation
        )
        # Optimistically assume the callee invokes callbacks and consumes
        # generators. All argument expressions must be evaluated first.
        self._apply_deferred_assignments(callee_wrapped, at_call=True)
        for arg in args:
            self._apply_deferred_assignments(arg.value, at_call=True)
        for _, arg in keywords:
            self._apply_deferred_assignments(arg.value, at_call=True)
        definite_value = _evaluate_runtime_environment_call(
            callee_wrapped, args, keywords
        )
        if definite_value is not None:
            return_value = annotate_value(
                return_value, [DefiniteValueExtension(definite_value)]
            )

        if self._is_checking():
            self.yield_checker.record_call(callee_wrapped, node)
            self.asynq_checker.check_call(callee_wrapped, node)

        if self.collector is not None:
            callee_val = None
            if isinstance(callee_wrapped, UnboundMethodValue):
                callee_val = callee_wrapped.get_method()
            elif isinstance(callee_wrapped, KnownValue):
                callee_val = callee_wrapped.val
            elif isinstance(callee_wrapped, SubclassValue) and isinstance(
                callee_wrapped.typ, TypedValue
            ):
                callee_val = callee_wrapped.typ.typ

            if callee_val is not None:
                caller = (
                    self.current_function
                    if self.current_function is not None
                    else self.module
                )
                if caller is not None:
                    self.collector.record_call(caller, callee_val)

        if (
            isinstance(callee_wrapped, KnownValue)
            and callee_wrapped.val is assert_error
        ):
            return annotate_value(return_value, [AssertErrorExtension()])
        return return_value

    def _refine_constructor_result(
        self,
        callee: Value,
        result: TypedValue,
        arguments: Sequence[Argument],
        signature: MaybeSignature,
    ) -> Value:
        callee = unannotate(callee)
        if (
            isinstance(callee, PartialValue)
            and callee.operation is PartialValueOperation.SUBSCRIPT
        ):
            callee = callee.root
        if isinstance(callee, KnownValue):
            origin = get_origin(callee.val) or callee.val
            if not isinstance(origin, type):
                return result
        elif isinstance(callee, SyntheticClassObjectValue):
            origin = callee.class_type.typ
        elif (
            isinstance(callee, SubclassValue)
            and isinstance(callee.typ, TypedValue)
            and callee.typ.exact
        ):
            origin = callee.typ.typ
        else:
            return result
        if origin != result.typ:
            return result
        result = result.with_exact(
            self.checker.constructor_returns_exact(result, arguments)
        )
        return self.checker.refine_immutable_fields(result, signature, arguments)

    def _check_call_target_deprecation(
        self, callee_node: ast.AST, callee_value: Value
    ) -> None:
        self._check_call_target_deprecation_inner(callee_node, callee_value)

    def _check_call_target_deprecation_inner(
        self, callee_node: ast.AST, callee_value: Value
    ) -> bool:
        if self.check_deprecation(callee_node, callee_value):
            return True
        concrete_value = replace_fallback(callee_value)
        if isinstance(concrete_value, MultiValuedValue):
            emitted = False
            for subval in concrete_value.vals:
                if self._check_call_target_deprecation_inner(callee_node, subval):
                    emitted = True
            return emitted
        if isinstance(concrete_value, IntersectionValue):
            emitted = False
            for subval in concrete_value.vals:
                if self._check_call_target_deprecation_inner(callee_node, subval):
                    emitted = True
            return emitted
        if self._is_class_object_attribute_root(concrete_value) is True:
            return False
        method_message = self._method_deprecation_message(concrete_value, "__call__")
        if method_message is not None:
            self._show_error_if_checking(
                callee_node,
                f"Method __call__ is deprecated: {method_message}",
                error_code=ErrorCode.deprecated,
            )
            return True
        call_attribute = self.checker.get_attribute_from_value(
            concrete_value, "__call__"
        )
        if call_attribute is UNINITIALIZED_VALUE:
            return False
        return self.check_deprecation(callee_node, call_attribute)

    def _check_unsafe_super_protocol_call(self, node: ast.Call) -> None:
        if not self._is_checking() or self.module is not None:
            return
        member_name = self._super_call_member_name(node)
        if member_name is None:
            return
        class_key = self.current_class_key
        if class_key is None:
            return
        for base_key in self._direct_base_class_keys(class_key):
            if member_name in self._required_abstract_members_for_base(base_key):
                self._show_error_if_checking(
                    node.func,
                    "Call to abstract protocol member via super() has no default implementation",
                    error_code=ErrorCode.bad_super_call,
                )
                return

    def _super_call_member_name(self, node: ast.Call) -> str | None:
        if not isinstance(node.func, ast.Attribute):
            return None
        inner_call = node.func.value
        if not isinstance(inner_call, ast.Call):
            return None
        if (
            not isinstance(inner_call.func, ast.Name)
            or inner_call.func.id != "super"
            or inner_call.args
            or inner_call.keywords
        ):
            return None
        return node.func.attr

    def _direct_base_class_keys(self, class_key: ClassKey) -> list[ClassKey]:
        if isinstance(class_key, ClassOwner):
            keys: list[ClassKey] = []
            for base_value in self.checker.make_type_object(
                class_key
            ).get_direct_bases():
                base_key = class_key_from_value(base_value)
                if base_key is not None:
                    keys.append(base_key)
            return keys
        return [base for base in safe_getattr(class_key, "__bases__", ())]

    def _can_perform_call(
        self, args: Iterable[Value], keywords: Iterable[tuple[str | None, Value]]
    ) -> Annotated[
        bool,
        ParameterTypeGuard["args", Iterable[KnownValue]],
        ParameterTypeGuard["keywords", Iterable[tuple[str, KnownValue]]],
    ]:
        """Returns whether all of the arguments were inferred successfully."""
        return all(isinstance(arg, KnownValue) for arg in args) and all(
            keyword is not None and isinstance(arg, KnownValue)
            for keyword, arg in keywords
        )

    def _is_invalid_typevar_bound(self, value: Value) -> bool:
        value = replace_fallback(value)
        if isinstance(value, AnnotatedValue):
            return self._is_invalid_typevar_bound(value.value)
        if isinstance(value, MultiValuedValue):
            return any(self._is_invalid_typevar_bound(subval) for subval in value.vals)
        if isinstance(value, KnownValue):
            if is_typing_name(value.val, "TypedDict"):
                return True
            value = type_from_value(value, self, allow_undefined_names=True)
        if any(
            _type_param_identity(subval, self) is not None
            for subval in value.walk_values()
        ):
            return True
        return False

    def _check_invalid_typevar_bound(
        self,
        callee: Value,
        keywords: Sequence[tuple[str | None, Composite]],
        node: ast.AST | None = None,
    ) -> None:
        if not (
            isinstance(callee, KnownValue) and is_typing_name(callee.val, "TypeVar")
        ):
            return
        for keyword, composite in keywords:
            if keyword != "bound":
                continue
            bound = composite.value
            message = self._typevar_invalid_bound_message(bound)
            if message is None:
                continue
            error_node = composite.node if composite.node is not None else node
            if error_node is None:
                continue
            self._show_error_if_checking(
                error_node, message, error_code=ErrorCode.invalid_annotation
            )

    def _check_invalid_typevar_constraints(
        self, callee: Value, args: Sequence[Composite], node: ast.AST | None = None
    ) -> None:
        if not (
            isinstance(callee, KnownValue) and is_typing_name(callee.val, "TypeVar")
        ):
            return
        if len(args) <= 2:
            return
        for composite in args[1:]:
            message = self._typevar_invalid_bound_message(
                composite.value, is_constraint=True
            )
            if message is None:
                continue
            error_node = composite.node if composite.node is not None else node
            if error_node is None:
                continue
            self._show_error_if_checking(
                error_node, message, error_code=ErrorCode.invalid_annotation
            )

    def _typevar_invalid_bound_message(
        self, value: Value, *, is_constraint: bool = False
    ) -> str | None:
        if not self._is_invalid_typevar_bound(value):
            return None
        if isinstance(value, KnownValue) and is_typing_name(value.val, "TypedDict"):
            kind = "constraint" if is_constraint else "bound"
            return f"TypedDict cannot be used as a TypeVar {kind}"
        if is_constraint:
            return "TypeVar constraint cannot be parameterized by type variables"
        return "TypeVar bound cannot be parameterized by type variables"

    def _check_typevar_default_constraints(
        self, typevar: TypeVarValue, node: ast.AST | None
    ) -> None:
        if node is None or typevar.typevar_param.default is None:
            return
        if typevar.typevar_param.bound is not None:
            can_assign = has_relation(
                typevar.typevar_param.bound,
                typevar.typevar_param.default,
                Relation.ASSIGNABLE,
                self,
            )
            if isinstance(can_assign, CanAssignError):
                self._show_error_if_checking(
                    node,
                    "the bound and default are incompatible",
                    error_code=ErrorCode.invalid_type_parameter_default,
                )
                return
        if typevar.typevar_param.constraints:

            def _default_matches_constraint(constraint: Value, default: Value) -> bool:
                if constraint == default:
                    return True
                if isinstance(constraint, TypedValue) and isinstance(
                    default, TypedValue
                ):
                    return constraint.typ == default.typ
                if isinstance(constraint, KnownValue) and isinstance(
                    default, KnownValue
                ):
                    return constraint.val == default.val
                return False

            def _constraint_accepts_default(constraint: Value, default: Value) -> bool:
                if _default_matches_constraint(constraint, default):
                    return True
                if isinstance(default, TypeVarValue):
                    if default.typevar_param.bound is not None:
                        return not isinstance(
                            has_relation(
                                constraint,
                                default.typevar_param.bound,
                                Relation.ASSIGNABLE,
                                self,
                            ),
                            CanAssignError,
                        )
                    if default.typevar_param.constraints:
                        return all(
                            _constraint_accepts_default(constraint, subconstraint)
                            for subconstraint in default.typevar_param.constraints
                        )
                return False

            if (
                isinstance(typevar.typevar_param.default, TypeVarValue)
                and typevar.typevar_param.default.typevar_param.constraints
            ):
                if all(
                    any(
                        _default_matches_constraint(constraint, default_constraint)
                        for constraint in typevar.typevar_param.constraints
                    )
                    for default_constraint in (
                        typevar.typevar_param.default.typevar_param.constraints
                    )
                ):
                    return
            for constraint in typevar.typevar_param.constraints:
                if _constraint_accepts_default(
                    constraint, typevar.typevar_param.default
                ):
                    return
            self._show_error_if_checking(
                node,
                "TypeVar default must be one of its constraints",
                error_code=ErrorCode.invalid_type_parameter_default,
            )

    def get_call_result(
        self,
        callee: Value,
        args: Iterable[Value] = (),
        kwargs: Iterable[tuple[str | None, Value]] = (),
        node: ast.AST | None = None,
    ) -> Value:
        return self.check_call(
            node,
            callee,
            (Composite(arg) for arg in args),
            [(k, Composite(v)) for k, v in kwargs],
        )

    def check_call(
        self,
        node: ast.AST | None,
        callee: Value,
        args: Iterable[Composite],
        keywords: Iterable[tuple[str | None, Composite]] = (),
        *,
        allow_call: bool = False,
        use_partial_call: bool = False,
    ) -> Value:
        if isinstance(callee, MultiValuedValue):
            with override(self, "in_union_decomposition", True):
                values = [
                    self._check_call_no_mvv(
                        node,
                        val,
                        args,
                        keywords,
                        allow_call=allow_call,
                        use_partial_call=use_partial_call,
                    )
                    for val in callee.vals
                ]
            pairs = [
                unannotate_value(val, NoReturnConstraintExtension) for val in values
            ]
            val = unite_values(*[val for val, _ in pairs])
            constraint = OrConstraint.make(
                [
                    AndConstraint.make(ext.constraint for ext in exts)
                    for _, exts in pairs
                ]
            )
        else:
            val = self._check_call_no_mvv(
                node,
                callee,
                args,
                keywords,
                allow_call=allow_call,
                use_partial_call=use_partial_call,
            )
            val, nru_extensions = unannotate_value(val, NoReturnConstraintExtension)
            constraint = AndConstraint.make(ext.constraint for ext in nru_extensions)
        self.add_constraint(node, constraint)
        return val

    def _get_instantiable_protocol_class_name(self, value: Value) -> str | None:
        value = replace_fallback(value)
        if isinstance(value, AnnotatedValue):
            return self._get_instantiable_protocol_class_name(value.value)
        if isinstance(value, SubclassValue):
            # ``type[Proto]`` may refer to concrete implementers. Rejecting calls
            # here causes spurious "Cannot instantiate protocol class" errors.
            return None
        root_info = _attribute_root_class_info(value)
        if root_info.is_class_object is not True:
            return None
        if root_info.class_key is None:
            return None
        if self.checker.make_type_object(root_info.class_key).is_protocol():
            if isinstance(value, SyntheticClassObjectValue):
                return value.name
            if isinstance(root_info.class_key, type):
                return root_info.class_key.__name__
            return root_info.class_key.qualname.rsplit(".", 1)[-1]
        return None

    def _check_call_no_mvv(
        self,
        node: ast.AST | None,
        callee_wrapped: Value,
        args: Iterable[Composite],
        keywords: Iterable[tuple[str | None, Composite]] = (),
        *,
        allow_call: bool = False,
        use_partial_call: bool = False,
    ) -> Value:
        args = tuple(args)
        keywords = tuple(keywords)
        if isinstance(callee_wrapped, KnownValue) and any(
            callee_wrapped.val is ignored
            for ignored in self.options.get_value_for(IgnoredCallees)
        ):
            self.log(logging.INFO, "Ignoring callee", callee_wrapped)
            return AnyValue(AnySource.error)

        self._check_invalid_typevar_bound(callee_wrapped, keywords, node=node)
        self._check_invalid_typevar_constraints(callee_wrapped, args, node=node)

        protocol_class_name = self._get_instantiable_protocol_class_name(callee_wrapped)
        if protocol_class_name is not None:
            if node is not None:
                self._show_error_if_checking(
                    node,
                    f"Cannot instantiate protocol class {protocol_class_name}",
                    error_code=ErrorCode.incompatible_call,
                )
            return AnyValue(AnySource.error)

        if (
            isinstance(callee_wrapped, SyntheticClassObjectValue)
            and isinstance(callee_wrapped.class_type.typ, ClassOwner)
            and self._required_abstract_members_for_base(callee_wrapped.class_type.typ)
        ):
            if node is not None:
                self._show_error_if_checking(
                    node,
                    f"Cannot instantiate abstract class {callee_wrapped.name}",
                    error_code=ErrorCode.incompatible_call,
                )
            return AnyValue(AnySource.error)

        arguments: list[Argument] = []
        extended_argspec = self.signature_from_value(callee_wrapped, node)
        if extended_argspec is ANY_SIGNATURE:
            # don't bother calling it
            extended_argspec = None
            return_value = AnyValue(AnySource.from_another)

        elif extended_argspec is None and isinstance(
            class_object := replace_fallback(callee_wrapped), SubclassValue
        ):
            # A class object with no known constructor signature can still be
            # called. Its result is an instance of the declared type.
            return_value = class_object.typ

        elif extended_argspec is None:
            if node is not None:
                self._show_error_if_checking(
                    node,
                    f"{callee_wrapped} is not callable",
                    error_code=ErrorCode.not_callable,
                )
            return_value = AnyValue(AnySource.error)

        else:
            arguments = [
                (
                    (Composite(arg.value.root, arg.varname, arg.node), ARGS)
                    if (
                        isinstance(arg.value, PartialValue)
                        and arg.value.operation is PartialValueOperation.UNPACK
                    )
                    else (arg, None)
                )
                for arg in args
            ] + [
                (value, KWARGS) if keyword is None else (value, keyword)
                for keyword, value in keywords
            ]
            ctx = CheckCallContext(
                visitor=self,
                can_assign_ctx=self,
                node=node,
                use_partial_call=use_partial_call
                or self._is_dataclass_field_callee(callee_wrapped),
                callee=callee_wrapped,
            )
            fallback_callee = replace_fallback(callee_wrapped)
            if isinstance(fallback_callee, IntersectionValue):
                from pycroscope import intersection_call

                return_value = intersection_call.check_call(
                    fallback_callee, arguments, ctx, self.signature_from_value
                )
            elif self._is_checking():
                return_value = extended_argspec.check_call(arguments, ctx)
            else:
                with self.catch_errors():
                    return_value = extended_argspec.check_call(arguments, ctx)

        if extended_argspec is not None and not extended_argspec.has_return_value():
            local = self.get_local_return_value(extended_argspec)
            if local is not None:
                return_value = local

        if allow_call and isinstance(callee_wrapped, KnownValue):
            arg_values = [arg.value for arg in args]
            kw_values = [(kw, composite.value) for kw, composite in keywords]
            if self._can_perform_call(arg_values, kw_values):
                try:
                    result = callee_wrapped.val(
                        *[arg.val for arg in arg_values],
                        **{key: value.val for key, value in kw_values},
                    )
                except Exception as e:
                    self.log(logging.INFO, "exception calling", (callee_wrapped, e))
                else:
                    if result is NotImplemented:
                        self.show_error(
                            node,
                            f"Call to {callee_wrapped.val} is not supported",
                            error_code=ErrorCode.incompatible_call,
                        )
                    else:
                        return_value = KnownValue(result)

        return_value = self._specialize_generic_alias_call_return(
            callee_wrapped, return_value, node
        )
        return_value = self._maybe_convert_local_namedtuple_class(
            callee_wrapped, return_value, node
        )

        if isinstance(return_value, TypedValue):
            return_value = self._refine_constructor_result(
                callee_wrapped, return_value, arguments, extended_argspec
            )

        if return_value is NO_RETURN_VALUE and node is not None:
            self._set_name_in_scope(LEAVES_SCOPE, node, AnyValue(AnySource.marker))

        # Both entry points use the underlying signature, so wrap the inferred result.
        if isinstance(callee_wrapped, KnownValue) and is_dot_asynq_function(
            callee_wrapped.val
        ):
            if callee_wrapped.val.__name__ == "asyncio":
                return make_coro_type(return_value)
            async_fn = callee_wrapped.val.__self__
            return AsyncTaskIncompleteValue(get_task_cls(async_fn), return_value)
        elif isinstance(callee_wrapped, UnboundMethodValue) and (
            callee_wrapped.secondary_attr_name in ("async", "asynq")
            or is_asynq_asyncio_method(callee_wrapped)
        ):
            async_fn = callee_wrapped.get_method()
            primary_callee = dataclass_replace(callee_wrapped, secondary_attr_name=None)
            primary_sig = self.signature_from_value(primary_callee, node)
            local_return = (
                self.get_local_return_value(primary_sig)
                if primary_sig is not None
                else None
            )
            if local_return is None and isinstance(primary_sig, BoundMethodSignature):
                local_return = self.get_local_return_value(primary_sig.signature)
            if local_return is not None:
                return_value = local_return
            if callee_wrapped.secondary_attr_name == "asyncio":
                return make_coro_type(return_value)
            return AsyncTaskIncompleteValue(get_task_cls(async_fn), return_value)
        elif (
            asynq is not None
            and isinstance(callee_wrapped, UnboundMethodValue)
            and asynq.is_pure_async_fn(callee_wrapped.get_method())
        ):
            return return_value
        else:
            if (
                asynq is not None
                and isinstance(return_value, AnyValue)
                and isinstance(callee_wrapped, KnownValue)
                and asynq.is_pure_async_fn(callee_wrapped.val)
            ):
                task_cls = get_task_cls(callee_wrapped.val)
                if isinstance(task_cls, type):
                    return TypedValue(task_cls)
            return return_value

    def _specialize_generic_alias_call_return(
        self, callee: Value, return_value: Value, node: ast.AST | None
    ) -> Value:
        allow_annotated_specialization = False
        origin: ClassKey
        preserve_exact_type_args: bool
        if isinstance(callee, KnownValue):
            origin = get_origin(callee.val)
            if not isinstance(origin, type):
                return return_value
            runtime_args = get_args(callee.val)
            if not runtime_args:
                return return_value
            preserve_exact_type_args = (
                self.checker._runtime_has_explicit_new_return_annotation(origin)
            )
            if preserve_exact_type_args:
                type_args = [
                    TypedValue(arg) if isinstance(arg, type) else KnownValue(arg)
                    for arg in runtime_args
                ]
            else:
                type_args = [
                    type_from_value(KnownValue(arg), self, node, suppress_errors=True)
                    for arg in runtime_args
                ]
        elif (
            isinstance(callee, PartialValue)
            and callee.operation is PartialValueOperation.SUBSCRIPT
        ):
            if isinstance(callee.root, KnownValue) and isinstance(
                callee.root.val, type
            ):
                origin = callee.root.val
                preserve_exact_type_args = (
                    self.checker._runtime_has_explicit_new_return_annotation(origin)
                )
            elif isinstance(callee.root, SyntheticClassObjectValue) and isinstance(
                callee.root.class_type, TypedValue
            ):
                origin = callee.root.class_type.typ
                allow_annotated_specialization = True
                preserve_exact_type_args = False
            elif isinstance(callee.root, TypedValue) and isinstance(
                callee.root.typ, type
            ):
                origin = callee.root.typ
                preserve_exact_type_args = (
                    self.checker._runtime_has_explicit_new_return_annotation(origin)
                )
            else:
                return return_value
            if not callee.members:
                return return_value
            partial_runtime_value = replace_fallback(callee.runtime_value)
            if (
                isinstance(partial_runtime_value, GenericValue)
                and partial_runtime_value.typ is origin
            ):
                type_args = list(partial_runtime_value.args)
            elif preserve_exact_type_args:
                type_args = [
                    (
                        TypedValue(member.val)
                        if isinstance(member, KnownValue)
                        and isinstance(member.val, type)
                        else member
                    )
                    for member in callee.members
                ]
            else:
                type_params = self.checker.get_type_parameters(origin)
                if type_params:
                    annotation_ctx = DefaultContext(visitor=self, node=node)
                    type_args = normalize_paramspec_generic_args(
                        type_params,
                        type_generic_args_from_members(
                            type_params, callee.members, annotation_ctx
                        ),
                        annotation_ctx,
                        node=node,
                    )
                else:
                    type_args = [
                        type_from_value(member, self, node, suppress_errors=True)
                        for member in callee.members
                    ]
        else:
            return return_value
        type_args = [promote_constructor_type_arg(arg) for arg in type_args]

        def _specialize(value: Value) -> Value | None:
            if allow_annotated_specialization and isinstance(value, AnnotatedValue):
                specialized_inner = _specialize(value.value)
                if specialized_inner is None:
                    return None
                return annotate_value(specialized_inner, value.metadata)
            if isinstance(value, GenericValue):
                if value.typ is not origin:
                    return None
                return value
            if isinstance(value, KnownValue):
                if isinstance(origin, type) and not isinstance(value.val, origin):
                    return None
                return GenericValue(origin, type_args)
            if isinstance(value, TypedValue):
                if value.typ is not origin:
                    return None
                return GenericValue(origin, type_args)
            return None

        specialized = _specialize(return_value)
        if specialized is None:
            return return_value
        return specialized

    def _is_namedtuple_factory(self, value: Value) -> bool:
        return isinstance(value, KnownValue) and (
            value.val is collections.namedtuple
            or is_typing_name(value.val, "NamedTuple")
        )

    def _maybe_convert_local_namedtuple_class(
        self, callee: Value, return_value: Value, node: ast.AST | None
    ) -> Value:
        if not self._is_namedtuple_factory(callee):
            return return_value
        if not isinstance(return_value, KnownValue):
            return return_value
        runtime_class = return_value.val
        if not is_namedtuple_class(runtime_class):
            return return_value
        if isinstance(node, ast.Call) and isinstance(
            self.current_statement, ast.ClassDef
        ):
            synthetic_name = (
                f"{self._get_synthetic_class_fq_name(self.current_statement)}"
                f".__namedtuple_base_{node.lineno}_{node.col_offset}"
            )
        elif self.scopes.scope_type() == ScopeType.module_scope:
            return return_value
        else:
            synthetic_name = self._get_synthetic_class_fq_name_from_name(
                runtime_class.__name__
            )
        synthetic_key = class_owner_from_key(synthetic_name)
        synthetic = self.checker.make_synthetic_class(synthetic_key)
        type_object = self.checker.make_type_object(synthetic_key)
        type_object.set_runtime_namedtuple(return_value)
        return synthetic

    def signature_from_value(
        self, value: Value, node: ast.AST | None = None
    ) -> MaybeSignature:
        if (
            self.current_dataclass_info is not None
            and isinstance(value, KnownValue)
            and value.val is self.current_class
        ):
            type_object = self.current_tobj
            synthetic_class = (
                self.checker.get_synthetic_class(self.current_class)
                if self.current_class is not None
                else None
            )
            if synthetic_class is not None and type_object is not None:
                dataclass_helpers.apply_synthetic_attributes(
                    self.current_dataclass_info,
                    type_object=type_object,
                    get_slot_names=self._dataclass_slot_names_from_type,
                    get_field_parameters=self.checker.get_synthetic_dataclass_field_parameters,
                )
                value = synthetic_class

        def get_call_attribute(value: Value) -> Value:
            return self.get_attribute(
                Composite(value),
                "__call__",
                node,
                ignore_none=self.options.get_value_for(IgnoreNoneAttributes),
            )

        return self.checker.signature_from_value(
            value,
            get_return_override=self.get_local_return_value,
            get_call_attribute=get_call_attribute,
        )

    # Match statements

    def visit_Match(self, node: ast.Match) -> None:
        subject = self.composite_from_node(node.subject)
        patma_visitor = PatmaVisitor(self)
        with override(self, "match_subject", subject):
            constraints_to_apply = []
            subscopes = []
            for case in node.cases:
                with self.scopes.subscope() as case_scope:
                    for constraint in constraints_to_apply:
                        self.add_constraint(case, constraint)
                    self.match_subject = self.match_subject._replace(
                        value=constrain_value(
                            self.match_subject.value,
                            AndConstraint.make(constraints_to_apply),
                            ctx=self,
                        )
                    )

                    pattern_constraint = patma_visitor.visit(case.pattern)
                    constraints = [pattern_constraint]
                    self.add_constraint(case.pattern, pattern_constraint)
                    structural_pattern_constraint = (
                        patma_visitor.make_structural_constraint(case.pattern)
                    )
                    if case.guard is not None:
                        _, guard_constraint = self.constraint_from_condition(case.guard)
                        self.add_constraint(case.guard, guard_constraint)
                        constraints.append(guard_constraint)

                    case_constraint = AndConstraint.make(constraints)
                    self.add_constraint(case, case_constraint)
                    fallthrough_constraint = case_constraint.invert()
                    if case.guard is None:
                        fallthrough_constraint = AndConstraint.make(
                            [
                                fallthrough_constraint,
                                structural_pattern_constraint.invert(),
                            ]
                        )
                    constraints_to_apply.append(fallthrough_constraint)
                    self._generic_visit_list(case.body)
                    subscopes.append(case_scope)

                self.yield_checker.reset_yield_checks()

            self.match_subject = self.match_subject._replace(
                value=constrain_value(
                    self.match_subject.value,
                    AndConstraint.make(constraints_to_apply),
                    ctx=self,
                )
            )

            if self.match_subject.value is not NO_RETURN_VALUE:
                with self.scopes.subscope() as else_scope:
                    for constraint in constraints_to_apply:
                        self.add_constraint(node, constraint)
                    subscopes.append(else_scope)
            self.scopes.combine_subscopes(subscopes)

    # Attribute checking

    def _record_class_examined(self, cls: type) -> None:
        if self.attribute_checker is not None:
            self.attribute_checker.record_class_examined(cls)

    def _record_class_body_attributes(self, node: ast.ClassDef, cls: ClassKey) -> None:
        if self.attribute_checker is None:
            return
        for attr_name in _class_body_attribute_names(node):
            self.attribute_checker.record_class_body_attribute(cls, attr_name)

    def _record_type_has_dynamic_attrs(self, typ: ClassKey) -> None:
        if self.attribute_checker is not None:
            self.attribute_checker.record_type_has_dynamic_attrs(typ)

    def _record_type_attr_set(
        self,
        typ: ClassKey,
        attr_name: str,
        node: ast.AST | None,
        value: Value,
        *,
        is_synthetic: bool = False,
    ) -> None:
        if self.attribute_checker is not None:
            self.attribute_checker.record_attribute_set(
                typ, attr_name, node, value, is_synthetic=is_synthetic
            )

    def _attribute_write_types_for_value(self, value: Value) -> set[ClassKey]:
        if isinstance(value, AnnotatedValue):
            return self._attribute_write_types_for_value(value.value)
        if isinstance(value, TypeVarValue):
            if value.typevar_param.is_self and self.current_class is not None:
                return {self.current_class}
            bound = value.typevar_param.bound
            if bound is None:
                return set()
            return self._attribute_write_types_for_value(bound)
        value = replace_fallback(value)
        if isinstance(value, (MultiValuedValue, IntersectionValue)):
            return {
                typ
                for subval in value.vals
                for typ in self._attribute_write_types_for_value(subval)
            }
        if isinstance(value, TypedValue):
            return {value.typ}
        if isinstance(value, GenericValue):
            return {value.typ}
        if isinstance(value, KnownValue) and not isinstance(value.val, type):
            return {type(value.val)}
        return set()

    def _record_type_attr_set_for_value(
        self,
        root_value: Value,
        attr_name: str,
        node: ast.AST | None,
        value: Value | None,
        *,
        is_synthetic: bool = False,
    ) -> None:
        if value is None:
            return
        for typ in self._attribute_write_types_for_value(root_value):
            self._record_type_attr_set(
                typ, attr_name, node, value, is_synthetic=is_synthetic
            )

    def _record_type_has_dynamic_attrs_for_value(self, root_value: Value) -> None:
        for typ in self._attribute_write_types_for_value(root_value):
            self._record_type_has_dynamic_attrs(typ)

    def _record_synthetic_attr_set(
        self, node: ast.Attribute, root_value: Value
    ) -> None:
        if not self._is_checking() or self.being_assigned is None:
            return
        if not self._is_current_method_receiver_node(node.value):
            return
        class_key = self._class_key_for_attribute_target(node, root_value)
        if class_key is None or class_key != self.current_class_key:
            return
        if self._is_class_object_attribute_root(root_value) is False:
            class_type = self.checker.make_type_object(class_key)
            if class_type.is_protocol():
                if class_type.get_declared_symbol(node.attr) is None:
                    self._show_error_if_checking(
                        node,
                        "Protocol members cannot be defined via assignment to self",
                        error_code=ErrorCode.invalid_protocol,
                    )
                # Protocol members must come from the class body (PEP 544), so don't
                # synthesize new members from method-body self assignments.
                return
        class_type = self.checker.make_type_object(class_key)
        existing_symbol = class_type.get_declared_symbol(node.attr)
        existing_attribute = class_type.get_attribute(
            node.attr,
            AttributePolicy(
                on_class=self._is_class_object_attribute_root(root_value) is not False,
                receiver=root_value,
                visitor=self,
                node=node,
            ),
        )
        if existing_symbol is not None and (
            existing_symbol.annotation is not None
            or self._get_transformed_attribute_types(existing_symbol.initializer)
            is not None
            or (
                existing_attribute is not None
                and existing_attribute.value != existing_attribute.declared_value
            )
        ):
            return
        synthetic_class = self.checker.get_synthetic_class(class_key)
        if synthetic_class is None:
            return
        self.checker.make_type_object(class_key).add_declared_symbol(
            node.attr, ClassSymbol(initializer=self.being_assigned)
        )

    def _record_type_attr_read(
        self, typ: object, attr_name: str, node: ast.AST
    ) -> None:
        if (
            self.attribute_checker is not None
            and _is_runtime_class_for_attribute_tracking(typ)
        ):
            self.attribute_checker.record_attribute_read(typ, attr_name, node, self)

    def _record_attr_read_for_value(
        self, root_value: Value, attr_name: str, node: ast.AST
    ) -> None:
        root_value = replace_fallback(root_value)
        if isinstance(root_value, TypedValue):
            if isinstance(root_value.typ, type):
                self._record_type_attr_read(root_value.typ, attr_name, node)
        elif isinstance(root_value, GenericValue):
            if isinstance(root_value.typ, type):
                self._record_type_attr_read(root_value.typ, attr_name, node)
        elif isinstance(root_value, KnownValue):
            obj = root_value.val
            if isinstance(obj, type):
                self._record_type_attr_read(obj, attr_name, node)
            else:
                self._record_type_attr_read(type(obj), attr_name, node)
        elif isinstance(root_value, SubclassValue) and isinstance(
            root_value.typ, TypedValue
        ):
            if isinstance(root_value.typ.typ, type):
                self._record_type_attr_read(root_value.typ.typ, attr_name, node)

    def _maybe_get_attr_value(self, typ: type, attr_name: str) -> Value:
        if self.attribute_checker is not None:
            return self.attribute_checker.get_attribute_value(typ, attr_name)
        else:
            return AnyValue(AnySource.inference)

    def _is_dataclass_initvar_attribute(self, typ: type, attr_name: str) -> bool:
        symbol = self.make_type_object(typ).get_declared_symbol(attr_name)
        if symbol is not None and symbol.is_initvar:
            return True
        return _is_runtime_initvar_attribute(typ, attr_name)

    # Finding unused objects

    def _maybe_record_usage(
        self, module_or_class: object, attribute: str, value: Value
    ) -> None:
        if self.unused_finder is None:
            return

        # in this case class isn't available
        if self.scopes.scope_type() == ScopeType.function_scope and self._is_checking():
            return

        if isinstance(value, KnownValue) and self.current_class is not None:
            # exclude calls within a class (probably in super calls)
            if value.val is self.current_class:
                return

            inner = UnwrapClass.unwrap(value.val, self.options)
            if inner is self.current_class:
                return

        if self.module is not None and isinstance(module_or_class, types.ModuleType):
            self.unused_finder.record(module_or_class, attribute, self.module.__name__)

    @classmethod
    def _get_argument_parser(cls) -> ArgumentParser:
        parser = super()._get_argument_parser()
        parser.add_argument(
            "--find-unused",
            action="store_true",
            default=False,
            help="Find unused functions and classes",
        )
        parser.add_argument(
            "--find-unused-attributes",
            action="store_true",
            default=False,
            help="Find unused class attributes",
        )
        parser.add_argument(
            "--find-unused-call-patterns",
            action="store_true",
            default=False,
            help="Find unused callable patterns",
        )
        parser.add_argument(
            "--config-file",
            type=Path,
            help="Path to a pyproject.toml configuration file",
        )
        parser.add_argument(
            "--display-options",
            action="store_true",
            default=False,
            help="Display the options used for this check, then exit",
        )
        add_arguments(parser)
        return parser

    @classmethod
    # static analysis: ignore[incompatible_override]
    def get_description_for_error_code(cls, code: Error) -> str:
        return code.description

    @classmethod
    # static analysis: ignore[incompatible_override]
    def get_default_directories(
        cls, *, checker: Checker, **kwargs: Any
    ) -> tuple[str, ...]:
        paths = checker.options.get_value_for(Paths)
        return tuple(str(path) for path in paths)

    @classmethod
    def _get_default_settings(cls) -> dict[node_visitor.ErrorCodeInstance, bool] | None:
        return {}

    @classmethod
    def prepare_constructor_kwargs(
        cls, kwargs: Mapping[str, Any], extra_options: Sequence[ConfigOption[Any]] = ()
    ) -> Mapping[str, Any]:
        kwargs = dict(kwargs)
        instances = [*extra_options]
        if "settings" in kwargs:
            for error_code, value in kwargs["settings"].items():
                option_cls = ConfigOption.registry[error_code.name]
                instances.append(option_cls(value, from_command_line=True))
        files = kwargs.pop("files", [])
        if files:
            instances.append(Paths(files, from_command_line=True))
        for name, option_cls in ConfigOption.registry.items():
            if not option_cls.should_create_command_line_option:
                continue
            if name not in kwargs:
                continue
            value = kwargs.pop(name)
            instances.append(option_cls(value, from_command_line=True))
        config_file = kwargs.pop("config_file", None)
        if config_file is None:
            config_filename = cls.config_filename
            if config_filename is not None:
                module = sys.modules[cls.__module__]
                if (
                    safe_isinstance(module, types.ModuleType)
                    and module.__file__ is not None
                ):
                    module_path = Path(module.__file__).parent
                    config_file = module_path / config_filename
        options = Options.from_option_list(instances, config_file_path=config_file)
        if kwargs.pop("display_options", False):
            options.display()  # pragma: no cover
            sys.exit(0)  # pragma: no cover
        kwargs.setdefault("checker", Checker(raw_options=options))
        patch_typing_overload()
        return kwargs

    @classmethod
    def prepare_command_line_environment(cls) -> None:
        setattr(
            builtins, "reveal_type", getattr(typing, "reveal_type", runtime_reveal_type)
        )

    def is_enabled(self, error_code: node_visitor.ErrorCodeInstance) -> bool:
        if not isinstance(error_code, Error):
            return False
        return self.options.is_error_code_enabled(error_code)

    @classmethod
    def perform_final_checks(
        cls, kwargs: Mapping[str, Any]
    ) -> list[node_visitor.Failure]:
        return kwargs["checker"].perform_final_checks()

    @classmethod
    # static analysis: ignore[incompatible_override]
    def _run_on_files(
        cls,
        files: Iterable[str],
        *,
        checker: Checker,
        find_unused: bool = False,
        find_unused_attributes: bool = False,
        find_unused_call_patterns: bool = False,
        attribute_checker: ClassAttributeChecker | None = None,
        unused_finder: UnusedObjectFinder | None = None,
        **kwargs: Any,
    ) -> list[node_visitor.Failure]:  # pragma: no cover
        attribute_checker_enabled = checker.options.is_error_code_enabled_anywhere(
            ErrorCode.attribute_is_never_set
        )
        should_check_unused_attributes = (
            find_unused_attributes
            or checker.options.get_value_for(EnforceNoUnusedAttributes)
        )
        checker.should_check_unused_call_patterns = (
            find_unused_call_patterns
            or checker.options.get_value_for(EnforceNoUnusedCallPatterns)
        )
        if attribute_checker is None:
            inner_attribute_checker_obj = attribute_checker = ClassAttributeChecker(
                enabled=attribute_checker_enabled or should_check_unused_attributes,
                should_check_unused_attributes=should_check_unused_attributes,
                should_serialize=kwargs.get("parallel", False),
                options=checker.options,
                ts_finder=checker.ts_finder,
            )
        else:
            inner_attribute_checker_obj = contextlib.nullcontext()
        if unused_finder is None:
            unused_finder = UnusedObjectFinder(
                checker.options,
                enabled=find_unused or checker.options.get_value_for(EnforceNoUnused),
                print_output=False,
            )
        with inner_attribute_checker_obj as inner_attribute_checker:
            with unused_finder as inner_unused_finder:
                all_failures = super()._run_on_files(
                    files,
                    attribute_checker=(
                        attribute_checker
                        if attribute_checker is not None
                        else inner_attribute_checker
                    ),
                    unused_finder=inner_unused_finder,
                    checker=checker,
                    **kwargs,
                )
        if unused_finder is not None:
            for unused_object in unused_finder.get_unused_objects():
                # Maybe we should switch to a shared structured format for errors
                # so we can share code with normal errors better.
                failure = str(unused_object)
                print(unused_object)
                all_failures.append(
                    {
                        "filename": node_visitor.UNUSED_OBJECT_FILENAME,
                        "absolute_filename": node_visitor.UNUSED_OBJECT_FILENAME,
                        "message": failure + "\n",
                        "description": failure,
                    }
                )
        if attribute_checker is not None:
            all_failures += attribute_checker.all_failures
        return all_failures

    @classmethod
    def check_file_in_worker(
        cls,
        filename: str,
        attribute_checker: ClassAttributeChecker | None = None,
        **kwargs: Any,
    ) -> tuple[list[node_visitor.Failure], Any]:  # pragma: no cover
        failures = cls.check_file(
            filename, attribute_checker=attribute_checker, **kwargs
        )
        return failures, attribute_checker

    @classmethod
    def merge_extra_data(
        cls,
        extra_data: Any,
        attribute_checker: ClassAttributeChecker | None = None,
        **kwargs: Any,
    ) -> None:  # pragma: no cover
        if attribute_checker is None:
            return
        for checker in extra_data:
            if checker is None:
                continue
            for serialized, attrs in checker.class_body_attributes.items():
                attribute_checker.class_body_attributes[serialized] |= attrs
            for serialized, attrs in checker.attributes_read.items():
                attribute_checker.attributes_read[serialized] += attrs
            for serialized, attrs in checker.attributes_set.items():
                attribute_checker.attributes_set[serialized] |= attrs
            for serialized, attrs in checker.inferred_attributes_set.items():
                attribute_checker.inferred_attributes_set[serialized] |= attrs
            for serialized, attrs in checker.attribute_values.items():
                for attr_name, value in attrs.items():
                    attribute_checker.merge_attribute_value(
                        serialized, attr_name, value
                    )
            for serialized, implementations in checker.protocol_implementations.items():
                attribute_checker.protocol_implementations[
                    serialized
                ] |= implementations
            attribute_checker.modules_examined |= checker.modules_examined
            attribute_checker.classes_examined |= checker.classes_examined
            attribute_checker.types_with_dynamic_attrs |= (
                checker.types_with_dynamic_attrs
            )
            attribute_checker.unused_attributes += checker.unused_attributes
            attribute_checker.filename_to_visitor.update(checker.filename_to_visitor)

    # Protocol compliance
    def visit_expression(self, node: ast.AST) -> Value:
        return self.visit(node)


def _maybe_normalize_filename(filename: str) -> str:
    try:
        return str(Path(filename).resolve())
    except OSError:
        return os.path.abspath(filename)


def _is_typeddict_marker_base(base_value: Value) -> bool:
    return isinstance(base_value, KnownValue) and is_typing_name(
        base_value.val, "TypedDict"
    )


def _is_namedtuple_marker_base(base_value: Value) -> bool:
    return isinstance(base_value, KnownValue) and is_typing_name(
        base_value.val, "NamedTuple"
    )


def _iter_type_objects_from_base_value(
    base_value: Value, checker: Checker
) -> Iterable[TypeObject]:
    yield from iter_base_type_objects(base_value, checker)


def _is_namedtuple_like_base_value(base_value: Value, checker: Checker) -> bool:
    return _is_namedtuple_marker_base(base_value) or any(
        tobj.is_namedtuple_like()
        for tobj in _iter_type_objects_from_base_value(base_value, checker)
    )


def _namedtuple_base_fields_from_base_values(
    base_values: Sequence[Value], checker: Checker
) -> set[str]:
    fields: set[str] = set()
    for base_value in base_values:
        for tobj in _iter_type_objects_from_base_value(base_value, checker):
            fields.update(field.name for field in tobj.get_namedtuple_fields())
    return fields


def _populate_runtime_enum_fallback_class(
    runtime_class: type, class_scope_values: Mapping[str, Value]
) -> None:
    for name, value in class_scope_values.items():
        if name.startswith("%") or name in runtime_class.__dict__:
            continue
        if not isinstance(value, KnownValue):
            continue
        try:
            setattr(runtime_class, name, value.val)
        except Exception:
            continue


def _mangle_private_enum_name(class_name: str, attr_name: str) -> str | None:
    if not attr_name.startswith("__") or attr_name.endswith("__"):
        return None
    return f"_{class_name}{attr_name}"


def _enum_ignore_names(value: Value | None) -> set[str]:
    if value is None:
        return set()
    value = replace_fallback(value)
    if isinstance(value, MultiValuedValue):
        member_names = [_enum_ignore_names(subval) for subval in value.vals]
        if not member_names:
            return set()
        shared_names = member_names[0].copy()
        for names in member_names[1:]:
            shared_names &= names
        return shared_names
    if isinstance(value, IntersectionValue):
        intersection_names: set[str] = set()
        for subval in value.vals:
            intersection_names |= _enum_ignore_names(subval)
        return intersection_names
    if isinstance(value, KnownValue) and isinstance(value.val, str):
        return set(value.val.split())
    names = _known_string_sequence_from_simple_value(value)
    return set(names) if names is not None else set()


def _iter_enum_assignment_candidates(
    node: ast.ClassDef, *, visitor: "NameCheckVisitor | None" = None
) -> Iterable[tuple[str, ast.AST]]:
    # Yields ``(name, statement)`` pairs for every member-like statement in the
    # class body. Pass ``visitor`` to also descend into ``if`` blocks whose test
    # the visitor can fold to a known boolean (typically ``sys.version_info``
    # comparisons); without it, only top-level statements are emitted.
    yield from _iter_enum_assignment_candidates_in(node.body, visitor)


def _iter_enum_assignment_candidates_in(
    statements: Sequence[ast.stmt], visitor: "NameCheckVisitor | None"
) -> Iterable[tuple[str, ast.AST]]:
    for statement in statements:
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                if isinstance(target, ast.Name):
                    yield target.id, statement
        elif isinstance(statement, ast.AnnAssign):
            if isinstance(statement.target, ast.Name):
                yield statement.target.id, statement
        elif isinstance(
            statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            yield statement.name, statement
        elif isinstance(statement, ast.If) and visitor is not None:
            # When the test is not statically known, skip the branch entirely
            # rather than yielding from one side; we cannot tell which members
            # would exist at runtime.
            branch = visitor._statically_active_if_branch(statement)
            if branch is not None:
                yield from _iter_enum_assignment_candidates_in(branch, visitor)


def _enum_member_wrapper_flags(node: ast.AST) -> tuple[bool, bool]:
    forced_member = False
    forced_nonmember = False
    target = node
    if isinstance(target, ast.Call):
        target = target.func
    if isinstance(target, ast.Name):
        if target.id == "member":
            forced_member = True
        elif target.id == "nonmember":
            forced_nonmember = True
    elif (
        isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == "enum"
    ):
        if target.attr == "member":
            forced_member = True
        elif target.attr == "nonmember":
            forced_nonmember = True
    return forced_member, forced_nonmember


def _enum_statement_member_decorators(statement: ast.AST) -> tuple[bool, bool]:
    if not isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return False, False

    forced_member = False
    forced_nonmember = False
    for decorator in statement.decorator_list:
        decorator_member, decorator_nonmember = _enum_member_wrapper_flags(decorator)
        forced_member = forced_member or decorator_member
        forced_nonmember = forced_nonmember or decorator_nonmember
    return forced_member, forced_nonmember


def _enum_statement_member_wrapper_call(statement: ast.AST) -> tuple[bool, bool]:
    if isinstance(statement, ast.Assign):
        return _enum_member_wrapper_flags(statement.value)
    if isinstance(statement, ast.AnnAssign) and statement.value is not None:
        return _enum_member_wrapper_flags(statement.value)
    return False, False


def _enum_statement_precise_value(
    statement: ast.AST, visitor: NameCheckVisitor
) -> Value | None:
    value_node: ast.expr | None = None
    if isinstance(statement, ast.Assign):
        value_node = statement.value
    elif isinstance(statement, ast.AnnAssign):
        value_node = statement.value
    if value_node is None:
        return None
    if (
        isinstance(value_node, ast.Name)
        and visitor.current_enum_members is not None
        and value_node.id in visitor.current_enum_members.by_name
    ):
        return KnownValue(visitor.current_enum_members.by_name[value_node.id])
    inferred = safe_getattr(value_node, "inferred_value", None)
    if isinstance(inferred, Value):
        return inferred
    with visitor.catch_errors():
        value = visitor.visit(value_node)
    return value if isinstance(value, Value) else None


def _unwrap_enum_member_wrapper(value: Value) -> tuple[Value, bool, bool]:
    value = replace_fallback(value)
    member_cls = getattr(enum, "member", None)
    nonmember_cls = getattr(enum, "nonmember", None)

    if (
        member_cls is not None
        and isinstance(value, GenericValue)
        and value.typ is member_cls
    ):
        if value.args:
            return value.args[0], True, False
        return AnyValue(AnySource.inference), True, False
    if (
        nonmember_cls is not None
        and isinstance(value, GenericValue)
        and value.typ is nonmember_cls
    ):
        if value.args:
            return value.args[0], False, True
        return AnyValue(AnySource.inference), False, True

    if (
        member_cls is not None
        and isinstance(value, KnownValue)
        and isinstance(value.val, member_cls)
    ):
        return KnownValue(value.val.value), True, False
    if (
        nonmember_cls is not None
        and isinstance(value, KnownValue)
        and isinstance(value.val, nonmember_cls)
    ):
        return KnownValue(value.val.value), False, True
    return value, False, False


def _is_nonmember_enum_assignment_value(
    value: Value, checker: NameCheckVisitor
) -> bool:
    """Whether an Enum class-body assignment should stay a non-member.

    Enum ignores callables and descriptor-like objects (e.g. ``property``),
    so we check assignability to both callable and descriptor protocols.
    """
    if value in (VOID, UNINITIALIZED_VALUE) or isinstance(value, ReferencingValue):
        return False
    value = replace_fallback(value)
    callable_or_descriptor = TypedValue(collections.abc.Callable) | TypedValue(
        _SupportsDescriptorGet
    )
    return not isinstance(
        has_relation(callable_or_descriptor, value, Relation.ASSIGNABLE, checker),
        CanAssignError,
    )


def _runtime_object_for_enum_member(value: Value) -> object:
    if isinstance(value, InputSigValue):
        return object()
    if value in (VOID, UNINITIALIZED_VALUE) or isinstance(value, ReferencingValue):
        return object()
    value = replace_fallback(value)
    if isinstance(value, MultiValuedValue):
        member_values = [
            _runtime_object_for_enum_member(subval) for subval in value.vals
        ]
        first_value = member_values[0]
        if all(initializer is first_value for initializer in member_values):
            return first_value
        return object()
    elif isinstance(value, IntersectionValue):
        member_values = [
            _runtime_object_for_enum_member(subval) for subval in value.vals
        ]
        first_value = member_values[0]
        if all(initializer is first_value for initializer in member_values):
            return first_value
        return object()
    elif isinstance(value, KnownValue):
        return value.val
    elif isinstance(
        value,
        (
            AnyValue,
            SyntheticClassObjectValue,
            SyntheticModuleValue,
            UnboundMethodValue,
            TypedValue,
            SubclassValue,
            TypeFormValue,
            PredicateValue,
            NotValue,
        ),
    ):
        return object()
    else:
        assert_never(value)


def _extract_keywords(keywords: Sequence[ast.keyword]) -> dict[str, ast.expr]:
    keywords_dict = {}
    for keyword in keywords:
        if keyword.arg is None:
            continue
        keywords_dict[keyword.arg] = keyword.value
    return keywords_dict


def _extract_bool(expr: ast.expr | None, default: bool) -> bool:
    if expr is None:
        return default
    value = _get_bool_literal(expr)
    if value is None:
        return default
    return value


def _dataclass_info_from_transform_info_and_options(
    info: DataclassTransformInfo, keywords: Mapping[str, ast.expr]
) -> DataclassInfo:
    return DataclassInfo(
        init=_extract_bool(keywords.get("init"), True),
        eq=_extract_bool(keywords.get("eq"), info.eq_default),
        frozen=_extract_bool(keywords.get("frozen"), info.frozen_default),
        unsafe_hash=_extract_bool(keywords.get("unsafe_hash"), False),
        match_args=_extract_bool(keywords.get("match_args"), True),
        order=_extract_bool(keywords.get("order"), info.order_default),
        slots=_extract_bool(keywords.get("slots"), False),
        kw_only_default=_extract_bool(keywords.get("kw_only"), info.kw_only_default),
        field_specifiers=info.field_specifiers,
    )


def _get_bool_literal(node: ast.AST) -> bool | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return node.value
    return None


def _get_bool_value(value: Value, ctx: NameCheckVisitor) -> bool | None:
    if is_equivalent(value, KnownValue(True), ctx):
        return True
    if is_equivalent(value, KnownValue(False), ctx):
        return False
    return None


def _is_known_decorator(value: Value, decorator: object) -> bool:
    if value is UNINITIALIZED_VALUE:
        return False
    if isinstance(value, (ReferencingValue, InputSigValue)):
        return False
    value = replace_fallback(value)
    return isinstance(value, KnownValue) and value.val is decorator


def _merge_dataclass_transform_infos(
    infos: Sequence[DataclassTransformInfo],
) -> DataclassTransformInfo:

    def _merge_bool(values: Sequence[bool | None]) -> bool:
        bool_values = {value for value in values if isinstance(value, bool)}
        return next(iter(bool_values))

    field_specifiers: list[Value] = []
    for info in infos:
        for field_specifier in info.field_specifiers:
            if field_specifier not in field_specifiers:
                field_specifiers.append(field_specifier)
    return DataclassTransformInfo(
        eq_default=_merge_bool([info.eq_default for info in infos]),
        frozen_default=_merge_bool([info.frozen_default for info in infos]),
        kw_only_default=_merge_bool([info.kw_only_default for info in infos]),
        order_default=_merge_bool([info.order_default for info in infos]),
        field_specifiers=tuple(field_specifiers),
    )


def _class_body_defines_slots(node: ast.ClassDef) -> bool:
    for statement in node.body:
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                if isinstance(target, ast.Name) and target.id == "__slots__":
                    return True
        elif isinstance(statement, ast.AnnAssign) and isinstance(
            statement.target, ast.Name
        ):
            if statement.target.id == "__slots__":
                return True
    return False


def _known_string_sequence_from_simple_value(
    value: SimpleType,
) -> tuple[str, ...] | None:
    if isinstance(value, KnownValue):
        raw = value.val
        if isinstance(raw, str):
            return (raw,)
        if isinstance(raw, (tuple, list, set, frozenset)):
            return tuple(item for item in raw if isinstance(item, str))
        return None
    elif isinstance(value, SequenceValue):
        members = value.get_member_sequence()
        if members is None:
            return None
        output: list[str] = []
        for member in members:
            member = replace_fallback(member)
            if isinstance(member, KnownValue) and isinstance(member.val, str):
                output.append(member.val)
            else:
                return None
        return tuple(output)
    elif isinstance(
        value,
        (
            AnyValue,
            SyntheticClassObjectValue,
            SyntheticModuleValue,
            UnboundMethodValue,
            TypedValue,
            SubclassValue,
            TypeFormValue,
            PredicateValue,
            NotValue,
        ),
    ):
        return None
    else:
        assert_never(value)


def _known_string_sequence_values(value: Value | None) -> tuple[str, ...] | None:
    if value is None:
        return None
    value = replace_fallback(value)
    if isinstance(value, MultiValuedValue):
        members = [_known_string_sequence_values(subval) for subval in value.vals]
        if not members or any(member is None for member in members):
            return None
        first = members[0]
        assert first is not None
        if all(member == first for member in members[1:]):
            return first
        return None
    if isinstance(value, IntersectionValue):
        intersection_members: list[tuple[str, ...]] = []
        for subval in value.vals:
            member = _known_string_sequence_values(subval)
            if member is not None:
                intersection_members.append(member)
        if not intersection_members:
            return None
        first_member = intersection_members[0]
        if all(member == first_member for member in intersection_members[1:]):
            return first_member
        return None
    return _known_string_sequence_from_simple_value(value)


@dataclass(frozen=True)
class _AttributeRootClassInfo:
    class_key: ClassKey | None
    is_class_object: bool | None
    is_subscripted_class_alias: bool = False


def _merge_attribute_root_class_info(
    infos: Iterable[_AttributeRootClassInfo],
) -> _AttributeRootClassInfo:
    infos = tuple(infos)
    class_keys = {info.class_key for info in infos if info.class_key is not None}
    kinds = {info.is_class_object for info in infos if info.is_class_object is not None}
    return _AttributeRootClassInfo(
        class_key=next(iter(class_keys)) if len(class_keys) == 1 else None,
        is_class_object=next(iter(kinds)) if len(kinds) == 1 else None,
        is_subscripted_class_alias=any(
            info.is_subscripted_class_alias for info in infos
        ),
    )


def _attribute_root_class_info(value: Value) -> _AttributeRootClassInfo:
    if isinstance(value, PartialValue):
        if value.operation is PartialValueOperation.SUBSCRIPT:
            root_info = _attribute_root_class_info(value.root)
            if root_info.is_class_object is True:
                return replace(root_info, is_subscripted_class_alias=True)
        value = value.runtime_value
    if isinstance(value, AnnotatedValue):
        return _attribute_root_class_info(value.value)
    if isinstance(value, SubclassValue) and isinstance(value.typ, TypeVarValue):
        return _AttributeRootClassInfo(class_key=None, is_class_object=True)
    value = replace_fallback(value)
    if isinstance(value, (MultiValuedValue, IntersectionValue)):
        return _merge_attribute_root_class_info(
            _attribute_root_class_info(subval) for subval in value.vals
        )
    return _AttributeRootClassInfo(
        class_key=receiver_key_from_value(value),
        is_class_object=is_definitely_class_object_value(value),
    )


def _normalize_slot_names(raw_names: Iterable[str]) -> tuple[tuple[str, ...], bool]:
    names: list[str] = []
    has_dict = False
    for name in raw_names:
        if name == "__dict__":
            has_dict = True
            continue
        if name == "__weakref__":
            continue
        names.append(name)
    return tuple(names), has_dict


def _is_dataclass_kw_only_marker_value(value: Value) -> bool:
    marker = getattr(dataclasses, "KW_ONLY", None)
    if marker is None:
        return False
    value = replace_fallback(value)
    if isinstance(value, AnnotatedValue):
        return _is_dataclass_kw_only_marker_value(value.value)
    if isinstance(value, MultiValuedValue):
        return any(_is_dataclass_kw_only_marker_value(subval) for subval in value.vals)
    return isinstance(value, KnownValue) and value.val is marker


def _is_absent_dataclass_default_value(value: Value) -> bool:
    value = replace_fallback(value)
    if isinstance(value, MultiValuedValue):
        return all(_is_absent_dataclass_default_value(subval) for subval in value.vals)
    elif isinstance(value, IntersectionValue):
        return any(_is_absent_dataclass_default_value(subval) for subval in value.vals)
    elif isinstance(value, KnownValue):
        return value.val is Ellipsis or value.val is dataclasses.MISSING
    elif isinstance(
        value,
        (
            AnyValue,
            SyntheticClassObjectValue,
            SyntheticModuleValue,
            UnboundMethodValue,
            TypedValue,
            SubclassValue,
            TypeFormValue,
            PredicateValue,
            NotValue,
        ),
    ):
        return False
    else:
        assert_never(value)


def _callable_return_type_from_signature(
    signature: MaybeSignature, *, checker: NameCheckVisitor
) -> Value | None:
    if isinstance(signature, BoundMethodSignature):
        signature = signature.get_signature(ctx=checker)
    if isinstance(signature, Signature):
        return signature.return_value
    if isinstance(signature, OverloadedSignature):
        if not signature.signatures:
            return None
        return unite_values(*(sig.return_value for sig in signature.signatures))
    return None


def _default_factory_return_value(
    factory: Value, *, checker: NameCheckVisitor
) -> Value | None:
    with checker.catch_errors() as call_errors:
        return_value = checker.check_call(None, factory, ())
    if not call_errors:
        return return_value
    signature = checker.signature_from_value(factory)
    return _callable_return_type_from_signature(signature, checker=checker)


def _specialize_first_positional_parameter_type_in_signature(
    signature: Signature, expected_return: Value, *, visitor: NameCheckVisitor
) -> Value | None:
    parameter_type = _first_positional_parameter_type_in_signature(signature)
    if parameter_type is None:
        return None
    typevar_map = visitor.get_tv_map(signature.return_value, expected_return)
    if isinstance(typevar_map, CanAssignError):
        return None
    if not signature.all_typevars:
        return parameter_type
    return parameter_type.substitute_typevars(typevar_map)


def _first_positional_parameter_type_in_signature(signature: Signature) -> Value | None:
    for parameter in signature.parameters.values():
        if parameter.kind in (
            ParameterKind.POSITIONAL_ONLY,
            ParameterKind.POSITIONAL_OR_KEYWORD,
        ):
            return parameter.annotation
    variadic_param = signature.get_param_of_kind(ParameterKind.VAR_POSITIONAL)
    if variadic_param is not None:
        return _first_argument_type_for_var_positional_annotation(
            variadic_param.annotation
        )
    return None


def _first_argument_type_for_var_positional_annotation(annotation: Value) -> Value:
    annotation = replace_known_sequence_value(annotation)
    if isinstance(annotation, AnnotatedValue):
        annotation = annotation.value
    if isinstance(annotation, SequenceValue) and annotation.typ is tuple:
        if annotation.members:
            return annotation.members[0][1]
        return annotation
    if (
        isinstance(annotation, GenericValue)
        and annotation.typ is tuple
        and len(annotation.args) == 1
    ):
        return annotation.args[0]
    return annotation


def _callable_first_positional_parameter_type(
    signature: MaybeSignature, *, visitor: NameCheckVisitor
) -> Value | None:
    if isinstance(signature, BoundMethodSignature):
        signature = signature.get_signature(ctx=visitor)
    if isinstance(signature, Signature):
        return _first_positional_parameter_type_in_signature(signature)
    if isinstance(signature, OverloadedSignature):
        if not signature.signatures:
            return None
        parameter_types: list[Value] = []
        for overload in signature.signatures:
            parameter_type = _first_positional_parameter_type_in_signature(overload)
            if parameter_type is None:
                continue
            parameter_types.append(parameter_type)
        if not parameter_types:
            return None
        return unite_values(*parameter_types)
    return None


def _callable_first_positional_parameter_type_for_return(
    signature: MaybeSignature, expected_return: Value, *, visitor: NameCheckVisitor
) -> Value | None:
    if isinstance(signature, BoundMethodSignature):
        signature = signature.get_signature(ctx=visitor)
    if isinstance(signature, Signature):
        return _specialize_first_positional_parameter_type_in_signature(
            signature, expected_return, visitor=visitor
        )
    if isinstance(signature, OverloadedSignature):
        parameter_types: list[Value] = []
        for overload in signature.signatures:
            parameter_type = _specialize_first_positional_parameter_type_in_signature(
                overload, expected_return, visitor=visitor
            )
            if parameter_type is not None:
                parameter_types.append(parameter_type)
        if parameter_types:
            return unite_values(*parameter_types)
    return _callable_first_positional_parameter_type(signature, visitor=visitor)


def _get_dataclass_post_init_node(
    node: ast.ClassDef,
) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    for stmt in node.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if stmt.name == "__post_init__":
                return stmt
    return None


def _variance_to_observed_polarity(variance: Variance) -> int:
    if variance is Variance.COVARIANT:
        return 1
    if variance is Variance.CONTRAVARIANT:
        return -1
    return 0


def _variance_is_compatible_with_usage(
    variance: Variance, used_polarities: set[int]
) -> bool:
    if (
        not used_polarities
        or variance is Variance.INVARIANT
        or variance is Variance.INFERRED
    ):
        return True
    if variance is Variance.COVARIANT:
        return -1 not in used_polarities
    return 1 not in used_polarities


def is_typing_object(value: object, typing_name: str) -> bool:
    if isinstance(value, PartialCallValue):
        runtime_val = replace_fallback(value.runtime_value)
        return isinstance(runtime_val, TypedValue) and is_typing_name(
            runtime_val.typ, typing_name
        )
    if isinstance(value, Value):
        value = replace_fallback(value)
        if isinstance(value, KnownValue):
            return is_instance_of_typing_name(value.val, typing_name)
        return False
    return is_instance_of_typing_name(value, typing_name)


def _type_param_value_from_value(
    value: Value, visitor: NameCheckVisitor
) -> TypeParam | None:
    if isinstance(value, SyntheticTypeFormValue):
        return _type_param_value_from_value(value.inner_type, visitor)
    if isinstance(value, TypeVarValue):
        return value.typevar_param
    if isinstance(value, TypeVarTupleValue):
        return value.typevar_tuple_param
    if isinstance(value, InputSigValue):
        if isinstance(value.input_sig, ParamSpecParam):
            return value.input_sig
        return None
    return make_type_param_from_value(value, visitor=visitor)


def _count_starred_type_param_args(slice_node: ast.AST) -> int:
    if isinstance(slice_node, ast.Tuple):
        return sum(isinstance(elt, ast.Starred) for elt in slice_node.elts)
    return int(isinstance(slice_node, ast.Starred))


def _base_conversion_is_imprecise(
    base_value: Value, checker: Checker, *, owner: ClassKey
) -> bool:
    converted = direct_bases_from_values([base_value], checker, owner=owner)
    return any(isinstance(base, AnyValue) for base in converted)


def _mangle_class_attribute_name(class_name: str, attribute_name: str) -> str:
    if attribute_name.startswith("__") and not attribute_name.endswith("__"):
        return f"_{class_name}{attribute_name}"
    return attribute_name


def _property_mutator(node: FunctionNode) -> tuple[PropertyAccessKind, str] | None:
    if isinstance(node, ast.Lambda):
        return None
    for decorator in node.decorator_list:
        # TODO: this is not a precise way to recognize property mutators
        if (
            isinstance(decorator, ast.Attribute)
            and decorator.attr in {"setter", "deleter"}
            and isinstance(decorator.value, ast.Name)
        ):
            access_kind = (
                PropertyAccessKind.write
                if decorator.attr == "setter"
                else PropertyAccessKind.delete
            )
            return access_kind, decorator.value.id
    return None


def _class_body_attribute_names(node: ast.ClassDef) -> Iterable[str]:
    for statement in node.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield _mangle_class_attribute_name(node.name, statement.name)
        elif isinstance(statement, ast.Assign):
            for target in statement.targets:
                yield from _attribute_names_from_assignment_target(target, node.name)
        elif isinstance(statement, ast.AnnAssign):
            yield from _attribute_names_from_assignment_target(
                statement.target, node.name
            )
        elif _AST_TYPE_ALIAS is not None and isinstance(statement, _AST_TYPE_ALIAS):
            statement_name = safe_getattr(statement, "name", None)
            if isinstance(statement_name, ast.Name):
                yield _mangle_class_attribute_name(node.name, statement_name.id)


def _attribute_names_from_assignment_target(
    target: ast.AST, class_name: str
) -> Iterable[str]:
    if isinstance(target, ast.Name):
        yield _mangle_class_attribute_name(class_name, target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            yield from _attribute_names_from_assignment_target(elt, class_name)


def _value_contains_self(value: Value | None) -> bool:
    if value is None:
        return False
    for subvalue in value.walk_unique_values():
        if is_self_typevar_value(subvalue):
            return True
    return False


def is_self_typevar_value(value: Value) -> bool:
    return isinstance(value, TypeVarValue) and value.typevar_param.is_self


def _base_expression_contains_self(value: Value) -> bool:
    if isinstance(value, AnnotatedValue):
        return _base_expression_contains_self(value.value)
    if isinstance(value, PartialValue):
        return _base_expression_contains_self(value.root) or any(
            _base_expression_contains_self(member) for member in value.members
        )
    if _is_self_expression_value(value):
        return True
    value = replace_fallback(value)
    if isinstance(value, GenericValue):
        return any(_base_expression_contains_self(arg) for arg in value.args)
    if isinstance(value, SubclassValue):
        return _base_expression_contains_self(value.typ)
    if isinstance(value, MultiValuedValue):
        return any(_base_expression_contains_self(subvalue) for subvalue in value.vals)
    if isinstance(value, IntersectionValue):
        return any(_base_expression_contains_self(subvalue) for subvalue in value.vals)
    return False


def _is_self_expression_value(value: Value) -> bool:
    if isinstance(value, AnnotatedValue):
        return _is_self_expression_value(value.value)
    if is_self_typevar_value(value):
        return True
    if isinstance(value, KnownValueWithTypeVars):
        return is_typing_name(value.val, "Self")
    return isinstance(value, KnownValue) and is_typing_name(value.val, "Self")


def _is_literal_self_expression_value(value: Value) -> bool:
    if isinstance(value, AnnotatedValue):
        return _is_literal_self_expression_value(value.value)
    if isinstance(value, KnownValueWithTypeVars):
        return is_typing_name(value.val, "Self")
    return isinstance(value, KnownValue) and is_typing_name(value.val, "Self")


def _function_signature_contains_self(info: FunctionInfo) -> bool:
    if _value_contains_self(info.return_annotation):
        return True
    return any(
        _value_contains_self(param_info.param.annotation)
        for param_info in info.params
        if not (
            param_info.is_self
            and isinstance(param_info.node, ast.arg)
            and param_info.node.annotation is None
        )
    )


def _value_carries_self_binding(value: Value) -> bool:
    if isinstance(value, KnownValueWithTypeVars) and any(
        param.is_self for param, _ in value.typevars.iter_typevars()
    ):
        return True
    return any(is_self_typevar_value(subval) for subval in value.walk_values())


def _is_dataclass_classvar_final(expr: AnnotationExpr) -> bool:
    qualifier_order = [
        qualifier
        for qualifier, _ in expr.qualifiers
        if qualifier in {Qualifier.Final, Qualifier.ClassVar}
    ]
    return qualifier_order == [Qualifier.Final, Qualifier.ClassVar]


def _is_typealiastype_value(value: Value) -> bool:
    value = replace_fallback(value)
    return isinstance(value, KnownValue) and (
        is_typing_name(value.val, "TypeAliasType")
    )


def _is_type_alias_specialization_symbol_composite(root_composite: Composite) -> bool:
    alias_root = get_type_alias_root(root_composite.value)
    if alias_root is None:
        return False
    varname = root_composite.varname
    return varname is not None and varname.varname == alias_root.name


def _runtime_value_for_pep613_alias(alias_value: TypeAliasValue) -> Value:
    runtime_value = alias_value.get_value()
    if isinstance(runtime_value, TypeAliasValue):
        return _runtime_value_for_pep613_alias(runtime_value)
    if isinstance(runtime_value, TypedValue) and isinstance(runtime_value.typ, type):
        return KnownValue(runtime_value.typ)
    return runtime_value


def _runtime_value_for_pep695_alias(
    alias_value: TypeAliasValue, alias_obj: object | None
) -> Value:
    if alias_obj is not None:
        return KnownValue(alias_obj)
    return TypedValue(getattr(typing, "TypeAliasType", typing_extensions.TypeAliasType))


def _get_runtime_type_alias_value_node(node: ast.Call) -> ast.AST | None:
    if len(node.args) >= 2:
        return node.args[1]
    for keyword in node.keywords:
        if keyword.arg == "value":
            return keyword.value
    return None


def _runtime_type_alias_self_reference(value_node: ast.AST, name: str) -> bool:
    return any(subnode.id == name for subnode, _ in _iter_loaded_name_nodes(value_node))


def _iter_loaded_name_nodes(
    value_node: ast.AST,
    *,
    allow_string_parse: bool = False,
    guard_union_slices: bool = False,
) -> Iterable[tuple[ast.Name, bool]]:
    def walk(
        node: ast.AST, guarded: bool, allow_string_parse: bool
    ) -> Iterable[tuple[ast.Name, bool]]:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            yield node, guarded
            return
        if guard_union_slices and isinstance(node, ast.Subscript):
            yield from walk(node.value, guarded, allow_string_parse)
            yield from walk(
                node.slice, not _is_union_subscript_root(node.value), allow_string_parse
            )
            return
        if allow_string_parse and isinstance(node, ast.Constant):
            parsed = _parse_string_annotation_expr(node.value, node)
            if parsed is not None:
                yield from walk(parsed, guarded, False)
                return
        for child in ast.iter_child_nodes(node):
            yield from walk(child, guarded, allow_string_parse)

    yield from walk(value_node, False, allow_string_parse)


def build_stacked_scopes(
    module: types.ModuleType | None,
    simplification_limit: int | None = None,
    *,
    options: Options,
) -> StackedScopes:
    # Build a StackedScopes object.
    # Not part of stacked_scopes.py to avoid a circular dependency.
    if module is None:
        module_vars = {"__name__": TypedValue(str), "__file__": TypedValue(str)}
    else:
        module_vars = {}
        try:
            annotations = module.__annotations__
        except Exception:
            annotations = {}
        for key, value in module.__dict__.items():
            # Let the import visitor bind the imported value. A lazy proxy from
            # the module dictionary would take precedence over that value.
            if sys.version_info >= (3, 15) and type(value) is types.LazyImportType:
                continue
            expr = annotation_expr_from_annotations(
                annotations, key, globals=module.__dict__
            )
            if expr is not None:
                val, _ = expr.maybe_unqualify({Qualifier.TypeAlias, Qualifier.Final})
            else:
                val = None
            if val is None:
                for transformer in options.get_value_for(TransformGlobals):
                    maybe_val = transformer(value)
                    if maybe_val is not None:
                        val = maybe_val
                if val is None:
                    val = KnownValue(value)
            module_vars[key] = val
    return StackedScopes(module_vars, module, simplification_limit=simplification_limit)


def _collect_unguarded_type_alias_refs(value_node: ast.AST) -> set[str]:
    return {
        node.id
        for node, guarded in _iter_loaded_name_nodes(
            value_node, allow_string_parse=True, guard_union_slices=True
        )
        if not guarded
    }


def _is_union_subscript_root(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Name)
        and node.id == "Union"
        or isinstance(node, ast.Attribute)
        and node.attr == "Union"
    )


def _parse_string_annotation_expr(
    value: object, error_node: ast.AST
) -> ast.expr | None:
    if not isinstance(value, str):
        return None
    parse_source = value
    if "\n" in parse_source or "\r" in parse_source:
        parse_source = f"({parse_source})"
    try:
        parsed = ast.parse(parse_source, mode="eval")
    except SyntaxError:
        return None
    if hasattr(error_node, "lineno") and error_node.lineno > 1:
        ast.increment_lineno(parsed, error_node.lineno - 1)
    return parsed.body


def _looks_like_implicit_type_alias_expr(node: ast.AST) -> bool:
    """Heuristic to avoid reporting alias-parse errors for non-type expressions."""
    if isinstance(node, ast.Name):
        return True
    if isinstance(node, ast.Attribute):
        return _looks_like_implicit_type_alias_expr(node.value)
    if isinstance(node, ast.Constant):
        return isinstance(
            node.value, (str, bytes, int, bool, type(None), type(Ellipsis))
        )
    if isinstance(node, ast.Starred):
        return _looks_like_implicit_type_alias_expr(node.value)
    if isinstance(node, ast.BinOp):
        return (
            isinstance(node.op, ast.BitOr)
            and _looks_like_implicit_type_alias_expr(node.left)
            and _looks_like_implicit_type_alias_expr(node.right)
        )
    if isinstance(node, ast.Subscript):
        return _looks_like_implicit_type_alias_expr(
            node.value
        ) and _looks_like_implicit_type_alias_expr(node.slice)
    if isinstance(node, (ast.Tuple, ast.List)):
        return all(_looks_like_implicit_type_alias_expr(elt) for elt in node.elts)
    return False


def _is_qualifier_like_implicit_type_alias_expr(
    node: ast.AST, visitor: NameCheckVisitor
) -> bool:
    root_node = node.value if isinstance(node, ast.Subscript) else node
    root_value = value_from_ast(root_node, visitor=visitor, error_on_unrecognized=False)
    qualifier_names = {
        "Required",
        "NotRequired",
        "ReadOnly",
        "Final",
        "ClassVar",
        "InitVar",
    }
    for subval in flatten_values(root_value, unwrap_annotated=True):
        candidate: object | None = None
        if isinstance(subval, KnownValue):
            candidate = subval.val
        elif isinstance(subval, TypedValue):
            candidate = subval.typ
        elif isinstance(subval, GenericValue):
            candidate = subval.typ
        if candidate is dataclasses.InitVar:
            return True
        if candidate is not None and any(
            is_typing_name(candidate, qualifier_name)
            for qualifier_name in qualifier_names
        ):
            return True
    return False


def _implicit_type_alias_expr_could_be_type(
    node: ast.AST, visitor: NameCheckVisitor
) -> bool:
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
        resolved, _ = visitor.resolve_name(node, suppress_errors=True)
        return isinstance(
            resolved, AnyValue
        ) or _is_valid_implicit_type_alias_ref_value(resolved, visitor)
    if isinstance(node, ast.Attribute):
        value = value_from_ast(node, visitor=visitor, error_on_unrecognized=False)
        return isinstance(value, AnyValue) or _is_valid_implicit_type_alias_ref_value(
            value, visitor
        )
    if isinstance(node, ast.Subscript):
        return _implicit_type_alias_expr_could_be_type(
            node.value, visitor
        ) and _implicit_type_alias_expr_could_be_type(node.slice, visitor)
    if isinstance(node, ast.Starred):
        return _implicit_type_alias_expr_could_be_type(node.value, visitor)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _implicit_type_alias_expr_could_be_type(
            node.left, visitor
        ) and _implicit_type_alias_expr_could_be_type(node.right, visitor)
    if isinstance(node, (ast.Tuple, ast.List)):
        return all(
            _implicit_type_alias_expr_could_be_type(elt, visitor) for elt in node.elts
        )
    return True


def _is_valid_implicit_type_alias_ref_value(
    value: Value, visitor: NameCheckVisitor
) -> bool:
    return _is_valid_implicit_type_alias_name_value(value) or (
        _type_param_identity(value, visitor) is not None
    )


def _contains_implicit_type_alias_syntax(node: ast.AST) -> bool:
    return any(
        isinstance(subnode, ast.Subscript)
        or isinstance(subnode, ast.Starred)
        or isinstance(subnode, ast.BinOp)
        and isinstance(subnode.op, ast.BitOr)
        for subnode in ast.walk(node)
    )


def _is_explicit_any_alias_expr(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Name)
        and node.id == "Any"
        or (isinstance(node, ast.Attribute) and node.attr == "Any")
    )


def _is_valid_inferred_type_alias_type_param(type_param: object) -> bool:
    if isinstance(type_param, (TypeVarParam, ParamSpecParam, TypeVarTupleParam)):
        return True
    return (
        is_typing_object(type_param, "TypeVar")
        or is_typing_object(type_param, "TypeVarTuple")
        or is_typing_object(type_param, "ParamSpec")
    )


def _is_valid_implicit_type_alias_name_value(value: Value) -> bool:
    if isinstance(value, AnnotatedValue):
        return _is_valid_implicit_type_alias_name_value(value.value)
    if isinstance(value, PartialValue):
        if value.operation is PartialValueOperation.BITOR:
            return _is_valid_implicit_type_alias_name_value(value.root) and all(
                _is_valid_implicit_type_alias_name_value(member)
                for member in value.members
            )
        if value.operation is PartialValueOperation.SUBSCRIPT:
            return _is_valid_implicit_type_alias_name_value(value.root) and all(
                _is_valid_implicit_type_alias_name_value(member)
                for member in value.members
            )
        return False
    if isinstance(value, TypeAliasValue):
        return True
    if _is_self_expression_value(value):
        return True
    value = replace_fallback(value)
    if isinstance(value, MultiValuedValue):
        return all(
            _is_valid_implicit_type_alias_name_value(subval) for subval in value.vals
        )
    elif isinstance(value, IntersectionValue):
        return all(
            _is_valid_implicit_type_alias_name_value(subval) for subval in value.vals
        )
    elif isinstance(value, (TypeFormValue, TypeVarValue, SubclassValue)):
        return True
    elif isinstance(value, AnyValue):
        return False
    elif isinstance(value, KnownValue):
        if value.val is None:
            return True
        return is_definitely_class_object_value(value) or _is_typing_alias_value(
            value.val
        )
    elif isinstance(value, SimpleType):
        return is_definitely_class_object_value(value)
    else:
        assert_never(value)


def _as_typevar_value(value: Value) -> TypeVarValue | None:
    while isinstance(value, AnnotatedValue):
        value = value.value
    if isinstance(value, TypeVarValue):
        return value
    return None


def _same_constrained_typevar_constraints(
    left: Value, right: Value
) -> Sequence[Value] | None:
    left_typevar = _as_typevar_value(left)
    right_typevar = _as_typevar_value(right)
    if left_typevar is None or right_typevar is None:
        return None
    if (
        left_typevar.typevar_param.typevar is not right_typevar.typevar_param.typevar
        and left_typevar.typevar_param.typevar != right_typevar.typevar_param.typevar
    ):
        return None
    left_constraints = tuple(left_typevar.typevar_param.constraints)
    right_constraints = tuple(right_typevar.typevar_param.constraints)
    if not left_constraints or len(left_constraints) != len(right_constraints):
        return None
    if any(
        left_constraint != right_constraint
        for left_constraint, right_constraint in zip(
            left_constraints, right_constraints
        )
    ):
        return None
    return left_constraints


def _type_param_identity(value: Value, visitor: NameCheckVisitor) -> object | None:
    type_param = _type_param_value_from_value(value, visitor)
    if type_param is not None:
        return type_param.typevar
    return None


def _is_runtime_literal_index(value: Value) -> bool:
    if isinstance(value, InputSigValue):
        return False
    if value in (VOID, UNINITIALIZED_VALUE) or isinstance(value, ReferencingValue):
        return False
    value = replace_fallback(value)
    if isinstance(value, MultiValuedValue):
        return all(_is_runtime_literal_index(subval) for subval in value.vals)
    elif isinstance(value, IntersectionValue):
        return any(_is_runtime_literal_index(subval) for subval in value.vals)
    elif isinstance(value, KnownValue):
        return True
    elif isinstance(value, SequenceValue) and value.typ is tuple:
        members = value.get_member_sequence()
        return members is not None and all(
            isinstance(member, KnownValue) for member in members
        )
    elif isinstance(
        value,
        (
            AnyValue,
            SyntheticClassObjectValue,
            SyntheticModuleValue,
            UnboundMethodValue,
            TypedValue,
            SubclassValue,
            TypeFormValue,
            PredicateValue,
            NotValue,
        ),
    ):
        return False
    else:
        assert_never(value)


def _should_use_static_annotation_subscript(value: Value) -> bool:
    if isinstance(value, AnnotatedValue):
        return _should_use_static_annotation_subscript(value.value)
    if _is_self_expression_value(value):
        return True
    if not isinstance(value, KnownValue):
        return False
    root = value.val
    return (
        root is typing.Callable
        or root is collections.abc.Callable
        or is_typing_name(root, "Callable")
        or is_typing_name(root, "Annotated")
        or root is AsynqCallable
    )


def _should_use_static_annotation_subscript_on_import_failure(value: Value) -> bool:
    if isinstance(value, AnnotatedValue):
        return _should_use_static_annotation_subscript_on_import_failure(value.value)
    if not isinstance(value, KnownValue):
        return False
    root = value.val
    return (
        root is typing.Iterable
        or root is collections.abc.Iterable
        or is_typing_name(root, "Iterable")
    )


def get_task_cls(fn: object) -> type[Any]:
    """Returns the task class for an async function."""
    assert asynq is not None

    if hasattr(fn, "task_cls"):
        cls = fn.task_cls
    elif hasattr(fn, "decorator") and hasattr(fn.decorator, "task_cls"):
        cls = fn.decorator.task_cls
    else:
        cls = asynq.AsyncTask

    if cls is None:  # @async_proxy()
        return asynq.FutureBase
    else:
        return cls


def _all_names_unused(
    elts: Iterable[ast.AST], unused_name_nodes: Container[ast.AST]
) -> bool:
    """Given the left-hand side of an assignment, returns whether all names assigned to are unused.

    elts is a list of assignment nodes, which may contain nested lists or tuples. unused_name_nodes
    is a list of Name nodes corresponding to unused variables.

    """
    for elt in elts:
        if isinstance(elt, (ast.List, ast.Tuple)):
            if not _all_names_unused(elt.elts, unused_name_nodes):
                return False
        if elt not in unused_name_nodes:
            return False
    return True


def _contains_node(elts: Iterable[ast.AST], node: ast.AST) -> bool:
    """Given a list of assignment targets (elts), return whether it contains the given Name node."""
    for elt in elts:
        if isinstance(elt, (ast.List, ast.Tuple)):
            if _contains_node(elt.elts, node):
                return True
        if elt is node:
            return True
    return False


def _static_hasattr(value: object, attr: str) -> bool:
    """Returns whether this value has the given attribute, ignoring __getattr__ overrides."""
    try:
        object.__getattribute__(value, attr)
    except AttributeError:
        return False
    else:
        return True


def _has_annotation_for_attr(typ: type, attr: str) -> bool:
    try:
        return attr in typ.__annotations__
    except Exception:
        # __annotations__ doesn't exist or isn't a dict
        return False


def _unused_attribute_path(typ: type, attr_name: str) -> str:
    return f"{typ.__module__}.{typ.__qualname__}.{attr_name}"


def _is_runtime_initvar_attribute(typ: type, attr_name: str) -> bool:
    try:
        annotations = typ.__annotations__
    except Exception:
        return False
    annotation = annotations.get(attr_name)
    if annotation is None:
        return False
    if annotation is dataclasses.InitVar:
        return True
    if isinstance(annotation, dataclasses.InitVar):
        return True
    origin = get_origin(annotation)
    if origin is dataclasses.InitVar:
        return True
    if isinstance(annotation, str):
        return "InitVar" in annotation
    return False


# TODO: kill this
def _is_typing_alias_value(value: object) -> bool:
    typ = type(value)
    if safe_getattr(typ, "__module__", None) != "typing":
        return False
    name = safe_getattr(typ, "__name__", None)
    return isinstance(name, str) and name in {
        "_GenericAlias",
        "_SpecialGenericAlias",
        "_SpecialForm",
        "_AnnotatedAlias",
        "TypeAliasType",
    }


def _is_asynq_future(value: Value) -> bool:
    if asynq is None:
        return False
    return value.is_type(asynq.FutureBase) or value.is_type(asynq.AsyncTask)


def _extract_definite_value(val: Value) -> bool | None:
    if isinstance(val, AnnotatedValue):
        dv_exts = val.get_metadata_of_type(DefiniteValueExtension)
        for dv_ext in dv_exts:
            return dv_ext.value
    return None


def _extract_unreachable_condition_value(val: Value) -> bool | None:
    if isinstance(val, AnnotatedValue):
        if any(True for _ in val.get_metadata_of_type(DefiniteValueExtension)):
            return None
        return _extract_unreachable_condition_value(val.value)
    boolability = get_boolability(val)
    if boolability.is_safely_true():
        return True
    if boolability.is_safely_false():
        return False
    return None


try:
    from pydantic import BaseModel  # static analysis: ignore[import_failed]
except ImportError:  # pragma: no cover

    def _is_safe_pydantic_class(typ: type) -> bool:  # pragma: no cover
        return False

else:

    def _is_safe_pydantic_class(typ: type) -> bool:
        if not issubclass(typ, BaseModel):
            return False
        # Pydantic 1 is unsupported but we shouldn't crash
        if not safe_hasattr(typ, "model_config"):
            return False  # pragma: no cover
        # Pydantic classes have a __getattr__ that looks at two fields,
        # __private_attributes__ and __pydantic_extra__. The latter is
        # used only if this config is set. The former doesn't seem to have
        # a way to detect from the class whether it will be used.
        return typ.model_config.get("extra") != "allow"


def _has_only_known_attributes(ts_finder: TypeshedFinder | None, typ: object) -> bool:
    if not isinstance(typ, type):
        return False
    if _is_safe_pydantic_class(typ) or issubclass(typ, enum.Enum):
        return True
    # Classes that override __getattr__ may have dynamic attributes.
    # We don't check this for pydantic classes because they always have
    # __getattr__, and we don't check it for enums because before 3.11,
    # there was an EnumMeta.__getattr__.
    if hasattr(typ, "__getattr__"):
        return False
    # for namedtuples
    if is_dataclass_type(typ) or issubclass(typ, tuple) or typ is super:
        return True
    if (
        ts_finder is not None
        and ts_finder.has_stubs(typ)
        and not ts_finder.has_attribute(typ, "__getattr__")
        and not ts_finder.has_attribute(typ, "__getattribute__")
        and not attributes.may_have_dynamic_attributes(typ)
        and not hasattr(typ, "__getattr__")
    ):
        return True
    return False


def _symbol_contains_self(symbol: ClassSymbol) -> bool:
    if symbol.annotation is not None and _value_contains_self(symbol.annotation):
        return True
    if symbol.initializer is not None and _value_contains_self(symbol.initializer):
        return True
    if symbol.property_info is not None:
        for subsymbol in (
            symbol.property_info.fget,
            symbol.property_info.fset,
            symbol.property_info.fdel,
        ):
            if subsymbol is not None and _symbol_contains_self(subsymbol):
                return True
    return False
