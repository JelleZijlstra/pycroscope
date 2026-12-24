import ast
import builtins
import collections
import collections.abc
import inspect
import operator
import re
import sys
import types
import typing
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from itertools import product
from typing import NewType, TypeVar, cast

import typing_extensions
from typing_extensions import assert_never

import pycroscope

from . import attributes, runtime
from .annotations import (
    annotation_expr_from_value,
    is_typevarlike,
    make_type_param_from_value,
    type_from_runtime,
    type_from_subscripted_value,
    type_from_value,
)
from .error_code import Error, ErrorCode
from .extensions import assert_type, reveal_locals, reveal_type
from .format_strings import parse_format_string
from .maybe_asynq import qcore
from .predicates import MaxLen, MinLen
from .regex_check import check_regex_in_value
from .relations import (
    Relation,
    check_hashability,
    get_tv_map,
    has_relation,
    intersect_multi,
    intersect_values,
    is_assignable,
    is_assignable_with_reason,
    is_equivalent_with_reason,
)
from .safe import (
    all_of_type,
    hasattr_static,
    is_instance_of_typing_name,
    is_typing_name,
    is_union,
    safe_getattr,
    safe_hasattr,
    safe_isinstance,
    safe_issubclass,
)
from .signature import (
    ANY_SIGNATURE,
    NO_ARG_SENTINEL,
    CallContext,
    ConcreteSignature,
    ImplReturn,
    OverloadedSignature,
    ParameterKind,
    Signature,
    SigParameter,
)
from .stacked_scopes import (
    NULL_CONSTRAINT,
    AbstractConstraint,
    Composite,
    Constraint,
    ConstraintType,
    OrConstraint,
    PredicateProvider,
    TypeOfConstraint,
    VarnameWithOrigin,
    annotate_with_constraint,
)
from .type_object import AttributePolicy
from .value import (
    NO_RETURN_VALUE,
    UNINITIALIZED_VALUE,
    AnnotatedValue,
    AnonymousProtocol,
    AnySource,
    AnyValue,
    CallableValue,
    CanAssignContext,
    CanAssignError,
    ClassKey,
    ClassOwner,
    DataclassTransformDecoratorExtension,
    DataclassTransformInfo,
    DictIncompleteValue,
    GenericValue,
    IntersectionValue,
    KnownValue,
    KVPair,
    MultiValuedValue,
    NewTypeValue,
    NotValue,
    ParameterTypeGuardExtension,
    PartialCallValue,
    PartialValue,
    PartialValueOperation,
    PredicateValue,
    Qualifier,
    SequenceValue,
    SimpleType,
    SubclassValue,
    SuperValue,
    SyntheticClassObjectValue,
    SyntheticModuleValue,
    SyntheticTypeFormValue,
    TypeAliasValue,
    TypedDictEntry,
    TypedDictValue,
    TypedValue,
    TypeFormValue,
    TypeVarParam,
    TypeVarValue,
    UnboundMethodValue,
    Value,
    assert_is_value,
    class_owner_from_key,
    concrete_values_from_iterable,
    dump_value,
    flatten_values,
    get_attribute,
    get_mro,
    kv_pairs_from_mapping,
    len_of_value,
    replace_fallback,
    replace_fallback_except,
    replace_known_sequence_value,
    tuple_members_from_value,
    unite_values,
    unpack_values,
)


def clean_up_implementation_fn_return(return_value: Value | ImplReturn) -> ImplReturn:
    if isinstance(return_value, Value):
        return ImplReturn(return_value)
    return return_value


def flatten_unions(
    callable: Callable[..., ImplReturn | Value],
    *values: Value,
    unwrap_annotated: bool = False,
) -> ImplReturn:
    value_lists = [
        list(flatten_values(val, unwrap_annotated=unwrap_annotated)) for val in values
    ]
    # If the lists are empty, we end up inferring Never as the return type, which
    # generally isn't right.
    value_lists = [lst if lst else [NO_RETURN_VALUE] for lst in value_lists]
    results = [
        clean_up_implementation_fn_return(callable(*vals))
        for vals in product(*value_lists)
    ]
    return ImplReturn.unite_impl_rets(results)


ValueT = TypeVar("ValueT", bound=Value)


def call_on_simple(
    callback: Callable[[SimpleType | ValueT, Value], ImplReturn | Value],
    value: Value,
    ctx: CallContext,
    *,
    except_types: tuple[type[ValueT], ...] = (),
) -> ImplReturn | Value:
    fallback = replace_fallback_except(value, except_types)
    match fallback:
        case MultiValuedValue(vals=vals):
            if not vals:
                return NO_RETURN_VALUE
            results = [
                clean_up_implementation_fn_return(call_on_simple(callback, val, ctx))
                for val in vals
            ]
            return ImplReturn.unite_impl_rets(results)
        case IntersectionValue(vals=vals):
            if not vals:
                return call_on_simple(callback, TypedValue(object), ctx)
            results = []
            errors = []
            for val in vals:
                with ctx.visitor.catch_errors() as caught:
                    result = call_on_simple(callback, val, ctx)
                if caught:
                    errors.extend(caught)
                else:
                    results.append(clean_up_implementation_fn_return(result))
            if results:
                return ImplReturn.intersect_impl_rets(results, ctx.visitor)
            else:
                ctx.visitor.show_caught_errors(errors)
                return ImplReturn(AnyValue(AnySource.error))
        case _:
            return callback(fallback, value)


# Implementations of some important functions for use in their ExtendedArgSpecs (see above). These
# are called when the test_scope checker encounters call to these functions.


def _extract_getitem_type_args(
    val: Value, ctx: CallContext
) -> tuple[Value, ...] | None:
    """Given the part within the brackets of a subscript expression, extract the values
    that would be used as type arguments.

    Returns a tuple of Values if we can figure out that it is a tuple of values,
    a one-tuple if we know it's one value that is not a tuple, or None if we can't figure it out.
    """
    fallback = replace_fallback(val)
    if isinstance(fallback, SequenceValue) and fallback.typ is tuple:
        if any(is_many for is_many, _ in fallback.members):
            return None
        return tuple(member for _, member in fallback.members)
    elif isinstance(fallback, KnownValue) and isinstance(fallback.val, tuple):
        return tuple(KnownValue(elt) for elt in fallback.val)
    overlap = intersect_values(val, TypedValue(tuple), ctx.visitor)
    if overlap is NO_RETURN_VALUE:
        # We know it's not a tuple.
        return (val,)
    return None


def _generic_alias_or_stfv(base: ClassKey, args: Value, ctx: CallContext) -> Value:
    type_args = _extract_getitem_type_args(args, ctx)
    if type_args is None:
        return TypedValue(types.GenericAlias)
    if isinstance(base, type) and all_of_type(type_args, KnownValue):
        args_tuple = tuple(arg.val for arg in type_args)
        return_val = KnownValue(types.GenericAlias(base, args_tuple))
    else:
        return_val = TypedValue(types.GenericAlias)
    type_forms = []
    # TODO: match up with type params
    for arg in type_args:
        type_form = _type_from_typeform_arg(arg, ctx)
        if type_form == AnyValue(AnySource.error):
            return return_val
        type_forms.append(type_form)
    return SyntheticTypeFormValue(GenericValue(base, type_forms), return_val, ctx.node)


def _call(callee: Value, args: Sequence[Value | Composite], ctx: CallContext) -> Value:
    return ctx.visitor.check_call(
        ctx.node,
        callee,
        [Composite(val) if not isinstance(val, Composite) else val for val in args],
    )


def _getitem_impl(ctx: CallContext) -> ImplReturn | Value:
    a = ctx.vars["a"]
    b = ctx.vars["b"]

    def _try_class_and_regular_getitem(val: SimpleType, is_class: bool) -> Value:
        if is_class:
            cgi = attributes.get_attribute(
                pycroscope.checker.CheckerAttrContext(
                    Composite(val),
                    "__class_getitem__",
                    ctx.visitor.options,
                    checker=ctx.visitor.checker,
                )
            )
            if cgi is not UNINITIALIZED_VALUE:
                return _call(cgi, [ctx.composites["b"]], ctx)
        gi = attributes.get_attribute(
            pycroscope.checker.CheckerAttrContext(
                Composite(val),
                "__getitem__",
                ctx.visitor.options,
                is_special_lookup=True,
                checker=ctx.visitor.checker,
            )
        )
        if gi is not UNINITIALIZED_VALUE:
            return _call(gi, [ctx.composites["b"]], ctx)
        ctx.show_error(
            f"{val} is not subscriptable", ErrorCode.unsupported_operation, arg="a"
        )
        return AnyValue(AnySource.error)

    def _make_stfv(val: Value, runtime_result: Value) -> Value:
        args = _extract_getitem_type_args(b, ctx)
        if args is None:
            return runtime_result
        type_result = type_from_subscripted_value(
            val, args, visitor=ctx.visitor, node=ctx.node
        )
        return SyntheticTypeFormValue(type_result, runtime_result, ctx.node)

    def inner(
        val: SimpleType | SyntheticTypeFormValue, original_val: Value
    ) -> ImplReturn | Value:
        match val:
            case SyntheticTypeFormValue(
                inner_type=inner_type, runtime_type=runtime_type
            ):
                runtime_result_or_ret = call_on_simple(
                    inner, runtime_type, ctx, except_types=(SyntheticTypeFormValue,)
                )
                if isinstance(runtime_result_or_ret, ImplReturn):
                    runtime_result = runtime_result_or_ret.return_value
                else:
                    runtime_result = runtime_result_or_ret
                result = _make_stfv(inner_type, runtime_result)
                if isinstance(runtime_result_or_ret, ImplReturn):
                    return ImplReturn(
                        result,
                        runtime_result_or_ret.constraint,
                        runtime_result_or_ret.no_return_unless,
                    )
                else:
                    return result
            case AnyValue():
                return AnyValue(AnySource.from_another)
            case KnownValue(val=value) if value is type:
                return _generic_alias_or_stfv(type, b, ctx)
            case KnownValue(val=value):
                runtime_result = _try_class_and_regular_getitem(
                    val, is_class=safe_isinstance(value, type)
                )
                type_version = type_from_runtime(
                    value, ctx.visitor, suppress_errors=True
                )
                if (
                    isinstance(type_version, AnyValue)
                    and type_version.source is AnySource.error
                ):
                    return runtime_result
                args = _extract_getitem_type_args(b, ctx)
                if args is None:
                    return runtime_result
                type_result = type_from_subscripted_value(
                    val, args, visitor=ctx.visitor, node=ctx.node
                )
                return SyntheticTypeFormValue(type_result, runtime_result, ctx.node)
            case SubclassValue():
                return _try_class_and_regular_getitem(val, is_class=True)
            case TypedValue(typ):
                tobj = ctx.visitor.checker.make_type_object(typ)
                return _try_class_and_regular_getitem(
                    val, tobj.is_assignable_to_type(type)
                )
            case (
                SyntheticModuleValue()
                | TypeFormValue()
                | PredicateValue()
                | UnboundMethodValue()
                | NotValue()
            ):
                ctx.show_error(
                    f"{val} is not subscriptable",
                    ErrorCode.unsupported_operation,
                    arg="a",
                )
                return AnyValue(AnySource.error)
            case SyntheticClassObjectValue(class_type=class_type):
                tobj = class_type.get_type_object(ctx.visitor)
                if tobj.get_declared_type_params():
                    return _generic_alias_or_stfv(class_type.typ, b, ctx)
                return _try_class_and_regular_getitem(val, is_class=True)
            case _:
                assert_never(val)

    return call_on_simple(inner, a, ctx, except_types=(SyntheticTypeFormValue,))


def _issubclass_impl(ctx: CallContext) -> Value:
    return _isinstance_or_issubclass_impl(ctx, is_subclass_check=True)


def _isinstance_impl(ctx: CallContext) -> Value:
    return _isinstance_or_issubclass_impl(ctx, is_subclass_check=False)


def _isinstance_or_issubclass_impl(
    ctx: CallContext, *, is_subclass_check: bool
) -> Value:
    class_or_tuple = ctx.vars["class_or_tuple"]
    function_name = "issubclass" if is_subclass_check else "isinstance"
    first_arg_name = "cls" if is_subclass_check else "obj"
    invalid_kind = _invalid_classinfo_kind(
        class_or_tuple, ctx, is_subclass_check=is_subclass_check
    )
    if invalid_kind is not None:
        ctx.show_error(
            f'Second argument to "{function_name}" cannot be {invalid_kind}',
            ErrorCode.incompatible_argument,
            arg="class_or_tuple",
        )
        return TypedValue(bool)
    unsafe_overlap = _find_unsafe_runtime_protocol_overlap(
        ctx.vars[first_arg_name],
        class_or_tuple,
        ctx,
        is_subclass_check=is_subclass_check,
    )
    if unsafe_overlap is not None:
        candidate_type, protocol = unsafe_overlap
        ctx.show_error(
            f'First argument to "{function_name}" has unsafe overlap between'
            f" {candidate_type.__name__!r} and protocol {protocol.__name__!r}",
            ErrorCode.incompatible_argument,
            arg=first_arg_name,
        )
        return TypedValue(bool)
    varname = ctx.varname_for_arg(first_arg_name)
    if varname is None:
        return TypedValue(bool)
    if not isinstance(class_or_tuple, KnownValue):
        narrowed = _narrowed_value_from_classinfo_value(
            class_or_tuple, is_subclass_check=is_subclass_check
        )
        if narrowed is None:
            return TypedValue(bool)
        narrowed_value, allow_negative_narrowing = narrowed
        if allow_negative_narrowing:
            constraint = Constraint(
                varname, ConstraintType.intersect_with, True, narrowed_value
            )
            return annotate_with_constraint(TypedValue(bool), constraint)

        def predicate(value: Value, positive: bool) -> Value | None:
            if not positive:
                return value
            return _narrow_value_for_dynamic_classinfo(value, narrowed_value, ctx)

        constraint = Constraint(varname, ConstraintType.predicate, True, predicate)
        return annotate_with_constraint(TypedValue(bool), constraint)
    try:
        narrowed_types = list(_resolve_isinstance_arg(class_or_tuple.val))
    except _CannotResolve as e:
        ctx.show_error(
            f'Second argument to "{function_name}" must be a type, union,'
            f' or tuple of types, not "{e.args[0]!r}"',
            ErrorCode.incompatible_argument,
            arg="class_or_tuple",
        )
        return TypedValue(bool)
    if is_subclass_check:
        narrowed_type = unite_values(
            *[SubclassValue(TypedValue(typ)) for typ in narrowed_types]
        )
    else:
        narrowed_type = unite_values(*[TypedValue(typ) for typ in narrowed_types])
    constraint = Constraint(varname, ConstraintType.intersect_with, True, narrowed_type)
    return annotate_with_constraint(TypedValue(bool), constraint)


def _narrowed_value_from_classinfo_value(
    classinfo: Value, *, is_subclass_check: bool
) -> tuple[Value, bool] | None:
    classinfo = replace_fallback(classinfo)
    if isinstance(classinfo, AnnotatedValue):
        return _narrowed_value_from_classinfo_value(
            classinfo.value, is_subclass_check=is_subclass_check
        )
    if isinstance(classinfo, KnownValue):
        try:
            narrowed_types = list(_resolve_isinstance_arg(classinfo.val))
        except _CannotResolve:
            return None
        if is_subclass_check:
            return (
                unite_values(
                    *[SubclassValue(TypedValue(typ)) for typ in narrowed_types]
                ),
                True,
            )
        return (unite_values(*[TypedValue(typ) for typ in narrowed_types]), True)
    if isinstance(classinfo, MultiValuedValue):
        narrowed = [
            narrowing
            for subval in classinfo.vals
            if (
                narrowing := _narrowed_value_from_classinfo_value(
                    subval, is_subclass_check=is_subclass_check
                )
            )
            is not None
        ]
        if not narrowed:
            return None
        return (
            unite_values(*[narrowed_value for narrowed_value, _ in narrowed]),
            all(allow_negative_narrowing for _, allow_negative_narrowing in narrowed),
        )
    if isinstance(classinfo, SequenceValue) and classinfo.typ is tuple:
        narrowed = []
        for is_many, member in classinfo.members:
            if is_many:
                return None
            narrowing = _narrowed_value_from_classinfo_value(
                member, is_subclass_check=is_subclass_check
            )
            if narrowing is None:
                return None
            narrowed.append(narrowing)
        if not narrowed:
            return None
        return (
            unite_values(*[narrowed_value for narrowed_value, _ in narrowed]),
            all(allow_negative_narrowing for _, allow_negative_narrowing in narrowed),
        )
    if isinstance(classinfo, SyntheticClassObjectValue):
        if is_subclass_check:
            return (SubclassValue(classinfo.class_type), True)
        return (classinfo.class_type, True)
    if isinstance(classinfo, SubclassValue):
        if is_subclass_check:
            return (classinfo, False)
        return (classinfo.typ, False)
    return None


def _narrow_value_for_dynamic_classinfo(
    value: Value, narrowed_value: Value, ctx: CallContext
) -> Value:
    # TODO: why all the replace_fallback in here?
    if isinstance(narrowed_value, AnnotatedValue):
        return _narrow_value_for_dynamic_classinfo(value, narrowed_value.value, ctx)
    if isinstance(narrowed_value, MultiValuedValue):
        narrowed_vals = [
            _narrow_value_for_dynamic_classinfo(value, subval, ctx)
            for subval in narrowed_value.vals
        ]
        return unite_values(*narrowed_vals)
    if isinstance(narrowed_value, TypeVarValue):
        fallback = narrowed_value.get_fallback_value()
        narrowed = intersect_values(value, fallback, ctx.visitor)
        if narrowed is NO_RETURN_VALUE:
            return NO_RETURN_VALUE
        if narrowed == fallback:
            return narrowed_value
        return intersect_values(value, narrowed_value, ctx.visitor)
    narrowed_value = replace_fallback(narrowed_value)
    return intersect_values(value, narrowed_value, ctx.visitor)


class _CannotResolve(Exception):
    pass


def _invalid_classinfo_kind(
    value: Value, ctx: CallContext, *, is_subclass_check: bool
) -> str | None:
    value = replace_fallback(value)
    if isinstance(value, MultiValuedValue):
        for subval in value.vals:
            invalid_kind = _invalid_classinfo_kind(
                subval, ctx, is_subclass_check=is_subclass_check
            )
            if invalid_kind is not None:
                return invalid_kind
        return None
    if isinstance(value, TypeAliasValue):
        return "a type alias"
    if isinstance(value, SyntheticClassObjectValue):
        if isinstance(value.class_type, TypedDictValue):
            return "a TypedDict"
        return None
    if isinstance(value, TypedDictValue):
        return "a TypedDict"
    if isinstance(value, TypedValue) and isinstance(value.typ, type):
        if _is_non_runtime_checkable_protocol(value.typ, ctx):
            return "a protocol that is not @runtime_checkable"
        if is_subclass_check and _is_runtime_checkable_data_protocol(value.typ, ctx):
            return "a runtime-checkable protocol with non-method members"
        if is_typing_name(value.typ, "TypeAliasType"):
            return "a type alias"
        return None
    if isinstance(value, GenericValue) and isinstance(value.typ, type):
        if _is_non_runtime_checkable_protocol(value.typ, ctx):
            return "a protocol that is not @runtime_checkable"
        if is_subclass_check and _is_runtime_checkable_data_protocol(value.typ, ctx):
            return "a runtime-checkable protocol with non-method members"
        return "a parameterized generic"
    if not isinstance(value, KnownValue):
        return None
    return _invalid_classinfo_kind_runtime(
        value.val, ctx, is_subclass_check=is_subclass_check
    )


def _invalid_classinfo_kind_runtime(
    val: object, ctx: CallContext, *, is_subclass_check: bool
) -> str | None:
    if is_instance_of_typing_name(val, "TypeAliasType"):
        return "a type alias"
    if is_typing_name(val, "TypedDict"):
        return "a TypedDict"
    if typing_extensions.is_typeddict(val):
        return "a TypedDict"
    if safe_isinstance(val, tuple):
        for elt in val:
            invalid_kind = _invalid_classinfo_kind_runtime(
                elt, ctx, is_subclass_check=is_subclass_check
            )
            if invalid_kind is not None:
                return invalid_kind
        return None
    origin = typing_extensions.get_origin(val)
    if is_union(origin):
        for arg in typing_extensions.get_args(val):
            invalid_kind = _invalid_classinfo_kind_runtime(
                arg, ctx, is_subclass_check=is_subclass_check
            )
            if invalid_kind is not None:
                return invalid_kind
        return None
    if safe_isinstance(val, type) and _is_non_runtime_checkable_protocol(val, ctx):
        return "a protocol that is not @runtime_checkable"
    if (
        is_subclass_check
        and safe_isinstance(val, type)
        and _is_runtime_checkable_data_protocol(val, ctx)
    ):
        return "a runtime-checkable protocol with non-method members"
    if origin is None:
        return None
    if safe_isinstance(origin, type) and _is_non_runtime_checkable_protocol(
        origin, ctx
    ):
        return "a protocol that is not @runtime_checkable"
    if (
        is_subclass_check
        and safe_isinstance(origin, type)
        and _is_runtime_checkable_data_protocol(origin, ctx)
    ):
        return "a runtime-checkable protocol with non-method members"
    if typing_extensions.get_args(val):
        return "a parameterized generic"
    return None


def _is_non_runtime_checkable_protocol(typ: type, ctx: CallContext) -> bool:
    if not ctx.visitor.checker.make_type_object(typ).is_protocol():
        return False
    # Runtime classinfo semantics apply only to actual protocol runtime classes.
    if not safe_getattr(typ, "_is_protocol", False):
        return False
    return not safe_getattr(typ, "_is_runtime_protocol", False)


def _is_runtime_checkable_protocol(typ: type, ctx: CallContext) -> bool:
    if not ctx.visitor.checker.make_type_object(typ).is_protocol():
        return False
    if not safe_getattr(typ, "_is_protocol", False):
        return False
    return bool(safe_getattr(typ, "_is_runtime_protocol", False))


def _runtime_protocol_member_names(protocol: type, ctx: CallContext) -> set[str]:
    return set(ctx.visitor.checker.make_type_object(protocol).get_protocol_members())


def _runtime_protocol_member_is_method(protocol: type, member: str) -> bool:
    return callable(safe_getattr(protocol, member, None))


def _is_runtime_checkable_data_protocol(protocol: type, ctx: CallContext) -> bool:
    if not _is_runtime_checkable_protocol(protocol, ctx):
        return False
    for member in _runtime_protocol_member_names(protocol, ctx):
        if not _runtime_protocol_member_is_method(protocol, member):
            return True
    return False


def _iter_runtime_checkable_protocols(
    class_info: object, ctx: CallContext
) -> Iterable[type]:
    if safe_isinstance(class_info, type):
        if _is_runtime_checkable_protocol(class_info, ctx):
            yield class_info
        return
    if safe_isinstance(class_info, tuple):
        for elt in class_info:
            yield from _iter_runtime_checkable_protocols(elt, ctx)
        return
    origin = typing_extensions.get_origin(class_info)
    if is_union(origin):
        for arg in typing_extensions.get_args(class_info):
            yield from _iter_runtime_checkable_protocols(arg, ctx)
    elif safe_isinstance(origin, type) and _is_runtime_checkable_protocol(origin, ctx):
        yield origin


def _iter_candidate_types_for_runtime_protocol_check(
    value: Value, *, is_subclass_check: bool
) -> Iterable[type]:
    value = replace_fallback(value)
    if isinstance(value, AnnotatedValue):
        yield from _iter_candidate_types_for_runtime_protocol_check(
            value.value, is_subclass_check=is_subclass_check
        )
        return
    if isinstance(value, MultiValuedValue):
        for subval in value.vals:
            yield from _iter_candidate_types_for_runtime_protocol_check(
                subval, is_subclass_check=is_subclass_check
            )
        return
    if isinstance(value, KnownValue):
        if is_subclass_check:
            if safe_isinstance(value.val, type):
                yield value.val
        else:
            yield type(value.val)
        return
    if (
        is_subclass_check
        and isinstance(value, SubclassValue)
        and isinstance(value.typ, TypedValue)
        and isinstance(value.typ.typ, type)
    ):
        yield value.typ.typ
        return
    if not is_subclass_check and isinstance(value, GenericValue):
        if isinstance(value.typ, type):
            yield value.typ
        return
    if not is_subclass_check and isinstance(value, SequenceValue):
        if isinstance(value.typ, type):
            yield value.typ
        return
    if not is_subclass_check and isinstance(value, TypedValue):
        if isinstance(value.typ, type):
            yield value.typ


def _value_can_be_non_none(value: Value) -> bool:
    value = replace_fallback(value)
    if isinstance(value, AnnotatedValue):
        return _value_can_be_non_none(value.value)
    if isinstance(value, MultiValuedValue):
        return any(_value_can_be_non_none(subval) for subval in value.vals)
    if isinstance(value, KnownValue):
        return value.val is not None
    return True


def _protocol_runtime_match_possible(
    candidate_type: type, protocol: type, ctx: CallContext
) -> bool:
    candidate_value = TypedValue(candidate_type)
    for member in _runtime_protocol_member_names(protocol, ctx):
        actual = ctx.visitor.checker.get_attribute_from_value(candidate_value, member)
        if actual is UNINITIALIZED_VALUE:
            return False
        if _runtime_protocol_member_is_method(protocol, member) and not (
            _value_can_be_non_none(actual)
        ):
            return False
    return True


def _is_protocol_unsafe_overlap(
    candidate_type: type, protocol: type, ctx: CallContext
) -> bool:
    if not _protocol_runtime_match_possible(candidate_type, protocol, ctx):
        return False
    protocol_type = TypedValue(protocol)
    candidate_value = TypedValue(candidate_type)
    compatibility = protocol_type.can_assign(candidate_value, ctx.visitor)
    return isinstance(compatibility, CanAssignError)


def _find_unsafe_runtime_protocol_overlap(
    first_arg: Value,
    class_or_tuple: Value,
    ctx: CallContext,
    *,
    is_subclass_check: bool,
) -> tuple[type, type] | None:
    protocols = list(_iter_runtime_checkable_protocols_from_value(class_or_tuple, ctx))
    if not protocols:
        return None
    seen_types: set[type] = set()
    for candidate_type in _iter_candidate_types_for_runtime_protocol_check(
        first_arg, is_subclass_check=is_subclass_check
    ):
        if candidate_type in seen_types:
            continue
        seen_types.add(candidate_type)
        for protocol in protocols:
            if _is_protocol_unsafe_overlap(candidate_type, protocol, ctx):
                return candidate_type, protocol
    return None


def _iter_runtime_checkable_protocols_from_value(
    value: Value, ctx: CallContext
) -> Iterable[type]:
    value = replace_fallback(value)
    if isinstance(value, AnnotatedValue):
        yield from _iter_runtime_checkable_protocols_from_value(value.value, ctx)
        return
    if isinstance(value, MultiValuedValue):
        for subval in value.vals:
            yield from _iter_runtime_checkable_protocols_from_value(subval, ctx)
        return
    if isinstance(value, KnownValue):
        yield from _iter_runtime_checkable_protocols(value.val, ctx)
        return
    if isinstance(value, TypedValue) and isinstance(value.typ, type):
        if _is_runtime_checkable_protocol(value.typ, ctx):
            yield value.typ
        return
    if isinstance(value, GenericValue) and isinstance(value.typ, type):
        if _is_runtime_checkable_protocol(value.typ, ctx):
            yield value.typ


def _resolve_isinstance_arg(val: object) -> Iterable[type]:
    if safe_isinstance(val, type):
        yield val
    elif safe_isinstance(val, tuple):
        for elt in val:
            yield from _resolve_isinstance_arg(elt)
    else:
        origin = typing_extensions.get_origin(val)
        if is_union(origin):
            for arg in typing_extensions.get_args(val):
                yield from _resolve_isinstance_arg(arg)
        elif safe_isinstance(origin, type):
            yield origin
        else:
            raise _CannotResolve(val)


def _constraint_from_isinstance(
    varname: VarnameWithOrigin | None, class_or_tuple: Value
) -> AbstractConstraint:
    if varname is None:
        return NULL_CONSTRAINT
    if not isinstance(class_or_tuple, KnownValue):
        return NULL_CONSTRAINT

    if isinstance(class_or_tuple.val, type):
        return Constraint(varname, ConstraintType.is_instance, True, class_or_tuple.val)
    elif isinstance(class_or_tuple.val, tuple) and all(
        isinstance(elt, type) for elt in class_or_tuple.val
    ):
        constraints = [
            Constraint(varname, ConstraintType.is_instance, True, elt)
            for elt in class_or_tuple.val
        ]
        return OrConstraint.make(constraints)
    else:
        return NULL_CONSTRAINT


def _assert_is_instance_impl(ctx: CallContext) -> ImplReturn:
    class_or_tuple = ctx.vars["types"]
    varname = ctx.varname_for_arg("value")
    return ImplReturn(
        KnownValue(None),
        NULL_CONSTRAINT,
        _constraint_from_isinstance(varname, class_or_tuple),
    )


def _record_attr_set(val: Value, name: str, ctx: CallContext) -> None:
    val = replace_fallback(val)
    if isinstance(val, MultiValuedValue):
        for subval in val.vals:
            _record_attr_set(subval, name, ctx)
        return
    ctx.visitor._record_type_attr_set_for_value(
        val, name, ctx.node, AnyValue(AnySource.inference), is_synthetic=True
    )


def _hasattr_impl(ctx: CallContext) -> Value:
    obj = ctx.vars["obj"]
    name = ctx.vars["name"]
    if not isinstance(name, KnownValue) or not isinstance(name.val, str):
        return TypedValue(bool)
    # interpret a hasattr check as a sign that the object (somehow) has the attribute
    _record_attr_set(obj, name.val, ctx)

    # if the value exists on the type or instance, hasattr should return True
    # don't interpret the opposite to mean it should return False, as the attribute may
    # exist on a child class or get assigned at runtime
    # TODO: we could be more liberal about inferring True here, e.g with:
    # is_subtype(PredicateValue(pred), obj, ctx.visitor)
    # but that leads to too many false positives.
    if isinstance(obj, TypedValue) and obj.get_type_object(ctx.visitor).has_attribute(
        name.val, ctx.visitor
    ):
        return_value = KnownValue(True)
    elif isinstance(obj, KnownValue) and hasattr_static(obj.val, name.val):
        return_value = KnownValue(True)
    else:
        return_value = TypedValue(bool)
    varname = ctx.varname_for_arg("obj")
    if varname is None:
        return return_value
    protocol = ctx.visitor.checker.make_anonymous_protocol(
        **{name.val: AnyValue(AnySource.inference)}
    )
    return annotate_with_constraint(
        return_value, Constraint(varname, ConstraintType.intersect_with, True, protocol)
    )


def _setattr_impl(ctx: CallContext) -> Value:
    # if we set an attribute on a value of known type, record it to the attribute checker so we
    # don't say the attribute is undefined
    obj = ctx.vars["object"]
    name = ctx.vars["name"]
    if isinstance(name, KnownValue):
        ctx.visitor._record_type_attr_set_for_value(
            obj, name.val, ctx.node, ctx.vars["value"]
        )
    else:
        ctx.visitor._record_type_has_dynamic_attrs_for_value(obj)
    return KnownValue(None)


def _super_impl(ctx: CallContext) -> Value:
    typ = ctx.vars["type"]
    obj = ctx.vars["obj"]
    if typ is NO_ARG_SENTINEL:
        # Zero-argument super()
        if ctx.visitor.in_comprehension_body:
            ctx.show_error(
                "Zero-argument super() does not work inside a comprehension",
                ErrorCode.bad_super_call,
            )
        elif ctx.visitor.scopes.is_nested_function():
            ctx.show_error(
                "Zero-argument super() does not work inside a nested function",
                ErrorCode.bad_super_call,
            )
        current_class = ctx.visitor.asynq_checker.current_class
        if isinstance(current_class, type):
            try:
                first_arg = ctx.visitor.scopes.get(
                    "%first_arg", None, ctx.visitor.state, can_assign_ctx=ctx.visitor
                )
            except KeyError:
                # something weird with this function; give up
                ctx.show_error("failed to find %first_arg", ErrorCode.bad_super_call)
                return AnyValue(AnySource.error)
            else:
                if isinstance(first_arg, SubclassValue) and isinstance(
                    first_arg.typ, TypedValue
                ):
                    typ = first_arg.typ.typ
                    if isinstance(typ, ClassOwner):
                        return AnyValue(AnySource.inference)
                    return SuperValue(KnownValue(current_class), first_arg)
                elif isinstance(first_arg, KnownValue):
                    return SuperValue(KnownValue(current_class), first_arg)
                elif isinstance(first_arg, TypedValue):
                    if isinstance(first_arg.typ, ClassOwner):
                        return AnyValue(AnySource.inference)
                    return SuperValue(KnownValue(current_class), first_arg)
                else:
                    return AnyValue(AnySource.inference)
        return AnyValue(AnySource.inference)

    if isinstance(typ, KnownValue):
        if inspect.isclass(typ.val):
            cls = typ.val
        else:
            ctx.show_error(
                "First argument to super must be a class", ErrorCode.bad_super_call
            )
            return AnyValue(AnySource.error)
    else:
        return AnyValue(AnySource.inference)  # probably a dynamically created class

    if isinstance(obj, TypedValue) and obj.typ is not type:
        tobj = obj.get_type_object(ctx.visitor)
    elif isinstance(obj, SubclassValue) and isinstance(obj.typ, TypedValue):
        tobj = obj.typ.get_type_object(ctx.visitor)
    else:
        return AnyValue(AnySource.inference)

    can_assign = is_assignable_with_reason(
        TypedValue(tobj.typ), TypedValue(cls), ctx.visitor
    )
    if isinstance(can_assign, CanAssignError):
        ctx.show_error(
            "Incompatible arguments to super",
            ErrorCode.bad_super_call,
            detail=str(can_assign),
        )

    current_class = ctx.visitor.asynq_checker.current_class
    if current_class is not None and cls is not current_class:
        ctx.show_error(
            "First argument to super() is not the current class",
            ErrorCode.bad_super_call,
        )

    if isinstance(tobj.typ, ClassOwner):
        return AnyValue(AnySource.inference)

    try:
        super(cls, tobj.typ)
    except Exception:
        ctx.show_error("Bad arguments to super", ErrorCode.bad_super_call)
        return AnyValue(AnySource.error)

    return SuperValue(KnownValue(cls), obj)


def _tuple_impl(ctx: CallContext) -> ImplReturn:
    return _sequence_impl(tuple, ctx)


def _list_impl(ctx: CallContext) -> ImplReturn:
    return _sequence_impl(list, ctx)


def _set_impl(ctx: CallContext) -> ImplReturn:
    return _sequence_impl(set, ctx)


def _sequence_impl(typ: type, ctx: CallContext) -> ImplReturn:
    iterable = ctx.vars["iterable"]
    if iterable is NO_ARG_SENTINEL:
        return ImplReturn(KnownValue(typ()))

    ctx.visitor.consume_generator(iterable)

    def inner(iterable: Value) -> Value:
        cvi = concrete_values_from_iterable(iterable, ctx.visitor)
        if isinstance(cvi, CanAssignError):
            ctx.show_error(
                f"{iterable} is not iterable",
                ErrorCode.unsupported_operation,
                arg="iterable",
                detail=str(cvi),
            )
            return TypedValue(typ)
        elif isinstance(cvi, Value):
            return GenericValue(typ, [cvi])
        else:
            # TODO: Consider changing concrete_values_from_iterable to preserve unpacked bits
            return SequenceValue.make_or_known(typ, [(False, elt) for elt in cvi])

    return flatten_unions(inner, iterable)


def _list_append_impl(ctx: CallContext) -> ImplReturn:
    lst = replace_known_sequence_value(ctx.vars["self"])
    element = ctx.vars["object"]
    if isinstance(lst, SequenceValue):
        varname = ctx.visitor.varname_for_self_constraint(ctx.node)
        if varname is not None:
            no_return_unless = Constraint(
                varname,
                ConstraintType.is_value_object,
                True,
                SequenceValue.make_or_known(list, (*lst.members, (False, element))),
            )
            return ImplReturn(KnownValue(None), no_return_unless=no_return_unless)
    if isinstance(lst, GenericValue):
        return _check_generic_container(
            "list.append", "object", ctx.vars["self"], lst, element, ctx, list
        )
    return ImplReturn(KnownValue(None))


_UNKNOWN_SUBSCRIPT_ARGUMENT = object()


def _runtime_subscript_argument(value: Value) -> object:
    """Convert a Value into a runtime subscript argument when possible."""
    if isinstance(value, KnownValue):
        return value.val
    if isinstance(value, SequenceValue):
        members = value.get_member_sequence()
        if members is None:
            return _UNKNOWN_SUBSCRIPT_ARGUMENT
        runtime_members = []
        for member in members:
            runtime_member = _runtime_subscript_argument(member)
            if runtime_member is _UNKNOWN_SUBSCRIPT_ARGUMENT:
                return _UNKNOWN_SUBSCRIPT_ARGUMENT
            runtime_members.append(runtime_member)
        return tuple(runtime_members)
    return _UNKNOWN_SUBSCRIPT_ARGUMENT


def _subscript_members(value: Value) -> tuple[Value, ...]:
    if isinstance(value, SequenceValue):
        members = value.get_member_sequence()
        if members is not None:
            return tuple(members)
    return (value,)


def _runtime_subscript_value(root: KnownValue, parameters: Value) -> Value:
    runtime_arg = _runtime_subscript_argument(parameters)
    if runtime_arg is _UNKNOWN_SUBSCRIPT_ARGUMENT:
        return AnyValue(AnySource.inference)
    try:
        return KnownValue(root.val[runtime_arg])
    except Exception:
        return AnyValue(AnySource.inference)


def _typing_special_form_getitem_impl(ctx: CallContext) -> Value:
    self_value = ctx.vars["self"]
    if not isinstance(self_value, KnownValue):
        return AnyValue(AnySource.inference)
    parameters = ctx.vars["parameters"]
    if ctx.node is not None:
        return PartialValue(
            PartialValueOperation.SUBSCRIPT,
            self_value,
            ctx.node,
            _subscript_members(parameters),
            _runtime_subscript_value(self_value, parameters),
        )
    runtime_arg = _runtime_subscript_argument(parameters)
    if runtime_arg is _UNKNOWN_SUBSCRIPT_ARGUMENT:
        return AnyValue(AnySource.inference)
    try:
        return KnownValue(self_value.val[runtime_arg])
    except Exception:
        return AnyValue(AnySource.error)


def _sequence_common_getitem_impl(ctx: CallContext, typ: type) -> ImplReturn:
    def inner(key: Value) -> Value:
        original_self_value = replace_known_sequence_value(ctx.vars["self"])
        self_value = original_self_value
        from_tuple_subtype = False
        generated_tuple_sequence = False
        if not isinstance(self_value, TypedValue):
            return AnyValue(AnySource.error)  # shouldn't happen
        if typ is tuple and not isinstance(self_value, SequenceValue):
            tuple_members = tuple_members_from_value(self_value, ctx.visitor)
            if tuple_members is not None:
                generated_tuple_sequence = True
                if self_value.typ is not tuple:
                    from_tuple_subtype = not ctx.visitor.checker.make_type_object(
                        self_value.typ
                    ).is_namedtuple_like()
                self_value = SequenceValue(tuple, tuple_members)
        type_arg = self_value.get_generic_arg_for_type(typ, ctx.visitor, 0)
        key = replace_known_sequence_value(key)
        if not TypedValue(slice).is_assignable(key, ctx.visitor):
            key, _ = ctx.visitor._check_dunder_call(
                ctx.ast_for_arg("obj"), Composite(key), "__index__", [], allow_call=True
            )
            if type_arg is NO_RETURN_VALUE:
                ctx.show_error(f"{self_value} is empty", arg="self")
                return AnyValue(AnySource.error)

        if isinstance(key, KnownValue):
            if isinstance(key.val, int):
                if isinstance(self_value, SequenceValue):
                    members = self_value.get_member_sequence()
                    if members is not None:
                        if -len(members) <= key.val < len(members):
                            return members[key.val]
                        elif typ is tuple:
                            ctx.show_error(f"Tuple index out of range: {key}")
                            return AnyValue(AnySource.error)
                        else:
                            # fall back to the common type
                            return type_arg
                    else:
                        # The value contains at least one unpack. We try to find a precise
                        # type if everything leading up to the index we're interested in is
                        # a single element. For example, given a T: tuple[int, *tuple[str, ...]],
                        # T[0] should be int, but T[-1] should be int | str, because
                        # the unpacked tuple may be empty. For T[1] we could infer str, but
                        # we just infer int | str for simplicity.
                        if key.val >= 0:
                            for i, (is_many, member) in enumerate(self_value.members):
                                if is_many:
                                    # Give up
                                    break
                                if i == key.val:
                                    return member
                        else:
                            index_from_back = -key.val + 1
                            for i, (is_many, member) in enumerate(
                                reversed(self_value.members)
                            ):
                                if is_many:
                                    # Give up
                                    break
                                if i == index_from_back:
                                    return member
                    # fall back to the common type
                    return type_arg
                else:
                    return type_arg
            elif isinstance(key.val, slice):
                if isinstance(self_value, SequenceValue):
                    members = self_value.get_member_sequence()
                    if members is not None:
                        if from_tuple_subtype:
                            return TypedValue(tuple)
                        return SequenceValue.make_or_known(
                            typ, [(False, m) for m in members[key.val]]
                        )
                    else:
                        # If the value contains unpacked values, we don't attempt
                        # to resolve the slice.
                        return GenericValue(typ, self_value.args, weak=self_value.weak)
                elif self_value.typ in (list, tuple, collections.abc.Sequence):
                    # For generics of exactly list/tuple, return the self type.
                    if from_tuple_subtype:
                        return TypedValue(tuple)
                    return self_value
                else:
                    # slicing a subclass of list or tuple returns a list
                    # or tuple, not a subclass (unless the subclass overrides
                    # __getitem__, but then we wouldn't get here).
                    # TODO return a more precise type if the class inherits
                    # from a generic list/tuple.
                    return TypedValue(typ)
            else:
                ctx.show_error(f"Invalid {typ.__name__} key {key}")
                return AnyValue(AnySource.error)
        elif isinstance(key, TypedValue):
            if is_assignable(TypedValue(int), key, ctx.visitor):
                return type_arg
            elif is_assignable(TypedValue(slice), key, ctx.visitor):
                if from_tuple_subtype:
                    return TypedValue(tuple)
                if generated_tuple_sequence and isinstance(
                    original_self_value, GenericValue
                ):
                    return GenericValue(
                        typ, original_self_value.args, weak=original_self_value.weak
                    )
                return self_value
            else:
                ctx.show_error(f"Invalid {typ.__name__} key {key}")
                return AnyValue(AnySource.error)
        elif isinstance(key, IntersectionValue):
            if any(isinstance(subval, AnyValue) for subval in key.vals):
                return AnyValue(AnySource.from_another)
            ctx.show_error(f"Invalid {typ.__name__} key {key}")
            return AnyValue(AnySource.error)
        elif isinstance(key, AnyValue):
            return AnyValue(AnySource.from_another)
        else:
            ctx.show_error(f"Invalid {typ.__name__} key {key}")
            return AnyValue(AnySource.error)

    return flatten_unions(inner, ctx.vars["obj"], unwrap_annotated=True)


def _list_getitem_impl(ctx: CallContext) -> ImplReturn:
    return _sequence_common_getitem_impl(ctx, list)


def _tuple_getitem_impl(ctx: CallContext) -> ImplReturn:
    return _sequence_common_getitem_impl(ctx, tuple)


# This one seems to be needed because Sequence.__getitem__ gets confused with the __getitem__
# for various internal typing classes.
def _sequence_getitem_impl(ctx: CallContext) -> ImplReturn:
    return _sequence_common_getitem_impl(ctx, collections.abc.Sequence)


def _typeddict_setitem(
    self_value: TypedDictValue, key: Value, value: Value, ctx: CallContext
) -> None:
    if not isinstance(key, KnownValue):
        if not TypedValue(str).is_assignable(key, ctx.visitor):
            ctx.show_error(
                f"TypedDict key must be str, not {key}",
                ErrorCode.invalid_typeddict_key,
                arg="k",
            )
            return
        if self_value.extra_keys is None or self_value.extra_keys is NO_RETURN_VALUE:
            ctx.show_error(
                f"Cannot set unknown key {key} in TypedDict {self_value}",
                ErrorCode.invalid_typeddict_key,
                arg="k",
            )
            return
        for td_key, entry in self_value.items.items():
            if not key.is_assignable(KnownValue(td_key), ctx.visitor):
                continue
            if entry.readonly:
                ctx.show_error(
                    f"Cannot set readonly key {key} in TypedDict {self_value}",
                    ErrorCode.readonly_typeddict,
                    arg="k",
                )
                return
            can_assign = has_relation(
                entry.typ, value, Relation.ASSIGNABLE, ctx.visitor
            )
            if isinstance(can_assign, CanAssignError):
                ctx.show_error(
                    f"Value for key {key} must be {entry.typ}, not {value}",
                    ErrorCode.incompatible_argument,
                    arg="v",
                    detail=str(can_assign),
                )
                return
        return

    if not isinstance(key.val, str):
        ctx.show_error(
            f"TypedDict key must be a string literal (got {key})",
            ErrorCode.invalid_typeddict_key,
            arg="k",
        )
        return
    if key.val not in self_value.items:
        if self_value.extra_keys_readonly:
            ctx.show_error(
                f"Cannot set unknown key {key.val!r} in closed TypedDict {self_value}",
                ErrorCode.readonly_typeddict,
                arg="k",
            )
            return
        if self_value.extra_keys is None:
            ctx.show_error(
                f"Key {key.val!r} does not exist in {self_value}",
                ErrorCode.invalid_typeddict_key,
                arg="k",
            )
            return
        else:
            expected_type = self_value.extra_keys
    else:
        entry = self_value.items[key.val]
        if entry.readonly:
            ctx.show_error(
                f"Cannot set readonly key {key.val!r} in TypedDict {self_value}",
                ErrorCode.readonly_typeddict,
                arg="k",
            )
            return
        expected_type = entry.typ
    tv_map = has_relation(expected_type, value, Relation.ASSIGNABLE, ctx.visitor)
    if isinstance(tv_map, CanAssignError):
        ctx.show_error(
            f"Value for key {key.val!r} must be {expected_type}, not {value}",
            ErrorCode.incompatible_argument,
            arg="v",
            detail=str(tv_map),
        )


def _check_dict_key_hashability(key: Value, ctx: CallContext, arg: str) -> bool:
    hashability = check_hashability(key, ctx.visitor)
    if isinstance(hashability, CanAssignError):
        ctx.show_error(
            "Dictionary key is not hashable",
            ErrorCode.unhashable_key,
            arg=arg,
            detail=str(hashability),
        )
        return False
    return True


def _dict_setitem_impl(ctx: CallContext) -> ImplReturn:
    varname = ctx.varname_for_arg("self")
    key = ctx.vars["k"]
    if not _check_dict_key_hashability(key, ctx, "k"):
        return ImplReturn(KnownValue(None))
    pair = KVPair(key, ctx.vars["v"])
    return _add_pairs_to_dict(ctx.vars["self"], [pair], ctx, varname)


def _dict_fromkeys_impl(ctx: CallContext) -> ImplReturn:
    value = ctx.vars["value"]

    def inner(iterable: Value) -> Value:
        keys = concrete_values_from_iterable(iterable, ctx.visitor)
        if isinstance(keys, CanAssignError):
            ctx.show_error(
                f"{iterable} is not iterable",
                ErrorCode.unsupported_operation,
                arg="iterable",
                detail=str(keys),
            )
            return AnyValue(AnySource.error)
        if isinstance(keys, Value):
            if not _check_dict_key_hashability(keys, ctx, "iterable"):
                return AnyValue(AnySource.error)
            return DictIncompleteValue(dict, [KVPair(keys, value, is_many=True)])

        pairs = []
        for key in keys:
            if not _check_dict_key_hashability(key, ctx, "iterable"):
                return AnyValue(AnySource.error)
            pairs.append(KVPair(key, value))
        return DictIncompleteValue(dict, pairs)

    return flatten_unions(inner, ctx.vars["iterable"])


def _dict_getitem_impl(ctx: CallContext) -> ImplReturn:
    def inner(key: Value) -> Value:
        self_value = replace_fallback(ctx.vars["self"])
        if not _check_dict_key_hashability(key, ctx, "k"):
            return AnyValue(AnySource.error)
        if isinstance(self_value, KnownValue):
            if isinstance(key, KnownValue):
                try:
                    return_value = self_value.val[key.val]
                except Exception:
                    # No error here, the key may have been added where we couldn't see it.
                    return AnyValue(AnySource.error)
                else:
                    return KnownValue(return_value)
            # else just treat it together with DictIncompleteValue
            self_value = replace_known_sequence_value(self_value)
        if isinstance(self_value, TypedDictValue):
            if not TypedValue(str).is_assignable(key, ctx.visitor):
                ctx.show_error(
                    f"TypedDict key must be str, not {key}",
                    ErrorCode.invalid_typeddict_key,
                    arg="k",
                )
                return AnyValue(AnySource.error)
            elif isinstance(key, KnownValue):
                try:
                    entry = self_value.items[key.val]
                    return entry.typ
                # probably KeyError, but catch anything in case it's an
                # unhashable str subclass or something
                except Exception:
                    pass
            if (
                self_value.extra_keys is not None
                and self_value.extra_keys is not NO_RETURN_VALUE
            ):
                return self_value.extra_keys
            if isinstance(key, KnownValue):
                ctx.show_error(
                    f"Unknown TypedDict key {key.val!r}",
                    ErrorCode.invalid_typeddict_key,
                    arg="k",
                )
            else:
                ctx.show_error(
                    f"TypedDict key must be a literal, not {key}",
                    ErrorCode.invalid_typeddict_key,
                    arg="k",
                )
            return AnyValue(AnySource.error)
        elif isinstance(self_value, DictIncompleteValue):
            val = self_value.get_value(key, ctx.visitor)
            if val is UNINITIALIZED_VALUE:
                # No error here, the key may have been added where we couldn't see it.
                # TODO try out changing this
                return AnyValue(AnySource.error)
            return val
        elif isinstance(self_value, TypedValue):
            key_type = self_value.get_generic_arg_for_type(dict, ctx.visitor, 0)
            can_assign = has_relation(key_type, key, Relation.ASSIGNABLE, ctx.visitor)
            if isinstance(can_assign, CanAssignError):
                ctx.show_error(
                    f"Dictionary does not accept keys of type {key}",
                    error_code=ErrorCode.incompatible_argument,
                    detail=str(can_assign),
                    arg="key",
                )
            return self_value.get_generic_arg_for_type(dict, ctx.visitor, 1)
        else:
            return AnyValue(AnySource.inference)

    return flatten_unions(inner, ctx.vars["k"])


def _dict_get_impl(ctx: CallContext) -> ImplReturn:
    default = ctx.vars["default"]

    def inner(key: Value) -> Value:
        self_value = replace_fallback(ctx.vars["self"])
        if not _check_dict_key_hashability(key, ctx, "k"):
            return AnyValue(AnySource.error)
        if isinstance(self_value, KnownValue):
            if isinstance(key, KnownValue):
                try:
                    return_value = self_value.val[key.val]
                except Exception:
                    return default
                else:
                    return KnownValue(return_value) | default
            # else just treat it together with DictIncompleteValue
            self_value = replace_known_sequence_value(self_value)
        if isinstance(self_value, TypedDictValue):
            if not TypedValue(str).is_assignable(key, ctx.visitor):
                ctx.show_error(
                    f"TypedDict key must be str, not {key}",
                    ErrorCode.invalid_typeddict_key,
                    arg="k",
                )
                return AnyValue(AnySource.error)
            elif isinstance(key, KnownValue):
                try:
                    entry = self_value.items[key.val]
                # probably KeyError, but catch anything in case it's an
                # unhashable str subclass or something
                except Exception:
                    pass
                else:
                    if entry.required:
                        return entry.typ
                    else:
                        return entry.typ | default
            if (
                self_value.extra_keys is not None
                and self_value.extra_keys is not NO_RETURN_VALUE
            ):
                return self_value.extra_keys | default
            if isinstance(key, KnownValue):
                ctx.show_error(
                    f"Unknown TypedDict key {key.val!r}",
                    ErrorCode.invalid_typeddict_key,
                    arg="k",
                )
            else:
                ctx.show_error(
                    f"TypedDict key must be a literal, not {key}",
                    ErrorCode.invalid_typeddict_key,
                    arg="k",
                )
            return AnyValue(AnySource.error)
        elif isinstance(self_value, DictIncompleteValue):
            val = self_value.get_value(key, ctx.visitor)
            if val is UNINITIALIZED_VALUE:
                return default
            return val | default
        elif isinstance(self_value, TypedValue):
            key_type = self_value.get_generic_arg_for_type(dict, ctx.visitor, 0)
            can_assign = has_relation(key_type, key, Relation.ASSIGNABLE, ctx.visitor)
            if isinstance(can_assign, CanAssignError):
                ctx.show_error(
                    f"Dictionary does not accept keys of type {key}",
                    error_code=ErrorCode.incompatible_argument,
                    detail=str(can_assign),
                    arg="key",
                )
            value_type = self_value.get_generic_arg_for_type(dict, ctx.visitor, 1)
            return value_type | default
        else:
            return AnyValue(AnySource.inference)

    return flatten_unions(inner, ctx.vars["key"])


def _dict_delitem_impl(ctx: CallContext) -> ImplReturn:
    key = ctx.vars["key"]
    varname = ctx.varname_for_arg("self")
    self_value = replace_known_sequence_value(ctx.vars["self"])

    if not _check_dict_key_hashability(key, ctx, "key"):
        return ImplReturn(AnyValue(AnySource.error))

    if isinstance(self_value, TypedDictValue):
        if not TypedValue(str).is_assignable(key, ctx.visitor):
            ctx.show_error(
                f"TypedDict key must be str, not {key}",
                ErrorCode.invalid_typeddict_key,
                arg="key",
            )
            return ImplReturn(AnyValue(AnySource.error))
        elif isinstance(key, KnownValue):
            try:
                entry = self_value.items[key.val]
            # probably KeyError, but catch anything in case it's an
            # unhashable str subclass or something
            except Exception:
                pass
            else:
                if entry.readonly:
                    ctx.show_error(
                        f"Cannot delete readonly TypedDict key {key}",
                        error_code=ErrorCode.readonly_typeddict,
                        arg="key",
                    )
                elif entry.required:
                    ctx.show_error(
                        f"Cannot delete required TypedDict key {key}",
                        error_code=ErrorCode.incompatible_argument,
                        arg="key",
                    )
                return ImplReturn(KnownValue(None))
        if self_value.extra_keys_readonly:
            ctx.show_error(
                f"Cannot delete unknown key {key} in closed TypedDict {self_value}",
                ErrorCode.readonly_typeddict,
                arg="key",
            )
        elif self_value.extra_keys is None or self_value.extra_keys is NO_RETURN_VALUE:
            ctx.show_error(
                f"Key {key} does not exist in TypedDict",
                ErrorCode.invalid_typeddict_key,
                arg="key",
            )
    elif isinstance(self_value, DictIncompleteValue):
        existing_value = self_value.get_value(key, ctx.visitor)
        is_present = existing_value is not UNINITIALIZED_VALUE
        if varname is not None and isinstance(key, KnownValue):
            new_value = DictIncompleteValue(
                self_value.typ,
                [pair for pair in self_value.kv_pairs if pair.key != key],
            )
            no_return_unless = Constraint(
                varname, ConstraintType.is_value_object, True, new_value
            )
        else:
            no_return_unless = NULL_CONSTRAINT
        if not is_present:
            # No error; it might have been added where we couldn't see it
            return ImplReturn(KnownValue(None))
        return ImplReturn(KnownValue(None), no_return_unless=no_return_unless)
    elif isinstance(self_value, TypedValue):
        key_type = self_value.get_generic_arg_for_type(dict, ctx.visitor, 0)
        tv_map = has_relation(key_type, key, Relation.ASSIGNABLE, ctx.visitor)
        if isinstance(tv_map, CanAssignError):
            ctx.show_error(
                f"Key {key} is not valid for {self_value}",
                ErrorCode.incompatible_argument,
                arg="key",
            )
    return ImplReturn(KnownValue(None))


def _dict_pop_impl(ctx: CallContext) -> ImplReturn:
    key = ctx.vars["key"]
    default = ctx.vars["default"]
    varname = ctx.visitor.varname_for_self_constraint(ctx.node)
    self_value = replace_known_sequence_value(ctx.vars["self"])

    if not _check_dict_key_hashability(key, ctx, "key"):
        return ImplReturn(AnyValue(AnySource.error))

    if isinstance(self_value, TypedDictValue):
        if not TypedValue(str).is_assignable(key, ctx.visitor):
            ctx.show_error(
                f"TypedDict key must be str, not {key}",
                ErrorCode.invalid_typeddict_key,
                arg="key",
            )
            return ImplReturn(AnyValue(AnySource.error))
        elif isinstance(key, KnownValue):
            try:
                entry = self_value.items[key.val]
            # probably KeyError, but catch anything in case it's an
            # unhashable str subclass or something
            except Exception:
                pass
            else:
                if entry.required:
                    ctx.show_error(
                        f"Cannot pop required TypedDict key {key}",
                        error_code=ErrorCode.incompatible_argument,
                        arg="key",
                    )
                elif entry.readonly:
                    ctx.show_error(
                        f"Cannot pop readonly TypedDict key {key}",
                        error_code=ErrorCode.readonly_typeddict,
                        arg="key",
                    )
                return ImplReturn(_maybe_unite(entry.typ, default))
        if self_value.extra_keys_readonly:
            ctx.show_error(
                f"Cannot pop unknown key {key} in closed TypedDict {self_value}",
                ErrorCode.readonly_typeddict,
                arg="key",
            )
            return ImplReturn(
                _maybe_unite(self_value.extra_keys or TypedValue(object), default)
            )
        if (
            self_value.extra_keys is not None
            and self_value.extra_keys is not NO_RETURN_VALUE
        ):
            return ImplReturn(_maybe_unite(self_value.extra_keys, default))
        ctx.show_error(
            f"Key {key} does not exist in TypedDict",
            ErrorCode.invalid_typeddict_key,
            arg="key",
        )
        return ImplReturn(default)
    elif isinstance(self_value, DictIncompleteValue):
        existing_value = self_value.get_value(key, ctx.visitor)
        is_present = existing_value is not UNINITIALIZED_VALUE
        if varname is not None and isinstance(key, KnownValue):
            new_value = DictIncompleteValue(
                self_value.typ,
                [pair for pair in self_value.kv_pairs if pair.key != key],
            )
            no_return_unless = Constraint(
                varname, ConstraintType.is_value_object, True, new_value
            )
        else:
            no_return_unless = NULL_CONSTRAINT
        if not is_present:
            if default is NO_ARG_SENTINEL:
                ctx.show_error(
                    f"Key {key} does not exist in dictionary {self_value}",
                    error_code=ErrorCode.incompatible_argument,
                    arg="key",
                )
                return ImplReturn(AnyValue(AnySource.error))
            return ImplReturn(default, no_return_unless=no_return_unless)
        return ImplReturn(
            _maybe_unite(existing_value, default), no_return_unless=no_return_unless
        )
    elif isinstance(self_value, TypedValue):
        key_type = self_value.get_generic_arg_for_type(dict, ctx.visitor, 0)
        value_type = self_value.get_generic_arg_for_type(dict, ctx.visitor, 1)
        tv_map = has_relation(key_type, key, Relation.ASSIGNABLE, ctx.visitor)
        if isinstance(tv_map, CanAssignError):
            ctx.show_error(
                f"Key {key} is not valid for {self_value}",
                ErrorCode.incompatible_argument,
                arg="key",
            )
        return ImplReturn(_maybe_unite(value_type, default))
    else:
        return ImplReturn(AnyValue(AnySource.inference))


def _dict_popitem_impl(ctx: CallContext) -> ImplReturn:
    varname = ctx.visitor.varname_for_self_constraint(ctx.node)
    self_value = replace_known_sequence_value(ctx.vars["self"])
    if isinstance(self_value, TypedDictValue):
        if self_value.extra_keys is None:
            ctx.show_error(
                "Cannot call popitem() on non-closed TypedDict",
                ErrorCode.incompatible_call,
                arg="self",
            )
            return ImplReturn(
                SequenceValue(
                    tuple, [(False, TypedValue(str)), (False, TypedValue(object))]
                )
            )
        required_keys = [
            key for key, entry in self_value.items.items() if entry.required
        ]
        readonly_keys = [
            key for key, entry in self_value.items.items() if entry.readonly
        ]
        if required_keys:
            key = required_keys[0]
            ctx.show_error(
                f"Cannot call popitem() on TypedDict with required key {key!r}",
                ErrorCode.incompatible_call,
                arg="self",
            )
            return ImplReturn(AnyValue(AnySource.error))
        if readonly_keys:
            key = readonly_keys[0]
            ctx.show_error(
                f"Cannot call popitem() on TypedDict with readonly key {key!r}",
                ErrorCode.incompatible_call,
                arg="self",
            )
            return ImplReturn(AnyValue(AnySource.error))
        if self_value.extra_keys_readonly:
            ctx.show_error(
                "Cannot call popitem() on TypedDict with readonly extra keys",
                ErrorCode.incompatible_call,
                arg="self",
            )
            return ImplReturn(AnyValue(AnySource.error))
        value_types = [entry.typ for entry in self_value.items.values()]
        if self_value.extra_keys is not NO_RETURN_VALUE:
            value_types.append(self_value.extra_keys)
        if value_types:
            value_type = unite_values(*value_types)
        else:
            value_type = NO_RETURN_VALUE
        return ImplReturn(
            SequenceValue(tuple, [(False, TypedValue(str)), (False, value_type)])
        )
    if isinstance(self_value, DictIncompleteValue):
        value_types = [pair.value for pair in self_value.kv_pairs]
        key_types = [pair.key for pair in self_value.kv_pairs]
        if key_types and value_types:
            key_type = unite_values(*key_types)
            value_type = unite_values(*value_types)
        else:
            key_type = value_type = AnyValue(AnySource.inference)
        if varname is not None:
            constrained_value = DictIncompleteValue(
                self_value.typ,
                [
                    KVPair(
                        pair.key, pair.value, is_many=pair.is_many, is_required=False
                    )
                    for pair in self_value.kv_pairs
                ],
            )
            no_return_unless = Constraint(
                varname, ConstraintType.is_value_object, True, constrained_value
            )
        else:
            no_return_unless = NULL_CONSTRAINT
        return ImplReturn(
            SequenceValue(tuple, [(False, key_type), (False, value_type)]),
            no_return_unless=no_return_unless,
        )
    if isinstance(self_value, TypedValue):
        key_type = self_value.get_generic_arg_for_type(dict, ctx.visitor, 0)
        value_type = self_value.get_generic_arg_for_type(dict, ctx.visitor, 1)
        return ImplReturn(
            SequenceValue(tuple, [(False, key_type), (False, value_type)])
        )
    return ImplReturn(AnyValue(AnySource.inference))


def _maybe_unite(value: Value, default: Value) -> Value:
    if default is NO_ARG_SENTINEL:
        return value
    return unite_values(value, default)


def _dict_setdefault_impl(ctx: CallContext) -> ImplReturn:
    key = ctx.vars["key"]
    default = ctx.vars["default"]
    varname = ctx.visitor.varname_for_self_constraint(ctx.node)
    self_value = replace_known_sequence_value(ctx.vars["self"])

    if not _check_dict_key_hashability(key, ctx, "key"):
        return ImplReturn(AnyValue(AnySource.error))

    if isinstance(self_value, TypedDictValue):
        if not TypedValue(str).is_assignable(key, ctx.visitor):
            ctx.show_error(
                f"TypedDict key must be str, not {key}",
                ErrorCode.invalid_typeddict_key,
                arg="key",
            )
            return ImplReturn(AnyValue(AnySource.error))
        elif isinstance(key, KnownValue):
            try:
                entry = self_value.items[key.val]
            # probably KeyError, but catch anything in case it's an
            # unhashable str subclass or something
            except Exception:
                pass
            else:
                if entry.readonly:
                    ctx.show_error(
                        f"Cannot setdefault readonly TypedDict key {key}",
                        error_code=ErrorCode.readonly_typeddict,
                        arg="key",
                    )
                tv_map = has_relation(
                    entry.typ, default, Relation.ASSIGNABLE, ctx.visitor
                )
                if isinstance(tv_map, CanAssignError):
                    ctx.show_error(
                        f"TypedDict key {key.val} expected value of type"
                        f" {entry.typ}, not {default}",
                        ErrorCode.incompatible_argument,
                        arg="default",
                    )
                return ImplReturn(entry.typ)
        if (
            self_value.extra_keys is not None
            and self_value.extra_keys is not NO_RETURN_VALUE
        ):
            return ImplReturn(self_value.extra_keys | default)
        ctx.show_error(
            f"Key {key} does not exist in TypedDict",
            ErrorCode.invalid_typeddict_key,
            arg="key",
        )
        return ImplReturn(default)
    elif isinstance(self_value, DictIncompleteValue):
        existing_value = self_value.get_value(key, ctx.visitor)
        is_present = existing_value is not UNINITIALIZED_VALUE
        new_value = DictIncompleteValue(
            self_value.typ,
            [*self_value.kv_pairs, KVPair(key, default, is_required=not is_present)],
        )
        if varname is not None:
            no_return_unless = Constraint(
                varname, ConstraintType.is_value_object, True, new_value
            )
        else:
            no_return_unless = NULL_CONSTRAINT
        if not is_present:
            return ImplReturn(default, no_return_unless=no_return_unless)
        return ImplReturn(
            unite_values(default, existing_value), no_return_unless=no_return_unless
        )
    elif isinstance(self_value, TypedValue):
        key_type = self_value.get_generic_arg_for_type(dict, ctx.visitor, 0)
        value_type = self_value.get_generic_arg_for_type(dict, ctx.visitor, 1)
        new_value_type = unite_values(value_type, default)
        tv_map = has_relation(key_type, key, Relation.ASSIGNABLE, ctx.visitor)
        if isinstance(tv_map, CanAssignError):
            ctx.show_error(
                f"Key {key} is not valid for {self_value}",
                ErrorCode.incompatible_argument,
                arg="key",
            )
        return ImplReturn(new_value_type)
    else:
        return ImplReturn(AnyValue(AnySource.inference))


def _dict_clear_impl(ctx: CallContext) -> ImplReturn:
    varname = ctx.visitor.varname_for_self_constraint(ctx.node)
    self_value = replace_known_sequence_value(ctx.vars["self"])
    if isinstance(self_value, TypedDictValue):
        if self_value.extra_keys is None:
            msg = "Cannot call clear() on non-closed TypedDict"
        else:
            required_keys = [
                key for key, entry in self_value.items.items() if entry.required
            ]
            readonly_keys = [
                key for key, entry in self_value.items.items() if entry.readonly
            ]
            if required_keys:
                key = required_keys[0]
                msg = f"Cannot call clear() on TypedDict with required key {key!r}"
            elif readonly_keys:
                key = readonly_keys[0]
                msg = f"Cannot call clear() on TypedDict with readonly key {key!r}"
            elif self_value.extra_keys_readonly:
                msg = "Cannot call clear() on TypedDict with readonly extra keys"
            else:
                msg = None
        if msg is not None:
            ctx.show_error(msg, ErrorCode.incompatible_call, arg="self")
    elif isinstance(self_value, DictIncompleteValue):
        if varname is not None:
            no_return_unless = Constraint(
                varname,
                ConstraintType.is_value_object,
                True,
                DictIncompleteValue(self_value.typ, []),
            )
            return ImplReturn(KnownValue(None), no_return_unless=no_return_unless)
    return ImplReturn(KnownValue(None))


def _unpack_iterable_of_pairs(
    val: Value, ctx: CanAssignContext
) -> Sequence[KVPair] | CanAssignError:
    concrete = concrete_values_from_iterable(val, ctx)
    if isinstance(concrete, CanAssignError):
        return concrete
    if isinstance(concrete, Value):
        vals = unpack_values(concrete, ctx, 2)
        if isinstance(vals, CanAssignError):
            return CanAssignError(f"{concrete} is not a key-value pair", [vals])
        return [KVPair(vals[0], vals[1], is_many=True)]
    kv_pairs = []
    for i, subval in enumerate(concrete):
        vals = unpack_values(subval, ctx, 2)
        if isinstance(vals, CanAssignError):
            child = CanAssignError(f"{concrete} is not a key-value pair", [vals])
            return CanAssignError(f"In member {i} of iterable {val}", [child])
        kv_pairs.append(KVPair(vals[0], vals[1]))
    return kv_pairs


def _update_incomplete_dict(
    self_val: Value,
    pairs: Sequence[KVPair],
    ctx: CallContext,
    varname: VarnameWithOrigin | None,
) -> ImplReturn:
    self_pairs = kv_pairs_from_mapping(self_val, ctx.visitor)
    if isinstance(self_pairs, CanAssignError):
        ctx.show_error("self is not a mapping", arg="self", detail=str(self_pairs))
        return ImplReturn(KnownValue(None))
    pairs = [*self_pairs, *pairs]

    if varname is not None:
        no_return_unless = Constraint(
            varname,
            ConstraintType.is_value_object,
            True,
            DictIncompleteValue(
                self_val.typ if isinstance(self_val, TypedValue) else dict, pairs
            ),
        )
        return ImplReturn(KnownValue(None), no_return_unless=no_return_unless)

    return ImplReturn(KnownValue(None))


def _add_pairs_to_dict(
    self_val: Value,
    pairs: Sequence[KVPair],
    ctx: CallContext,
    varname: VarnameWithOrigin | None,
) -> ImplReturn:
    self_val = replace_known_sequence_value(self_val)
    if isinstance(self_val, TypedDictValue):
        for pair in pairs:
            _typeddict_setitem(self_val, pair.key, pair.value, ctx)
        return ImplReturn(KnownValue(None))
    elif isinstance(self_val, DictIncompleteValue):
        return _update_incomplete_dict(self_val, pairs, ctx, varname)
    elif isinstance(self_val, TypedValue):
        key_type = self_val.get_generic_arg_for_type(dict, ctx.visitor, 0)
        value_type = self_val.get_generic_arg_for_type(dict, ctx.visitor, 1)
        for pair in pairs:
            tv_map = has_relation(key_type, pair.key, Relation.ASSIGNABLE, ctx.visitor)
            if isinstance(tv_map, CanAssignError):
                ctx.show_error(
                    f"Cannot set key of type {pair.key} (expecting {key_type})",
                    ErrorCode.incompatible_argument,
                    arg="k",
                    detail=str(tv_map),
                )
            tv_map = has_relation(
                value_type, pair.value, Relation.ASSIGNABLE, ctx.visitor
            )
            if isinstance(tv_map, CanAssignError):
                ctx.show_error(
                    f"Cannot set value of type {pair.value} (expecting {value_type})",
                    ErrorCode.incompatible_argument,
                    arg="v",
                    detail=str(tv_map),
                )
        return ImplReturn(KnownValue(None))
    else:
        return _update_incomplete_dict(self_val, pairs, ctx, varname)


def _dict_update_impl(ctx: CallContext) -> ImplReturn:
    def inner(self_val: Value, m_val: Value, kwargs_val: Value) -> ImplReturn:
        pairs = []
        # The second argument must be either a mapping or an iterable of key-value pairs.
        if m_val is not NO_ARG_SENTINEL:
            m_pairs = kv_pairs_from_mapping(m_val, ctx.visitor)
            if isinstance(m_pairs, CanAssignError):
                # Try an iterable of pairs instead
                iterable_pairs = _unpack_iterable_of_pairs(m_val, ctx.visitor)
                if isinstance(iterable_pairs, CanAssignError):
                    error = CanAssignError(children=[m_pairs, iterable_pairs])
                    ctx.show_error(
                        "m is not a mapping or iterable", arg="self", detail=str(error)
                    )
                else:
                    pairs += iterable_pairs
            else:
                pairs += m_pairs

        # Separate **kwargs
        kwargs_pairs = kv_pairs_from_mapping(kwargs_val, ctx.visitor)
        if isinstance(kwargs_pairs, CanAssignError):
            # should never happen
            ctx.show_error(
                "kwargs is not a mapping", arg="kwargs", detail=str(kwargs_pairs)
            )
            return ImplReturn(KnownValue(None))
        pairs += kwargs_pairs

        varname = ctx.visitor.varname_for_self_constraint(ctx.node)
        return _add_pairs_to_dict(self_val, pairs, ctx, varname)

    return flatten_unions(inner, ctx.vars["self"], ctx.vars["m"], ctx.vars["kwargs"])


def _dict_keys_impl(ctx: CallContext) -> Value:
    self_value = replace_known_sequence_value(ctx.vars["self"])
    if not isinstance(self_value, TypedValue):
        return TypedValue(collections.abc.KeysView)
    key_type = self_value.get_generic_arg_for_type(dict, ctx.visitor, 0)
    return GenericValue(collections.abc.KeysView, [key_type])


def _dict_items_impl(ctx: CallContext) -> Value:
    self_value = replace_known_sequence_value(ctx.vars["self"])
    if not isinstance(self_value, TypedValue):
        return TypedValue(collections.abc.ItemsView)
    key_type = self_value.get_generic_arg_for_type(dict, ctx.visitor, 0)
    value_type = self_value.get_generic_arg_for_type(dict, ctx.visitor, 1)
    return GenericValue(collections.abc.ItemsView, [key_type, value_type])


def _dict_values_impl(ctx: CallContext) -> Value:
    self_value = replace_known_sequence_value(ctx.vars["self"])
    if not isinstance(self_value, TypedValue):
        return TypedValue(collections.abc.ValuesView)
    value_type = self_value.get_generic_arg_for_type(dict, ctx.visitor, 1)
    return GenericValue(collections.abc.ValuesView, [value_type])


def _list_add_impl(ctx: CallContext) -> ImplReturn:
    def inner(left: Value, right: Value) -> Value:
        left = replace_known_sequence_value(left)
        right = replace_known_sequence_value(right)
        if isinstance(left, SequenceValue) and isinstance(right, SequenceValue):
            return SequenceValue.make_or_known(list, [*left.members, *right.members])
        elif isinstance(left, TypedValue) and isinstance(right, TypedValue):
            left_arg = left.get_generic_arg_for_type(list, ctx.visitor, 0)
            right_arg = right.get_generic_arg_for_type(list, ctx.visitor, 0)
            return GenericValue(list, [unite_values(left_arg, right_arg)])
        else:
            return TypedValue(list)

    return flatten_unions(inner, ctx.vars["self"], ctx.vars["x"])


def _list_extend_or_iadd_impl(
    ctx: CallContext, iterable_arg: str, name: str, *, return_container: bool = False
) -> ImplReturn:
    varname = ctx.visitor.varname_for_self_constraint(ctx.node)

    def inner(lst: Value, iterable: Value) -> ImplReturn:
        cleaned_lst = replace_known_sequence_value(lst)
        iterable = replace_known_sequence_value(iterable)
        if isinstance(cleaned_lst, SequenceValue):
            if isinstance(iterable, SequenceValue):
                constrained_value = SequenceValue.make_or_known(
                    list, (*cleaned_lst.members, *iterable.members)
                )
            else:
                if isinstance(iterable, TypedValue):
                    arg_type = iterable.get_generic_arg_for_type(
                        collections.abc.Iterable, ctx.visitor, 0
                    )
                else:
                    arg_type = AnyValue(AnySource.generic_argument)
                constrained_value = SequenceValue(
                    list, [*cleaned_lst.members, (True, arg_type)]
                )
            if return_container:
                return ImplReturn(constrained_value)
            if varname is not None:
                no_return_unless = Constraint(
                    varname, ConstraintType.is_value_object, True, constrained_value
                )
                return ImplReturn(KnownValue(None), no_return_unless=no_return_unless)
        if isinstance(cleaned_lst, GenericValue) and isinstance(iterable, TypedValue):
            actual_type = iterable.get_generic_arg_for_type(
                collections.abc.Iterable, ctx.visitor, 0
            )
            return _check_generic_container(
                name,
                iterable_arg,
                lst,
                cleaned_lst,
                actual_type,
                ctx,
                list,
                return_container=return_container,
            )
        return ImplReturn(lst if return_container else KnownValue(None))

    return flatten_unions(inner, ctx.vars["self"], ctx.vars[iterable_arg])


def _list_extend_impl(ctx: CallContext) -> ImplReturn:
    return _list_extend_or_iadd_impl(ctx, "iterable", "list.extend")


def _list_iadd_impl(ctx: CallContext) -> ImplReturn:
    return _list_extend_or_iadd_impl(ctx, "x", "list.__iadd__", return_container=True)


def _check_generic_container(
    function_name: str,
    arg: str,
    original_container_type: Value,
    container_type: GenericValue,
    actual_type: Value,
    ctx: CallContext,
    typ: type,
    *,
    return_container: bool = False,
) -> ImplReturn:
    expected_type = container_type.get_generic_arg_for_type(typ, ctx.visitor, 0)
    tv_map = has_relation(expected_type, actual_type, Relation.ASSIGNABLE, ctx.visitor)
    if isinstance(tv_map, CanAssignError):
        ctx.show_error(
            f"{function_name}: expected {expected_type} but got {actual_type}",
            ErrorCode.incompatible_argument,
            arg=arg,
            detail=str(tv_map),
        )
    if return_container:
        return ImplReturn(original_container_type)
    return ImplReturn(KnownValue(None))


def _set_add_impl(ctx: CallContext) -> ImplReturn:
    set_value = replace_known_sequence_value(ctx.vars["self"])
    element = ctx.vars["object"]
    if isinstance(set_value, SequenceValue):
        varname = ctx.visitor.varname_for_self_constraint(ctx.node)
        if varname is not None:
            no_return_unless = Constraint(
                varname,
                ConstraintType.is_value_object,
                True,
                SequenceValue.make_or_known(
                    set, (*set_value.members, (False, element))
                ),
            )
            return ImplReturn(KnownValue(None), no_return_unless=no_return_unless)
    if isinstance(set_value, GenericValue):
        return _check_generic_container(
            "set.add", "object", ctx.vars["self"], set_value, element, ctx, set
        )
    return ImplReturn(KnownValue(None))


def _assert_is_value_impl(ctx: CallContext) -> Value:
    if not ctx.visitor._is_checking():
        return KnownValue(None)
    obj = ctx.vars["obj"]
    expected_value = ctx.vars["value"]
    if not isinstance(expected_value, KnownValue):
        ctx.show_error(
            "Value argument to assert_is_value must be a KnownValue (got"
            f" {expected_value!r}; object is {obj!r})",
            ErrorCode.inference_failure,
            arg="value",
        )
    else:
        if replace_fallback(ctx.vars["skip_annotated"]) == KnownValue(True):
            obj = _recursive_unanotate(obj)
        if obj != expected_value.val:
            ctx.show_error(
                f"Bad value inference: expected {expected_value.val}, got {obj}",
                ErrorCode.inference_failure,
            )
    return KnownValue(None)


def _is_assignable_impl(ctx: CallContext) -> Value:
    typ = ctx.vars["typ"]
    if not isinstance(typ, KnownValue):
        return TypedValue(bool)
    guarded_type = type_from_value(typ.val, ctx.visitor)
    varname = ctx.varname_for_arg("value")
    if varname is None:
        return TypedValue(bool)
    return annotate_with_constraint(
        TypedValue(bool),
        Constraint(varname, ConstraintType.is_value_object, True, guarded_type),
    )


def _reveal_type_impl(ctx: CallContext) -> Value:
    value = ctx.vars["value"]
    if ctx.visitor._is_checking():
        message = f"Revealed type is {ctx.visitor.display_value(value)}"
        ctx.show_error(message, ErrorCode.reveal_type, arg="value")
    return value


def _reveal_locals_impl(ctx: CallContext) -> Value:
    scope = ctx.visitor.scopes.current_scope()
    if ctx.visitor._is_collecting():
        for varname in scope.all_variables():
            scope.get(varname, ctx.node, ctx.visitor.state, can_assign_ctx=ctx.visitor)
    else:
        details = []
        for varname in scope.all_variables():
            val, _, _ = scope.get(
                varname, ctx.node, ctx.visitor.state, can_assign_ctx=ctx.visitor
            )
            details.append(CanAssignError(f"{varname}: {val}"))
        ctx.show_error(
            "Revealed local types are:",
            ErrorCode.reveal_type,
            detail=str(CanAssignError(children=details)),
        )
    return KnownValue(None)


def _dump_value_impl(ctx: CallContext) -> Value:
    value = ctx.vars["value"]
    if ctx.visitor._is_checking():
        message = f"Value is '{value!r}'"
        if isinstance(value, KnownValue):
            sig = ctx.visitor.arg_spec_cache.get_argspec(value.val)
            if sig is not None:
                message += f", signature is {sig!r}"
        ctx.show_error(message, ErrorCode.reveal_type, arg="value")
    return value


def _get_class_key(ctx: CallContext) -> ClassKey | None:
    typ = replace_fallback(ctx.vars["typ"])
    if isinstance(typ, KnownValue) and isinstance(typ.val, type):
        return typ.val
    if isinstance(typ, KnownValue) and isinstance(typ.val, str):
        return class_owner_from_key(typ.val)
    elif isinstance(typ, SyntheticClassObjectValue):
        return typ.class_type.typ
    else:
        return None


def _get_mro_impl(ctx: CallContext) -> Value:
    class_key = _get_class_key(ctx)
    if class_key is None:
        return ctx.inferred_return_value
    checker = ctx.visitor.checker
    include_virtual = _enforce_literal_bool(ctx, "include_virtual", False)
    return SequenceValue(
        tuple,
        [
            (False, entry.get_mro_value())
            for entry in checker.make_type_object(class_key).get_mro()
            if include_virtual or not entry.is_virtual
        ],
    )


def _get_attribute_impl(ctx: CallContext) -> Value:
    class_key = _get_class_key(ctx)
    if class_key is None:
        return ctx.inferred_return_value
    attr_name = ctx.vars["attr"]
    if not isinstance(attr_name, KnownValue) or not isinstance(attr_name.val, str):
        return ctx.inferred_return_value
    tobj = ctx.visitor.checker.make_type_object(class_key)
    on_class = _enforce_literal_bool(ctx, "on_class", False)
    is_special_lookup = _enforce_literal_bool(ctx, "is_special_lookup", False)
    receiver = ctx.vars.get("receiver", AnyValue(AnySource.inference))
    attr = tobj.get_attribute(
        attr_name.val,
        AttributePolicy(
            visitor=ctx.visitor,
            on_class=on_class,
            is_special_lookup=is_special_lookup,
            receiver=receiver,
        ),
    )
    if attr is None:
        return AnyValue(AnySource.error)
    return attr.value


def _str_format_impl(ctx: CallContext) -> Value:
    self = ctx.vars["self"]
    if not isinstance(self, KnownValue):
        return TypedValue(str)
    args_value = replace_known_sequence_value(ctx.vars["args"])
    if isinstance(args_value, SequenceValue):
        args = args_value.get_member_sequence()
        if args is None:
            return TypedValue(str)
    else:
        return TypedValue(str)
    kwargs_value = replace_known_sequence_value(ctx.vars["kwargs"])
    kwargs = {}
    if isinstance(kwargs_value, DictIncompleteValue):
        for pair in kwargs_value.kv_pairs:
            if isinstance(pair.key, KnownValue) and isinstance(pair.key.val, str):
                kwargs[pair.key.val] = pair.value
            else:
                return TypedValue(str)
    elif isinstance(kwargs_value, TypedDictValue):
        for key, entry in kwargs_value.items.items():
            if entry.required:
                kwargs[key] = entry.typ
    else:
        return TypedValue(str)
    template = self.val
    used_indices = set()
    used_kwargs = set()
    current_index = 0
    parsed, errors = parse_format_string(template)
    if errors:
        _, message = errors[0]
        ctx.show_error(message, error_code=ErrorCode.incompatible_call)
        return TypedValue(str)
    for field in parsed.iter_replacement_fields():
        # TODO validate conversion specifiers, attributes, etc.
        if field.arg_name is None:
            if current_index >= len(args):
                ctx.show_error(
                    "Too few arguments to format string (expected at least"
                    f" {current_index})",
                    error_code=ErrorCode.incompatible_call,
                )
            used_indices.add(current_index)
            current_index += 1
        elif isinstance(field.arg_name, int):
            index = field.arg_name
            if index >= len(args):
                ctx.show_error(
                    f"Numbered argument {index} to format string is out of range",
                    error_code=ErrorCode.incompatible_call,
                )
            used_indices.add(index)
        else:
            if field.arg_name not in kwargs:
                ctx.show_error(
                    f"Named argument {field.arg_name} to format string was not given",
                    error_code=ErrorCode.incompatible_call,
                )
            used_kwargs.add(field.arg_name)
    # Skip these checks in unions because the arguments may be used in a
    # different branch of the union. Ideally we'd error if they are unused
    # in all variants, but that's difficult to achieve with the current
    # abstractions.
    if not ctx.visitor.in_union_decomposition:
        unused_indices = set(range(len(args))) - used_indices
        if unused_indices:
            ctx.show_error(
                "Numbered argument(s) {} were not used".format(
                    ", ".join(map(str, sorted(unused_indices)))
                ),
                error_code=ErrorCode.incompatible_call,
            )
        unused_kwargs = set(kwargs) - used_kwargs
        if unused_kwargs:
            ctx.show_error(
                "Named argument(s) {} were not used".format(
                    ", ".join(sorted(unused_kwargs))
                ),
                error_code=ErrorCode.incompatible_call,
            )
    return TypedValue(str)


def _cast_impl(ctx: CallContext) -> Value:
    typ = ctx.vars["typ"]
    return type_from_value(typ, visitor=ctx.visitor, node=ctx.node)


def _type_from_typeform_arg(
    value: Value, ctx: CallContext, arg: str | None = None
) -> Value:
    allow_undefined_names = isinstance(value, KnownValue) and isinstance(value.val, str)
    return type_from_value(
        value,
        visitor=ctx.visitor,
        node=ctx.ast_for_arg(arg) if arg is not None else ctx.node,
        allow_undefined_names=allow_undefined_names,
    )


def _typeform_impl(ctx: CallContext) -> Value:
    typ = ctx.vars["typ"]
    type_form = _type_from_typeform_arg(typ, ctx)
    if type_form == AnyValue(AnySource.error):
        return AnyValue(AnySource.error)
    return TypeFormValue(type_form)


def _recursive_unanotate(val: Value) -> Value:
    # Maybe we should also recurse into type parameters?
    if isinstance(val, AnnotatedValue):
        return _recursive_unanotate(val.value)
    elif isinstance(val, MultiValuedValue):
        return unite_values(*[_recursive_unanotate(subval) for subval in val.vals])
    else:
        return val


def _assert_type_impl(ctx: CallContext) -> Value:
    val = ctx.vars["val"]
    typ = ctx.vars["typ"]
    expected_type = type_from_value(typ, visitor=ctx.visitor, node=ctx.node)
    can_assign = is_equivalent_with_reason(val, expected_type, ctx.visitor)
    if isinstance(can_assign, CanAssignError) and any(
        isinstance(subval, TypeVarValue) for subval in expected_type.walk_values()
    ):
        maybe_inferred = get_tv_map(
            expected_type, val, Relation.ASSIGNABLE, ctx.visitor
        )
        if not isinstance(maybe_inferred, CanAssignError):
            return val
    if isinstance(can_assign, CanAssignError):
        ctx.show_error(
            str(can_assign), error_code=ErrorCode.inference_failure, arg="val"
        )
    return val


def _subclasses_impl(ctx: CallContext) -> Value:
    """Overridden because typeshed types make it (T) => List[T] instead."""
    self_obj = ctx.vars["self"]
    if isinstance(self_obj, KnownValue) and isinstance(self_obj.val, type):
        return KnownValue(self_obj.val.__subclasses__())
    return GenericValue(list, [TypedValue(type)])


def _type_impl(ctx: CallContext) -> ImplReturn:
    varname = ctx.varname_for_arg("object")
    constraint = NULL_CONSTRAINT if varname is None else TypeOfConstraint(varname)
    return ImplReturn(ctx.vars["object"].get_type_value(ctx.visitor), constraint)


def _assert_is_impl(ctx: CallContext) -> ImplReturn:
    return _qcore_assert_impl(ctx, True)


def _assert_is_not_impl(ctx: CallContext) -> ImplReturn:
    return _qcore_assert_impl(ctx, False)


def _qcore_assert_impl(ctx: CallContext, positive: bool) -> ImplReturn:
    left_varname = ctx.varname_for_arg("expected")
    right_varname = ctx.varname_for_arg("actual")
    if left_varname is not None and isinstance(ctx.vars["actual"], KnownValue):
        varname = left_varname
        constrained_to = ctx.vars["actual"].val
    elif right_varname is not None and isinstance(ctx.vars["expected"], KnownValue):
        varname = right_varname
        constrained_to = ctx.vars["expected"].val
    else:
        return ImplReturn(KnownValue(None))

    no_return_unless = Constraint(
        varname, ConstraintType.intersect_with, positive, constrained_to
    )
    return ImplReturn(KnownValue(None), no_return_unless=no_return_unless)


def len_transformer(
    val: Value, op: type[ast.AST], comparator: object, checker_ctx: CanAssignContext
) -> Value:
    if not isinstance(comparator, int):
        return val
    if isinstance(len_of_value(val), KnownValue):
        return val  # no need to specify
    if op is ast.Eq:
        return intersect_values(
            intersect_values(val, PredicateValue(MinLen(comparator)), checker_ctx),
            PredicateValue(MaxLen(comparator)),
            checker_ctx,
        )
    elif op is ast.Lt:
        return intersect_values(
            val, PredicateValue(MaxLen(comparator - 1)), checker_ctx
        )
    elif op is ast.LtE:
        return intersect_values(val, PredicateValue(MaxLen(comparator)), checker_ctx)
    elif op is ast.Gt:
        return intersect_values(
            val, PredicateValue(MinLen(comparator + 1)), checker_ctx
        )
    elif op is ast.GtE:
        return intersect_values(val, PredicateValue(MinLen(comparator)), checker_ctx)
    else:
        return val


def _len_impl(ctx: CallContext) -> ImplReturn:
    varname = ctx.varname_for_arg("obj")
    if varname is None:
        constraint = NULL_CONSTRAINT
    else:
        constraint = PredicateProvider(varname, len_of_value, len_transformer)
    return ImplReturn(len_of_value(ctx.vars["obj"]), constraint)


def _builtin_any_impl(ctx: CallContext) -> ImplReturn:
    constraint = ctx.visitor.consume_generator(next(iter(ctx.vars.values())))
    return ImplReturn(ctx.inferred_return_value, constraint=constraint)


def _next_impl(ctx: CallContext) -> ImplReturn:
    constraint = ctx.visitor.consume_generator(next(iter(ctx.vars.values())))
    if len(ctx.vars) == 1:
        return ImplReturn(ctx.inferred_return_value, no_return_unless=constraint)
    return ImplReturn(ctx.inferred_return_value)


def _bool_impl(ctx: CallContext) -> Value:
    if ctx.vars["o"] is NO_ARG_SENTINEL:
        return KnownValue(False)

    # Maybe we should check boolability here too? But it seems fair to
    # believe the author if they explicitly wrote bool().
    varname = ctx.varname_for_arg("o")
    if varname is None:
        return TypedValue(bool)
    constraint = Constraint(
        varname, ConstraintType.is_truthy, positive=True, value=None
    )
    return annotate_with_constraint(TypedValue(bool), constraint)


# Any has a __call__ method at runtime that always raises.
def _any_impl(ctx: CallContext) -> Value:
    ctx.show_error("Any is not callable. Maybe you meant cast(Any, ...)?")
    return AnyValue(AnySource.error)


_TYPEDDICT_OPTION_KEYWORDS = {"total", "closed", "extra_items"}


def _get_known_kwargs_entries(kwargs_value: Value) -> dict[str, tuple[bool, Value]]:
    kwargs_value = replace_known_sequence_value(kwargs_value)
    entries: dict[str, tuple[bool, Value]] = {}
    if isinstance(kwargs_value, TypedDictValue):
        for key, entry in kwargs_value.items.items():
            entries[key] = (entry.required, entry.typ)
    elif isinstance(kwargs_value, DictIncompleteValue):
        for pair in kwargs_value.kv_pairs:
            if pair.is_many:
                continue
            key = replace_fallback(pair.key)
            if isinstance(key, KnownValue) and isinstance(key.val, str):
                entries[key.val] = (pair.is_required, pair.value)
    return entries


def _typeddict_synthetic_value(
    ctx: CallContext, *, has_fields: bool, has_keyword_fields: bool
) -> Value | None:
    typename = replace_fallback(ctx.vars["typename"])
    if not (isinstance(typename, KnownValue) and isinstance(typename.val, str)):
        return None

    total_var = replace_fallback(ctx.vars.get("total", NO_ARG_SENTINEL))
    if total_var is NO_ARG_SENTINEL:
        total_var = KnownValue(True)
    total = (
        total_var.val
        if isinstance(total_var, KnownValue) and isinstance(total_var.val, bool)
        else True
    )
    closed_var = replace_fallback(ctx.vars.get("closed", NO_ARG_SENTINEL))
    closed = (
        closed_var.val
        if isinstance(closed_var, KnownValue) and isinstance(closed_var.val, bool)
        else False
    )

    extra_keys: Value | None = None
    extra_items = replace_fallback(ctx.vars.get("extra_items", NO_ARG_SENTINEL))
    if extra_items is not NO_ARG_SENTINEL:
        extra_keys = type_from_value(
            extra_items, ctx.visitor, ctx.ast_for_arg("extra_items")
        )
    elif closed:
        extra_keys = NO_RETURN_VALUE

    items: dict[str, TypedDictEntry] = {}
    fields_node = ctx.ast_for_arg("fields")
    if has_fields:
        fields = replace_fallback(ctx.vars["fields"])
        if isinstance(fields, KnownValue) and isinstance(fields.val, dict):
            for key, val in fields.val.items():
                if not isinstance(key, str):
                    continue
                items[key] = _typeddict_entry_from_field_value(
                    KnownValue(val), required=total, ctx=ctx, node=fields_node
                )
        elif isinstance(fields, DictIncompleteValue):
            for pair in fields.kv_pairs:
                if pair.is_many:
                    continue
                for key in flatten_values(pair.key):
                    if isinstance(key, KnownValue) and isinstance(key.val, str):
                        items[key.val] = _typeddict_entry_from_field_value(
                            pair.value, required=total, ctx=ctx, node=fields_node
                        )
    elif has_keyword_fields:
        for key, (_, value) in _get_known_kwargs_entries(ctx.vars["kwargs"]).items():
            if key in _TYPEDDICT_OPTION_KEYWORDS:
                continue
            items[key] = _typeddict_entry_from_field_value(
                value, required=total, ctx=ctx, node=ctx.ast_for_arg("kwargs")
            )

    return SyntheticClassObjectValue(
        typename.val, TypedDictValue(items, extra_keys=extra_keys)
    )


def _typeddict_entry_from_field_value(
    field_value: Value, *, required: bool, ctx: CallContext, node: ast.AST | None
) -> TypedDictEntry:
    ann_expr = annotation_expr_from_value(field_value, visitor=ctx.visitor, node=node)
    item_type, qualifiers = ann_expr.unqualify(
        {Qualifier.ReadOnly, Qualifier.Required, Qualifier.NotRequired},
        mutually_exclusive_qualifiers=((Qualifier.Required, Qualifier.NotRequired),),
        qualifier_error_code=ErrorCode.invalid_qualifier,
    )
    if Qualifier.Required in qualifiers:
        required = True
    if Qualifier.NotRequired in qualifiers:
        required = False
    return TypedDictEntry(
        typ=item_type, required=required, readonly=Qualifier.ReadOnly in qualifiers
    )


def _typeddict_impl(ctx: CallContext) -> Value:
    _check_assignment_name_match(ctx, "typename", "TypedDict")
    fields = ctx.vars["fields"]
    kwargs = ctx.vars["kwargs"]
    has_fields = fields is not NO_ARG_SENTINEL and fields != KnownValue(None)
    has_qualifying_error = False

    keyword_field_names = [
        key
        for key in _get_known_kwargs_entries(kwargs)
        if key not in _TYPEDDICT_OPTION_KEYWORDS
    ]
    has_keyword_fields = bool(keyword_field_names)
    if has_fields and keyword_field_names:
        node = None
        if isinstance(ctx.node, ast.Call):
            for keyword in ctx.node.keywords:
                if keyword.arg in keyword_field_names:
                    node = keyword
                    break
        ctx.show_error(
            "TypedDict takes either a dict or keyword arguments, but not both",
            ErrorCode.incompatible_call,
            node=node,
        )
        has_qualifying_error = True

    fields_node = ctx.ast_for_arg("fields")
    if has_fields:
        if not isinstance(fields_node, ast.Dict):
            ctx.show_error(
                "TypedDict fields argument must be a dictionary literal",
                ErrorCode.incompatible_call,
                arg="fields",
            )
            has_qualifying_error = True
        else:
            for key in fields_node.keys:
                if key is None:
                    ctx.show_error(
                        "TypedDict fields argument cannot use dictionary unpacking",
                        ErrorCode.incompatible_call,
                        node=fields_node,
                    )
                    has_qualifying_error = True
                    break
                if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
                    ctx.show_error(
                        "TypedDict field names must be string literals",
                        ErrorCode.incompatible_call,
                        node=key,
                    )
                    has_qualifying_error = True
                    break

    if not has_qualifying_error:
        synthetic_value = _typeddict_synthetic_value(
            ctx, has_fields=has_fields, has_keyword_fields=has_keyword_fields
        )
        if synthetic_value is not None:
            return synthetic_value
    return ctx.inferred_return_value


def _newtype_contains_any(value: Value) -> bool:
    value = replace_fallback(value)
    for subval in value.walk_values():
        subval = replace_fallback(subval)
        if isinstance(subval, AnyValue) and subval.source is AnySource.explicit:
            return True
    return False


def _newtype_contains_typevar(
    value: Value, seen_aliases: set[tuple[int, tuple[Value, ...]]] | None = None
) -> bool:
    if seen_aliases is None:
        seen_aliases = set()
    if isinstance(value, PartialCallValue):

        def _is_type_param_constructor(obj: object) -> bool:
            module = safe_getattr(obj, "__module__", None)
            name = safe_getattr(obj, "__name__", None)
            return module in {"typing", "typing_extensions"} and name in {
                "TypeVar",
                "ParamSpec",
                "TypeVarTuple",
            }

        runtime_value = replace_fallback(value.runtime_value)
        if isinstance(value.callee, KnownValue) and _is_type_param_constructor(
            value.callee.val
        ):
            return True
        if isinstance(runtime_value, TypedValue) and _is_type_param_constructor(
            runtime_value.typ
        ):
            return True
        return _newtype_contains_typevar(value.callee, seen_aliases) or any(
            _newtype_contains_typevar(argument, seen_aliases)
            for argument in value.arguments.values()
        )
    if isinstance(value, PartialValue):
        return _newtype_contains_typevar(value.root, seen_aliases) or any(
            _newtype_contains_typevar(member, seen_aliases) for member in value.members
        )

    value = replace_fallback_except(value, (TypeAliasValue, TypeVarValue))
    if isinstance(value, TypeAliasValue):
        key = (id(value.alias), tuple(value.type_arguments))
        if key in seen_aliases:
            return False
        seen_aliases.add(key)
        return _newtype_contains_typevar(value.get_value(), seen_aliases) or any(
            _newtype_contains_typevar(arg, seen_aliases) for arg in value.type_arguments
        )
    if isinstance(value, AnyValue):
        return value.source is AnySource.generic_argument
    if isinstance(value, KnownValue):
        return is_typevarlike(value.val)
    if isinstance(value, TypeVarValue):
        return True
    if isinstance(value, TypeFormValue):
        return _newtype_contains_typevar(value.inner_type, seen_aliases)
    if isinstance(value, NewTypeValue):
        return _newtype_contains_typevar(value.value, seen_aliases)
    if isinstance(value, AnnotatedValue):
        return _newtype_contains_typevar(value.value, seen_aliases)
    if isinstance(value, GenericValue):
        return any(_newtype_contains_typevar(arg, seen_aliases) for arg in value.args)
    if isinstance(value, SequenceValue):
        return any(
            _newtype_contains_typevar(member, seen_aliases)
            for _, member in value.members
        )
    if isinstance(value, MultiValuedValue):
        return any(
            _newtype_contains_typevar(subval, seen_aliases) for subval in value.vals
        )
    if isinstance(value, SubclassValue):
        return _newtype_contains_typevar(value.typ, seen_aliases)
    return False


def _newtype_is_protocol(value: Value, ctx: CallContext) -> bool:
    value = replace_fallback(value)
    if isinstance(value, AnnotatedValue):
        return _newtype_is_protocol(value.value, ctx)
    if isinstance(value, GenericValue):
        return (
            isinstance(value.typ, type)
            and ctx.visitor.checker.make_type_object(value.typ).is_protocol()
        )
    if isinstance(value, TypedValue):
        return (
            isinstance(value.typ, type)
            and ctx.visitor.checker.make_type_object(value.typ).is_protocol()
        )
    if isinstance(value, SubclassValue):
        return _newtype_is_protocol(value.typ, ctx)
    if isinstance(value, TypeAliasValue):
        return _newtype_is_protocol(value.get_value(), ctx)
    if isinstance(value, MultiValuedValue):
        return any(_newtype_is_protocol(subval, ctx) for subval in value.vals)
    return False


def _newtype_is_typed_dict(value: Value) -> bool:
    value = replace_fallback(value)
    if isinstance(value, TypedDictValue):
        return True
    if isinstance(value, AnnotatedValue):
        return _newtype_is_typed_dict(value.value)
    if isinstance(value, MultiValuedValue):
        return any(_newtype_is_typed_dict(subval) for subval in value.vals)
    if isinstance(value, TypeAliasValue):
        return _newtype_is_typed_dict(value.get_value())
    return False


def _newtype_is_literal(value: Value) -> bool:
    value = replace_fallback(value)
    if isinstance(value, AnnotatedValue):
        return _newtype_is_literal(value.value)
    if isinstance(value, KnownValue):
        return not isinstance(value.val, type)
    if isinstance(value, MultiValuedValue):
        vals = list(value.vals)
        return bool(vals) and all(_newtype_is_literal(subval) for subval in vals)
    if isinstance(value, TypeAliasValue):
        return _newtype_is_literal(value.get_value())
    return False


def _newtype_runtime_has_type_parameters(value: Value) -> bool:
    value = replace_fallback(value)
    if isinstance(value, AnnotatedValue):
        return _newtype_runtime_has_type_parameters(value.value)
    if isinstance(value, MultiValuedValue):
        return any(
            _newtype_runtime_has_type_parameters(subval) for subval in value.vals
        )
    if not isinstance(value, KnownValue):
        return False
    params = safe_getattr(value.val, "__parameters__", ())
    return bool(params)


def _newtype_runtime_is_union(value: Value) -> bool:
    value = replace_fallback(value)
    if isinstance(value, AnnotatedValue):
        return _newtype_runtime_is_union(value.value)
    if isinstance(value, MultiValuedValue):
        return any(_newtype_runtime_is_union(subval) for subval in value.vals)
    if not isinstance(value, KnownValue):
        return False
    return is_union(value.val) or is_union(typing.get_origin(value.val))


def _runtime_type_from_value(value: Value) -> object | None:
    value = replace_fallback(value)
    if isinstance(value, KnownValue):
        return value.val
    if isinstance(value, NewTypeValue):
        return value.newtype
    if isinstance(value, AnyValue) and value.source is AnySource.explicit:
        return typing.Any
    if isinstance(value, TypeAliasValue):
        return _runtime_type_from_value(value.get_value())
    if isinstance(value, AnnotatedValue):
        return _runtime_type_from_value(value.value)
    if isinstance(value, TypedValue):
        if isinstance(value.typ, type):
            return value.typ
        return None
    if isinstance(value, GenericValue):
        if not isinstance(value.typ, type):
            return None
        args: list[object] = []
        for arg in value.args:
            runtime_arg = _runtime_type_from_value(arg)
            if runtime_arg is None:
                return None
            args.append(runtime_arg)
        try:
            rt = value.typ
            if len(args) == 1:
                return rt[args[0]]  # static analysis: ignore[unsupported_operation]
            return rt[tuple(args)]  # static analysis: ignore[unsupported_operation]
        except Exception:
            return None
    return None


def _newtype_impl(ctx: CallContext) -> Value:
    _check_assignment_name_match(ctx, "name", "NewType")
    name_value = replace_fallback(ctx.vars["name"])
    if not (isinstance(name_value, KnownValue) and isinstance(name_value.val, str)):
        return ctx.inferred_return_value

    has_qualifying_error = False

    supertype = type_from_value(ctx.vars["tp"], ctx.visitor, ctx.ast_for_arg("tp"))
    if (
        _newtype_runtime_has_type_parameters(ctx.vars["tp"])
        or _newtype_runtime_is_union(ctx.vars["tp"])
        or _newtype_contains_typevar(ctx.vars["tp"])
        or _newtype_contains_typevar(supertype)
    ):
        ctx.show_error(
            "NewType base type cannot be generic", ErrorCode.incompatible_call, arg="tp"
        )
        has_qualifying_error = True
    elif _newtype_contains_any(supertype):
        ctx.show_error(
            "NewType base type cannot be Any", ErrorCode.incompatible_call, arg="tp"
        )
        has_qualifying_error = True
    elif _newtype_is_typed_dict(supertype):
        ctx.show_error(
            "NewType base type cannot be a TypedDict",
            ErrorCode.incompatible_call,
            arg="tp",
        )
        has_qualifying_error = True
    elif _newtype_is_protocol(supertype, ctx):
        ctx.show_error(
            "NewType base type cannot be a protocol",
            ErrorCode.incompatible_call,
            arg="tp",
        )
        has_qualifying_error = True
    elif _newtype_is_literal(supertype):
        ctx.show_error(
            "NewType base type cannot be a literal type",
            ErrorCode.incompatible_call,
            arg="tp",
        )
        has_qualifying_error = True

    if has_qualifying_error:
        return ctx.inferred_return_value

    runtime_supertype = _runtime_type_from_value(supertype)
    if runtime_supertype is None:
        return ctx.inferred_return_value
    return KnownValue(NewType(name_value.val, runtime_supertype))


# Should not be necessary, but by default we pick up a wrong signature for
# typing.NamedTuple
def _namedtuple_impl(ctx: CallContext) -> Value:
    _check_assignment_name_match(ctx, "typename", "NamedTuple")
    # On 3.15+, the signature has no **kwargs parameter and already rejects
    # the calls checked below.
    if "kwargs" not in ctx.vars:
        return AnyValue(AnySource.inference)

    has_kwargs = bool(_get_known_kwargs_entries(ctx.vars["kwargs"]))
    # Mirrors the runtime logic in typing.NamedTuple in 3.13 and 3.14.
    if ctx.vars["fields"] is NO_ARG_SENTINEL:
        if has_kwargs:
            ctx.show_error(
                'Creating "NamedTuple" classes using keyword arguments'
                " is deprecated and will be disallowed in Python 3.15. "
                "Use the class-based or functional syntax instead.",
                ErrorCode.deprecated,
                arg="kwargs",
            )
        else:
            ctx.show_error(
                'Failing to pass a value for the "fields" parameter'
                " is deprecated and will be disallowed in Python 3.15.",
                ErrorCode.deprecated,
            )
    elif ctx.vars["fields"] == KnownValue(None):
        if has_kwargs:
            ctx.show_error(
                'Cannot pass "None" as the "fields" parameter '
                "and also specify fields using keyword arguments",
                ErrorCode.incompatible_call,
                arg="fields",
            )
        else:
            ctx.show_error(
                'Passing "None" as the "fields" parameter '
                " is deprecated and will be disallowed in Python 3.15.",
                ErrorCode.deprecated,
                arg="fields",
            )
    elif has_kwargs:
        ctx.show_error(
            "Either list of fields or keywords"
            ' can be provided to "NamedTuple", not both',
            ErrorCode.incompatible_call,
            arg="kwargs",
        )

    return AnyValue(AnySource.inference)


def _enforce_literal_bool(ctx: CallContext, arg_name: str, default: bool) -> bool:
    arg_value = replace_fallback(ctx.vars[arg_name])
    if isinstance(arg_value, KnownValue) and isinstance(arg_value.val, bool):
        return arg_value.val
    ctx.show_error(
        f"{arg_name} argument must be a literal bool",
        ErrorCode.incompatible_call,
        arg=arg_name,
    )
    return default


def _dataclass_transform_impl(ctx: CallContext) -> Value:
    eq_default = _enforce_literal_bool(ctx, "eq_default", True)
    frozen_default = _enforce_literal_bool(ctx, "frozen_default", False)
    kw_only_default = _enforce_literal_bool(ctx, "kw_only_default", False)
    order_default = _enforce_literal_bool(ctx, "order_default", False)
    field_specifiers = concrete_values_from_iterable(
        ctx.vars.get("field_specifiers", KnownValue(())), ctx.visitor
    )
    if isinstance(field_specifiers, CanAssignError):
        ctx.show_error(
            "field_specifiers argument must be a tuple of dataclass field specifier"
            " classes",
            arg="field_specifiers",
            detail=str(field_specifiers),
        )
        field_specifiers = ()
    elif isinstance(field_specifiers, Value):
        ctx.show_error(
            "field_specifiers argument must be a tuple of dataclass field specifiers",
            arg="field_specifiers",
        )
        field_specifiers = ()

    extension = DataclassTransformDecoratorExtension(
        info=DataclassTransformInfo(
            eq_default=eq_default,
            frozen_default=frozen_default,
            kw_only_default=kw_only_default,
            order_default=order_default,
            field_specifiers=tuple(field_specifiers),
        )
    )
    return AnnotatedValue(TypedValue(_IdentityCallable), [extension])


def _get_assignment_target_name(ctx: CallContext) -> str | None:
    if ctx.node is None:
        return None
    match ctx.visitor.current_statement:
        case ast.Assign(targets=[ast.Name(id=varname)], value=value) if (
            value is ctx.node
        ):
            return varname
        case ast.AnnAssign(target=ast.Name(id=varname), value=value) if (
            value is ctx.node
        ):
            return varname
    return None


def _check_assignment_name_match(
    ctx: CallContext,
    name_arg: str,
    callee: str,
    code: Error = ErrorCode.must_have_same_name,
) -> None:
    name_val = ctx.vars.get(name_arg)
    target_name = _get_assignment_target_name(ctx)
    if (
        target_name is not None
        and isinstance(name_val, KnownValue)
        and isinstance(name_val.val, str)
    ):
        if name_val.val != target_name:
            ctx.show_error(
                f"{callee} named {name_val.val!r} must be assigned to "
                "a variable with the same name",
                code,
                arg=name_arg,
            )


def _typevar_impl(ctx: CallContext) -> Value:
    _check_assignment_name_match(ctx, "name", "TypeVar")
    _validate_type_param_partial_call(ctx)
    return ctx.inferred_return_value


def _paramspec_impl(ctx: CallContext) -> Value:
    _check_assignment_name_match(ctx, "name", "ParamSpec")
    if ctx.vars.get("bound", NO_ARG_SENTINEL) is not NO_ARG_SENTINEL:
        ctx.show_error(
            "ParamSpec bounds are not supported",
            ErrorCode.incompatible_call,
            arg="bound",
        )
    _validate_type_param_partial_call(ctx)
    return ctx.inferred_return_value


def _typevartuple_impl(ctx: CallContext) -> Value:
    _check_assignment_name_match(ctx, "name", "TypeVarTuple")
    if ctx.vars.get("bound", NO_ARG_SENTINEL) is not NO_ARG_SENTINEL:
        ctx.show_error(
            "TypeVarTuple bounds are not supported",
            ErrorCode.incompatible_call,
            arg="bound",
        )
    _validate_type_param_partial_call(ctx)
    return ctx.inferred_return_value


def _validate_type_param_partial_call(ctx: CallContext) -> None:
    make_type_param_from_value(
        PartialCallValue(
            callee=KnownValue(ctx.sig.callable),
            arguments=ctx.vars,
            runtime_value=ctx.inferred_return_value,
            node=ctx.node if ctx.node is not None else ctx.visitor.tree,
        ),
        visitor=ctx.visitor,
        node=ctx.ast_for_arg("default") if "default" in ctx.vars else ctx.node,
    )


def _sentinel_impl(ctx: CallContext) -> Value:
    _check_assignment_name_match(
        ctx, "name", "sentinel", ErrorCode.sentinel_must_have_same_name
    )
    repr = ctx.vars.get("repr", NO_ARG_SENTINEL)
    if repr is not NO_ARG_SENTINEL and repr != KnownValue(None):
        ctx.show_error(
            "The `repr` argument to `sentinel` is deprecated",
            ErrorCode.incompatible_call,
            arg="repr",
        )
    return ctx.inferred_return_value


_POS_ONLY = ParameterKind.POSITIONAL_ONLY
_ENCODING_PARAMETER = SigParameter(
    "encoding", annotation=TypedValue(str), default=KnownValue("")
)

T = TypeVar("T")
K = TypeVar("K")
V = TypeVar("V")


class _IdentityCallable:
    def __call__(self, arg: T, /) -> T:
        raise NotImplementedError


def get_default_argspecs() -> dict[object, ConcreteSignature]:
    signatures = []
    try:
        special_form_getitem = getattr(typing, "_SpecialForm").__getitem__
    except Exception:
        pass
    else:
        signatures.append(
            Signature.make(
                [
                    SigParameter("self", _POS_ONLY),
                    SigParameter("parameters", _POS_ONLY),
                ],
                callable=special_form_getitem,
                impl=_typing_special_form_getitem_impl,
                return_annotation=AnyValue(AnySource.inference),
            )
        )
    key_type = TypeVarValue(TypeVarParam(K, owner=None))
    value_type = TypeVarValue(TypeVarParam(V, owner=None))
    dict_self = SigParameter(
        "self", _POS_ONLY, annotation=GenericValue(dict, [key_type, value_type])
    )
    keys_view = GenericValue(collections.abc.KeysView, [key_type])
    signatures += [
        # pycroscope helpers
        Signature.make(
            [
                SigParameter("obj"),
                SigParameter("value", annotation=TypedValue(Value)),
                SigParameter(
                    "skip_annotated",
                    ParameterKind.KEYWORD_ONLY,
                    default=KnownValue(False),
                    annotation=TypedValue(bool),
                ),
            ],
            return_annotation=KnownValue(None),
            impl=_assert_is_value_impl,
            callable=assert_is_value,
        ),
        Signature.make(
            [SigParameter("value"), SigParameter("typ")],
            return_annotation=TypedValue(bool),
            impl=_is_assignable_impl,
            callable=runtime.is_assignable,
        ),
        Signature.make(
            [SigParameter("value"), SigParameter("typ")],
            return_annotation=TypedValue(bool),
            impl=_is_assignable_impl,
            callable=runtime.is_compatible,  # static analysis: ignore[deprecated]
        ),
        Signature.make(
            [
                SigParameter(
                    "value",
                    _POS_ONLY,
                    annotation=TypeVarValue(TypeVarParam(T, owner=None)),
                )
            ],
            return_annotation=TypeVarValue(TypeVarParam(T, owner=None)),
            impl=_reveal_type_impl,
            callable=reveal_type,
        ),
        Signature.make(
            [],
            return_annotation=KnownValue(None),
            impl=_reveal_locals_impl,
            callable=reveal_locals,
        ),
        Signature.make(
            [
                SigParameter(
                    "value",
                    _POS_ONLY,
                    annotation=TypeVarValue(TypeVarParam(T, owner=None)),
                )
            ],
            return_annotation=TypeVarValue(TypeVarParam(T, owner=None)),
            impl=_dump_value_impl,
            callable=dump_value,
        ),
        Signature.make(
            [
                SigParameter("typ", _POS_ONLY),
                SigParameter(
                    "include_virtual",
                    ParameterKind.KEYWORD_ONLY,
                    annotation=TypedValue(bool),
                    default=KnownValue(False),
                ),
            ],
            return_annotation=GenericValue(tuple, [TypedValue(type)]),
            impl=_get_mro_impl,
            callable=get_mro,
        ),
        Signature.make(
            [
                SigParameter("typ", _POS_ONLY),
                SigParameter("attr", _POS_ONLY, annotation=TypedValue(str)),
                SigParameter(
                    "on_class",
                    ParameterKind.KEYWORD_ONLY,
                    annotation=TypedValue(bool),
                    default=KnownValue(False),
                ),
                SigParameter(
                    "is_special_lookup",
                    ParameterKind.KEYWORD_ONLY,
                    annotation=TypedValue(bool),
                    default=KnownValue(False),
                ),
                SigParameter(
                    "receiver",
                    ParameterKind.KEYWORD_ONLY,
                    default=AnyValue(AnySource.inference),
                ),
            ],
            return_annotation=TypedValue(object),
            impl=_get_attribute_impl,
            callable=get_attribute,
        ),
        # builtins
        OverloadedSignature(
            [
                Signature.make(
                    [SigParameter("object", _POS_ONLY)],
                    callable=type,
                    impl=_type_impl,
                    return_annotation=TypedValue(type),
                ),
                Signature.make(
                    [
                        SigParameter("name", _POS_ONLY, annotation=TypedValue(str)),
                        SigParameter(
                            "bases",
                            _POS_ONLY,
                            annotation=GenericValue(tuple, [TypedValue(type)]),
                        ),
                        SigParameter(
                            "namespace", _POS_ONLY, annotation=TypedValue(dict)
                        ),
                    ],
                    callable=type,
                    return_annotation=TypedValue(type),
                ),
            ]
        ),
        Signature.make(
            [SigParameter("self", _POS_ONLY)],
            callable=type.__subclasses__,
            impl=_subclasses_impl,
            return_annotation=GenericValue(list, [TypedValue(type)]),
        ),
        Signature.make(
            [SigParameter("obj", _POS_ONLY), SigParameter("class_or_tuple", _POS_ONLY)],
            impl=_isinstance_impl,
            callable=isinstance,
            return_annotation=TypedValue(bool),
        ),
        Signature.make(
            [
                SigParameter("cls", _POS_ONLY, annotation=TypedValue(type)),
                SigParameter("class_or_tuple", _POS_ONLY),
            ],
            impl=_issubclass_impl,
            callable=issubclass,
            return_annotation=TypedValue(bool),
        ),
        Signature.make(
            [SigParameter("obj"), SigParameter("class_or_tuple")],
            impl=_isinstance_impl,
            callable=safe_isinstance,
            return_annotation=TypedValue(bool),
        ),
        Signature.make(
            [
                SigParameter("cls", _POS_ONLY, annotation=TypedValue(type)),
                SigParameter("class_or_tuple", _POS_ONLY),
            ],
            impl=_issubclass_impl,
            callable=safe_issubclass,
            return_annotation=TypedValue(bool),
        ),
        Signature.make(
            [
                SigParameter("object", _POS_ONLY),
                SigParameter("name", _POS_ONLY, annotation=TypedValue(str)),
                SigParameter("default", _POS_ONLY, default=NO_ARG_SENTINEL),
            ],
            return_annotation=AnyValue(AnySource.inference),
            callable=getattr,
        ),
        Signature.make(
            [
                SigParameter("obj", _POS_ONLY),
                SigParameter("name", _POS_ONLY, annotation=TypedValue(str)),
            ],
            impl=_hasattr_impl,
            callable=hasattr,
            return_annotation=TypedValue(bool),
        ),
        Signature.make(
            [
                SigParameter("obj", _POS_ONLY),
                SigParameter("name", _POS_ONLY, annotation=TypedValue(str)),
            ],
            impl=_hasattr_impl,
            callable=safe_hasattr,
            return_annotation=TypedValue(bool),
        ),
        Signature.make(
            [
                SigParameter("obj", _POS_ONLY),
                SigParameter("name", _POS_ONLY, annotation=TypedValue(str)),
            ],
            impl=_hasattr_impl,
            callable=hasattr_static,
            return_annotation=TypedValue(bool),
        ),
        Signature.make(
            [
                SigParameter("object", _POS_ONLY),
                SigParameter("name", _POS_ONLY, annotation=TypedValue(str)),
                SigParameter("value", _POS_ONLY),
            ],
            impl=_setattr_impl,
            callable=setattr,
            return_annotation=KnownValue(None),
        ),
        Signature.make(
            [
                SigParameter("type", _POS_ONLY, default=NO_ARG_SENTINEL),
                SigParameter("obj", _POS_ONLY, default=NO_ARG_SENTINEL),
            ],
            impl=_super_impl,
            callable=super,
            return_annotation=SuperValue(AnyValue(AnySource.inference)),
        ),
        Signature.make(
            [SigParameter("iterable", _POS_ONLY, default=NO_ARG_SENTINEL)],
            impl=_tuple_impl,
            callable=tuple,
            return_annotation=TypedValue(tuple),
        ),
        Signature.make(
            [SigParameter("iterable", _POS_ONLY, default=NO_ARG_SENTINEL)],
            impl=_list_impl,
            callable=list,
            return_annotation=TypedValue(list),
        ),
        Signature.make(
            [SigParameter("iterable", _POS_ONLY, default=NO_ARG_SENTINEL)],
            impl=_set_impl,
            callable=set,
            return_annotation=TypedValue(set),
        ),
        Signature.make(
            [
                SigParameter("self", _POS_ONLY, annotation=TypedValue(list)),
                SigParameter("object", _POS_ONLY),
            ],
            callable=list.append,
            impl=_list_append_impl,
            return_annotation=KnownValue(None),
        ),
        Signature.make(
            [
                SigParameter("self", _POS_ONLY, annotation=TypedValue(list)),
                SigParameter("x", _POS_ONLY, annotation=TypedValue(list)),
            ],
            callable=list.__add__,
            impl=_list_add_impl,
            return_annotation=TypedValue(list),
        ),
        Signature.make(
            [
                SigParameter("self", _POS_ONLY, annotation=TypedValue(list)),
                SigParameter(
                    "x", _POS_ONLY, annotation=TypedValue(collections.abc.Iterable)
                ),
            ],
            callable=list.__iadd__,
            impl=_list_iadd_impl,
            return_annotation=TypedValue(list),
        ),
        Signature.make(
            [
                SigParameter("self", _POS_ONLY, annotation=TypedValue(list)),
                SigParameter(
                    "iterable",
                    _POS_ONLY,
                    annotation=TypedValue(collections.abc.Iterable),
                ),
            ],
            callable=list.extend,
            impl=_list_extend_impl,
            return_annotation=KnownValue(None),
        ),
        Signature.make(
            [
                SigParameter("self", _POS_ONLY, annotation=TypedValue(list)),
                SigParameter("obj", _POS_ONLY),
            ],
            callable=list.__getitem__,
            impl=_list_getitem_impl,
            return_annotation=AnyValue(AnySource.inference),
        ),
        Signature.make(
            [
                SigParameter("self", _POS_ONLY, annotation=TypedValue(tuple)),
                SigParameter("obj", _POS_ONLY),
            ],
            callable=tuple.__getitem__,
            impl=_tuple_getitem_impl,
            return_annotation=AnyValue(AnySource.inference),
        ),
        Signature.make(
            [
                SigParameter(
                    "self", _POS_ONLY, annotation=TypedValue(collections.abc.Sequence)
                ),
                SigParameter("obj", _POS_ONLY),
            ],
            callable=collections.abc.Sequence.__getitem__,
            impl=_sequence_getitem_impl,
            return_annotation=AnyValue(AnySource.inference),
        ),
        Signature.make(
            [
                SigParameter("self", _POS_ONLY, annotation=TypedValue(set)),
                SigParameter("object", _POS_ONLY),
            ],
            callable=set.add,
            impl=_set_add_impl,
            return_annotation=KnownValue(None),
        ),
        Signature.make(
            [
                SigParameter("self", _POS_ONLY, annotation=TypedValue(dict)),
                SigParameter("k", _POS_ONLY),
                SigParameter("v", _POS_ONLY),
            ],
            callable=dict.__setitem__,
            impl=_dict_setitem_impl,
            return_annotation=KnownValue(None),
        ),
        OverloadedSignature(
            [
                Signature.make(
                    [
                        SigParameter(
                            "iterable",
                            _POS_ONLY,
                            annotation=GenericValue(
                                collections.abc.Iterable,
                                [TypeVarValue(TypeVarParam(K, owner=None))],
                            ),
                        ),
                        SigParameter(
                            "value",
                            _POS_ONLY,
                            annotation=KnownValue(None),
                            default=KnownValue(None),
                        ),
                    ],
                    callable=dict.fromkeys,
                    impl=_dict_fromkeys_impl,
                    return_annotation=GenericValue(
                        dict,
                        [
                            TypeVarValue(TypeVarParam(K, owner=None)),
                            AnyValue(AnySource.explicit) | KnownValue(None),
                        ],
                    ),
                ),
                Signature.make(
                    [
                        SigParameter(
                            "iterable",
                            _POS_ONLY,
                            annotation=GenericValue(
                                collections.abc.Iterable,
                                [TypeVarValue(TypeVarParam(K, owner=None))],
                            ),
                        ),
                        SigParameter(
                            "value",
                            _POS_ONLY,
                            annotation=TypeVarValue(TypeVarParam(V, owner=None)),
                        ),
                    ],
                    callable=dict.fromkeys,
                    impl=_dict_fromkeys_impl,
                    return_annotation=GenericValue(
                        dict,
                        [
                            TypeVarValue(TypeVarParam(K, owner=None)),
                            TypeVarValue(TypeVarParam(V, owner=None)),
                        ],
                    ),
                ),
            ]
        ),
        Signature.make(
            [dict_self, SigParameter("k", _POS_ONLY)],
            callable=dict.__getitem__,
            impl=_dict_getitem_impl,
            return_annotation=value_type,
        ),
        Signature.make(
            [
                SigParameter("self", _POS_ONLY, annotation=TypedValue(dict)),
                SigParameter("key", _POS_ONLY),
                SigParameter("default", _POS_ONLY, default=KnownValue(None)),
            ],
            callable=dict.get,
            impl=_dict_get_impl,
            return_annotation=AnyValue(AnySource.inference),
        ),
        Signature.make(
            [
                SigParameter("self", _POS_ONLY, annotation=TypedValue(dict)),
                SigParameter("key", _POS_ONLY),
                SigParameter("default", _POS_ONLY, default=KnownValue(None)),
            ],
            callable=dict.setdefault,
            impl=_dict_setdefault_impl,
            return_annotation=AnyValue(AnySource.inference),
        ),
        Signature.make(
            [
                SigParameter("self", _POS_ONLY, annotation=TypedValue(dict)),
                SigParameter("key", _POS_ONLY),
                SigParameter("default", _POS_ONLY, default=NO_ARG_SENTINEL),
            ],
            callable=dict.pop,
            impl=_dict_pop_impl,
            return_annotation=AnyValue(AnySource.inference),
        ),
        Signature.make(
            [SigParameter("self", _POS_ONLY, annotation=TypedValue(dict))],
            callable=dict.clear,
            impl=_dict_clear_impl,
            return_annotation=KnownValue(None),
        ),
        Signature.make(
            [SigParameter("self", _POS_ONLY, annotation=TypedValue(dict))],
            callable=dict.popitem,
            impl=_dict_popitem_impl,
            return_annotation=AnyValue(AnySource.inference),
        ),
        Signature.make(
            [
                SigParameter("self", _POS_ONLY, annotation=TypedValue(dict)),
                SigParameter("key", _POS_ONLY),
            ],
            callable=dict.__delitem__,
            impl=_dict_delitem_impl,
            return_annotation=KnownValue(None),
        ),
        Signature.make(
            [
                SigParameter("self", _POS_ONLY, annotation=TypedValue(dict)),
                SigParameter("m", _POS_ONLY, default=NO_ARG_SENTINEL),
                SigParameter("kwargs", ParameterKind.VAR_KEYWORD),
            ],
            return_annotation=KnownValue(None),
            callable=dict.update,
            impl=_dict_update_impl,
        ),
        Signature.make(
            [
                SigParameter(
                    "self",
                    _POS_ONLY,
                    annotation=GenericValue(
                        dict,
                        [
                            TypeVarValue(TypeVarParam(K, owner=None)),
                            TypeVarValue(TypeVarParam(V, owner=None)),
                        ],
                    ),
                )
            ],
            return_annotation=DictIncompleteValue(
                dict,
                [
                    KVPair(
                        TypeVarValue(TypeVarParam(K, owner=None)),
                        TypeVarValue(TypeVarParam(V, owner=None)),
                        is_many=True,
                    )
                ],
            ),
            callable=dict.copy,
        ),
        # Implementations of keys/items/values to compensate for incomplete
        # typeshed support. In the stubs these return instances of a private class
        # that doesn't exist in reality.
        Signature.make(
            [dict_self],
            return_annotation=keys_view,
            callable=dict.keys,
            impl=_dict_keys_impl,
        ),
        Signature.make(
            [SigParameter("self", _POS_ONLY, annotation=TypedValue(dict))],
            callable=dict.values,
            impl=_dict_values_impl,
        ),
        Signature.make(
            [SigParameter("self", _POS_ONLY, annotation=TypedValue(dict))],
            callable=dict.items,
            impl=_dict_items_impl,
        ),
        Signature.make(
            [dict_self],
            return_annotation=keys_view,
            callable=collections.OrderedDict.keys,
            impl=_dict_keys_impl,
        ),
        Signature.make(
            [SigParameter("self", _POS_ONLY, annotation=TypedValue(dict))],
            callable=collections.OrderedDict.values,
            impl=_dict_values_impl,
        ),
        Signature.make(
            [SigParameter("self", _POS_ONLY, annotation=TypedValue(dict))],
            callable=collections.OrderedDict.items,
            impl=_dict_items_impl,
        ),
        Signature.make(
            [
                SigParameter("self", _POS_ONLY, annotation=TypedValue(bytes)),
                _ENCODING_PARAMETER,
                SigParameter(
                    "errors", annotation=TypedValue(str), default=KnownValue("")
                ),
            ],
            return_annotation=TypedValue(str),
            callable=bytes.decode,
            allow_call=True,
        ),
        Signature.make(
            [
                SigParameter("self", _POS_ONLY, annotation=TypedValue(str)),
                _ENCODING_PARAMETER,
                SigParameter(
                    "errors", annotation=TypedValue(str), default=KnownValue("")
                ),
            ],
            return_annotation=TypedValue(bytes),
            callable=str.encode,
            allow_call=True,
        ),
        Signature.make(
            [
                SigParameter("self", _POS_ONLY, annotation=TypedValue(str)),
                SigParameter("args", ParameterKind.VAR_POSITIONAL),
                SigParameter("kwargs", ParameterKind.VAR_KEYWORD),
            ],
            impl=_str_format_impl,
            callable=str.format,
            return_annotation=TypedValue(str),
        ),
        Signature.make(
            [SigParameter("typ", _POS_ONLY), SigParameter("val", _POS_ONLY)],
            callable=cast,
            impl=_cast_impl,
        ),
        Signature.make(
            [
                SigParameter(
                    "val",
                    _POS_ONLY,
                    annotation=TypeVarValue(TypeVarParam(T, owner=None)),
                ),
                SigParameter("typ", _POS_ONLY),
            ],
            return_annotation=TypeVarValue(TypeVarParam(T, owner=None)),
            callable=assert_type,
            impl=_assert_type_impl,
        ),
        Signature.make(
            [
                SigParameter(
                    "obj",
                    ParameterKind.POSITIONAL_ONLY,
                    annotation=TypedValue(collections.abc.Sized),
                )
            ],
            callable=len,
            impl=_len_impl,
            return_annotation=TypedValue(int),
        ),
        Signature.make(
            [SigParameter("o", ParameterKind.POSITIONAL_ONLY, default=NO_ARG_SENTINEL)],
            callable=bool,
            impl=_bool_impl,
            return_annotation=TypedValue(bool),
        ),
        Signature.make(
            [
                SigParameter("args", ParameterKind.VAR_POSITIONAL),
                SigParameter("kwargs", ParameterKind.VAR_KEYWORD),
            ],
            callable=typing.Any,
            impl=_any_impl,
            return_annotation=AnyValue(AnySource.error),
        ),
        # Typeshed has it as TypeGuard[Callable[..., object]], which causes some
        # false positives.
        Signature.make(
            [
                SigParameter(
                    "obj", ParameterKind.POSITIONAL_ONLY, annotation=TypedValue(object)
                )
            ],
            callable=callable,
            return_annotation=AnnotatedValue(
                TypedValue(bool),
                [ParameterTypeGuardExtension("obj", CallableValue(ANY_SIGNATURE))],
            ),
        ),
        Signature.make(
            [
                SigParameter("a", ParameterKind.POSITIONAL_ONLY),
                SigParameter("b", ParameterKind.POSITIONAL_ONLY),
            ],
            callable=operator.getitem,
            impl=_getitem_impl,
        ),
    ]
    if qcore is not None:
        signatures += [
            Signature.make(
                [
                    SigParameter("expected"),
                    SigParameter("actual"),
                    SigParameter("message", default=KnownValue(None)),
                    SigParameter("extra", default=KnownValue(None)),
                ],
                callable=qcore.asserts.assert_is,
                impl=_assert_is_impl,
                return_annotation=KnownValue(None),
            ),
            Signature.make(
                [
                    SigParameter("expected"),
                    SigParameter("actual"),
                    SigParameter("message", default=KnownValue(None)),
                    SigParameter("extra", default=KnownValue(None)),
                ],
                callable=qcore.asserts.assert_is_not,
                impl=_assert_is_not_impl,
                return_annotation=KnownValue(None),
            ),
            Signature.make(
                [
                    SigParameter("value"),
                    SigParameter("types"),
                    SigParameter("message", default=KnownValue(None)),
                    SigParameter("extra", default=KnownValue(None)),
                ],
                callable=qcore.asserts.assert_is_instance,
                impl=_assert_is_instance_impl,
                return_annotation=KnownValue(None),
            ),
        ]

    name_param = SigParameter("name", _POS_ONLY, annotation=TypedValue(str))
    bound_param = SigParameter(
        "bound",
        ParameterKind.KEYWORD_ONLY,
        default=NO_ARG_SENTINEL,
        annotation=TypeFormValue(TypedValue(object)),
    )
    covariant_param = SigParameter(
        "covariant",
        ParameterKind.KEYWORD_ONLY,
        default=KnownValue(False),
        annotation=TypedValue(bool),
    )
    contravariant_param = SigParameter(
        "contravariant",
        ParameterKind.KEYWORD_ONLY,
        default=KnownValue(False),
        annotation=TypedValue(bool),
    )
    infer_variance_param = SigParameter(
        "infer_variance",
        ParameterKind.KEYWORD_ONLY,
        default=KnownValue(False),
        annotation=TypedValue(bool),
    )
    default_param = SigParameter(
        "default",
        ParameterKind.KEYWORD_ONLY,
        default=NO_ARG_SENTINEL,
        annotation=TypeFormValue(TypedValue(object)),
    )
    for mod in typing, typing_extensions:
        newtype = getattr(mod, "NewType")
        signatures.append(
            Signature.make(
                [
                    SigParameter("name", annotation=TypedValue(str)),
                    SigParameter(name="tp"),
                ],
                callable=newtype,
                impl=_newtype_impl,
            )
        )

        try:
            typevar_class = getattr(mod, "TypeVar")
        except AttributeError:
            pass
        else:
            typevar_params = [
                SigParameter(
                    "name",
                    ParameterKind.POSITIONAL_OR_KEYWORD,
                    annotation=TypedValue(str),
                ),
                SigParameter(
                    "constraints",
                    ParameterKind.VAR_POSITIONAL,
                    annotation=AnyValue(AnySource.explicit),
                ),
                SigParameter(
                    "bound",
                    ParameterKind.KEYWORD_ONLY,
                    default=NO_ARG_SENTINEL,
                    annotation=AnyValue(AnySource.explicit),
                ),
                SigParameter(
                    "covariant",
                    ParameterKind.KEYWORD_ONLY,
                    default=KnownValue(False),
                    annotation=TypedValue(bool),
                ),
                SigParameter(
                    "contravariant",
                    ParameterKind.KEYWORD_ONLY,
                    default=KnownValue(False),
                    annotation=TypedValue(bool),
                ),
            ]
            if sys.version_info >= (3, 11) or mod is typing_extensions:
                typevar_params.append(infer_variance_param)
            if sys.version_info >= (3, 12) or mod is typing_extensions:
                typevar_params.append(
                    SigParameter(
                        "default",
                        ParameterKind.KEYWORD_ONLY,
                        default=NO_ARG_SENTINEL,
                        annotation=AnyValue(AnySource.explicit),
                    )
                )
            sig = Signature.make(
                typevar_params,
                return_annotation=TypedValue(typevar_class),
                callable=typevar_class,
                impl=_typevar_impl,
                allow_call=False,
                allow_partial_call=True,
            )
            signatures.append(sig)
        try:
            paramspec_class = getattr(mod, "ParamSpec")
        except AttributeError:
            pass
        else:
            paramspec_params = [
                SigParameter(
                    "name",
                    ParameterKind.POSITIONAL_OR_KEYWORD,
                    annotation=TypedValue(str),
                )
            ]
            if sys.version_info >= (3, 13) or mod is typing_extensions:
                paramspec_params.append(
                    SigParameter(
                        "default",
                        ParameterKind.KEYWORD_ONLY,
                        default=NO_ARG_SENTINEL,
                        annotation=AnyValue(AnySource.explicit),
                    )
                )
            sig = Signature.make(
                paramspec_params,
                return_annotation=TypedValue(paramspec_class),
                callable=paramspec_class,
                impl=_paramspec_impl,
                allow_call=False,
                allow_partial_call=True,
            )
            signatures.append(sig)
        try:
            typevartuple_class = getattr(mod, "TypeVarTuple")
        except AttributeError:
            pass
        else:
            typevartuple_params = [
                SigParameter(
                    "name",
                    ParameterKind.POSITIONAL_OR_KEYWORD,
                    annotation=TypedValue(str),
                )
            ]
            if sys.version_info >= (3, 13) or mod is typing_extensions:
                typevartuple_params.append(
                    SigParameter(
                        "default",
                        ParameterKind.KEYWORD_ONLY,
                        default=NO_ARG_SENTINEL,
                        annotation=AnyValue(AnySource.explicit),
                    )
                )
            sig = Signature.make(
                typevartuple_params,
                return_annotation=TypedValue(typevartuple_class),
                callable=typevartuple_class,
                impl=_typevartuple_impl,
                allow_call=False,
                allow_partial_call=True,
            )
            signatures.append(sig)

        try:
            paramspec_class = getattr(mod, "ParamSpec")
        except AttributeError:
            pass
        else:
            ps_params = [
                name_param,
                replace(bound_param, annotation=TypedValue(object)),
                covariant_param,
                contravariant_param,
            ]
            if sys.version_info >= (3, 11) or mod is typing_extensions:
                ps_params.append(infer_variance_param)
            if sys.version_info >= (3, 12) or mod is typing_extensions:
                ps_params.append(replace(default_param, annotation=TypedValue(object)))
            sig = Signature.make(
                ps_params,
                return_annotation=TypedValue(paramspec_class),
                callable=paramspec_class,
                impl=_paramspec_impl,
                allow_call=True,
                allow_partial_call=True,
            )
            signatures.append(sig)

        try:
            tvt_class = getattr(mod, "TypeVarTuple")
        except AttributeError:
            pass
        else:
            tvt_params = [name_param]
            if sys.version_info >= (3, 12) or mod is typing_extensions:
                tvt_params.append(
                    replace(default_param, annotation=AnyValue(AnySource.explicit))
                )
            if sys.version_info >= (3, 15) or mod is typing_extensions:
                tvt_params.append(
                    replace(bound_param, annotation=TypeFormValue(TypedValue(object)))
                )
                tvt_params.append(covariant_param)
                tvt_params.append(contravariant_param)
                tvt_params.append(infer_variance_param)
            sig = Signature.make(
                tvt_params,
                return_annotation=TypedValue(tvt_class),
                callable=tvt_class,
                impl=_typevartuple_impl,
                allow_call=True,
                allow_partial_call=True,
            )
            signatures.append(sig)

        try:
            typeform_func = getattr(mod, "TypeForm")
        except AttributeError:
            pass
        else:
            sig = Signature.make(
                [SigParameter("typ", _POS_ONLY)],
                return_annotation=TypeFormValue(AnyValue(AnySource.explicit)),
                callable=typeform_func,
                impl=_typeform_impl,
            )
            signatures.append(sig)
        try:
            reveal_type_func = getattr(mod, "reveal_type")
        except AttributeError:
            pass
        else:
            sig = Signature.make(
                [
                    SigParameter(
                        "value",
                        _POS_ONLY,
                        annotation=TypeVarValue(TypeVarParam(T, owner=None)),
                    )
                ],
                return_annotation=TypeVarValue(TypeVarParam(T, owner=None)),
                impl=_reveal_type_impl,
                callable=reveal_type_func,
            )
            signatures.append(sig)
        try:
            assert_type_func = getattr(mod, "assert_type")
        except AttributeError:
            pass
        else:
            sig = Signature.make(
                [
                    SigParameter(
                        "val",
                        _POS_ONLY,
                        annotation=TypeVarValue(TypeVarParam(T, owner=None)),
                    ),
                    SigParameter("typ", _POS_ONLY),
                ],
                return_annotation=TypeVarValue(TypeVarParam(T, owner=None)),
                callable=assert_type_func,
                impl=_assert_type_impl,
            )
            signatures.append(sig)
        try:
            typed_dict_func = getattr(mod, "TypedDict")
        except AttributeError:
            pass
        else:
            if sys.version_info >= (3, 15):
                fields_param = SigParameter(
                    "fields", _POS_ONLY, annotation=TypedValue(dict)
                )
            else:
                fields_param = SigParameter(
                    "fields",
                    _POS_ONLY,
                    annotation=AnyValue(AnySource.explicit) | KnownValue(None),
                    default=NO_ARG_SENTINEL,
                )
            typed_dict_parameters = [
                SigParameter("typename", _POS_ONLY, annotation=TypedValue(str)),
                fields_param,
                SigParameter(
                    "total",
                    ParameterKind.KEYWORD_ONLY,
                    annotation=TypedValue(bool),
                    default=KnownValue(True),
                ),
                SigParameter(
                    "closed", ParameterKind.KEYWORD_ONLY, default=NO_ARG_SENTINEL
                ),
                SigParameter(
                    "extra_items", ParameterKind.KEYWORD_ONLY, default=NO_ARG_SENTINEL
                ),
                SigParameter("kwargs", ParameterKind.VAR_KEYWORD),
            ]
            sig = Signature.make(
                typed_dict_parameters,
                return_annotation=AnyValue(AnySource.unannotated),
                callable=typed_dict_func,
                impl=_typeddict_impl,
            )
            signatures.append(sig)
        try:
            namedtuple_func = getattr(mod, "NamedTuple")
        except AttributeError:
            pass
        else:
            fields_type = GenericValue(
                collections.abc.Iterable,
                [
                    SequenceValue(
                        tuple,
                        [
                            (False, TypedValue(str)),
                            (False, AnyValue(AnySource.inference)),
                        ],
                    )
                ],
            )
            namedtuple_params = [
                SigParameter("typename", _POS_ONLY, annotation=TypedValue(str))
            ]
            if sys.version_info >= (3, 15):
                namedtuple_params.append(
                    SigParameter("fields", _POS_ONLY, annotation=fields_type)
                )
            else:
                namedtuple_params += [
                    SigParameter(
                        "fields",
                        _POS_ONLY,
                        annotation=fields_type | KnownValue(None),
                        default=NO_ARG_SENTINEL,
                    ),
                    SigParameter("kwargs", ParameterKind.VAR_KEYWORD),
                ]
            sig = Signature.make(
                namedtuple_params,
                return_annotation=TypedValue(type),
                callable=namedtuple_func,
                impl=_namedtuple_impl,
                allow_call=True,
            )
            signatures.append(sig)
        try:
            dataclass_transform_func = getattr(mod, "dataclass_transform")
        except AttributeError:
            pass
        else:
            sig = Signature.make(
                [
                    SigParameter(
                        "eq_default",
                        ParameterKind.KEYWORD_ONLY,
                        default=KnownValue(True),
                        annotation=TypedValue(bool),
                    ),
                    SigParameter(
                        "order_default",
                        ParameterKind.KEYWORD_ONLY,
                        default=KnownValue(False),
                        annotation=TypedValue(bool),
                    ),
                    SigParameter(
                        "kw_only_default",
                        ParameterKind.KEYWORD_ONLY,
                        default=KnownValue(False),
                        annotation=TypedValue(bool),
                    ),
                    SigParameter(
                        "frozen_default",
                        ParameterKind.KEYWORD_ONLY,
                        default=KnownValue(False),
                        annotation=TypedValue(bool),
                    ),
                    SigParameter(
                        "field_specifiers",
                        ParameterKind.KEYWORD_ONLY,
                        default=KnownValue(()),
                        annotation=GenericValue(tuple, [CallableValue(ANY_SIGNATURE)]),
                    ),
                ],
                return_annotation=TypedValue(_IdentityCallable),
                callable=dataclass_transform_func,
                impl=_dataclass_transform_impl,
            )
            signatures.append(sig)

    for mod, name in [
        (typing_extensions, "Sentinel"),
        (typing_extensions, "sentinel"),
        (builtins, "sentinel"),
    ]:
        try:
            sentinel_cls = getattr(mod, name)
        except AttributeError:
            pass
        else:
            params = [name_param]
            if sys.version_info < (3, 15):
                params.append(
                    SigParameter(
                        "repr",
                        default=KnownValue(None),
                        annotation=TypedValue(str) | KnownValue(None),
                    )
                )
            sig = Signature.make(
                params,
                return_annotation=TypedValue(sentinel_cls),
                callable=sentinel_cls,
                impl=_sentinel_impl,
            )
            signatures.append(sig)
    result: dict[object, Signature | OverloadedSignature] = {}
    for sig in signatures:
        if isinstance(sig, OverloadedSignature):
            callable_obj = sig.signatures[0].callable
            assert all(inner.callable == callable_obj for inner in sig.signatures)
            result[callable_obj] = sig
        else:
            result[sig.callable] = sig
    return result


def _dataclass_replace_impl(ctx: CallContext) -> Value:
    # The stub returns the input type, but a replacement may change any
    # of the field values that were inferred at construction.
    results = []
    for result in flatten_values(ctx.inferred_return_value):
        if isinstance(result, IntersectionValue):
            members = [
                member
                for member in result.vals
                if not (
                    isinstance(member, TypedValue)
                    and isinstance(member.typ, AnonymousProtocol)
                )
            ]
            if members and len(members) != len(result.vals):
                result = intersect_multi(members, ctx.visitor)
        if isinstance(result, TypedValue):
            _check_dataclass_replace(ctx, result)
        results.append(result)
    return unite_values(*results)


def _check_dataclass_replace(ctx: CallContext, instance: TypedValue) -> None:
    tobj = instance.get_type_object(ctx.visitor)
    if not tobj.is_dataclass():
        return

    changes = ctx.vars["changes"]
    pairs = kv_pairs_from_mapping(changes, ctx.visitor)
    if isinstance(pairs, CanAssignError):
        return
    supplied = _get_known_kwargs_entries(changes)
    dynamic = any(pair.is_many for pair in pairs)
    # replace() forwards all init fields to the runtime constructor. Put the
    # old values first so that explicit changes override them, including when
    # the changes come from unpacking a partially known mapping.
    # Check the declared class's constructor even when a subclass is
    # possible. Keep generic arguments without narrowing the return type.
    constructor = instance.with_exact(True).class_object()
    defaults = []
    for record in tobj.get_dataclass_fields():
        name = record.field_name
        match = tobj.get_declared_symbol_with_owner(name, ctx.visitor)
        if match is None or match[1].is_classvar:
            continue
        symbol = match[1]
        if not record.field_info.init:
            if name in supplied:
                ctx.show_error(
                    f"Cannot replace field {name!r} declared with init=False"
                )
                return
            continue
        if name in supplied and supplied[name][0]:
            continue
        if symbol.is_initvar and not record.field_info.has_default:
            if not dynamic:
                ctx.show_error(
                    f"Missing required InitVar {name!r} in dataclasses.replace()"
                )
                return
            continue
        # InitVars are not instance attributes, but a default is available
        # on the class and is forwarded even to a custom initializer.
        receiver = constructor if symbol.is_initvar else instance
        value = ctx.visitor.checker.get_attribute_from_value(receiver, name)
        if value is not UNINITIALIZED_VALUE:
            defaults.append(KVPair(KnownValue(name), value))

    kwargs = DictIncompleteValue(dict, [*defaults, *pairs])
    ctx.visitor.check_call(ctx.node, constructor, [], [(None, Composite(kwargs))])


def _re_impl_with_pattern(ctx: CallContext) -> Value:
    pattern = ctx.vars["pattern"]
    error = check_regex_in_value(pattern)
    if error is not None:
        ctx.show_error(error.message, error_code=ErrorCode.invalid_regex, arg="pattern")
    return ctx.inferred_return_value


_REGEX_CALLABLES = (
    re.compile,
    re.search,
    re.match,
    re.fullmatch,
    re.split,
    re.findall,
    re.finditer,
    re.sub,
    re.subn,
)
DEFAULT_ARGSPECS_WITH_CACHE_CALLABLES = {
    **{callable: _re_impl_with_pattern for callable in _REGEX_CALLABLES},
    replace: _dataclass_replace_impl,
    any: _builtin_any_impl,
    next: _next_impl,
}


def uses_default_argspecs_with_cache(obj: object) -> bool:
    try:
        return obj in DEFAULT_ARGSPECS_WITH_CACHE_CALLABLES
    except Exception:
        return False


def get_default_argspecs_with_cache(
    asc: "pycroscope.arg_spec.ArgSpecCache",
) -> dict[object, ConcreteSignature]:
    sigs = {}
    for func, impl in DEFAULT_ARGSPECS_WITH_CACHE_CALLABLES.items():
        sig = asc.get_argspec(func, impl=impl)
        assert isinstance(
            sig, (Signature, OverloadedSignature)
        ), f"failed to find signature for {func}: {sig}"
        sigs[func] = sig
    return sigs
