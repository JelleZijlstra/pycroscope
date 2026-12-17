"""

Relations between types.

See the typing spec:
https://typing.python.org/en/latest/spec/concepts.html#summary-of-type-relations

"""

import collections.abc
import enum
import itertools
import struct
import sys
from collections.abc import Iterable, Iterator, MutableMapping, Sequence
from dataclasses import dataclass, replace
from types import FunctionType, ModuleType
from typing import Literal, Protocol

from typing_extensions import Sentinel, assert_never

import pycroscope
from pycroscope.find_unused import used
from pycroscope.safe import is_typing_name, safe_equals, safe_isinstance
from pycroscope.typevar import resolve_bounds_map
from pycroscope.value import (
    NO_RETURN_VALUE,
    UNINITIALIZED_VALUE,
    AnnotatedValue,
    AnySource,
    AnyValue,
    BasicType,
    BoundsMap,
    CallableValue,
    CanAssign,
    CanAssignContext,
    CanAssignError,
    ClassKey,
    DictIncompleteValue,
    Extension,
    GenericValue,
    GradualType,
    InferenceVarValue,
    IntersectionValue,
    IterableValue,
    KnownValue,
    LowerBound,
    MultiValuedValue,
    NewTypeValue,
    NotValue,
    OverlappingValue,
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
    SuperValue,
    SyntheticClassObjectValue,
    SyntheticModuleValue,
    SyntheticTypeFormValue,
    T_iter,
    TypeAliasValue,
    TypedDictEntry,
    TypedDictValue,
    TypedValue,
    TypeFormValue,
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
    VariableNameValue,
    Variance,
    default_value_for_type_param,
    flatten_values,
    freshen_typevars_for_inference,
    get_type_params_by_typevar,
    gradualize,
    intersect_bounds_maps,
    iter_type_params_in_value,
    iter_typevar_map_items,
    pack_typevartuple_binding,
    replace_fallback,
    replace_known_sequence_value,
    stringify_object,
    tuple_members_from_value,
    type_param_to_value,
    typevartuple_binding_to_tuple_value,
    typify_literal,
    unify_bounds_maps,
    unite_values,
)


def _ignore_unused_sizeof_pyobject(
    module: ModuleType, attr: str, value: object
) -> bool:
    return module.__name__ == __name__ and attr == "SIZEOF_PYOBJECT"


class Relation(enum.Enum):
    SUBTYPE = 1
    ASSIGNABLE = 2
    CONSISTENT = 3
    EQUIVALENT = 4

    @property
    def description(self) -> str:
        if self is Relation.SUBTYPE:
            return "a subtype of"
        elif self is Relation.ASSIGNABLE:
            return "assignable to"
        elif self is Relation.CONSISTENT:
            return "consistent with"
        elif self is Relation.EQUIVALENT:
            return "equivalent to"
        else:
            assert_never(self)


@dataclass(frozen=True)
class RelationContext:
    relation: Relation
    ctx: CanAssignContext
    inferables: tuple[TypeParam, ...] | None = None
    original_left: GradualType | None = None
    original_right: GradualType | None = None
    relation_goals: tuple[object, ...] = ()
    inference_mode: bool = False

    def should_infer_type_params(self) -> bool:
        return self.inference_mode or self.inferables is not None

    def with_relation(
        self, relation: Literal[Relation.SUBTYPE, Relation.ASSIGNABLE]
    ) -> "RelationContext":
        return replace(self, relation=relation, original_left=None, original_right=None)

    def with_original_right(self, original_right: GradualType) -> "RelationContext":
        return replace(self, original_right=original_right)

    def with_inferables(self, inferables: tuple[TypeParam, ...]) -> "RelationContext":
        return replace(self, inferables=inferables)

    def check_relation(
        self, left: Value, right: Value, relation: Relation
    ) -> CanAssign:
        return has_relation_from_ctx(
            left,
            right,
            replace(self, relation=relation, original_left=None, original_right=None),
        )

    def has_relation(self, left: Value, right: Value) -> CanAssign:
        return _has_relation(
            left, right, replace(self, original_left=None, original_right=None)
        )


_RELATION_CACHE_MAX_SIZE = 200_000
_RELATION_CACHE_EMPTY = object()


_COLLAPSIBLE_ANY_SOURCES = frozenset(
    {AnySource.unannotated, AnySource.from_another, AnySource.inference}
)


def _get_relation_cache(ctx: CanAssignContext) -> MutableMapping[object, object] | None:
    if ctx.has_active_relation_assumptions():
        return None
    return ctx.get_relation_cache()


def _relation_key_piece(value: object) -> tuple[str, object]:
    try:
        hash(value)
    except Exception:
        return ("id", id(value))
    return ("val", value)


def _make_relation_cache_key(
    left: Value,
    right: Value,
    relation: Relation,
    inferables: tuple[TypeParam, ...] | None = None,
    inference_mode: bool = False,
) -> tuple[
    tuple[str, object], tuple[str, object], Relation, tuple[TypeParam, ...] | None, bool
]:
    return (
        _relation_key_piece(left),
        _relation_key_piece(right),
        relation,
        inferables,
        inference_mode,
    )


def _get_cached_relation_result(
    cache: MutableMapping[object, object] | None, key: object
) -> CanAssign | None:
    if cache is None:
        return None
    cached = cache.get(key)
    if cached is None:
        return None
    if cached is _RELATION_CACHE_EMPTY:
        return {}
    if isinstance(cached, CanAssignError):
        return cached
    return None


def _store_cached_relation_result(
    cache: MutableMapping[object, object] | None, key: object, result: CanAssign
) -> None:
    if cache is None:
        return
    if isinstance(result, CanAssignError):
        cached = result
    elif not result:
        cached = _RELATION_CACHE_EMPTY
    else:
        # Bounds maps can contain mutable lists of bounds.
        return
    if len(cache) >= _RELATION_CACHE_MAX_SIZE:
        cache.clear()
    cache[key] = cached


@used
def is_equivalent(left: Value, right: Value, ctx: CanAssignContext) -> bool:
    """Return whether ``left`` and ``right`` are equivalent types."""
    result = has_relation(left, right, Relation.EQUIVALENT, ctx)
    return not isinstance(result, CanAssignError)


@used
def is_equivalent_with_reason(
    left: Value, right: Value, ctx: CanAssignContext
) -> CanAssign:
    """Return whether ``left`` and ``right`` are equivalent types."""
    return has_relation(left, right, Relation.EQUIVALENT, ctx)


@used
def is_consistent(left: Value, right: Value, ctx: CanAssignContext) -> bool:
    """Return whether ``left`` and ``right`` are consistent types."""
    result = has_relation(left, right, Relation.CONSISTENT, ctx)
    return not isinstance(result, CanAssignError)


@used
def is_consistent_with_reason(
    left: Value, right: Value, ctx: CanAssignContext
) -> CanAssign:
    """Return whether ``left`` and ``right`` are consistent types."""
    return has_relation(left, right, Relation.CONSISTENT, ctx)


@used
def is_assignable(left: Value, right: Value, ctx: CanAssignContext) -> bool:
    """Return whether ``right`` is assignable to ``left``."""
    result = has_relation(left, right, Relation.ASSIGNABLE, ctx)
    return not isinstance(result, CanAssignError)


@used
def is_assignable_with_reason(
    left: Value, right: Value, ctx: CanAssignContext
) -> CanAssign:
    """Return whether ``right`` is assignable to ``left``."""
    return has_relation(left, right, Relation.ASSIGNABLE, ctx)


@used
def is_subtype(left: Value, right: Value, ctx: CanAssignContext) -> bool:
    """Return whether ``right`` is a subtype of ``left``."""
    result = has_relation(left, right, Relation.SUBTYPE, ctx)
    return not isinstance(result, CanAssignError)


@used
def is_subtype_with_reason(
    left: Value, right: Value, ctx: CanAssignContext
) -> CanAssign:
    """Return whether ``right`` is a subtype of ``left``."""
    return has_relation(left, right, Relation.SUBTYPE, ctx)


def has_relation(
    left: Value,
    right: Value,
    relation: Relation,
    ctx: CanAssignContext,
    inferables: tuple[TypeParam, ...] | None = None,
) -> CanAssign:
    relation_ctx = RelationContext(relation, ctx, inferables=inferables)
    return has_relation_from_ctx(left, right, relation_ctx)


def has_relation_from_ctx(
    left: Value, right: Value, relation_ctx: RelationContext
) -> CanAssign:
    return _has_relation(left, right, relation_ctx)


def _has_relation(
    left: Value, right: Value, relation_ctx: RelationContext
) -> CanAssign:
    left = gradualize(left)
    right = gradualize(right)
    key = _make_relation_cache_key(
        left,
        right,
        relation_ctx.relation,
        relation_ctx.inferables,
        relation_ctx.inference_mode,
    )
    if key in relation_ctx.relation_goals:
        return {}

    cache = None
    if not relation_ctx.relation_goals:
        cache = _get_relation_cache(relation_ctx.ctx)
    if cache is not None:
        cached = _get_cached_relation_result(cache, key)
        if cached is not None:
            return cached
    relation_ctx = replace(
        relation_ctx, relation_goals=(*relation_ctx.relation_goals, key)
    )

    if relation_ctx.relation in (Relation.EQUIVALENT, Relation.CONSISTENT):
        # EQUIVALENT checks both subtype directions; CONSISTENT checks both assignable directions.
        subrelation = (
            Relation.SUBTYPE
            if relation_ctx.relation is Relation.EQUIVALENT
            else Relation.ASSIGNABLE
        )
        inner_ctx = relation_ctx.with_relation(subrelation)
        result1 = _has_relation(left, right, inner_ctx)
        result2 = _has_relation(right, left, inner_ctx)
        if isinstance(result1, CanAssignError) or isinstance(result2, CanAssignError):
            children = [
                elt for elt in (result1, result2) if isinstance(elt, CanAssignError)
            ]
            result = CanAssignError(
                f"{left} is not {relation_ctx.relation.description} {right}",
                children=children,
            )
        else:
            result = unify_bounds_maps([result1, result2])
    else:
        assert relation_ctx.relation in (Relation.SUBTYPE, Relation.ASSIGNABLE)
        result = _has_relation_impl(left, right, relation_ctx)

    if cache is not None:
        _store_cached_relation_result(cache, key, result)
    if not isinstance(result, CanAssignError):
        for tv in result:
            assert isinstance(
                tv, (TypeVarParam, TypeVarTupleParam, ParamSpecParam)
            ), result
    return result


def _has_relation_impl(
    left: GradualType, right: GradualType, relation_ctx: RelationContext
) -> CanAssign:
    relation = relation_ctx.relation
    ctx = relation_ctx.ctx
    inferables = relation_ctx.inferables
    original_left = relation_ctx.original_left
    original_right = relation_ctx.original_right
    if original_right is None:
        original_right = right
    if original_left is None:
        original_left = left
    relation_ctx = replace(relation_ctx, original_left=None, original_right=None)
    if isinstance(left, KnownValue):
        left = replace_known_sequence_value(left, ctx)
    if isinstance(right, KnownValue):
        right = replace_known_sequence_value(right, ctx)
        if (
            isinstance(left, TypedValue)
            and left.exact
            and isinstance(right, SequenceValue)
            and right.typ is tuple
        ):
            right = SequenceValue(tuple, right.members, exact=True)

    # TypeVarValue
    if inferables is not None:
        if isinstance(left, TypeVarValue):
            if (
                isinstance(right, TypeVarValue)
                and left.typevar_param == right.typevar_param
            ):
                return {}
            if left.typevar_param in inferables:
                return {left.typevar_param: [LowerBound(left.typevar_param, right)]}
            else:
                return CanAssignError(f"Cannot assign {right} to rigid TypeVar {left}")
        if isinstance(right, TypeVarValue):
            if right.typevar_param in inferables:
                return {right.typevar_param: [UpperBound(right.typevar_param, left)]}
            else:
                return _has_relation(
                    left, gradualize(right.get_upper_bound_value()), relation_ctx
                )
    else:
        if (
            isinstance(left, TypeVarValue)
            and not isinstance(left, InferenceVarValue)
            and isinstance(right, TypeVarValue)
            and not isinstance(right, InferenceVarValue)
            and left.typevar_param.typevar is right.typevar_param.typevar
        ):
            return {}
        if isinstance(left, InferenceVarValue):
            bounds = [
                LowerBound(left.typevar_param, right),
                *left.get_inherent_bounds(),
            ]
            return left.make_bounds_map(bounds, right, ctx)
        if isinstance(right, InferenceVarValue):
            bounds = [
                UpperBound(right.typevar_param, left),
                *right.get_inherent_bounds(),
            ]
            return right.make_bounds_map(bounds, left, ctx)
        if isinstance(left, TypeVarValue):
            if left == right or isinstance(right, AnyValue):
                return {}
            if isinstance(right, MultiValuedValue):
                bounds_maps = []
                for val in right.vals:
                    can_assign = _has_relation(left, gradualize(val), relation_ctx)
                    if isinstance(can_assign, CanAssignError):
                        return can_assign
                    bounds_maps.append(can_assign)
                return unify_bounds_maps(bounds_maps)
            if isinstance(right, IntersectionValue):
                simplified_right = intersect_multi(right.vals, ctx)
                if not isinstance(simplified_right, IntersectionValue):
                    return _has_relation(left, simplified_right, relation_ctx)
                bounds_maps = []
                errors = []
                for val in simplified_right.vals:
                    can_assign = _has_relation(left, gradualize(val), relation_ctx)
                    if isinstance(can_assign, CanAssignError):
                        errors.append(can_assign)
                    else:
                        bounds_maps.append(can_assign)
                if not bounds_maps:
                    return CanAssignError(
                        f"{right} is not {relation.description} {left}", children=errors
                    )
                return unify_bounds_maps(bounds_maps)
            return CanAssignError(f"{right} is not {relation.description} {left}")
        if isinstance(right, TypeVarValue):
            if right.typevar_param.is_self and isinstance(left, MultiValuedValue):
                bounds_maps = []
                errors = []
                for val in left.vals:
                    can_assign = _has_relation(gradualize(val), right, relation_ctx)
                    if isinstance(can_assign, CanAssignError):
                        errors.append(can_assign)
                    else:
                        bounds_maps.append(can_assign)
                if not bounds_maps:
                    return CanAssignError(
                        f"{right} is not {relation.description} {left}", children=errors
                    )
                return intersect_bounds_maps(bounds_maps)
            return _has_relation(
                left, gradualize(right.get_upper_bound_value()), relation_ctx
            )

    if isinstance(left, TypeVarTupleValue) and not isinstance(right, MultiValuedValue):
        if isinstance(right, TypeVarTupleValue) and left.typevar is right.typevar:
            return {}
        if isinstance(right, TypeVarTupleBindingValue):
            right_as_tuple = typevartuple_binding_to_tuple_value(right.binding)
        else:
            right_as_tuple = replace_known_sequence_value(right)
        if not (
            isinstance(right_as_tuple, SequenceValue) and right_as_tuple.typ is tuple
        ):
            right_as_tuple = SequenceValue(tuple, [(False, right)])
        bounds = [
            LowerBound(left.typevar_tuple_param, right_as_tuple),
            *left.get_inherent_bounds(),
        ]
        return {left.typevar_tuple_param: bounds}
    if isinstance(right, TypeVarTupleValue) and not isinstance(left, MultiValuedValue):
        if isinstance(left, TypeVarTupleBindingValue):
            left_as_tuple = typevartuple_binding_to_tuple_value(left.binding)
        else:
            left_as_tuple = replace_known_sequence_value(left)
        if not (
            isinstance(left_as_tuple, SequenceValue) and left_as_tuple.typ is tuple
        ):
            left_as_tuple = SequenceValue(tuple, [(False, left)])
        bounds = [
            UpperBound(right.typevar_tuple_param, left_as_tuple),
            *right.get_inherent_bounds(),
        ]
        return {right.typevar_tuple_param: bounds}

    # TypeAliasValue
    if isinstance(left, TypeAliasValue):
        if isinstance(right, TypeAliasValue):
            if ctx.can_aliases_assume_compatibility(left, right):
                return {}
            with ctx.aliases_assume_compatibility(left, right):
                left_inner = gradualize(left.get_value())
                return _has_relation(left_inner, right, relation_ctx)
        left_inner = gradualize(left.get_value())
        return _has_relation(left_inner, right, relation_ctx)
    if isinstance(right, TypeAliasValue):
        right_inner = gradualize(right.get_value())
        return _has_relation(left, right_inner, relation_ctx)

    # Partial values
    if isinstance(left, (PartialValue, PartialCallValue)):
        left_inner = gradualize(left.get_fallback_value())
        return _has_relation(left_inner, right, relation_ctx)
    if isinstance(right, (PartialValue, PartialCallValue)):
        right_inner = gradualize(right.get_fallback_value())
        return _has_relation(left, right_inner, relation_ctx.with_original_right(right))

    # AnnotatedValue
    if isinstance(left, AnnotatedValue):
        left_inner = gradualize(left.value)
        can_assign = _has_relation(left_inner, right, relation_ctx)
        if isinstance(can_assign, CanAssignError):
            return can_assign
        bounds_maps = [can_assign]
        for ext in left.get_metadata_of_type(Extension):
            custom_can_assign = ext.can_assign(right, ctx)
            if isinstance(custom_can_assign, CanAssignError):
                return custom_can_assign
            bounds_maps.append(custom_can_assign)
        return unify_bounds_maps(bounds_maps)
    if isinstance(right, AnnotatedValue):
        right_inner = gradualize(right.value)
        can_assign = _has_relation(
            left, right_inner, relation_ctx.with_original_right(right)
        )
        if isinstance(can_assign, CanAssignError):
            return can_assign
        bounds_maps = [can_assign]
        for ext in right.get_metadata_of_type(Extension):
            custom_can_assign = ext.can_be_assigned(left, ctx)
            if isinstance(custom_can_assign, CanAssignError):
                return custom_can_assign
            bounds_maps.append(custom_can_assign)
        return unify_bounds_maps(bounds_maps)

    if isinstance(left, SyntheticClassObjectValue):
        if isinstance(right, SyntheticClassObjectValue) and left == right:
            return {}
        if isinstance(right, SubclassValue) and isinstance(right.typ, TypedValue):
            if (
                right.typ.typ == left.class_type.typ
                and right.typ.get_type_object(ctx).is_final()
            ):
                return {}
        return CanAssignError(f"{right} is not {relation.description} {left}")
    if isinstance(right, SyntheticClassObjectValue):
        if isinstance(right.class_type, TypedDictValue):
            if isinstance(left, SubclassValue):
                return CanAssignError(f"{right} is not {relation.description} {left}")
            return _has_relation(left, TypedValue(type), relation_ctx)
        if isinstance(left, SubclassValue) and isinstance(right.class_type, TypedValue):
            instance = _specialized_class_type(right.class_type, ctx)
            if isinstance(left.typ, TypedValue) and left.typ.exact:
                instance = instance.with_exact(True)
            return _has_relation(left, SubclassValue(instance), relation_ctx)
        if isinstance(left, CallableValue):
            signature = ctx.signature_from_value(right)
            if signature is None:
                return CanAssignError(f"{right} is not a callable type")
            if isinstance(signature, pycroscope.signature.BoundMethodSignature):
                signature = signature.get_signature(ctx=ctx)
                if signature is None:
                    return CanAssignError(f"{right} is not a callable type")
            return _has_relation(left, CallableValue(signature), relation_ctx)
        elif isinstance(left, TypedValue) and left.get_type_object(
            ctx
        ).is_assignable_to_type(type):
            return {}
        else:
            return _has_relation(left, SubclassValue(right.class_type), relation_ctx)

    # TypeFormValue
    if isinstance(left, TypeFormValue):
        return _can_assign_type_form(left.inner_type, right, ctx)
    if isinstance(right, TypeFormValue):
        right_inner = gradualize(right.get_fallback_value())
        return _has_relation(left, right_inner, relation_ctx.with_original_right(right))

    # SyntheticTypeFormValue
    if isinstance(left, SyntheticTypeFormValue):
        return _has_relation(gradualize(left.get_fallback_value()), right, relation_ctx)
    if isinstance(right, SyntheticTypeFormValue):
        return _has_relation(
            left,
            gradualize(right.get_fallback_value()),
            relation_ctx.with_original_right(right),
        )

    # OverlappingValue
    if isinstance(left, OverlappingValue):
        if relation is Relation.ASSIGNABLE:
            overlap = intersect_values(left.type, original_right, ctx)
            if overlap is not NO_RETURN_VALUE:
                return {}
        return CanAssignError(f"{right} is not {relation.description} {left}")
    if isinstance(right, OverlappingValue):
        right_inner = gradualize(right.get_fallback_value())
        return _has_relation(left, right_inner, relation_ctx.with_original_right(right))

    # NotValue
    if isinstance(left, NotValue):
        normalized_left = _normalize_not_value(left, ctx)
        if normalized_left is not left:
            return _has_relation(normalized_left, original_right, relation_ctx)
        if isinstance(right, NotValue):
            normalized_right = _normalize_not_value(right, ctx)
            if normalized_right is not right:
                return _has_relation(left, normalized_right, relation_ctx)
            # ~R is a subtype of ~L exactly when L is a subtype of R.
            can_assign = _has_relation(
                gradualize(right.value), gradualize(left.value), relation_ctx
            )
            if not isinstance(can_assign, CanAssignError):
                return can_assign
        elif relation is Relation.ASSIGNABLE and isinstance(right, AnyValue):
            return {}
        elif intersect_values(original_right, left.value, ctx) is NO_RETURN_VALUE:
            return {}
        return CanAssignError(f"{right} is not {relation.description} {left}")
    # NewTypeValue
    if isinstance(left, NewTypeValue):
        if isinstance(right, NewTypeValue):
            if left.newtype is right.newtype:
                return {}
            else:
                return CanAssignError(f"{right} is not {relation.description} {left}")
        elif isinstance(right, AnyValue):
            pass
        else:
            return CanAssignError(f"{right} is not {relation.description} {left}")
    if isinstance(right, NewTypeValue):
        right_inner = gradualize(right.value)
        return _has_relation(left, right_inner, relation_ctx.with_original_right(right))

    # IntersectionValue
    if isinstance(left, IntersectionValue):
        # Try to simplify first
        left = intersect_multi(left.vals, ctx)
        if not isinstance(left, IntersectionValue):
            return _has_relation(left, original_right, relation_ctx)
        if isinstance(right, IntersectionValue):
            right = intersect_multi(right.vals, ctx)
        # Must be a subtype of all the members
        bounds_maps = []
        errors = []
        for val in left.vals:
            can_assign = _has_relation(gradualize(val), original_right, relation_ctx)
            if isinstance(can_assign, CanAssignError):
                errors.append(can_assign)
            else:
                bounds_maps.append(can_assign)
        if errors:
            return CanAssignError(
                f"{right} is not {relation.description} {left}", children=errors
            )
        return intersect_bounds_maps(bounds_maps)
    if isinstance(right, IntersectionValue):
        right = intersect_multi(right.vals, ctx)
        if not isinstance(right, IntersectionValue):
            return _has_relation(original_left, right, relation_ctx)
        if isinstance(left, MultiValuedValue):
            # For expected unions, first test each union arm against the whole
            # intersection. Decomposing the right side too early can lose
            # correlations (e.g. Any & Predicate[...] should match a union arm
            # that expects the same intersection).
            bounds_maps = []
            errors = []
            for val in left.vals:
                can_assign = _has_relation(gradualize(val), right, relation_ctx)
                if isinstance(can_assign, CanAssignError):
                    errors.append(can_assign)
                else:
                    bounds_maps.append(can_assign)
            if not bounds_maps:
                return CanAssignError(
                    f"{right} is not {relation.description} {left}", children=errors
                )
            return intersect_bounds_maps(bounds_maps)
        # At least one member must be a subtype
        bounds_maps = []
        errors = []
        for val in right.vals:
            can_assign = _has_relation(original_left, gradualize(val), relation_ctx)
            if isinstance(can_assign, CanAssignError):
                errors.append(can_assign)
            else:
                bounds_maps.append(can_assign)
        if not bounds_maps:
            return CanAssignError(
                f"{right} is not {relation.description} {left}", children=errors
            )
        return unify_bounds_maps(bounds_maps)

    # Never (special case of MultiValuedValue)
    if right is NO_RETURN_VALUE:
        return {}
    if left is NO_RETURN_VALUE:
        return CanAssignError(f"{right} is not {relation.description} {left}")

    # MultiValuedValue
    if isinstance(left, MultiValuedValue):
        if isinstance(right, MultiValuedValue):
            return _has_relation_union(left, right.vals, relation_ctx)
        else:
            # An identical literal contributes an empty bounds map, so the
            # intersection cannot retain any bounds. Avoid comparing and
            # formatting potentially expensive objects for the other arms.
            # Functions can instead be checked as callables below.
            if (
                isinstance(right, KnownValue)
                and right is original_right
                and not isinstance(right.val, FunctionType)
                and any(
                    isinstance(val, KnownValue) and val.val is right.val
                    for val in left.vals
                )
            ):
                return {}
            # right is a subtype if it's a subtype of any of the members
            bounds_maps = []
            errors = []
            for val in left.vals:
                val = gradualize(val)
                can_assign = _has_relation(val, original_right, relation_ctx)
                if isinstance(can_assign, CanAssignError):
                    errors.append(can_assign)
                else:
                    bounds_maps.append(can_assign)
            if not bounds_maps:
                # Try decomposing the right
                decomposed = right.decompose()
                if decomposed is not None:
                    can_assign = _has_relation_union(left, decomposed, relation_ctx)
                    if not isinstance(can_assign, CanAssignError):
                        return can_assign
                    # Fall back to the original error
                return CanAssignError(
                    f"{right} is not {relation.description} {left}", children=errors
                )
            return intersect_bounds_maps(bounds_maps)
    if isinstance(right, MultiValuedValue):
        # right is a subtype if all the members are subtypes of left
        bounds_maps = []
        for val in right.vals:
            val = gradualize(val)
            can_assign = _has_relation(original_left, val, relation_ctx)
            if isinstance(can_assign, CanAssignError):
                # Adding an additional layer here isn't helpful
                return can_assign
            bounds_maps.append(can_assign)
        return unify_bounds_maps(bounds_maps)
    assert not isinstance(right, (TypeVarValue, AnnotatedValue))

    if isinstance(right, NotValue):
        normalized_right = _normalize_not_value(right, ctx)
        if normalized_right is not right:
            return _has_relation(left, normalized_right, relation_ctx)
        if left == TypedValue(object):
            return {}
        if relation is Relation.ASSIGNABLE and isinstance(left, AnyValue):
            return {}
        return CanAssignError(f"{right} is not {relation.description} {left}")

    # AnyValue
    if isinstance(left, AnyValue):
        if (
            isinstance(left, VariableNameValue)
            and isinstance(right, VariableNameValue)
            and left != right
        ):
            return CanAssignError(f"Types {left} and {right} are different")
        if isinstance(right, AnyValue):
            # Any is a subtype etc. of itself
            return {}
        if relation is Relation.SUBTYPE:
            return CanAssignError("No type is a subtype of Any")
        return {}  # everything is assignable to Any
    if isinstance(right, AnyValue):
        if relation is Relation.SUBTYPE:
            if left == TypedValue(object):
                return {}
            return CanAssignError("Any is not a subtype of anything")
        return {}  # Any is assignable to everything
    assert not isinstance(left, NewTypeValue)

    # PredicateValue
    if isinstance(left, PredicateValue):
        result = left.predicate.has_relation(right, relation, ctx)
        if result:
            return {}
        return CanAssignError(f"{right} is not {relation.description} {left}")
    if isinstance(right, PredicateValue):
        if left == TypedValue(object):
            return {}
        return CanAssignError(f"{right} is not {relation.description} {left}")

    # SyntheticModuleValue
    if isinstance(left, SyntheticModuleValue) or isinstance(
        right, SyntheticModuleValue
    ):
        if (
            isinstance(left, SyntheticModuleValue)
            and isinstance(right, SyntheticModuleValue)
            and left.module_path == right.module_path
        ):
            return {}
        return CanAssignError(f"{right} is not {relation.description} {left}")

    # ParamSpecArgs and Kwargs
    if (
        isinstance(left, ParamSpecArgsValue)
        and isinstance(right, ParamSpecArgsValue)
        and left.param_spec is right.param_spec
    ):
        # TODO: This isn't quite right, the "same" ParamSpec may refer to a different scope.
        return {}
    if (
        isinstance(left, ParamSpecKwargsValue)
        and isinstance(right, ParamSpecKwargsValue)
        and left.param_spec is right.param_spec
    ):
        # TODO: This isn't quite right, the "same" ParamSpec may refer to a different scope.
        return {}
    if isinstance(left, (ParamSpecArgsValue, ParamSpecKwargsValue)):
        return CanAssignError(f"{right} is not {relation.description} {left}")
    if isinstance(right, (ParamSpecArgsValue, ParamSpecKwargsValue)):
        return relation_ctx.has_relation(left, right.get_fallback_value())

    # UnboundMethodValue
    if isinstance(left, UnboundMethodValue):
        if isinstance(right, UnboundMethodValue) and left == right:
            return {}
        sig = left.get_signature(ctx)
        if sig is not None:
            return _has_relation(CallableValue(sig), right, relation_ctx)
        return CanAssignError(f"{right} is not {relation.description} {left}")
    if isinstance(right, UnboundMethodValue):
        sig = right.get_signature(ctx)
        if sig is None:
            return CanAssignError(f"{right} is not {relation.description} {left}")
        return _has_relation(left, CallableValue(sig), relation_ctx)

    if left is HashableProtoValue:
        # Protocol doesn't deal well with type.__hash__ at the moment, so to make
        # sure types are recognized as hashable, we use this custom object.
        if isinstance(right, SubclassValue):
            return {}
        elif isinstance(right, TypedValue) and right.typ is type:
            return {}
        elif isinstance(right, TypedValue):
            symbol = ctx.make_type_object(right.typ).get_declared_symbol("__hash__")
            if symbol is not None and symbol.initializer == KnownValue(None):
                return CanAssignError(f"{right} is not hashable")
            if isinstance(right.typ, type):
                try:
                    mro = list(type.mro(right.typ))
                except Exception:
                    mro = []
                for base_cls in mro:
                    try:
                        base_dict = base_cls.__dict__
                    except Exception:
                        continue
                    if "__hash__" not in base_dict:
                        continue
                    if base_dict["__hash__"] is None:
                        return CanAssignError(f"{right} is not hashable")
                    break
        # And that means we also get to use this more direct check for KnownValue
        elif isinstance(right, KnownValue):
            try:
                hash(right.val)
            except Exception as e:
                return CanAssignError(
                    f"{right.val!r} is not hashable", children=[CanAssignError(repr(e))]
                )
            else:
                return {}
        hash_attr = ctx.get_attribute_from_value(right, "__hash__")
        if hash_attr is UNINITIALIZED_VALUE:
            return CanAssignError(f"{right} is not hashable")
        for subval in flatten_values(hash_attr, unwrap_annotated=True):
            if isinstance(subval, KnownValue) and subval.val is None:
                return CanAssignError(f"{right} is not hashable")
        return {}

    # SubclassValue
    if isinstance(left, SubclassValue):
        if isinstance(right, SubclassValue):
            return _has_relation(left.typ, right.typ, relation_ctx)
        elif isinstance(right, KnownValue):
            if not safe_isinstance(right.val, type):
                return CanAssignError(f"{right} is not a type")
            if isinstance(left.typ, InferenceVarValue):
                return {
                    left.typ.typevar_param: [
                        LowerBound(left.typ.typevar_param, TypedValue(right.val))
                    ]
                }
            elif isinstance(left.typ, TypeVarValue):
                return CanAssignError(f"{right} is not {relation.description} {left}")
            elif isinstance(left.typ, TypedValue):
                if left.typ.exact:
                    instance = _specialized_class_type(TypedValue(right.val), ctx)
                    return _has_relation(
                        left.typ, instance.with_exact(True), relation_ctx
                    )
                left_tobj = left.typ.get_type_object(ctx)
                return left_tobj.can_assign(
                    left,
                    TypedValue(right.val),
                    ctx,
                    relation=relation,
                    relation_ctx=relation_ctx,
                )
            else:
                assert_never(left.typ)
        elif isinstance(right, TypedValue):
            # metaclass
            right_tobj = right.get_type_object(ctx)
            if not right_tobj.is_assignable_to_type(type):
                return CanAssignError(f"{right} is not a type")
            if isinstance(left.typ, InferenceVarValue):
                return {
                    left.typ.typevar_param: [LowerBound(left.typ.typevar_param, right)]
                }
            elif isinstance(left.typ, TypeVarValue):
                return CanAssignError(f"{right} is not {relation.description} {left}")
            elif isinstance(left.typ, TypedValue):
                if relation is Relation.ASSIGNABLE and right_tobj.is_metatype_of(
                    left.typ.get_type_object(ctx)
                ):
                    return {}
                return CanAssignError(f"{right} is not {relation.description} {left}")
            else:
                assert_never(left.typ)
        else:
            return CanAssignError(f"{right} is not {relation.description} {left}")
    if isinstance(right, SubclassValue):
        if isinstance(left, KnownValue):
            if (
                isinstance(right.typ, TypedValue)
                and right.typ.typ is left.val
                and right.typ.get_type_object(ctx).is_final()
            ):
                return {}
            return CanAssignError(f"{right} is not {relation.description} {left}")
        elif isinstance(left, TypedValue):
            left_tobj = left.get_type_object(ctx)
            if left_tobj.is_assignable_to_type(type):
                return {}
            if isinstance(right.typ, TypedValue):
                return left_tobj.can_assign(
                    left, right, ctx, relation=relation, relation_ctx=relation_ctx
                )
            elif isinstance(right.typ, InferenceVarValue):
                return {
                    right.typ.typevar_param: [UpperBound(right.typ.typevar_param, left)]
                }
            elif isinstance(right.typ, TypeVarValue):
                rigid_subclass = SubclassValue.make(right.typ.get_upper_bound_value())
                if not isinstance(rigid_subclass, SubclassValue):
                    return CanAssignError(
                        f"{right} is not {relation.description} {left}"
                    )
                return _has_relation(left, rigid_subclass, relation_ctx)
            else:
                assert_never(right.typ)
        else:
            return CanAssignError(f"{right} is not {relation.description} {left}")

    if isinstance(left, TypedValue) and left.exact:
        if isinstance(right, KnownValue):
            if type(right.val) is not left.typ:
                return CanAssignError(f"{right} does not have type {left}")
        elif not (
            isinstance(right, TypedValue)
            and right.typ == left.typ
            and (
                right.exact
                or isinstance(right, DictIncompleteValue)
                or (isinstance(right, SequenceValue) and right.typ is not tuple)
                or right.get_type_object(ctx).is_final()
            )
        ):
            return CanAssignError(f"{right} does not have type {left}")

    # Special case for thrift enums
    if isinstance(left, TypedValue):
        left_tobj = left.get_type_object(ctx)
        if left_tobj.is_thrift_enum() and isinstance(right, (TypedValue, KnownValue)):
            return _has_relation_thrift_enum(left, right, relation_ctx)

    # KnownValue
    if isinstance(left, KnownValue):
        # Make Literal[function] equivalent to a Callable type
        if isinstance(left.val, FunctionType):
            signature = ctx.get_signature(left.val)
            if signature is not None:
                return _has_relation(CallableValue(signature), right, relation_ctx)
        if isinstance(right, KnownValue):
            if left.val is right.val:
                return {}
            if safe_equals(left.val, right.val) and type(left.val) is type(right.val):
                return {}
            return CanAssignError(f"{right} is not {relation.description} {left}")
        if isinstance(right, TypedValue):
            if left.val is None and right.typ is type(None):
                return {}
            return CanAssignError(f"{right} is not {relation.description} {left}")
        return CanAssignError(f"{right} is not {relation.description} {left}")

    if isinstance(left, CallableValue):
        signature = ctx.signature_from_value(right)
        if isinstance(signature, pycroscope.signature.BoundMethodSignature):
            signature = signature.get_signature(ctx=ctx)
        if signature is None:
            return CanAssignError(f"{right} is not a callable type")
        return pycroscope.signature.signatures_have_relation(
            left.signature, signature, relation_ctx
        )

    if isinstance(right, KnownValue):
        right = typify_literal(right, ctx)

    # TypedValue
    if (
        isinstance(left, TypedValue)
        and left.typ is type(None)
        and right == KnownValue(None)
    ):
        return {}
    if isinstance(left, SequenceValue):
        if isinstance(right, SequenceValue):
            return _has_relation_sequence(left, right, relation_ctx)
        if (
            relation is Relation.ASSIGNABLE
            and left.typ is not tuple
            and isinstance(right, GenericValue)
            and right.typ is left.typ
            and len(right.args) == 1
        ):
            # In invariant comparisons we also check the reverse direction, which
            # can ask whether a strong container[T] satisfies a weak container
            # literal type. We only allow that when the weak container could
            # still be empty and every unpacked member type accepts T.
            right_member = right.args[0]
            bounds_maps = []
            for is_many, member in left.members:
                if not is_many:
                    return CanAssignError(
                        f"{right} may be empty and cannot satisfy known-non-empty {left}"
                    )
                can_assign = relation_ctx.has_relation(member, right_member)
                if isinstance(can_assign, CanAssignError):
                    return CanAssignError(
                        f"{right} is not {relation.description} {left}", [can_assign]
                    )
                bounds_maps.append(can_assign)
            if not bounds_maps:
                return {}
            return unify_bounds_maps(bounds_maps)
        if (
            left.typ is tuple
            and isinstance(
                right, (KnownValue, TypedValue, SubclassValue, AnnotatedValue)
            )
            and tuple_members_from_value(right, ctx) is not None
        ):
            return left.get_type_object(ctx).can_assign(
                left, right, ctx, relation=relation, relation_ctx=relation_ctx
            )
        if relation is Relation.SUBTYPE:
            return CanAssignError(f"{right} is not {relation.description} {left}")
        if (
            isinstance(right, TypedValue)
            and left.typ is right.typ
            and (
                type(right) is TypedValue
                or (
                    isinstance(right, GenericValue)
                    and all(
                        is_equivalent(arg, AnyValue(AnySource.inference), ctx)
                        for arg in right.args
                    )
                )
            )
        ):
            return {}
        return CanAssignError(f"{right} is not {relation.description} {left}")

    if isinstance(left, TypedDictValue):
        if isinstance(right, TypedDictValue):
            return _has_relation_typeddict(left, right, relation_ctx)
        if isinstance(right, DictIncompleteValue):
            return _has_relation_typeddict_dict(left, right, relation_ctx)
        return CanAssignError(f"{right} is not {relation.description} {left}")

    if isinstance(left, GenericValue):
        if isinstance(right, TypedDictValue) and left.typ in {
            dict,
            collections.abc.Mapping,
            collections.abc.MutableMapping,
        }:
            return _has_relation_typed_dict_mapping(left, right, relation_ctx)
        if (
            isinstance(right, SequenceValue)
            and left.typ is tuple
            and right.typ is tuple
            and tuple_members_from_value(left, ctx) is not None
        ):
            return left.get_type_object(ctx).can_assign(
                left, right, ctx, relation=relation, relation_ctx=relation_ctx
            )
        if (
            relation is Relation.ASSIGNABLE
            and isinstance(right, DictIncompleteValue)
            and not right.kv_pairs
            and left.typ
            in {dict, collections.abc.Mapping, collections.abc.MutableMapping}
        ):
            # An actually-empty dict literal has no key/value witnesses, so
            # it is assignable regardless of concrete K/V parameters.
            return {}
        if isinstance(right, TypedValue):
            right_tobj = right.get_type_object(ctx)
            generic_args = right_tobj.get_generic_args_for_base(
                left.typ, right.args if isinstance(right, GenericValue) else ()
            )
            if generic_args is not None:
                comparison_left = left
                left_tobj = left.get_type_object(ctx)
                declared_type_params = left_tobj.get_declared_type_params()
                packed_generic_args = _pack_typevartuple_generic_args(
                    declared_type_params, generic_args
                )
                packed_left_args = _pack_typevartuple_generic_args(
                    declared_type_params, left.args
                )
                if (
                    packed_left_args is not None
                    and packed_generic_args is not None
                    and len(packed_left_args) == len(packed_generic_args)
                ):
                    comparison_left = GenericValue(left.typ, packed_left_args)
                    generic_args = packed_generic_args
                if len(comparison_left.args) != len(generic_args):
                    # TODO: GenericValue.args still arrive here in a mix of flattened
                    # and packed variadic forms, so this branch has to repair both sides
                    # before comparison. That works, but it's brittle and hard to reason
                    # about. Once generic-arg normalization has a single post-resolution
                    # invariant, collapse this repack/unpack ladder into one conversion
                    # helper and compare only the canonical form.
                    if len(comparison_left.args) == 1:
                        unpacked_left = _unpack_fixed_tuple_generic_arg(
                            comparison_left.args[0]
                        )
                        if unpacked_left is not None and len(unpacked_left) == len(
                            generic_args
                        ):
                            comparison_left = GenericValue(left.typ, unpacked_left)
                    if len(generic_args) == 1:
                        unpacked_generic_args = _unpack_fixed_tuple_generic_arg(
                            generic_args[0]
                        )
                        if unpacked_generic_args is not None and len(
                            comparison_left.args
                        ) == len(unpacked_generic_args):
                            generic_args = unpacked_generic_args
                    packed_generic_args = _pack_typevartuple_generic_args(
                        declared_type_params, generic_args
                    )
                    packed_left_args = _pack_typevartuple_generic_args(
                        declared_type_params, comparison_left.args
                    )
                    if packed_generic_args is not None and len(
                        comparison_left.args
                    ) == len(packed_generic_args):
                        generic_args = packed_generic_args
                    elif (
                        packed_left_args is not None
                        and packed_generic_args is not None
                        and len(packed_left_args) == len(packed_generic_args)
                    ):
                        comparison_left = GenericValue(left.typ, packed_left_args)
                        generic_args = packed_generic_args
                    elif (
                        any(
                            isinstance(type_param, TypeVarTupleParam)
                            for type_param in declared_type_params
                        )
                        and not any(
                            isinstance(
                                arg, (TypeVarTupleValue, TypeVarTupleBindingValue)
                            )
                            for arg in left.args
                        )
                        and not _contains_error_any_in_sequence(
                            [*left.args, *generic_args]
                        )
                    ):
                        return CanAssignError(
                            f"{right} is not {relation.description} to {left}"
                        )
                if len(comparison_left.args) == len(generic_args):
                    variances = _get_generic_variances(
                        comparison_left.typ, len(comparison_left.args), ctx
                    )
                    strict_invariant = not _allows_forward_only_invariant_rhs(right)
                    bounds_maps = []
                    for i, (my_arg, their_arg, variance) in enumerate(
                        zip(comparison_left.args, generic_args, variances)
                    ):
                        can_assign = _has_relation_for_generic_arg(
                            my_arg,
                            their_arg,
                            variance,
                            relation_ctx,
                            strict_invariant=strict_invariant,
                        )
                        if isinstance(can_assign, CanAssignError):
                            return _maybe_specify_error_for_generic(
                                i,
                                comparison_left,
                                right,
                                can_assign,
                                variance,
                                relation_ctx,
                            )
                        bounds_maps.append(can_assign)
                    if not bounds_maps:
                        return {}
                    return unify_bounds_maps(bounds_maps)

    if isinstance(left, TypedValue):
        left_tobj = left.get_type_object(ctx)
        if isinstance(right, TypedValue):
            if left.literal_only and not right.literal_only:
                return CanAssignError(f"{right} is not a literal")
            right_for_check: TypedValue | KnownValue | SubclassValue | AnnotatedValue
            if isinstance(original_right, AnnotatedValue):
                right_for_check = original_right
            else:
                right_for_check = right
            can_assign = left_tobj.can_assign(
                left, right_for_check, ctx, relation=relation, relation_ctx=relation_ctx
            )
            if isinstance(can_assign, CanAssignError):
                return can_assign
            if isinstance(left, GenericValue) and left_tobj.is_protocol():
                translated = _translate_generic_typevar_bounds(left, can_assign, ctx)
                if translated:
                    return unify_bounds_maps([can_assign, translated])
            return can_assign
        elif isinstance(right, KnownValue):
            if isinstance(original_right, AnnotatedValue):
                right_for_check = original_right
            else:
                right_for_check = right
            can_assign = left_tobj.can_assign(
                left, right_for_check, ctx, relation=relation, relation_ctx=relation_ctx
            )
            if isinstance(can_assign, CanAssignError):
                if left_tobj.is_instance(right.val):
                    return {}
                return can_assign
            if isinstance(left, GenericValue) and left_tobj.is_protocol():
                translated = _translate_generic_typevar_bounds(left, can_assign, ctx)
                if translated:
                    return unify_bounds_maps([can_assign, translated])
            return can_assign
        else:
            return CanAssignError(f"{right} is not {relation.description} {left}")

    return CanAssignError(f"{right} is not {relation.description} {left}")


def _specialized_class_type(
    class_type: TypedValue, ctx: CanAssignContext
) -> TypedValue:
    class_typ = class_type.typ
    tobj = ctx.make_type_object(class_typ)
    declared = tobj.get_declared_type_params()
    if declared:
        substitutions = TypeVarMap()
        specialized_args: list[Value] = []
        for param in declared:
            specialized_arg = default_value_for_type_param(param).substitute_typevars(
                substitutions
            )
            substitutions = substitutions.with_value(param, specialized_arg)
            specialized_args.append(specialized_arg)
        return GenericValue(class_typ, specialized_args)
    return class_type


def _coerce_paramspec_generic_arg_for_relation(arg: Value, *, other: Value) -> Value:
    if isinstance(other, pycroscope.input_sig.InputSigValue) and not isinstance(
        other.input_sig, ParamSpecParam
    ):
        return pycroscope.input_sig.coerce_paramspec_specialization_to_input_sig(arg)
    return arg


def _has_relation_for_generic_arg_pair(
    left: Value,
    right: Value,
    relation_ctx: RelationContext,
    *,
    reverse_paramspec: bool = False,
) -> CanAssign:
    assert not isinstance(left, (TypeVarParam, ParamSpecParam, TypeVarTupleParam))
    assert not isinstance(right, (TypeVarParam, ParamSpecParam, TypeVarTupleParam))
    if isinstance(left, TypeVarTupleBindingValue):
        left = typevartuple_binding_to_tuple_value(left.binding)
    if isinstance(right, TypeVarTupleBindingValue):
        right = typevartuple_binding_to_tuple_value(right.binding)
    left = _coerce_paramspec_generic_arg_for_relation(left, other=right)
    right = _coerce_paramspec_generic_arg_for_relation(right, other=left)
    if isinstance(left, pycroscope.input_sig.InputSigValue) and isinstance(
        right, pycroscope.input_sig.InputSigValue
    ):
        if reverse_paramspec:
            left, right = right, left
        return pycroscope.input_sig.input_sigs_have_relation(
            left.input_sig,
            right.input_sig,
            relation_ctx.relation,
            relation_ctx.ctx,
            (
                relation_ctx.inferables
                if relation_ctx.should_infer_type_params()
                else ()
            ),
        )
    if isinstance(left, pycroscope.input_sig.InputSigValue) or isinstance(
        right, pycroscope.input_sig.InputSigValue
    ):
        return CanAssignError(
            f"{left} is not {relation_ctx.relation.description} {right}"
        )
    return relation_ctx.has_relation(left, right)


def _get_generic_annotation(annotation: Value) -> tuple[GenericValue, bool] | None:
    annotation = replace_fallback(annotation)
    if isinstance(annotation, GenericValue):
        return annotation, False
    if isinstance(annotation, SubclassValue) and isinstance(
        annotation.typ, GenericValue
    ):
        return annotation.typ, True
    return None


def translate_generic_typevar_map(
    annotation: Value, inferred: TypeVarMap, ctx: CanAssignContext
) -> TypeVarMap:
    generic_annotation_info = _get_generic_annotation(annotation)
    if generic_annotation_info is None:
        return TypeVarMap()
    generic_annotation, _ = generic_annotation_info

    translated = TypeVarMap()
    for type_param, arg in zip(
        ctx.get_type_parameters(generic_annotation.typ),
        generic_annotation.args,
        strict=False,
    ):
        if not get_type_params_by_typevar(arg):
            continue
        inferred_value = inferred.get_value(type_param)
        if inferred_value is None:
            continue
        arg_map = get_tv_map(arg, inferred_value, Relation.ASSIGNABLE, ctx)
        if isinstance(arg_map, CanAssignError):
            continue
        translated = translated.merge(arg_map)
    return translated


def infer_positional_generic_typevar_map(
    annotation: Value, receiver: Value, ctx: CanAssignContext
) -> TypeVarMap:
    generic_annotation_info = _get_generic_annotation(annotation)
    if generic_annotation_info is None:
        return TypeVarMap()
    generic_annotation, is_subclass = generic_annotation_info
    declared_type_params = ctx.get_type_parameters(generic_annotation.typ)
    if len(declared_type_params) != len(generic_annotation.args):
        return TypeVarMap()

    positional_template: Value = GenericValue(
        generic_annotation.typ,
        [type_param_to_value(type_param) for type_param in declared_type_params],
    )
    if is_subclass:
        positional_template = SubclassValue.make(positional_template)
    positional_map = get_tv_map(positional_template, receiver, Relation.ASSIGNABLE, ctx)
    if isinstance(positional_map, CanAssignError):
        return TypeVarMap()
    return translate_generic_typevar_map(annotation, positional_map, ctx)


def _translate_generic_typevar_bounds(
    left: GenericValue, bounds_map: BoundsMap, ctx: CanAssignContext
) -> BoundsMap:
    tv_map, errors = resolve_bounds_map(bounds_map, ctx)
    if errors:
        return {}

    translated_tv_map = translate_generic_typevar_map(left, tv_map, ctx)
    if not translated_tv_map:
        return {}
    type_params_by_typevar: dict[TypeParam, TypeParam] = {}
    for arg in left.args:
        for param in iter_type_params_in_value(arg):
            type_params_by_typevar[param] = param
    return {
        typevar: [
            LowerBound(type_params_by_typevar[typevar], value),
            UpperBound(type_params_by_typevar[typevar], value),
        ]
        for typevar, value in iter_typevar_map_items(translated_tv_map)
        if typevar in type_params_by_typevar
    }


def _get_exact_typevar_bindings(left: Value, right: Value) -> TypeVarMap:
    from pycroscope.input_sig import InputSigValue

    if isinstance(left, AnnotatedValue):
        return _get_exact_typevar_bindings(left.value, right)
    if isinstance(right, AnnotatedValue):
        return _get_exact_typevar_bindings(left, right.value)

    if (
        isinstance(left, TypeVarValue)
        and not isinstance(left, InferenceVarValue)
        and isinstance(right, TypeVarValue)
        and right.typevar_param.typevar is left.typevar_param.typevar
    ):
        return TypeVarMap(typevars={left.typevar_param: right})

    if (
        isinstance(left, SubclassValue)
        and isinstance(left.typ, TypeVarValue)
        and not isinstance(left.typ, InferenceVarValue)
        and isinstance(right, SubclassValue)
        and isinstance(right.typ, TypeVarValue)
        # TODO: improve
        and right.typ.typevar_param.typevar is left.typ.typevar_param.typevar
    ):
        return TypeVarMap(typevars={left.typ.typevar_param: right.typ})

    if (
        isinstance(left, InputSigValue)
        and isinstance(left.input_sig, ParamSpecParam)
        and isinstance(right, InputSigValue)
        and isinstance(right.input_sig, ParamSpecParam)
        and right.input_sig.param_spec is left.input_sig.param_spec
    ):
        return TypeVarMap(paramspecs={left.input_sig: right.input_sig})

    return TypeVarMap()


def _has_relation_for_generic_arg(
    left: Value,
    right: Value,
    variance: Variance,
    relation_ctx: RelationContext,
    *,
    strict_invariant: bool = True,
) -> CanAssign:
    relation = relation_ctx.relation
    if variance is Variance.COVARIANT:
        return _has_relation_for_generic_arg_pair(
            left, right, relation_ctx, reverse_paramspec=True
        )
    if variance is Variance.CONTRAVARIANT:
        return _has_relation_for_generic_arg_pair(
            right, left, relation_ctx, reverse_paramspec=True
        )

    forward = _has_relation_for_generic_arg_pair(left, right, relation_ctx)
    if isinstance(forward, CanAssignError):
        return forward
    if relation is Relation.ASSIGNABLE and (
        not strict_invariant or _allows_forward_only_invariant_rhs(right)
    ):
        return forward
    backward = _has_relation_for_generic_arg_pair(right, left, relation_ctx)
    if isinstance(backward, CanAssignError):
        return backward
    return unify_bounds_maps([forward, backward])


def _allows_forward_only_invariant_rhs(value: Value) -> bool:
    if isinstance(value, AnnotatedValue):
        return _allows_forward_only_invariant_rhs(value.value)
    return isinstance(value, GenericValue) and value.weak and value.typ is not tuple


def _get_generic_variances(
    typ: ClassKey, num_args: int, ctx: CanAssignContext
) -> Sequence[Variance]:
    tobj = ctx.make_type_object(typ)
    type_params = tobj.get_declared_type_params()
    if len(type_params) == num_args:
        return [param.variance for param in type_params]
    return (Variance.INVARIANT,) * num_args


def _can_assign_type_form(
    inner_type: Value, value: Value, ctx: CanAssignContext
) -> CanAssign:
    value_as_type = extract_type_form(value, ctx)
    if isinstance(value_as_type, CanAssignError):
        return value_as_type
    can_assign = has_relation(inner_type, value_as_type, Relation.ASSIGNABLE, ctx)
    if isinstance(can_assign, CanAssignError):
        return CanAssignError("Incompatible types in TypeForm", [can_assign])
    return can_assign


def extract_type_form(value: Value, ctx: CanAssignContext) -> Value | CanAssignError:
    """Interpret ``value`` as a ``TypeForm`` payload and return the extracted type.

    The result is always a gradual type suitable for relation checks. This accepts
    explicit ``TypeFormValue`` objects, unions of valid TypeForm-like values, runtime
    type-expression literals (for example ``KnownValue(str)`` or quoted expressions),
    and a small set of type-like wrappers (for example ``SubclassValue``). If the
    input cannot be interpreted as a valid TypeForm expression, return ``CanAssignError``.
    """
    value = gradualize(value)

    if isinstance(value, (TypeFormValue, SyntheticTypeFormValue)):
        return gradualize(value.inner_type)
    elif isinstance(value, AnnotatedValue):
        # Annotated metadata is ignored for implicit TypeForm extraction.
        return extract_type_form(value.value, ctx)
    elif isinstance(value, (PartialValue, PartialCallValue)):
        from pycroscope.annotations import make_type_param_from_value, type_from_value

        if (
            isinstance(value, PartialValue)
            and value.operation is PartialValueOperation.SUBSCRIPT
            and isinstance(value.root, KnownValue)
            and is_typing_name(value.root.val, "Unpack")
        ):
            return CanAssignError(f"{value} is not a TypeForm")
        if isinstance(value, PartialCallValue):
            type_param = make_type_param_from_value(value, visitor=ctx)
            if type_param is not None and type_param.owner is None:
                return CanAssignError(f"{value} is not a TypeForm")

        extracted = type_from_value(value, visitor=ctx, suppress_errors=True)
        if extracted != AnyValue(AnySource.error):
            return extract_type_form(extracted, ctx)
        return CanAssignError(f"{value} is not a TypeForm")
    elif isinstance(value, MultiValuedValue):
        vals: list[Value] = []
        for subval in value.vals:
            subval_as_type = extract_type_form(subval, ctx)
            if isinstance(subval_as_type, CanAssignError):
                return subval_as_type
            vals.append(subval_as_type)
        return gradualize(unite_values(*vals))
    elif isinstance(value, KnownValue):
        from pycroscope.annotations import type_from_runtime, type_from_value

        if isinstance(value.val, str):
            error_node = None
            node_context = getattr(ctx, "node_context", None)
            if node_context is not None and node_context.contexts:
                error_node = node_context.contexts[-1]
            existing_failures = getattr(ctx, "all_failures", None)
            initial_failure_count = (
                len(existing_failures) if isinstance(existing_failures, list) else None
            )
            # Use lexical scope when evaluating quoted type expressions.
            type_form = type_from_value(
                value,
                visitor=ctx,
                node=error_node,
                suppress_errors=True,
                allow_undefined_names=True,
            )
            # TODO: this seems weird
            if (
                type_form == AnyValue(AnySource.error)
                and initial_failure_count is not None
                and isinstance(existing_failures, list)
                and any(
                    failure["code"].name == "undefined_name"
                    for failure in existing_failures[initial_failure_count:]
                )
            ):
                return type_form
        else:
            type_form = type_from_runtime(value.val, visitor=ctx, suppress_errors=True)
        if isinstance(type_form, AnyValue) and type_form.source is AnySource.error:
            return CanAssignError(f"{value} is not a TypeForm")
        extracted = gradualize(type_form)
        if isinstance(extracted, TypeVarValue) and (
            extracted.typevar_param.owner is None or extracted.typevar_param.is_self
        ):
            return CanAssignError(f"{value} is not a TypeForm")
        if isinstance(extracted, TypeVarTupleValue):
            return CanAssignError(f"{value} is not a TypeForm")
        if isinstance(extracted, (ParamSpecArgsValue, ParamSpecKwargsValue)):
            return CanAssignError(f"{value} is not a TypeForm")
        return extracted
    elif isinstance(value, SubclassValue):
        return value.typ
    elif isinstance(value, SyntheticClassObjectValue):
        return value.class_type
    elif isinstance(value, TypedValue) and value.typ is type:
        return AnyValue(AnySource.inference)
    elif isinstance(value, TypedValue):
        return CanAssignError(f"{value} is not a TypeForm")
    elif isinstance(value, AnyValue):
        if value.source is AnySource.error:
            return CanAssignError(f"{value} is not a TypeForm")
        return value
    elif isinstance(value, TypeAliasValue):
        return value
    elif isinstance(value, TypeVarValue):
        if value.typevar_param.owner is None or value.typevar_param.is_self:
            return CanAssignError(f"{value} is not a TypeForm")
        return value
    elif isinstance(
        value,
        (
            NewTypeValue,
            NotValue,
            ParamSpecArgsValue,
            ParamSpecKwargsValue,
            PredicateValue,
            IntersectionValue,
            OverlappingValue,
            SyntheticModuleValue,
            TypeVarTupleBindingValue,
            TypeVarTupleValue,
            UnboundMethodValue,
            SuperValue,
        ),
    ):
        return CanAssignError(f"{value} is not a TypeForm")
    else:
        assert_never(value)


def _has_relation_union(
    left: GradualType, right_vals: Iterable[Value], relation_ctx: RelationContext
) -> CanAssign:
    bounds_maps = []
    for val in right_vals:
        val = gradualize(val)
        can_assign = _has_relation(left, val, relation_ctx)
        if isinstance(can_assign, CanAssignError):
            # Adding an additional layer here isn't helpful
            return can_assign
        bounds_maps.append(can_assign)
    return unify_bounds_maps(bounds_maps)


def _has_relation_thrift_enum(
    left: TypedValue, right: TypedValue | KnownValue, relation_ctx: RelationContext
) -> CanAssign:
    relation = relation_ctx.relation
    ctx = relation_ctx.ctx
    if isinstance(right, KnownValue):
        if not isinstance(right.val, int):
            return CanAssignError(f"{right} is not an int")
        assert hasattr(left.typ, "_VALUES_TO_NAMES"), f"{left} is not a Thrift enum"
        if right.val in left.typ._VALUES_TO_NAMES:
            return {}
        return CanAssignError(f"{right} is not {relation.description} {left}")
    elif isinstance(right, TypedValue):
        tobj = right.get_type_object(ctx)
        if tobj.is_assignable_to_type(int):
            return {}
        return left.get_type_object(ctx).can_assign(
            left, right, ctx, relation=relation, relation_ctx=relation_ctx
        )
    else:
        assert_never(right)


def _maybe_specify_error_for_generic(
    i: int,
    left: GenericValue,
    right: Value,
    error: CanAssignError,
    variance: Variance,
    relation_ctx: RelationContext,
) -> CanAssignError:
    expected = left.get_arg(i)
    if isinstance(right, DictIncompleteValue) and left.typ in {
        dict,
        collections.abc.Mapping,
        collections.abc.MutableMapping,
    }:
        if i == 0:
            for pair in reversed(right.kv_pairs):
                can_assign = relation_ctx.has_relation(expected, pair.key)
                if isinstance(can_assign, CanAssignError):
                    return CanAssignError(
                        f"In key of key-value pair {pair}", [can_assign]
                    )
        elif i == 1:
            for pair in reversed(right.kv_pairs):
                can_assign = relation_ctx.has_relation(expected, pair.value)
                if isinstance(can_assign, CanAssignError):
                    return CanAssignError(
                        f"In value of key-value pair {pair}", [can_assign]
                    )
    elif isinstance(right, SequenceValue) and left.typ in {
        list,
        set,
        tuple,
        collections.abc.Iterable,
        collections.abc.Sequence,
        collections.abc.MutableSequence,
        collections.abc.Container,
        collections.abc.Collection,
    }:
        for i, (_, key) in enumerate(right.members):
            can_assign = relation_ctx.has_relation(expected, key)
            if isinstance(can_assign, CanAssignError):
                return CanAssignError(f"In element {i}", [can_assign])

    return CanAssignError(
        f"In {variance.display_name()} generic parameter {i} to {left}", [error]
    )


def _has_relation_typed_dict_mapping(
    left: GenericValue, right: TypedDictValue, relation_ctx: RelationContext
) -> CanAssign:
    if relation_ctx.relation is Relation.EQUIVALENT:
        return CanAssignError(f"{right} is not equivalent to {left}")

    if left.typ in {dict, collections.abc.MutableMapping}:
        if right.extra_keys is None or right.extra_keys is NO_RETURN_VALUE:
            return CanAssignError(
                f"{right} does not allow mutable extra items required by {left}"
            )
        if right.extra_keys_readonly:
            return CanAssignError(f"Extra items in {right} are read-only")
        for key, entry in right.items.items():
            if entry.required:
                return CanAssignError(
                    f"TypedDict key {key!r} is required and cannot be deleted"
                )
            if entry.readonly:
                return CanAssignError(f"TypedDict key {key!r} is read-only")

    value_types = [entry.typ for entry in right.items.values()]
    if right.extra_keys is None:
        value_types.append(TypedValue(object))
    elif right.extra_keys is not NO_RETURN_VALUE:
        value_types.append(right.extra_keys)
    value_type = unite_values(*value_types)
    mapping_view = GenericValue(left.typ, [TypedValue(str), value_type])
    return _has_relation(left, mapping_view, relation_ctx)


@dataclass(frozen=True)
class _LazySequenceValue(Value):
    seq: SequenceValue
    start_idx: int = 0
    end_idx: int = 0  # i.e., include the entire thing
    prefix: Value | None = None
    suffix: Value | None = None

    def __post_init__(self) -> None:
        assert len(self) >= 0

    def __len__(self) -> int:
        size = len(self.seq.members) - self.start_idx + self.end_idx
        if self.prefix is not None:
            size += 1
        if self.suffix is not None:
            size += 1
        return size

    def __getitem__(self, idx: int) -> tuple[bool, Value]:
        if idx < 0:
            idx += len(self)
        if idx < 0:
            raise IndexError(idx)
        if self.prefix is not None:
            if idx == 0:
                return False, self.prefix
            idx -= 1
        idx += self.start_idx
        inner_len = len(self.seq.members) + self.end_idx
        if idx < inner_len:
            return self.seq.members[idx]
        if idx == inner_len and self.suffix is not None:
            return False, self.suffix
        raise IndexError(idx)

    def add_prefix(self, prefix: Value) -> "_LazySequenceValue":
        if self.prefix is not None:
            raise ValueError("Prefix already set")
        return replace(self, prefix=prefix)

    def add_suffix(self, suffix: Value) -> "_LazySequenceValue":
        if self.suffix is not None:
            raise ValueError("Suffix already set")
        return replace(self, suffix=suffix)

    def slice_left(self) -> "_LazySequenceValue":
        if self.prefix is not None:
            return replace(self, prefix=None)
        return replace(self, start_idx=self.start_idx + 1)

    def slice_right(self) -> "_LazySequenceValue":
        if self.suffix is not None:
            return replace(self, suffix=None)
        return replace(self, end_idx=self.end_idx - 1)

    def get_fallback_value(self) -> SequenceValue:
        members = []
        if self.prefix is not None:
            members.append((False, self.prefix))
        members.extend(self.seq.members[self.start_idx : -self.end_idx])
        if self.suffix is not None:
            members.append((False, self.suffix))
        return SequenceValue(self.seq.typ, list(self))

    def decompose_left(self) -> Iterable["_LazySequenceValue"]:
        if len(self) > 0 and self[0][0]:
            # If the first element is tuple[T, ...], we can decompose it into...
            # ... the case where it is empty
            yield self.slice_left()
            # ... the case where it contains a single element, followed by a new tuple[T, ...]
            yield self.add_prefix(self[0][1])
        else:
            # If the first element is Single, we can't decompose.
            yield self

    def decompose_right(self) -> Iterable["_LazySequenceValue"]:
        if len(self) > 0 and self[-1][0]:
            # If the last element is tuple[T, ...], we can decompose it into...
            # ... the case where it is empty
            yield self.slice_right()
            # ... the case where it contains a single element, followed by a new tuple[T, ...]
            yield self.add_suffix(self[-1][1])
        else:
            # If the last element is Single, we can't decompose.
            yield self

    def __str__(self) -> str:
        return str(self.get_fallback_value())

    def __iter__(self) -> Iterator[tuple[bool, Value]]:
        if self.prefix is not None:
            yield False, self.prefix
        for i in range(self.start_idx, len(self.seq.members) + self.end_idx):
            yield self.seq.members[i]
        if self.suffix is not None:
            yield False, self.suffix


def _has_relation_lazy_sequence(
    a: _LazySequenceValue, b: _LazySequenceValue, relation_ctx: RelationContext
) -> CanAssign:
    relation = relation_ctx.relation
    """Check the relation between two sequences A and B.

    Sequences can contain either single values (Single, represented in examples as "int")
    or an unknown number of values (Many, represented as "*int").

    The algorithm is:

    - If a is empty:
        - If b is empty: success.
        - Else: error.
    - If b is empty:
        - If all elements in a are Many: success.
        - Else: error.
    - If both a and b have a Single element on the left:
        - Check whether they're compatible.
        - If so, continue checking the rest of the sequences.
        - If not: error.
    - If both a and b have a Single element on the right:
        - Check whether they're compatible.
        - If so, continue checking the rest of the sequences.
        - If not: error.
    - If all elements at the left and right ends are Many:
        - Check whether the leftmost elements are compatible.
        - If not, remove the leftmost element from A and continue.
        - If so, we can succeed in three ways:
            - Consume A's leftmost and continue.
              Example: A = (*object, *int), B = (*int,)
            - Consume B's leftmost and continue.
              Example: A = (*object,), B = (*object, *int)
            - Consume both leftmost and continue.
              Example: A = (*object, int, *int), B = (*object, int, *int)
    - In all cases where one of the two has a Many on one end and the other has a
    - Single on the same end, decompose the Many elements *T into two options:
      either they are empty, or they contain (T, *T) (on the left)
      or (*T, T) (on the right). Then compare the resulting unions.
      Examples:
        - (*int) :> (int, *int, int) turns into:
            - () | (int,) | (int, *int) :> (int, *int, int)
            - (int, *int) :> (int, *int, int)
            - (*int) :> (*int, int)
            - Succeeds by the step above.
        - (*int, int) -> (int, *int) turns into:
            - (int,) | (int, *int, int) -> (int,) | (int, *int, int)
            - Succeeds as the unions contain the same elements.
      This last step is incorrect. It fails to recognize this:
      (*int, int, str, int, *int) == (int, *int, str, *int, int)
    """
    len_a = len(a)
    len_b = len(b)

    if relation is Relation.ASSIGNABLE:
        # tuple[*tuple[Any, ...]] is consistently compatible with all tuple shapes.
        if _is_unbounded_any_lazy_sequence(a) or _is_unbounded_any_lazy_sequence(b):
            return {}

    # Is either empty?
    if len_a == 0:
        if len_b == 0:
            return {}
        else:
            return CanAssignError(
                f"Non-empty sequence {b} is not {relation.description} empty sequence {a}"
            )
    if len_b == 0:
        if all(is_many for is_many, _ in a):
            # If all elements are Many, we can still assign empty sequence to it
            return {}
        else:
            return CanAssignError(
                f"Empty sequence {b!r} is not {relation.description} non-empty sequence {a}"
            )

    # Do both have a Single element on the left?
    if a[0][0] is False and b[0][0] is False:
        # If so, check whether they're compatible
        can_assign = _has_relation(
            gradualize(a[0][1]), gradualize(b[0][1]), relation_ctx
        )
        if isinstance(can_assign, CanAssignError):
            if a.start_idx == b.start_idx:
                text = f"position {a.start_idx}"
            else:
                text = f"positions {a.start_idx} and {b.start_idx}"
            return CanAssignError(
                f"Elements at {text} are not compatible", [can_assign]
            )
        remaining = _has_relation_lazy_sequence(
            a.slice_left(), b.slice_left(), relation_ctx
        )
        if isinstance(remaining, CanAssignError):
            return remaining
        return unify_bounds_maps([can_assign, remaining])

    # Do both have a Single element on the right?
    if a[-1][0] is False and b[-1][0] is False:
        # If so, check whether they're compatible
        can_assign = _has_relation(
            gradualize(a[-1][1]), gradualize(b[-1][1]), relation_ctx
        )
        if isinstance(can_assign, CanAssignError):
            a_end = len(a.seq.members) + a.end_idx - 1
            b_end = len(b.seq.members) + b.end_idx - 1
            if a_end == b_end:
                text = f"position {a_end}"
            else:
                text = f"positions {a_end} and {b_end}"
            return CanAssignError(
                f"Elements at {text} are not compatible", [can_assign]
            )
        remaining = _has_relation_lazy_sequence(
            a.slice_right(), b.slice_right(), relation_ctx
        )
        if isinstance(remaining, CanAssignError):
            return remaining
        return unify_bounds_maps([can_assign, remaining])

    # Do both have a Many on the left and also on the right?
    if a[0][0] is True and b[0][0] is True and a[-1][0] is True and b[-1][0] is True:
        can_assign = _has_relation(
            gradualize(a[0][1]), gradualize(b[0][1]), relation_ctx
        )
        if isinstance(can_assign, CanAssignError):
            # If the leftmost Many in a is not compatible, assume it's empty
            # and continue.
            return _has_relation_lazy_sequence(a.slice_left(), b, relation_ctx)
        else:
            # If the leftmost Many is compatible, we can succeed in three ways:
            # 1. Consume A's leftmost and continue. (Example: A = (*object, *int), B = (*object,))
            can_assign1 = _has_relation_lazy_sequence(
                a.slice_left(), b.slice_left(), relation_ctx
            )
            if not isinstance(can_assign1, CanAssignError):
                return can_assign1
            # 2. Consume B's leftmost and continue. (Example: A = (*object,), B = (*object, *int))
            can_assign2 = _has_relation_lazy_sequence(a.slice_left(), b, relation_ctx)
            if not isinstance(can_assign2, CanAssignError):
                return can_assign2
            # 3. Consume both leftmost and continue.
            # (Example: A = (*object, int, *int), B = (*object, int, *int))
            can_assign3 = _has_relation_lazy_sequence(a, b.slice_left(), relation_ctx)
            if not isinstance(can_assign3, CanAssignError):
                return can_assign3
            return CanAssignError(
                f"{b} is not {relation.description} {a}",
                children=[can_assign1, can_assign2, can_assign3],
            )

    # Now there is at least one Many-Single match on either the left or right end.
    # Decompose both sides at once; if we only decompose one at a time, we'll miss
    # some matches.
    if a[0][0] and not b[0][0]:
        a_decomposed = a.decompose_left()
    else:
        a_decomposed = [a]
    if b[0][0] and not a[0][0]:
        b_decomposed = b.decompose_left()
    else:
        b_decomposed = [b]

    if a[-1][0] and not b[-1][0]:
        a_decomposed = [a_dd for a_d in a_decomposed for a_dd in a_d.decompose_right()]
    if b[-1][0] and not a[-1][0]:
        b_decomposed = [b_dd for b_d in b_decomposed for b_dd in b_d.decompose_right()]

    return _has_relation_lazy_seq_multi(a_decomposed, b_decomposed, relation_ctx)


def _is_unbounded_any_lazy_sequence(seq: _LazySequenceValue) -> bool:
    if len(seq) != 1:
        return False
    is_many, member = seq[0]
    return is_many and isinstance(member, AnyValue)


def _has_relation_lazy_seq_multi(
    a_iter: Iterable[_LazySequenceValue],
    b_iter: Iterable[_LazySequenceValue],
    relation_ctx: RelationContext,
) -> CanAssign:
    relation = relation_ctx.relation
    bounds_maps = []
    a_iter = list(a_iter)
    for b in b_iter:
        errors = []
        inner_bounds_maps = []
        for a in a_iter:
            can_assign = _has_relation_lazy_sequence(a, b, relation_ctx)
            if isinstance(can_assign, CanAssignError):
                errors.append(can_assign)
            else:
                inner_bounds_maps.append(can_assign)
        if not inner_bounds_maps:
            return CanAssignError(
                f"{b} is not {relation.description} any of {' | '.join(map(str, a_iter))}",
                children=errors,
            )
        bounds_maps.append(intersect_bounds_maps(inner_bounds_maps))
    return unify_bounds_maps(bounds_maps)


def _has_relation_sequence(
    left: SequenceValue, right: SequenceValue, relation_ctx: RelationContext
) -> CanAssign:
    relation = relation_ctx.relation
    ctx = relation_ctx.ctx
    if left.typ is tuple and right.typ is tuple:
        return compare_tuple_sequences(left, right, relation_ctx)

    # TypeObject.can_assign() does the nominal/container-level compatibility check
    # for all non-tuple sequences. Tuple/tuple comparisons are handled above so
    # their element-by-element checks keep the active recursive relation goals.
    can_assign = left.get_type_object(ctx).can_assign(
        left, right, ctx, relation=relation, relation_ctx=relation_ctx
    )
    if isinstance(can_assign, CanAssignError):
        return CanAssignError(
            f"{stringify_object(right.typ)} is not {relation.description}"
            f" {stringify_object(left.typ)}"
        )

    # Non-tuple sequences still need the concrete SequenceValue relation pass
    # below, because the TypeObject check does not compare their known members.
    return compare_tuple_sequences(left, right, relation_ctx)


def compare_tuple_sequences(
    left: SequenceValue, right: SequenceValue, relation_ctx: RelationContext
) -> CanAssign:
    captured_typevartuple = _try_capture_single_typevartuple_sequence(
        left, right, relation_ctx
    )
    if captured_typevartuple is not None:
        return captured_typevartuple

    return _has_relation_lazy_sequence(
        _LazySequenceValue(left), _LazySequenceValue(right), relation_ctx
    )


def _widen_typevartuple_bound_member(value: Value) -> Value:
    if isinstance(value, KnownValue):
        value = replace_known_sequence_value(value)
    if isinstance(value, SequenceValue):
        if value.typ is tuple:
            return SequenceValue(
                tuple,
                [
                    (is_many, _widen_typevartuple_bound_member(member))
                    for is_many, member in value.members
                ],
            )
        return value
    return widen_inferred_literal_or_exact(value)


def widen_inferred_literal_or_exact(value: Value) -> Value:
    if isinstance(value, KnownValue):
        value = TypedValue(type(value.val))
    elif isinstance(value, TypedValue) and value.exact:
        value = value.with_exact(False)
    else:
        return value
    if value.typ is float:
        return TypedValue(float) | TypedValue(int)
    if value.typ is complex:
        return TypedValue(complex) | TypedValue(float) | TypedValue(int)
    return value


def _capture_typevartuple_bounds_from_side(
    template: SequenceValue,
    actual: SequenceValue,
    relation_ctx: RelationContext,
    *,
    use_upper_bound: bool,
) -> CanAssign | None:
    relation = relation_ctx.relation
    typevartuple_entries = [
        (i, member)
        for i, (is_many, member) in enumerate(template.members)
        if is_many and isinstance(member, TypeVarTupleValue)
    ]
    if len(typevartuple_entries) != 1:
        return None
    if any(
        is_many
        for i, (is_many, _member) in enumerate(template.members)
        if i != typevartuple_entries[0][0]
    ):
        return None
    if any(is_many for is_many, _member in actual.members):
        return None

    marker_index, marker_member = typevartuple_entries[0]
    prefix = marker_index
    suffix = len(template.members) - marker_index - 1
    if len(actual.members) < prefix + suffix:
        return CanAssignError(f"{actual} is not {relation.description} {template}")

    bounds_maps: list[BoundsMap] = []
    for i in range(prefix):
        expected = template.members[i][1]
        got = actual.members[i][1]
        bounds = _has_relation(gradualize(expected), gradualize(got), relation_ctx)
        if isinstance(bounds, CanAssignError):
            return bounds
        bounds_maps.append(bounds)

    for i in range(1, suffix + 1):
        expected = template.members[-i][1]
        got = actual.members[-i][1]
        bounds = _has_relation(gradualize(expected), gradualize(got), relation_ctx)
        if isinstance(bounds, CanAssignError):
            return bounds
        bounds_maps.append(bounds)

    middle_start = prefix
    middle_end = len(actual.members) - suffix
    captured = SequenceValue(
        tuple,
        [
            (False, _widen_typevartuple_bound_member(member))
            for _is_many, member in actual.members[middle_start:middle_end]
        ],
    )
    bound = (
        UpperBound(marker_member.typevar_tuple_param, captured)
        if use_upper_bound
        else LowerBound(marker_member.typevar_tuple_param, captured)
    )
    bounds_maps.append(
        {
            marker_member.typevar_tuple_param: [
                bound,
                *marker_member.get_inherent_bounds(),
            ]
        }
    )
    return unify_bounds_maps(bounds_maps)


def _try_capture_single_typevartuple_sequence(
    left: SequenceValue, right: SequenceValue, relation_ctx: RelationContext
) -> CanAssign | None:
    # tuple[*Ts] compared to a concrete tuple is common in generic call
    # inference. Capture this directly to avoid losing constraints in
    # many-path tuple decomposition.
    left_capture = _capture_typevartuple_bounds_from_side(
        left, right, relation_ctx, use_upper_bound=False
    )
    if left_capture is not None:
        return left_capture
    return _capture_typevartuple_bounds_from_side(
        right, left, relation_ctx, use_upper_bound=True
    )


def _contains_error_any_in_sequence(values: Sequence[Value]) -> bool:
    return any(
        isinstance(subval, AnyValue) and subval.source is AnySource.error
        for value in values
        for subval in value.walk_values()
    )


def _unpack_fixed_tuple_generic_arg(value: Value) -> list[Value] | None:
    if isinstance(value, TypeVarTupleBindingValue):
        if all(not is_many for is_many, _ in value.binding):
            return [member for _, member in value.binding]
        return None
    if isinstance(value, pycroscope.input_sig.InputSigValue):
        return None
    normalized = replace_known_sequence_value(value)
    if isinstance(normalized, SequenceValue) and normalized.typ is tuple:
        members = normalized.get_member_sequence()
        if members is not None:
            return list(members)
    return None


def _pack_typevartuple_generic_args(
    declared_type_params: Sequence[TypeParam], generic_args: Sequence[Value]
) -> list[Value] | None:
    variadic_indexes = [
        i
        for i, type_param in enumerate(declared_type_params)
        if isinstance(type_param, TypeVarTupleParam)
    ]
    if len(variadic_indexes) != 1:
        return None

    variadic_index = variadic_indexes[0]
    if len(generic_args) == len(declared_type_params):
        variadic_arg = generic_args[variadic_index]
        if isinstance(variadic_arg, (TypeVarTupleValue, TypeVarTupleBindingValue)):
            return list(generic_args)

    minimum_args = len(declared_type_params) - 1
    if len(generic_args) < minimum_args:
        return None

    suffix_count = len(declared_type_params) - variadic_index - 1
    variadic_end = len(generic_args) - suffix_count
    packed: list[Value] = []
    for i in range(len(declared_type_params)):
        if i < variadic_index:
            packed.append(generic_args[i])
        elif i == variadic_index:
            packed.append(
                TypeVarTupleBindingValue(
                    pack_typevartuple_binding(generic_args[variadic_index:variadic_end])
                )
            )
        else:
            suffix_index = i - variadic_index - 1
            packed.append(generic_args[variadic_end + suffix_index])
    return packed


def _map_relation(relation: Relation) -> Relation:
    match relation:
        case Relation.SUBTYPE | Relation.EQUIVALENT:
            return Relation.EQUIVALENT
        case Relation.ASSIGNABLE | Relation.CONSISTENT:
            return Relation.CONSISTENT
        case _:
            assert_never(relation)


def _has_relation_typeddict(
    left: TypedDictValue, right: TypedDictValue, relation_ctx: RelationContext
) -> CanAssign:
    relation = relation_ctx.relation
    bounds_maps = []
    for key, entry in left.items.items():
        if key not in right.items:
            if entry.required:
                return CanAssignError(f"Required key {key} is missing in {right}")
            if not entry.readonly:
                # "other" may be a subclass of its TypedDict type that sets a different key
                return CanAssignError(f"Mutable key {key} is missing in {right}")
            extra_keys_type = gradualize(right.extra_keys or TypedValue(object))
            can_assign = _has_relation(
                gradualize(entry.typ), extra_keys_type, relation_ctx
            )
            if isinstance(can_assign, CanAssignError):
                return CanAssignError(
                    f"Type for key {key} is not {relation.description} extra keys type"
                    f" {extra_keys_type}",
                    children=[can_assign],
                )
        else:
            their_entry = right.items[key]
            if entry.required and not their_entry.required:
                return CanAssignError(f"Required key {key} is non-required in {right}")
            if not entry.required and not entry.readonly and their_entry.required:
                # This means we may del the key, but the other TypedDict does not
                # allow it
                return CanAssignError(f"Mutable key {key} is required in {right}")
            if not entry.readonly and their_entry.readonly:
                return CanAssignError(f"Mutable key {key} is readonly in {right}")

            if entry.readonly:
                relation_to_use = relation
            else:
                relation_to_use = _map_relation(relation)

            can_assign = relation_ctx.check_relation(
                entry.typ, their_entry.typ, relation_to_use
            )
            if isinstance(can_assign, CanAssignError):
                return CanAssignError(
                    f"Types for key {key} are incompatible", children=[can_assign]
                )
            bounds_maps.append(can_assign)

    for key, their_entry in right.items.items():
        if key in left.items:
            continue
        if left.extra_keys is NO_RETURN_VALUE:
            return CanAssignError(f"Extra key {key!r} is not allowed in {left}")
        if left.extra_keys is None:
            continue
        if not left.extra_keys_readonly:
            if their_entry.required:
                return CanAssignError(f"Extra key {key!r} is required in {right}")
            if their_entry.readonly:
                return CanAssignError(f"Extra key {key!r} is readonly in {right}")
            relation_to_use = _map_relation(relation)
        else:
            relation_to_use = relation
        can_assign = relation_ctx.check_relation(
            left.extra_keys, their_entry.typ, relation_to_use
        )
        if isinstance(can_assign, CanAssignError):
            return CanAssignError(
                f"Type for key {key!r} is incompatible with extra keys type {left.extra_keys}",
                children=[can_assign],
            )
        bounds_maps.append(can_assign)

    if not left.extra_keys_readonly and right.extra_keys_readonly:
        return CanAssignError(f"Extra keys are readonly in {right}")
    if left.extra_keys is not None:
        if left.extra_keys_readonly:
            relation_to_use = relation
        else:
            relation_to_use = _map_relation(relation)
        their_extra_keys = right.extra_keys or TypedValue(object)
        can_assign = relation_ctx.check_relation(
            left.extra_keys, their_extra_keys, relation_to_use
        )
        if isinstance(can_assign, CanAssignError):
            return CanAssignError(
                "Types for extra keys are incompatible", children=[can_assign]
            )
        bounds_maps.append(can_assign)
    return unify_bounds_maps(bounds_maps)


def _has_relation_typeddict_dict(
    left: TypedDictValue, right: DictIncompleteValue, relation_ctx: RelationContext
) -> CanAssign:
    ctx = relation_ctx.ctx
    bounds_maps = []
    for key, entry in left.items.items():
        their_value = right.get_value(KnownValue(key), ctx)
        if their_value is UNINITIALIZED_VALUE:
            if entry.required:
                return CanAssignError(f"Key {key} is missing in {right}")
            else:
                continue
        can_assign = relation_ctx.has_relation(entry.typ, their_value)
        if isinstance(can_assign, CanAssignError):
            return CanAssignError(
                f"Types for key {key} are incompatible", children=[can_assign]
            )
        bounds_maps.append(can_assign)
    for pair in right.kv_pairs:
        for key_type in flatten_values(pair.key, unwrap_annotated=True):
            if isinstance(key_type, KnownValue):
                if not isinstance(key_type.val, str):
                    return CanAssignError(f"Key {pair.key} is not a string")
                if key_type.val not in left.items:
                    if left.extra_keys is NO_RETURN_VALUE:
                        return CanAssignError(
                            f"Key {key_type.val!r} is not allowed in closed TypedDict {left}"
                        )
                    elif left.extra_keys is not None:
                        can_assign = relation_ctx.has_relation(
                            left.extra_keys, pair.value
                        )
                        if isinstance(can_assign, CanAssignError):
                            return CanAssignError(
                                f"Type for extra key {pair.key} is incompatible",
                                children=[can_assign],
                            )
                        bounds_maps.append(can_assign)
                    else:
                        return CanAssignError(
                            f"Key {key_type.val!r} is not allowed in TypedDict {left}"
                        )
            else:
                can_assign = relation_ctx.has_relation(TypedValue(str), key_type)
                if isinstance(can_assign, CanAssignError):
                    return CanAssignError(
                        f"Type for key {pair.key} is not a string",
                        children=[can_assign],
                    )
                if left.extra_keys is NO_RETURN_VALUE:
                    return CanAssignError(
                        f"Key {pair.key} is not allowed in closed TypedDict {left}"
                    )
                elif left.extra_keys is not None:
                    can_assign = relation_ctx.has_relation(left.extra_keys, pair.value)
                    if isinstance(can_assign, CanAssignError):
                        return CanAssignError(
                            f"Type for extra key {pair.key} is incompatible",
                            children=[can_assign],
                        )
                    bounds_maps.append(can_assign)
                else:
                    return CanAssignError(
                        f"Key {pair.key} must be a string literal in TypedDict {left}"
                    )
    return unify_bounds_maps(bounds_maps)


def get_tv_map(
    left: Value,
    right: Value,
    relation: Relation,
    ctx: CanAssignContext,
    inferables: tuple[TypeParam, ...] | None = None,
) -> TypeVarMap | CanAssignError:
    relation_ctx = RelationContext(relation, ctx, inferables, inference_mode=True)
    return get_tv_map_from_ctx(left, right, relation_ctx)


def get_tv_map_from_ctx(
    left: Value, right: Value, relation_ctx: RelationContext
) -> TypeVarMap | CanAssignError:
    from pycroscope.input_sig import (
        InputSigValue,
        assert_input_sig,
        input_sigs_have_relation,
    )

    original_left = left
    left = freshen_typevars_for_inference(left)
    if isinstance(left, InputSigValue):
        if relation_ctx.relation not in (Relation.ASSIGNABLE, Relation.SUBTYPE):
            return CanAssignError(
                "Cannot infer InputSig type variables for this relation"
            )
        bounds_map = input_sigs_have_relation(
            assert_input_sig(left),
            assert_input_sig(right),
            relation_ctx.relation,
            relation_ctx.ctx,
            relation_ctx.inferables,
        )
    else:
        bounds_map = has_relation_from_ctx(left, right, relation_ctx)
    if isinstance(bounds_map, CanAssignError):
        return bounds_map
    resolved_tv_map, errors = resolve_bounds_map(bounds_map, relation_ctx.ctx)
    if errors:
        return CanAssignError(children=list(errors))
    tv_map = resolved_tv_map

    # TODO: what is this doing
    exact_bindings = _get_exact_typevar_bindings(original_left, right)
    for typevar, value in iter_typevar_map_items(exact_bindings):
        existing = tv_map.get_value(typevar)
        if existing is None or isinstance(existing, AnyValue):
            tv_map = tv_map.with_value(typevar, value)
    return tv_map


def is_iterable(
    value: Value, relation: Relation, ctx: CanAssignContext
) -> CanAssignError | Value:
    """Check whether a value is iterable."""
    tv_map = get_tv_map(IterableValue, value, relation, ctx, inferables=(T_iter,))
    if isinstance(tv_map, CanAssignError):
        return tv_map
    return tv_map.get_typevar(T_iter, AnyValue(AnySource.generic_argument))


class HashableProto(Protocol):
    def __hash__(self) -> int:
        raise NotImplementedError


HashableProtoValue = TypedValue(HashableProto)


def check_hashability(value: Value, ctx: CanAssignContext) -> CanAssignError | None:
    """Check whether a value is hashable.

    Return None if it is hashable, otherwise a CanAssignError.

    """
    can_assign = is_assignable_with_reason(HashableProtoValue, value, ctx)
    if isinstance(can_assign, CanAssignError):
        return can_assign
    return None


def can_assign_and_used_any(
    param_typ: Value, var_value: Value, ctx: CanAssignContext
) -> tuple[CanAssign, bool]:
    subtype_result = is_subtype_with_reason(param_typ, var_value, ctx)
    if not isinstance(subtype_result, CanAssignError):
        return subtype_result, False
    assignability_result = is_assignable_with_reason(param_typ, var_value, ctx)
    if isinstance(assignability_result, CanAssignError):
        return assignability_result, True
    # For overload resolution, Any usage is relevant only when it appears
    # on the argument (right-hand) side. If the parameter type itself
    # contains Any, treat the match as clean.
    used_any = not any(
        isinstance(subval, AnyValue) for subval in param_typ.walk_values()
    )
    return assignability_result, used_any


Irreducible = Sentinel("Irreducible")
TypeOrIrreducible = GradualType | Irreducible


def _intersect_predicate(
    left: PredicateValue, right: SimpleType, ctx: CanAssignContext
) -> TypeOrIrreducible:
    inters = left.predicate.intersect_with(right, ctx)
    if inters is None:
        return Irreducible
    return gradualize(inters)


def intersect_multi(values: Sequence[Value], ctx: CanAssignContext) -> GradualType:
    """Intersect multiple values."""
    if not values:
        return TypedValue(object)

    result = values[0]
    for value in values[1:]:
        result = intersect_values(result, value, ctx)
    return gradualize(result)


def unite_multi(values: Sequence[Value], ctx: CanAssignContext) -> Value:
    """Unite multiple values, removing arms that are implied by other arms."""
    united = unite_values(*values)
    if not isinstance(united, MultiValuedValue):
        return united

    kept = []
    for i, value in enumerate(united.vals):
        should_drop = False
        for j, other in enumerate(united.vals):
            if i == j or not is_subtype(other, value, ctx):
                continue
            if is_subtype(value, other, ctx):
                should_drop = j < i
            else:
                should_drop = True
            if should_drop:
                break
        if should_drop:
            continue
        kept.append(value)
    return unite_values(*kept)


def intersect_values(left: Value, right: Value, ctx: CanAssignContext) -> GradualType:
    value = _intersect_values_inner(left, right, ctx)
    if value is Irreducible:
        assert not isinstance(
            left, (MultiValuedValue, IntersectionValue)
        ), f"{left} & {right}"
        assert not isinstance(
            right, (MultiValuedValue, IntersectionValue)
        ), f"{left} & {right}"
        return IntersectionValue((left, right))
    return value


def _normalize_not_value(value: NotValue, ctx: CanAssignContext) -> GradualType:
    inner = gradualize(value.value)
    if inner is NO_RETURN_VALUE:
        return TypedValue(object)
    if inner == TypedValue(object):
        return NO_RETURN_VALUE
    if isinstance(inner, AnyValue):
        return inner
    if isinstance(inner, NotValue):
        return gradualize(inner.value)
    if isinstance(inner, MultiValuedValue):
        return intersect_multi([NotValue(subval) for subval in inner.vals], ctx)
    if isinstance(inner, IntersectionValue):
        return gradualize(unite_values(*[NotValue(subval) for subval in inner.vals]))
    return value


def subtract_values(left: Value, right: Value, ctx: CanAssignContext) -> GradualType:
    if isinstance(right, NotValue):
        return intersect_values(left, right.value, ctx)
    vals = []
    decomposed = left.decompose()
    if decomposed is None:
        decomposed = (left,)
    for subval in decomposed:
        if isinstance(subval, AnyValue):
            vals.append(subval)
            continue
        # Remove members that are subtypes of `right`.
        if is_subtype(right, subval, ctx):
            continue
        vals.append(subval)
    return gradualize(unite_values(*vals))


def _intersect_values_inner(
    left: Value, right: Value, ctx: CanAssignContext
) -> TypeOrIrreducible:
    left = gradualize(left)
    right = gradualize(right)

    if isinstance(left, OverlappingValue):
        if isinstance(right, OverlappingValue):
            return Irreducible
        if right == TypedValue(object):
            return left
        if is_subtype(left.type, right, ctx):
            return right
        if isinstance(right, (IntersectionValue, MultiValuedValue)):
            return gradualize(_flatten_intersection(left, right, ctx=ctx))
        else:
            return Irreducible
    if isinstance(right, OverlappingValue):
        if left == TypedValue(object):
            return right
        if is_subtype(right.type, left, ctx):
            return left
        if isinstance(left, (IntersectionValue, MultiValuedValue)):
            return gradualize(_flatten_intersection(left, right, ctx=ctx))
        else:
            return Irreducible

    if isinstance(left, NotValue):
        return _intersect_not_value(left, right, ctx)
    if isinstance(right, NotValue):
        return _intersect_not_value(right, left, ctx)

    if (result := _simple_intersection(left, right, ctx)) is not None:
        return result

    if isinstance(left, TypeAliasValue):
        return _intersect_alias(left, right, ctx)
    if isinstance(right, TypeAliasValue):
        return _intersect_alias(right, left, ctx)

    wrapper_types = (
        AnnotatedValue,
        NewTypeValue,
        PartialValue,
        ParamSpecArgsValue,
        ParamSpecKwargsValue,
        PartialCallValue,
        TypeVarValue,
        TypeVarTupleBindingValue,
        TypeVarTupleValue,
        SuperValue,
    )
    if isinstance(left, wrapper_types):
        return _intersect_wrapper(left, right, ctx)
    if isinstance(right, wrapper_types):
        return _intersect_wrapper(right, left, ctx)

    if isinstance(left, SyntheticTypeFormValue):
        if left == right:
            return left
        else:
            return NO_RETURN_VALUE
    if isinstance(right, SyntheticTypeFormValue):
        return NO_RETURN_VALUE

    return _intersect_basic_types(left, right, ctx)


def _intersect_wrapper(
    left: (
        NewTypeValue
        | AnnotatedValue
        | PartialCallValue
        | PartialValue
        | ParamSpecArgsValue
        | ParamSpecKwargsValue
        | TypeVarValue
        | TypeVarTupleBindingValue
        | TypeVarTupleValue
        | SuperValue
    ),
    right: GradualType,
    ctx: CanAssignContext,
) -> TypeOrIrreducible:
    if isinstance(left, TypeVarValue):
        return _intersect_typevar_value(left, right, ctx)
    left_inner = left.get_fallback_value()
    assert left_inner is not None
    result = _intersect_values_inner(left_inner, right, ctx)
    if result is NO_RETURN_VALUE:
        return NO_RETURN_VALUE
    if result is Irreducible:
        return Irreducible
    # Example: NT = NewType("NT", Literal[1, 2, 3])
    # NT & Literal[2, 3, 4] = NT & Literal[2, 3]
    return gradualize(_flatten_intersection(left, result, ctx=ctx))


def _flatten_intersection(*values: Value, ctx: CanAssignContext) -> Value:
    unions = []
    simple = []
    for value in values:
        match value:
            case MultiValuedValue(vals=vals):
                unions.append(vals)
            case IntersectionValue(vals=vals):
                simple.extend(vals)
            case _:
                simple.append(value)
    simple = list(dict.fromkeys(simple))
    if not unions:
        return IntersectionValue(tuple(simple))
    else:
        results = []
        for seq in itertools.product(*unions):
            results.append(intersect_multi([*seq, *simple], ctx))
        return unite_values(*results)


def _intersect_typevar_value(
    left: TypeVarValue, right: GradualType, ctx: CanAssignContext
) -> TypeOrIrreducible:
    left_inner = left.get_fallback_value()
    result = _intersect_values_inner(left_inner, right, ctx)
    if result is NO_RETURN_VALUE:
        return NO_RETURN_VALUE
    if result is Irreducible:
        return Irreducible
    if result == left_inner:
        return left
    if left.typevar_param.constraints and any(
        is_subtype(constraint, result, ctx)
        for constraint in left.typevar_param.constraints
    ):
        return result
    return gradualize(_flatten_intersection(left, result, ctx=ctx))


def _intersect_alias(
    left: TypeAliasValue, right: GradualType, ctx: CanAssignContext
) -> TypeOrIrreducible:
    left_inner = left.get_value()
    if isinstance(right, TypeAliasValue):
        if ctx.can_aliases_assume_compatibility(left, right):
            # Treat it as irreducible
            # TODO: Is this right?
            return Irreducible
        with ctx.aliases_assume_compatibility(left, right):
            right_inner = right.get_value()
            return _intersect_values_inner(left_inner, right_inner, ctx)
    else:
        return _intersect_values_inner(left_inner, right, ctx)


def _intersect_basic_types(
    left: BasicType, right: BasicType, ctx: CanAssignContext
) -> TypeOrIrreducible:
    if isinstance(left, NotValue):
        return _intersect_not_value(left, right, ctx)
    if isinstance(right, NotValue):
        return _intersect_not_value(right, left, ctx)

    if isinstance(left, MultiValuedValue):
        return _intersect_union(left, right, ctx)
    if isinstance(right, MultiValuedValue):
        return _intersect_union(right, left, ctx)

    if isinstance(left, IntersectionValue):
        return _intersect_intersection(left, right, ctx)
    if isinstance(right, IntersectionValue):
        return _intersect_intersection(right, left, ctx)

    return _intersect_simple_types(left, right, ctx)


def _intersect_not_value(
    left: NotValue, right: GradualType, ctx: CanAssignContext
) -> TypeOrIrreducible:
    normalized_left = _normalize_not_value(left, ctx)
    if normalized_left is not left:
        return intersect_values(normalized_left, right, ctx)
    if isinstance(right, AnyValue):
        return right
    if right == TypedValue(object):
        return left
    if isinstance(right, (IntersectionValue, MultiValuedValue)):
        return gradualize(_flatten_intersection(left, right, ctx=ctx))
    if isinstance(right, NotValue):
        normalized_right = _normalize_not_value(right, ctx)
        if normalized_right is not right:
            return intersect_values(left, normalized_right, ctx)
        return Irreducible
    if is_subtype(left.value, right, ctx):
        return NO_RETURN_VALUE
    if intersect_values(left.value, right, ctx) is NO_RETURN_VALUE:
        return right
    return Irreducible


def _simple_intersection(
    left: GradualType, right: GradualType, ctx: CanAssignContext
) -> TypeOrIrreducible | None:
    # Anything & Never = Never
    if left is NO_RETURN_VALUE or right is NO_RETURN_VALUE:
        return NO_RETURN_VALUE

    # Anything & object = Anything
    if left == TypedValue(object):
        return right
    if right == TypedValue(object):
        return left

    # Keep Any & Predicate intersections explicit so runtime operation checks can
    # strip predicate-only refinements and recover the base type.
    if isinstance(left, AnyValue) and isinstance(right, PredicateValue):
        return Irreducible
    if isinstance(right, AnyValue) and isinstance(left, PredicateValue):
        return Irreducible

    # Intersections with internal Any sources collapse to the other side.
    if isinstance(left, AnyValue) and not isinstance(
        right, (MultiValuedValue, IntersectionValue)
    ):
        if left.source in _COLLAPSIBLE_ANY_SOURCES:
            return right
        return Irreducible
    if isinstance(right, AnyValue) and not isinstance(
        left, (MultiValuedValue, IntersectionValue)
    ):
        if right.source in _COLLAPSIBLE_ANY_SOURCES:
            return left
        return Irreducible

    # If one is a subtype of the other, the narrower type prevails
    if is_subtype(left, right, ctx):
        return right
    if is_subtype(right, left, ctx):
        return left
    return None


def _intersect_simple_types(
    left: SimpleType, right: SimpleType, ctx: CanAssignContext
) -> TypeOrIrreducible:
    if isinstance(left, NotValue):
        return _intersect_not_value(left, right, ctx)
    if isinstance(right, NotValue):
        return _intersect_not_value(right, left, ctx)
    if isinstance(left, PredicateValue):
        return _intersect_predicate(left, right, ctx)
    if isinstance(right, PredicateValue):
        return _intersect_predicate(right, left, ctx)
    if isinstance(left, TypeFormValue) or isinstance(right, TypeFormValue):
        # Most TypeForm intersections don't have a useful reduction rule.
        # We keep them as intersections unless a prior generic simplification
        # (for example X & object, X & Never, or obvious subtype relations)
        # already applied in _simple_intersection().
        return Irreducible
    if isinstance(
        left,
        (
            KnownValue,
            SyntheticModuleValue,
            SyntheticClassObjectValue,
            UnboundMethodValue,
        ),
    ):
        return _intersect_singular_type(left, right, ctx)
    if isinstance(
        right,
        (
            KnownValue,
            SyntheticModuleValue,
            SyntheticClassObjectValue,
            UnboundMethodValue,
        ),
    ):
        return _intersect_singular_type(right, left, ctx)
    if isinstance(left, AnyValue) or isinstance(right, AnyValue):
        return Irreducible
    if isinstance(left, SubclassValue):
        if isinstance(right, SubclassValue):
            return _intersect_subclass_values(left, right, ctx)
        else:
            return _intersect_subclass_typed(left, right, ctx)
    if isinstance(right, SubclassValue):
        return _intersect_subclass_typed(right, left, ctx)
    return _intersect_typed(left, right, ctx)


def _intersect_fixed_tuple(
    fixed: Sequence[Value], other: TypedValue, ctx: CanAssignContext, *, exact: bool
) -> TypeOrIrreducible:
    if isinstance(other, SequenceValue):
        required = sum(not is_many for is_many, _ in other.members)
        if required > len(fixed):
            return NO_RETURN_VALUE
        if len(other.members) - required > 1:
            return Irreducible
        elements: list[Value] = []
        for is_many, member in other.members:
            if not is_many:
                elements.append(member)
            elif isinstance(member, TypeVarTupleValue):
                return Irreducible
            else:
                elements.extend([member] * (len(fixed) - required))
        if len(elements) != len(fixed):
            return NO_RETURN_VALUE
    elif isinstance(other, GenericValue):
        elements = [other.get_arg(0)] * len(fixed)
    else:
        return SequenceValue(tuple, [(False, member) for member in fixed], exact=exact)
    members = []
    for member, element in zip(fixed, elements):
        result = intersect_values(member, element, ctx)
        if result is NO_RETURN_VALUE:
            return NO_RETURN_VALUE
        members.append((False, result))
    return SequenceValue(tuple, members, exact=exact)


def _intersect_typed(
    left: TypedValue, right: TypedValue, ctx: CanAssignContext
) -> TypeOrIrreducible:
    if left.typ is tuple and right.typ is tuple:
        if isinstance(left, SequenceValue):
            fixed = left.get_member_sequence()
            if fixed is not None:
                return _intersect_fixed_tuple(
                    fixed, right, ctx, exact=left.exact or right.exact
                )
        if isinstance(right, SequenceValue):
            fixed = right.get_member_sequence()
            if fixed is not None:
                return _intersect_fixed_tuple(
                    fixed, left, ctx, exact=left.exact or right.exact
                )

    if isinstance(left, TypedDictValue) and isinstance(right, TypedDictValue):
        return _intersect_typeddict(left, right, ctx)

    left_tobj = left.get_type_object(ctx)
    right_tobj = right.get_type_object(ctx)
    if left.exact and right.exact and left.typ != right.typ:
        return NO_RETURN_VALUE
    # An identity guard supplies the class while the existing type supplies
    # the generic arguments or tuple shape.
    if left.typ == right.typ:
        for value, other in ((left, right), (right, left)):
            if value.exact and type(value) is TypedValue:
                refined = other.with_exact(True)
                if refined.exact:
                    return refined
    if (left.exact or left_tobj.is_final()) and not left_tobj.is_assignable_to_type(
        right_tobj.typ
    ):
        return _intersect_final(left, right, ctx)
    if (right.exact or right_tobj.is_final()) and not right_tobj.is_assignable_to_type(
        left_tobj.typ
    ):
        return _intersect_final(right, left, ctx)

    # If both types are nominal and are real (non-synthetic) types, we can mirror CPython's logic
    # to check whether a child class can exist at runtime.
    if (
        not left_tobj.is_protocol()
        and not right_tobj.is_protocol()
        and not _can_nominal_types_intersect(left_tobj, right_tobj, ctx)
    ):
        return NO_RETURN_VALUE

    # TODO: Consider more options for reducing the intersection:
    # - Certain cases involving incompatible metaclasses can return to Never
    # - Possibly some cases with attributes of incompatible types (possibly debatable)
    # - Cases involving compatible SequenceValues, DictIncompleteValue, and other concrete
    #   subclasses of TypedValue
    return Irreducible


def _intersect_final(
    final: TypedValue, other: TypedValue, ctx: CanAssignContext
) -> TypeOrIrreducible:
    # A final class cannot acquire new members through subclassing, but a
    # particular instance can have narrower fields than the class guarantees.
    protocol = other.get_type_object(ctx)
    if not protocol.is_protocol():
        return NO_RETURN_VALUE
    concrete = final.get_type_object(ctx)
    if ctx.can_assume_compatibility(protocol, concrete):
        return Irreducible
    with ctx.assume_compatibility(protocol, concrete):
        for name in protocol.get_protocol_members():
            actual = ctx.get_attribute_from_value(final, name)
            if actual is UNINITIALIZED_VALUE:
                return NO_RETURN_VALUE
            expected = ctx.get_attribute_from_value(other, name)
            if (
                expected is not UNINITIALIZED_VALUE
                and intersect_values(actual, expected, ctx) is NO_RETURN_VALUE
            ):
                return NO_RETURN_VALUE
    return Irreducible


def _can_nominal_types_intersect(
    t1: "pycroscope.type_object.TypeObject",
    t2: "pycroscope.type_object.TypeObject",
    ctx: CanAssignContext,
) -> bool:
    sb1 = _solid_base(t1, ctx)
    sb2 = _solid_base(t2, ctx)
    return sb1.is_in_mro(sb2.typ) or sb2.is_in_mro(sb1.typ)


SIZEOF_PYOBJECT = struct.calcsize("P")


def _shape_differs(t1: type[object], t2: type[object]) -> bool:
    """Check whether two types differ in shape.

    Mirrors the shape_differs() function in typeobject.c in CPython."""
    if sys.version_info >= (3, 12):
        return (
            t1.__basicsize__ != t2.__basicsize__ or t1.__itemsize__ != t2.__itemsize__
        )
    else:
        # CPython had more complicated logic before 3.12:
        # https://github.com/python/cpython/blob/f3c6f882cddc8dc30320d2e73edf019e201394fc/Objects/typeobject.c#L2224
        # We attempt to mirror it here well enough to support the most common cases.
        if t1.__itemsize__ or t2.__itemsize__:
            return (
                t1.__basicsize__ != t2.__basicsize__
                or t1.__itemsize__ != t2.__itemsize__
            )
        t_size = t1.__basicsize__
        if (
            # TODO: better understanding of attributes of type objects
            not t2.__weakrefoffset__  # static analysis: ignore[value_always_true]
            and t1.__weakrefoffset__ + SIZEOF_PYOBJECT == t_size
        ):
            t_size -= SIZEOF_PYOBJECT
        if (
            not t2.__dictoffset__  # static analysis: ignore[value_always_true]
            and t1.__dictoffset__ + SIZEOF_PYOBJECT == t_size
        ):
            t_size -= SIZEOF_PYOBJECT
        if (
            not t2.__weakrefoffset__  # static analysis: ignore[value_always_true]
            and t2.__weakrefoffset__ == t_size
        ):
            t_size -= SIZEOF_PYOBJECT
        return t_size != t2.__basicsize__


def _solid_base(
    tobj: "pycroscope.type_object.TypeObject", ctx: CanAssignContext
) -> "pycroscope.type_object.TypeObject":
    """Return the "solid base" of a type, mirroring the logic in CPython's typeobject.c.

    A "solid base" is a base that determines the shape of the type."""
    if tobj.is_disjoint_base() or tobj.typ is object:
        return tobj
    typ = tobj.typ
    if not isinstance(typ, type):
        return tobj.get_disjoint_base() or tobj
    base = typ.__base__
    assert base is not None, f"Type {typ} has no base"
    if _shape_differs(typ, base):
        return tobj
    return _solid_base(ctx.make_type_object(base), ctx)


def _intersect_maybe_mutable(
    left: Value,
    left_readonly: bool,
    right: Value,
    right_readonly: bool,
    ctx: CanAssignContext,
) -> tuple[Value, bool]:
    if left_readonly:
        if right_readonly:
            return intersect_values(left, right, ctx), True
        else:
            if is_assignable(left, right, ctx):
                return intersect_values(left, right, ctx), False
            else:
                return NO_RETURN_VALUE, False
    else:
        if right_readonly:
            if is_assignable(right, left, ctx):
                return intersect_values(left, right, ctx), False
            else:
                return NO_RETURN_VALUE, False
        else:
            if is_consistent(left, right, ctx):
                return intersect_values(left, right, ctx), False
            else:
                return NO_RETURN_VALUE, False


def _intersect_entry_with_extra(
    entry: TypedDictEntry, right: TypedDictValue, ctx: CanAssignContext
) -> TypedDictEntry | None:
    value, readonly = _intersect_maybe_mutable(
        entry.typ,
        entry.readonly,
        right.extra_keys or TypedValue(object),
        right.extra_keys_readonly,
        ctx,
    )
    if entry.required and value is NO_RETURN_VALUE:
        return None
    return TypedDictEntry(typ=value, required=entry.required, readonly=readonly)


def _intersect_typeddict(
    left: TypedDictValue, right: TypedDictValue, ctx: CanAssignContext
) -> TypeOrIrreducible:
    left_extra = left.extra_keys or TypedValue(object)
    right_extra = right.extra_keys or TypedValue(object)
    if left.extra_keys is None and right.extra_keys is None:
        extra_keys = None
        extra_readonly = False
    else:
        extra_keys, extra_readonly = _intersect_maybe_mutable(
            left_extra,
            left.extra_keys_readonly,
            right_extra,
            right.extra_keys_readonly,
            ctx,
        )

    items = {}
    for key, entry in left.items.items():
        if key in right.items:
            their_entry = right.items[key]
            required = entry.required or their_entry.required

            result, readonly = _intersect_maybe_mutable(
                entry.typ, entry.readonly, their_entry.typ, their_entry.readonly, ctx
            )
            if required and result is NO_RETURN_VALUE:
                return NO_RETURN_VALUE
            items[key] = TypedDictEntry(
                typ=result, required=required, readonly=readonly
            )
        else:
            new_entry = _intersect_entry_with_extra(entry, right, ctx)
            if new_entry is None:
                return NO_RETURN_VALUE
            items[key] = new_entry
    for key, entry in right.items.items():
        if key not in items:
            new_entry = _intersect_entry_with_extra(entry, left, ctx)
            if new_entry is None:
                return NO_RETURN_VALUE
            items[key] = new_entry

    return TypedDictValue(
        items=items, extra_keys=extra_keys, extra_keys_readonly=extra_readonly
    )


def _intersect_subclass_typed(
    left: SubclassValue, right: TypedValue, ctx: CanAssignContext
) -> TypeOrIrreducible:
    if is_assignable(right, TypedValue(type), ctx):
        return Irreducible
    else:
        return NO_RETURN_VALUE


def _intersect_subclass_values(
    left: SubclassValue, right: SubclassValue, ctx: CanAssignContext
) -> TypeOrIrreducible:
    result = _intersect_values_inner(left.typ, right.typ, ctx)
    if result is NO_RETURN_VALUE:
        return NO_RETURN_VALUE
    elif result is Irreducible:
        return Irreducible
    elif isinstance(result, (TypedValue, TypeVarValue)):
        return SubclassValue(result)
    elif isinstance(result, IntersectionValue):
        vals = []
        for subval in result.vals:
            if isinstance(subval, (TypedValue, TypeVarValue)):
                vals.append(SubclassValue(subval))
            else:
                return Irreducible
        return IntersectionValue(tuple(vals))
    else:
        return Irreducible


def _intersect_singular_type(
    left: (
        KnownValue
        | SyntheticModuleValue
        | SyntheticClassObjectValue
        | UnboundMethodValue
    ),
    right: GradualType,
    ctx: CanAssignContext,
) -> TypeOrIrreducible:
    if is_assignable(right, left, ctx):
        # Now it is irreducible (e.g. tuple[Any, ...] & Literal[(1, 2)])
        return Irreducible
    else:
        # Otherwise it must be an empty type.
        return NO_RETURN_VALUE


def _intersect_union(
    left: MultiValuedValue, right: GradualType, ctx: CanAssignContext
) -> GradualType:
    vals = [intersect_values(subval, right, ctx) for subval in left.vals]
    return gradualize(unite_values(*vals))


def _intersect_intersection(
    left: IntersectionValue, right: GradualType, ctx: CanAssignContext
) -> GradualType:
    intersections = [
        _intersect_values_inner(subval, right, ctx) for subval in left.vals
    ]
    results = []
    should_add_right = False
    for subval, new_subval in zip(left.vals, intersections):
        if new_subval is NO_RETURN_VALUE:
            return NO_RETURN_VALUE
        if new_subval is Irreducible:
            results.append(subval)
            should_add_right = True
        elif isinstance(new_subval, IntersectionValue):
            for subsubval in new_subval.vals:
                if subsubval is NO_RETURN_VALUE:
                    return NO_RETURN_VALUE
                results.append(gradualize(subsubval))
        else:
            results.append(new_subval)
    if should_add_right:
        results.append(right)
    return gradualize(_flatten_intersection(*results, ctx=ctx))
