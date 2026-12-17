"""Helpers for computing raw ``TypeObject`` ancestry and symbol metadata."""

import inspect
import sys
import types
from collections.abc import Callable, Iterator, Mapping
from dataclasses import MISSING, replace
from enum import Enum
from typing import get_args, get_origin

from typing_extensions import assert_never

if sys.version_info >= (3, 14):
    from annotationlib import Format, get_annotations

from .annotated_types import EnumName
from .annotations import (
    RuntimeAnnotationsContext,
    annotation_expr_from_runtime,
    make_type_param,
    type_from_runtime,
)
from .arg_spec import ArgSpecCache
from .safe import (
    is_direct_namedtuple_class,
    safe_getattr,
    safe_isinstance,
    safe_issubclass,
)
from .signature import CallContext, ParameterKind, Signature, SigParameter
from .type_object import DataclassFieldRecord
from .value import (
    AnnotatedValue,
    AnySource,
    AnyValue,
    CallableValue,
    ClassKey,
    ClassSymbol,
    CustomCheckExtension,
    DataclassFieldInfo,
    FunctionDecorator,
    GenericValue,
    IntersectionValue,
    KnownValue,
    KnownValueWithTypeVars,
    MultiValuedValue,
    NotValue,
    PartialValue,
    PartialValueOperation,
    PredicateValue,
    PropertyInfo,
    Qualifier,
    SequenceValue,
    SimpleType,
    SubclassValue,
    SyntheticClassObjectValue,
    SyntheticModuleValue,
    TypedValue,
    TypeFormValue,
    TypeVarMap,
    UnboundMethodValue,
    Value,
    get_namedtuple_field_annotation,
    match_typevar_arguments,
    replace_fallback,
)


def _enum_name_impl(ctx: CallContext) -> Value:
    self_val = ctx.vars.get("self")
    if self_val is None:
        return ctx.inferred_return_value
    self_val = replace_fallback(self_val)
    match self_val:
        case KnownValue(val) if safe_isinstance(val, Enum):
            return KnownValue(val.name)
        case TypedValue(typ) if (
            ctx.visitor.make_type_object(typ).is_enum()
            and isinstance(typ, type)
            and safe_issubclass(typ, Enum)
        ):
            return AnnotatedValue(
                TypedValue(str), [CustomCheckExtension(EnumName(typ))]
            )
        case _:
            return ctx.inferred_return_value


def _enum_value_impl(ctx: CallContext) -> Value:
    self_val = ctx.vars.get("self")
    if self_val is None:
        return ctx.inferred_return_value
    self_val = replace_fallback(self_val)
    match self_val:
        case KnownValue(val) if safe_isinstance(val, Enum):
            return KnownValue(val.value)
        case TypedValue(typ):
            tobj = ctx.visitor.make_type_object(typ)
            enum_value_type = tobj.get_enum_value_type()
            if enum_value_type is not None:
                return enum_value_type
            return ctx.inferred_return_value
        case _:
            return ctx.inferred_return_value


CUSTOM_SYMBOLS: dict[ClassKey, dict[str, ClassSymbol]] = {
    Callable: {
        "__name__": ClassSymbol(
            annotation=TypedValue(str), qualifiers=frozenset({Qualifier.ReadOnly})
        ),
        "__module__": ClassSymbol(
            annotation=TypedValue(str), qualifiers=frozenset({Qualifier.ReadOnly})
        ),
        "__qualname__": ClassSymbol(
            annotation=TypedValue(str), qualifiers=frozenset({Qualifier.ReadOnly})
        ),
    },
    Enum: {
        "name": ClassSymbol(
            initializer=KnownValue(Enum.__dict__["name"]),
            qualifiers=frozenset({Qualifier.ReadOnly}),
            property_info=PropertyInfo(
                fget=ClassSymbol(
                    initializer=CallableValue(
                        Signature.make(
                            [SigParameter("self", ParameterKind.POSITIONAL_ONLY)],
                            TypedValue(str),
                            impl=_enum_name_impl,
                        )
                    )
                )
            ),
        ),
        "value": ClassSymbol(
            initializer=KnownValue(Enum.__dict__["value"]),
            qualifiers=frozenset({Qualifier.ReadOnly}),
            property_info=PropertyInfo(
                fget=ClassSymbol(
                    initializer=CallableValue(
                        Signature.make(
                            [SigParameter("self", ParameterKind.POSITIONAL_ONLY)],
                            AnyValue(AnySource.explicit),
                            impl=_enum_value_impl,
                        )
                    )
                )
            ),
        ),
        "_value_": ClassSymbol(
            annotation=AnyValue(AnySource.explicit),
            property_info=PropertyInfo(
                fget=ClassSymbol(
                    initializer=CallableValue(
                        Signature.make(
                            [SigParameter("self", ParameterKind.POSITIONAL_ONLY)],
                            AnyValue(AnySource.explicit),
                            impl=_enum_value_impl,
                        )
                    )
                )
            ),
        ),
    },
}


def _is_frozen_dataclass(typ: type) -> bool:
    try:
        params = typ.__dict__.get("__dataclass_params__")
    except Exception:
        return False
    return params is not None and getattr(params, "frozen", False) is True


def get_runtime_dataclass_fields(typ: type) -> tuple[DataclassFieldRecord, ...]:
    dataclass_fields = safe_getattr(typ, "__dataclass_fields__", None)
    if not isinstance(dataclass_fields, Mapping):
        return ()
    records: list[DataclassFieldRecord] = []
    for name, field in dataclass_fields.items():
        if not isinstance(name, str):
            continue
        records.append(
            DataclassFieldRecord(
                field_name=name, field_info=_runtime_dataclass_field_info(field)
            )
        )
    return tuple(records)


def _runtime_dataclass_field_info(field: object) -> DataclassFieldInfo:
    has_default = (
        safe_getattr(field, "default", MISSING) is not MISSING
        or safe_getattr(field, "default_factory", MISSING) is not MISSING
    )
    init = safe_getattr(field, "init", True)
    if not isinstance(init, bool):
        init = True
    kw_only = safe_getattr(field, "kw_only", False)
    if not isinstance(kw_only, bool):
        kw_only = False
    return DataclassFieldInfo(has_default=has_default, init=init, kw_only=kw_only)


def iter_base_type_values(
    value: Value,
    arg_spec_cache: ArgSpecCache,
    owner: ClassKey | None = None,
    seen_known_bases: frozenset[int] = frozenset(),
) -> Iterator[TypedValue | AnyValue]:
    if isinstance(value, PartialValue):
        if value.operation is not PartialValueOperation.SUBSCRIPT:
            return
        root: Value = value.root
        if isinstance(root, SyntheticClassObjectValue):
            root = root.class_type
        elif isinstance(root, KnownValue):
            root = arg_spec_cache._type_from_base(root.val, owner or object)
        root = replace_fallback(root)
        members = tuple(
            (
                arg_spec_cache._type_from_base(member.val, owner or object)
                if arg_spec_cache is not None and isinstance(member, KnownValue)
                else member
            )
            for member in value.members
        )
        if isinstance(root, SequenceValue) and root.typ is tuple:
            yield SequenceValue(tuple, [(False, member) for member in members])
            return
        if isinstance(root, (TypedValue, GenericValue)) and root.typ is tuple:
            if len(members) == 2 and members[1] == KnownValue(Ellipsis):
                yield GenericValue(tuple, [members[0]])
            else:
                yield SequenceValue(tuple, [(False, member) for member in members])
            return
        if isinstance(root, (TypedValue, GenericValue)):
            yield GenericValue(root.typ, members)
        return
    value = replace_fallback(value)
    if isinstance(value, MultiValuedValue):
        for subval in value.vals:
            yield from iter_base_type_values(
                subval, arg_spec_cache, owner=owner, seen_known_bases=seen_known_bases
            )
        return
    if isinstance(value, IntersectionValue):
        for subval in value.vals:
            yield from iter_base_type_values(
                subval, arg_spec_cache, owner=owner, seen_known_bases=seen_known_bases
            )
        return
    yield from iter_base_type_values_from_simple(
        value, arg_spec_cache, owner, seen_known_bases
    )


def iter_base_type_values_from_simple(
    value: SimpleType,
    arg_spec_cache: ArgSpecCache,
    owner: ClassKey | None,
    seen_known_bases: frozenset[int],
) -> Iterator[TypedValue | AnyValue]:
    if isinstance(value, KnownValue):
        base_id = id(value.val)
        if base_id in seen_known_bases:
            return
        yield from iter_base_type_values(
            arg_spec_cache._type_from_base(value.val, owner or object),
            arg_spec_cache,
            owner=owner,
            seen_known_bases=seen_known_bases | {base_id},
        )
    elif isinstance(value, SyntheticClassObjectValue):
        yield from iter_base_type_values(
            value.class_type,
            arg_spec_cache,
            owner=owner,
            seen_known_bases=seen_known_bases,
        )
    elif isinstance(value, SequenceValue) and value.typ is tuple:
        yield value
    elif isinstance(value, GenericValue) and value.typ is tuple:
        yield SequenceValue(tuple, [(True, value.args[0])])
    elif isinstance(value, (TypedValue, AnyValue)):
        yield value
    elif isinstance(value, SubclassValue):
        if isinstance(value.typ, TypedValue):
            yield value.typ
    elif isinstance(
        value,
        (
            SyntheticModuleValue,
            UnboundMethodValue,
            TypeFormValue,
            PredicateValue,
            NotValue,
        ),
    ):
        pass
    else:
        assert_never(value)


def add_runtime_declared_symbols(
    typ: type, symbols: dict[str, ClassSymbol], arg_spec_cache: ArgSpecCache
) -> None:
    class_dict = safe_getattr(typ, "__dict__", None)
    namedtuple_fields = frozenset(_runtime_namedtuple_field_names(typ))
    runtime_dataclass_fields = {
        record.field_name: record.field_info
        for record in get_runtime_dataclass_fields(typ)
    }
    for name in namedtuple_fields:
        raw_value = (
            _runtime_member_value(class_dict[name], typ)
            if isinstance(class_dict, Mapping) and name in class_dict
            else None
        )
        property_value = raw_value if isinstance(raw_value, KnownValue) else None
        annotation = _value_from_runtime_annotation(
            get_namedtuple_field_annotation(typ, name), typ
        )
        symbols[name] = ClassSymbol(
            annotation=annotation,
            qualifiers=frozenset({Qualifier.ReadOnly}),
            is_instance_only=True,
            property_info=(
                _runtime_property_info(property_value.val, typ, arg_spec_cache)
                if property_value is not None
                and isinstance(property_value.val, property)
                else None
            ),
            initializer=raw_value,
        )
    try:
        if sys.version_info >= (3, 14):
            annotations = get_annotations(typ, format=Format.FORWARDREF)
        else:
            annotations = inspect.get_annotations(typ)  # pragma: no cover
    except Exception:
        annotations = safe_getattr(typ, "__annotations__", None)
    if isinstance(annotations, Mapping):
        for name, annotation in annotations.items():
            if not isinstance(name, str):
                continue
            if name in namedtuple_fields:
                continue
            has_class_binding = isinstance(class_dict, Mapping) and name in class_dict
            symbol = _symbol_from_runtime_annotation(annotation, typ, has_class_binding)
            is_instance_only = (
                not symbol.is_classvar
                and not symbol.is_initvar
                and not has_class_binding
            )
            symbols[name] = replace(
                symbol,
                is_instance_only=is_instance_only,
                dataclass_field=runtime_dataclass_fields.get(name),
            )
    if isinstance(class_dict, Mapping):
        for name, raw_value in class_dict.items():
            if not isinstance(name, str):
                continue
            if name in namedtuple_fields:
                continue
            existing = symbols.get(name)
            symbols[name] = _symbol_from_runtime_member(
                raw_value, typ, arg_spec_cache, existing=existing
            )

    try:
        if hasattr(typ, "__attrs_attrs__"):
            for attr_attr in typ.__attrs_attrs__:
                if attr_attr.type is not None:
                    anno = type_from_runtime(
                        attr_attr.type,
                        ctx=RuntimeAnnotationsContext(owner=typ, self_key=typ),
                    )
                else:
                    anno = AnyValue(AnySource.unannotated)
                existing = symbols.get(attr_attr.name)
                if existing is not None:
                    symbols[attr_attr.name] = replace(existing, annotation=anno)
                else:
                    symbols[attr_attr.name] = ClassSymbol(annotation=anno)
    except Exception:
        # Guard against silly objects throwing exceptions on hasattr()
        # or similar shenanigans.
        pass

    if typ in CUSTOM_SYMBOLS:
        symbols.update(CUSTOM_SYMBOLS[typ])


def _symbol_from_runtime_member(
    raw_value: object,
    owner: type,
    arg_spec_cache: ArgSpecCache,
    existing: ClassSymbol | None = None,
) -> ClassSymbol:
    function_decorators = set()
    wrapped_method_kind = _get_runtime_wrapped_method_kind(raw_value, owner)
    maybe_func = raw_value
    if isinstance(raw_value, staticmethod):
        function_decorators.add(FunctionDecorator.staticmethod)
        maybe_func = raw_value.__func__
    if isinstance(raw_value, classmethod):
        function_decorators.add(FunctionDecorator.classmethod)
        maybe_func = raw_value.__func__
    if wrapped_method_kind == "staticmethod":
        function_decorators.add(FunctionDecorator.staticmethod)
        maybe_func = safe_getattr(raw_value, "fn", raw_value)
    elif wrapped_method_kind == "classmethod":
        function_decorators.add(FunctionDecorator.classmethod)
        maybe_func = safe_getattr(raw_value, "fn", raw_value)
    elif wrapped_method_kind == "instance":
        maybe_func = safe_getattr(raw_value, "fn", raw_value)
    if safe_getattr(maybe_func, "__final__", False):
        function_decorators.add(FunctionDecorator.final)
    if safe_getattr(maybe_func, "__isabstractmethod__", False):
        function_decorators.add(FunctionDecorator.abstractmethod)
    if safe_getattr(maybe_func, "__override__", False):
        function_decorators.add(FunctionDecorator.override)
    qualifiers = set(existing.qualifiers if existing is not None else ())
    if _is_runtime_member_final(raw_value):
        qualifiers.add(Qualifier.Final)
    return ClassSymbol(
        annotation=existing.annotation if existing is not None else None,
        qualifiers=frozenset(qualifiers),
        is_instance_only=(existing.is_instance_only if existing is not None else False),
        is_method=(
            _is_runtime_method_member(raw_value) or wrapped_method_kind is not None
        )
        and (existing is None or existing.annotation is None),
        deprecation_message=_runtime_deprecation_message(raw_value),
        function_decorators=frozenset(function_decorators),
        property_info=_runtime_property_info(raw_value, owner, arg_spec_cache),
        initializer=_runtime_member_value(raw_value, owner),
        dataclass_field=existing.dataclass_field if existing is not None else None,
    )


def _runtime_member_value(raw_value: object, owner: type) -> Value:
    value = KnownValue(raw_value)
    orig_class = safe_getattr(raw_value, "__orig_class__", None)
    origin = get_origin(orig_class)
    args = get_args(orig_class)
    if not isinstance(origin, type) or not args:
        return value
    runtime_params = safe_getattr(origin, "__parameters__", ())
    if not isinstance(runtime_params, tuple) or not runtime_params:
        return value

    ctx = RuntimeAnnotationsContext(
        owner=owner, self_key=owner, new_type_param_owner=owner
    )
    with ctx.suppress_errors():
        type_params = tuple(make_type_param(param, ctx) for param in runtime_params)
        type_arguments = tuple(type_from_runtime(arg, ctx=ctx) for arg in args)
    matched = match_typevar_arguments(type_params, type_arguments)
    if matched is None:
        return value

    typevars = TypeVarMap()
    params_by_typevar = {type_param: type_param for type_param in type_params}
    for runtime_typevar, arg_value in matched:
        typevars = typevars.with_value(params_by_typevar[runtime_typevar], arg_value)
    return KnownValueWithTypeVars(raw_value, typevars)


def _is_runtime_method_member(raw_value: object) -> bool:
    if inspect.isfunction(raw_value) or safe_isinstance(
        raw_value, (staticmethod, classmethod)
    ):
        return True
    has_objclass = safe_getattr(raw_value, "__objclass__", None) is not None
    if inspect.ismethoddescriptor(raw_value) and (
        has_objclass or safe_getattr(raw_value, "func_code", None) is not None
    ):
        return True
    return False


def _get_runtime_wrapped_method_kind(raw_value: object, owner: type) -> str | None:
    if (
        safe_getattr(raw_value, "binder_cls", None) is None
        or safe_getattr(raw_value, "fn", None) is None
    ):
        return None
    descriptor_get = safe_getattr(raw_value, "__get__", None)
    if descriptor_get is None:
        return None
    try:
        class_access = descriptor_get(None, owner)
    except Exception:
        return None
    decorator = safe_getattr(class_access, "decorator", None)
    if decorator is not None and safe_getattr(class_access, "instance", None) is owner:
        return "classmethod"
    if decorator is not None and safe_getattr(class_access, "instance", None) is None:
        return "instance"
    if class_access is raw_value:
        return "staticmethod"
    return None


def _is_runtime_member_final(raw_value: object) -> bool:
    if safe_getattr(raw_value, "__final__", False):
        return True
    if isinstance(raw_value, property):
        return any(
            safe_getattr(accessor, "__final__", False)
            for accessor in (raw_value.fget, raw_value.fset, raw_value.fdel)
            if accessor is not None
        )
    if isinstance(raw_value, (classmethod, staticmethod)):
        return safe_getattr(
            safe_getattr(raw_value, "__func__", None), "__final__", False
        )
    return False


UNKNOWN_SYMBOL = ClassSymbol(initializer=AnyValue(AnySource.unannotated))


def _runtime_property_info(
    raw_value: object, owner: type, arg_spec_cache: ArgSpecCache
) -> PropertyInfo | None:
    if isinstance(raw_value, types.GetSetDescriptorType):
        return PropertyInfo(
            fget=UNKNOWN_SYMBOL,
            fset=UNKNOWN_SYMBOL,
            fdel=UNKNOWN_SYMBOL,
            is_getset_descriptor=True,
        )
    if not isinstance(raw_value, property):
        return None
    return PropertyInfo(
        fget=_runtime_property_accessor_symbol(
            raw_value, raw_value.fget, owner, arg_spec_cache
        ),
        fset=_runtime_property_accessor_symbol(
            raw_value, raw_value.fset, owner, arg_spec_cache
        ),
        fdel=_runtime_property_accessor_symbol(
            raw_value, raw_value.fdel, owner, arg_spec_cache
        ),
    )


def _runtime_property_accessor_symbol(
    prop: property,
    accessor: Callable[..., object] | None,
    owner: type,
    arg_spec_cache: ArgSpecCache,
) -> ClassSymbol | None:
    if accessor is None:
        return None
    symbol = _symbol_from_runtime_member(accessor, owner, arg_spec_cache)
    overload_signature = arg_spec_cache.get_property_accessor_overload_signature(
        prop, accessor
    )
    if overload_signature is None:
        return symbol
    return replace(symbol, initializer=CallableValue(overload_signature))


def _runtime_deprecation_message(raw_value: object) -> str | None:
    if isinstance(raw_value, property):
        return None
    if isinstance(raw_value, (classmethod, staticmethod)):
        return _accessor_deprecation_message(raw_value.__func__)
    return _accessor_deprecation_message(raw_value)


def _accessor_deprecation_message(accessor: object) -> str | None:
    deprecated = safe_getattr(accessor, "__deprecated__", None)
    return deprecated if isinstance(deprecated, str) else None


_CLASS_SYMBOL_ALLOWED_QUALIFIERS = frozenset(
    {Qualifier.ClassVar, Qualifier.Final, Qualifier.ReadOnly, Qualifier.InitVar}
)


def _symbol_from_runtime_annotation(
    annotation: object, owner: type, has_class_binding: bool
) -> ClassSymbol:
    ctx = RuntimeAnnotationsContext(owner=owner, self_key=owner)
    with ctx.suppress_errors():
        expr = annotation_expr_from_runtime(annotation, ctx=ctx)
        typ, qualifiers = expr.maybe_unqualify(_CLASS_SYMBOL_ALLOWED_QUALIFIERS)
        if typ is None and not has_class_binding:
            typ = AnyValue(AnySource.unannotated)
    if _is_frozen_dataclass(owner):
        qualifiers.add(Qualifier.ReadOnly)
    return ClassSymbol(annotation=typ, qualifiers=frozenset(qualifiers))


def _value_from_runtime_annotation(annotation: object, owner: type) -> Value | None:
    ctx = RuntimeAnnotationsContext(owner=owner, self_key=owner)
    with ctx.suppress_errors():
        expr = annotation_expr_from_runtime(annotation, ctx=ctx)
        typ, _ = expr.maybe_unqualify(set())
    return typ


def _runtime_namedtuple_field_names(typ: type) -> tuple[str, ...]:
    if not is_direct_namedtuple_class(typ):
        return ()
    fields_obj = safe_getattr(typ, "_fields", None)
    if not isinstance(fields_obj, tuple):
        annos = safe_getattr(typ, "__annotations__", None)
        if isinstance(annos, Mapping):
            return tuple(name for name in annos if isinstance(name, str))
        return ()
    return tuple(name for name in fields_obj if isinstance(name, str))
