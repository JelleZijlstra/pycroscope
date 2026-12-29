"""

Implementation of extended argument specifications used by test_scope.

"""

import ast
import collections
import contextlib
import inspect
import sys
import textwrap
import typing
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, replace
from re import Pattern
from types import CodeType, FunctionType, MethodType, ModuleType
from typing import Any, Generic, TypeVar
from unittest import mock

import typing_extensions
from typing_extensions import NoDefault, is_typeddict

if sys.version_info >= (3, 14):
    from annotationlib import Format

import pycroscope

from . import implementation
from .analysis_lib import is_positional_only_arg_name, override
from .annotations import (
    Context,
    RuntimeEvaluator,
    add_runtime_type_param_scope,
    annotation_expr_from_runtime,
    make_type_param,
    type_from_runtime,
)
from .extensions import CustomCheck, TypeGuard, get_type_evaluations
from .extensions import get_overloads as pycroscope_get_overloads
from .find_unused import used
from .functions import translate_vararg_type
from .input_sig import InputSigValue, coerce_paramspec_specialization_to_input_sig
from .maybe_asynq import asynq, qcore
from .options import Options, PyObjectSequenceOption
from .safe import (
    get_fully_qualified_name,
    hasattr_static,
    is_async_fn,
    is_bound_classmethod,
    is_namedtuple_class,
    is_newtype,
    is_typing_name,
    safe_getattr,
    safe_hasattr,
    safe_isinstance,
    safe_issubclass,
    should_disable_runtime_call_for_namedtuple_class,
)
from .signature import (
    ANY_SIGNATURE,
    ELLIPSIS_PARAM,
    CallContext,
    ConcreteSignature,
    Impl,
    MaybeSignature,
    OverloadedSignature,
    ParameterKind,
    Signature,
    SigParameter,
    make_bound_method,
)
from .stacked_scopes import Composite, uniq_chain
from .type_params import ActiveTypeParams
from .typeshed import TypeshedFinder
from .value import (
    UNINITIALIZED_VALUE,
    AnySource,
    AnyValue,
    CanAssignContext,
    CanAssignError,
    ClassKey,
    ClassOwner,
    Extension,
    FunctionOwner,
    GenericBases,
    GenericValue,
    KnownValue,
    KVPair,
    NewTypeValue,
    ParamSpecArgsValue,
    ParamSpecKwargsValue,
    ParamSpecParam,
    Predicate,
    SequenceValue,
    SubclassValue,
    TypedDictEntry,
    TypedDictValue,
    TypedValue,
    TypeParam,
    TypeVarMap,
    TypeVarParam,
    TypeVarTupleBindingValue,
    TypeVarTupleParam,
    TypeVarTupleValue,
    TypeVarValue,
    UnboundMethodValue,
    Value,
    class_owner_from_key,
    get_namedtuple_field_annotation,
    get_self_param,
    is_async_iterable,
    is_iterable,
    iter_type_params_in_value,
    make_coro_type,
    pack_typevartuple_binding,
    split_variadic_type_arguments,
    type_param_to_value,
    with_type_param_owner,
)

_GET_OVERLOADS = []


try:
    from typing_extensions import get_overloads
except ImportError:
    pass
else:
    _GET_OVERLOADS.append(get_overloads)
if sys.version_info >= (3, 11):
    # TODO: support version checks
    # static analysis: ignore[undefined_attribute]
    _GET_OVERLOADS.append(typing.get_overloads)


def _substitute_generic_base_args(
    type_params: Sequence[TypeParam],
    substitutions: TypeVarMap,
    transform: Callable[[Value], Value],
) -> TypeVarMap:
    specialized = TypeVarMap()
    for type_param in type_params:
        value = substitutions.get_value(type_param)
        if value is None:
            continue
        specialized = specialized.with_value(type_param, transform(value))
    return specialized


def _specialization_argument_matches_type_param(
    type_param: TypeParam, argument: Value
) -> bool:
    if not isinstance(type_param, ParamSpecParam):
        return True
    if argument == KnownValue(Ellipsis):
        return True
    normalized = coerce_paramspec_specialization_to_input_sig(argument)
    return isinstance(normalized, (InputSigValue, AnyValue))


# types.MethodWrapperType in 3.7+
MethodWrapperType = type(object().__str__)

_SELF_PARAM = inspect.Parameter("__self", inspect.Parameter.POSITIONAL_ONLY)
_NO_DEFAULT = object()


def _is_plain_object_constructor(obj: type) -> bool:
    return (
        safe_getattr(obj, "__init__", None) is object.__init__
        and safe_getattr(obj, "__new__", None) is object.__new__
    )


def _unwrap_overload_callable(func: Callable[..., Any]) -> Callable[..., Any]:
    """Follow __wrapped__ links for overload signature inference."""
    unwrapped = func
    seen: set[int] = {id(unwrapped)}
    while True:
        wrapped = safe_getattr(unwrapped, "__wrapped__", None)
        if not isinstance(wrapped, FunctionType) or id(wrapped) in seen:
            return unwrapped
        seen.add(id(wrapped))
        unwrapped = wrapped


def _get_overload_callable_code(obj: object) -> CodeType | None:
    obj = safe_getattr(obj, "__func__", obj)
    if not isinstance(obj, FunctionType):
        return None
    unwrapped = _unwrap_overload_callable(obj)
    if not isinstance(unwrapped, FunctionType):
        return None
    return unwrapped.__code__


def _filter_overloads_for_callable(
    obj: object,
    overloads: Sequence[Callable[..., Any]],
    *,
    earlier_implementations: Sequence[Callable[..., Any]] = (),
) -> list[Callable[..., Any]]:
    """Return overload declarations between the surrounding implementations.

    Runtime overload registries are keyed by module and qualified name, so distinct
    implementations with the same qualified name may share an entry. The concrete
    implementation is the upper boundary. Callers that know about earlier related
    implementations, such as accessors on the same property, may also provide the
    lower boundaries needed to split the registry into separate overload blocks.

    If source locations are unavailable or incomparable, retain the registry's
    answer because filtering it reliably is impossible.
    """
    implementation_code = _get_overload_callable_code(obj)
    if implementation_code is None:
        return list(overloads)
    if any(
        _get_overload_callable_code(overload) is implementation_code
        for overload in overloads
    ):
        # Overload-only protocols leave one of their declarations as the runtime
        # member. There is no concrete implementation to use as a boundary.
        return list(overloads)
    earlier_implementation_lines = []
    for earlier_implementation in earlier_implementations:
        earlier_code = _get_overload_callable_code(earlier_implementation)
        if earlier_code is None:
            continue
        if (
            earlier_code.co_filename == implementation_code.co_filename
            and earlier_code.co_firstlineno < implementation_code.co_firstlineno
        ):
            earlier_implementation_lines.append(earlier_code.co_firstlineno)
    lower_bound = max(earlier_implementation_lines, default=-1)

    result = []
    for overload in overloads:
        overload_code = _get_overload_callable_code(overload)
        if overload_code is None:
            return list(overloads)
        if overload_code.co_filename != implementation_code.co_filename:
            return list(overloads)
        if (
            lower_bound
            < overload_code.co_firstlineno
            < implementation_code.co_firstlineno
        ):
            result.append(overload)
    return result


@used  # exposed as an API
@contextlib.contextmanager
def with_implementation(fn: object, implementation_fn: Impl) -> Generator[None]:
    """Temporarily sets the implementation of fn to be implementation_fn.

    This is useful for invoking test_scope to aggregate all calls to a particular function. For
    example, the following can be used to find the names of all scribe categories we log to:

        categories = set()
        def _scribe_log_impl(variables, visitor, node):
            if isinstance(variables['category'], pycroscope.value.KnownValue):
                categories.add(variables['category'].val)

        with pycroscope.arg_spec.with_implementation(qclient.scribe.log, _scribe_log_impl):
            test_scope.test_all()

        print(categories)

    """
    if fn in ArgSpecCache.DEFAULT_ARGSPECS:
        with override(ArgSpecCache.DEFAULT_ARGSPECS[fn], "impl", implementation_fn):
            yield
    else:
        checker = pycroscope.checker.Checker()
        argspec = checker.arg_spec_cache.get_argspec(fn, impl=implementation_fn)
        if argspec is None:
            # builtin or something, just use a generic argspec
            argspec = Signature.make(
                [
                    SigParameter("args", ParameterKind.VAR_POSITIONAL),
                    SigParameter("kwargs", ParameterKind.VAR_KEYWORD),
                ],
                callable=fn,
                impl=implementation_fn,
            )
        known_argspecs: dict[object, MaybeSignature] = {}
        known_argspecs.update(ArgSpecCache.DEFAULT_ARGSPECS)
        known_argspecs[fn] = argspec
        with override(ArgSpecCache, "DEFAULT_ARGSPECS", known_argspecs):
            yield


def is_dot_asynq_function(obj: Any) -> bool:
    """Recognize the task and native coroutine entry points of an asynq function."""
    if asynq is None:
        return False
    try:
        self_obj = obj.__self__
    except Exception:
        # The attribute doesn't exist, or
        # the object has a buggy __getattr__ that threw an error. Just ignore it.
        return False
    if is_bound_classmethod(obj):
        return False
    if obj is self_obj:
        return False
    return is_async_fn(self_obj) and safe_getattr(obj, "__name__", None) in (
        "async",
        "asynq",
        "asyncio",
    )


def is_asynq_asyncio_method(value: UnboundMethodValue) -> bool:
    return value.secondary_attr_name == "asyncio" and is_dot_asynq_function(
        value.get_method()
    )


@dataclass(kw_only=True)
class AnnotationsContext(Context):
    globals: Mapping[str, object] | None = None

    def get_name(self, node: ast.Name) -> Value:
        if self.globals is not None:
            return self.get_name_from_globals(
                node.id,
                self.globals,
                localns=(
                    vars(self.self_key) if isinstance(self.self_key, type) else None
                ),
            )
        return self.handle_undefined_name(node.id)


def _get_callable_owner(callable_obj: object | None) -> type | None:
    if isinstance(callable_obj, MethodType):
        self_obj = callable_obj.__self__
        if isinstance(self_obj, type):
            return self_obj
        return type(self_obj)
    if not isinstance(callable_obj, FunctionType):
        return None
    module = inspect.getmodule(callable_obj)
    qualname_parts = callable_obj.__qualname__.split(".")
    if len(qualname_parts) < 2:
        return None
    if module is None:
        globals_dict = safe_getattr(callable_obj, "__globals__", None)
        if not isinstance(globals_dict, Mapping):
            return None
        owner: object = globals_dict
    else:
        owner = module
    for part in qualname_parts[:-1]:
        if part == "<locals>":
            return None
        if isinstance(owner, Mapping):
            owner = owner.get(part)
            if owner is None:
                return None
        else:
            try:
                owner = getattr(owner, part)
            except AttributeError:
                return None
    try:
        member = inspect.getattr_static(owner, qualname_parts[-1])
    except AttributeError:
        return None
    # Python wraps __new__ as a staticmethod, but its annotations can use Self.
    if isinstance(member, staticmethod) and qualname_parts[-1] != "__new__":
        return None
    return owner if isinstance(owner, type) else None


def _make_annotations_context(
    globals: Mapping[str, object] | None = None,
    callable_obj: object | None = None,
    *,
    owner: ClassKey | None = None,
    alias_source_context: CanAssignContext | None = None,
) -> AnnotationsContext:
    if owner is None:
        owner = _get_callable_owner(callable_obj)
    active_type_params = ActiveTypeParams()
    ctx = AnnotationsContext(
        globals=globals,
        self_key=owner,
        active_type_params=active_type_params,
        alias_source_context=alias_source_context,
    )
    if owner is not None:
        add_runtime_type_param_scope(ctx, owner, owner)
    function_owner = _function_owner_from_callable(callable_obj)
    if function_owner is not None:
        add_runtime_type_param_scope(
            ctx, safe_getattr(callable_obj, "__func__", callable_obj), function_owner
        )
    return ctx


def _function_owner_from_callable(callable_obj: object | None) -> FunctionOwner | None:
    if callable_obj is None:
        return None
    function_object = safe_getattr(callable_obj, "__func__", callable_obj)
    if not isinstance(function_object, FunctionType):
        return None
    module = safe_getattr(function_object, "__module__", "<unknown>") or "<unknown>"
    qualname = safe_getattr(
        function_object,
        "__qualname__",
        safe_getattr(function_object, "__name__", "<function>"),
    )
    return FunctionOwner(module, qualname, function_object)


class IgnoredCallees(PyObjectSequenceOption[object]):
    """Calls to these aren't checked for argument validity."""

    default_value = [
        # getargspec gets confused about this subclass of tuple that overrides __new__ and __call__
        mock.call,
        mock.MagicMock,
        mock.Mock,
    ]
    name = "ignored_callees"


TYPING_OBJECTS_SAFE_TO_CALL = [
    getattr(mod, name)
    for mod in (typing, typing_extensions)
    for name in (
        "TypeVar",
        "TypeVarTuple",
        "ParamSpec",
        "NewType",
        "TypeAliasType",
        "NamedTuple",
        "TypedDict",
        "deprecated",
        "dataclass_transform",
    )
    if hasattr(mod, name)
]


class ClassesSafeToInstantiate(PyObjectSequenceOption[type]):
    """We will instantiate instances of these classes if we can infer the value of all of
    their arguments. This is useful mostly for classes that are commonly instantiated with static
    arguments."""

    name = "classes_safe_to_instantiate"
    default_value = [
        CustomCheck,
        Value,
        Extension,
        Composite,
        KVPair,
        TypedDictEntry,
        Predicate,
        range,
        tuple,
        *[obj for obj in TYPING_OBJECTS_SAFE_TO_CALL if safe_isinstance(obj, type)],
    ]
    if asynq is not None:
        default_value.append(asynq.ConstFuture)


class FunctionsSafeToCall(PyObjectSequenceOption[object]):
    """We will instantiate instances of these classes if we can infer the value of all of
    their arguments. This is useful mostly for classes that are commonly instantiated with static
    arguments."""

    name = "functions_safe_to_call"
    default_value = [
        sorted,
        collections.namedtuple,
        *[obj for obj in TYPING_OBJECTS_SAFE_TO_CALL if not safe_isinstance(obj, type)],
    ]
    if asynq is not None:
        default_value.append(asynq.asynq)


_HookReturn = None | ConcreteSignature | inspect.Signature | Callable[..., Any]
_ConstructorHook = Callable[[type], _HookReturn]


class ConstructorHooks(PyObjectSequenceOption[_ConstructorHook]):
    """Customize the constructor signature for a class.

    These hooks may return either a function that pycroscope will use the signature of, an inspect
    Signature object, or a pycroscope Signature object. The function or signature
    should take a self parameter.

    """

    name = "constructor_hooks"

    @classmethod
    def get_constructor(cls, typ: type, options: Options) -> _HookReturn:
        for hook in options.get_value_for(cls):
            result = hook(typ)
            if result is not None:
                return result
        return None


_SigProvider = Callable[["ArgSpecCache"], Mapping[object, ConcreteSignature]]


class KnownSignatures(PyObjectSequenceOption[_SigProvider]):
    """Provide hardcoded signatures (and potentially :term:`impl` functions) for
    particular objects.

    Each entry in the list must be a function that takes an :class:`ArgSpecCache`
    instance and returns a mapping from Python object to
    :class:`pycroscope.signature.Signature`.

    """

    name = "known_signatures"
    default_value = []


_Unwrapper = Callable[[type], type]


class UnwrapClass(PyObjectSequenceOption[_Unwrapper]):
    """Provides functions that can unwrap decorated classes.

    For example, if your codebase commonly uses a decorator that
    wraps classes in a `Wrapper` subclass with a `.wrapped` attribute,
    you may define an unwrapper like this:

        def unwrap_class(typ: type) -> type:
            if issubclass(typ, Wrapper) and typ is not Wrapper:
                return typ.wrapped
            return typ

    """

    name = "unwrap_class"

    @classmethod
    def unwrap(cls, typ: type, options: Options) -> type:
        for unwrapper in options.get_value_for(cls):
            typ = unwrapper(typ)
        return typ


_BUILTIN_KNOWN_SIGNATURES = []

try:
    from pytest import ExceptionInfo, RaisesExc, raises
except ImportError:
    # if pytest is not installed in this environment, don't use it
    pass
else:
    _E = TypeVar("_E", bound=BaseException)

    # pytest.raises gets imported before our @overload
    # monkeypatch takes effect, so we need to manually
    # specify the overloads. This will be unnecessary in 3.11+
    # where we get to use typing.get_overloads().
    def _raises_overload1(
        expected_exception: type[_E] | tuple[type[_E], ...],
        *,
        match: str | Pattern[str] | None = ...,
    ) -> RaisesExc[_E]:
        raise NotImplementedError

    # TODO use ParamSpec here
    def _raises_overload2(
        expected_exception: type[_E] | tuple[type[_E], ...],
        func: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> ExceptionInfo[_E]:
        raise NotImplementedError

    def _get_pytest_signatures(
        arg_spec_cache: "ArgSpecCache",
    ) -> dict[object, ConcreteSignature]:
        """Return hardcoded Signatures for specific pytest functions."""
        sigs = [
            arg_spec_cache.get_concrete_signature(_raises_overload1),
            arg_spec_cache.get_concrete_signature(_raises_overload2),
        ]
        return {raises: OverloadedSignature(sigs)}

    _BUILTIN_KNOWN_SIGNATURES.append(_get_pytest_signatures)


class ArgSpecCache:
    DEFAULT_ARGSPECS = implementation.get_default_argspecs()

    def __init__(
        self,
        options: Options,
        ts_finder: TypeshedFinder,
        ctx: CanAssignContext,
        *,
        vnv_provider: Callable[[str], Value | None] = lambda _: None,
    ) -> None:
        self.vnv_provider = vnv_provider
        self.options = options
        self.ts_finder = ts_finder
        self.ctx = ctx
        self.known_argspecs: dict[object, MaybeSignature] = {}
        self.generic_bases_cache = {}
        self.type_params_cache = {}
        self.safe_bases = tuple(self.options.get_value_for(ClassesSafeToInstantiate))
        self._did_load_default_argspecs_with_cache = False
        self._loading_default_argspecs_with_cache = False

        default_argspecs: dict[object, MaybeSignature] = {}
        default_argspecs.update(self.DEFAULT_ARGSPECS)
        for provider in _BUILTIN_KNOWN_SIGNATURES:
            default_argspecs.update(provider(self))
        for provider in options.get_value_for(KnownSignatures):
            default_argspecs.update(provider(self))

        for obj, argspec in default_argspecs.items():
            self.known_argspecs[obj] = argspec

    def from_signature(
        self,
        sig: inspect.Signature,
        *,
        impl: Impl | None = None,
        callable_object: object,
        function_object: object,
        is_async: bool = False,
        is_asynq: bool = False,
        returns: Value | None = None,
        allow_call: bool = False,
        owner_for_self: type | None = None,
    ) -> Signature:
        """Constructs a pycroscope Signature from an inspect.Signature.

        kwonly_args may be a list of custom keyword-only arguments added to the argspec or None.

        impl is an implementation function for this object.

        function_object is the underlying callable.

        """
        func_globals = getattr(function_object, "__globals__", None)
        if owner_for_self is None:
            owner_for_self = _get_callable_owner(function_object)
        # Signature preserves the return annotation for wrapped functions,
        # because @functools.wraps copies the __annotations__ of the wrapped function. We
        # don't want that, because the wrapper may have changed the return type.
        # This caused problems with @contextlib.contextmanager.
        is_wrapped = hasattr_static(function_object, "__wrapped__")

        if returns is not None:
            has_return_annotation = True
        else:
            if is_wrapped:
                inferred = self._infer_contextmanager_wrapper_return(
                    function_object, sig, func_globals, owner_for_self
                )
                if inferred is not None:
                    returns, has_return_annotation = inferred
                else:
                    returns = AnyValue(AnySource.unannotated)
                    has_return_annotation = False
            elif sig.return_annotation is inspect.Signature.empty:
                returns = AnyValue(AnySource.unannotated)
                has_return_annotation = False
            else:
                returns = type_from_runtime(
                    sig.return_annotation,
                    ctx=_make_annotations_context(
                        func_globals,
                        function_object,
                        owner=owner_for_self,
                        alias_source_context=self.ctx,
                    ),
                )
                has_return_annotation = True
            if is_async:
                returns = make_coro_type(returns)

        parameters = []
        seen_paramspec_args: ParamSpecArgsValue | None = None
        has_explicit_positional_only = any(
            parameter.kind is inspect.Parameter.POSITIONAL_ONLY
            for parameter in sig.parameters.values()
        )
        for i, parameter in enumerate(sig.parameters.values()):
            param, make_everything_pos_only, new_ps_args = self._make_sig_parameter(
                parameter,
                func_globals,
                function_object,
                owner_for_self,
                is_wrapped,
                i,
                seen_paramspec_args,
                allow_historical_positional_only=not has_explicit_positional_only,
            )
            if make_everything_pos_only:
                parameters = [
                    replace(param, kind=ParameterKind.POSITIONAL_ONLY)
                    for param in parameters
                ]
            if new_ps_args is not None:
                seen_paramspec_args = new_ps_args
            if param is None:
                continue
            parameters.append(param)

        return Signature.make(
            parameters,
            returns,
            impl=impl,
            callable=callable_object,
            has_return_annotation=has_return_annotation,
            is_asynq=is_asynq,
            allow_call=allow_call
            or FunctionsSafeToCall.contains(callable_object, self.options),
            self_param=(
                get_self_param(owner_for_self) if owner_for_self is not None else None
            ),
        )

    def _infer_contextmanager_wrapper_return(
        self,
        function_object: object,
        sig: inspect.Signature,
        func_globals: Mapping[str, object] | None,
        owner_for_self: type | None,
    ) -> tuple[Value, bool] | None:
        wrapped = safe_getattr(function_object, "__wrapped__", None)
        if wrapped is None:
            return None
        wrapper_globals = safe_getattr(function_object, "__globals__", None)
        if (
            not isinstance(wrapper_globals, Mapping)
            or wrapper_globals.get("__name__") != "contextlib"
        ):
            return None
        code = safe_getattr(function_object, "__code__", None)
        if safe_getattr(code, "co_name", None) != "helper":
            return None
        if sig.return_annotation is inspect.Signature.empty:
            return None
        wrapped_return = type_from_runtime(
            sig.return_annotation,
            ctx=_make_annotations_context(
                func_globals,
                function_object,
                owner=owner_for_self,
                alias_source_context=self.ctx,
            ),
        )
        if inspect.isasyncgenfunction(wrapped):
            maybe_iterable = is_async_iterable(wrapped_return, self.ctx)
            if isinstance(maybe_iterable, CanAssignError):
                return None
            return (
                GenericValue(
                    class_owner_from_key("contextlib._AsyncGeneratorContextManager"),
                    [maybe_iterable],
                ),
                True,
            )
        maybe_iterable = is_iterable(wrapped_return, self.ctx)
        if isinstance(maybe_iterable, CanAssignError):
            return None
        return (
            GenericValue(
                class_owner_from_key("contextlib._GeneratorContextManager"),
                [maybe_iterable],
            ),
            True,
        )

    def _should_disable_namedtuple_runtime_call(self, obj: type) -> bool:
        return should_disable_runtime_call_for_namedtuple_class(obj) and not (
            ClassesSafeToInstantiate.contains(obj, self.options)
        )

    def _make_sig_parameter(
        self,
        parameter: inspect.Parameter,
        func_globals: Mapping[str, object] | None,
        function_object: object | None,
        owner_for_self: type | None,
        is_wrapped: bool,
        index: int,
        seen_paramspec_args: ParamSpecArgsValue | None,
        *,
        allow_historical_positional_only: bool,
    ) -> tuple[SigParameter | None, bool, ParamSpecArgsValue | None]:
        """Given an inspect.Parameter, returns a Parameter object."""
        if is_wrapped:
            typ = AnyValue(AnySource.inference)
        else:
            typ = self._get_type_for_parameter(
                parameter, func_globals, function_object, owner_for_self, index
            )
        if (
            isinstance(typ, ParamSpecArgsValue)
            and parameter.kind is inspect.Parameter.VAR_POSITIONAL
        ):
            return (None, False, typ)
        if parameter.default is inspect.Parameter.empty:
            default = None
        else:
            default = KnownValue(parameter.default)
        if (
            allow_historical_positional_only
            and parameter.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
            and is_positional_only_arg_name(
                parameter.name, _get_class_name(function_object)
            )
        ):
            kind = ParameterKind.POSITIONAL_ONLY
            make_everything_pos_only = True
        else:
            kind = ParameterKind(parameter.kind)
            make_everything_pos_only = False
        if (
            seen_paramspec_args is not None
            and kind is ParameterKind.VAR_KEYWORD
            and isinstance(typ, ParamSpecKwargsValue)
            and seen_paramspec_args.param_spec is typ.param_spec
        ):
            kind = ParameterKind.PARAM_SPEC
            ctx = _make_annotations_context(
                func_globals,
                function_object,
                owner=owner_for_self,
                alias_source_context=self.ctx,
            )
            type_param = make_type_param(typ.param_spec, ctx=ctx)
            assert isinstance(type_param, ParamSpecParam)
            typ = InputSigValue(type_param)
        return (
            SigParameter(parameter.name, kind, default=default, annotation=typ),
            make_everything_pos_only,
            None,
        )

    def _get_type_for_parameter(
        self,
        parameter: inspect.Parameter,
        func_globals: Mapping[str, object] | None,
        function_object: object | None,
        owner_for_self: type | None,
        index: int,
    ) -> Value:
        if parameter.annotation is not inspect.Parameter.empty:
            kind = ParameterKind(parameter.kind)
            ctx = _make_annotations_context(
                func_globals,
                function_object,
                owner=owner_for_self,
                alias_source_context=self.ctx,
            )
            expr = annotation_expr_from_runtime(parameter.annotation, ctx=ctx)
            return translate_vararg_type(kind, expr, self.ctx)
        # If this is the self argument of a method, try to infer the self type.
        elif index == 0 and parameter.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            module_name = getattr(function_object, "__module__", None)
            qualname = getattr(function_object, "__qualname__", None)
            name = getattr(function_object, "__name__", None)
            if (
                qualname != name
                and module_name is not None
                and module_name in sys.modules
            ):
                module = sys.modules[module_name]
                *class_names, function_name = qualname.split(".")
                class_obj = module
                for class_name in class_names:
                    class_obj = getattr(class_obj, class_name, None)
                    if class_obj is None:
                        break
                if (
                    isinstance(class_obj, type)
                    and inspect.getattr_static(class_obj, function_name, None)
                    is function_object
                ):
                    generic_bases = self._get_generic_bases_cached(class_obj)
                    if generic_bases and generic_bases.get(class_obj):
                        generic_base = generic_bases[class_obj]
                        generic_args: list[Value] = []
                        for type_param in self.get_type_parameters(class_obj):
                            arg = generic_base.get_value(type_param)
                            assert arg is not None
                            generic_args.append(arg)
                        return GenericValue(class_obj, generic_args)
                    return TypedValue(class_obj)
        if parameter.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            vnv = self.vnv_provider(parameter.name)
            if vnv is not None:
                return vnv
        return AnyValue(AnySource.unannotated)

    def get_argspec(
        self,
        obj: object,
        impl: Impl | None = None,
        is_asynq: bool = False,
        allow_synthetic_type: bool = False,
    ) -> MaybeSignature:
        """Constructs the Signature for a Python object."""
        if safe_isinstance(obj, str) and not allow_synthetic_type:
            return None
        return self._cached_get_argspec(
            obj, impl, is_asynq, in_overload_resolution=False
        )

    def get_concrete_signature(
        self, obj: object, impl: Impl | None = None, *, allow_call: bool = False
    ) -> Signature:
        """Return a concrete signature for an object."""
        sig = self.get_argspec(obj, impl=impl)
        if not isinstance(sig, Signature):
            raise TypeError(f"failed to find a concrete signature or {obj}")
        return replace(sig, allow_call=allow_call)

    def get_new_method_signature(
        self, method: FunctionType, owner: type
    ) -> MaybeSignature:
        # Inspecting the implementation directly for Self binding would lose
        # the overloads registered by typing and typing_extensions.
        overloaded = self._get_overloaded_signature(method, impl=None, is_asynq=False)
        if overloaded is not None:
            return overloaded
        sig = self._safe_get_signature(method)
        if sig is None:
            return self.get_argspec(method)
        return self.from_signature(
            sig, function_object=method, callable_object=method, owner_for_self=owner
        )

    def get_property_accessor_overload_signature(
        self, prop: property, accessor: Callable[..., Any]
    ) -> OverloadedSignature | None:
        """Return only the overloads associated with one property accessor."""
        return self._get_overloaded_signature(
            accessor,
            None,
            False,
            earlier_implementations=tuple(
                candidate
                for candidate in (prop.fget, prop.fset, prop.fdel)
                if candidate is not None and candidate is not accessor
            ),
        )

    def _get_overloaded_signature(
        self,
        obj: object,
        impl: Impl | None,
        is_asynq: bool,
        *,
        earlier_implementations: Sequence[Callable[..., Any]] = (),
    ) -> OverloadedSignature | None:
        inner_obj = safe_getattr(obj, "__func__", obj)
        if safe_hasattr(inner_obj, "__module__") and safe_hasattr(
            inner_obj, "__qualname__"
        ):
            for get_overloads_func in _GET_OVERLOADS:
                overloads = _filter_overloads_for_callable(
                    inner_obj,
                    get_overloads_func(inner_obj),
                    earlier_implementations=earlier_implementations,
                )
                signature = self._maybe_make_overloaded_signature(
                    overloads, impl, is_asynq
                )
                if signature is not None:
                    return signature
        fq_name = get_fully_qualified_name(obj)
        if fq_name is None:
            return None
        overloads = _filter_overloads_for_callable(
            obj,
            pycroscope_get_overloads(fq_name),
            earlier_implementations=earlier_implementations,
        )
        return self._maybe_make_overloaded_signature(overloads, impl, is_asynq)

    def _cached_get_argspec(
        self,
        obj: object,
        impl: Impl | None,
        is_asynq: bool,
        in_overload_resolution: bool,
    ) -> MaybeSignature:
        try:
            if obj in self.known_argspecs:
                return self.known_argspecs[obj]
        except Exception:
            hashable = False  # unhashable, or __eq__ failed
        else:
            hashable = True

        if (
            self._did_load_default_argspecs_with_cache is False
            and self._loading_default_argspecs_with_cache is False
            and implementation.uses_default_argspecs_with_cache(obj)
        ):
            self._loading_default_argspecs_with_cache = True
            try:
                self.known_argspecs.update(
                    implementation.get_default_argspecs_with_cache(self)
                )
                self._did_load_default_argspecs_with_cache = True
            finally:
                self._loading_default_argspecs_with_cache = False
            try:
                if obj in self.known_argspecs:
                    return self.known_argspecs[obj]
            except Exception:
                pass

        extended = self._uncached_get_argspec(
            obj, impl, is_asynq, in_overload_resolution
        )
        if extended is None:
            return None

        if hashable:
            self.known_argspecs[obj] = extended
        return extended

    def _maybe_make_evaluator_sig(
        self, func: Callable[..., Any], impl: Impl | None, is_asynq: bool
    ) -> MaybeSignature:
        try:
            key = f"{func.__module__}.{func.__qualname__}"
        except AttributeError:
            return None
        evaluation_funcs = get_type_evaluations(key)
        if not evaluation_funcs:
            return None
        sigs = []
        for evaluation_func in evaluation_funcs:
            if evaluation_func is None or not hasattr(evaluation_func, "__globals__"):
                return None
            sig = self._cached_get_argspec(
                evaluation_func, impl, is_asynq, in_overload_resolution=True
            )
            if not isinstance(sig, Signature):
                return None
            lines, _ = inspect.getsourcelines(evaluation_func)
            code = textwrap.dedent("".join(lines))
            body = ast.parse(code)
            if not body.body:
                return None
            evaluator_node = body.body[0]
            if not isinstance(evaluator_node, ast.FunctionDef):
                return None
            evaluator = RuntimeEvaluator(
                evaluator_node,
                sig.return_value,
                evaluation_func.__globals__,
                self_key=None,
            )
            sigs.append(replace(sig, evaluator=evaluator))
        if len(sigs) == 1:
            return sigs[0]
        return OverloadedSignature(sigs)

    def _uncached_get_argspec(
        self, obj: Any, impl: Impl | None, is_asynq: bool, in_overload_resolution: bool
    ) -> MaybeSignature:
        if isinstance(obj, tuple):
            return None  # lost cause

        # Cythonized methods, e.g. fn.asynq
        if is_dot_asynq_function(obj):
            try:
                return self._cached_get_argspec(
                    obj.__self__, impl, is_asynq, in_overload_resolution
                )
            except TypeError:
                # some cythonized methods have __self__ but it is not a function
                pass

        if safe_isinstance(obj, MethodWrapperType):
            try:
                unbound = getattr(obj.__objclass__, obj.__name__)
            except Exception:
                pass
            else:
                sig = self._cached_get_argspec(
                    unbound, impl, is_asynq, in_overload_resolution
                )
                if sig is not None:
                    return make_bound_method(
                        sig, Composite(KnownValue(obj.__self__)), ctx=self.ctx
                    )

        # for bound methods, see if we have an argspec for the unbound method
        if inspect.ismethod(obj) and obj.__self__ is not None:
            argspec = self._cached_get_argspec(
                obj.__func__, impl, is_asynq, in_overload_resolution
            )
            return make_bound_method(
                argspec, Composite(KnownValue(obj.__self__)), ctx=self.ctx
            )

        # Must be after the check for bound methods, because otherwise we
        # won't bind self correctly.
        if not in_overload_resolution:
            sig = self._get_overloaded_signature(obj, impl, is_asynq)
            if sig is not None:
                return sig
            fq_name = get_fully_qualified_name(obj)
            if fq_name is not None:
                evaluator_sig = self._maybe_make_evaluator_sig(obj, impl, is_asynq)
                if evaluator_sig is not None:
                    return evaluator_sig

        if hasattr_static(obj, "fn") or hasattr_static(obj, "original_fn"):
            is_asynq = is_asynq or hasattr_static(obj, "asynq")
            # many decorators put the original function in the .fn attribute
            try:
                original_fn = qcore.get_original_fn(obj)
            except (TypeError, AttributeError):
                # fails when executed on an object that doesn't allow setting attributes,
                # e.g. certain extension classes
                pass
            else:
                return self._cached_get_argspec(
                    original_fn, impl, is_asynq, in_overload_resolution
                )

        # Handle Python-level metaclass __call__ implementations (for example EnumMeta.__call__)
        class_call = safe_getattr(obj, "__call__", None)
        call_func = safe_getattr(class_call, "__func__", None)
        if (
            safe_isinstance(obj, type)
            and safe_isinstance(class_call, MethodType)
            and call_func is not None
        ):
            signature = self._cached_get_argspec(
                call_func, impl, is_asynq, in_overload_resolution
            )
            self_value = SubclassValue(TypedValue(obj))
            bound_sig = make_bound_method(
                signature, Composite(self_value), ctx=self.ctx
            )
            if bound_sig is None:
                return None
            sig = bound_sig.get_signature(
                preserve_impl=True, ctx=self.ctx, self_annotation_value=self_value
            )
            if sig is not None:
                return sig
            return bound_sig

        is_namedtuple = is_namedtuple_class(obj)
        disable_namedtuple_runtime_call = False
        if is_namedtuple and safe_isinstance(obj, type):
            disable_namedtuple_runtime_call = (
                self._should_disable_namedtuple_runtime_call(obj)
            )
        allow_call = not disable_namedtuple_runtime_call and (
            FunctionsSafeToCall.contains(obj, self.options)
            or (safe_isinstance(obj, type) and safe_issubclass(obj, self.safe_bases))
        )
        if safe_isinstance(obj, (type, ClassOwner)):
            type_params = self.get_type_parameters(obj)
        else:
            type_params = []
        argspec = self.ts_finder.get_argspec(
            obj, allow_call=allow_call, type_params=type_params
        )
        if argspec is not None:
            if impl is not None:
                if isinstance(argspec, OverloadedSignature):
                    return OverloadedSignature(
                        [replace(sig, impl=impl) for sig in argspec.signatures]
                    )
                else:
                    return replace(argspec, impl=impl)
            return argspec

        if is_typeddict(obj) and not is_typing_name(obj, "TypedDict"):
            td_type = type_from_runtime(obj)
            if isinstance(td_type, TypedDictValue):
                params = [
                    SigParameter(
                        key,
                        ParameterKind.KEYWORD_ONLY,
                        default=None if entry.required else KnownValue(...),
                        annotation=entry.typ,
                    )
                    for key, entry in td_type.items.items()
                ]
                if td_type.extra_keys is not None:
                    annotation = GenericValue(
                        dict, [TypedValue(str), td_type.extra_keys]
                    )
                    params.append(
                        SigParameter(
                            "%kwargs", ParameterKind.VAR_KEYWORD, annotation=annotation
                        )
                    )
                return Signature.make(params, td_type, callable=obj)

        if is_newtype(obj):
            assert hasattr(obj, "__supertype__")
            supertype = type_from_runtime(
                obj.__supertype__, ctx=AnnotationsContext(self_key=None)
            )
            return Signature.make(
                [
                    SigParameter(
                        "x", ParameterKind.POSITIONAL_ONLY, annotation=supertype
                    )
                ],
                NewTypeValue(obj.__name__, supertype, obj),
                callable=obj,
            )

        if inspect.isfunction(obj):
            if hasattr_static(obj, "inner"):
                # @qclient.task_queue.exec_after_request() puts the original function in .inner
                return self._cached_get_argspec(
                    obj.inner, impl, is_asynq, in_overload_resolution
                )

            signature_obj = obj
            # typing_extensions.deprecated wraps functions with a *args/**kwargs
            # shim but preserves the original function in __wrapped__.
            if safe_hasattr(obj, "__deprecated__"):
                wrapped = safe_getattr(obj, "__wrapped__", None)
                if inspect.isfunction(wrapped):
                    signature_obj = wrapped

            inspect_sig = self._safe_get_signature(signature_obj)
            if inspect_sig is None:
                return self._make_any_sig(obj)

            return self.from_signature(
                inspect_sig,
                function_object=signature_obj,
                callable_object=obj,
                is_async=inspect.iscoroutinefunction(obj),
                impl=impl,
                is_asynq=is_asynq,
            )

        # decorator binders
        if _is_qcore_decorator(obj):
            argspec = self._cached_get_argspec(
                obj.decorator, impl, is_asynq, in_overload_resolution
            )
            # wrap if it's a bound method
            if obj.instance is not None and argspec is not None:
                return make_bound_method(
                    argspec, Composite(KnownValue(obj.instance)), ctx=self.ctx
                )
            return argspec

        if inspect.isclass(obj):
            obj = UnwrapClass.unwrap(obj, self.options)
            if is_namedtuple_class(obj):
                return self._namedtuple_constructor_signature(obj, type_params)
            override = ConstructorHooks.get_constructor(obj, self.options)
            is_dunder_new = False
            if isinstance(override, Signature):
                signature = override
            else:
                should_ignore = IgnoredCallees.contains(obj, self.options)
                if should_ignore:
                    return_type = AnyValue(AnySource.error)
                elif type_params:
                    return_type = GenericValue(
                        obj,
                        [type_param_to_value(type_param) for type_param in type_params],
                    )
                else:
                    return_type = TypedValue(obj)
                if isinstance(override, inspect.Signature):
                    inspect_sig = override
                    constructor = None
                elif (
                    override is None
                    and hasattr_static(obj, "__signature__")
                    and safe_isinstance(obj.__signature__, inspect.Signature)
                ):
                    # Pydantic classes set a static __signature__ field
                    inspect_sig = obj.__signature__.replace(
                        parameters=[_SELF_PARAM, *obj.__signature__.parameters.values()]
                    )
                    constructor = obj
                else:
                    class_signature = self._safe_get_signature(obj)
                    if override is not None:
                        constructor = override
                        inspect_sig = self._safe_get_signature(constructor)

                    # We pick __new__ if it is implemented as a Python function only;
                    # if we picked it whenever it was overridden we'd get too many C
                    # types that have a meaningless __new__ signature. Typeshed
                    # usually doesn't have a __new__ signature. Alternatively, we
                    # could try __new__ first and fall back to __init__ if __new__
                    # doesn't have a useful signature.
                    # In practice, we saw this make a difference with NamedTuples.
                    elif isinstance(obj.__new__, FunctionType):
                        is_dunder_new = True
                        constructor = obj.__new__
                        inspect_sig = self._safe_get_signature(constructor)
                    elif (
                        safe_getattr(obj, "__init__", None) is object.__init__
                        and class_signature is not None
                        and class_signature.parameters
                    ):
                        constructor = obj
                        inspect_sig = class_signature.replace(
                            parameters=[
                                _SELF_PARAM,
                                *class_signature.parameters.values(),
                            ]
                        )
                    elif _is_plain_object_constructor(obj):
                        constructor = obj.__init__
                        inspect_sig = inspect.Signature(parameters=[_SELF_PARAM])
                    else:
                        constructor = obj.__init__
                        inspect_sig = self._safe_get_signature(constructor)
                if inspect_sig is None:
                    return Signature.make(
                        [ELLIPSIS_PARAM],
                        return_type,
                        callable=obj,
                        allow_call=allow_call,
                    )

                signature = self.from_signature(
                    inspect_sig,
                    function_object=constructor,
                    callable_object=obj,
                    impl=impl,
                    returns=return_type,
                    allow_call=allow_call,
                )
            if is_dunder_new:
                self_annotation_value = KnownValue(obj)
                bound_self_value: Value = TypedValue(obj)
            else:
                if type_params:
                    self_annotation_value = GenericValue(
                        obj,
                        [type_param_to_value(type_param) for type_param in type_params],
                    )
                else:
                    self_annotation_value = TypedValue(obj)
                bound_self_value = self_annotation_value
            bound_sig = make_bound_method(
                signature, Composite(bound_self_value), ctx=self.ctx
            )
            if bound_sig is None:
                return None
            sig = bound_sig.get_signature(
                preserve_impl=True,
                ctx=self.ctx,
                self_annotation_value=self_annotation_value,
            )
            if sig is not None:
                return sig
            return bound_sig

        if inspect.isbuiltin(obj):
            if isinstance(obj.__self__, ModuleType):
                inspect_sig = self._safe_get_signature(obj)
                if inspect_sig is not None:
                    return self.from_signature(
                        inspect_sig, function_object=obj, callable_object=obj
                    )
                return self._make_any_sig(obj)
            else:
                cls = type(obj.__self__)
                try:
                    method = getattr(cls, obj.__name__)
                except AttributeError:
                    return self._make_any_sig(obj)
                if method == obj:
                    return self._make_any_sig(obj)
                argspec = self._cached_get_argspec(
                    method, impl, is_asynq, in_overload_resolution
                )
                return make_bound_method(
                    argspec, Composite(KnownValue(obj.__self__)), ctx=self.ctx
                )

        if hasattr_static(obj, "__call__"):
            # we could get an argspec here in some cases, but it's impossible to figure out
            # the argspec for some builtin methods (e.g., dict.__init__), and no way to detect
            # these with inspect, so just give up.
            return self._make_any_sig(obj)
        return None

    def _namedtuple_constructor_signature(
        self, obj: type, type_params: Sequence[TypeParam]
    ) -> Signature:
        fields_obj = safe_getattr(obj, "_fields", None)
        if isinstance(fields_obj, tuple):
            fields = tuple(field for field in fields_obj if isinstance(field, str))
        else:
            annotations = safe_getattr(obj, "__annotations__", None)
            if isinstance(annotations, dict):
                fields = tuple(field for field in annotations if isinstance(field, str))
            else:
                fields = ()
        defaults = tuple(getattr(obj.__new__, "__defaults__", ()) or ())
        first_default_idx = len(fields) - len(defaults)
        defaults_by_field = {
            field: default
            for field, default in zip(fields[first_default_idx:], defaults)
        }

        params = []
        field_annotations: dict[str, Value] = {}
        for field in fields:
            annotation = type_from_runtime(
                get_namedtuple_field_annotation(obj, field),
                ctx=_make_annotations_context(owner=obj),
            )
            field_annotations[field] = annotation
            default: Value | None
            field_default = defaults_by_field.get(field, UNINITIALIZED_VALUE)
            default = (
                None
                if field_default is UNINITIALIZED_VALUE
                else KnownValue(field_default)
            )
            params.append(
                SigParameter(
                    field,
                    ParameterKind.POSITIONAL_OR_KEYWORD,
                    annotation=annotation,
                    default=default,
                )
            )

        class_type_params = tuple(getattr(obj, "__parameters__", ()))
        if class_type_params:
            return_type = GenericValue(
                obj,
                [
                    type_from_runtime(
                        type_param, ctx=_make_annotations_context(owner=obj)
                    )
                    for type_param in class_type_params
                ],
            )
        elif type_params:
            return_type = GenericValue(
                obj, [type_param_to_value(type_param) for type_param in type_params]
            )
        else:
            return_type = TypedValue(obj)

        field_by_typevar: dict[object, str] = {}
        for field, annotation in field_annotations.items():
            if isinstance(annotation, TypeVarValue):
                field_by_typevar[annotation.typevar_param.typevar] = field

        impl: Impl | None = None
        if class_type_params and field_by_typevar:

            def infer_return_type(ctx: CallContext) -> Value:
                inferred_args = []
                for type_param in class_type_params:
                    field = field_by_typevar.get(type_param)
                    if field is None:
                        inferred_args.append(AnyValue(AnySource.generic_argument))
                        continue
                    inferred_args.append(ctx.vars[field])
                return GenericValue(obj, inferred_args)

            impl = infer_return_type

        allow_call = not self._should_disable_namedtuple_runtime_call(obj)
        return Signature.make(
            params, return_type, callable=obj, allow_call=allow_call, impl=impl
        )

    def _maybe_make_overloaded_signature(
        self, overloads: Sequence[Callable[..., Any]], impl: Impl | None, is_asynq: bool
    ) -> OverloadedSignature | None:
        if not overloads:
            return None
        normalized_overloads = []
        for overload in overloads:
            if isinstance(overload, (staticmethod, classmethod)):
                normalized_overloads.append(overload.__func__)
            else:
                normalized_overloads.append(overload)
        sigs = []
        for overload in normalized_overloads:
            overload_for_sig = _unwrap_overload_callable(overload)
            sig = self._cached_get_argspec(
                overload_for_sig, impl, is_asynq, in_overload_resolution=True
            )
            if not isinstance(sig, Signature):
                return None
            deprecated = safe_getattr(overload, "__deprecated__", None)
            if safe_isinstance(deprecated, str):
                sig = replace(sig, callable=overload, deprecated=deprecated)
            elif overload_for_sig is not overload:
                sig = replace(sig, callable=overload)
            sigs.append(sig)
        return OverloadedSignature(sigs)

    def _make_any_sig(self, obj: object) -> Signature:
        if FunctionsSafeToCall.contains(obj, self.options):
            return Signature.make(
                [ELLIPSIS_PARAM],
                AnyValue(AnySource.inference),
                is_asynq=True,
                allow_call=True,
                callable=obj,
            )
        else:
            return ANY_SIGNATURE

    def _safe_get_signature(self, obj: Any) -> inspect.Signature | None:
        """Wrapper around inspect.getargspec that catches TypeErrors."""
        try:
            # follow_wrapped=True leads to problems with decorators that
            # mess with the arguments, such as mock.patch.
            #
            # On Python 3.14+ request FORWARDREF-format annotations so PEP 649
            # lazy annotations are not eagerly resolved. Eager resolution would
            # raise NameError for any annotation referencing a name imported
            # only under `if TYPE_CHECKING:`.
            if sys.version_info >= (3, 14):
                return inspect.signature(
                    obj, follow_wrapped=False, annotation_format=Format.FORWARDREF
                )
            else:
                return inspect.signature(obj, follow_wrapped=False)  # pragma: no cover
        except (TypeError, ValueError, AttributeError):
            # TypeError if signature() does not support the object, ValueError
            # if it cannot provide a signature, and AttributeError if we're on
            # Python 2.
            return None

    def get_type_parameters(self, typ: ClassKey) -> list[TypeParam]:
        try:
            cached = self.type_params_cache[typ]
        except Exception:
            cached = None
        if cached is not None:
            return list(cached)
        self._get_generic_bases_cached(typ)
        try:
            cached = self.type_params_cache[typ]
        except Exception:
            cached = None
        if cached is not None:
            return list(cached)
        if isinstance(typ, ClassOwner):
            return []
        runtime_type_params = safe_getattr(typ, "__type_params__", ())
        if not runtime_type_params:
            runtime_type_params = safe_getattr(typ, "__parameters__", ())
        try:
            runtime_type_params_iter = iter(runtime_type_params)
        except TypeError:
            return []
        ctx = AnnotationsContext(self_key=typ)
        add_runtime_type_param_scope(ctx, typ, typ)
        type_params: list[TypeParam] = []
        for type_param in runtime_type_params_iter:
            try:
                type_params.append(make_type_param(type_param, ctx=ctx))
            except TypeError:
                continue
        self.type_params_cache[typ] = tuple(type_params)
        return type_params

    def get_generic_bases(
        self,
        typ: ClassKey,
        generic_args: Sequence[Value] = (),
        *,
        substitute_typevars: bool = True,
    ) -> GenericBases:
        if (
            typ is Generic
            or is_typing_name(typ, "Protocol")
            or typ is object
            or typ in ("typing.Generic", "typing_extensions.Generic", "builtins.object")
        ):
            return {}
        generic_bases = self._get_generic_bases_cached(typ)
        if typ not in generic_bases:
            return generic_bases
        type_params = tuple(self.get_type_parameters(typ))
        if not type_params:
            return generic_bases
        tv_map = TypeVarMap()
        paramspec_generic_arg_map: dict[
            typing_extensions.ParamSpec | typing.ParamSpec, Value
        ] = {}
        if substitute_typevars:
            specialized_args = self._specialize_generic_type_params(
                type_params, generic_args, use_defaults_for_omitted_args=False
            )
            for type_param, value in zip(type_params, specialized_args):
                if isinstance(type_param, ParamSpecParam):
                    paramspec_generic_arg_map[type_param.param_spec] = value
                else:
                    tv_map = tv_map.with_value(type_param, value)

        def _substitute_base_arg(value: Value) -> Value:
            if (
                isinstance(value, InputSigValue)
                and isinstance(value.input_sig, ParamSpecParam)
                and value.input_sig.param_spec in paramspec_generic_arg_map
            ):
                # For class generic arguments, ParamSpec specializations are stored as
                # regular Value payloads (e.g. tuple/list SequenceValue), not InputSigValue.
                return paramspec_generic_arg_map[value.input_sig.param_spec]
            return value.substitute_typevars(tv_map)

        return {
            base: _substitute_generic_base_args(
                self.get_type_parameters(base), args, _substitute_base_arg
            )
            for base, args in generic_bases.items()
        }

    def _specialize_generic_type_params(
        self,
        type_params: Sequence[TypeParam],
        generic_args: Sequence[Value],
        *,
        use_defaults_for_omitted_args: bool = True,
    ) -> list[Value]:
        """Map concrete generic args to declared type parameters.

        The returned list has one canonical value per declared parameter:
        ParamSpecs use InputSigValue and TypeVarTuples use
        TypeVarTupleBindingValue.
        """

        if not type_params:
            return []

        generic_args = tuple(
            (
                type_param_to_value(arg)
                if isinstance(arg, (TypeVarParam, ParamSpecParam, TypeVarTupleParam))
                else arg
            )
            for arg in generic_args
        )

        if (
            len(type_params) == 1
            and isinstance(type_params[0], ParamSpecParam)
            and generic_args
        ):
            if len(generic_args) == 1:
                value = coerce_paramspec_specialization_to_input_sig(generic_args[0])
                if not isinstance(value, InputSigValue):
                    value = coerce_paramspec_specialization_to_input_sig(
                        SequenceValue(tuple, [(False, value)])
                    )
            else:
                value = coerce_paramspec_specialization_to_input_sig(
                    SequenceValue(
                        tuple, [(False, argument) for argument in generic_args]
                    )
                )
            return [value]

        def _coerce_specialized_arg(type_param: TypeParam, value: Value) -> Value:
            if isinstance(type_param, ParamSpecParam):
                return coerce_paramspec_specialization_to_input_sig(value)
            return value

        variadic_indexes = [
            i
            for i, type_param in enumerate(type_params)
            if isinstance(type_param, TypeVarTupleParam)
        ]
        if len(variadic_indexes) != 1:
            specialized = []
            substitutions = TypeVarMap()
            for i, type_param in enumerate(type_params):
                value = (
                    generic_args[i]
                    if i < len(generic_args)
                    else self._default_type_argument_for_param(
                        type_param,
                        substitutions,
                        use_defaults=use_defaults_for_omitted_args,
                    )
                )
                value = _coerce_specialized_arg(type_param, value)
                specialized.append(value)
                substitutions = substitutions.with_value(type_param, value)
            return specialized

        variadic_index = variadic_indexes[0]
        if len(generic_args) == len(type_params):
            variadic_arg = generic_args[variadic_index]
            if isinstance(variadic_arg, (TypeVarTupleValue, TypeVarTupleBindingValue)):
                return list(generic_args)
        split = split_variadic_type_arguments(
            type_params,
            generic_args,
            variadic_index,
            param_has_default=self._specialization_param_has_default,
            argument_matches_type_param=_specialization_argument_matches_type_param,
        )
        if split is None:
            return list(generic_args)
        prefix_explicit_count, suffix_explicit_count = split
        suffix_count = len(type_params) - variadic_index - 1
        omitted_suffix_count = suffix_count - suffix_explicit_count
        variadic_start = prefix_explicit_count
        variadic_end = len(generic_args) - suffix_explicit_count

        specialized: list[Value] = []
        variadic_substitutions = TypeVarMap()
        for i in range(len(type_params)):
            if i < variadic_index:
                value = (
                    generic_args[i]
                    if i < prefix_explicit_count
                    else self._default_type_argument_for_param(
                        type_params[i],
                        variadic_substitutions,
                        use_defaults=use_defaults_for_omitted_args,
                    )
                )
            elif i == variadic_index:
                variadic_args = generic_args[variadic_start:variadic_end]
                if (
                    not variadic_args
                    and type_params[i].default is not None
                    and use_defaults_for_omitted_args
                ):
                    value = self._default_type_argument_for_param(
                        type_params[i], variadic_substitutions, use_defaults=True
                    )
                else:
                    value = TypeVarTupleBindingValue(
                        pack_typevartuple_binding(variadic_args)
                    )
            else:
                suffix_index = i - variadic_index - 1
                value = (
                    self._default_type_argument_for_param(
                        type_params[i],
                        variadic_substitutions,
                        use_defaults=use_defaults_for_omitted_args,
                    )
                    if suffix_index < omitted_suffix_count
                    else generic_args[
                        variadic_end + suffix_index - omitted_suffix_count
                    ]
                )
            value = _coerce_specialized_arg(type_params[i], value)
            specialized.append(value)
            variadic_substitutions = variadic_substitutions.with_value(
                type_params[i], value
            )
        return specialized

    def _specialization_param_has_default(self, type_param: TypeParam) -> bool:
        if type_param.default is not None:
            return True
        if isinstance(type_param, ParamSpecParam):
            runtime_default = safe_getattr(
                type_param.param_spec, "__default__", _NO_DEFAULT
            )
            return (
                runtime_default is not _NO_DEFAULT and runtime_default is not NoDefault
            )
        return False

    def _default_type_argument_for_param(
        self,
        type_param: TypeParam,
        substitutions: TypeVarMap | None = None,
        *,
        use_defaults: bool = True,
    ) -> Value:
        if use_defaults and type_param.default is not None:
            default = type_param.default
            if substitutions is not None:
                default = default.substitute_typevars(substitutions)
            return default

        # TODO: this shouldn't exist? we should already have put the default on the ParamSpecParam
        if use_defaults and isinstance(type_param, ParamSpecParam):
            runtime_default = safe_getattr(
                type_param.param_spec, "__default__", _NO_DEFAULT
            )
            if runtime_default is not _NO_DEFAULT and runtime_default is not NoDefault:
                return type_from_runtime(
                    runtime_default, ctx=AnnotationsContext(self_key=None)
                )
        return AnyValue(AnySource.generic_argument)

    def _get_generic_bases_cached(self, typ: ClassKey) -> GenericBases:
        try:
            return self.generic_bases_cache[typ]
        except KeyError:
            pass
        except Exception:
            return {}  # We don't support unhashable types.
        bases = self.ts_finder.get_bases(typ)
        generic_bases = self._extract_bases(typ, bases)
        if generic_bases is None:
            if isinstance(typ, ClassOwner):
                # Synthetic classes may not have typeshed entries.
                generic_bases = {}
                self.generic_bases_cache[typ] = generic_bases
                return generic_bases
            assert isinstance(
                typ, type
            ), f"failed to extract typeshed bases for {typ!r}"
            bases = [
                self._type_from_base(base, typ) for base in self.get_runtime_bases(typ)
            ]
            generic_bases = self._extract_bases(typ, bases)
            assert (
                generic_bases is not None
            ), f"failed to extract runtime bases from {typ}"
        self.generic_bases_cache[typ] = generic_bases
        return generic_bases

    def _type_from_base(self, base: object, owner: ClassKey) -> Value:
        # Avoid promoting float to float|int here.
        if base is float:
            return TypedValue(float)
        elif base is complex:
            return TypedValue(complex)
        return type_from_runtime(base, ctx=_make_annotations_context(owner=owner))

    def _extract_bases(
        self, typ: ClassKey, bases: Sequence[Value] | None
    ) -> GenericBases | None:
        if bases is None:
            return None
        # Generic and Protocol explicitly determine the order of the typevars,
        # even when another base mentions them in a different order.
        bases = sorted(
            bases,
            key=lambda base: not isinstance(base, TypedValue)
            or not (
                is_typing_name(base.typ, "Generic")
                or is_typing_name(base.typ, "Protocol")
            ),
        )
        raw_typevars = tuple(
            uniq_chain(tuple(iter_type_params_in_value(base)) for base in bases)
        )
        my_typevars = raw_typevars
        if not isinstance(typ, ClassOwner):
            my_typevars = tuple(
                with_type_param_owner(type_param, typ) for type_param in raw_typevars
            )
            owner_rebinding = TypeVarMap()
            for raw_type_param, owned_type_param in zip(raw_typevars, my_typevars):
                if raw_type_param is owned_type_param:
                    continue
                owner_rebinding = owner_rebinding.with_value(
                    raw_type_param, type_param_to_value(owned_type_param)
                )
            if owner_rebinding:
                bases = [base.substitute_typevars(owner_rebinding) for base in bases]
        self.type_params_cache[typ] = my_typevars
        generic_bases = {}
        self_typevars = TypeVarMap()
        for type_param in my_typevars:
            self_typevars = self_typevars.with_value(
                type_param, type_param_to_value(type_param)
            )
        generic_bases[typ] = self_typevars
        for base in bases:
            if isinstance(base, TypedValue):
                if isinstance(base.typ, ClassOwner):
                    assert base.typ != typ, base
                else:
                    assert base.typ is not typ, base
                if isinstance(base, SequenceValue) and base.typ is tuple:
                    args = base.args
                elif isinstance(base, GenericValue):
                    args = base.args
                else:
                    args = ()
                generic_bases.update(self.get_generic_bases(base.typ, args))
                if isinstance(base, SequenceValue) and base.typ is tuple:
                    tuple_type: type = tuple
                    tuple_type_params = self.get_type_parameters(tuple_type)
                    if len(tuple_type_params) == 1:
                        tuple_generic_bases = generic_bases.get(
                            tuple_type, TypeVarMap()
                        )
                        tuple_generic_bases = tuple_generic_bases.with_value(
                            tuple_type_params[0], base
                        )
                        generic_bases[tuple_type] = tuple_generic_bases
            elif isinstance(base, AnyValue):
                # Runtime bases can contain `typing.Any` (e.g. `class C(Any): ...`).
                # Treat this as an unknown base instead of failing extraction.
                continue
            else:
                return None
        return generic_bases

    def get_runtime_bases(self, typ: type) -> Sequence[object]:
        # TODO: use typing_extensions.get_orig_bases()
        if is_typeddict(typ):
            return (dict,)
        try:
            return typ.__orig_bases__
        except AttributeError:
            return typ.__bases__


def _is_qcore_decorator(obj: object) -> TypeGuard[Any]:
    try:
        return (
            hasattr_static(obj, "is_decorator")
            and obj.is_decorator()
            and hasattr_static(obj, "decorator")
        )
    except Exception:
        # black.Line has an is_decorator attribute but it is not a method
        return False


def _get_class_name(obj: object) -> str | None:
    if hasattr_static(obj, "__qualname__"):
        pieces = obj.__qualname__.split(".")
        if len(pieces) >= 2:
            return pieces[-2]
    return None
