# static analysis: ignore
import functools
from dataclasses import dataclass
from typing import List, NewType

import pytest
from typing_extensions import ParamSpec, Self, TypeVar, TypeVarTuple

from .checker import Checker
from .maybe_asynq import asynq
from .signature import (
    BoundMethodSignature,
    OverloadedSignature,
    ParameterKind,
    Signature,
    SigParameter,
)
from .stacked_scopes import Composite
from .test_name_check_visitor import (
    ConfiguredNameCheckVisitor,
    TestNameCheckVisitorBase,
)
from .test_node_visitor import assert_passes, skip_before
from .value import (
    AnySource,
    AnyValue,
    FunctionOwner,
    GenericValue,
    KnownValue,
    NewTypeValue,
    ParamSpecParam,
    TypedValue,
    TypeVarParam,
    TypeVarTupleBindingValue,
    TypeVarTupleParam,
    TypeVarValue,
    assert_is_value,
    class_owner_from_key,
    match_typevar_arguments,
)

T = TypeVar("T")
NT = NewType("NT", int)


class _SignatureMeta(type):
    def __call__(cls, *, x: int, y: str = "") -> object:
        return super().__call__()


class _SignatureParams(metaclass=_SignatureMeta):
    pass


def test_type_param_str_is_concise() -> None:
    bounded = TypeVar("S", bound=int)
    constrained = TypeVar("T", str, bytes)
    p = ParamSpec("P")
    ts = TypeVarTuple("Ts")

    assert str(TypeVarParam(bounded, owner=None, bound=TypedValue(int))) == "~S"
    assert (
        str(
            TypeVarParam(
                constrained,
                owner=None,
                constraints=(TypedValue(str), TypedValue(bytes)),
            )
        )
        == "~T"
    )
    assert str(ParamSpecParam(p, owner=None)) == "**P"
    assert str(TypeVarTupleParam(ts, owner=None)) == "*Ts"


def test_get_type_parameters_ignores_non_iterable_runtime_type_params() -> None:
    checker = Checker()

    class Weird:
        __type_params__ = property(lambda self: ())

    assert checker.arg_spec_cache.get_type_parameters(Weird) == []


def test_get_argspec_preserves_overload_only_callable_registry(monkeypatch) -> None:
    from . import arg_spec

    def callback(value: int) -> int: ...

    first_overload = callback

    def callback(value: str) -> str: ...

    overloads = [first_overload, callback]
    checker = Checker()
    monkeypatch.setattr(arg_spec, "_GET_OVERLOADS", [lambda _: overloads])
    signature = checker.arg_spec_cache.get_argspec(first_overload)
    assert isinstance(signature, OverloadedSignature)
    assert len(signature.signatures) == 2


@skip_before((3, 12))
def test_runtime_generic_method_annotations_use_scoped_type_param_owners() -> None:
    checker = Checker()
    ns: dict[str, object] = {}
    exec(
        """
class Box[T]:
    def f[U](self, x: T, y: U) -> tuple[T, U]:
        raise NotImplementedError
""",
        ns,
        ns,
    )
    Box = ns["Box"]
    sig = checker.arg_spec_cache.get_argspec(Box.f)
    assert isinstance(sig, Signature)
    x_annotation = sig.parameters["x"].annotation
    y_annotation = sig.parameters["y"].annotation
    assert isinstance(x_annotation, TypeVarValue)
    assert x_annotation.typevar_param.owner is Box
    assert isinstance(y_annotation, TypeVarValue)
    assert isinstance(y_annotation.typevar_param.owner, FunctionOwner)
    assert y_annotation.typevar_param.owner.identity is Box.f


def test_match_typevar_arguments_preserves_suffix_after_default_before_typevartuple() -> (
    None
):
    default_t = TypeVarParam(
        TypeVar("DefaultT", default=int), owner=None, default=TypedValue(int)
    )
    ts = TypeVarTupleParam(TypeVarTuple("Ts"), owner=None)
    u = TypeVarParam(TypeVar("U"), owner=None)

    assert match_typevar_arguments([default_t, ts, u], [TypedValue(str)]) == [
        (default_t, TypedValue(int)),
        (ts, TypeVarTupleBindingValue(())),
        (u, TypedValue(str)),
    ]


def test_specialize_generic_type_params_preserves_suffix_with_default_prefix() -> None:
    checker = Checker()
    default_t = TypeVar("DefaultT", default=int)
    ts = TypeVarTuple("Ts")
    u = TypeVar("U")

    assert checker.arg_spec_cache._specialize_generic_type_params(
        [
            TypeVarParam(default_t, owner=None, default=TypedValue(int)),
            TypeVarTupleParam(ts, owner=None),
            TypeVarParam(u, owner=None),
        ],
        [TypedValue(str)],
    ) == [TypedValue(int), TypeVarTupleBindingValue(()), TypedValue(str)]


def test_collapse_constructor_overloads_to_single_generic() -> None:
    checker = Checker()
    int_sig = Signature.make(
        [
            SigParameter(
                "value",
                kind=ParameterKind.POSITIONAL_OR_KEYWORD,
                annotation=TypedValue(int),
            )
        ],
        GenericValue(class_owner_from_key("test.Box"), [TypedValue(int)]),
    )
    str_sig = Signature.make(
        [
            SigParameter(
                "value",
                kind=ParameterKind.POSITIONAL_OR_KEYWORD,
                annotation=TypedValue(str),
            )
        ],
        GenericValue(class_owner_from_key("test.Box"), [TypedValue(str)]),
    )

    collapsed = checker._collapse_constructor_overloads_to_single_generic(
        [int_sig, str_sig], class_type=class_owner_from_key("test.Box")
    )

    assert collapsed is not None
    [param] = collapsed.parameters.values()
    assert param.name == "value"
    assert isinstance(param.annotation, TypeVarValue)
    assert param.annotation.typevar_param.typevar.__constraints__ == (int, str)
    assert collapsed.return_value == GenericValue(
        class_owner_from_key("test.Box"), [param.annotation]
    )


def test_collapse_constructor_overloads_requires_matching_keyword_names() -> None:
    checker = Checker()
    int_sig = Signature.make(
        [
            SigParameter(
                "left",
                kind=ParameterKind.POSITIONAL_OR_KEYWORD,
                annotation=TypedValue(int),
            )
        ],
        GenericValue(class_owner_from_key("test.Box"), [TypedValue(int)]),
    )
    str_sig = Signature.make(
        [
            SigParameter(
                "right",
                kind=ParameterKind.POSITIONAL_OR_KEYWORD,
                annotation=TypedValue(str),
            )
        ],
        GenericValue(class_owner_from_key("test.Box"), [TypedValue(str)]),
    )

    collapsed = checker._collapse_constructor_overloads_to_single_generic(
        [int_sig, str_sig], class_type=class_owner_from_key("test.Box")
    )

    assert collapsed is None


class ClassWithCall(object):
    def __init__(self, name):
        pass

    def __call__(self, arg):
        pass

    @classmethod
    def normal_classmethod(cls):
        pass

    @staticmethod
    def normal_staticmethod(arg):
        pass

    def returns_self(self) -> Self:
        return self


def function(capybara, hutia=3, *tucotucos, **proechimys):
    pass


def wrapped(args: int, kwargs: str) -> None:
    pass


def decorator(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    return wrapper


@dataclass
class AllTheAttrs:
    x: List[str]

    def __getattr__(self, attr: str) -> "AllTheAttrs":
        return AllTheAttrs([*self.x, attr])


def test_get_argspec_self() -> None:
    asc = Checker().arg_spec_cache
    sig = asc.get_argspec(ClassWithCall.returns_self)

    assert isinstance(sig, Signature)
    assert isinstance(sig.return_value, TypeVarValue)
    my_self = sig.return_value.typevar_param
    assert my_self.owner is ClassWithCall


def test_get_argspec_uses_class_level_signature_for_extension_like_class() -> None:
    asc = Checker().arg_spec_cache
    sig = asc.get_argspec(_SignatureParams)

    assert isinstance(sig, Signature)
    assert list(sig.parameters) == ["x", "y"]
    assert sig.parameters["x"] == SigParameter(
        "x", kind=ParameterKind.KEYWORD_ONLY, annotation=TypedValue(int)
    )
    assert sig.parameters["y"] == SigParameter(
        "y",
        kind=ParameterKind.KEYWORD_ONLY,
        annotation=TypedValue(str),
        default=KnownValue(""),
    )
    assert sig.callable is _SignatureMeta.__call__
    assert sig.bound_receiver_param_name == "cls"
    assert sig.return_value == TypedValue(object)


def test_get_argspec():
    checker = Checker()
    visitor = ConfiguredNameCheckVisitor(
        __file__, "", {}, fail_after_first=False, checker=checker
    )
    cwc_typed = TypedValue(ClassWithCall)

    # test everything twice because calling qcore.get_original_fn has side effects
    for _ in range(2):
        asc = checker.arg_spec_cache

        # there's special logic for this in signature_from_value; TODO move that into
        # ExtendedArgSpec
        assert Signature.make(
            [SigParameter("arg")],
            callable=ClassWithCall.__call__,
            bound_receiver_param_name="self",
            bound_receiver_composite=Composite(TypedValue(ClassWithCall)),
        ) == visitor.signature_from_value(cwc_typed)

        ata = AllTheAttrs([])
        assert asc.get_argspec(ata) is None

        assert BoundMethodSignature(
            Signature.make(
                [SigParameter("cls")],
                callable=ClassWithCall.normal_classmethod.__func__,
            ),
            Composite(KnownValue(ClassWithCall)),
        ) == asc.get_argspec(ClassWithCall.normal_classmethod)
        assert Signature.make(
            [SigParameter("arg")], callable=ClassWithCall.normal_staticmethod
        ) == asc.get_argspec(ClassWithCall.normal_staticmethod)

        assert Signature.make(
            [
                SigParameter("capybara"),
                SigParameter("hutia", default=KnownValue(3)),
                SigParameter("tucotucos", ParameterKind.VAR_POSITIONAL),
                SigParameter("proechimys", ParameterKind.VAR_KEYWORD),
            ],
            callable=function,
        ) == asc.get_argspec(function)

        assert Signature.make(
            [
                SigParameter("args", annotation=TypedValue(int)),
                SigParameter("kwargs", annotation=TypedValue(str)),
            ],
            KnownValue(None),
            callable=wrapped,
        ) == asc.get_argspec(wrapped)
        decorated = decorator(wrapped)
        assert Signature.make(
            [
                SigParameter(
                    "args",
                    ParameterKind.VAR_POSITIONAL,
                    annotation=AnyValue(AnySource.inference),
                ),
                SigParameter(
                    "kwargs",
                    ParameterKind.VAR_KEYWORD,
                    annotation=AnyValue(AnySource.inference),
                ),
            ],
            callable=decorated,
        ) == asc.get_argspec(decorated)
        assert Signature.make(
            [
                SigParameter(
                    "x", ParameterKind.POSITIONAL_ONLY, annotation=TypedValue(int)
                )
            ],
            NewTypeValue("NT", TypedValue(int), NT),
            callable=NT,
        ) == asc.get_argspec(NT)


def test_get_argspec_asynq():
    if asynq is None:
        pytest.skip("asynq is not available")
    from pycroscope.asynq_tests import ClassWithCallAsynq, async_function

    checker = Checker()

    # test everything twice because calling qcore.get_original_fn has side effects
    for _ in range(2):
        asc = checker.arg_spec_cache

        assert Signature.make(
            [SigParameter("x"), SigParameter("y")],
            callable=async_function.fn,
            is_asynq=True,
        ) == asc.get_argspec(async_function)

        assert Signature.make(
            [SigParameter("x"), SigParameter("y")],
            callable=async_function.fn,
            is_asynq=True,
        ) == asc.get_argspec(async_function.asynq)

        instance = ClassWithCallAsynq(1)

        assert BoundMethodSignature(
            Signature.make(
                [SigParameter("self"), SigParameter("x")],
                callable=instance.async_method.decorator.fn,
                is_asynq=True,
            ),
            Composite(KnownValue(instance)),
        ) == asc.get_argspec(instance.async_method)

        assert BoundMethodSignature(
            Signature.make(
                [SigParameter("self"), SigParameter("x")],
                callable=instance.async_method.decorator.fn,
                is_asynq=True,
            ),
            Composite(KnownValue(instance)),
        ) == asc.get_argspec(instance.async_method.asynq)

        assert Signature.make(
            [SigParameter("y")],
            callable=ClassWithCallAsynq.async_staticmethod.fn,
            is_asynq=True,
        ) == asc.get_argspec(ClassWithCallAsynq.async_staticmethod)

        assert Signature.make(
            [SigParameter("y")],
            callable=ClassWithCallAsynq.async_staticmethod.fn,
            is_asynq=True,
        ) == asc.get_argspec(ClassWithCallAsynq.async_staticmethod.asynq)

        assert BoundMethodSignature(
            Signature.make(
                [SigParameter("cls"), SigParameter("z")],
                callable=ClassWithCallAsynq.async_classmethod.decorator.fn,
                is_asynq=True,
            ),
            Composite(KnownValue(ClassWithCallAsynq)),
        ) == asc.get_argspec(ClassWithCallAsynq.async_classmethod)

        assert BoundMethodSignature(
            Signature.make(
                [SigParameter("cls"), SigParameter("z")],
                callable=ClassWithCallAsynq.async_classmethod.decorator.fn,
                is_asynq=True,
            ),
            Composite(KnownValue(ClassWithCallAsynq)),
        ) == asc.get_argspec(ClassWithCallAsynq.async_classmethod.asynq)

        assert BoundMethodSignature(
            Signature.make(
                [SigParameter("cls"), SigParameter("ac")],
                callable=ClassWithCallAsynq.pure_async_classmethod.decorator.fn,
            ),
            Composite(KnownValue(ClassWithCallAsynq)),
        ) == asc.get_argspec(ClassWithCallAsynq.pure_async_classmethod)

        # This behaves differently in 3.9 through 3.12 than in earlier and later
        # versions. The behavior change was made in
        # https://github.com/python/cpython/issues/63272
        # and undone in https://github.com/python/cpython/issues/89519
        if hasattr(ClassWithCallAsynq.classmethod_before_async, "decorator"):
            callable = ClassWithCallAsynq.classmethod_before_async.decorator.fn
        else:
            callable = ClassWithCallAsynq.classmethod_before_async.__func__.fn

        assert BoundMethodSignature(
            Signature.make(
                [SigParameter("cls"), SigParameter("ac")],
                callable=callable,
                is_asynq=True,
            ),
            Composite(KnownValue(ClassWithCallAsynq)),
        ) == asc.get_argspec(ClassWithCallAsynq.classmethod_before_async)


def test_positional_only():
    def f(__x, _f__x):
        pass

    class Y:
        def f(self, __x):
            pass

        class X:
            def f(self, __x, _Y__x):
                pass

    asc = Checker().arg_spec_cache
    assert asc.get_argspec(f) == Signature.make(
        [
            SigParameter("__x", ParameterKind.POSITIONAL_ONLY),
            SigParameter("_f__x", ParameterKind.POSITIONAL_OR_KEYWORD),
        ],
        callable=f,
    )
    assert asc.get_argspec(Y.f) == Signature.make(
        [
            SigParameter("self", ParameterKind.POSITIONAL_ONLY),
            SigParameter("_Y__x", ParameterKind.POSITIONAL_ONLY),
        ],
        callable=Y.f,
    )
    assert asc.get_argspec(Y.X.f) == Signature.make(
        [
            SigParameter("self", ParameterKind.POSITIONAL_ONLY),
            SigParameter("_X__x", ParameterKind.POSITIONAL_ONLY),
            SigParameter("_Y__x", ParameterKind.POSITIONAL_OR_KEYWORD),
        ],
        callable=Y.X.f,
    )


class TestClassInstantiation(TestNameCheckVisitorBase):
    @assert_passes()
    def test_union_with_impl(self):
        def capybara(cond: bool) -> None:
            if cond:
                typ = list
            else:
                typ = tuple
            assert_is_value(typ, KnownValue(list) | KnownValue(tuple))
            assert_is_value(typ([1]), KnownValue([1]) | KnownValue((1,)))

    @assert_passes()
    def test_union_without_impl(self):
        from pycroscope.extensions import Exact

        class A:
            pass

        class B:
            pass

        def capybara(cond: bool) -> None:
            if cond:
                cls = A
            else:
                cls = B
            assert_type(cls(), Exact[A] | Exact[B])

    @assert_passes()
    def test_constructor_impl(self):
        from pycroscope.tests import FailingImpl

        def capybara():
            FailingImpl()  # E: incompatible_call

    @assert_passes()
    def test_subclass_value(self):
        from typing import Type

        class A:
            def __init__(self, x: int) -> None:
                pass

        def capybara(t: Type[A]) -> None:
            assert_type(t(1), A)
            t("x")  # E: incompatible_argument

    @assert_passes()
    def test_constructor_forward_refs(self):
        import pathlib

        class Capybara:
            def __init__(self, p: "pathlib.Path") -> None:
                pass

        def capybara():
            Capybara(3)  # E: incompatible_argument
            Capybara(pathlib.Path("x"))

    @assert_passes()
    def test_dunder_signature(self):
        import inspect

        from pycroscope.extensions import Exact

        class Cls:
            __signature__ = inspect.Signature(
                [inspect.Parameter("x", inspect.Parameter.KEYWORD_ONLY)]
            )

        def capybara():
            assert_type(Cls(x=3), Exact[Cls])
            Cls()  # E: incompatible_call
            Cls(1)  # E: incompatible_call


class TestFunctionsSafeToCall(TestNameCheckVisitorBase):
    @assert_passes()
    def test(self):
        def test(self):
            assert_is_value(sorted([3, 1, 2]), KnownValue([1, 2, 3]))


class TestNamedTuple(TestNameCheckVisitorBase):
    @assert_passes()
    def test_args(self):
        from typing import NamedTuple

        class NT(NamedTuple):
            field: int

        class CustomNew:
            def __new__(self, a: int) -> "CustomNew":
                return super().__new__(self)

        def make_nt() -> NT:
            return NT(field=3)

        def capybara():
            NT(filed=3)  # E: incompatible_call
            nt2 = make_nt()
            assert_type(nt2, NT)
            assert_type(nt2.field, int)

            CustomNew("x")  # E: incompatible_argument
            cn = CustomNew(a=3)
            assert_type(cn, CustomNew)

    @assert_passes()
    def test_generic_preserves_literal_argument(self):
        import sys
        from typing import Generic, Literal, NamedTuple, TypeVar

        from pycroscope.extensions import Exact

        T = TypeVar("T")

        def capybara():
            if sys.version_info >= (3, 11):

                class Box(NamedTuple, Generic[T]):
                    item: T

                box = Box(1)
                assert_type(box, Exact[Box[Literal[1]]])
                assert_type(box.item, Literal[1])


class TestBuiltinMethods(TestNameCheckVisitorBase):
    @assert_passes()
    def test_method_wrapper(self):
        import collections.abc

        def capybara():
            r = range(10)
            assert_is_value(r, KnownValue(range(10)))
            assert_type(r.__iter__(), collections.abc.Iterator[int])


class TestPytestRaises(TestNameCheckVisitorBase):
    @assert_passes()
    def test(self):
        import pytest

        def capybara():
            pytest.raises(TypeError, len, 1)

            with pytest.raises(TypeError):
                pass

            with pytest.raises(TypeError, match="no match"):
                pass

            pytest.raises()  # E: incompatible_call


@skip_before((3, 14))
def test_safe_get_signature_handles_type_checking_annotations() -> None:
    """On Python 3.14+, a function whose unquoted annotation references a name
    imported only under ``if TYPE_CHECKING:`` must remain introspectable.

    PEP 649 makes annotations lazy, so the unquoted ``Iterator[int]`` return
    annotation below becomes a deferred ``__annotate__`` expression that
    raises ``NameError`` if anything forces eager evaluation.
    """
    checker = Checker()
    ns: dict[str, object] = {}
    exec(
        """
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator


def f(x: int) -> Iterator[int]:
    raise NotImplementedError
""",
        ns,
        ns,
    )
    f = ns["f"]
    # Sanity check that this setup really does exercise the bug: reading
    # __annotations__ at runtime must raise NameError, because `Iterator`
    # only exists in the TYPE_CHECKING namespace.
    with pytest.raises(NameError):
        _ = f.__annotations__
    sig = checker.arg_spec_cache.get_argspec(f)
    assert isinstance(sig, Signature)
    assert "x" in sig.parameters
