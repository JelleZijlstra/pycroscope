# static analysis: ignore
from collections.abc import Sequence
from typing import Literal

from .relations import Relation, RelationContext
from .signature import (
    ELLIPSIS_PARAM,
    ConcreteSignature,
    OverloadedSignature,
    Signature,
    signatures_have_relation,
)
from .signature import ParameterKind as K
from .signature import SigParameter as P
from .test_name_check_visitor import TestNameCheckVisitorBase
from .test_node_visitor import assert_passes, skip_before
from .test_value import CTX
from .tests import make_simple_sequence
from .value import (
    AnnotatedValue,
    AnySource,
    AnyValue,
    CanAssign,
    CanAssignError,
    GenericValue,
    KnownValue,
    SequenceValue,
    TypedDictEntry,
    TypedDictValue,
    TypedValue,
    assert_is_value,
)

TupleInt = GenericValue(tuple, [TypedValue(int)])
TupleBool = GenericValue(tuple, [TypedValue(bool)])
TupleObject = GenericValue(tuple, [TypedValue(object)])
DictInt = GenericValue(dict, [TypedValue(str), TypedValue(int)])
DictBool = GenericValue(dict, [TypedValue(str), TypedValue(bool)])
DictObject = GenericValue(dict, [TypedValue(str), TypedValue(object)])


def test_stringify() -> None:
    assert "() -> Any[unannotated]" == str(Signature.make([]))
    assert "() -> int" == str(Signature.make([], TypedValue(int)))
    assert "@asynq () -> int" == str(Signature.make([], TypedValue(int), is_asynq=True))
    assert "(...) -> int" == str(Signature.make([ELLIPSIS_PARAM], TypedValue(int)))
    assert "(x: int) -> int" == str(
        Signature.make([P("x", annotation=TypedValue(int))], TypedValue(int))
    )
    overload = OverloadedSignature(
        [
            Signature.make([], TypedValue(str)),
            Signature.make([P("x", annotation=TypedValue(int))], TypedValue(int)),
        ]
    )
    assert str(overload) == "overloaded (() -> str, (x: int) -> int)"


def _sigs_have_relation(
    left: ConcreteSignature,
    right: ConcreteSignature,
    relation: Literal[Relation.ASSIGNABLE, Relation.SUBTYPE],
) -> CanAssign:
    return signatures_have_relation(left, right, RelationContext(relation, CTX))


class TestCanAssign:
    def can(self, left: ConcreteSignature, right: ConcreteSignature) -> None:
        tv_map = left.can_assign(right, CTX)
        assert not isinstance(
            tv_map, CanAssignError
        ), f"cannot assign {right} to {left} due to {tv_map}"
        tv_map = _sigs_have_relation(left, right, Relation.ASSIGNABLE)
        assert not isinstance(
            tv_map, CanAssignError
        ), f"cannot assign {right} to {left} due to {tv_map}"

    def cannot(self, left: ConcreteSignature, right: ConcreteSignature) -> None:
        tv_map = left.can_assign(right, CTX)
        assert isinstance(tv_map, CanAssignError), f"can assign {right} to {left}"
        tv_map = _sigs_have_relation(left, right, Relation.ASSIGNABLE)
        assert isinstance(tv_map, CanAssignError), f"can assign {right} to {left}"

    def test_return_value(self) -> None:
        self.can(
            Signature.make([], AnyValue(AnySource.marker)),
            Signature.make([], TypedValue(int)),
        )
        self.can(
            Signature.make([], TypedValue(int)), Signature.make([], TypedValue(int))
        )
        self.can(
            Signature.make([], TypedValue(int)), Signature.make([], TypedValue(bool))
        )
        self.cannot(
            Signature.make([], TypedValue(bool)), Signature.make([], TypedValue(int))
        )

    def test_pos_only(self):
        pos_only_int = P("x", annotation=TypedValue(int), kind=K.POSITIONAL_ONLY)
        pos_only_object = P("y", annotation=TypedValue(object), kind=K.POSITIONAL_ONLY)
        pos_only_bool = P("z", annotation=TypedValue(bool), kind=K.POSITIONAL_ONLY)
        pos_kw_int = P("a", annotation=TypedValue(int), kind=K.POSITIONAL_OR_KEYWORD)
        pos_only_with_default = P(
            "d",
            annotation=TypedValue(int),
            kind=K.POSITIONAL_ONLY,
            default=KnownValue(0),
        )
        pos_only_sig = Signature.make([pos_only_int])
        self.can(pos_only_sig, pos_only_sig)
        self.can(pos_only_sig, Signature.make([pos_kw_int]))
        self.can(pos_only_sig, Signature.make([pos_only_object]))
        self.can(pos_only_sig, Signature.make([pos_only_with_default]))
        self.can(pos_only_sig, Signature.make([pos_only_int, pos_only_with_default]))
        self.cannot(Signature.make([pos_only_with_default]), pos_only_sig)
        self.cannot(pos_only_sig, Signature.make([pos_only_int, pos_only_bool]))
        self.cannot(pos_only_sig, Signature.make([pos_only_bool]))
        self.cannot(
            pos_only_sig,
            Signature.make([P("x", annotation=TypedValue(int), kind=K.KEYWORD_ONLY)]),
        )

        # *args interaction
        self.can(
            pos_only_sig,
            Signature.make([P("whatever", annotation=TupleInt, kind=K.VAR_POSITIONAL)]),
        )
        self.cannot(
            pos_only_sig,
            Signature.make([P("x", annotation=TupleBool, kind=K.VAR_POSITIONAL)]),
        )

    def test_pos_or_keyword(self) -> None:
        pos_kw_int = P("a", annotation=TypedValue(int), kind=K.POSITIONAL_OR_KEYWORD)
        pos_kw_int_b = P("b", annotation=TypedValue(int), kind=K.POSITIONAL_OR_KEYWORD)
        pos_kw_object = P(
            "a", annotation=TypedValue(object), kind=K.POSITIONAL_OR_KEYWORD
        )
        pos_kw_bool = P("a", annotation=TypedValue(bool), kind=K.POSITIONAL_OR_KEYWORD)
        pos_only_int = P("a", annotation=TypedValue(int), kind=K.POSITIONAL_ONLY)
        pos_kw_with_default = P(
            "d",
            annotation=TypedValue(int),
            kind=K.POSITIONAL_OR_KEYWORD,
            default=KnownValue(0),
        )
        pos_kw_sig = Signature.make([pos_kw_int])
        self.can(pos_kw_sig, pos_kw_sig)
        self.can(pos_kw_sig, Signature.make([pos_kw_object]))
        self.can(pos_kw_sig, Signature.make([pos_kw_int, pos_kw_with_default]))
        self.cannot(pos_kw_sig, Signature.make([pos_kw_int, pos_kw_int_b]))
        self.cannot(pos_kw_sig, Signature.make([pos_kw_bool]))
        self.cannot(pos_kw_sig, Signature.make([pos_only_int]))
        self.cannot(pos_kw_sig, Signature.make([pos_kw_int_b]))
        self.cannot(
            pos_kw_sig,
            Signature.make([P("x", annotation=TupleInt, kind=K.VAR_POSITIONAL)]),
        )
        self.cannot(
            pos_kw_sig, Signature.make([P("x", annotation=DictInt, kind=K.VAR_KEYWORD)])
        )
        self.can(
            pos_kw_sig,
            Signature.make(
                [
                    P("x", annotation=TupleInt, kind=K.VAR_POSITIONAL),
                    P("y", annotation=DictInt, kind=K.VAR_KEYWORD),
                ]
            ),
        )
        self.can(
            pos_kw_sig,
            Signature.make(
                [
                    P("x", annotation=TupleObject, kind=K.VAR_POSITIONAL),
                    P("y", annotation=DictInt, kind=K.VAR_KEYWORD),
                ]
            ),
        )
        self.cannot(
            pos_kw_sig,
            Signature.make(
                [
                    P("x", annotation=TupleBool, kind=K.VAR_POSITIONAL),
                    P("y", annotation=DictInt, kind=K.VAR_KEYWORD),
                ]
            ),
        )

        # unhashable default
        seq_int = GenericValue(Sequence, [TypedValue(int)])
        list_default = P(
            "a",
            annotation=seq_int,
            default=KnownValue([]),
            kind=K.POSITIONAL_OR_KEYWORD,
        )
        sig = Signature.make([list_default])
        no_default_sig = Signature.make(
            [P("a", annotation=seq_int, kind=K.POSITIONAL_OR_KEYWORD)]
        )
        self.cannot(sig, no_default_sig)
        self.can(no_default_sig, sig)

    def test_anysig_paramspec(self) -> None:
        from typing_extensions import ParamSpec

        from .input_sig import InputSigValue
        from .value import ParamSpecParam

        left = Signature.make(
            [
                P("x", annotation=TypedValue(int), kind=K.POSITIONAL_ONLY),
                P("__P", annotation=AnyValue(AnySource.explicit), kind=K.PARAM_SPEC),
            ],
            TypedValue(str),
        )
        self.can(
            left,
            Signature.make(
                [P("x", annotation=TypedValue(int), kind=K.POSITIONAL_ONLY)],
                TypedValue(str),
            ),
        )
        self.can(
            left,
            Signature.make(
                [
                    P("x", annotation=TypedValue(int), kind=K.POSITIONAL_ONLY),
                    P("y", annotation=TypedValue(int), kind=K.POSITIONAL_ONLY),
                    P("z", annotation=TypedValue(int), kind=K.POSITIONAL_ONLY),
                ],
                TypedValue(str),
            ),
        )
        q = ParamSpec("Q")
        self.can(
            left,
            Signature.make(
                [
                    P("x", annotation=TypedValue(int), kind=K.POSITIONAL_ONLY),
                    P(
                        "__Q",
                        annotation=InputSigValue(ParamSpecParam(q, owner=None)),
                        kind=K.PARAM_SPEC,
                    ),
                ],
                TypedValue(str),
            ),
        )
        self.cannot(
            left,
            Signature.make(
                [P("x", annotation=TypedValue(str), kind=K.POSITIONAL_ONLY)],
                TypedValue(str),
            ),
        )

    def test_unannotated_any_tail_accepts_anysig_paramspec(self) -> None:
        left = Signature.make(
            [
                P("a", annotation=TypedValue(int), kind=K.POSITIONAL_ONLY),
                P(
                    "args",
                    annotation=AnyValue(AnySource.unannotated),
                    kind=K.VAR_POSITIONAL,
                ),
                P(
                    "kwargs",
                    annotation=AnyValue(AnySource.unannotated),
                    kind=K.VAR_KEYWORD,
                ),
            ],
            TypedValue(type(None)),
        )
        right = Signature.make(
            [
                P("a", annotation=TypedValue(int), kind=K.POSITIONAL_ONLY),
                P("__P", annotation=AnyValue(AnySource.explicit), kind=K.PARAM_SPEC),
            ],
            TypedValue(type(None)),
        )
        self.can(left, right)

    def test_kw_only(self) -> None:
        kw_only_int = P("a", annotation=TypedValue(int), kind=K.KEYWORD_ONLY)
        kw_only_int_b = P("b", annotation=TypedValue(int), kind=K.KEYWORD_ONLY)
        kw_only_bool = P("a", annotation=TypedValue(bool), kind=K.KEYWORD_ONLY)
        kw_only_object = P("a", annotation=TypedValue(object), kind=K.KEYWORD_ONLY)
        pos_only_int = P("a", annotation=TypedValue(int), kind=K.POSITIONAL_ONLY)
        pos_kw_int = P("a", annotation=TypedValue(int), kind=K.POSITIONAL_OR_KEYWORD)
        kw_only_sig = Signature.make([kw_only_int])
        self.can(kw_only_sig, kw_only_sig)
        self.can(kw_only_sig, Signature.make([kw_only_object]))
        self.cannot(kw_only_sig, Signature.make([kw_only_bool]))
        self.cannot(kw_only_sig, Signature.make([kw_only_int_b]))
        self.can(kw_only_sig, Signature.make([pos_kw_int]))
        self.cannot(kw_only_sig, Signature.make([pos_only_int]))
        self.can(
            kw_only_sig,
            Signature.make([P("x", annotation=DictInt, kind=K.VAR_KEYWORD)]),
        )
        self.cannot(
            kw_only_sig,
            Signature.make([P("x", annotation=DictBool, kind=K.VAR_KEYWORD)]),
        )
        self.cannot(Signature.make([]), kw_only_sig)

    def test_var_positional(self) -> None:
        var_pos_int = P("a", annotation=TupleInt, kind=K.VAR_POSITIONAL)
        var_pos_object = P("b", annotation=TupleObject, kind=K.VAR_POSITIONAL)
        var_pos_bool = P("c", annotation=TupleBool, kind=K.VAR_POSITIONAL)
        var_pos_sig = Signature.make([var_pos_int])
        self.can(var_pos_sig, var_pos_sig)
        self.can(var_pos_sig, Signature.make([var_pos_object]))
        self.cannot(var_pos_sig, Signature.make([var_pos_bool]))
        self.can(
            var_pos_sig,
            Signature.make(
                [
                    P(
                        "d",
                        annotation=TypedValue(object),
                        kind=K.POSITIONAL_ONLY,
                        default=KnownValue(True),
                    ),
                    var_pos_int,
                ]
            ),
        )
        self.cannot(
            var_pos_sig,
            Signature.make(
                [
                    P(
                        "d",
                        annotation=TypedValue(bool),
                        kind=K.POSITIONAL_ONLY,
                        default=KnownValue(True),
                    ),
                    var_pos_int,
                ]
            ),
        )

    def test_var_keyword(self) -> None:
        var_kw_int = P("a", annotation=DictInt, kind=K.VAR_KEYWORD)
        var_kw_object = P("b", annotation=DictObject, kind=K.VAR_KEYWORD)
        var_kw_bool = P("c", annotation=DictBool, kind=K.VAR_KEYWORD)
        var_kw_sig = Signature.make([var_kw_int])
        self.can(var_kw_sig, var_kw_sig)
        self.can(var_kw_sig, Signature.make([var_kw_object]))
        self.cannot(var_kw_sig, Signature.make([var_kw_bool]))
        self.can(
            var_kw_sig,
            Signature.make(
                [
                    P(
                        "d",
                        annotation=TypedValue(object),
                        kind=K.KEYWORD_ONLY,
                        default=KnownValue(True),
                    ),
                    var_kw_int,
                ]
            ),
        )
        self.cannot(
            var_kw_sig,
            Signature.make(
                [
                    P(
                        "d",
                        annotation=TypedValue(bool),
                        kind=K.KEYWORD_ONLY,
                        default=KnownValue(True),
                    ),
                    var_kw_int,
                ]
            ),
        )

    def test_advanced_var_positional(self) -> None:
        three_ints_sig = Signature.make(
            [
                P("a", annotation=TypedValue(int), kind=K.POSITIONAL_ONLY),
                P("b", annotation=TypedValue(int), kind=K.POSITIONAL_ONLY),
                P("c", annotation=TypedValue(int), kind=K.POSITIONAL_ONLY),
            ]
        )
        object_int = P(
            "args",
            annotation=make_simple_sequence(
                tuple, [TypedValue(object), TypedValue(int)]
            ),
            kind=K.VAR_POSITIONAL,
        )
        self.can(
            three_ints_sig,
            Signature.make(
                [P("a", annotation=TypedValue(int), kind=K.POSITIONAL_ONLY), object_int]
            ),
        )
        self.cannot(three_ints_sig, Signature.make([object_int]))

    def test_advanced_var_keyword(self) -> None:
        three_ints_sig = Signature.make(
            [
                P("a", annotation=TypedValue(int), kind=K.KEYWORD_ONLY),
                P("b", annotation=TypedValue(int), kind=K.KEYWORD_ONLY),
                P("c", annotation=TypedValue(int), kind=K.KEYWORD_ONLY),
            ]
        )
        dict_int = P(
            "args",
            annotation=GenericValue(dict, [TypedValue(str), TypedValue(int)]),
            kind=K.VAR_KEYWORD,
        )
        self.can(three_ints_sig, Signature.make([dict_int]))
        good_td = TypedDictValue(
            {
                "a": TypedDictEntry(TypedValue(int)),
                "b": TypedDictEntry(TypedValue(int)),
                "c": TypedDictEntry(TypedValue(int)),
            }
        )
        self.can(
            three_ints_sig,
            Signature.make([P("a", annotation=good_td, kind=K.VAR_KEYWORD)]),
        )
        smaller_td = TypedDictValue(
            {"a": TypedDictEntry(TypedValue(int)), "b": TypedDictEntry(TypedValue(int))}
        )
        # This is still OK because TypedDicts are allowed to have extra keys.
        self.can(
            three_ints_sig,
            Signature.make([P("a", annotation=smaller_td, kind=K.VAR_KEYWORD)]),
        )
        bad_td = TypedDictValue(
            {"a": TypedDictEntry(TypedValue(str)), "b": TypedDictEntry(TypedValue(int))}
        )
        self.cannot(
            three_ints_sig,
            Signature.make([P("a", annotation=bad_td, kind=K.VAR_KEYWORD)]),
        )

    def test_typed_dict_var_keyword_not_erased(self) -> None:
        kwargs_td = TypedDictValue({"a": TypedDictEntry(TypedValue(int))})
        sig = Signature.make([P("kwargs", annotation=kwargs_td, kind=K.VAR_KEYWORD)])
        assert list(sig.parameters) == ["kwargs"]
        kwargs_param = sig.get_param_of_kind(K.VAR_KEYWORD)
        assert kwargs_param is not None
        assert kwargs_param.annotation == kwargs_td

    def test_overloads(self) -> None:
        sig1 = Signature.make([], TypedValue(str))
        sig2 = Signature.make([P("x", annotation=TypedValue(int))], TypedValue(int))
        overload = OverloadedSignature([sig1, sig2])
        self.can(overload, overload)
        self.can(sig1, overload)
        self.can(sig2, overload)
        self.cannot(overload, sig1)
        self.cannot(overload, sig2)

        sig3 = Signature.make([P("y", annotation=TypedValue(float))], TypedValue(float))
        overload2 = OverloadedSignature([sig1, sig2, sig3])
        self.can(overload, overload2)
        self.cannot(overload2, overload)
        self.can(sig1, overload2)
        self.cannot(sig3, overload)

    def test_asynq(self) -> None:
        ret = AnyValue(AnySource.unannotated)
        self.can(Signature.make([], ret), Signature.make([], ret, is_asynq=True))
        self.cannot(Signature.make([], ret, is_asynq=True), Signature.make([], ret))
        self.can(
            Signature.make([], ret, is_asynq=True),
            Signature.make([P("", K.ELLIPSIS)], ret),
        )
        self.can(
            Signature.make(
                [P("x", K.POSITIONAL_ONLY, annotation=TypedValue(int))],
                ret,
                is_asynq=True,
            ),
            Signature.make([P("", K.ELLIPSIS)], ret),
        )
        self.cannot(
            Signature.make(
                [P("x", K.POSITIONAL_ONLY, annotation=TypedValue(int))],
                ret,
                is_asynq=True,
            ),
            Signature.make(
                [
                    P("x", K.POSITIONAL_ONLY, annotation=TypedValue(str)),
                    P("", K.ELLIPSIS),
                ],
                ret,
            ),
        )


class TestProperty(TestNameCheckVisitorBase):
    @assert_passes()
    def test_property(self):
        from pycroscope.tests import PropertyObject

        def capybara(uid):
            assert_type(PropertyObject(uid).string_property, str)

    @assert_passes()
    def test_local_return(self):
        from pycroscope.extensions import Exact

        class X:
            @property
            def foo(self):
                return str(1)

        def capybara() -> None:
            assert_type(X().foo, Exact[str])


class TestShadowing(TestNameCheckVisitorBase):
    @assert_passes()
    def test(self):
        def shadow_them(locals, __import__, *list, **dict):
            return (
                [int for int in list] * locals + __import__ + [v for v in dict.values()]
            )

        shadow_them(5, [1, 2], 3)


class TestCalls(TestNameCheckVisitorBase):
    @assert_passes()
    def test_callable_subtyping_var_keyword_regression(self):
        from typing import Protocol

        class IntKwargs5(Protocol):
            def __call__(self, **kwargs: int) -> None: ...

        class FloatKwargs5(Protocol):
            def __call__(self, **kwargs: float) -> None: ...

        class IntKwargs6(Protocol):
            def __call__(self, **kwargs: int) -> None: ...

        class IntStrKwargs6(Protocol):
            def __call__(self, **kwargs: int | str) -> None: ...

        class StrKwargs6(Protocol):
            def __call__(self, *, a: int, **kwargs: str) -> None: ...

        def capybara(float_kwargs: FloatKwargs5, int_str_kwargs: IntStrKwargs6) -> None:
            ok1: IntKwargs5 = float_kwargs
            ok2: StrKwargs6 = int_str_kwargs
            ok3: IntKwargs6 = int_str_kwargs
            print(ok1, ok2, ok3)

    @assert_passes()
    def test_callable_subtyping_unpack_kwargs_requires_kwargs(self):
        from typing import Protocol

        from typing_extensions import NotRequired, Required, TypedDict, Unpack

        class TD(TypedDict):
            v1: Required[int]
            v2: NotRequired[str]

        class WantsTypedDictKwargs(Protocol):
            def __call__(self, **kwargs: Unpack[TD]) -> None: ...

        def with_unpack(**kwargs: Unpack[TD]) -> None: ...

        def explicit_only(*, v1: int, v2: str = "") -> None: ...

        ok: WantsTypedDictKwargs = with_unpack
        bad: WantsTypedDictKwargs = explicit_only  # E: incompatible_assignment
        print(ok, bad)

    @assert_passes()
    def test_typed_dict_dict_receiver_with_nonstandard_parameter_name(self):
        from typing_extensions import TypedDict, assert_type

        class TD(TypedDict):
            a: int
            b: int

        class DictOps:
            def pop(receiver: dict[str, int], key: str) -> int:  # E: method_first_arg
                return receiver.pop(key)

        def capybara(td: TD) -> None:
            assert_type(DictOps.pop(td, "a"), int)

    @assert_passes()
    def test_error_location(self):
        def two_args(x: str, y: int) -> None:
            pass

        def capybara():
            two_args(
                "one very long string so long that it goes on its own line is this"
                " enough",
                "not an int",  # E: incompatible_argument
            )

    @skip_before((3, 11))
    def test_var_positional_typevartuple_widens_union_literals(self):
        self.assert_passes("""
            from typing import TypeVar, TypeVarTuple

            from typing_extensions import assert_type

            Ts = TypeVarTuple("Ts")
            T = TypeVar("T")

            def func(*args: *tuple[int, *Ts, T]) -> tuple[T, *Ts]:
                raise NotImplementedError

            class A:
                pass

            def capybara(flag: bool) -> None:
                assert_type(func(0, A(), 1), tuple[int, A])
                trailing = 1 if flag else 2.0
                middle = 3j if flag else 4.0
                assert_type(
                    func(0, "", middle, trailing),
                    tuple[float | int, str, complex | float | int],
                )
            """)

    @assert_passes()
    def test_too_few_args(self):
        def fn(x, y):
            return x + y

        def run():
            fn(1)  # E: incompatible_call

    @assert_passes()
    def test_correct_args(self):
        def fn(x, y):
            return x + y

        def run():
            fn(1, 2)

    @assert_passes()
    def test_wrong_kwarg(self):
        def fn(x, y=3):
            return x + y

        def run():
            fn(1, z=2)  # E: incompatible_call

    def test_unexpected_kwargs_message_preserves_source_order(self):
        errors = self._run_str(
            """
            def fn() -> None:
                pass

            def capybara() -> None:
                fn(
                    name=1,
                    year=2,
                    title=3,
                    genre=4,
                    director=5,
                    rating=6,
                    score=7,
                    runtime=8,
                )
            """,
            fail_after_first=False,
        )
        assert len(errors) == 1
        expected_suffix = (
            "Got unexpected keyword arguments 'name', 'year', 'title', 'genre', "
            "'director', 'rating', 'score', 'runtime'"
        )
        assert expected_suffix in errors[0]["message"]

    @assert_passes()
    def test_right_kwarg(self):
        def fn(x, y=3):
            return x + y

        def run():
            fn(1, y=2)

    @assert_passes()
    def test_classmethod_arg(self):
        class Capybara(object):
            @classmethod
            def hutia(cls):
                pass

            def tucotuco(self):
                self.hutia()

    @assert_passes()
    def test_staticmethod_arg(self):
        class Capybara(object):
            @staticmethod
            def hutia():
                pass

            def tucotuco(self):
                self.hutia()

    @assert_passes()
    def test_overloaded_staticmethod_definition(self):
        from typing_extensions import overload

        # staticmethod is generic over a hidden ParamSpec in stubs, so
        # decorating each overload with @staticmethod exercises ParamSpec
        # compatibility on callable generic arguments.
        class Capybara(object):
            @overload
            @staticmethod
            def hutia(x: int, /) -> int: ...

            @overload
            @staticmethod
            def hutia(x: str, /) -> str: ...

            @staticmethod
            def hutia(x: int | str, /) -> int | str:
                return x

        def caller() -> None:
            assert_type(Capybara.hutia(1), int)
            assert_type(Capybara.hutia("x"), str)

    @assert_passes()
    def test_staticmethod_bad_arg(self):
        class Capybara(object):
            @staticmethod
            def hutia():
                pass

            def tucotuco(self):
                self.hutia(1)  # E: incompatible_call

    @assert_passes()
    def test_typ_call(self):
        def run(elts):
            lst = [x for x in elts]
            assert_is_value(
                lst, SequenceValue(list, [(True, AnyValue(AnySource.generic_argument))])
            )
            lst()  # E: not_callable

    @assert_passes()
    def test_override__call__(self):
        from pycroscope.extensions import Exact

        class WithCall(object):
            def __call__(self, arg):
                return arg * 2

        def capybara(x):
            obj = WithCall()
            assert_type(obj, Exact[WithCall])
            assert_is_value(obj(x), AnyValue(AnySource.unannotated))

    @assert_passes()
    def test__call__annotated(self):
        from pycroscope.extensions import Exact

        class WithCall(object):
            def __call__(self, arg: int) -> int:
                return arg * 2

        def capybara(x: int):
            obj = WithCall()
            assert_type(obj, Exact[WithCall])
            assert_type(obj(x), int)
            obj("x")  # E: incompatible_argument

    @assert_passes()
    def test__call__starargs(self):
        from pycroscope.extensions import Exact

        class WithCall(object):
            def __call__(*args) -> int:  # E: method_first_arg
                return 42

        class WithWrongAnnotation(object):
            def __call__(*args: int) -> int:  # E: method_first_arg
                return 42

        def capybara(x: int):
            obj = WithCall()
            assert_type(obj, Exact[WithCall])
            assert_type(obj(x), int)
            assert_type(obj("x"), int)

            obj2 = WithWrongAnnotation()
            obj2(1)  # E: not_callable

    @assert_passes()
    def test_unbound_method(self):
        class Capybara(object):
            def hutia(self, x=None):
                pass

            def tucotuco(self):
                self.hutia(y=2)  # E: incompatible_call

    @assert_passes()
    def test_method_is_attribute(self):
        class Capybara(object):
            def __init__(self):
                self.tabs = self.tabs()

            def tabs(self):
                return []

            def hutia(self):
                self.tabs.append("hutia")  # E: undefined_attribute

    @assert_passes()
    def test_type_inference_for_type_call(self):
        from pycroscope.extensions import Exact

        def fn():
            capybara = int("3")
            assert_type(capybara, Exact[int])

    @assert_passes()
    def test_required_kwonly_args(self):
        from pycroscope.tests import takes_kwonly_argument

        def run():
            takes_kwonly_argument(1, kwonly_arg=True)

    @assert_passes()
    def test_missing_kwonly_arg(self):
        from pycroscope.tests import takes_kwonly_argument

        def run():
            takes_kwonly_argument(1)  # E: incompatible_call

    @assert_passes()
    def test_wrong_type_kwonly_arg(self):
        from pycroscope.tests import takes_kwonly_argument

        def run():
            takes_kwonly_argument(1, kwonly_arg="capybara")  # E: incompatible_argument

    @assert_passes()
    def test_wrong_variable_name_value(self):
        def fn(qid):
            pass

        def capybara(uid):
            fn(uid)  # E: incompatible_argument

    @assert_passes()
    def test_wrong_variable_name_value_in_attr(self):
        def fn(qid):
            pass

        class Capybara(object):
            def __init__(self, uid):
                self.uid = uid

            def get_it(self):
                return fn(self.uid)  # E: incompatible_argument

    @assert_passes()
    def test_wrong_variable_name_value_in_subscript(self):
        def fn(qid):
            pass

        def render_item(self, item):
            return fn(item["uid"])  # E: incompatible_argument

    @assert_passes()
    def test_kwargs(self):
        def fn(**kwargs):
            pass

        fn(uid=3)

    @assert_passes()
    def test_known_argspec(self):
        def run():
            getattr(False, 42)  # E: incompatible_argument

    @assert_passes()
    def test_wrong_getattr_args(self):
        def run(attr):
            getattr(False, int(attr))  # E: incompatible_argument

    @assert_passes()
    def test_kwonly_args(self):
        from pycroscope.tests import KeywordOnlyArguments

        def capybara():
            return KeywordOnlyArguments(kwonly_arg="hydrochoerus")

    @assert_passes()
    def test_kwonly_args_bad_kwarg(self):
        from pycroscope.tests import KeywordOnlyArguments

        class Capybara(KeywordOnlyArguments):
            def __init__(self):
                pass

        def run():
            Capybara(bad_kwarg="1")  # E: incompatible_call

    @assert_passes()
    def test_hasattr(self):
        from dataclasses import dataclass
        from typing import Any, cast
        from unittest.mock import ANY

        @dataclass
        class Quemisia(object):
            def gravis(self):
                if hasattr(self, "xaymaca"):
                    print(self.xaymaca)

        def now_it_has_it(o: object):
            o.xaymaca  # E: undefined_attribute
            if hasattr(o, "xaymaca"):
                print(o.xaymaca)

        def wrong_args():
            hasattr()  # E: incompatible_call

        def mistyped_args():
            hasattr(True, False)  # E: incompatible_argument

        # The result carries the narrowing constraint.
        inferred = AnnotatedValue(TypedValue(bool), [cast(Any, ANY)])

        def only_on_class(o: object):
            val = hasattr(o, "__qualname__")
            assert_is_value(val, inferred)

    @assert_passes()
    def test_keyword_only_args(self):
        from pycroscope.tests import KeywordOnlyArguments

        class Capybara(KeywordOnlyArguments):
            def __init__(self, neochoerus):
                pass

        def run():
            Capybara(hydrochoerus=None)  # E: incompatible_call

    @assert_passes()
    def test_correct_keyword_only_args(self):
        from pycroscope.tests import KeywordOnlyArguments

        class Capybara(KeywordOnlyArguments):
            def __init__(self, neochoerus):
                pass

        def run():
            # This fails at runtime, but pycroscope accepts it because of a special case
            # in pycroscope.test_config.get_constructor.
            Capybara(None, kwonly_arg="capybara")

    @assert_passes()
    def test_undefined_args(self):
        def fn(*args):
            return fn(*x)  # E: undefined_name

    @assert_passes()
    def test_undefined_kwargs(self):
        def fn(**kwargs):
            return fn(**x)  # E: undefined_name

    @assert_passes()
    def test_set__name__(self):
        import pycroscope.tests
        from pycroscope.extensions import Exact

        class A:
            def __init__(self) -> None:
                assert_type(self, A)

        A.__name__ = "B"
        A.__init__.__name__ = "B"

        def capybara():
            assert_type(A(), Exact[A])
            assert_type(
                pycroscope.tests.WhatIsMyName(), Exact[pycroscope.tests.WhatIsMyName]
            )

    @assert_passes()
    def test_star_args(self):
        from typing import Dict, Sequence

        def takes_args(*args: int) -> None:
            pass

        def takes_a_b(a: int, b: int) -> None:
            pass

        def capybara(
            ints: Sequence[int], strs: Sequence[str], d: Dict[str, int]
        ) -> None:
            takes_args(*1)  # E: incompatible_call
            takes_args(*("a",))  # E: incompatible_argument
            takes_args(*(1, 2))  # ok
            takes_args(1, 2)  # ok
            takes_args("a")  # E: incompatible_argument
            takes_args()  # ok
            takes_args(*ints)  # ok
            takes_args(*strs)  # E: incompatible_argument
            takes_args(args=3)  # E: incompatible_call

            takes_a_b(1, 2)  # ok
            takes_a_b(*(1, 2))  # ok
            takes_a_b(*(1, 2, 3))  # E: incompatible_call
            takes_a_b(1, 2, *ints)  # E: incompatible_call
            takes_a_b(*ints)  # ok
            takes_a_b(1, *ints)  # ok
            takes_a_b(1)  # E: incompatible_call
            takes_a_b()  # E: incompatible_call
            takes_a_b(1, 2, **d)  # E: incompatible_call
            takes_a_b(**d)  # ok

    @assert_passes()
    def test_unpack_merged_dict(self):
        from typing import Literal

        def takes(*, x: int) -> None: ...
        def one(key: Literal["x"]) -> None: ...
        def two(first: Literal["x"], second: Literal["y"]) -> None: ...

        def pair(a: str, b: str) -> None: ...

        def check(a: str, b: str) -> None:
            good = {**{"x": "old"}, **{"x": 1}}
            bad = {**{"x": 1}, **{"x": "bad"}}
            takes(**good)
            takes(**bad)  # E: incompatible_argument
            one(*good)
            two(*{**{"x": 1, "y": 2}, **{"x": 3}})
            pair(*{a: 1, b: 2})
            takes(**{"x": 1}, **{"x": 2})  # E: incompatible_call

    @assert_passes()
    def test_unpack_merged_dict_optional_keys(self):
        from typing import Literal

        from typing_extensions import TypedDict

        class Strings(TypedDict, total=False, closed=True):
            x: str

        class Ints(TypedDict, total=False, closed=True):
            x: int

        def requires_x(*, x: int) -> None: ...
        def accepts_x(*, x: int = 0) -> None: ...
        def both(*, x: int, y: int) -> None: ...

        def check(s: Strings, i: Ints, key: Literal["x", "y"]) -> None:
            requires_x(**{**s, "x": 1})
            requires_x(**{"x": 1, **i})
            requires_x(**{"x": 1, **s})  # E: incompatible_argument
            requires_x(**{"x": "old", **i})  # E: incompatible_argument
            requires_x(**{**i, **i})  # E: incompatible_call
            accepts_x(**{**i, **s})  # E: incompatible_argument
            accepts_x(**{**s, **i})  # E: incompatible_argument
            both(**{key: "old", **{"x": 1, "y": 2}})
            both(**{**{"x": 1, "y": 2}, key: 3})

    @assert_passes()
    def test_star_kwargs(self):
        from typing import Any, Dict, Sequence

        from typing_extensions import NotRequired, TypedDict

        def takes_ab(a: int, b: str = "") -> None:
            pass

        class TD1(TypedDict, closed=True):
            a: int
            b: NotRequired[str]

        class TD2(TypedDict, closed=True):
            a: NotRequired[int]
            b: str

        def capybara(
            good_dict: Dict[str, Any],
            bad_dict: Dict[str, int],
            very_bad_dict: Dict[int, str],
            any_dict: Dict[Any, Any],
            anys: Sequence[Any],
            td1: TD1,
            td2: TD2,
            cond: Any,
        ) -> None:
            takes_ab(**{"a": 1})  # ok
            takes_ab(**{"b": ""})  # E: incompatible_call
            takes_ab(**good_dict)  # ok
            takes_ab(**bad_dict)  # E: incompatible_argument
            takes_ab(**("not", "a", "dict"))  # E: incompatible_call
            takes_ab(**very_bad_dict)  # E: incompatible_call
            takes_ab(**any_dict)  # ok
            takes_ab(**{1: ""})  # E: incompatible_call
            takes_ab(**td1)  # ok
            takes_ab(**td2)  # E: incompatible_call
            td1_or_2 = td1 if cond else td2
            takes_ab(**td1_or_2)  # E: incompatible_call
            td1_or_good = td1 if cond else good_dict
            takes_ab(**td1_or_good)  # ok
            takes_ab(**{"a": 1})  # ok
            takes_ab(**{"a": cond})  # ok
            takes_ab(**{cond: cond})  # ok
            takes_ab(**{"a": 1, cond: ""})  # ok
            takes_ab(**good_dict, **any_dict)  # ok
            takes_ab(**{"b": ""})  # E: incompatible_call
            bad_div_or_good = {"b": ""} if cond else good_dict
            # TODO ideally this should error, because if we take the {"b": ""}
            # branch we're missing a required arg.
            takes_ab(**bad_div_or_good)

            takes_ab(a=3, **td1)  # E: incompatible_call
            takes_ab(**{"a": 3}, **td1)  # E: incompatible_call
            takes_ab(**{"a": 3}, **{"b": ""})  # ok

            takes_ab(1, a=1)  # E: incompatible_call
            takes_ab(*anys, a=1)  # E: incompatible_call

    @assert_passes()
    def test_union_key(self):
        def many_args(a: int = 0, b: int = 1, c: int = 2) -> None:
            pass

        def capybara(arg):
            kwargs = {key: 1 for key in ("a", "b", "c")}
            many_args(**kwargs)  # ok
            bad_kwargs = {key: 1 for key in ("a", "b", "c", "d")}
            many_args(**bad_kwargs)  # E: incompatible_call

            div = {}
            for key in ("a", "b", "c"):
                div[key] = 1
            many_args(**div)  # ok
            div["d"] = 3
            many_args(**div)  # E: incompatible_call

            known_int_kwargs = {i: i for i in (1, 2, 3)}
            many_args(**known_int_kwargs)  # E: incompatible_call
            typed_int_kwargs = {int(x): 1 for x in arg}
            many_args(**typed_int_kwargs)  # E: incompatible_call

    @assert_passes()
    def test_pos_only(self):
        from typing import Sequence

        def pos_only(pos: int, /) -> None:
            pass

        def capybara(ints: Sequence[int], strs: Sequence[str]) -> None:
            pos_only(1)
            pos_only(*ints)
            pos_only(*strs)  # E: incompatible_argument
            pos_only(pos=1)  # E: incompatible_call
            pos_only()  # E: incompatible_call
            pos_only(1, 2)  # E: incompatible_call

    @assert_passes()
    def test_kw_only(self):
        from typing_extensions import NotRequired, TypedDict

        class TD(TypedDict, closed=True):
            a: int
            b: NotRequired[str]

        class BadTD(TypedDict, closed=True):
            a: NotRequired[int]
            b: NotRequired[str]

        def kwonly(*, a: int, b: str = "") -> None:
            pass

        def capybara(td: TD, bad_td: BadTD) -> None:
            kwonly(1)  # E: incompatible_call
            kwonly()  # E: incompatible_call
            kwonly(a=1)  # ok
            kwonly(b="")  # E: incompatible_call
            kwonly(a=1, b="")  # ok
            kwonly(**td)  # ok
            kwonly(**bad_td)  # E: incompatible_call


class TestAllowCall(TestNameCheckVisitorBase):
    @assert_passes()
    def test_encode_decode(self):
        from typing_extensions import Literal

        def capybara():
            s = "x"
            b = b"x"
            assert_type(s.encode("ascii"), Literal[b"x"])
            assert_type(b.decode("ascii"), Literal["x"])

            s.encode("not an encoding")  # E: incompatible_call

    @assert_passes()
    def test_annotated_known(self):
        from typing_extensions import Annotated, Literal

        from pycroscope.extensions import LiteralOnly

        def capybara():
            encoding: Annotated[Literal["ascii"], LiteralOnly()] = "ascii"

            s = "x"
            assert_type(s.encode(encoding), Literal[b"x"])


class TestOverload(TestNameCheckVisitorBase):
    @assert_passes()
    def test_overloaded_impl(self):
        from pycroscope.tests import overloaded

        def capybara():
            assert_type(overloaded(), int)
            assert_type(overloaded("x"), str)
            overloaded(1)  # E: incompatible_argument
            overloaded("x", "y")  # E: incompatible_call

    @assert_passes()
    def test_pycroscope_extensions(self):
        from typing import Union

        from pycroscope.extensions import overload

        @overload
        def overloaded() -> int:
            raise NotImplementedError

        @overload
        def overloaded(x: str, /) -> str:
            raise NotImplementedError

        def overloaded(*args: str) -> Union[int, str]:
            if not args:
                return 0
            elif len(args) == 1:
                return args[0]
            else:
                raise TypeError("too many arguments")

        def capybara():
            assert_type(overloaded(), int)
            assert_type(overloaded("x"), str)
            overloaded(1)  # E: incompatible_argument
            overloaded("a", "b")  # E: incompatible_call

    @assert_passes()
    def test_typing_extensions(self):
        from typing import Union

        from typing_extensions import overload

        @overload
        def overloaded() -> int:
            raise NotImplementedError

        @overload
        def overloaded(x: str, /) -> str:
            raise NotImplementedError

        def overloaded(*args: str) -> Union[int, str]:
            if not args:
                return 0
            elif len(args) == 1:
                return args[0]
            else:
                raise TypeError("too many arguments")

        def capybara():
            assert_type(overloaded(), int)
            assert_type(overloaded("x"), str)
            overloaded(1)  # E: incompatible_argument
            overloaded("a", "b")  # E: incompatible_call

    @assert_passes()
    def test_overload_decomposes_non_union_argument(self):
        from typing import Literal, overload

        @overload
        def overloaded(x: Literal[True], /) -> Literal["a"]: ...

        @overload
        def overloaded(x: Literal[False], /) -> Literal["b"]: ...

        def overloaded(x: bool, /) -> str:
            return "a"

        def capybara(v: bool):
            assert_type(overloaded(v), Literal["a", "b"])

    @assert_passes(run_in_both_module_modes=True)
    def test_overload_with_bounded_typevar_and_union(self):
        from typing import TypeVar, overload

        from typing_extensions import assert_type

        T = TypeVar("T", bound=int)

        @overload
        def f(x: T) -> T: ...

        @overload
        def f(x: str) -> str: ...

        def f(x: int | str) -> int | str:
            return x

        def check(x: int | str, y: bool | str, bad: int | bytes) -> None:
            assert_type(f(x), int | str)
            assert_type(f(x=y), bool | str)
            f(bad)  # E: incompatible_argument

    @assert_passes(run_in_both_module_modes=True)
    def test_overload_with_union_alias(self):
        from typing import TypeAlias, overload

        from typing_extensions import assert_type

        U: TypeAlias = int | str
        Bad: TypeAlias = int | bytes

        @overload
        def f(x: int) -> int: ...

        @overload
        def f(x: str) -> str: ...

        def f(x: int | str) -> int | str:
            return x

        def check(x: U, bad: Bad) -> None:
            assert_type(f(x), int | str)
            f(bad)  # E: incompatible_argument

    @assert_passes(run_in_both_module_modes=True)
    def test_constrained_typevar_with_union_alias(self):
        from typing import TypeAlias, TypeVar, overload

        from typing_extensions import assert_type

        T = TypeVar("T", int, str)
        U: TypeAlias = int | str

        def identity(x: T) -> T:
            return x

        @overload
        def pair(x: T, y: T) -> T: ...

        @overload
        def pair(x: bytes, y: bytes) -> bytes: ...

        def pair(x, y):
            return x

        def check(x: U, y: int | bytes) -> None:
            assert_type(identity(x), int | str)
            pair(x, y)  # E: incompatible_argument

    @assert_passes()
    def test_overloaded_stub_implementation_missing_return(self):
        from typing import overload

        @overload
        def overloaded(x: int, /) -> int: ...

        @overload
        def overloaded(x: str, /) -> str: ...

        def overloaded(x: int | str, /) -> int | str:  # E: missing_return
            pass

    @assert_passes()
    def test_inconsistent_implementation(self):
        from typing import overload

        @overload
        def return_type(x: int) -> int: ...

        @overload
        def return_type(x: str) -> str:  # E: inconsistent_overload
            ...

        def return_type(x: int | str) -> int:
            return 1

        @overload
        def parameter_type(x: int) -> int: ...

        @overload
        def parameter_type(x: str) -> str:  # E: inconsistent_overload
            ...

        def parameter_type(x: int) -> int | str:
            return 1

    @assert_passes()
    def test_invalid_overload_block_shapes(self):
        from typing import overload

        @overload
        def single(x: int) -> int: ...  # E: invalid_overload

        def single(x: int) -> int:
            return x

        @overload
        def missing_impl(x: int) -> int: ...  # E: invalid_overload

        @overload
        def missing_impl(x: str) -> str: ...

    @assert_passes()
    def test_inconsistent_overload_method_kinds(self):
        from typing import overload

        class MixedOverloadKinds:
            @overload
            @staticmethod
            def same_name(x: int) -> int: ...  # E: invalid_overload

            @overload
            @classmethod
            def same_name(cls, x: str) -> str: ...

            @classmethod
            def same_name(cls, x: int | str) -> int | str:
                return x

        class BadImplementationKind:
            @overload
            @staticmethod
            def same_name(x: int) -> int: ...

            @overload
            @staticmethod
            def same_name(x: str) -> str: ...

            @classmethod
            def same_name(cls, x: int | str) -> int | str:  # E: invalid_overload
                return x

    @assert_passes()
    def test_overload_final_and_override_placement(self):
        from typing import Protocol, final, overload

        from typing_extensions import override

        class BadPlacement:
            @overload
            @final
            def with_final(self, x: int) -> int: ...  # E: invalid_final

            @overload
            def with_final(self, x: str) -> str: ...

            def with_final(self, x: int | str) -> int | str:
                return x

            @overload
            @override
            def with_override(self, x: int) -> int: ...  # E: invalid_override_decorator

            @overload
            def with_override(self, x: str) -> str: ...

            def with_override(self, x: int | str) -> int | str:
                return x

        class BadProtocolPlacement(Protocol):
            @overload
            def proto_override(self, x: int) -> int: ...

            @overload
            @override
            # E: invalid_override_decorator
            def proto_override(self, x: str) -> str: ...

    @assert_passes()
    def test_overload_final_and_override_placement_without_implementation(self):
        from typing import final, overload

        from typing_extensions import override

        class MissingImplFinal:
            @overload
            @final
            def only_first_final(  # E: invalid_overload  # E: invalid_final
                self, x: int
            ) -> int: ...

            @overload
            @final
            def only_first_final(self, x: str) -> str: ...  # E: invalid_final

        class Base:
            def only_first_override(self, x: object) -> object:
                return x

        class MissingImplOverride(Base):
            @overload
            @override
            def only_first_override(self, x: bytes) -> bytes: ...  # E: invalid_overload

            @overload
            @override
            def only_first_override(  # E: invalid_override_decorator
                self, x: bool
            ) -> bool: ...

    @assert_passes()
    def test_overload_missing_implementation_preserves_dataclass_transform_info(self):
        from typing import Callable, TypeVar, overload

        from typing_extensions import dataclass_transform

        T = TypeVar("T")

        @overload
        @dataclass_transform(kw_only_default=True)
        def model(cls: T) -> T: ...  # E: invalid_overload

        @overload
        def model(*, kw_only: bool = True) -> Callable[[T], T]: ...

    @assert_passes()
    def test_overload_block_with_signatureless_decorated_stubs(self):
        from typing import overload

        def erase_signature(fn: object) -> int:
            return 1

        @overload
        @erase_signature
        def f(x: int) -> int: ...

        @overload
        @erase_signature
        def f(x: str) -> str: ...

        def f(x: int | str) -> int | str:
            return x

        print(f(1), f("x"))

    @assert_passes()
    def test_overload_block_with_union_callable_decorated_stubs(self):
        from typing import Callable, cast, overload

        def preserve_as_union(
            fn: object,
        ) -> Callable[[int], int] | Callable[[str], str]:
            return cast(Callable[[int], int] | Callable[[str], str], fn)

        @overload
        @preserve_as_union
        def f(x: int) -> int: ...

        @overload
        @preserve_as_union
        def f(x: str) -> str: ...

        def f(x: int | str) -> int | str:
            return x

        print(f(1), f("x"))

    @assert_passes()
    def test_overload_block_skips_signatureless_stub_in_consistency_check(self):
        from typing import overload

        def erase_signature(fn: object) -> int:
            return 1

        @overload
        @erase_signature
        def f(x: int) -> int: ...

        @overload
        def f(x: str) -> str: ...

        def f(x: int | str) -> int | str:
            return x

        print(f("x"))

    @assert_passes()
    def test_overload_block_with_protocol_callable_decorated_stubs(self):
        from typing import Protocol, cast, overload

        class OverloadedDecoratorResult(Protocol):
            @overload
            def __call__(self, x: int) -> int: ...

            @overload
            def __call__(self, x: str) -> str: ...

        def preserve_as_protocol(fn: object) -> OverloadedDecoratorResult:
            return cast(OverloadedDecoratorResult, fn)

        @overload
        @preserve_as_protocol
        def f(x: int) -> int: ...

        @overload
        @preserve_as_protocol
        def f(x: str) -> str: ...

        def f(x: int | str) -> int | str:
            return x

        print(f(1), f("x"))

    @assert_passes()
    def test_missing_protocol_decorated_overload_block_materializes(self):
        from typing import Protocol, cast, overload

        class OverloadedDecoratorResult(Protocol):
            @overload
            def __call__(self, x: int) -> int: ...

            @overload
            def __call__(self, x: str) -> str: ...

        def preserve_as_protocol(fn: object) -> OverloadedDecoratorResult:
            return cast(OverloadedDecoratorResult, fn)

        @overload
        @preserve_as_protocol
        def bad(x: int) -> int: ...  # E: invalid_overload

        @overload
        @preserve_as_protocol
        def bad(x: str) -> str: ...

        def other(x: bytes) -> bytes:
            return x

        print(other(b"x"))

    @assert_passes()
    def test_protocol_overload_materializes_call_signature(self):
        from typing import Protocol, overload

        from typing_extensions import assert_type

        class P(Protocol):
            @overload
            def f(self, x: int, /) -> int: ...

            @overload
            def f(self, x: str, /) -> str: ...

        class C:
            def f(self, x: int | str, /) -> int | str:
                return x

        def use(p: P) -> None:
            assert_type(p.f(1), int)
            assert_type(p.f("x"), str)

        use(C())  # E: incompatible_argument

    @assert_passes()
    def test_missing_overload_impl_flushed_by_next_function(self):
        from typing import overload

        from typing_extensions import assert_type

        @overload
        def bad(x: int) -> int: ...  # E: invalid_overload

        @overload
        def bad(x: str) -> str: ...

        def other(x: bytes) -> bytes:
            return x

        assert_type(other(b"x"), bytes)

    @assert_passes()
    def test_missing_overload_impl_flushed_by_next_overload_block(self):
        from typing import overload

        from typing_extensions import assert_type

        @overload
        def bad(x: int) -> int: ...  # E: invalid_overload

        @overload
        def bad(x: str) -> str: ...

        @overload
        def good(x: int) -> int: ...

        @overload
        def good(x: str) -> str: ...

        def good(x: int | str) -> int | str:
            return x

        assert_type(good(1), int)
        assert_type(good("x"), str)

    @assert_passes()
    def test_abstract_overload_block_without_impl(self):
        from abc import ABC, abstractmethod
        from typing import overload

        from typing_extensions import assert_type

        class Base(ABC):
            @overload
            @abstractmethod
            def f(self, x: int, /) -> int: ...

            @overload
            @abstractmethod
            def f(self, x: str, /) -> str: ...

        class Child(Base):
            def f(self, x: int | str, /) -> int | str:  # E: incompatible_override
                return x

        def use(c: Child) -> None:
            assert_type(c.f(1), int | str)
            assert_type(c.f("x"), int | str)

    @assert_passes()
    def test_protocol_override_on_first_overload_only(self):
        from typing import Protocol, overload

        from typing_extensions import override

        class Base(Protocol):
            @overload
            def f(self, x: int) -> int: ...

            @overload
            def f(self, x: str) -> str: ...

        class Child(Base, Protocol):
            @overload
            @override
            def f(self, x: int) -> int: ...

            @overload
            def f(self, x: str) -> str: ...

    @assert_passes()
    def test_protocol_overload_final_and_override_must_appear_first(self):
        from typing import Protocol, final, overload

        from typing_extensions import override

        class BadFinalProtocol(Protocol):
            @overload
            def method(self, x: int) -> int: ...

            @overload
            @final
            def method(self, x: str) -> str: ...  # E: invalid_final

        class BadOverrideProtocol(Protocol):
            @overload
            def method(self, x: int) -> int: ...

            @overload
            @override
            def method(self, x: str) -> str: ...  # E: invalid_override_decorator

    @assert_passes()
    def test_consistency_with_transforms(self):
        from typing import Callable, Coroutine, overload

        @overload
        def returns_coroutine(x: int) -> Coroutine[None, None, int]: ...

        @overload
        async def returns_coroutine(x: str) -> str: ...

        async def returns_coroutine(x: int | str) -> int | str:
            return 1

        @overload
        async def returns_coroutine_2(x: int) -> int: ...

        @overload
        async def returns_coroutine_2(x: str) -> str: ...

        def returns_coroutine_2(x: int | str) -> Coroutine[None, None, int | str]:
            return _wrapped(x)

        async def _wrapped(x: int | str) -> int | str:
            return 2

        def _deco_1(f: Callable) -> Callable[[int], int]:
            def wrapped(_x: int, /) -> int:
                return 1

            return wrapped

        def _deco_2(f: Callable) -> Callable[[int | str], int | str]:
            def wrapped(_x: int | str, /) -> int | str:
                return 1

            return wrapped

        @overload
        @_deco_1
        def decorated() -> None: ...

        @overload
        def decorated(x: str, /) -> str: ...

        @_deco_2
        def decorated(y: bytes, z: bytes) -> bytes:
            return b""

    @assert_passes()
    def test_list_any(self):
        from typing import Any, List, Union

        from typing_extensions import Literal

        from pycroscope.extensions import overload

        @overload
        def overloaded(lst: List[str]) -> Literal[2]:
            pass

        @overload
        def overloaded(lst: List[int]) -> Literal[3]:
            pass

        def overloaded(lst: List[Any]) -> int:
            raise NotImplementedError

        def capybara(
            unannotated,
            list_union: List[Union[int, str]],
            union_list: Union[List[int], List[str]],
            explicit: Any,
        ):
            assert_type(overloaded(["x"]), Literal[2])
            assert_type(overloaded([1]), Literal[3])
            val = overloaded([])  # pyright and mypy: Literal[2]
            assert_is_value(val, AnyValue(AnySource.multiple_overload_matches))
            val2 = overloaded([unannotated])  # pyright: Literal[2], mypy: Any
            assert_is_value(val2, AnyValue(AnySource.multiple_overload_matches))
            val3 = overloaded(unannotated)  # pyright: Literal[2], mypy: Any
            assert_is_value(val3, AnyValue(AnySource.multiple_overload_matches))
            # pyright: Unknown, mypy: Literal[2]
            val4 = overloaded(list_union)  # E: incompatible_argument
            assert_is_value(val4, AnyValue(AnySource.error))
            val5 = overloaded(union_list)  # pyright and mypy: Literal[2, 3]
            assert_type(val5, Literal[2, 3])
            val6 = overloaded(explicit)  # pyright: Literal[2], mypy: Any
            assert_is_value(val6, AnyValue(AnySource.multiple_overload_matches))

    @assert_passes()
    def test_any_and_union(self):
        from typing import Any, Union

        from typing_extensions import Literal

        from pycroscope.extensions import overload

        @overload
        def overloaded1(x: Any, y: str) -> Literal[2]:
            pass

        @overload
        def overloaded1(x: str, y: int) -> Literal[3]:
            pass

        def overloaded1(x: object, y: object) -> Literal[2, 3]:
            raise NotImplementedError

        @overload
        def overloaded2(x: object, y: str) -> Literal[2]:
            pass

        @overload
        def overloaded2(x: str, y: int) -> Literal[3]:
            pass

        def overloaded2(x: object, y: object) -> Literal[2, 3]:
            raise NotImplementedError

        def capybara(
            unannotated,
            int_or_str: Union[int, str],
            int_or_str_or_float: Union[int, str, float],
        ):
            val1 = overloaded1(unannotated, int_or_str)
            assert_is_value(val1, AnyValue(AnySource.multiple_overload_matches))
            val2 = overloaded2(unannotated, int_or_str)
            assert_is_value(val2, AnyValue(AnySource.multiple_overload_matches))
            val3 = overloaded2("x", int_or_str_or_float)  # E: incompatible_argument
            assert_is_value(val3, AnyValue(AnySource.error))

    @assert_passes()
    def test_same_return(self):
        from typing import Any

        from typing_extensions import Literal

        from pycroscope.extensions import overload

        @overload
        def overloaded1(x: Any, y: str) -> Literal[2]:
            pass

        @overload
        def overloaded1(x: str, y: int) -> Literal[2]:
            pass

        def overloaded1(x: object, y: object) -> Literal[2]:
            raise NotImplementedError

        def capybara(x, y):
            # If multiple overloads match but have the same return type,
            # don't fall back to Any. This comes up in practice with str.__new__
            # in typeshed.
            assert_type(overloaded1(x, y), Literal[2])

    @assert_passes()
    def test_nested_class(self):
        from pycroscope.extensions import Exact

        class Outer:
            class Inner:
                pass

        def capybara():
            assert_type(Outer.Inner(), Exact[Outer.Inner])

    @assert_passes()
    def test_typeshed_overload(self):
        class SupportsWrite:
            def write(self, s: str) -> None:
                pass

        class SupportsWriteAndFlush(SupportsWrite):
            def flush(self) -> None:
                pass

        def capybara():
            print()  # ok
            print("x", file=SupportsWrite())
            print("x", file=SupportsWrite(), flush=True)  # E: incompatible_argument
            print("x", file=SupportsWriteAndFlush(), flush=True)
            print("x", file=SupportsWriteAndFlush())
            print("x", file="not a file")  # E: incompatible_argument

        def pacarana(f: float):
            # https://github.com/python/cpython/issues/120080
            assert isinstance(f, float)
            assert_type(f.__round__(), int)
            assert_type(f.__round__(None), int)
            f.__round__(ndigits=None)  # E: incompatible_call
            assert_type(f.__round__(1), float | int)

    @assert_passes()
    def test_runtime(self):
        from pycroscope.extensions import overload as extension_overload
        from pycroscope.extensions import patch_typing_overload

        patch_typing_overload()
        from typing import overload

        assert overload is extension_overload, (overload, extension_overload)

        @overload
        def f(x: int) -> str:
            pass

        @overload
        def f(x: str) -> int:
            pass

        def f(x: object) -> object:
            raise NotImplementedError

        def capybara():
            assert_type(f(1), str)
            assert_type(f(""), int)

    @assert_passes()
    def test_bound_args_first(self):
        from pycroscope.extensions import overload

        @overload
        def f(x: int, y: str) -> None:
            pass

        @overload
        def f(x: int) -> int:
            pass

        @overload
        def f(x: str) -> str:
            pass

        def f(x: object, y: object = ...) -> object:
            raise NotImplementedError

        def capybara():
            f(1.0)  # E: incompatible_argument
            f(1, 1)  # E: incompatible_argument
            f(1, 1, 1)  # E: incompatible_call

    @assert_passes()
    def test_ellipsis_default(self):
        from pycroscope.extensions import assert_type

        def wrapper():
            from _pycroscope_tests.overloaded import func

            assert_type(func(1), int)
            assert_type(func(1, 1), int)
            assert_type(func("x"), float)

    @assert_passes()
    def test_overloaded_method(self):
        from pycroscope.extensions import assert_type, overload

        class Capybara:
            @overload
            def meth(self, x: int) -> str: ...

            @overload
            def meth(self, x: str) -> int: ...

            def meth(self, x: object) -> object:
                raise NotImplementedError

        cap = Capybara()

        def caller(inst: Capybara) -> None:
            assert_type(cap.meth(1), str)
            assert_type(cap.meth(""), int)

            assert_type(inst.meth(1), str)
            assert_type(inst.meth(""), int)


class TestSelfAnnotation(TestNameCheckVisitorBase):
    @assert_passes()
    def test_method(self):
        from typing import Generic, TypeVar

        from typing_extensions import assert_type

        T = TypeVar("T")

        class Capybara(Generic[T]):
            def method(self: "Capybara[int]") -> int:
                return 1

        def caller(ci: Capybara[int], cs: Capybara[str]):
            assert_type(ci.method(), int)
            cs.method()  # E: incompatible_argument

    @assert_passes()
    def test_property(self):
        from typing import Generic, TypeVar

        from typing_extensions import assert_type

        T = TypeVar("T")

        class Capybara(Generic[T]):
            @property
            def prop(self: "Capybara[int]") -> int:
                return 1

        def caller(ci: Capybara[int], cs: Capybara[str]):
            assert_type(ci.prop, int)
            cs.prop  # E: incompatible_argument


class TestUnpack(TestNameCheckVisitorBase):
    @assert_passes()
    def test_args(self):
        from typing import Tuple

        from typing_extensions import Unpack

        def f(*args: Unpack[Tuple[int, str]]) -> None:
            assert_is_value(
                args, make_simple_sequence(tuple, [TypedValue(int), TypedValue(str)])
            )

        def capybara():
            f(1, "x")
            f(1)  # E: incompatible_call
            f(1, 1)  # E: incompatible_argument

    @assert_passes()
    def test_kwargs(self):
        from typing_extensions import NotRequired, Required, TypedDict, Unpack

        class TD(TypedDict):
            a: NotRequired[int]
            b: Required[str]

        def capybara(**kwargs: Unpack[TD]):
            assert_is_value(
                kwargs,
                TypedDictValue(
                    {
                        "a": TypedDictEntry(TypedValue(int), required=False),
                        "b": TypedDictEntry(TypedValue(str)),
                    }
                ),
            )

        def caller():
            capybara(a=1, b="x")
            capybara(b="x")
            capybara()  # E: incompatible_call
            capybara(a="x", b="x")  # E: incompatible_argument
            capybara(a=1, b="x", c=3)  # E: incompatible_call

    @assert_passes(run_in_both_module_modes=True)
    def test_kwargs_forwarding_respects_closed_and_extra_items(self):
        from typing_extensions import Never, ReadOnly, TypedDict, Unpack

        class Open(TypedDict):
            name: str

        class ExplicitOpen(TypedDict, closed=False):
            name: str

        class Closed(TypedDict, closed=True):
            name: str

        class NeverExtra(TypedDict, extra_items=Never):
            name: str

        class ExtraInt(TypedDict, extra_items=int):
            name: str

        class ReadOnlyExtraInt(TypedDict, extra_items=ReadOnly[int]):
            name: str

        def exact(name: str) -> None: ...

        def object_tail(name: str, **kwargs: object) -> None: ...

        def int_tail(name: str, **kwargs: int) -> None: ...

        def str_tail(name: str, **kwargs: str) -> None: ...

        def optional_str(name: str, *, label: str = "", **kwargs: int) -> None: ...

        def optional_int(name: str, *, label: int = 0, **kwargs: int) -> None: ...

        def forward_open(**kwargs: Unpack[Open]) -> None:
            exact(**kwargs)  # E: incompatible_call
            object_tail(**kwargs)
            int_tail(**kwargs)  # E: incompatible_argument
            optional_str(**kwargs)  # E: incompatible_argument

        def forward_explicit_open(**kwargs: Unpack[ExplicitOpen]) -> None:
            exact(**kwargs)  # E: incompatible_call
            int_tail(**kwargs)  # E: incompatible_argument

        def forward_closed(**kwargs: Unpack[Closed]) -> None:
            exact(**kwargs)
            int_tail(**kwargs)

        def forward_never(**kwargs: Unpack[NeverExtra]) -> None:
            exact(**kwargs)
            int_tail(**kwargs)

        def forward_extra(**kwargs: Unpack[ExtraInt]) -> None:
            exact(**kwargs)  # E: incompatible_call
            object_tail(**kwargs)
            str_tail(**kwargs)  # E: incompatible_argument
            int_tail(**kwargs)
            optional_str(**kwargs)  # E: incompatible_argument
            optional_int(**kwargs)

        def forward_readonly_extra(**kwargs: Unpack[ReadOnlyExtraInt]) -> None:
            exact(**kwargs)  # E: incompatible_call
            object_tail(**kwargs)
            str_tail(**kwargs)  # E: incompatible_argument
            int_tail(**kwargs)
            optional_str(**kwargs)  # E: incompatible_argument
            optional_int(**kwargs)

        def direct(
            opened: Open,
            explicit_open: ExplicitOpen,
            closed: Closed,
            never: NeverExtra,
            extra: ExtraInt,
            readonly_extra: ReadOnlyExtraInt,
        ) -> None:
            exact(**opened)  # E: incompatible_call
            int_tail(**opened)  # E: incompatible_argument
            exact(**explicit_open)  # E: incompatible_call
            int_tail(**explicit_open)  # E: incompatible_argument
            exact(**closed)
            exact(**never)
            exact(**extra)  # E: incompatible_call
            object_tail(**extra)
            str_tail(**extra)  # E: incompatible_argument
            int_tail(**extra)
            optional_str(**extra)  # E: incompatible_argument
            exact(**readonly_extra)  # E: incompatible_call
            str_tail(**readonly_extra)  # E: incompatible_argument

        def union_calls(
            open_or_closed: Open | Closed,
            extra_or_closed: ExtraInt | Closed,
            open_or_extra: Open | ExtraInt,
        ) -> None:
            exact(**open_or_closed)  # E: incompatible_call
            int_tail(**open_or_closed)  # E: incompatible_argument
            exact(**extra_or_closed)  # E: incompatible_call
            object_tail(**extra_or_closed)
            int_tail(**extra_or_closed)
            exact(**open_or_extra)  # E: incompatible_call
            object_tail(**open_or_extra)
            int_tail(**open_or_extra)  # E: incompatible_argument

    @assert_passes(run_in_both_module_modes=True)
    def test_unpacking_into_open_typed_dict_kwargs(self):
        from typing import overload

        from typing_extensions import NotRequired, TypedDict, Unpack, assert_type

        class Open(TypedDict):
            name: str

        class Child(Open):
            rating: NotRequired[int]

        class Closed(TypedDict, closed=True):
            name: str

        class ExtraStr(TypedDict, extra_items=str):
            rating: NotRequired[int]

        def open_target(**kwargs: Unpack[Open]) -> None: ...

        def child_target(**kwargs: Unpack[Child]) -> None: ...

        def closed_target(**kwargs: Unpack[Closed]) -> None: ...

        def rating_target(*, rating: int = 0, **kwargs: str) -> None: ...

        def rating_required(*, rating: str, **kwargs: str) -> None: ...

        @overload
        def overloaded(tag: int, /, **kwargs: Unpack[Open]) -> int: ...
        @overload
        def overloaded(tag: str, /, **kwargs: Unpack[Closed]) -> str: ...
        def overloaded(tag: int | str, /, **kwargs: object) -> int | str:
            return tag

        def forward(opened: Open, child: Child, extra: ExtraStr) -> None:
            open_target(**opened)
            open_target(**child)
            open_target(**{"name": "movie", "rating": 5})
            open_target(name="movie", rating=5)  # E: incompatible_call
            child_target(**opened)  # E: incompatible_argument
            closed_target(**opened)  # E: incompatible_call
            rating_target(**extra)
            rating_required(**extra)  # E: incompatible_call
            assert_type(overloaded(1, **child), int)
            overloaded("", **opened)  # E: incompatible_call

        def union_forward(typed: Open | Child) -> None:
            open_target(**typed)
            child_target(**typed)  # E: incompatible_argument

    @assert_passes(run_in_both_module_modes=True)
    def test_callable_assignment_respects_closed_and_extra_items(self):
        from typing import Protocol

        from typing_extensions import Never, ReadOnly, TypedDict, Unpack

        class Open(TypedDict):
            name: str

        class ExplicitOpen(TypedDict, closed=False):
            name: str

        class Closed(TypedDict, closed=True):
            name: str

        class NeverExtra(TypedDict, extra_items=Never):
            name: str

        class ExtraInt(TypedDict, extra_items=int):
            name: str

        class ReadOnlyExtraInt(TypedDict, extra_items=ReadOnly[int]):
            name: str

        class AcceptsOpen(Protocol):
            def __call__(self, **kwargs: Unpack[Open]) -> None: ...

        class AcceptsExplicitOpen(Protocol):
            def __call__(self, **kwargs: Unpack[ExplicitOpen]) -> None: ...

        class AcceptsClosed(Protocol):
            def __call__(self, **kwargs: Unpack[Closed]) -> None: ...

        class AcceptsNever(Protocol):
            def __call__(self, **kwargs: Unpack[NeverExtra]) -> None: ...

        class AcceptsExtraInt(Protocol):
            def __call__(self, **kwargs: Unpack[ExtraInt]) -> None: ...

        class AcceptsReadOnlyExtraInt(Protocol):
            def __call__(self, **kwargs: Unpack[ReadOnlyExtraInt]) -> None: ...

        def exact(name: str) -> None: ...

        def object_tail(name: str, **kwargs: object) -> None: ...

        def int_tail(name: str, **kwargs: int) -> None: ...

        def str_tail(name: str, **kwargs: str) -> None: ...

        def optional_str(name: str, *, label: str = "", **kwargs: int) -> None: ...

        def optional_int(name: str, *, label: int = 0, **kwargs: int) -> None: ...

        open_exact: AcceptsOpen = exact  # E: incompatible_assignment
        open_object: AcceptsOpen = object_tail
        open_int: AcceptsOpen = int_tail  # E: incompatible_assignment
        explicit_open_exact: AcceptsExplicitOpen = exact  # E: incompatible_assignment
        explicit_open_object: AcceptsExplicitOpen = object_tail
        explicit_open_int: AcceptsExplicitOpen = int_tail  # E: incompatible_assignment
        closed_exact: AcceptsClosed = exact
        never_exact: AcceptsNever = exact
        extra_exact: AcceptsExtraInt = exact  # E: incompatible_assignment
        extra_object: AcceptsExtraInt = object_tail
        extra_int: AcceptsExtraInt = int_tail
        extra_str: AcceptsExtraInt = str_tail  # E: incompatible_assignment
        extra_optional_str: AcceptsExtraInt = optional_str  # E: incompatible_assignment
        extra_optional_int: AcceptsExtraInt = optional_int
        readonly_exact: AcceptsReadOnlyExtraInt = exact  # E: incompatible_assignment
        readonly_object: AcceptsReadOnlyExtraInt = object_tail
        readonly_int: AcceptsReadOnlyExtraInt = int_tail
        readonly_str: AcceptsReadOnlyExtraInt = str_tail  # E: incompatible_assignment

    @assert_passes()
    def test_invalid(self):
        from typing_extensions import Unpack

        def unpack_that_int(*args: Unpack[int]) -> None:  # E: invalid_annotation
            assert_is_value(args, AnyValue(AnySource.error))

        def bad_kwargs(**kwargs: Unpack[None]) -> None:  # E: invalid_annotation
            assert_is_value(kwargs, AnyValue(AnySource.error))

    @assert_passes()
    def test_kwargs_unpack_requires_concrete_typeddict(self):
        from typing import TypeVar

        from typing_extensions import TypedDict, Unpack

        class TD(TypedDict):
            v1: int

        T = TypeVar("T", bound=TD)

        def bad_kwargs(**kwargs: Unpack[T]) -> None:  # E: invalid_annotation
            ...

    @assert_passes()
    def test_kwargs_unpack_disallows_overlapping_parameters(self):
        from typing_extensions import NotRequired, Required, TypedDict, Unpack

        class TD(TypedDict):
            v1: Required[int]
            v2: NotRequired[str]

        def ok(v1: int, /, **kwargs: Unpack[TD]) -> None: ...

        def bad(v1: int, **kwargs: Unpack[TD]) -> None:  # E: invalid_annotation
            ...

        print(ok, bad)

    @assert_passes(run_in_both_module_modes=True)
    def test_kwargs_unpack_binds_shared_positional_only_name(self):
        from typing import Protocol

        from typing_extensions import TypedDict, Unpack

        Keywords = TypedDict("Keywords", {"x": str, "@0": int}, closed=True)

        def f(x: int, /, **kwargs: Unpack[Keywords]) -> None:
            pass

        def calls(kw: Keywords) -> None:
            f(1, x="keyword", **{"@0": 3})
            f(1, **kw)
            f(1, x=3, **{"@0": 3})  # E: incompatible_argument
            f(**kw)  # E: incompatible_call
            f("wrong", **kw)  # E: incompatible_argument

        class Good(Protocol):
            def __call__(self, value: int, /, **kwargs: Unpack[Keywords]) -> None: ...

        class Bad(Protocol):
            def __call__(self, **kwargs: Unpack[Keywords]) -> None: ...

        def assign() -> None:
            good: Good = f
            bad: Bad = f  # E: incompatible_assignment
            print(good, bad)

    @assert_passes()
    def test_paramspec_forwarding_preserves_args_and_kwargs_pair(self):
        from typing import Callable, ParamSpec, TypeVar

        P = ParamSpec("P")
        R = TypeVar("R")

        def passthrough(fn: Callable[P, R]) -> Callable[P, R]:
            def inner(*args: P.args, **kwargs: P.kwargs) -> R:
                return fn(*args, **kwargs)

            return inner

        def target(x: int, *, y: str) -> tuple[int, str]:
            return (x, y)

        wrapped = passthrough(target)

        def caller() -> None:
            wrapped(1, y="x")

    @assert_passes()
    def test_paramspec_forwarding_through_rebound_args_and_kwargs(self):
        from typing import Callable, TypeVar

        from typing_extensions import ParamSpec, assert_type

        P = ParamSpec("P")
        T = TypeVar("T")

        def apply(func: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
            rebound_args = args
            rebound_kwargs = kwargs
            return func(*rebound_args, **rebound_kwargs)

        def sample(x: int, *, y: str) -> str:
            return y * x

        def caller() -> None:
            assert_type(apply(sample, 2, y="a"), str)
            apply(sample, "x", y="a")  # E: incompatible_call

    @assert_passes()
    def test_paramspec_forwarding_rejects_mismatched_args_and_kwargs(self):
        from typing import Callable, ParamSpec, TypeVar

        P = ParamSpec("P")
        Q = ParamSpec("Q")
        R = TypeVar("R")

        def bad_forward(
            fn: Callable[P, R],
            *args: P.args,
            **kwargs: Q.kwargs,  # E: invalid_paramspec_usage
        ) -> R:
            return fn(*args, **kwargs)  # E: incompatible_call  # E: incompatible_call

    @assert_passes()
    def test_paramspec_definition_pairing_rules(self):
        from typing import ParamSpec

        P = ParamSpec("P")
        Q = ParamSpec("Q")

        def bad_only_kwargs(**kwargs: P.kwargs) -> None:  # E: invalid_paramspec_usage
            pass

        def bad_mismatched(
            *args: P.args,  # E: invalid_paramspec_usage
            **kwargs: Q.kwargs,  # E: invalid_paramspec_usage
        ) -> None:
            pass

        def bad_only_args(*args: P.args) -> None:  # E: invalid_paramspec_usage
            pass

        def bad_intervening(
            *args: P.args,  # E: invalid_paramspec_usage
            x: int,
            **kwargs: P.kwargs,  # E: invalid_paramspec_usage
        ) -> None:
            pass

    @skip_before((3, 11))
    def test_callable_typevartuple_rejects_suffix_mismatch(self):
        self.assert_passes("""
            from typing import Callable, TypeVar, TypeVarTuple

            Ts = TypeVarTuple("Ts")
            T = TypeVar("T")

            def accepts(cb: Callable[[int, *Ts, T], tuple[T, *Ts]]) -> None:
                pass

            def good(a: int, b: str, c: complex) -> tuple[complex, str]:
                raise NotImplementedError

            def bad(a: int, b: str, c: complex) -> tuple[str, complex]:
                raise NotImplementedError

            def capybara() -> None:
                accepts(good)
                accepts(bad)  # E: incompatible_call
            """)

    @assert_passes()
    def test_paramspec_components_conformance_paths(self):
        from typing import Any, Callable, Concatenate, ParamSpec

        P = ParamSpec("P")

        def puts_p_into_scope1(f: Callable[P, int]) -> None:
            def inner(*args: P.args, **kwargs: P.kwargs) -> None:
                pass

            def mixed_up(
                *args: P.kwargs,  # E: invalid_paramspec_usage
                **kwargs: P.args,  # E: invalid_paramspec_usage
            ) -> None:
                pass

            def misplaced1(x: P.args) -> None:  # E: invalid_paramspec_usage
                pass

            def bad_kwargs1(
                *args: P.args, **kwargs: P.args  # E: invalid_paramspec_usage
            ) -> None:
                pass

            def bad_kwargs2(
                *args: P.args, **kwargs: Any  # E: invalid_paramspec_usage
            ) -> None:
                pass

        def out_of_scope(
            *args: P.args,  # E: invalid_paramspec_usage
            **kwargs: P.kwargs,  # E: invalid_paramspec_usage
        ) -> None:
            pass

        def puts_p_into_scope2(f: Callable[P, int]) -> None:
            from typing import cast

            stored_args: P.args = cast(Any, None)  # E: invalid_paramspec_usage
            stored_kwargs: P.kwargs = cast(Any, None)  # E: invalid_paramspec_usage
            print(stored_args, stored_kwargs)

            def just_args(*args: P.args) -> None:  # E: invalid_paramspec_usage
                pass

            def just_kwargs(**kwargs: P.kwargs) -> None:  # E: invalid_paramspec_usage
                pass

        def add(f: Callable[P, int]) -> Callable[Concatenate[str, P], None]:
            def foo(s: str, *args: P.args, **kwargs: P.kwargs) -> None:
                pass

            def bar(
                *args: P.args, s: str, **kwargs: P.kwargs  # E: invalid_paramspec_usage
            ) -> None:
                pass

            return foo

    @skip_before((3, 11))
    def test_callable_typevartuple(self):
        self.assert_passes(
            """
            from typing import Callable, TypeVar, TypeVarTuple

            from typing_extensions import assert_type

            Ts = TypeVarTuple("Ts")
            T = TypeVar("T")

            def func2(f: Callable[[int, *Ts, T], tuple[T, *Ts]]) -> tuple[*Ts, T]:
                raise NotImplementedError

            def callback1(a: int, b: str, c: int, d: complex) -> tuple[complex, str, int]:
                raise NotImplementedError

            def callback2(a: int, d: str) -> tuple[str]:
                raise NotImplementedError

            def caller() -> None:
                assert_type(func2(callback1), tuple[str, int, complex])
                assert_type(func2(callback2), tuple[str])
            """,
            run_in_both_module_modes=True,
        )

    @skip_before((3, 11))
    def test_typevartuple_concat(self):
        self.assert_passes(
            """
            from typing import TypeVar, TypeVarTuple, assert_type

            Ts = TypeVarTuple("Ts")
            T = TypeVar("T")

            def prefix_tuple(x: T, y: tuple[*Ts]) -> tuple[T, *Ts]:
                raise NotImplementedError

            def caller(x: int, y: bool, z: str) -> None:
                result = prefix_tuple(x=x, y=(y, z))
                assert_type(result, tuple[int, bool, str])
            """,
            run_in_both_module_modes=True,
        )

    @skip_before((3, 11))
    def test_var_positional_typevartuple(self):
        self.assert_passes("""
            from typing import TypeVar, TypeVarTuple

            from typing_extensions import assert_type

            Ts = TypeVarTuple("Ts")
            T = TypeVar("T")

            def func3(*args: *tuple[int, *Ts, T]) -> tuple[T, *Ts]:
                raise NotImplementedError

            def caller() -> None:
                assert_type(func3(1, "", 3j, 3.4), tuple[float, str, complex])
            """)

    @skip_before((3, 11))
    def test_var_positional_typevartuple_args_to_tuple_and_suffix(self):
        self.assert_passes("""
            from typing import TypeVarTuple

            from typing_extensions import assert_type

            Ts = TypeVarTuple("Ts")

            class Env:
                ...

            def args_to_tuple(*args: *Ts) -> tuple[*Ts]:
                return args

            def exec_le(
                path: str, *args: *tuple[*Ts, Env], env: Env | None = None
            ) -> tuple[*Ts]:
                raise NotImplementedError

            def caller(x: int, y: str, env: Env) -> None:
                assert_type(args_to_tuple(), tuple[()])
                assert_type(args_to_tuple(x, y), tuple[int, str])
                assert_type(exec_le("", env), tuple[()])
                assert_type(exec_le(y, x, y, env), tuple[int, str])
            """)

    @skip_before((3, 11))
    def test_var_positional_typevartuple_import_failure(self):
        self.assert_passes(
            """
            from typing import TypeVar, TypeVarTuple, assert_type

            Ts = TypeVarTuple("Ts")
            T = TypeVar("T")

            def func3(*args: * tuple[int, *Ts, T]) -> tuple[T, *Ts]:
                raise NotImplementedError

            def caller() -> None:
                assert_type(
                    func3(1, "", 3j, 3.4),
                    tuple[float | int, str, complex | float | int],
                )
            """,
            run_in_both_module_modes=True,
        )

    @skip_before((3, 11))
    def test_var_positional_tuple_unpack_patterns(self):
        self.assert_passes("""
            from typing import TypeVarTuple

            from typing_extensions import assert_type

            Ts = TypeVarTuple("Ts")

            def func1(*args: *tuple[int, ...]) -> tuple[int, ...]:
                raise NotImplementedError

            def func2(
                *args: *tuple[int, *tuple[str, ...], str]
            ) -> tuple[int, *tuple[str, ...], str]:
                raise NotImplementedError

            def func3(*args: tuple[*Ts]) -> tuple[*Ts]:
                raise NotImplementedError

            def caller() -> None:
                assert_type(func1(), tuple[int, ...])
                assert_type(func1(1, 2, 3), tuple[int, ...])
                func2(1, "")
                func2(1, "", "", "")
                assert_type(func3((0,), (1,)), tuple[int])
                assert_type(func3((0,), ("1",)), tuple[int | str])
            """)

    @skip_before((3, 11))
    def test_var_positional_typevartuple_consistent_tuple_args(self):
        self.assert_passes("""
            from typing import TypeVarTuple, assert_type

            Ts = TypeVarTuple("Ts")

            def func4(*args: tuple[*Ts]) -> tuple[*Ts]:
                return args[0]

            assert_type(func4((0,), (1,)), tuple[int])  # OK
            func4((0,), (1, 2))  # E: incompatible_call
            assert_type(func4((0,), ("1",)), tuple[int | str])  # OK
            """)

    @skip_before((3, 11))
    def test_typevartuple_consistent_tuple_args_across_parameters(self):
        self.assert_passes("""
            from typing import TypeVarTuple, assert_type

            Ts = TypeVarTuple("Ts")

            def func5(arg1: tuple[*Ts], arg2: tuple[*Ts]) -> tuple[*Ts]:
                raise NotImplementedError

            def caller() -> None:
                assert_type(func5((0,), (1,)), tuple[int])  # OK
                assert_type(func5((0,), ("1",)), tuple[int | str])  # OK
                func5((0, 0), (1,))  # E: incompatible_call
            """)

    @skip_before((3, 11))
    def test_typevartuple_generic_class_static_fallback(self):
        self.assert_passes(
            """
            from pycroscope.extensions import Exact
            from typing import Generic, NewType, TypeVarTuple, assert_type

            Shape = TypeVarTuple("Shape")

            class Array(Generic[*Shape]):
                def __init__(self, shape: tuple[*Shape]):
                    self._shape: tuple[*Shape] = shape

            Height = NewType("Height", int)
            Width = NewType("Width", int)

            def multiply(x: Array[*Shape], y: Array[*Shape]) -> Array[*Shape]:
                raise NotImplementedError

            def check(x: Array[Height], z: Array[Height, Width]) -> None:
                assert_type(Array((Height(1), Width(2))), Exact[Array[Height, Width]])

                class Bad(Generic[Shape]):  # E: invalid_base
                    ...

                v_bad: Array[Height, Width] = Array((Height(1),))  # E: incompatible_assignment
                print(v_bad)
                assert_type(multiply(x, x), Array[Height])
                multiply(x, z)  # E: incompatible_call
            """,
            run_in_both_module_modes=True,
        )

    @skip_before((3, 11))
    def test_typevartuple_concat_generic_class(self):
        self.assert_passes("""
            from typing import Generic, NewType, TypeVarTuple, assert_type

            Height = NewType("Height", int)
            Width = NewType("Width", int)
            Batch = NewType("Batch", int)
            Channels = NewType("Channels", int)

            Shape = TypeVarTuple("Shape")

            class Array(Generic[*Shape]):
                ...

            def add_batch_axis(x: Array[*Shape]) -> Array[Batch, *Shape]:
                raise NotImplementedError

            def del_batch_axis(x: Array[Batch, *Shape]) -> Array[*Shape]:
                raise NotImplementedError

            def add_batch_channels(x: Array[*Shape]) -> Array[Batch, *Shape, Channels]:
                raise NotImplementedError

            def check(a: Array[Height, Width]) -> None:
                b = add_batch_axis(a)
                assert_type(b, Array[Batch, Height, Width])
                c = del_batch_axis(b)
                assert_type(c, Array[Height, Width])
                d = add_batch_channels(a)
                assert_type(d, Array[Batch, Height, Width, Channels])
            """)

    @skip_before((3, 11))
    def test_typevartuple_unpack_unbounded_tuple_generic_args(self):
        self.assert_passes(
            """
            from typing import Any, Generic, NewType, TypeVarTuple

            Height = NewType("Height", int)
            Width = NewType("Width", int)
            Batch = NewType("Batch", int)
            Channels = NewType("Channels", int)

            Ts = TypeVarTuple("Ts")

            class Array(Generic[*Ts]):
                ...

            def process_batch_channels(x: Array[Batch, *tuple[Any, ...], Channels]) -> None:
                ...

            def func3(
                x: Array[Batch, Height, Width, Channels],
                y: Array[Batch, Channels],
                z: Array[Batch],
            ) -> None:
                process_batch_channels(x)  # OK
                process_batch_channels(y)  # OK
                process_batch_channels(z)  # E: incompatible_argument

            Shape = TypeVarTuple("Shape")

            def expect_variadic_array(x: Array[Batch, *Shape]) -> None:
                ...

            def expect_precise_array(x: Array[Batch, Height, Width, Channels]) -> None:
                ...

            def func4(y: Array[*tuple[Any, ...]]) -> None:
                expect_variadic_array(y)  # OK
                expect_precise_array(y)  # OK
            """,
            run_in_both_module_modes=True,
        )


class TestTooManyPosArgs(TestNameCheckVisitorBase):
    def test_basic(self):
        self.assert_is_changed(
            """
            def f(a, b, c, d, e, f, g, h, i, j, k):
                pass

            def capybara():
                f(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
            """,
            """
            def f(a, b, c, d, e, f, g, h, i, j, k):
                pass

            def capybara():
                f(a=1, b=2, c=3, d=4, e=5, f=6, g=7, h=8, i=9, j=10, k=11)
            """,
        )

    def test_method(self):
        self.assert_is_changed(
            """
            class X:
                def f(self, a, b, c, d, e, f, g, h, i, j, k):
                    pass

            def capybara(x: X):
                x.f(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
            """,
            """
            class X:
                def f(self, a, b, c, d, e, f, g, h, i, j, k):
                    pass

            def capybara(x: X):
                x.f(a=1, b=2, c=3, d=4, e=5, f=6, g=7, h=8, i=9, j=10, k=11)
            """,
        )
