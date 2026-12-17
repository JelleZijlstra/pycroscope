# static analysis: ignore
from types import NoneType
from typing import TypeVar

from pycroscope.analysis_lib import override
from pycroscope.checker import Checker
from pycroscope.relations import Relation, has_relation, intersect_values, unite_multi
from pycroscope.test_name_check_visitor import TestNameCheckVisitorBase
from pycroscope.test_node_visitor import assert_passes, skip_before
from pycroscope.value import (
    AnySource,
    AnyValue,
    CanAssignError,
    GenericValue,
    KnownValue,
    LowerBound,
    MultiValuedValue,
    TypedValue,
    TypeVarParam,
    TypeVarValue,
    class_owner_from_key,
)


def test_string_backed_context_manager_protocol_specializes_before_runtime_cache() -> (
    None
):
    checker = Checker()
    left = GenericValue(
        class_owner_from_key("contextlib.AbstractContextManager"),
        [TypedValue(NoneType)],
    )

    enter = checker.get_attribute_from_value(left, "__enter__")
    exit_ = checker.get_attribute_from_value(left, "__exit__")

    assert str(enter) == "() -> NoneType"
    assert str(exit_).endswith("-> bool | None")


def test_string_backed_context_manager_protocol_accepts_override_without_cache() -> (
    None
):
    checker = Checker()
    left = GenericValue(
        class_owner_from_key("contextlib.AbstractContextManager"),
        [TypedValue(NoneType)],
    )

    assert has_relation(left, TypedValue(override), Relation.ASSIGNABLE, checker) == {}


def test_string_backed_generator_context_manager_inherits_typed_base_enter() -> None:
    checker = Checker()
    left = GenericValue(
        class_owner_from_key("contextlib._GeneratorContextManager"), [TypedValue(int)]
    )

    enter = checker.get_attribute_from_value(left, "__enter__")
    enter_sig = checker.signature_from_value(enter)

    assert str(enter_sig) == "() -> int"


def test_string_backed_async_generator_context_manager_inherits_typed_base_aenter() -> (
    None
):
    checker = Checker()
    left = GenericValue(
        class_owner_from_key("contextlib._AsyncGeneratorContextManager"),
        [KnownValue(None)],
    )

    aenter = checker.get_attribute_from_value(left, "__aenter__")
    aenter_sig = checker.signature_from_value(aenter)

    assert (
        str(aenter_sig)
        == "() -> collections.abc.Coroutine[Any[inference], Any[inference], None]"
    )


def test_unite_multi_removes_subtype_arms() -> None:
    checker = Checker()
    int_value = TypedValue(int)
    int_and_any = intersect_values(int_value, AnyValue(AnySource.explicit), checker)

    assert unite_multi([int_value, int_and_any], checker) == int_value


def test_any_is_subtype_of_object_only() -> None:
    checker = Checker()
    any_value = AnyValue(AnySource.explicit)

    assert has_relation(TypedValue(object), any_value, Relation.SUBTYPE, checker) == {}
    assert has_relation(TypedValue(int), any_value, Relation.SUBTYPE, checker) != {}


def test_unite_multi_keeps_incomparable_arms() -> None:
    checker = Checker()

    assert unite_multi([TypedValue(int), TypedValue(str)], checker) == MultiValuedValue(
        [TypedValue(int), TypedValue(str)]
    )


class TestRelations(TestNameCheckVisitorBase):
    @assert_passes()
    def test_mixed_input_sig_generic_relation_does_not_crash(self):
        from typing import Generic

        from typing_extensions import ParamSpec

        P = ParamSpec("P")

        class C(Generic[P]):
            pass

        def takes_int(x: C[[int]]) -> None:
            pass

        def g(x: C[P]) -> None:
            takes_int(x)  # E: incompatible_argument

    @assert_passes()
    def test_single_paramspec_list_and_flat_forms_are_equivalent(self):
        from typing import Generic

        from typing_extensions import ParamSpec, assert_type

        P = ParamSpec("P")

        class Z(Generic[P]):
            pass

        def takes_one_list(x: Z[[int]]) -> None:
            assert_type(x, Z[int])

        def takes_one_flat(x: Z[int]) -> None:
            assert_type(x, Z[[int]])

        def takes_two_list(x: Z[[int, str]]) -> None:
            assert_type(x, Z[int, str])

        def takes_two_flat(x: Z[int, str]) -> None:
            assert_type(x, Z[[int, str]])

        def capybara(
            one_list: Z[[int]],
            one_flat: Z[int],
            two_list: Z[[int, str]],
            two_flat: Z[int, str],
            paramspec: Z[P],
        ) -> None:
            takes_one_list(one_flat)
            takes_one_flat(one_list)
            takes_two_list(two_flat)
            takes_two_flat(two_list)
            takes_one_list(paramspec)  # E: incompatible_argument

    @assert_passes()
    def test_paramspec_after_typevar_uses_list_form(self):
        from typing import Generic, TypeVar

        from typing_extensions import ParamSpec

        T = TypeVar("T")
        P = ParamSpec("P")

        class X(Generic[T, P]):
            pass

        def takes_params(x: X[int, [int]]) -> None:
            pass

        def capybara(good: X[int, [int]], paramspec: X[int, P]) -> None:
            takes_params(good)
            takes_params(paramspec)  # E: incompatible_argument

    @assert_passes()
    def test_paramspec_specialization_requires_list_form_in_mixed_generics(self):
        from typing import Any, Callable, Concatenate, Generic, TypeVar, cast

        from typing_extensions import ParamSpec

        T = TypeVar("T")
        P = ParamSpec("P")

        class A(Generic[T, P]):
            f: Callable[P, int] = cast(Any, "")

        def capybara(
            ok_list: A[int, [int]],
            ok_paramspec: A[int, P],
            ok_concatenate: A[int, Concatenate[str, P]],
            ok_ellipsis: A[int, ...],
            bad_scalar: A[int, int],  # E: invalid_annotation
        ) -> None:
            print(ok_list, ok_paramspec, ok_concatenate, ok_ellipsis, bad_scalar)

    @assert_passes()
    def test_paramspec_specialization_applies_to_callable_attribute(self):
        from typing import Any, Callable, Generic, cast

        from typing_extensions import ParamSpec

        P = ParamSpec("P")

        class C(Generic[P]):
            f: Callable[P, int] = cast(Any, "")

        def takes_list_form(x: C[[int, str, bool]]) -> None:
            x.f(0, "", True)
            x.f("", "", True)  # E: incompatible_argument
            x.f(0, "", "")  # E: incompatible_argument

        def takes_flat_form(x: C[int, str, bool]) -> None:
            x.f(0, "", True)
            x.f("", "", True)  # E: incompatible_argument
            x.f(0, "", "")  # E: incompatible_argument

    @assert_passes()
    def test_paramspec_constructor_inference_matches_list_specialization(self):
        from typing import Callable, Generic, TypeVar

        from typing_extensions import ParamSpec, assert_type

        from pycroscope.extensions import Exact

        U = TypeVar("U")
        P = ParamSpec("P")

        class Y(Generic[U, P]):
            f: Callable[P, str]
            prop: U

            def __init__(self, f: Callable[P, str], prop: U) -> None:
                self.f = f
                self.prop = prop

        def callback_a(q: int, /) -> str:
            raise NotImplementedError

        def capybara(x: int) -> None:
            y1 = Y(callback_a, x)
            assert_type(y1, Exact[Y[int, [int]]])
            y2 = y1.f
            assert_type(y2, Callable[[int], str])

    @assert_passes()
    def test_paramspec_specialization_through_inherited_generic_bases(self):
        from typing import Any, Callable, Generic, TypeVar, cast

        from typing_extensions import ParamSpec

        T = TypeVar("T")
        P1 = ParamSpec("P1")
        P2 = ParamSpec("P2")

        class A(Generic[T, P1]):
            f: Callable[P1, int] = cast(Any, "")
            x: T = cast(Any, "")

        class B(A[T, P1], Generic[T, P1, P2]):
            g: Callable[P2, int] = cast(Any, "")
            x: T = cast(Any, "")

        def capybara(x: B[int, [int, bool], [str]]) -> None:
            x.f(0, True)
            x.f("", True)  # E: incompatible_argument
            x.g("x")
            x.g(0)  # E: incompatible_argument

    @assert_passes()
    def test_paramspec_concatenate_specialization_in_generic_class(self):
        from typing import Any, Callable, Concatenate, Generic, TypeVar, cast

        from typing_extensions import ParamSpec

        T = TypeVar("T")
        P1 = ParamSpec("P1")
        P2 = ParamSpec("P2")

        class A(Generic[T, P1]):
            f: Callable[P1, int] = cast(Any, "")
            x: T = cast(Any, "")

        def takes(x: A[int, Concatenate[int, P2]]) -> None:
            x.f(0, "x")

    @skip_before((3, 12))
    def test_unbounded_tuple_unions(self):
        self.assert_passes("""
            from typing import assert_type

            type Eq0 = tuple[()]
            type Eq1 = tuple[int]
            Ge0 = tuple[int, ...]
            type Ge1 = tuple[int, *Ge0]

            def capybara(eq0: Eq0, eq1: Eq1, ge0: Ge0, ge1: Ge1) -> None:
                eq0_ge1__eq0: Eq0 | Ge1 = eq0
                eq0_ge1__eq1: Eq0 | Ge1 = eq1
                eq0_ge1__ge0: Eq0 | Ge1 = ge0
                eq0_ge1__ge1: Eq0 | Ge1 = ge1
                print(eq0_ge1__eq0, eq0_ge1__eq1, eq0_ge1__ge0, eq0_ge1__ge1)

                assert_type(ge0, Eq0 | Ge1)
            """)

    @skip_before((3, 12))
    def test_union_inside_variadic_tuple(self):
        self.assert_passes("""
            Many = tuple[int | str, ...]
            type Triple = tuple[str, int, str] | tuple[str, str, str]
            type Homogeneous = (
                tuple[str, *tuple[int, ...], str] | tuple[str, *tuple[str, ...], str]
            )

            def triple(x: Triple) -> None: ...
            def homogeneous(x: Homogeneous) -> None: ...

            def variadic(x: tuple[str, *Many, str]) -> None:
                triple(x)  # E: incompatible_argument
                homogeneous(x)  # E: incompatible_argument

            def fixed(x: tuple[str, int | str, str]) -> None:
                triple(x)

            def suffix(x: tuple[str, *Many, int | str]) -> (
                tuple[str, *Many, int] | tuple[str, *Many, str]
            ):
                return x
            """)

    @assert_passes()
    def test_literal_tuple_equivalent_to_tuple_of_literals(self):
        from typing_extensions import Literal, assert_type

        def capybara(
            literal_tuple: Literal[(("x",),)], tuple_of_literals: tuple[Literal["x"]]
        ) -> None:
            assert_type(literal_tuple, tuple[Literal["x"]])
            assert_type(tuple_of_literals, Literal[(("x",),)])

    @assert_passes()
    def test_callable(self):
        from collections.abc import Callable as CCallable
        from typing import Callable as TCallable

        def capybara(x: TCallable[[int], str]) -> None:
            hutia(x)

        def hutia(x: CCallable[[int], str]) -> None:
            capybara(x)


class TestIntersections(TestNameCheckVisitorBase):
    @assert_passes(run_in_both_module_modes=True)
    def test_declared_and_implicit_final_intersections(self):
        from enum import Enum
        from typing import Protocol

        from typing_extensions import Never, assert_type, final

        from pycroscope.extensions import Intersection

        @final
        class Closed:
            pass

        class Open(Enum):
            pass

        class Color(Open):
            RED = 1

        class HasLabel(Protocol):
            label: str

        def check(
            closed: Intersection[Closed, HasLabel],
            color: Intersection[HasLabel, Color],
            extensible: Intersection[Open, HasLabel],
        ) -> None:
            assert_type(closed, Never)
            assert_type(color, Never)
            assert_type(extensible.label, str)

    @assert_passes(run_in_both_module_modes=True)
    def test_final_protocol_intersection(self):
        from typing import Literal, Protocol

        from typing_extensions import Never, assert_type

        from pycroscope.extensions import Intersection

        class StartsAtOne(Protocol):
            @property
            def start(self) -> Literal[1]: ...

        class Missing(Protocol):
            extra: str

        class Conflicting(Protocol):
            @property
            def start(self) -> str: ...

        def check(
            item: Intersection[range, StartsAtOne],
            reverse: Intersection[StartsAtOne, range],
            missing: Intersection[range, Missing],
            conflict: Intersection[Conflicting, range],
        ) -> None:
            assert_type(item.start, Literal[1])
            assert_type(reverse.start, Literal[1])
            match item:
                case range(start=start):
                    assert_type(start, Literal[1])
            assert_type(missing, Never)
            assert_type(conflict, Never)

    @assert_passes()
    def test_equivalence(self):
        from typing_extensions import Any, Literal, Never, assert_type

        from pycroscope.extensions import Intersection

        class A:
            x: Any

        class B:
            x: int

        def capybara(
            x: Intersection[Literal[1], Literal[2]], y: Intersection[A, B]
        ) -> None:
            assert_type(x, Never)

            assert_type(y, Intersection[A, B])
            assert_type(y.x, Intersection[int, Any])

    @assert_passes()
    def test_nested(self):
        from typing_extensions import Any, Literal, Never, assert_type

        from pycroscope.extensions import Intersection

        def func() -> None:
            class A:
                x: Any

            class B:
                x: int

            def capybara(
                x: Intersection[Literal[1], Literal[2]], y: Intersection[A, B]
            ) -> None:
                assert_type(x, Never)

                assert_type(y, Intersection[A, B])
                assert_type(y.x, Intersection[int, Any])

    @assert_passes()
    def test_nested_annotation_only_attribute(self):
        from typing_extensions import assert_type

        def func() -> None:
            class A:
                x: int

            a = A()
            assert_type(a.x, int)

    @assert_passes()
    def test_nested_protocol_with_annotation_only_member(self):
        from typing import Protocol

        def func() -> None:
            class P(Protocol):
                x: int

            class Good:
                x: int

            class Bad:
                pass

            def takes_p(arg: P) -> None:
                pass

            takes_p(Good())
            takes_p(Bad())  # E: incompatible_argument

    @assert_passes(run_in_both_module_modes=True)
    def test_tuple_intersections(self):
        from typing import Any, Generic, Protocol, TypeVar

        from typing_extensions import Never, assert_type

        from pycroscope.extensions import Intersection

        T = TypeVar("T")

        class Box(Generic[T]):
            value: T

        class Container:
            items: tuple[Box[Any], ...]

        class Pair(Protocol):
            @property
            def items(self) -> tuple[Box[str], Box[int]]: ...

        def check(
            pair: Intersection[Container, Pair],
            fixed: Intersection[tuple[int | str, bytes], tuple[str, bytes | float]],
            reverse: Intersection[tuple[str, int], tuple[Any, ...]],
            disjoint: Intersection[tuple[str, int], tuple[int, ...]],
            lengths: Intersection[tuple[int], tuple[int, int]],
            mixed: Intersection[tuple[int, ...], tuple[Any, int | str]],
        ) -> None:
            assert_type(
                pair.items,
                tuple[
                    Intersection[Box[str], Box[Any]], Intersection[Box[int], Box[Any]]
                ],
            )
            first, second = pair.items
            assert_type(first.value, Intersection[str, Any])
            assert_type(second.value, Intersection[int, Any])
            assert_type(fixed, tuple[str, bytes])
            assert_type(reverse, tuple[Intersection[str, Any], Intersection[int, Any]])
            assert_type(disjoint, Never)
            assert_type(lengths, Never)
            assert_type(mixed, tuple[Intersection[int, Any], int])
            assert_type(mixed[0], Intersection[int, Any])
            assert_type(mixed[1], int)

    @assert_passes(run_in_both_module_modes=True)
    def test_variadic_tuple_intersections(self):
        from typing import Any

        from typing_extensions import Never, Unpack, assert_type

        from pycroscope.extensions import Intersection

        Tail = tuple[Unpack[tuple[str, ...]], int]

        def check(
            empty: Intersection[Tail, tuple[int | bytes]],
            one: Intersection[tuple[str | int, int | str], Tail],
            many: Intersection[Tail, tuple[object, Any, int | str]],
            short: Intersection[Tail, tuple[()]],
            wrong_end: Intersection[tuple[str, str], Tail],
            middle: Intersection[
                tuple[bytes, Unpack[tuple[str, ...]], int],
                tuple[object, str | int, object, int | str],
            ],
        ) -> None:
            assert_type(empty, tuple[int])
            assert_type(one, tuple[str, int])
            assert_type(many, tuple[str, Intersection[str, Any], int])
            assert_type(short, Never)
            assert_type(wrong_end, Never)
            assert_type(middle, tuple[bytes, str, str, int])

    @assert_passes()
    def test_typed_value_intersections(self):
        from typing_extensions import Never, assert_type, final

        from pycroscope.extensions import Intersection

        class A:
            x: int

        @final
        class B:
            x: str

        def capybara(
            ab: Intersection[A, B],
            int_str: Intersection[int, str],
            a_int: Intersection[A, int],
        ) -> None:
            assert_type(ab, Never)
            assert_type(int_str, Never)
            assert_type(a_int, Never)  # E: inference_failure


class TestOverlapping(TestNameCheckVisitorBase):
    @assert_passes()
    def test_assignment_uses_type_overlap(self):
        from typing import Any

        from pycroscope.extensions import Overlapping

        def takes_int_overlap(x: Overlapping[int]) -> None:
            pass

        maybe_int: int | str = 1
        maybe_text: str | bytes = "x"
        maybe_any: Any = "x"

        takes_int_overlap(1)
        takes_int_overlap(maybe_int)
        takes_int_overlap(maybe_text)  # E: incompatible_argument
        takes_int_overlap(maybe_any)


def test_identical_unhashable_union_member() -> None:
    calls = []

    class Message:
        def __init__(self, number: int) -> None:
            self.number = number

        def __eq__(self, other: object) -> bool:
            calls.append("eq")
            return isinstance(other, Message) and self.number == other.number

        def __repr__(self) -> str:
            calls.append("repr")
            return f"Message({self.number})"

    checker = Checker()
    messages = [Message(i) for i in range(20)]
    union = MultiValuedValue(map(KnownValue, messages))
    for message in messages:
        assert (
            has_relation(union, KnownValue(message), Relation.ASSIGNABLE, checker) == {}
        )
    assert not calls

    assert has_relation(union, KnownValue(Message(1)), Relation.SUBTYPE, checker) == {}
    assert isinstance(
        has_relation(union, KnownValue(Message(20)), Relation.ASSIGNABLE, checker),
        CanAssignError,
    )


def test_literal_union_bounds() -> None:
    checker = Checker()
    param = TypeVarParam(TypeVar("T"), owner=None)
    union = MultiValuedValue([TypeVarValue(param), KnownValue(1)])
    assert (
        has_relation(union, KnownValue(1), Relation.ASSIGNABLE, checker, (param,)) == {}
    )
    other = KnownValue(True)
    assert has_relation(union, other, Relation.ASSIGNABLE, checker, (param,)) == {
        param: (LowerBound(param, other),)
    }


class TestExact(TestNameCheckVisitorBase):
    @assert_passes(run_in_both_module_modes=True)
    def test_complementary_joins(self):
        from typing_extensions import assert_type

        from pycroscope.extensions import Exact, Intersection, Not

        class A:
            pass

        class B(A):
            pass

        def check(x: object, a: A, other: str, flag: bool) -> None:
            if type(x) is int:
                assert_type(x, Exact[int])
            else:
                assert_type(x, Not[Exact[int]])
            assert_type(x, object)
            if type(x) is str:
                pass
            assert_type(x, object)
            if type(a) is not A:
                assert_type(a, Intersection[A, Not[Exact[A]]])
            else:
                assert_type(a, Exact[A])
            assert_type(a, A)
            if isinstance(a, B):
                pass
            assert_type(a, A)
            if flag:
                result = other
            elif type(a) is A:
                result = a
            else:
                result = a
            assert_type(result, A | str)
            if type(x) is int:
                x = other
            assert_type(x, str | Not[Exact[int]])

    @assert_passes(run_in_both_module_modes=True)
    def test_shared_intersection_join(self):
        from typing_extensions import assert_type

        from pycroscope.extensions import Intersection, Not

        class A:
            pass

        class B:
            pass

        def check(
            yes: Intersection[A, B],
            no: Intersection[A, Not[B]],
            other: Not[B],
            flag: bool,
        ) -> None:
            if flag:
                x = yes
            else:
                x = no
            assert_type(x, A)
            if flag:
                y = yes
            else:
                y = other
            assert_type(y, Intersection[A, B] | Not[B])

    @assert_passes(run_in_both_module_modes=True)
    def test_numbers(self):
        from typing_extensions import assert_type

        from pycroscope.extensions import Exact

        def integer(i: Exact[int]) -> int:
            assert_type(type(i), type[Exact[int]])
            return i

        def real(f: Exact[float]) -> float:
            assert_type(f, Exact["float"])
            return f

        def check(i: int, f: float, b: bool, x: object) -> None:
            integer(1)
            integer(True)  # E: incompatible_argument
            integer(b)  # E: incompatible_argument
            integer(i)  # E: incompatible_argument
            real(1.0)
            real(1)  # E: incompatible_argument
            real(f)  # E: incompatible_argument
            if type(x) is int:
                assert_type(x, Exact[int])
                integer(x)
            if float is type(f):
                real(f)

    @assert_passes(run_in_both_module_modes=True)
    def test_classes(self):
        from typing_extensions import assert_type, final

        from pycroscope.extensions import Exact

        class A:
            x: int

        @final
        class B(A):
            pass

        def accept(a: Exact[A]) -> A:
            assert_type(a.x, int)
            return a

        def cls(t: type[Exact[A]]) -> Exact[A]:
            return t()

        def check(a: A, b: B, x: Exact[A] | B) -> None:
            accept(a)  # E: incompatible_argument
            accept(b)  # E: incompatible_argument
            accept(B())  # E: incompatible_argument
            cls(A)
            cls(B)  # E: incompatible_argument
            assert_type(b, Exact[B])
            assert_type(type(b), type[Exact[B]])
            if type(a) is A:
                accept(a)
            if type(x) is not A:
                assert_type(x, B)

    @assert_passes(run_in_both_module_modes=True)
    def test_generic(self):
        from typing_extensions import assert_type

        from pycroscope.extensions import Exact

        def accept(a: Exact[list[int]]) -> int:
            return a[0]

        def check(a: list[int], b: Exact[list[str]]) -> None:
            accept([1])
            accept(a)  # E: incompatible_argument
            accept(b)  # E: incompatible_argument
            if type(a) is list:
                assert_type(a, Exact[list[int]])
                accept(a)

    @assert_passes(run_in_both_module_modes=True)
    def test_invalid(self):
        from typing_extensions import Any, Protocol

        from pycroscope.extensions import Exact

        class P(Protocol):
            x: int

        def check(
            a: Exact[Any],  # E: invalid_annotation
            b: Exact[P],  # E: invalid_annotation
            c: Exact[int | str],  # E: invalid_annotation
            d: Exact[int, str],  # E: invalid_annotation
            e: Exact,  # E: invalid_annotation
        ) -> None:
            pass

    @assert_passes(run_in_both_module_modes=True)
    def test_tuple(self):
        from pycroscope.extensions import Exact

        def pair(value: Exact[tuple[int, str]]) -> str:
            return value[1]

        def check(value: tuple[int, str]) -> None:
            pair((1, "a"))
            pair((value[0], value[1]))
            pair(("a", 1))  # E: incompatible_argument
            pair(value)  # E: incompatible_argument
            if type(value) is tuple:
                pair(value)

    @assert_passes(run_in_both_module_modes=True)
    def test_exact_tuple_intersections(self):
        from typing_extensions import assert_type

        from pycroscope.extensions import Exact, Intersection

        def check(
            x: Intersection[Exact[tuple[int, object]], tuple[object, str]],
            y: Intersection[tuple[str, object], Exact[tuple[str, ...]]],
        ) -> None:
            assert_type(x, Exact[tuple[int, str]])
            assert_type(y, Exact[tuple[str, str]])

    @assert_passes(run_in_both_module_modes=True)
    def test_subtyping(self):
        from typing_extensions import Never, assert_type

        from pycroscope.extensions import Exact, Intersection

        class A:
            def __init__(self, x: int):
                pass

        class B(A):
            pass

        def check(
            a: Exact[A],
            b: Exact[B],
            x: Intersection[Exact[A], B],
            y: Intersection[Exact[A], Exact[B]],
        ) -> None:
            assert_type(x, Never)
            assert_type(y, Never)
            assert_type(a.__class__, type[Exact[A]])
            assert_type(type(a)(1), Exact[A])
            type(a)("bad")  # E: incompatible_argument
            if a is b:  # E: unsafe_comparison
                pass

    @assert_passes(run_in_both_module_modes=True)
    def test_generic_inference(self):
        from typing_extensions import Generic, TypeVar, assert_type

        from pycroscope.extensions import Exact

        T = TypeVar("T")

        class Box(Generic[T]):
            def __init__(self, data: T):
                self.data = data

        class Base:
            pass

        class Derived(Base):
            pass

        def unpack(box: Exact[Box[T]]) -> T:
            return box.data

        def check(value: Exact[Box[int]], base: Exact[Base]) -> None:
            assert_type(unpack(value), int)
            assert_type(unpack(Box[int](1)), int)
            assert_type(value.data, int)
            assert_type(Box[Exact[float]](1.0).data, Exact[float])
            Box[Exact[float]](1)  # E: incompatible_argument
            assert_type(Box(int()).data, int)
            box = Box(base)
            assert_type(box, Exact[Box[Base]])
            box.data = Derived()
            assert_type(Box[Exact[Base]](base).data, Exact[Base])

    @assert_passes(run_in_both_module_modes=True)
    def test_self_typevar(self):
        from typing_extensions import Self, TypeVar, assert_type

        from pycroscope.extensions import Exact

        T = TypeVar("T", bound="A")

        class A:
            def copy(self: T) -> T:
                return self

            def modern(self) -> Self:
                return self

            def merge(self: T, other: T) -> T:
                return other

            @staticmethod
            def identity(value: T) -> T:
                return value

        class B(A):
            pass

        def identity(value: T) -> T:
            return value

        def check(a: Exact[A], b: Exact[B]) -> None:
            assert_type(a.copy(), A)
            assert_type(A.copy(a), A)
            assert_type(b.copy(), B)
            assert_type(B.copy(b), B)
            assert_type(a.modern(), A)
            assert_type(a.merge(b), A)
            assert_type(A.merge(a, b), A)
            assert_type(A.identity(a), Exact[A])
            assert_type(identity(a), Exact[A])

    @assert_passes(run_in_both_module_modes=True)
    def test_narrowing(self):
        from typing_extensions import Any, assert_type

        from pycroscope.extensions import Exact, Intersection, Not

        def check(x: Any, i: int, y: object) -> None:
            if type(x) is int:
                assert_type(x, Exact[int])
            if type(y):  # E: type_always_true
                assert_type(y, object)
            if type(i) is not int:
                assert_type(i, Intersection[int, Not[Exact[int]]])
            if isinstance(y, int):
                assert_type(y, int)

    @assert_passes(run_in_both_module_modes=True)
    def test_generic_class_object(self):
        from typing_extensions import Generic, TypeVar, assert_type

        from pycroscope.extensions import Exact

        T = TypeVar("T")

        class Box(Generic[T]):
            def __init__(self, x: T) -> None:
                self.x = x

        class Sub(Box[str]):
            pass

        class SubInt(Box[int]):
            pass

        def accept(cls: type[Exact[Box[int]]]) -> None:
            pass

        def classes(sub: type[Sub], box: Exact[Box[int]]) -> None:
            accept(Box)
            accept(Sub)  # E: incompatible_argument
            accept(SubInt)  # E: incompatible_argument
            accept(sub)  # E: incompatible_argument
            accept(type(box))
            assert_type(type(box)(1), Exact[Box[int]])

        def narrow(a: Box[int], b: Box[str], box: Exact[Box[int]]) -> None:
            if type(a) is type(box):
                assert_type(a, Exact[Box[int]])
            if type(box) is type(b):
                assert_type(b, Exact[Box[str]])

        def strings(cls: type[Exact[Box[str]]]) -> None:
            pass

        def check(cls: type[Exact[Box[int]]], box: Exact[Box[int]]) -> None:
            assert_type(type(box), type[Exact[Box[int]]])
            assert_type(box.__class__, type[Exact[Box[int]]])
            assert_type(cls(1), Exact[Box[int]])
            strings(cls)  # E: incompatible_argument
            cls("bad")  # E: incompatible_argument
            type(box)("bad")  # E: incompatible_argument
            box.__class__("bad")  # E: incompatible_argument

    def test_display_type(self):
        errors = self._run_str(
            """
            from typing_extensions import reveal_type

            def check(x: int) -> None:
                reveal_type(type(x))
            """,
            fail_after_first=False,
        )
        assert len(errors) == 1
        assert "Revealed type is 'type[int]'" in errors[0]["message"]
