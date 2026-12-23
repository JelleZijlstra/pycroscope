# static analysis: ignore
import ast

from .error_code import ErrorCode
from .test_name_check_visitor import TestNameCheckVisitorBase
from .test_node_visitor import assert_passes, skip_if
from .value import AnySource, AnyValue, KnownValue, assert_is_value


class TestBinOps(TestNameCheckVisitorBase):
    @assert_passes()
    def test_binop(self):
        from typing import Union

        from typing_extensions import Literal

        def tucotuco():
            assert_type(2 + 3, Literal[5])

        def capybara(x: Union[int, float], y: Union[int, float]) -> float:
            return x + y

    @assert_passes()
    def test_inplace_binop(self):
        class Capybara:
            def __add__(self, x: int) -> str:
                return ""

            def __iadd__(self, x: str) -> int:
                return 0

        def tucotuco():
            x = Capybara()
            assert_type(x + 1, str)
            x += "a"
            assert_type(x, int)

    @assert_passes()
    def test_binop_notimplemented(self):
        from pycroscope.extensions import assert_type

        class Capybara:
            def __add__(self, x: str) -> bool:
                if not isinstance(x, str):
                    return NotImplemented
                return len(x) > 3

        def pacarana():
            assert_type(Capybara() + "x", bool)

    @assert_passes()
    def test_tuple_add(self):
        from typing import Union

        from typing_extensions import Literal, assert_type

        def f(
            x: tuple[int, ...], y: tuple[Literal[1], ...], z: tuple[str, ...]
        ) -> None:
            assert_type(x + y, tuple[int, ...])
            assert_type(y + x, tuple[int, ...])
            assert_type(x + z, tuple[Union[int, str], ...])
            assert_type(z + x, tuple[Union[int, str], ...])

    @assert_passes()
    def test_set_or(self):
        from typing import Union

        from typing_extensions import Literal, assert_type

        def capybara(x: set[int], y: set[Literal[1]]) -> None:
            assert_type(x | y, set[Union[int, Literal[1]]])
            assert_type(y | x, set[Union[int, Literal[1]]])

    @assert_passes()
    def test_enum_flag_binop(self):
        import enum
        import re

        from typing_extensions import assert_type

        class Permissions(enum.Flag):
            READ = enum.auto()
            WRITE = enum.auto()

        def capybara(x: Permissions, y: Permissions) -> None:
            assert_type(x | y, Permissions)
            assert_type(x & y, Permissions)
            assert_type(x ^ y, Permissions)

        combined: re.RegexFlag = re.VERBOSE | re.DOTALL
        assert_type(combined, re.RegexFlag)


class TestBoolOp(TestNameCheckVisitorBase):
    @skip_if(not hasattr(ast, "Coalesce"))
    def test_coalesce(self):
        self.assert_passes(
            """
            from types import NotImplementedType
            from typing import Literal, assert_type

            def missing(x: None) -> Literal["ok"]:
                return "ok"

            def capybara(x: Literal[0] | None) -> str:
                assert_type(0 ?? 7, Literal[0])
                assert_type(None ?? False ?? 7, Literal[False])
                assert_type(x ?? missing(x), Literal[0, "ok"])
                assert_type(x, Literal[0] | None)
                return x ?? "fallback"  # E: incompatible_return_value

            def control(x: Literal[0] | None) -> str:
                return x or "fallback"

            def no_bool() -> NotImplementedType:
                return NotImplemented ?? 7
            """,
            run_in_both_module_modes=True,
        )

    @skip_if(not hasattr(ast, "Coalesce"))
    def test_coalesce_scopes(self):
        self.assert_passes(
            """
            from typing import Literal, Never, assert_type
            from types import NoneType

            def chains(x: Literal[0] | None, y: Literal[""] | None):
                z = 0
                assert_type(x ?? y ?? (z := 7), Literal[0, "", 7])
                assert_type(x, Literal[0] | None)
                assert_type(y, Literal[""] | None)
                assert_type(z, Literal[0, 7])

            def skipped():
                z = 0
                assert_type(1 ?? (z := 7), Literal[1])
                assert_type(z, Literal[0])
                assert_type(None ?? (z := 7), Literal[7])
                assert_type(z, Literal[7])

            def maybe_skipped(x: int | None):
                x ?? (w := 7)
                print(w)  # E: possibly_undefined_name

            def narrowed(x: str | None):
                assert_type(x ?? (x := "b"), str)
                assert_type(x, str)

            def nothing(x: NoneType):
                assert_type(x ?? 4, Literal[4])

            def never(x: Never):
                assert_type(x ?? 4, Never)

            class Bad:
                def __bool__(self) -> Never:
                    raise RuntimeError

            def no_bool(x: Bad):
                assert_type(x ?? 4, Bad)
            """,
            run_in_both_module_modes=True,
        )

    @skip_if(not hasattr(ast, "Coalesce"))
    def test_coalesce_skipped_bindings(self):
        self.assert_passes(
            """
            from typing import Generator, Literal, assert_type

            x: int = 7

            def shadow():
                1 ?? (x := 0)
                print(x)  # E: possibly_undefined_name

            def preceding():
                print(x)  # E: possibly_undefined_name
                1 ?? (x := 0)

            def default():
                1 ?? (lambda a=(x := 0): a)
                print(x)  # E: possibly_undefined_name

            def comprehension():
                1 ?? [(x := i) for i in (1,)]
                print(x)  # E: possibly_undefined_name

            def inside_comprehension():
                [i ?? (x := 0) for i in (1,)]
                print(x)  # E: possibly_undefined_name

            def lambda_body():
                1 ?? (lambda: (x := 0))
                assert_type(x, int)

            def explicit_global():
                global x
                1 ?? (x := "skipped")
                assert_type(x, int)

            def explicit_nonlocal():
                y = 7
                def inner():
                    nonlocal y
                    1 ?? (y := "skipped")
                    assert_type(y, Literal[7])
                inner()
                assert_type(y, Literal[7])

            def skipped_then_nonlocal():
                1 ?? (x := 0)
                def inner():
                    nonlocal x
                    x = 8

            def conditional_write(b: bool):
                1 ?? (x := 0)
                if b:
                    x = 8
                print(x)  # E: possibly_undefined_name

            def conditional_skip(b: bool):
                if b:
                    1 ?? (x := 0)
                print(x)  # E: possibly_undefined_name

            def generator() -> Generator[int, None, None]:
                1 ?? (yield 7)
                return None

            def generator_from() -> Generator[int, None, str]:
                1 ?? (yield from (7,))
                return "done"

            def lambda_generator() -> int:
                1 ?? (lambda: (yield 7))
                return 7

            def assigned(x: int):
                1 ?? (x := "skipped")
                assert_type(x, int)

            def assigned_later():
                1 ?? (x := "skipped")
                x = 7
                assert_type(x, Literal[7])

            def live_assignment():
                None ?? (x := 0)
                assert_type(x, Literal[0])
            """,
            run_in_both_module_modes=True,
        )

    @skip_if(not hasattr(ast, "Coalesce"))
    def test_coalesce_typevars(self):
        self.assert_passes(
            """
            from typing import TypeVar

            U = TypeVar("U", bound=str | None)
            V = TypeVar("V", str, None)
            W = TypeVar("W", bound=str)

            def missing(x: None) -> int:
                return 7

            def bad_bound(x: U) -> U:
                return x ?? missing(x)  # E: incompatible_return_value

            def bad_constrained(x: V) -> V:
                return x ?? missing(x)  # E: incompatible_return_value

            def good(x: W) -> W:
                return x ?? missing(x)
            """,
            run_in_both_module_modes=True,
        )

    @assert_passes()
    def test(self):
        from typing_extensions import Literal

        from pycroscope.extensions import Exact

        def capybara(x):
            if x:
                cond = str(x)
                cond2 = True
            else:
                cond = None
                cond2 = None
            assert_type(cond, Exact[str] | None)
            assert_type(cond2, Literal[True] | None)
            assert_type(cond and 1, Exact[str] | Literal[1] | None)
            assert_type(cond2 and 1, Literal[1] | None)
            assert_type(cond or 1, Exact[str] | Literal[1])
            assert_type(cond2 or 1, Literal[True, 1])

        def hutia(x=None):
            assert_is_value(x, AnyValue(AnySource.unannotated) | KnownValue(None))
            assert_is_value(
                x or 1,
                AnyValue(AnySource.unannotated) | KnownValue(1),
                skip_annotated=True,
            )
            y = x or 1
            assert_is_value(
                y, AnyValue(AnySource.unannotated) | KnownValue(1), skip_annotated=True
            )
            assert_is_value(
                (True if x else False) or None, KnownValue(True) | KnownValue(None)
            )


class TestOperators(TestNameCheckVisitorBase):
    @assert_passes(settings={ErrorCode.value_always_true: False})
    def test_not(self):
        from typing_extensions import Literal

        def capybara(x):
            assert_type(not x, bool)
            assert_type(not True, Literal[False])

    @assert_passes()
    def test_unary_op(self):
        from typing_extensions import Literal

        def capybara(x):
            assert_is_value(~x, AnyValue(AnySource.from_another))
            assert_type(~3, Literal[-4])

    @assert_passes()
    def test_binop_type_inference(self):
        def capybara(x):
            assert_type(1 + int(x), int)
            assert_type(3 * int(x), int)
            assert_type("foo" + str(x), str)
            assert_type(1 + float(x), float | int)
            assert_type(1.0 + int(x), float | int)
            assert_is_value(3 * 3.0 + 1, KnownValue(10.0))

    @assert_passes()
    def test_union(self):
        from typing import Union

        def capybara(
            x: Union[int, str],
            y: Union[int, str],
            z: Union[int, float],
            a: Union[int, float],
        ) -> None:
            assert_type(x * 3, int | str)

            x + y  # E: unsupported_operation
            assert_type(z + a, int | float)

    @assert_passes()
    def test_rop(self):
        class HasAdd:
            def __add__(self, other: int) -> "HasAdd":
                raise NotImplementedError

        class HasRadd:
            def __radd__(self, other: int) -> "HasRadd":
                raise NotImplementedError

        class HasBoth:
            def __add__(self, other: "HasBoth") -> "HasBoth":
                raise NotImplementedError

            def __radd__(self, other: "HasBoth") -> int:
                raise NotImplementedError

        def capybara(x):
            ha = HasAdd()
            hr = HasRadd()
            assert_type(1 + hr, HasRadd)
            assert_is_value(x + hr, AnyValue(AnySource.from_another))
            assert_type(ha + 1, HasAdd)
            assert_is_value(ha + x, AnyValue(AnySource.from_another))
            assert_type(HasBoth() + HasBoth(), HasBoth)

    @assert_passes(run_in_both_module_modes=True)
    def test_reflected_union(self):
        from typing import Any, Literal

        from typing_extensions import assert_type, deprecated

        class Left:
            def __add__(self, other: object) -> str:
                raise NotImplementedError

        class Right:
            @deprecated("old")
            def __radd__(self, other: object) -> Any:
                raise NotImplementedError

        class Other:
            def __radd__(self, other: object) -> int:
                raise NotImplementedError

        def f(left: Left, numbers: Literal[1, 2, 3], mixed: Other | Right, x: Any):
            assert_type(left + numbers, str)
            assert_type(left + mixed, str)  # E: deprecated
            assert_type(left + x, Any)
            "a" + numbers  # E: unsupported_operation

    @assert_passes(run_in_both_module_modes=True)
    def test_reflected_union_fallback(self):
        from typing_extensions import assert_type

        class A:
            def __radd__(self, other: object) -> int:
                raise NotImplementedError

        class B:
            def __radd__(self, other: object) -> str:
                raise NotImplementedError

        def f(left: object, right: A | B, bad: A | None):
            assert_type(left + right, int | str)
            left + bad  # E: unsupported_operation

    @assert_passes()
    def test_unsupported_unary_op(self):
        def capybara():
            ~"capybara"  # E: unsupported_operation

    @assert_passes()
    def test_int_float_product(self):
        def capybara(f: float, i: int):
            assert_type(i * f, float | int)

    @assert_passes()
    def test_contains(self):
        from pycroscope.extensions import assert_type

        def capybara(x, y):
            assert_type(x in y, bool)


class TestAugAssign(TestNameCheckVisitorBase):
    @assert_passes()
    def test_aug_assign(self):
        from typing_extensions import Literal

        def capybara(condition):
            x = 1
            x += 2
            assert_type(x, Literal[3])


class TestCompare(TestNameCheckVisitorBase):
    @assert_passes()
    def test_multi(self):
        from typing_extensions import Literal

        def capybara(i: Literal[1, 2, 3], x: Literal[3, 4]) -> None:
            assert_type(i, Literal[1, 2, 3])
            assert_type(x, Literal[3, 4])
            if 1 < i < 3 != x:
                assert_type(i, Literal[2])
                assert_type(x, Literal[4])

    @assert_passes()
    def test_dunders(self):
        from typing import Optional

        class X:
            def __eq__(self, other: int) -> float:
                return 3.14

        def capybara(x: X):
            assert_type(x == 1, float | int)
            assert_type(x == "x", bool)

        class Container:
            def __contains__(self, x: int) -> bool:
                return x < 3

        def pacarana(x: Container):
            assert_type(1 in x, bool)
            "4" in x  # E: incompatible_argument

        def comparison(i: int, f: float, s: str, os: Optional[str]):
            assert_type(i < i, bool)
            assert_type(i < f, bool)
            assert_type(i <= f, bool)
            assert_type(s >= s, bool)
            i < s  # E: unsupported_operation
            s >= f  # E: unsupported_operation
            # TODO: These don't throw errors because None.__lt__ exists at runtime.
            s > None
            s > os

    @assert_passes()
    def test_contains(self):
        from typing import Iterable, Iterator

        class OnlyGetitem:
            def __getitem__(self, x: int) -> int:
                return x

        class OnlyIter:
            def __iter__(self) -> Iterator[int]:
                yield 1

        def capybara(x: int, ogi: OnlyGetitem, oi: OnlyIter, it: Iterable[int]):
            1 in x  # E: unsupported_operation
            1 in ogi
            "x" in ogi  # E: incompatible_argument
            1 in oi
            "1" in oi  # E: incompatible_argument
            1 in it
            "1" in it  # E: incompatible_argument

    @assert_passes()
    def test_optional_unconstrained_typevar_equality(self):
        from typing import TypeVar

        T = TypeVar("T")
        TInt = TypeVar("TInt", bound=int)

        def capybara(result: T | None) -> bool:
            results: list[T | None] = []
            return any(existing == result for existing in results)

        def hutia(x: T | None, y: T | None) -> bool:
            return x == y

        def pacarana(x: TInt | None, y: TInt | None) -> bool:
            return x == y

    @assert_passes()
    def test_failing_eq(self):
        class FlakyCapybara:
            def __eq__(self, other: int) -> bool:
                raise IndentationError

        fc = FlakyCapybara()

        def capybara():
            if fc == 3:
                print(fc)  # should not fail


class TestAdd(TestNameCheckVisitorBase):
    @assert_passes()
    def test_bytes_and_text(self):
        def capybara():
            return b"foo" + "bar"  # E: unsupported_operation

    @assert_passes()
    def test_text_and_bytes(self):
        def capybara():
            return "foo" + b"bar"  # E: unsupported_operation


class TestAnnotated(TestNameCheckVisitorBase):
    @assert_passes()
    def test_union(self):
        from typing import Union

        from pycroscope.annotated_types import Gt as OurGt
        from pycroscope.tests import make_union_in_annotated
        from pycroscope.value import (
            AnnotatedValue,
            CustomCheckExtension,
            TypedValue,
            assert_is_value,
        )

        def want_float_or_int(x: Union[float, int]) -> None:
            pass

        def capybara() -> None:
            # unite_values() distributes Annotated metadata over the union,
            # so we have to really careful to get a type that is Annotated[x | y, ...]
            # rather than Annotated[x, ...] | Annotated[y, ...]
            assert_is_value(
                make_union_in_annotated(),
                AnnotatedValue(
                    TypedValue(float) | TypedValue(int),
                    [CustomCheckExtension(OurGt(0))],
                ),
            )
            y = 10000 * make_union_in_annotated()
            x = make_union_in_annotated()
            z = x * 1000000
            assert_is_value(y, TypedValue(float) | TypedValue(int))
            assert_is_value(z, TypedValue(float) | TypedValue(int))

            want_float_or_int(make_union_in_annotated())
            want_float_or_int(x)


class TestIteration(TestNameCheckVisitorBase):
    @assert_passes()
    def test_iterate_literals(self):
        from collections.abc import Sequence

        from typing_extensions import Literal, assert_type

        def capybara(x: Sequence[Literal[0, 1, 2]]) -> None:
            for i in x:
                assert_type(i, Literal[0, 1, 2])


class TestClassGetItem(TestNameCheckVisitorBase):
    @assert_passes()
    def test_class_getitem(self):
        import types

        from typing_extensions import assert_type

        def capybara(x: list[int]):
            # This is interesting because list.__class_getitem__ is classmethod_descriptor,
            # a fairly unusual type.
            assert_type(list.__class_getitem__(int), types.GenericAlias)
            assert_type(x.__class_getitem__(int), types.GenericAlias)
