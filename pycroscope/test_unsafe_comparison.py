# static analysis: ignore
from .test_name_check_visitor import TestNameCheckVisitorBase
from .test_node_visitor import assert_passes, skip_if_not_installed


class TestUnsafeOverlap(TestNameCheckVisitorBase):
    @assert_passes(run_in_both_module_modes=True)
    def test_intersection_with_narrower_property(self):
        from typing import Protocol

        from pycroscope.extensions import Intersection

        class Record:
            value: object

        class HasText(Protocol):
            @property
            def value(self) -> str: ...

        def check(record: Record, text: Intersection[Record, HasText]) -> None:
            print(record is text, text is record)
            print(record == text, text == record)
            print(text == 1)  # E: unsafe_comparison

    @assert_passes(run_in_both_module_modes=True)
    def test_builtin_equality_types(self):
        from typing_extensions import Never, assert_type

        from pycroscope.extensions import Exact

        def check(
            x: Exact[bytearray], view: memoryview, s: set[int], fs: frozenset[int]
        ):
            if x == b"a":
                assert_type(x, Exact[bytearray])
            if b"a" == x:
                assert_type(x, Exact[bytearray])
            if x in (b"a", b"b"):
                assert_type(x, Exact[bytearray])
            if x == "a":  # E: unsafe_comparison
                assert_type(x, Never)
            print(view == x, s == fs, fs == s)

    @assert_passes(run_in_both_module_modes=True)
    def test_mapping_equality(self):
        import os
        from collections import ChainMap, OrderedDict, UserDict
        from collections.abc import Iterator, Mapping
        from types import MappingProxyType
        from weakref import WeakValueDictionary

        from typing_extensions import assert_type

        class MyMapping(Mapping[str, int]):
            def __getitem__(self, key: str) -> int:
                return 1

            def __iter__(self) -> Iterator[str]:
                return iter(["a"])

            def __len__(self) -> int:
                return 1

        def stdlib(
            d: dict[str, int],
            chain: ChainMap[str, int],
            user: UserDict[str, int],
            proxy: MappingProxyType[str, int],
            env: dict[str, str],
        ):
            print(chain == d, d == chain, user == d, d != user)
            print(proxy == d, d == proxy, proxy == chain, chain == user)
            print(os.environ == env)

        def weak(refs: WeakValueDictionary[str, MyMapping], d: dict[str, MyMapping]):
            print(refs == d, d == refs)

        def custom(m: MyMapping, d: dict[str, int], od: OrderedDict[str, int]):
            print(m == d, od == m)
            if m == {"a": 1}:
                assert_type(m, MyMapping)
            if m in ({"a": 1}, {"b": 2}):
                assert_type(m, MyMapping)

        def never_equal(m: MyMapping, d: dict[str, int], user: UserDict[str, int]):
            print(m == [("a", 1)])  # E: unsafe_comparison
            print(user == {"a"})  # E: unsafe_comparison
            print(m is d)  # E: unsafe_comparison

    @assert_passes(run_in_both_module_modes=True)
    def test_user_list_equality(self):
        from collections import UserList

        def check(user: UserList[int], lst: list[int], tup: tuple[int, ...]):
            print(user == lst, lst == user)
            print(user == tup)  # E: unsafe_comparison
            print(user is lst)  # E: unsafe_comparison

    @assert_passes(run_in_both_module_modes=True)
    def test_configured_equality_types(self):
        from typing_extensions import Never, assert_type

        from pycroscope.extensions import Exact
        from pycroscope.test_config import Token

        class SpecialToken(Token):
            pass

        def check(x: Exact[Token], s: str, child: SpecialToken):
            print(child == s, s == child)
            if x == "token":
                assert_type(x, Exact[Token])
            if "token" == x:
                assert_type(x, Exact[Token])
            if x in ("token", "other"):
                assert_type(x, Exact[Token])
            if x == 1:  # E: unsafe_comparison
                assert_type(x, Never)
            if x is s:  # E: unsafe_comparison
                assert_type(x, Never)

    @assert_passes(run_in_both_module_modes=True)
    def test_ordering_equality_fallback(self):
        from decimal import Decimal

        from typing_extensions import Never, assert_type

        from pycroscope.extensions import Exact

        class Ordered:
            def __lt__(self, other: str) -> bool:
                return False

        class Broad:
            def __lt__(self, other: object) -> bool:
                return False

        def check(x: Ordered, d: Exact[Decimal], broad: Broad):
            print(broad == "a")  # E: unsafe_comparison
            if x == "a":
                assert_type(x, Ordered)
            if "a" == x:
                assert_type(x, Ordered)
            if x == 1:  # E: unsafe_comparison
                assert_type(x, Never)
            if d == 1:
                assert_type(d, Exact[Decimal])

    @assert_passes(run_in_both_module_modes=True)
    def test_numeric_membership_in_bools(self):
        from typing_extensions import assert_type

        from pycroscope.extensions import Exact

        def check(x: complex):
            if x in (True, False):
                if type(x) is float:
                    assert_type(x, Exact[float])
                if type(x) is complex:
                    assert_type(x, Exact[complex])

    @assert_passes(run_in_both_module_modes=True)
    def test_nan_membership(self):
        from cmath import nanj
        from math import nan

        from typing_extensions import assert_never

        from pycroscope.extensions import Exact

        def check(x: Exact[float], z: Exact[complex]):
            # A NaN can be the very object in the tuple.
            if x in (nan,):
                assert_never(x)  # E: incompatible_argument
            if z in (nanj,):
                assert_never(z)  # E: incompatible_argument

    @assert_passes(run_in_both_module_modes=True)
    def test_exact_numeric_equality(self):
        from typing_extensions import Literal, Never, assert_type

        from pycroscope.extensions import Exact
        from pycroscope.value import KnownValue, assert_is_value

        def floats(x: float):
            if type(x) is float:
                if x == 0:
                    assert_is_value(x, KnownValue(0.0))
                if 0 == x:
                    assert_is_value(x, KnownValue(0.0))
                if x in (0, 1):
                    assert_is_value(x, KnownValue(0.0) | KnownValue(1.0))

        def complex_numbers(z: Exact[complex], x: Exact[int]):
            if z == 1:
                assert_is_value(z, KnownValue(1 + 0j))
            if x == 1j:  # E: unsafe_comparison
                assert_type(x, Never)

        def precision(x: Exact[float]):
            if x == 9007199254740993:  # E: unsafe_comparison
                assert_type(x, Never)

        def integers(x: Exact[int], y: Exact[float]):
            if x == True:  # noqa: E712
                assert_type(x, Literal[1])
            if True == x:  # noqa: E712
                assert_type(x, Literal[1])
            if x == 1.0:
                assert_type(x, Literal[1])
            if 1.0 == x:
                assert_type(x, Literal[1])
            if x in (False, 1.0, 1.5):
                assert_type(x, Literal[0, 1])
            if x == 1.5:  # E: unsafe_comparison
                assert_type(x, Never)
            if 1.5 == x:  # E: unsafe_comparison
                assert_type(x, Never)
            if x is True:  # E: unsafe_comparison
                assert_type(x, Never)
            print(x == y, y == x)
            if x is y:  # E: unsafe_comparison
                assert_type(x, Never)

    @assert_passes(run_in_both_module_modes=True)
    def test_no_unsafe_comparison_for_enum_identity_in_fallback_module(self):
        from enum import Enum

        class Pet(Enum):
            CAT = 1
            DOG = 2

        class Pet4(Enum):
            CAT = 1
            DOG = 2

            def speak(self) -> None:
                print("meow" if self is Pet(1) else "woof")

    @assert_passes(run_in_both_module_modes=True)
    def test_no_unsafe_comparison_for_enum_member_identity_in_method(self):
        from enum import Enum

        class Pet(Enum):
            CAT = 1
            DOG = 2

            def speak(self) -> None:
                print("meow" if self is Pet.CAT else "woof")

    @assert_passes()
    def test_simple(self):
        from typing_extensions import Never

        def capybara(x: Never, y: str, z: int):
            assert x == 1
            assert 1 == 2
            assert __name__ == "__main__"
            assert y == z  # E: unsafe_comparison

    @assert_passes()
    def test_none(self):
        def capybara(x: str):
            assert x is not None

    @assert_passes()
    def test_fancy_none(self):
        class X:
            def __init__(self) -> None:
                self.y = None

        def capybara(x: X):
            assert x.y == 42  # OK

    @assert_passes()
    def test_union(self):
        from typing import Union

        def capybara(x: Union[int, str], z: Union[str, bytes]):
            assert x == z  # ok
            assert x == b"y"  # E: unsafe_comparison
            assert 1 == z  # E: unsafe_comparison

    @assert_passes()
    def test_len_predicate_intersection(self):
        def capybara(title: str):
            title_without_brackets = title.strip()
            if len(title_without_brackets) >= 20 and title_without_brackets != title:
                pass

    @assert_passes()
    def test_subclass_value(self):
        from typing import Type

        def capybara(x: type, y: Type[int], marker: int):
            if marker == 0:
                assert x == int
            elif marker == 1:
                assert int == x
            elif marker == 2:
                assert x == y
            elif marker == 3:
                assert y == x
            elif marker == 4:
                assert str == y  # E: unsafe_comparison
            elif marker == 5:
                assert y == str  # E: unsafe_comparison

    @assert_passes()
    def test_mock_any(self):
        from unittest.mock import ANY

        def capybara(x: int):
            assert x == ANY

    @skip_if_not_installed("asynq")
    @assert_passes()
    def test_asynq(self):
        from asynq import AsyncTask, asynq

        from pycroscope.value import (
            AsyncTaskIncompleteValue,
            TypedValue,
            assert_is_value,
        )

        @asynq()
        def f() -> int:
            return 42

        @asynq()
        def caller():
            x = f.asynq()
            assert_is_value(x, AsyncTaskIncompleteValue(AsyncTask, TypedValue(int)))
            if x == 42:  # E: unsafe_comparison
                print("yay")

    @assert_passes()
    def test_inner_none(self):
        from typing import List

        def f(x: List[int], y: List[None]):
            assert x == y  # E: unsafe_comparison

    @assert_passes()
    def test_allow_is_with_literals(self):
        from typing_extensions import Literal

        def f(x: Literal[True], y: object):
            assert True is False
            if y == 0:
                assert x is True
            else:
                assert x is False


class TestOverrideEq(TestNameCheckVisitorBase):
    @assert_passes()
    def test_simple_eq(self):
        from typing_extensions import Literal, overload

        class HasSimpleEq:
            def __eq__(self, other: object) -> bool:
                return self is other

        class FancyEq1:
            @overload
            def __eq__(self, x: int) -> Literal[False]: ...

            @overload
            def __eq__(self, x: str) -> Literal[False]: ...

            def __eq__(self, x: object) -> bool:
                return False

        class FancyEq2:
            def __eq__(self, x: object, extra_arg: bool = False) -> bool:
                return False

        class FancyEq3:
            def __eq__(self, *args: object) -> bool:
                return False

        def capybara(
            x: HasSimpleEq, y: int, fe1: FancyEq1, fe2: FancyEq2, fe3: FancyEq3
        ):
            assert x == y  # E: unsafe_comparison
            assert y == x  # E: unsafe_comparison
            assert fe1 == y  # OK
            assert fe2 == y  # OK
            assert fe3 == y  # OK

    @assert_passes()
    def test_typed_dict_overlap(self):
        from typing import TypedDict

        class HasName(TypedDict):
            name: str

        class HasId(TypedDict):
            id: int

        class BadName(TypedDict):
            name: int

        def capybara(name: HasName, ident: HasId, bad: BadName):
            assert name == ident  # E: unsafe_comparison
            assert ident == name  # E: unsafe_comparison
            assert name == bad  # E: unsafe_comparison
            assert bad == name  # E: unsafe_comparison

    @assert_passes()
    def test_newtype_and_generic_overlap(self):
        from typing import NewType

        UserId = NewType("UserId", int)
        GroupId = NewType("GroupId", int)

        def capybara(
            user_id: UserId, group_id: GroupId, ints: list[int], strs: list[str]
        ):
            assert user_id == group_id  # E: unsafe_comparison
            assert ints == strs  # E: unsafe_comparison

    @assert_passes(run_in_both_module_modes=True)
    def test_subsequence_membership(self):
        from typing import Literal

        from typing_extensions import assert_type

        def check(s: str, b: bytes, n: int, v: memoryview, literal: Literal["ab", "z"]):
            if s in "ab":
                assert_type(s, str)
            if b in b"ab":
                assert_type(b, bytes)
            if v in b"ab":
                assert_type(v, memoryview)
            if n in b"a":
                assert_type(n, Literal[97])
            if s in ("a", "b"):
                assert_type(s, Literal["a", "b"])
            if literal in "ab":
                assert_type(literal, Literal["ab"])

        def invalid(s: str) -> Literal["a", "b"]:
            if s in "ab":
                return s  # E: incompatible_return_value
            return "a"

        def invalid_bytes(b: bytes) -> Literal[97]:
            if b in b"a":
                return b  # E: incompatible_return_value
            return 97
