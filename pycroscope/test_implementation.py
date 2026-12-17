# static analysis: ignore


import pytest
import typing_extensions

from .error_code import ErrorCode
from .test_name_check_visitor import TestNameCheckVisitorBase
from .test_node_visitor import assert_passes, only_before, skip_before, skip_if
from .tests import make_simple_sequence
from .value import (
    NO_RETURN_VALUE,
    AnySource,
    AnyValue,
    CallableValue,
    DictIncompleteValue,
    GenericValue,
    KnownValue,
    KVPair,
    MultiValuedValue,
    SequenceValue,
    SubclassValue,
    TypedValue,
    assert_is_value,
)


class TestSuperCall(TestNameCheckVisitorBase):
    @assert_passes()
    def test_basic(self):
        # there was a bug where we would insert the 'self' argument twice for super methods
        class Cachiyacuy(object):
            def eat_food(self):
                pass

        class Acouchy(Cachiyacuy):
            def do_it(self):
                return self.eat_food()

            def eat_food(self):
                super(Acouchy, self).eat_food()

    @assert_passes()
    def test_super_no_args(self):
        class Canaanimys:
            def __init__(self, a, b):
                super().__init__()

    @assert_passes(run_in_both_module_modes=True)
    def test_super_no_args_runtime_base_init(self):
        import ast

        class Visitor(ast.NodeVisitor):
            def __init__(self, x: int) -> None:
                super().__init__()

    @assert_passes(run_in_both_module_modes=True)
    def test_super_no_args_runtime_base_method(self):
        import ast

        class Visitor(ast.NodeVisitor):
            def visit(self, node: ast.AST) -> object:
                return super().visit(node)

    @assert_passes()
    def test_super_no_args_wrong_args(self):
        class Gaudeamus:
            def eat(self):
                pass

        class Canaanimys(Gaudeamus):
            def eat(self, grass=None):
                super(Canaanimys, self).eat(grass)  # E: incompatible_call

    @assert_passes()
    def test_super_no_args_wrong_args_classmethod(self):
        class Gaudeamus:
            @classmethod
            def eat(cls):
                pass

        class Canaanimys(Gaudeamus):
            @classmethod
            def eat(cls, grass):  # E: incompatible_override
                super().eat(grass)  # E: incompatible_call

    @assert_passes()
    def test_super_no_args_in_comprehension(self):
        class Canaanimys:
            def __init__(self, a, b):
                self.x = [super().__init__() for _ in range(1)]  # E: bad_super_call

    @assert_passes()
    def test_super_no_args_in_gen_exp(self):
        class Canaanimys:
            def __init__(self, a, b):
                self.x = (super().__init__() for _ in range(1))  # E: bad_super_call

    @assert_passes()
    def test_super_no_args_in_nested_function(self):
        class Canaanimys:
            def __init__(self, a, b):
                def nested():
                    self.x = super().__init__()  # E: bad_super_call

                nested()

    @assert_passes()
    def test_super_init_subclass(self):
        class Pithanotomys:
            def __init_subclass__(self):
                super().__init_subclass__()

    @assert_passes()
    def test_good_super_call(self):
        from pycroscope.tests import PropertyObject, wrap

        @wrap
        class Tainotherium(PropertyObject):
            def non_async_method(self):
                super(Tainotherium.base, self).non_async_method()

    @assert_passes()
    def test_bad_super_call(self):
        from pycroscope.tests import PropertyObject, wrap

        @wrap
        class Tainotherium2(PropertyObject):
            def non_async_method(self):
                super(Tainotherium2, self).non_async_method()  # E: bad_super_call

    @assert_passes()
    def test_first_arg_is_base(self):
        class Base1(object):
            def method(self):
                pass

        class Base2(Base1):
            def method(self):
                pass

        class Child(Base2):
            def method(self):
                super(Base2, self).method()  # E: bad_super_call

    @assert_passes()
    def test_bad_super_call_classmethod(self):
        from pycroscope.tests import PropertyObject, wrap

        @wrap
        class Tainotherium3(PropertyObject):
            @classmethod
            def no_args_classmethod(cls):
                super(Tainotherium3, cls).no_args_classmethod()  # E: bad_super_call

    @assert_passes()
    def test_super_attribute(self):
        class MotherCapybara(object):
            def __init__(self, grass):
                pass

        class ChildCapybara(MotherCapybara):
            def __init__(self):
                super(ChildCapybara, self).__init__()  # E: incompatible_call

    @assert_passes()
    def test_undefined_super_attribute(self):
        class MotherCapybara(object):
            pass

        class ChildCapybara(MotherCapybara):
            @classmethod
            def toggle(cls):
                super(ChildCapybara, cls).toggle()  # E: undefined_attribute

    @assert_passes()
    def test_metaclass(self):
        class CapybaraType(type):
            def __init__(self, name, bases, attrs):
                super(CapybaraType, self).__init__(name, bases, attrs)

        class Capybara(metaclass=CapybaraType):
            pass

    @assert_passes()
    def test_mixin(self):
        class Base(object):
            @classmethod
            def eat(cls):
                pass

        class Mixin(object):
            @classmethod
            def eat(cls):
                super(Mixin, cls).eat()  # E: undefined_attribute

        class Capybara(Mixin, Base):
            pass


class TestSequenceImpl(TestNameCheckVisitorBase):
    @assert_passes()
    def test(self):
        from typing import Sequence

        from typing_extensions import Literal

        def capybara(x, ints: Sequence[Literal[1, 2]]):
            # no arguments
            assert_is_value(set(), KnownValue(set()))
            assert_is_value(list(), KnownValue([]))

            # KnownValue
            assert_is_value(tuple([1, 2, 3]), KnownValue((1, 2, 3)))

            # Comprehensions
            one_two = MultiValuedValue([KnownValue(1), KnownValue(2)])
            assert_is_value(
                tuple(i for i in ints), GenericValue(tuple, [one_two], exact=True)
            )
            assert_is_value(
                tuple({i: i for i in ints}), GenericValue(tuple, [one_two], exact=True)
            )

            # SequenceValue
            assert_is_value(
                tuple([int(x)]),
                SequenceValue(
                    tuple, [(False, TypedValue(int, exact=True))], exact=True
                ),
            )

            # fallback
            assert_is_value(
                tuple(x),
                GenericValue(tuple, [AnyValue(AnySource.generic_argument)], exact=True),
            )

            # argument that is iterable but does not have __iter__
            assert_is_value(
                tuple(str(x)), GenericValue(tuple, [TypedValue(str)], exact=True)
            )

    @assert_passes()
    def test_union(self):
        from typing import Sequence, Union

        from typing_extensions import Never

        def capybara(x: Union[Sequence[int], Sequence[str]], never: Never):
            assert_is_value(
                tuple(x),
                GenericValue(tuple, [TypedValue(int)])
                | GenericValue(tuple, [TypedValue(str)]),
            )
            assert_is_value(
                tuple(never), GenericValue(tuple, [NO_RETURN_VALUE], exact=True)
            )

    @assert_passes()
    def test_not_iterable(self):
        def capybara(x):
            tuple(3)  # E: unsupported_operation
            tuple(int(x))  # E: unsupported_operation


class TestFormat(TestNameCheckVisitorBase):
    @assert_passes()
    def test_basic(self):
        def capybara():
            assert_type("{}".format(0), str)
            assert_type("{x}".format(x=0), str)
            assert_type("{} {x.imag!r:.2d}".format(0, x=0), str)
            assert_type("{x[0]} {y[x]}".format(x=[0], y={"x": 0}), str)
            assert_type("{{X}} {}".format(0), str)
            assert_type("{0:.{1:d}e}".format(0, 1), str)
            assert_type("{:<{width}}".format("", width=1), str)

    @assert_passes()
    def test_errors(self):
        def out_of_range_implicit():
            "{} {}".format(0)  # E: incompatible_call

        def out_of_range_numbered():
            "{0} {1}".format(0)  # E: incompatible_call

        def out_of_range_named():
            "{x}".format(y=3)  # E: incompatible_call

        def unused_numbered():
            "{}".format(0, 1)  # E: incompatible_call

        def unused_names():
            "{x}".format(x=0, y=1)  # E: incompatible_call

    @assert_passes()
    def test_union(self):
        def capybara(cond):
            if cond:
                template = "{a} {b}"
            else:
                template = "{a} {b} {c}"
            string = template.format(a="a", b="b", c="c")
            assert_type(string, str)


class TestTypeMethods(TestNameCheckVisitorBase):
    @assert_passes()
    def test(self):
        class Capybara(object):
            def __init__(self, name):
                pass

            def foo(self):
                print(Capybara.__subclasses__())


class TestEncodeDecode(TestNameCheckVisitorBase):
    @assert_passes()
    def test(self):
        def capybara(s: str, b: bytes):
            assert_type(s.encode("utf-8"), bytes)
            assert_type(b.decode("utf-8"), str)

    @assert_passes()
    def test_encode_wrong_type(self):
        def capybara():
            # TODO this should produce only one error
            "".encode(42)  # E: incompatible_call  # E: incompatible_argument

    @assert_passes()
    def test_decode_wrong_type(self):
        def capybara():
            b"".decode(42)  # E: incompatible_call  # E: incompatible_argument


class TestLen(TestNameCheckVisitorBase):
    @assert_passes()
    def test(self):
        from typing_extensions import Literal

        def capybara(x):
            assert_type(len("a"), Literal[1])
            assert_type(len(list(x)), int)

            # if we don't know the type, there should be no error
            len(x)

    @assert_passes()
    def test_narrowing(self):
        def capybara(cond):
            lst = () if cond else (1,)
            assert_is_value(lst, MultiValuedValue([KnownValue(()), KnownValue((1,))]))
            if len(lst) == 1:
                assert_is_value(lst, KnownValue((1,)))
            else:
                assert_is_value(lst, KnownValue(()))
            if len(lst) > 0:
                assert_is_value(lst, KnownValue((1,)))
            else:
                assert_is_value(lst, KnownValue(()))

    @assert_passes()
    def test_wrong_type(self):
        def capybara():
            len(3)  # E: incompatible_argument

    @skip_before((3, 11))
    def test_tuple_narrowing(self):
        self.assert_passes("""
            from typing_extensions import assert_type

            def capybara(
                variadic: tuple[int, ...],
                fixed_and_variadic: tuple[int, *tuple[str, ...], float],
                variadic_then_fixed: tuple[*tuple[int, ...], str],
            ) -> None:
                if len(variadic) == 2:
                    assert_type(variadic, tuple[int, int])

                if len(fixed_and_variadic) == 2:
                    assert_type(fixed_and_variadic, tuple[int, float | int])

                if len(fixed_and_variadic) == 3:
                    assert_type(fixed_and_variadic, tuple[int, str, float | int])

                if len(variadic_then_fixed) == 2:
                    assert_type(variadic_then_fixed, tuple[int, str])

                if len(variadic_then_fixed) >= 2:
                    assert_type(variadic_then_fixed, tuple[int, *tuple[int, ...], str])

                if len(variadic) >= 2:
                    if len(variadic) <= 2:
                        assert_type(variadic, tuple[int, int])
            """)

    @assert_passes()
    def test_narrowed_sequence_ops(self):
        from typing_extensions import assert_type

        def capybara(values: list[int]) -> None:
            if len(values) >= 1:
                assert_type(values[0], int)
                assert_type(values.__getitem__(0), int)
                assert_type(values + [1], list[int])

    @assert_passes()
    def test_narrowed_value_bool_check(self):
        from typing_extensions import assert_type

        def capybara(values: list[int]) -> None:
            if len(values) >= 1:
                if values:
                    assert_type(values[0], int)

    @assert_passes()
    def test_narrowed_tuple_attr_bool_check(self):
        from typing_extensions import assert_type

        class Box:
            values: tuple[int, ...]

        def capybara(box: Box) -> None:
            if not box.values:
                return
            first = box.values[1] if len(box.values) >= 2 else box.values[0]
            assert_type(first, int)

    @assert_passes()
    def test_iter_returns_iterator(self):
        from collections.abc import Iterator

        from typing_extensions import assert_type

        def capybara(d: dict[str, int]) -> None:
            assert_type(iter(d.values()), Iterator[int])
            assert_type(next(iter(d.values())), int)

        def empty_iter() -> Iterator[int]:
            return iter(())

    @assert_passes()
    def test_narrowing_other_types(self):
        from typing_extensions import Literal, Never, TypedDict, assert_type

        class TD(TypedDict):
            a: int

        def capybara(s: Literal["", "ab"], td: TD) -> None:
            if len(s) >= 1:
                assert_type(s, Literal["ab"])
            else:
                assert_type(s, Literal[""])

            if len(s) > 2:
                assert_type(s, Never)

            if len(td) < 1:
                assert_type(td, Never)

    @assert_passes()
    def test_narrowing_typeddict_required_nonrequired(self):
        from typing_extensions import (
            Never,
            NotRequired,
            Required,
            TypedDict,
            assert_type,
        )

        class WithRequired(TypedDict):
            a: Required[int]
            b: NotRequired[int]

        class OptionalOnly(TypedDict):
            a: NotRequired[int]
            b: NotRequired[int]

        def capybara(with_required: WithRequired, optional_only: OptionalOnly) -> None:
            if len(with_required) < 1:
                assert_type(with_required, Never)

            if len(optional_only) < 0:
                assert_type(optional_only, Never)

    @assert_passes()
    def test_narrowing_typeddict_extra_items(self):
        from typing_extensions import Never, NotRequired, TypedDict, assert_type

        class ClosedTD(TypedDict, closed=True):
            a: int
            b: NotRequired[int]

        class ExtraItemsTD(TypedDict, extra_items=int):
            a: int
            b: NotRequired[int]

        def capybara(closed_td: ClosedTD, extra_items_td: ExtraItemsTD) -> None:
            if len(closed_td) < 1:
                assert_type(closed_td, Never)
            if len(closed_td) > 2:
                assert_type(closed_td, Never)

            if len(extra_items_td) < 1:
                assert_type(extra_items_td, Never)


class TestBool(TestNameCheckVisitorBase):
    @assert_passes()
    def test_return_value(self):
        from typing_extensions import Literal

        def capybara(x):
            assert_type(bool(), Literal[False])
            assert_type(bool(x + 1), bool)

    @assert_passes()
    def test_constraint(self):
        from typing import Optional

        def capybara(x: Optional[int]):
            if bool(x):
                assert_type(x, int)
            else:
                assert_type(x, int | None)


class TestSum(TestNameCheckVisitorBase):
    @assert_passes()
    def test_numeric_iterables(self):
        from typing_extensions import assert_type

        def capybara(ints: list[int], mapping: dict[str, int]) -> None:
            assert_type(sum(ints), int)
            assert_type(sum(x for x in ints), int)
            assert_type(sum(mapping.values()), int)


class TestCast(TestNameCheckVisitorBase):
    @assert_passes()
    def test(self):
        from typing import List, cast

        def capybara():
            assert_type(cast(str, 1), str)
            assert_type(cast("str", 1), str)
            assert_type(cast("List[str]", 1), list[str])

    @assert_passes()
    def test_self(self):
        from typing import cast

        from typing_extensions import Self

        class A:
            parent: object | None

            def get(self) -> Self | None:
                if self.parent is not None:
                    return cast(Self, self.parent)
                return None

    @assert_passes()
    def test_undefined_name(self):
        from typing import List, cast

        def capybara():
            cast("List[fail]", 1)  # E: undefined_name


class TestSubclasses(TestNameCheckVisitorBase):
    @assert_passes()
    def test(self):
        class Parent:
            pass

        class Child(Parent):
            pass

        def capybara(typ: type):
            assert_type(typ.__subclasses__(), list[type])
            assert_is_value(Parent.__subclasses__(), KnownValue([Child]))


class TestGenericMutators(TestNameCheckVisitorBase):
    @assert_passes()
    def test_list_append(self):
        from typing import List

        def capybara(x: int):
            lst = [x]
            assert_is_value(lst, make_simple_sequence(list, [TypedValue(int)]))
            lst.append(1)
            assert_is_value(
                lst, make_simple_sequence(list, [TypedValue(int), KnownValue(1)])
            )

            lst2: List[str] = ["x"]
            assert_type(lst2, list[str])
            lst2.append("y")
            assert_type(lst2, list[str])

            lst3 = ["x"]
            assert_is_value(lst3, KnownValue(["x"]))
            lst3.append(3)
            assert_is_value(lst3, KnownValue(["x", 3]))

    @assert_passes()
    def test_list_append_pos_only(self):
        from typing import List

        def capybara(lst: List[int]) -> None:
            lst.append(object=42)  # E: incompatible_call

    @assert_passes()
    def test_list_append_wrong_type(self):
        from typing import List

        def capybara():
            lst: List[str] = ["x"]
            assert_type(lst, list[str])
            lst.append(1)  # E: incompatible_argument

            double_lst: List[List[int]] = [[42]]
            assert_is_value(
                double_lst, GenericValue(list, [GenericValue(list, [TypedValue(int)])])
            )
            double_lst[0].append("x")  # E: incompatible_argument

    @assert_passes()
    def test_set_add(self):
        from typing import Set

        def capybara(x: int):
            s = {x}
            assert_is_value(s, make_simple_sequence(set, [TypedValue(int)]))
            s.add(1)
            assert_is_value(
                s, make_simple_sequence(set, [TypedValue(int), KnownValue(1)])
            )

            s2: Set[str] = {"x"}
            assert_type(s2, set[str])
            s2.add("y")
            assert_type(s2, set[str])

    @assert_passes()
    def test_list_add(self):
        from typing import List

        def capybara(x: int, y: str) -> None:
            assert_is_value(
                [x] + [y],
                make_simple_sequence(list, [TypedValue(int), TypedValue(str)]),
            )
            assert_is_value(
                [x] + [1], make_simple_sequence(list, [TypedValue(int), KnownValue(1)])
            )
            left: List[int] = []
            right: List[str] = []
            assert_type(left + right, list[int | str])
            assert_type(left + left, list[int])

            union_list1 = left if x else right
            union_list2 = left if y else right
            assert_is_value(
                # need to call list.__add__ directly because we just give up on unions
                # in the binop implementation
                list.__add__(union_list1, union_list2),
                MultiValuedValue(
                    [
                        GenericValue(list, [TypedValue(int)]),
                        GenericValue(
                            list, [MultiValuedValue([TypedValue(int), TypedValue(str)])]
                        ),
                        GenericValue(
                            list, [MultiValuedValue([TypedValue(str), TypedValue(int)])]
                        ),
                        GenericValue(list, [TypedValue(str)]),
                    ]
                ),
            )

    @assert_passes()
    def test_list_extend(self):
        from typing import List

        def capybara(x: int, y: str) -> None:
            lst = [x]
            assert_is_value(lst, make_simple_sequence(list, [TypedValue(int)]))
            lst.extend([y])
            assert_is_value(
                lst, make_simple_sequence(list, [TypedValue(int), TypedValue(str)])
            )
            lst.extend({float(1.0)})
            assert_is_value(
                lst,
                make_simple_sequence(
                    list,
                    [TypedValue(int), TypedValue(str), TypedValue(float, exact=True)],
                ),
            )

            lst: List[int] = [3]
            assert_type(lst, list[int])
            lst.extend([x])
            assert_type(lst, list[int])

    @assert_passes()
    def test_list_iadd(self):
        from typing import List

        def capybara(x: int, y: str) -> None:
            lst = [x]
            assert_is_value(lst, make_simple_sequence(list, [TypedValue(int)]))
            lst += [y]
            assert_is_value(
                lst, make_simple_sequence(list, [TypedValue(int), TypedValue(str)])
            )
            lst += {float(1.0)}
            assert_is_value(
                lst,
                make_simple_sequence(
                    list,
                    [TypedValue(int), TypedValue(str), TypedValue(float, exact=True)],
                ),
            )

            lst2: List[int] = [3]
            assert_type(lst2, list[int])
            lst2 += [x]
            assert_type(lst2, list[int])

    @assert_passes()
    def test_list_iadd_never(self):
        def render_feedback_text():
            z = []

            detail_text = None
            if detail_text:
                assert_is_value(detail_text, NO_RETURN_VALUE)
                z += detail_text

            return z

    @assert_passes()
    def test_weak_value(self):
        from typing import List

        from typing_extensions import Literal

        def func() -> List[Literal["c", "d"]]:
            return ["d", "c"]

        def capybara() -> None:
            lst = ["a", "b"]
            assert_is_value(lst, KnownValue(["a", "b"]))
            lst.extend(func())
            assert_is_value(
                lst,
                SequenceValue(
                    list,
                    [
                        (False, KnownValue("a")),
                        (False, KnownValue("b")),
                        (True, KnownValue("c") | KnownValue("d")),
                    ],
                ),
            )
            lst.extend(["e"])
            assert_is_value(
                lst,
                SequenceValue(
                    list,
                    [
                        (False, KnownValue("a")),
                        (False, KnownValue("b")),
                        (True, KnownValue("c") | KnownValue("d")),
                        (False, KnownValue("e")),
                    ],
                ),
            )
            lst.append("f")
            assert_is_value(
                lst,
                SequenceValue(
                    list,
                    [
                        (False, KnownValue("a")),
                        (False, KnownValue("b")),
                        (True, KnownValue("c") | KnownValue("d")),
                        (False, KnownValue("e")),
                        (False, KnownValue("f")),
                    ],
                ),
            )

    @assert_passes()
    def test_starred_weak(self):
        from typing import List

        from typing_extensions import Literal

        def capybara(arg) -> None:
            lst1: List[Literal["a"]] = ["a" for _ in arg]
            lst2 = [*lst1, "b"]
            assert_is_value(
                lst2,
                SequenceValue(
                    list, [(True, KnownValue("a")), (False, KnownValue("b"))]
                ),
            )
            lst2.append("c")
            assert_is_value(
                lst2,
                SequenceValue(
                    list,
                    [
                        (True, KnownValue("a")),
                        (False, KnownValue("b")),
                        (False, KnownValue("c")),
                    ],
                ),
            )

    @assert_passes()
    def test_list_extend_wrong_type(self):
        from typing import List

        def capybara():
            lst: List[int] = [3]
            lst.extend([str(3)])  # E: incompatible_argument

    @assert_passes()
    def test_list_extend_union(self):
        def capybara(cond):
            if cond:
                lst = [1 for _ in cond]
            else:
                lst = [2 for _ in cond]
            assert_is_value(
                lst,
                SequenceValue(list, [(True, KnownValue(1))])
                | SequenceValue(list, [(True, KnownValue(2))]),
            )
            lst.extend([3, 4])

            assert_is_value(
                lst,
                SequenceValue(
                    list,
                    [
                        (True, KnownValue(1)),
                        (False, KnownValue(3)),
                        (False, KnownValue(4)),
                    ],
                )
                | SequenceValue(
                    list,
                    [
                        (True, KnownValue(2)),
                        (False, KnownValue(3)),
                        (False, KnownValue(4)),
                    ],
                ),
            )

    @assert_passes()
    def test_dict_get(self):
        from typing import Dict

        from typing_extensions import Literal, NotRequired, TypedDict

        class TD(TypedDict):
            a: int
            b: str
            c: NotRequired[str]

        def capybara(
            td: TD,
            s: str,
            d: Dict[str, int],
            untyped: dict,  # E: missing_generic_parameters
        ):
            assert_type(td.get("a"), int)
            assert_type(td.get("c"), str | None)
            assert_type(td.get("c", 1), str | Literal[1])
            td.get(1)  # E: invalid_typeddict_key

            known = {"a": "b"}
            assert_type(known.get("a"), Literal["b"] | None)
            assert_type(known.get("b", 1), Literal[1])
            assert_type(known.get(s), Literal["b"] | None)

            incomplete = {**td, "b": 1, "d": s}
            assert_type(incomplete.get("a"), int | None)
            assert_type(incomplete.get("b"), Literal[1] | None)
            assert_type(incomplete.get("d"), str | None)
            assert_type(incomplete.get("e"), None)

            assert_type(d.get("x"), int | None)
            assert_type(d.get(s), int | None)
            d.get(1)  # E: incompatible_argument

            untyped.get([])  # E: unhashable_key

    @assert_passes()
    def test_setdefault(self):
        from typing import Dict, Sequence

        from typing_extensions import TypedDict

        from pycroscope.extensions import Exact

        class TD(TypedDict):
            a: int
            b: str

        def typeddict(td: TD):
            td.setdefault({})  # E: unhashable_key
            td.setdefault(0)  # E: invalid_typeddict_key
            td.setdefault("c")  # E: invalid_typeddict_key
            td.setdefault("a", "s")  # E: incompatible_argument
            assert_type(td.setdefault("b", "x"), str)

        def dict_incomplete_value():
            incomplete_value = {"a": str(TD)}
            assert_is_value(
                incomplete_value,
                DictIncompleteValue(
                    dict, [KVPair(KnownValue("a"), TypedValue(str, exact=True))]
                ),
            )
            assert_type(incomplete_value.setdefault("b"), None)
            assert_is_value(
                incomplete_value,
                DictIncompleteValue(
                    dict,
                    [
                        KVPair(KnownValue("a"), TypedValue(str, exact=True)),
                        KVPair(KnownValue("b"), KnownValue(None)),
                    ],
                ),
            )
            assert_type(incomplete_value.setdefault("a"), Exact[str] | None)
            assert_is_value(
                incomplete_value,
                DictIncompleteValue(
                    dict,
                    [
                        KVPair(KnownValue("a"), TypedValue(str, exact=True)),
                        KVPair(KnownValue("b"), KnownValue(None)),
                        KVPair(KnownValue("a"), KnownValue(None), is_required=False),
                    ],
                ),
            )

        def weak_typed(ints: Sequence[int]):
            weak_dict = {i: str(i) for i in ints}
            assert_is_value(
                weak_dict,
                DictIncompleteValue(
                    dict,
                    [
                        KVPair(
                            TypedValue(int), TypedValue(str, exact=True), is_many=True
                        )
                    ],
                ),
            )
            assert_type(weak_dict.setdefault(3, str(TD)), Exact[str])

            assert_is_value(
                weak_dict,
                DictIncompleteValue(
                    dict,
                    [
                        KVPair(
                            TypedValue(int), TypedValue(str, exact=True), is_many=True
                        ),
                        KVPair(
                            KnownValue(3),
                            TypedValue(str, exact=True),
                            is_required=False,
                        ),
                    ],
                ),
            )
            assert_type(weak_dict.setdefault(3), Exact[str] | None)
            assert_is_value(
                weak_dict,
                DictIncompleteValue(
                    dict,
                    [
                        KVPair(
                            TypedValue(int), TypedValue(str, exact=True), is_many=True
                        ),
                        KVPair(
                            KnownValue(3),
                            TypedValue(str, exact=True),
                            is_required=False,
                        ),
                        KVPair(KnownValue(3), KnownValue(None), is_required=False),
                    ],
                ),
            )

        def strong_typed(strong_dict: Dict[int, str]):
            expected = GenericValue(dict, [TypedValue(int), TypedValue(str)])
            assert_is_value(strong_dict, expected)
            assert_type(strong_dict.setdefault(3, str(TD)), str)
            assert_is_value(strong_dict, expected)
            assert_type(strong_dict.setdefault(3), str | None)
            assert_is_value(strong_dict, expected)

    @assert_passes()
    def test_dict_pop(self):
        from typing import Dict

        from typing_extensions import Literal, NotRequired, TypedDict

        from pycroscope.extensions import Exact

        class TD(TypedDict):
            a: int
            b: NotRequired[str]

        def typeddict(td: TD):
            td.pop({})  # E: unhashable_key
            td.pop(0)  # E: invalid_typeddict_key
            td.pop("c")  # E: invalid_typeddict_key
            val = td.pop("a", "s")  # E: incompatible_argument
            assert_type(val, int | Literal["s"])
            assert_type(td.pop("b", "x"), str)

        def dict_incomplete_value():
            incomplete_value = {"a": str(TD), "c": 42}
            assert_is_value(
                incomplete_value,
                DictIncompleteValue(
                    dict,
                    [
                        KVPair(KnownValue("a"), TypedValue(str, exact=True)),
                        KVPair(KnownValue("c"), KnownValue(42)),
                    ],
                ),
            )
            incomplete_value.pop("b")  # E: incompatible_argument
            assert_type(incomplete_value.pop("a"), Exact[str])
            assert_is_value(
                incomplete_value,
                DictIncompleteValue(dict, [KVPair(KnownValue("c"), KnownValue(42))]),
            )
            assert_type(incomplete_value.pop("c", 1), Literal[42, 1])
            assert_is_value(incomplete_value, DictIncompleteValue(dict, []))

        def strong_typed(strong_dict: Dict[int, str]):
            expected = GenericValue(dict, [TypedValue(int), TypedValue(str)])
            assert_is_value(strong_dict, expected)
            assert_type(strong_dict.pop(3, 42), str | Literal[42])
            assert_is_value(strong_dict, expected)
            assert_type(strong_dict.pop(3), str)
            assert_is_value(strong_dict, expected)

    @assert_passes()
    def test_dict_pop_union(self):
        from typing_extensions import Literal

        def capybara(cond):
            d = {"a": 1, "b": 2}
            if cond:
                d["c"] = 3
            else:
                d["d"] = 4

            assert_type(d.pop("a"), Literal[1])

    @assert_passes()
    def test_dict_update(self):
        def capybara():
            d1 = {}
            d1.update({})
            d2 = {}
            d2.update(a=3, b=4)
            assert_is_value(
                d2,
                DictIncompleteValue(
                    dict,
                    [
                        KVPair(KnownValue("a"), KnownValue(3)),
                        KVPair(KnownValue("b"), KnownValue(4)),
                    ],
                ),
            )
            d2.update([("a", 4), ("b", 5)])
            assert_is_value(
                d2,
                DictIncompleteValue(
                    dict,
                    [
                        KVPair(KnownValue("a"), KnownValue(3)),
                        KVPair(KnownValue("b"), KnownValue(4)),
                        KVPair(KnownValue("a"), KnownValue(4)),
                        KVPair(KnownValue("b"), KnownValue(5)),
                    ],
                ),
            )

    @assert_passes()
    def test_dict_fromkeys(self):
        from typing_extensions import Literal

        FIELDS = ("section", "reference_type", "authors")

        def capybara() -> dict[str, str]:
            row = dict.fromkeys(FIELDS, "")
            assert_is_value(
                row,
                DictIncompleteValue(
                    dict,
                    [
                        KVPair(KnownValue("section"), KnownValue("")),
                        KVPair(KnownValue("reference_type"), KnownValue("")),
                        KVPair(KnownValue("authors"), KnownValue("")),
                    ],
                ),
            )
            row["other_key"] = "some_value"
            assert_is_value(
                row,
                DictIncompleteValue(
                    dict,
                    [
                        KVPair(KnownValue("section"), KnownValue("")),
                        KVPair(KnownValue("reference_type"), KnownValue("")),
                        KVPair(KnownValue("authors"), KnownValue("")),
                        KVPair(KnownValue("other_key"), KnownValue("some_value")),
                    ],
                ),
            )
            return row

        def explicit_none(i: int) -> None:
            assert_is_value(
                dict.fromkeys([i], None),
                DictIncompleteValue(dict, [KVPair(TypedValue(int), KnownValue(None))]),
            )

        def from_iterable(keys: tuple[Literal["x"], ...]) -> dict[str, int]:
            return dict.fromkeys(keys, 1)

    @assert_passes()
    def test_dict_clear(self):
        from typing import Dict

        def capybara(strong_dict: Dict[int, str]):
            d = {"a": 1, "b": 2}
            d.clear()
            assert_is_value(d, DictIncompleteValue(dict, []))
            d["c"] = 3
            assert_is_value(
                d, DictIncompleteValue(dict, [KVPair(KnownValue("c"), KnownValue(3))])
            )

            expected = GenericValue(dict, [TypedValue(int), TypedValue(str)])
            assert_is_value(strong_dict, expected)
            strong_dict.clear()
            assert_is_value(strong_dict, expected)

    @assert_passes()
    def test_dict_popitem(self):
        from typing import Dict

        def capybara(strong_dict: Dict[int, str]):
            d = {"a": 1, "b": 2}
            item = d.popitem()
            assert_is_value(
                item,
                SequenceValue(
                    tuple,
                    [
                        (False, KnownValue("a") | KnownValue("b")),
                        (False, KnownValue(1) | KnownValue(2)),
                    ],
                ),
            )
            assert_is_value(
                d,
                DictIncompleteValue(
                    dict,
                    [
                        KVPair(KnownValue("a"), KnownValue(1), is_required=False),
                        KVPair(KnownValue("b"), KnownValue(2), is_required=False),
                    ],
                ),
            )

            expected = GenericValue(dict, [TypedValue(int), TypedValue(str)])
            assert_is_value(strong_dict, expected)
            assert_is_value(
                strong_dict.popitem(),
                SequenceValue(
                    tuple, [(False, TypedValue(int)), (False, TypedValue(str))]
                ),
            )
            assert_is_value(strong_dict, expected)

    @assert_passes()
    def test_copy_and_update(self):
        from typing import Dict

        def capybara():
            d1: Dict[str, int] = {"x": 1}
            d1_val = GenericValue(dict, [TypedValue(str), TypedValue(int)])
            assert_is_value(d1, d1_val)
            d1[1] = 3  # E: incompatible_argument
            d2 = d1.copy()
            assert_is_value(
                d2,
                DictIncompleteValue(
                    dict, [KVPair(TypedValue(str), TypedValue(int), is_many=True)]
                ),
            )
            d2[1] = 3
            assert_is_value(
                d2,
                DictIncompleteValue(
                    dict,
                    [
                        KVPair(TypedValue(str), TypedValue(int), is_many=True),
                        KVPair(KnownValue(1), KnownValue(3)),
                    ],
                ),
            )


class TestDictDelitem(TestNameCheckVisitorBase):
    @assert_passes()
    def test_incomplete(self) -> None:
        d1 = {}
        d2 = {"a": 1, "b": 2}

        def capybara() -> None:
            del d1["a"]  # ok
            assert_is_value(d1, KnownValue({}))
            del d2["a"]  # ok
            assert_is_value(
                d2, DictIncompleteValue(dict, [KVPair(KnownValue("b"), KnownValue(2))])
            )

        def pacarana() -> None:
            d = {"a": 1, "b": 2}
            del d["a"]
            assert_is_value(
                d, DictIncompleteValue(dict, [KVPair(KnownValue("b"), KnownValue(2))])
            )
            del d["c"]  # ok
            assert_is_value(
                d, DictIncompleteValue(dict, [KVPair(KnownValue("b"), KnownValue(2))])
            )

    @assert_passes()
    def test_typed(self) -> None:
        from typing import Any, Dict

        def capybara(d: Dict[str, int]) -> None:
            del d["x"]
            del d[1]  # E: incompatible_argument

        def pacarana(d: Dict[Any, Any]) -> None:
            del d["x"]
            del d[1]
            del d[{}]  # E: unhashable_key

    # typing_extensions 4.13.0+
    @skip_if(not hasattr(typing_extensions, "TypeForm"))
    @assert_passes()
    def test_typeddict(self) -> None:
        from typing_extensions import NotRequired, ReadOnly, TypedDict

        class TD(TypedDict):
            a: str
            b: NotRequired[int]
            c: ReadOnly[str]

        class ClosedTD(TypedDict, closed=True):
            a: str
            b: NotRequired[int]

        class ExtraItemsTD(TypedDict, extra_items=int):
            a: str
            b: NotRequired[int]

        class ReadOnlyExtraItemsTD(TypedDict, extra_items=ReadOnly[int]):
            a: str
            b: NotRequired[int]

        def capybara(
            td: TD,
            closed: ClosedTD,
            extra_items: ExtraItemsTD,
            readonly_extra: ReadOnlyExtraItemsTD,
            s: str,
        ) -> None:
            del td[1]  # E: invalid_typeddict_key
            del td["a"]  # E: incompatible_argument
            del td["b"]  # ok
            del td["c"]  # E: readonly_typeddict
            del td[s]  # E: invalid_typeddict_key

            del closed["a"]  # E: incompatible_argument
            del closed["b"]  # ok
            del closed["c"]  # E: invalid_typeddict_key
            del closed[s]  # E: invalid_typeddict_key

            del extra_items["a"]  # E: incompatible_argument
            del extra_items["b"]  # ok
            del extra_items["c"]  # ok
            del extra_items[s]  # ok

            del readonly_extra["a"]  # E: incompatible_argument
            del readonly_extra["b"]  # ok
            del readonly_extra["c"]  # E: readonly_typeddict
            del readonly_extra[s]  # E: readonly_typeddict

    # typing_extensions 4.12.0
    @skip_if(hasattr(typing_extensions, "TypeForm"))
    @assert_passes()
    def test_typeddict_legacy(self) -> None:
        from typing_extensions import NotRequired, ReadOnly, TypedDict

        class TD(TypedDict):
            a: str
            b: NotRequired[int]
            c: ReadOnly[str]

        class ClosedTD(TypedDict, closed=True):
            a: str
            b: NotRequired[int]

        class ExtraItemsTD(TypedDict, closed=True):
            a: str
            b: NotRequired[int]
            __extra_items__: int

        class ReadOnlyExtraItemsTD(TypedDict, closed=True):
            a: str
            b: NotRequired[int]
            __extra_items__: ReadOnly[int]

        def capybara(
            td: TD,
            closed: ClosedTD,
            extra_items: ExtraItemsTD,
            readonly_extra: ReadOnlyExtraItemsTD,
            s: str,
        ) -> None:
            del td[1]  # E: invalid_typeddict_key
            del td["a"]  # E: incompatible_argument
            del td["b"]  # ok
            del td["c"]  # E: readonly_typeddict
            del td[s]  # E: invalid_typeddict_key

            del closed["a"]  # E: incompatible_argument
            del closed["b"]  # ok
            del closed["c"]  # E: invalid_typeddict_key
            del closed[s]  # E: invalid_typeddict_key

            del extra_items["a"]  # E: incompatible_argument
            del extra_items["b"]  # ok
            del extra_items["c"]  # ok
            del extra_items[s]  # ok

            del readonly_extra["a"]  # E: incompatible_argument
            del readonly_extra["b"]  # ok
            del readonly_extra["c"]  # E: readonly_typeddict
            del readonly_extra[s]  # E: readonly_typeddict


class TestSequenceGetItem(TestNameCheckVisitorBase):
    # slice is generic in newer typeshed
    @assert_passes(settings={ErrorCode.missing_generic_parameters: False})
    def test_list(self):
        from typing import List

        from typing_extensions import Literal

        def capybara(lst: List[int], i: int, s: slice, unannotated) -> None:
            assert_type(lst[0], int)
            assert_type(lst[-1], int)
            assert_type(lst[:1], list[int])
            assert_type(lst[i], int)
            assert_type(lst[s], list[int])
            assert_is_value(lst[unannotated], AnyValue(AnySource.from_another))

            empty = []
            assert_is_value(empty[0], AnyValue(AnySource.unreachable))
            assert_is_value(empty[1:], KnownValue([]))
            assert_is_value(empty[i], AnyValue(AnySource.unreachable))
            assert_is_value(empty[s], SequenceValue(list, []))
            assert_is_value(empty[unannotated], AnyValue(AnySource.from_another))

            known = [1, 2]
            assert_type(known[0], Literal[1])
            assert_type(known[-1], Literal[2])
            assert_type(known[-5], Literal[1, 2])
            assert_is_value(known[1:], KnownValue([2]))
            assert_is_value(known[::-1], KnownValue([2, 1]))
            assert_type(known[i], Literal[1, 2])
            assert_is_value(
                known[s], make_simple_sequence(list, [KnownValue(1), KnownValue(2)])
            )
            assert_is_value(known[unannotated], AnyValue(AnySource.from_another))

    # slice is generic in newer typeshed
    @assert_passes(settings={ErrorCode.missing_generic_parameters: False})
    def test_tuple(self):
        from typing import Tuple

        from typing_extensions import Literal

        def capybara(tpl: Tuple[int, ...], i: int, s: slice, unannotated) -> None:
            assert_type(tpl[0], int)
            assert_type(tpl[-1], int)
            assert_is_value(tpl[:1], GenericValue(tuple, [TypedValue(int)]))
            assert_is_value(tpl[:], GenericValue(tuple, [TypedValue(int)]))
            assert_type(tpl[i], int)
            assert_is_value(tpl[s], GenericValue(tuple, [TypedValue(int)]))
            assert_is_value(tpl[unannotated], AnyValue(AnySource.from_another))

            empty = ()
            assert_is_value(empty[0], AnyValue(AnySource.error))  # E: incompatible_call
            assert_is_value(empty[1:], KnownValue(()))
            assert_is_value(empty[i], AnyValue(AnySource.error))  # E: incompatible_call
            assert_is_value(empty[s], SequenceValue(tuple, []))
            assert_is_value(empty[unannotated], AnyValue(AnySource.from_another))

            known = (1, 2)
            assert_type(known[0], Literal[1])
            assert_type(known[-1], Literal[2])
            assert_is_value(
                known[-5], AnyValue(AnySource.error)  # E: incompatible_call
            )
            assert_is_value(known[1:], KnownValue((2,)))
            assert_is_value(known[::-1], KnownValue((2, 1)))
            assert_type(known[i], Literal[1, 2])
            assert_is_value(
                known[s], make_simple_sequence(tuple, [KnownValue(1), KnownValue(2)])
            )
            assert_is_value(known[unannotated], AnyValue(AnySource.from_another))

        def pacarana(nested: Tuple[Tuple[bool, int], ...]) -> None:
            assert_type(nested[0], tuple[bool, int])
            assert_type(nested[0][1], int)

    @assert_passes()
    def test_list_index(self):
        from typing_extensions import Literal

        from pycroscope.extensions import Exact

        def capybara(x):
            lst = ["a", "b", int(x)]
            assert_type(lst[0], Literal["a"])
            assert_type(lst[2], Exact[int])
            assert_type(lst[-2], Literal["b"])
            assert_type(lst[5], Literal["a", "b"] | Exact[int])

    @assert_passes()
    def test_tuple_index(self):
        from typing_extensions import Literal

        from pycroscope.extensions import Exact

        def capybara(x):
            tpl = ("a", "b", int(x))
            assert_type(tpl[0], Literal["a"])
            assert_type(tpl[2], Exact[int])
            assert_type(tpl[-2], Literal["b"])
            assert_is_value(tpl[5], AnyValue(AnySource.error))  # E: incompatible_call

    @assert_passes()
    def test_tuple_annotation(self):
        from typing import Tuple

        def capybara(tpl: Tuple[int, str, bytes]) -> None:
            assert_type(tpl[0], int)
            assert_type(tpl[-2], str)
            assert_type(tpl[2], bytes)

    @assert_passes()
    def test_list_in_lambda(self):
        from typing import List

        def capybara(words: List[str]):
            sorted_indexes = sorted(range(len(words)), key=lambda i: words[i])
            return sorted_indexes

    @assert_passes()
    def test_subclasses(self):
        import time

        class MyList(list):
            pass

        class MyTuple(tuple):
            pass

        def capybara(t: time.struct_time, ml: MyList, mt: MyTuple):
            assert_type(t[0], int)
            assert_type(t[:], tuple)
            assert_type(t[:6], tuple)

            assert_is_value(ml[0], AnyValue(AnySource.generic_argument))
            assert_type(ml[:], list)
            assert_is_value(mt[0], AnyValue(AnySource.generic_argument))
            assert_type(mt[:], tuple)


class TestDictKeys(TestNameCheckVisitorBase):
    @assert_passes(run_in_both_module_modes=True)
    def test_protocol_inference(self):
        from typing import Iterable, Protocol, TypeVar

        from typing_extensions import assert_type

        K = TypeVar("K", covariant=True)

        class HasKeys(Protocol[K]):
            def keys(self) -> Iterable[K]: ...

        def first(data: HasKeys[K]) -> K:
            return next(iter(data.keys()))

        def f(data: dict[int, str]) -> None:
            assert_type(first(data), int)

    @skip_before((3, 15))
    @assert_passes(run_in_both_module_modes=True)
    def test_frozendict(self):
        from collections import OrderedDict
        from typing import assert_type

        def freeze(
            data: dict[str, int],
            numbers: dict[int, str],
            ordered: OrderedDict[int, bytes],
        ) -> None:
            assert_type(frozendict(data), frozendict[str, int])
            assert_type(frozendict(numbers), frozendict[int, str])
            assert_type(frozendict(ordered), frozendict[int, bytes])


class TestDictGetItem(TestNameCheckVisitorBase):
    @assert_passes()
    def test_unhashable(self):
        def capybara():
            d = {}
            d[{}]  # E: unhashable_key

    @assert_passes()
    def test_invalid_typeddict_key(self):
        from typing_extensions import TypedDict

        class TD(TypedDict):
            a: int

        def capybara(td: TD):
            td[1]  # E: invalid_typeddict_key

    @assert_passes()
    def test_incomplete_value(self):
        from typing_extensions import Literal

        def capybara(a: int, unresolved):
            incomplete_value = {a: 1, "b": 2, "c": "s"}
            assert_is_value(
                incomplete_value,
                DictIncompleteValue(
                    dict,
                    [
                        KVPair(TypedValue(int), KnownValue(1)),
                        KVPair(KnownValue("b"), KnownValue(2)),
                        KVPair(KnownValue("c"), KnownValue("s")),
                    ],
                ),
            )

            assert_type(incomplete_value["b"], Literal[2])
            assert_type(incomplete_value[1], Literal[1])
            assert_is_value(
                incomplete_value[unresolved],
                MultiValuedValue([KnownValue(1), KnownValue(2), KnownValue("s")]),
            )
            # unknown key
            assert_is_value(incomplete_value["other string"], AnyValue(AnySource.error))

            # MultiValuedValue
            key = "b" if unresolved else "c"
            assert_type(incomplete_value[key], Literal[2, "s"])

    @assert_passes()
    def test_complex_incomplete(self):
        from typing import Sequence

        from typing_extensions import Literal, NotRequired, TypedDict

        class TD(TypedDict):
            a: bytes
            b: NotRequired[bool]

        def capybara(i: int, seq: Sequence[int], td: TD, s: str):
            d1 = {"a": i, "b": i + 1}
            d2 = {i: 1 for i in seq}
            d3 = {"a": 1, **d1, "b": 2, **d2}
            assert_is_value(
                d3,
                DictIncompleteValue(
                    dict,
                    [
                        KVPair(KnownValue("a"), KnownValue(1)),
                        KVPair(KnownValue("a"), TypedValue(int)),
                        KVPair(KnownValue("b"), TypedValue(int)),
                        KVPair(KnownValue("b"), KnownValue(2)),
                        KVPair(TypedValue(int), KnownValue(1), is_many=True),
                    ],
                ),
            )
            assert_type(d3[1], Literal[1])
            assert_type(d3["a"], int)
            assert_type(d3["b"], Literal[2])
            assert_type(d3[s], int)

            d4 = {**d3, **td}
            assert_type(d4[1], Literal[1])
            assert_type(d4["a"], bytes)
            assert_type(d4["b"], Literal[2] | bool)
            assert_type(d4[s], bytes | bool | Literal[2])

    @assert_passes()
    def test(self):
        from typing import Dict, Generic, TypeVar

        from typing_extensions import Literal, TypedDict

        K = TypeVar("K")
        V = TypeVar("V")

        class ReversedDict(Generic[V, K], Dict[K, V]):
            pass

        class NormalDict(Generic[K, V], Dict[K, V]):
            pass

        class TD(TypedDict):
            a: int

        def capybara(
            td: TD,
            dct: Dict[str, int],
            rev: ReversedDict[str, int],
            nd: NormalDict[int, str],
            untyped: dict,  # E: missing_generic_parameters
        ):
            d = {1: 2}
            assert_type(d[1], Literal[2])
            assert_type(td["a"], int)

            assert_type(dct["key"], int)
            assert_type(nd[1], str)
            assert_type(rev[1], str)

            untyped[[]]  # E: unhashable_key
            dct[1]  # E: incompatible_argument

    @assert_passes()
    def test_type_as_key(self):
        from typing import Type

        def capybara(d: dict, t: Type[int]):  # E: missing_generic_parameters
            d[int]
            d[t]


class TestDictSetItem(TestNameCheckVisitorBase):
    @assert_passes()
    def test_typeddict_setitem_valid(self):
        from typing_extensions import TypedDict

        class TD(TypedDict):
            x: int

        def capybara(td: TD) -> None:
            td["x"] = 42

    @assert_passes()
    def test_typeddict_non_literal_key(self):
        from typing_extensions import TypedDict

        class TD(TypedDict):
            x: int

        def capybara(td: TD) -> None:
            td[41] = 42  # E: invalid_typeddict_key

    @assert_passes()
    def test_typeddict_unrecognized_key(self):
        from typing_extensions import TypedDict

        class TD(TypedDict):
            x: int

        def capybara(td: TD) -> None:
            td["y"] = 42  # E: invalid_typeddict_key

    @assert_passes()
    def test_typeddict_bad_value(self):
        from typing_extensions import TypedDict

        class TD(TypedDict):
            x: int

        def capybara(td: TD) -> None:
            td["x"] = "y"  # E: incompatible_argument

    @assert_passes()
    def test_incomplete_value(self):
        def capybara(x: int, y: str) -> None:
            dct = {}
            assert_is_value(dct, KnownValue({}))
            dct["x"] = x
            assert_is_value(
                dct,
                DictIncompleteValue(dict, [KVPair(KnownValue("x"), TypedValue(int))]),
            )
            dct[y] = "x"
            assert_is_value(
                dct,
                DictIncompleteValue(
                    dict,
                    [
                        KVPair(KnownValue("x"), TypedValue(int)),
                        KVPair(TypedValue(str), KnownValue("x")),
                    ],
                ),
            )

    @assert_passes()
    def test_bad_key_type(self):
        from typing import Dict

        def capybara(untyped: dict) -> None:  # E: missing_generic_parameters
            dct: Dict[str, int] = {}
            dct[1] = 1  # E: incompatible_argument

            untyped[[]] = 1  # E: unhashable_key

    @assert_passes()
    def test_bad_value_type(self):
        from typing import Dict

        def capybara() -> None:
            dct: Dict[str, int] = {}
            dct["1"] = "1"  # E: incompatible_argument

    @assert_passes()
    def test_weak(self):
        def capybara(arg):
            dct = {int(k): 1 for k in arg}
            assert_is_value(
                dct,
                DictIncompleteValue(
                    dict,
                    [KVPair(TypedValue(int, exact=True), KnownValue(1), is_many=True)],
                ),
            )
            dct["x"] = "y"
            assert_is_value(
                dct,
                DictIncompleteValue(
                    dict,
                    [
                        KVPair(
                            TypedValue(int, exact=True), KnownValue(1), is_many=True
                        ),
                        KVPair(KnownValue("x"), KnownValue("y")),
                    ],
                ),
            )


class TestIssubclass(TestNameCheckVisitorBase):
    @assert_passes()
    def test_isinstance_with_generic_classinfo(self) -> None:
        from typing import TypeVar

        from typing_extensions import assert_type

        T = TypeVar("T")

        def capybara(x: object, typ: type[T]) -> None:
            if isinstance(x, typ):
                assert_type(x, T)

    @assert_passes()
    def test_isinstance_with_generic_classinfo_negative_narrowing(self) -> None:
        from typing import TypeVar

        from typing_extensions import assert_type

        T = TypeVar("T")

        def capybara(x: int | str, typ: type[int]) -> None:
            if isinstance(x, typ):
                assert_type(x, int)
            else:
                assert_type(x, int | str)

        def acouchi(x: int | str | bytes, typ: type[str]) -> None:
            if isinstance(x, typ):
                assert_type(x, str)
            else:
                assert_type(x, int | str | bytes)

        def pacarana(x: object, typ: type[T]) -> None:
            if isinstance(x, typ):
                assert_type(x, T)
            else:
                assert_type(x, object)

    @assert_passes()
    def test_isinstance_with_local_namedtuple_classinfo(self) -> None:
        from typing import NamedTuple

        from typing_extensions import assert_type

        from pycroscope.extensions import Exact

        class ImplReturn(NamedTuple):
            return_value: object
            constraint: int
            no_return_unless: str

        def capybara(x: ImplReturn | list[int], y: object) -> None:
            if isinstance(x, ImplReturn):
                assert_type(x, ImplReturn)
                x = ImplReturn(y, x.constraint, x.no_return_unless)
                assert_type(x, Exact[ImplReturn])
            else:
                assert_type(x, list[int])

    @assert_passes()
    def test(self) -> None:
        def capybara(x: type, y):
            assert_type(x, type)
            if issubclass(x, str):
                assert_is_value(x, SubclassValue(TypedValue(str)))
            if issubclass(y, (int, str)):
                assert_is_value(
                    y,
                    MultiValuedValue(
                        [SubclassValue(TypedValue(int)), SubclassValue(TypedValue(str))]
                    ),
                )

    @assert_passes()
    def test_negative_narrowing(self) -> None:
        from typing import Type, Union

        def capybara(x: Union[Type[str], Type[int]]) -> None:
            assert_is_value(
                x, SubclassValue(TypedValue(str)) | SubclassValue(TypedValue(int))
            )
            if issubclass(x, str):
                assert_is_value(x, SubclassValue(TypedValue(str)))
            else:
                assert_is_value(x, SubclassValue(TypedValue(int)))

    @assert_passes()
    def test_combined_isinstance_and_issubclass_narrow_generic_any(self) -> None:
        from typing import TypeVar

        T = TypeVar("T")

        class Base:
            pass

        def get_value() -> T:
            raise NotImplementedError

        def takes_base_model(cls: type[Base]) -> None:
            pass

        def capybara() -> None:
            typ = get_value()
            assert_is_value(typ, AnyValue(AnySource.generic_argument))
            if isinstance(typ, type) and issubclass(typ, Base):
                assert_is_value(
                    typ,
                    AnyValue(AnySource.generic_argument)
                    & SubclassValue(TypedValue(Base)),
                )
                takes_base_model(typ)

    @assert_passes()
    def test_rejects_invalid_classinfo(self) -> None:
        from typing import Mapping

        from typing_extensions import (
            Protocol,
            TypeAliasType,
            TypedDict,
            runtime_checkable,
        )

        Alias = TypeAliasType("Alias", int)

        class TD(TypedDict):
            x: int

        class P(Protocol):
            def f(self) -> int: ...

        @runtime_checkable
        class RP(Protocol):
            def f(self) -> int: ...

        def capybara(obj: object, cls: type[object]) -> None:
            isinstance(obj, Alias)  # E: incompatible_argument
            issubclass(cls, Alias)  # E: incompatible_argument
            isinstance(obj, TD)  # E: incompatible_argument
            issubclass(cls, TD)  # E: incompatible_argument
            isinstance(obj, P)  # E: incompatible_argument
            issubclass(cls, P)  # E: incompatible_argument
            isinstance(obj, list[int])  # E: incompatible_argument
            issubclass(cls, list[int])  # E: incompatible_argument
            isinstance(obj, RP)
            issubclass(cls, RP)
            isinstance(obj, Mapping)
            issubclass(cls, Mapping)

    @assert_passes()
    def test_rejects_data_protocol_for_issubclass(self) -> None:
        from typing import Protocol, runtime_checkable

        @runtime_checkable
        class DataProtocol(Protocol):
            name: str

            def method1(self) -> int: ...

        @runtime_checkable
        class NonDataProtocol(Protocol):
            def method1(self) -> int: ...

        def capybara(cls: type[object]) -> None:
            issubclass(cls, DataProtocol)  # E: incompatible_argument
            issubclass(cls, (NonDataProtocol, DataProtocol))  # E: incompatible_argument
            issubclass(cls, NonDataProtocol)

    @assert_passes()
    def test_runtime_checkable_protocol_unsafe_overlap(self) -> None:
        from typing import Protocol, runtime_checkable

        @runtime_checkable
        class Proto(Protocol):
            def method1(self, arg: int) -> int: ...

        @runtime_checkable
        class NonDataProtocol(Protocol):
            def method1(self) -> int: ...

        class ConcreteA:
            def method1(self, arg: str) -> None:
                pass

        class ConcreteB:
            method1: int = 1

        class Good:
            def method1(self, arg: int) -> int:
                return arg

        def capybara() -> None:
            both = (Proto, NonDataProtocol)
            isinstance(ConcreteA(), Proto)  # E: incompatible_argument
            isinstance(ConcreteB(), both)  # E: incompatible_argument
            issubclass(ConcreteA, both)  # E: incompatible_argument
            isinstance(Good(), Proto)
            issubclass(Good, Proto)


class TestCallableGuards(TestNameCheckVisitorBase):
    @assert_passes()
    def test_callable(self):
        from pycroscope.signature import ANY_SIGNATURE

        def capybara(o: object) -> None:
            assert_type(o, object)
            if callable(o):
                assert_is_value(o, CallableValue(ANY_SIGNATURE))

    @assert_passes()
    def test_isfunction(self):
        import inspect
        from types import FunctionType

        def capybara(o: object) -> None:
            assert_type(o, object)
            if inspect.isfunction(o):
                assert_type(o, FunctionType)


class TestAssertType(TestNameCheckVisitorBase):
    @assert_passes()
    def test_assert_type(self):
        from typing import Any

        from typing_extensions import Literal, assert_type

        def capybara(x: object, unannotated, explicit_any: Any) -> None:
            assert_type(x, object)

            val = assert_type(1, Literal[1])
            assert_type(val, Literal[1])

            assert_type(unannotated, Any)
            assert_type(explicit_any, Any)

            assert_type(x, int)  # E: inference_failure

    @assert_passes()
    def test_bare_callable_equivalent_to_ellipsis_any(self):
        from typing import Any, Callable

        from typing_extensions import assert_type

        def capybara(val: Callable) -> None:
            assert_type(val, Callable[..., Any])

    @assert_passes()
    def test_equivalence(self):
        from typing_extensions import Literal, Protocol, TypedDict, Union, assert_type

        class TD1(TypedDict):
            a: int

        class TD2(TypedDict):
            a: int

        class P1(Protocol):
            a: int

        class P2(Protocol):
            a: int

        def func(td1: TD1, p1: P1, i: int, int_str: Union[int, str]) -> None:
            assert_type(td1, TD2)
            assert_type(p1, P2)
            assert_type(i, Union[int, Literal[1]])
            assert_type(int_str, Union[int, bool, str])

    @assert_passes()
    def test_rejections(self):
        from typing import Any

        from typing_extensions import assert_type

        def capybara(x: int, y: Any):
            assert_type(x, object)  # E: inference_failure
            assert_type(x, Any)  # E: inference_failure
            assert_type(y, object)  # E: inference_failure
            assert_type(y, int)  # E: inference_failure

    @assert_passes()
    def test_any_in_union(self):
        from typing import Any

        from typing_extensions import assert_type

        def capybara(unannotated, explicit: Any, cond: bool):
            assert_type(unannotated if cond else explicit, Any)

    @assert_passes()
    def test_complex_equivalence(self):
        from typing_extensions import Callable, Unpack, assert_type

        def func2(
            c1: Callable[[float], int] | Callable[[int], float],
            l1: list[float],
            t1: tuple[int | str],
            t2: tuple[int, ...],
            t3: tuple[Unpack[tuple[int, ...]], int],
        ) -> None:
            assert_type(c1, Callable[[int], float])
            assert_type(l1, list[float | int])
            assert_type(t1, tuple[int] | tuple[str])
            assert_type(
                t2, tuple[()] | tuple[int, Unpack[tuple[int]]]  # E: inference_failure
            )
            assert_type(t2, tuple[()] | tuple[int, Unpack[tuple[int, ...]]])
            assert_type(t3, tuple[int, Unpack[tuple[int, ...]]])

    @assert_passes()
    def test_decomposition(self):
        import enum

        from typing_extensions import Literal, Unpack, assert_type

        class X(enum.Enum):
            A = 1
            B = 2

        def capybara(
            x: Literal[True, False],
            y: Literal[X.A, X.B],
            z: tuple[()] | tuple[int, Unpack[tuple[int, ...]]],
        ) -> None:
            assert_type(x, bool)
            assert_type(y, X)
            assert_type(z, tuple[int, ...])


class TestNamedTuple(TestNameCheckVisitorBase):
    @assert_passes()
    def test_namedtuple(self):
        from typing import NamedTuple

        def capybara() -> None:
            NamedTuple("x", [("y", int)], z=str)  # E: incompatible_call
            NamedTuple("x", [("y", int)])  # ok

    @only_before((3, 15))
    @assert_passes()
    def test_deprecated_forms(self):
        from typing import NamedTuple

        def capybara() -> None:
            NamedTuple("x", y=int)  # E: deprecated
            NamedTuple("x")  # E: deprecated
            NamedTuple("x", None)  # E: deprecated

    @only_before((3, 13))
    @assert_passes()
    def test_namedtuple_before_3_13(self):
        from typing import NamedTuple

        def capybara() -> None:
            NamedTuple("x", None, y=int)  # E: incompatible_call

    @skip_before((3, 13))
    @only_before((3, 15))
    @assert_passes()
    def test_namedtuple_3_13_and_3_14(self):
        from typing import NamedTuple

        def capybara() -> None:
            # Both _namedtuple_impl and NamedTuple itself reject this combination.
            NamedTuple("x", None, y=int)  # E: incompatible_call  # E: incompatible_call

    @skip_before((3, 15))
    @assert_passes(run_in_both_module_modes=True)
    def test_removed_forms(self):
        from typing import NamedTuple

        def capybara(name: str) -> None:
            NamedTuple(name, y=int)  # E: incompatible_call
            NamedTuple(name)  # E: incompatible_call
            NamedTuple("x", None, y=int)  # E: incompatible_call

            NamedTuple(name, None)  # E: incompatible_argument
            # With both arguments known, pycroscope also evaluates the call.
            # The resulting TypeError accounts for the second diagnostic.
            NamedTuple("x", None)  # E: incompatible_argument  # E: incompatible_call


class TestTypingConstructNameMatching(TestNameCheckVisitorBase):
    @assert_passes()
    def test_assignment_target_name_mismatch(self):
        from typing import NamedTuple, NewType, TypedDict, TypeVar

        from typing_extensions import ParamSpec, TypeVarTuple

        GoodTypeVar = TypeVar("GoodTypeVar")
        BadTypeVar = TypeVar("WrongTypeVar")  # E: must_have_same_name
        GoodTypeVarTuple = TypeVarTuple("GoodTypeVarTuple")
        BadTypeVarTuple = TypeVarTuple("WrongTypeVarTuple")  # E: must_have_same_name
        GoodParamSpec = ParamSpec("GoodParamSpec")
        BadParamSpec = ParamSpec("WrongParamSpec")  # E: must_have_same_name
        GoodNewType = NewType("GoodNewType", int)
        BadNewType = NewType("WrongNewType", int)  # E: must_have_same_name
        GoodNamedTuple = NamedTuple("GoodNamedTuple", [("x", int)])
        BadNamedTuple = NamedTuple(
            "WrongNamedTuple", [("x", int)]  # E: must_have_same_name
        )
        GoodTypedDict = TypedDict("GoodTypedDict", {"x": int})
        BadTypedDict = TypedDict("WrongTypedDict", {"x": int})  # E: must_have_same_name
        print(
            GoodTypeVar,
            BadTypeVar,
            GoodTypeVarTuple,
            BadTypeVarTuple,
            GoodParamSpec,
            BadParamSpec,
            GoodNewType,
            BadNewType,
            GoodNamedTuple,
            BadNamedTuple,
            GoodTypedDict,
            BadTypedDict,
        )

    @assert_passes(allow_import_failures=True)
    def test_assignment_target_name_checks_keyword_name_arguments(self):
        from random import random

        from typing_extensions import NewType

        GoodNewType = NewType(tp=int, name="GoodNewType")
        maybe_name = "MaybeNewType" if random() else 1
        MaybeNewType = NewType(tp=int, name=maybe_name)
        object_name: object = "ObjectNameNewType"
        ObjectNameNewType = NewType(
            tp=int,
            # E: incompatible_argument
            name=object_name,
        )
        BadNewType = NewType(tp=int, name="WrongNewType")  # E: must_have_same_name

        print(GoodNewType, MaybeNewType, ObjectNameNewType, BadNewType)

    @assert_passes()
    def test_assignment_target_name_mismatch_with_keywords(self):
        from typing_extensions import ParamSpec

        BadParamSpec = ParamSpec(name="WrongParamSpec")  # E: incompatible_call
        print(BadParamSpec)

    @assert_passes()
    def test_assignment_target_name_ignores_non_simple_assignments(self):
        from typing import Any

        from typing_extensions import NewType

        NewType("NotAssigned", int)
        Chained1 = Chained2 = NewType("Chained", int)

        class Holder:
            pass

        holder: Any = Holder()
        holder.Alias = NewType("AttributeAlias", int)
        print(Chained1, Chained2, holder)


class TestTypeParameterConstructs(TestNameCheckVisitorBase):
    @assert_passes()
    def test_paramspec_impl_rejects_bound(self):
        from typing_extensions import ParamSpec

        GoodParamSpec = ParamSpec("GoodParamSpec")
        BadParamSpec = ParamSpec("BadParamSpec", bound=int)  # E: incompatible_call
        print(GoodParamSpec, BadParamSpec)

    @assert_passes()
    def test_typevartuple_impl_rejects_bound(self):
        from typing_extensions import TypeVarTuple

        GoodTypeVarTuple = TypeVarTuple("GoodTypeVarTuple")
        print(GoodTypeVarTuple)

        def make_bad_typevartuple() -> None:
            # pycroscope explicitly does not support TypeVarTuple bounds.
            BadTypeVarTuple = TypeVarTuple(
                "BadTypeVarTuple", bound=int  # E: incompatible_call
            )
            print(BadTypeVarTuple)

    @assert_passes(run_in_both_module_modes=True)
    def test_typevartuple_impl_validates_default(self):
        from typing_extensions import TypeVarTuple, Unpack

        DefaultTs = TypeVarTuple("DefaultTs", default=Unpack[tuple[str, int]])
        AnotherDefaultTs = TypeVarTuple("AnotherDefaultTs", default=Unpack[DefaultTs])
        BadTuple = TypeVarTuple(
            "BadTuple", default=tuple[str, int]  # E: invalid_type_parameter_default
        )
        BadType = TypeVarTuple(
            "BadType", default=int  # E: invalid_type_parameter_default
        )
        BadUnpack = TypeVarTuple(
            "BadUnpack", default=Unpack[list[int]]  # E: invalid_type_parameter_default
        )
        print(DefaultTs, AnotherDefaultTs, BadTuple, BadType, BadUnpack)


@skip_if(not hasattr(typing_extensions, "Sentinel"))
class TestSentinelImplementation(TestNameCheckVisitorBase):
    @assert_passes()
    def test_sentinel_name_must_match_assignment_target(self):
        from typing_extensions import Sentinel

        GOOD = Sentinel("GOOD")
        BAD = Sentinel("WRONG")  # E: sentinel_must_have_same_name
        print(GOOD, BAD)

    @pytest.mark.filterwarnings(
        "ignore:The 'repr' parameter is deprecated and will be removed in Python 3.15.:"
        "DeprecationWarning"
    )
    @assert_passes()
    def test_sentinel_repr_is_deprecated(self):
        from typing_extensions import Sentinel

        GOOD = Sentinel("GOOD")
        WITH_REPR = Sentinel("WITH_REPR", repr="<sentinel>")  # E: incompatible_call
        print(GOOD, WITH_REPR)


class TestRegex(TestNameCheckVisitorBase):
    @assert_passes()
    def test_compile(self):
        import re
        from typing import Union

        def capybara(pattern: Union[str, bytes]):
            re.compile("a")
            re.compile(b"a")
            re.compile(pattern)
            re.compile("[")  # E: incompatible_call
            re.compile(b"[")  # E: incompatible_call

            re.sub(r"a", "b", "c")
            re.sub(rb"(", b"b", b"c")  # E: incompatible_call

            re.match(r"a", "b")
            re.match(rb"(", b"b")  # E: incompatible_call

    @assert_passes()
    def test_extension(self):
        from typing_extensions import Annotated

        from pycroscope.extensions import ValidRegex

        def f(x: Annotated[str, ValidRegex()]):
            pass

        def capybara():
            f("x")
            f(r"[")  # E: invalid_regex

    @assert_passes()
    def test_extension_on_object_and_union(self):
        from typing_extensions import Annotated, Literal

        from pycroscope.extensions import ValidRegex

        def f(x: Annotated[object, ValidRegex()]):
            pass

        def capybara(unannotated, bad: Literal["[", "("]):
            f("x")
            f(bad)  # E: invalid_regex
            f(1)
            f(unannotated)


class TestOperatorGetItem(TestNameCheckVisitorBase):
    @assert_passes()
    def test_type(self):
        from operator import getitem
        from types import GenericAlias
        from unittest.mock import ANY

        from typing_extensions import Literal, assert_type

        from pycroscope.value import (
            GenericValue,
            KnownValue,
            SyntheticTypeFormValue,
            assert_is_value,
        )

        type_1 = GenericAlias(type, (1,))
        stfv = SyntheticTypeFormValue(
            GenericValue(type, [TypedValue(int)]), KnownValue(type[int]), ANY
        )

        def capybara(x):
            assert_type(getitem(type, x), GenericAlias)
            assert_type(getitem(type, 1), Literal[type_1])  # E: invalid_annotation
            assert_is_value(getitem(type, int), stfv)

    @assert_passes()
    def test_synthetic_class(self):
        from operator import getitem
        from typing import Any, Generic, TypeVar

        from typing_extensions import assert_type

        T = TypeVar("T")

        def capybara(obj):
            class Bare:
                pass

            getitem(Bare, 1)  # E: unsupported_operation

            class Gen(Generic[T]):
                pass

            getitem(Gen, 1)  # E: invalid_annotation
            x: getitem(Gen, int) = obj
            assert_type(x, Gen[int])
            y: Gen = x  # E: missing_generic_parameters
            assert_type(y, Gen[Any])

            class HasCGI:
                def __class_getitem__(cls, item: int) -> int:
                    return 42

            assert_type(getitem(HasCGI, 1), int)
            getitem(HasCGI, "x")  # E: incompatible_argument

            class HasGI:
                def __getitem__(self, item: int) -> int:
                    return 42

            # TODO: this errors for the wrong reason, we bind it wrong.
            # Should be unsupported_operation.
            getitem(HasGI, 1)  # E: incompatible_call

            class Meta(type):
                def __getitem__(self, item: int) -> int:
                    return 42

            class HasMeta(metaclass=Meta):
                pass

            assert_type(getitem(HasMeta, 1), int)
            getitem(HasMeta, "x")  # E: incompatible_argument

    @assert_passes(run_in_both_module_modes=True)
    def test_subclass_value(self):
        from operator import getitem

        from typing_extensions import assert_type

        class HasCGI:
            def __class_getitem__(cls, item: int) -> int:
                return 42

        class Meta(type):
            def __getitem__(self, item: int) -> int:
                return 42

        class HasMeta(metaclass=Meta):
            pass

        def capybara(cls: type[HasCGI], cls2: type[HasMeta]):
            assert_type(getitem(cls, 1), int)
            getitem(cls, "x")  # E: incompatible_argument

            assert_type(getitem(cls2, 1), int)
            getitem(cls2, "x")  # E: incompatible_argument

    @assert_passes()
    def test_typed(self):
        from operator import getitem

        from typing_extensions import assert_type

        class HasCGIMeta(type):
            def __class_getitem__(cls, item: int) -> int:
                return 42

        class HasCGI:
            def __class_getitem__(cls, item: int) -> int:
                return 42

        class HasGI:
            def __getitem__(self, item: int) -> int:
                return 42

        def capybara(has_cgi_meta: HasCGIMeta, has_cgi: HasCGI, has_gi: HasGI):
            assert_type(getitem(has_cgi_meta, 1), int)
            getitem(has_cgi_meta, "x")  # E: incompatible_argument

            getitem(has_cgi, 1)  # E: unsupported_operation

            assert_type(getitem(has_gi, 1), int)
            getitem(has_gi, "x")  # E: incompatible_argument

    @assert_passes()
    def test_typed_from_stdlib(self):
        from collections.abc import Sequence
        from operator import getitem

        from typing_extensions import assert_type

        def capybara(li: list[int], dsi: dict[str, int], seq: Sequence[int]):
            assert_type(getitem(li, 0), int)
            assert_type(getitem(li, slice(None)), list[int])
            assert_type(getitem(dsi, "key"), int)
            assert_type(getitem(seq, 0), int)
            assert_type(getitem(seq, slice(None)), Sequence[int])

    @assert_passes()
    def test_typeddict(self):
        from operator import getitem

        from typing_extensions import TypedDict, assert_type

        class TD(TypedDict):
            x: int

        def capybara(td: TD):
            assert_type(getitem(td, "x"), int)
            getitem(td, "y")  # E: invalid_typeddict_key

    @assert_passes()
    def test_known(self):
        from operator import getitem

        from typing_extensions import LiteralString, assert_type

        def capybara(i: int) -> None:
            assert_type(getitem("x", i), LiteralString)

            # Maybe we'll infer Literal["x"] here at some point
            assert_type(getitem("x", 0), LiteralString)
            getitem("x", "y")  # E: incompatible_argument

    @assert_passes()
    def test_known_as_type(self):
        import types
        from operator import getitem
        from typing import TypeVar
        from unittest.mock import ANY

        from pycroscope.value import (
            GenericValue,
            SyntheticTypeFormValue,
            TypedValue,
            assert_is_value,
        )

        T = TypeVar("T")

        stfv = SyntheticTypeFormValue(
            GenericValue(list, [TypedValue(int)]), TypedValue(types.GenericAlias), ANY
        )

        def capybara(i: int) -> None:
            assert_is_value(getitem(list, int), stfv)

            stfv1 = getitem(list, T)
            assert_is_value(getitem(stfv1, int), stfv)
