# static analysis: ignore
import sys
import types
from collections import namedtuple

import pytest

from .test_name_check_visitor import TestNameCheckVisitorBase
from .test_node_visitor import assert_passes


class TestNamedTuple(TestNameCheckVisitorBase):
    @assert_passes(run_in_both_module_modes=True)
    def test_constructor_defaults(self):
        from typing import NamedTuple

        from typing_extensions import Literal, TypedDict, assert_type

        class Point(NamedTuple):
            x: int = 0
            units: str = "meters"

        class Options(TypedDict, total=False, closed=True):
            units: Literal["feet"]

        def check(options: Options) -> None:
            point = Point()
            assert_type(point.x, Literal[0])
            assert_type(point[1], Literal["meters"])
            x, units = Point(1)
            assert_type(x, Literal[1])
            assert_type(units, Literal["meters"])
            assert_type(Point(units="feet").units, Literal["feet"])
            assert_type(Point(**options).units, Literal["meters", "feet"])

    @assert_passes(run_in_both_module_modes=True)
    def test_constructor_field_types(self):
        from typing import NamedTuple

        from typing_extensions import Literal, assert_type

        class Event(NamedTuple):
            kind: str
            data: object
            number: int = 0

        def consume(event: Event) -> None: ...

        def check(data: bytes) -> None:
            event = Event(data=data, kind="start")
            consume(event)
            assert_type(event.kind, Literal["start"])
            assert_type(event.data, bytes)
            assert_type(event.number, Literal[0])
            assert_type(event[0], Literal["start"])
            assert_type(event[1:], tuple[bytes, Literal[0]])
            kind, payload, _ = event
            assert_type(kind, Literal["start"])
            assert_type(payload, bytes)
            event.kind = "stop"  # E: incompatible_assignment

    @pytest.mark.parametrize("runtime_kind", [None, "direct", "subclass"])
    def test_stub_namedtuple_methods(self, monkeypatch, runtime_kind):
        if runtime_kind is not None:
            Point = namedtuple("Point", "x")
            if runtime_kind == "subclass":

                class Point(Point):
                    __slots__ = ()

            class Child(Point):
                pass

            module = types.ModuleType("_pycroscope_tests.namedtuple")
            for cls in (Point, Child):
                cls.__module__ = module.__name__
                cls.__qualname__ = cls.__name__
                setattr(module, cls.__name__, cls)
            monkeypatch.setitem(sys.modules, module.__name__, module)

        self.assert_passes(
            """
            from typing import Any
            from typing_extensions import assert_type

            def capybara():
                from _pycroscope_tests.namedtuple import (
                    Child, CustomPoint, ExtensionPoint, Point,
                )

                def check(p: Point, child: Child) -> None:
                    assert_type(p._replace(x=1), Point)
                    assert_type(p._asdict(), dict[str, Any])
                    assert_type(Point._make([1]), Point)
                    assert_type(child._replace(x=1), Child)
                    assert_type(child._asdict(), dict[str, Any])
                    assert_type(Child._make([1]), Child)
                    assert_type(p.x, int)
                    assert_type(p._fields, tuple[str, ...])
                    p.missing_method()  # E: undefined_attribute

                def check_extensions(p: ExtensionPoint, custom: CustomPoint) -> None:
                    assert_type(p._replace(x=1), ExtensionPoint)
                    assert_type(p._asdict(), dict[str, Any])
                    assert_type(ExtensionPoint._make([1]), ExtensionPoint)
                    assert_type(custom._asdict(), dict[str, int])
            """,
            run_in_both_module_modes=True,
        )

    @assert_passes(allow_import_failures=True)
    def test_namedtuple_after_import_failure(self):
        from typing import ClassVar, Generic, NamedTuple, TypeVar

        from typing_extensions import Literal, assert_type

        from pycroscope.extensions import Exact

        T = TypeVar("T")

        class Point(NamedTuple):
            x: int
            y: int
            units: str = "meters"

        p = Point(1, 2)
        assert_type(p.x, Literal[1])
        assert_type(p.units, Literal["meters"])

        class Property(NamedTuple, Generic[T]):
            name: str
            value: T

        def capybara(x: float) -> None:
            pr = Property("", x)
            typed: Exact[Property[float]] = pr
            assert_type(typed, Exact[Property[float]])
            assert_type(pr.name, Literal[""])
            assert_type(pr[1], float)
            assert_type(pr.value, float)
            Property[str]("", 3.1)  # E: incompatible_argument

        class DefaultProperty(NamedTuple, Generic[T]):
            name: str
            value: T
            units: str = "meters"

        DefaultProperty[int]("", 3)
        default_pr = DefaultProperty("", 3)
        typed_default: Exact[DefaultProperty[int]] = default_pr
        assert_type(typed_default, Exact[DefaultProperty[int]])
        assert_type(default_pr.value, Literal[3])
        assert_type(default_pr.units, Literal["meters"])
        DefaultProperty[int]("")  # E: incompatible_call

        class PointWithName(Point):
            name: str = ""

        pn = PointWithName(1, 2, "")
        assert_type(pn.name, str)

        Point(1)  # E: incompatible_call

        class Point3(NamedTuple):
            _y: int  # E: invalid_namedtuple

        class Point4(NamedTuple):
            x: ClassVar[int]  # E: invalid_qualifier

        class Location(NamedTuple):
            altitude: float = 0.0
            latitude: float  # E: invalid_namedtuple

        class BadPointWithName(Point):
            x: int = 0  # E: incompatible_override

        class Unit(NamedTuple, object):  # E: invalid_base
            name: str

    @assert_passes(allow_import_failures=True)
    def test_generic_namedtuple_specialization_uses_synthetic_new_signature(self):
        from typing import Generic, NamedTuple, TypeVar

        T = TypeVar("T")

        class Property(NamedTuple, Generic[T]):
            name: str
            value: T

        Property[str]("", "")
        Property[str]("", 3.1)  # E: incompatible_argument

    @assert_passes(run_in_both_module_modes=True)
    def test_namedtuple_subclass_after_import_failure_uses_base_constructor(self):
        from typing import NamedTuple

        from typing_extensions import assert_type

        from pycroscope.extensions import Exact

        class Base(NamedTuple):
            x: int
            y: int

        class Child(Base):
            label: str = ""

        def capybara(x: int, y: int):
            child = Child(x, y)
            assert_type(child, Exact[Child])
            assert_type(child.x, int)
            child.label.upper()
            assert_type(child[0], int)
            assert_type(child[1], int)

        def g(value: Child) -> None:
            x, y = value
            assert_type(x, int)
            assert_type(y, int)

        def f() -> None:
            child = Child(1, 2)
            child[2]  # E: incompatible_call
            _x, _y, _label = child  # E: bad_unpack
            Child("")  # E: incompatible_call
            Child(1, 2, 3)  # E: incompatible_call

    @assert_passes(allow_import_failures=True)
    def test_specialized_namedtuple_base_after_import_failure(self):
        from typing import Generic, NamedTuple, TypeVar

        from typing_extensions import assert_type

        T = TypeVar("T")

        class Base(NamedTuple, Generic[T]):
            value: T

        class Child(Base[int]):
            label: str = ""

        def capybara(value: int) -> None:
            child = Child(value)
            assert_type(child.value, int)
            assert_type(child.label, str)

        Child("x")  # E: incompatible_argument

    @assert_passes()
    def test_namedtuple_attribute_is_immutable(self):
        from typing import NamedTuple

        class Point(NamedTuple):
            x: int

        p = Point(1)

        def mutate() -> None:
            p.x = 2  # E: incompatible_assignment
            del p.x  # E: incompatible_assignment

    @assert_passes()
    def test_namedtuple_attribute_is_immutable_for_intersections(self):
        from typing import NamedTuple

        from pycroscope.extensions import Intersection

        class PointA(NamedTuple):
            x: int

        class PointB(NamedTuple):
            x: int

        def mutate(p: Intersection[PointA, PointB]) -> None:
            p.x = 2  # E: incompatible_assignment
            del p.x  # E: incompatible_assignment

    @assert_passes(run_in_both_module_modes=True)
    def test_namedtuple_attribute_is_immutable_after_import_failure(self):
        from typing import NamedTuple

        class Point(NamedTuple):
            x: int

        p = Point(1)

        def capybara() -> None:
            p.x = 2  # E: incompatible_assignment
            del p.x  # E: incompatible_assignment

    @assert_passes()
    def test_namedtuple_attribute_is_immutable_for_unions(self):
        from typing import NamedTuple

        class Point(NamedTuple):
            x: int

        class Mutable:
            x: int

        def mutate(p: Point | Mutable) -> None:
            p.x = 2  # E: incompatible_assignment
            del p.x  # E: incompatible_assignment

    @assert_passes()
    def test_local_namedtuple_attribute_is_immutable(self):
        import collections

        def capybara() -> None:
            Point = collections.namedtuple("Point", ["x"])
            p = Point(1)
            p.x = 2  # E: incompatible_assignment
            del p.x  # E: incompatible_assignment

    @assert_passes()
    def test_namedtuple_subclass_classmethod_forward_ref(self):
        from collections import namedtuple

        class BasicAuth(namedtuple("BasicAuth", ["login", "password", "encoding"])):
            @classmethod
            def decode(cls, auth_header: str, encoding: str = "latin1") -> "BasicAuth":
                return cls(auth_header, "", encoding)

    @assert_passes()
    def test_local_namedtuple_signature_lookup_does_not_crash(self):
        import inspect
        from typing import NamedTuple

        from typing_extensions import Literal, assert_type

        from pycroscope.value import KnownValue, assert_is_value

        class Params(NamedTuple):
            x: int
            y: float = 0.0

        def capybara() -> None:
            params = Params(1)
            inspect.signature(Params)
            assert_type(params.x, Literal[1])
            assert_is_value(params.y, KnownValue(0.0))

    @assert_passes(allow_import_failures=True)
    def test_except_local_namedtuple_signature_lookup_does_not_crash(self):
        import inspect
        from typing import NamedTuple

        try:
            from definitely_missing_namedtuple_module import Params
        except ImportError:

            class Params(NamedTuple):  # type: ignore[no-redef]
                x: int
                y: float = 0.0

        def capybara() -> None:
            params = Params(1)
            inspect.signature(Params)
            params.x
            params.y

    @assert_passes(run_in_both_module_modes=True)
    def test_namedtuple_tuple_operations(self):
        from typing import NamedTuple

        from typing_extensions import assert_type

        class Point(NamedTuple):
            x: int
            y: int
            units: str = "meters"

        def f(x: int, y: int, units: str) -> None:
            p = Point(x, y, units)
            assert_type(p[0], int)
            assert_type(p[1], int)
            assert_type(p[2], str)
            assert_type(p[-1], str)
            assert_type(p[-2], int)
            assert_type(p[-3], int)
            assert_type(p[0:2], tuple[int, int])
            assert_type(p[0:], tuple[int, int, str])

            p[3]  # E: incompatible_call
            p[-4]  # E: incompatible_call
            p[0] = x  # E: unsupported_operation
            del p[0]  # E: unsupported_operation

            x1, y1, units1 = p
            assert_type(x1, int)
            assert_type(units1, str)
            _x2, _y2 = p  # E: bad_unpack
            _x3, _y3, _units3, _other = p  # E: bad_unpack

        class PointWithName(Point):
            name: str = ""

        def g(x: int, y: int, units: str) -> None:
            pn = PointWithName(x, y, units)
            x4, y4, units4 = pn
            assert_type(x4, int)
            assert_type(units4, str)

    @assert_passes(run_in_both_module_modes=True)
    def test_namedtuple_is_assignable_to_exact_tuple(self):
        from typing import NamedTuple

        class Point(NamedTuple):
            x: int
            y: int
            units: str = "meters"

        def capybara(p: Point) -> tuple[int, int, str]:
            exact: tuple[int, int, str] = p
            return exact

    @assert_passes()
    def test_namedtuple(self):
        import collections

        typ = collections.namedtuple("typ", "foo bar")

        def fn():
            t = typ(1, 2)
            print(t.baz)  # E: undefined_attribute

    @assert_passes()
    def test_local_namedtuple(self):
        import collections
        from typing import Any

        from typing_extensions import Literal, assert_type

        from pycroscope.extensions import Intersection

        def capybara():
            typ = collections.namedtuple("typ", "foo bar")
            t = typ(1, 2)
            assert_type(t.foo, Intersection[Any, Literal[1]])
            assert_type(t.bar, Intersection[Any, Literal[2]])
            with_default = collections.namedtuple("Pair", "foo bar", defaults=(2,))
            assert_type(with_default(1).bar, Intersection[Any, Literal[2]])
            print(t.baz)  # E: undefined_attribute
            typ(1, 2, 3)  # E: incompatible_call
            typ(1)  # E: incompatible_call

    @assert_passes()
    def test_annotated_local_namedtuple(self):

        from typing import NamedTuple

        from typing_extensions import Literal, assert_type

        def capybara():
            typ = NamedTuple("typ", [("foo", int), ("bar", str)])
            t = typ(1, "x")
            assert_type(t.foo, Literal[1])
            assert_type(t.bar, Literal["x"])
            print(t.baz)  # E: undefined_attribute
            typ(1, "2", 3)  # E: incompatible_call
            typ(1)  # E: incompatible_call
