# static analysis: ignore

from .test_name_check_visitor import TestNameCheckVisitorBase
from .test_node_visitor import assert_passes


class TestDataclass(TestNameCheckVisitorBase):
    @assert_passes(run_in_both_module_modes=True)
    def test_frozen_constructor_defaults(self):
        from dataclasses import dataclass, field

        from typing_extensions import Literal, assert_type

        def make_data() -> bytes:
            return b""

        @dataclass(frozen=True)
        class Base:
            kind: str = "start"

        @dataclass(frozen=True)
        class Event(Base):
            count: int = field(default=0, kw_only=True)
            data: object = field(default_factory=make_data)
            source: object = None

        def check() -> None:
            event = Event()
            assert_type(event.kind, Literal["start"])
            assert_type(event.count, Literal[0])
            assert_type(event.data, bytes)
            assert_type(event.source, None)
            other = Event("stop", count=1, data="custom")
            assert_type(other.kind, Literal["stop"])
            assert_type(other.count, Literal[1])
            assert_type(other.data, Literal["custom"])

    @assert_passes(run_in_both_module_modes=True)
    def test_frozen_constructor_field_types(self):
        from dataclasses import dataclass, field, replace

        from typing_extensions import Literal, assert_type

        @dataclass(frozen=True)
        class Base:
            kind: str

        @dataclass(frozen=True)
        class Event(Base):
            count: int = 0
            data: object = field(kw_only=True)

        def consume(event: Event) -> None: ...

        def check(data: bytes, other: Event, events: list[Event]) -> None:
            event = Event("start", data=data)
            consume(event)
            print(other is event, event is other, events == [event])
            assert_type(event.kind, Literal["start"])
            assert_type(event.data, bytes)
            assert_type(event.count, Literal[0])
            assert_type(replace(event, kind="stop").kind, str)
            either = event if data else Event("pause", data=data)
            assert_type(replace(either, kind="stop").kind, str)
            event.kind = "stop"  # E: incompatible_assignment

    @assert_passes(run_in_both_module_modes=True)
    def test_frozen_fields_do_not_freeze_contents(self):
        from dataclasses import InitVar, dataclass

        from typing_extensions import Literal, assert_type

        @dataclass(frozen=True, slots=True)
        class Batch:
            items: list[int]
            source: InitVar[str]
            label: str = "batch"

        def check() -> None:
            batch = Batch([1], "local")
            batch.items.append(2)
            assert_type(batch.items, list[int])
            assert_type(batch.label, Literal["batch"])
            print(batch.source)  # E: undefined_attribute

    @assert_passes(run_in_both_module_modes=True)
    def test_constructor_field_types_can_change(self):
        from dataclasses import dataclass

        from typing_extensions import assert_type

        @dataclass
        class Mutable:
            x: int

        @dataclass(frozen=True)
        class Custom:
            x: int

            def __init__(self, x: int) -> None:
                object.__setattr__(self, "x", x + 1)

        @dataclass(frozen=True)
        class Adjusted:
            x: int

            def __post_init__(self) -> None:
                object.__setattr__(self, "x", self.x + 1)

        def check() -> None:
            assert_type(Mutable(1).x, int)
            assert_type(Custom(1).x, int)
            assert_type(Adjusted(1).x, int)

    @assert_passes()
    def test_only_known_attributes(self):
        from dataclasses import dataclass
        from typing import NamedTuple

        @dataclass
        class DC:
            a: int

        class NT(NamedTuple):
            a: int

        def capybara(dc: DC, nt: NT) -> None:
            assert_type(dc.a, int)
            assert_type(nt.a, int)

            dc.b  # E: undefined_attribute
            nt.b  # E: undefined_attribute

    @assert_passes()
    def test_union(self):
        from dataclasses import dataclass
        from typing import Union

        @dataclass
        class Capybara:
            attr: int

        @dataclass
        class Paca:
            attr: str

        def test(x: Union[Capybara, Paca]) -> None:
            assert_is_value(
                x.attr, MultiValuedValue([TypedValue(int), TypedValue(str)])
            )

    @assert_passes(run_in_both_module_modes=True)
    def test_dataclass_comparison_after_import_failure(self):
        from dataclasses import dataclass

        @dataclass(order=True)
        class DC1:
            a: str
            b: int

        @dataclass(order=True)
        class DC2:
            a: str
            b: int

        dc1_1 = DC1("", 0)
        dc2_1 = DC2("hi", 2)

        def capybara() -> None:
            if dc1_1 < dc2_1:  # E: unsupported_operation
                pass

            if dc1_1 != dc2_1:
                pass

    @assert_passes()
    def test_frozen_dataclass_disallows_instance_attribute_assignment(self):
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class Frozen:
            value: int

        def mutate() -> None:
            frozen = Frozen(1)
            frozen.value = 2  # E: incompatible_assignment

    @assert_passes(run_in_both_module_modes=True)
    def test_dataclass_rejects_classvar_instance_override_mismatch(self):
        from dataclasses import dataclass
        from typing import ClassVar

        @dataclass
        class Base:
            x: int
            y: ClassVar[int] = 1

        @dataclass
        class Child(Base):
            x: ClassVar[int]  # E: incompatible_override
            y: int  # E: incompatible_override

    @assert_passes()
    def test_classvar_access_on_dataclass_instance_uses_declared_type(self):
        from dataclasses import dataclass
        from typing import ClassVar

        @dataclass
        class DC:
            a: ClassVar[int] = 0
            b: str

        dc = DC("")
        assert_type(dc.a, int)
        assert_type(DC.a, int)

    @assert_passes(allow_import_failures=True, allow_runtime_module_load_failure=True)
    def test_classvar_access_after_invalid_dataclasses_uses_declared_type(self):
        from dataclasses import InitVar, dataclass, field
        from typing import Callable, ClassVar, assert_type

        @dataclass  # E: invalid_dataclass
        class DC1:
            a: int = 0
            b: int

        @dataclass  # E: invalid_dataclass
        class DC2:
            a: int = field(default=1)
            b: int

        @dataclass  # E: invalid_dataclass
        class DC3:
            a: InitVar[int] = 0
            b: int

        def f(s: str) -> int:
            return int(s)

        @dataclass
        class DC:
            a: ClassVar[int] = 0
            b: str
            c: Callable[[str], int] = f

        dc = DC("")
        assert_type(dc.a, int)
        assert_type(DC.a, int)
        assert_type(dc.b, str)
        assert_type(dc.c, Callable[[str], int])

    @assert_passes()
    def test_frozen_dataclass_disallows_intersection_attribute_assignment(self):
        from dataclasses import dataclass

        from pycroscope.extensions import Intersection

        @dataclass(frozen=True)
        class FrozenA:
            value: int

        @dataclass(frozen=True)
        class FrozenB:
            value: int

        def mutate(value: Intersection[FrozenA, FrozenB]) -> None:
            value.value = 2  # E: incompatible_assignment

    @assert_passes(run_in_both_module_modes=True)
    def test_frozen_dataclass_checks_after_import_failure(self):
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class Frozen:
            value: int

        @dataclass
        class Mutable:
            value: int

        def capybara() -> None:
            frozen = Frozen(1)
            frozen.value = 2  # E: incompatible_assignment

            @dataclass
            class NonFrozenChild(Frozen):  # E: invalid_base
                pass

            @dataclass(frozen=True)
            class FrozenChild(Mutable):  # E: invalid_base
                pass

    @assert_passes(run_in_both_module_modes=True)
    def test_frozen_dataclass_base_stays_frozen_in_plain_subclass(self):
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class Frozen:
            value: int

        class Child(Frozen):
            pass

        def mutate(child: Child) -> None:
            child.value = 2  # E: incompatible_assignment

    @assert_passes()
    def test_dataclass_hashability(self):
        from dataclasses import dataclass
        from typing import Hashable

        @dataclass
        class Unhashable:
            value: int

        @dataclass(frozen=True)
        class Frozen:
            value: int

        @dataclass(eq=False)
        class NoEq:
            value: int

        @dataclass(unsafe_hash=True)
        class UnsafeHash:
            value: int

        @dataclass
        class ExplicitHash:
            value: int

            def __hash__(self) -> int:
                return 0

        @dataclass(eq=False)
        class ExplicitlyUnhashable:
            value: int
            __hash__ = None

        bad_unhashable: Hashable = Unhashable(1)  # E: incompatible_assignment
        ok_frozen: Hashable = Frozen(1)
        ok_no_eq: Hashable = NoEq(1)
        ok_unsafe_hash: Hashable = UnsafeHash(1)
        ok_explicit_hash: Hashable = ExplicitHash(1)
        # E: incompatible_assignment
        bad_explicit_none: Hashable = ExplicitlyUnhashable(1)

    @assert_passes()
    def test_dataclass_kw_only_marker_is_allowed(self):
        from dataclasses import KW_ONLY, dataclass

        @dataclass
        class DC:
            a: str
            _: KW_ONLY
            b: int = 0

        DC("hi")
        DC("hi", b=1)

    @assert_passes()
    def test_dataclass_slots_semantics(self):
        from dataclasses import dataclass

        @dataclass(slots=True)
        class Slotted:
            x: int

            def set_bad(self) -> None:
                self.y = 3  # E: incompatible_assignment

        Slotted.__slots__
        Slotted(1).__slots__

        @dataclass
        class NotSlotted:
            x: int

        @dataclass(slots=False)
        class ExplicitSlots:
            x: int
            __slots__ = ("x",)

            def set_bad(self) -> None:
                self.y = 3  # E: incompatible_assignment

        def check_errors() -> None:
            NotSlotted.__slots__  # E: undefined_attribute
            NotSlotted(1).__slots__  # E: undefined_attribute

            @dataclass(slots=True)
            class DataclassWithSlotsAttribute:  # E: invalid_dataclass
                x: int
                __slots__ = ()

    @assert_passes()
    def test_dataclass_slots_semantics_for_intersection_instances(self):
        from dataclasses import dataclass

        from pycroscope.extensions import Intersection

        @dataclass(slots=True)
        class SlottedA:
            x: int

        class Marker:
            __slots__ = ()

        class Both(SlottedA, Marker):
            __slots__ = ()

        def accepts(value: Intersection[SlottedA, Marker]) -> None:
            pass

        def mutate(value: Intersection[SlottedA, Marker]) -> None:
            value.y = 3  # E: incompatible_assignment

        accepts(Both(1))

    @assert_passes(run_in_both_module_modes=True)
    def test_dataclass_init_and_match_args_after_import_failure(self):
        from dataclasses import dataclass

        @dataclass(init=False)
        class InitDisabled:
            x: int
            y: int

        def match_init_disabled(value: InitDisabled) -> None:
            match value:
                case InitDisabled(1, 2):
                    pass

        @dataclass(match_args=False)
        class NoMatchArgs:
            x: int

        def reject_positional_patterns(value: NoMatchArgs) -> None:
            match value:
                case NoMatchArgs(1):  # E: bad_match
                    pass

        def capybara() -> None:
            InitDisabled()
            InitDisabled(1, 2)  # E: incompatible_call

    @assert_passes(run_in_both_module_modes=True)
    def test_dataclass_match_args_false_has_no_match_args(self):
        from dataclasses import dataclass

        @dataclass(match_args=False)
        class NoMatchArgs:
            x: int

        def capybara() -> None:
            NoMatchArgs.__match_args__  # E: undefined_attribute

    @assert_passes(run_in_both_module_modes=True)
    def test_dataclass_kw_only_checks_after_import_failure(self):
        from dataclasses import KW_ONLY, dataclass, field
        from typing import Literal

        from typing_extensions import assert_type

        @dataclass
        class DC1:
            a: str
            _: KW_ONLY
            b: int = 0

        @dataclass
        class DC2:
            b: int = field(kw_only=True, default=3)
            a: str

        @dataclass(kw_only=True)
        class DC3:
            a: str = field(kw_only=False)
            b: int = 0

        @dataclass
        class DC4(DC3):
            c: float

        def capybara() -> None:
            assert_type(DC1.__match_args__, tuple[Literal["a"]])
            assert_type(DC2.__match_args__, tuple[Literal["a"]])
            assert_type(DC3.__match_args__, tuple[Literal["a"]])
            assert_type(DC4.__match_args__, tuple[Literal["a"], Literal["c"]])

            DC1("hi")
            DC1(a="hi")
            DC1(a="hi", b=1)
            DC1("hi", b=1)
            DC1("hi", 1)  # E: incompatible_call

            DC2("hi")
            DC2(a="hi")
            DC2(a="hi", b=1)
            DC2("hi", b=1)
            DC2("hi", 1)  # E: incompatible_call

            DC3("hi")
            DC3(a="hi")
            DC3(a="hi", b=1)
            DC3("hi", b=1)
            DC3("hi", 1)  # E: incompatible_call

            DC4("", 0.2, b=3)
            DC4(a="", b=3, c=0.2)

    def test_dataclass_kw_only_marker_cannot_have_default(self):
        self.assert_passes(
            """
            from dataclasses import KW_ONLY, dataclass

            @dataclass
            class BadMarker:
                x: int
                _: KW_ONLY = 0  # E: invalid_dataclass
                y: int
            """,
            run_in_both_module_modes=True,
        )

    @assert_passes(run_in_both_module_modes=True)
    def test_dataclass_constructor_field_metadata_after_import_failure(self):
        from dataclasses import dataclass, field

        @dataclass
        class InventoryItem:
            x = 0
            name: str
            unit_price: float
            quantity_on_hand: int = 0

        @dataclass
        class WithInitFalse:
            a: int = field(init=False)
            b: int

        def capybara() -> None:
            InventoryItem("soap", 2.3)
            InventoryItem("name")  # E: incompatible_call

            WithInitFalse(1)
            WithInitFalse(a=1, b=2)  # E: incompatible_call

    @assert_passes(run_in_both_module_modes=True)
    def test_inferred_init_on_import_failure(self):
        from dataclasses import dataclass

        @dataclass
        class DC:
            a: int

        def capybara(dc: DC) -> None:
            dc.__init__(1)

    @assert_passes(run_in_both_module_modes=True)
    def test_dataclass_usage_features_after_import_failure(self):
        from dataclasses import dataclass, field
        from typing import Any, Callable, ClassVar, Generic, Mapping, Protocol, TypeVar

        from typing_extensions import assert_type

        T = TypeVar("T")

        @dataclass(order=True)
        class InventoryItem:
            name: str
            unit_price: float
            quantity_on_hand: int = 0

        class InventoryItemInitProto(Protocol):
            def __call__(
                self, name: str, unit_price: float, quantity_on_hand: int = ...
            ) -> None: ...

        item = InventoryItem("soap", 2.3)
        InventoryItem.__init__(item, "soap", 2.3)
        init_proto: InventoryItemInitProto = item.__init__
        item.__repr__
        item.__eq__
        item.__ne__
        item.__lt__
        item.__le__
        item.__gt__
        item.__ge__

        def parser(s: str) -> int:
            return int(s)

        @dataclass
        class WithCallableDefault:
            c: Callable[[str], int] = parser

        with_callable_default = WithCallableDefault()
        assert_type(with_callable_default.c, Callable[[str], int])

        @dataclass
        class WithBadFactory:
            a: int = field(default_factory=str)  # E: incompatible_assignment

        @dataclass
        class WithDictFactory:
            a: dict[tuple[str, int], str] = field(default_factory=dict)

        with_dict_factory = WithDictFactory()
        assert_type(with_dict_factory.a, dict[tuple[str, int], str])

        class DataclassProto(Protocol):
            __dataclass_fields__: ClassVar[dict[str, Any]]

        item_fields: Mapping[str, Any] = item.__dataclass_fields__
        cls_fields: Mapping[str, Any] = InventoryItem.__dataclass_fields__
        proto: DataclassProto = item

        @dataclass
        class Box(Generic[T]):
            value: T

        class StrBox(Box[str]):
            pass

        StrBox("")

    @assert_passes(run_in_both_module_modes=True)
    def test_dataclass_default_order_validation(self):
        from dataclasses import InitVar, dataclass, field

        @dataclass
        class DC4:
            a: int = field(repr=False)
            b: int

        @dataclass
        class DC5:
            a: int = 0
            b: int = field(init=False)

            def method(self) -> None:
                local: int = 0
                _ = local

        def capybara() -> None:
            @dataclass  # E: invalid_dataclass
            class DC1:
                a: int = 0
                b: int

            @dataclass  # E: invalid_dataclass
            class DC2:
                a: int = field(default=1)
                b: int

            @dataclass  # E: invalid_dataclass
            class DC3:
                a: InitVar[int] = 0
                b: int

            DC4(1, 2)

    @assert_passes()
    def test_dataclass_inherited_default_order_validation(self):
        from dataclasses import dataclass

        @dataclass
        class Base:
            a: int = 0

        def capybara() -> None:
            @dataclass  # E: invalid_dataclass
            class Child(Base):
                b: int

    @assert_passes()
    def test_dataclass_post_init_initvar_semantics(self):
        from dataclasses import InitVar, dataclass, field

        @dataclass
        class DC1:
            a: int
            b: int
            x: InitVar[int]
            c: int
            y: InitVar[str]

            def __post_init__(self, x: int, y: int) -> None:  # E: incompatible_override
                pass

        def f(dc1: DC1) -> None:
            dc1.x  # E: undefined_attribute
            dc1.y  # E: undefined_attribute

        @dataclass
        class DC2:
            x: InitVar[int]
            y: InitVar[str]

            def __post_init__(self, x: int) -> None:  # E: incompatible_override
                pass

        @dataclass
        class DC3:
            _name: InitVar[str] = field()
            name: str = field(init=False)

            def __post_init__(self, _name: str): ...

        @dataclass
        class DC4(DC3):
            _age: InitVar[int] = field()
            age: int = field(init=False)

            def __post_init__(self, _name: str, _age: int): ...

    @assert_passes(run_in_both_module_modes=True)
    def test_dataclass_post_init_runtime_initvar_annotation_forms(self):
        import dataclasses
        from dataclasses import dataclass

        @dataclass
        class Direct:
            x: dataclasses.InitVar[int]

            def __post_init__(self, x: int) -> None:
                pass

        @dataclass
        class Forward:
            y: "dataclasses.InitVar[int]"

            def __post_init__(self, y: int) -> None:
                pass

        def f() -> None:
            Direct(1)
            Forward(2)
            Direct(1).x  # E: undefined_attribute
            Forward(2).y  # E: undefined_attribute

    @assert_passes(run_in_both_module_modes=True)
    def test_dataclass_post_init_initvar_semantics_after_import_failure(self):
        from dataclasses import InitVar, dataclass

        @dataclass
        class DC:
            x: InitVar[int]
            y: InitVar[str]

            def __post_init__(self, x: int) -> None:  # E: incompatible_override
                pass

        def f(dc: DC) -> None:
            dc.x  # E: undefined_attribute
            dc.y  # E: undefined_attribute

    @assert_passes(run_in_both_module_modes=True)
    def test_dataclass_post_init_duplicate_initvar_name_in_inheritance(self):
        from dataclasses import InitVar, dataclass

        @dataclass
        class Base:
            x: InitVar[int]

            def __post_init__(self, x: int) -> None:
                pass

        @dataclass
        class Child(Base):
            x: InitVar[int]

            def __post_init__(self, x: int) -> None:
                pass

        Child(1)

    @assert_passes(run_in_both_module_modes=True)
    def test_dataclass_order_comparison_with_class_objects_and_non_dataclasses(self):
        from dataclasses import dataclass

        @dataclass(order=True)
        class Ordered:
            value: int

        ordered = Ordered(1)

        def compare() -> None:
            print(ordered < 1)

    @assert_passes()
    def test_attribute_checker_respects_isinstance_narrowing_for_attributes(self):
        from dataclasses import dataclass

        class Value:
            pass

        @dataclass
        class CombinedReturn:
            children: list[int]

        def f(x: Value | CombinedReturn | None) -> list[int]:
            if isinstance(x, CombinedReturn):
                return x.children
            return []

    @assert_passes(allow_import_failures=True)
    def test_generic_constructor_inference_widens_literals_in_unimportable_module(self):
        from dataclasses import dataclass
        from typing import Generic, TypeVar

        import does_not_exist  # noqa: F401
        from typing_extensions import assert_type

        from pycroscope.extensions import Exact

        T = TypeVar("T")

        class Box(Generic[T]):
            def __init__(self, value: T) -> None:
                self.value = value

        assert_type(Box(1), Exact[Box[int]])
        assert_type(Box(1.0), Exact[Box[float | int]])
        assert_type(Box(1j), Exact[Box[complex | float | int]])
        assert_type(Box(""), Exact[Box[str]])
        assert_type(Box[float](1), Exact[Box[float | int]])
        assert_type(Box[complex](1), Exact[Box[complex | float | int]])

        @dataclass
        class Data(Generic[T]):
            value: T

        assert_type(Data(1), Exact[Data[int]])


class TestDataclassReplace(TestNameCheckVisitorBase):
    @assert_passes(run_in_both_module_modes=True)
    def test_fields(self):
        from dataclasses import dataclass, field, replace
        from typing import ClassVar

        from typing_extensions import assert_type, final

        from pycroscope.extensions import Exact

        @dataclass(frozen=True)
        class Base:
            x: int

        @dataclass(frozen=True)
        class Point(Base):
            name: ClassVar[str] = "point"
            y: int = field(kw_only=True)
            total: int = field(init=False, default=0)

        @final
        @dataclass
        class Final:
            x: int

        def check(point: Point, f: Final, x: int) -> None:
            p = Point(1, y=2)
            assert_type(replace(p), Exact[Point])
            assert_type(replace(p, x=x).x, int)
            replace(p, x="bad")  # E: incompatible_argument
            replace(p, y="bad")  # E: incompatible_argument
            replace(p, total=1)  # E: incompatible_call
            replace(p, name="p")  # E: incompatible_call
            replace(p, z=1)  # E: incompatible_call
            replace(f, x="bad")  # E: incompatible_argument
            assert_type(replace(point, x=1), Point)
            replace(point, x="bad")  # E: incompatible_argument
            replace(point, z=1)  # E: incompatible_call
            replace(point, total=1)  # E: incompatible_call
            if type(point) is Point:
                replace(point, z=1)  # E: incompatible_call

    @assert_passes(run_in_both_module_modes=True)
    def test_initvar(self):
        from dataclasses import InitVar, dataclass, replace

        @dataclass
        class C:
            x: int
            token: InitVar[str]
            flag: InitVar[bool] = False

        def check(other: C) -> None:
            replace(other)  # E: incompatible_call
            replace(other, token=1)  # E: incompatible_argument
            replace(other, token="a")
            c = C(1, "a")
            replace(c)  # E: incompatible_call
            replace(c, token=1)  # E: incompatible_argument
            replace(c, token="b")
            replace(c, token="c", flag="bad")  # E: incompatible_argument

    @assert_passes(run_in_both_module_modes=True)
    def test_custom_init(self):
        from dataclasses import dataclass, field, replace

        @dataclass
        class Custom:
            x: int
            hidden: int = field(init=False)

            def __init__(self, x: int, *, scale: int, **kwargs: object) -> None:
                self.x = x * scale
                self.hidden = 1

        def check(other: Custom) -> None:
            replace(other, scale=2)
            replace(other)  # E: incompatible_call
            replace(other, scale="x")  # E: incompatible_argument
            c = Custom(1, scale=2)
            replace(c, scale=3)
            replace(c)  # E: incompatible_call
            replace(c, scale="x")  # E: incompatible_argument
            replace(c, scale=3, hidden=2)  # E: incompatible_call

    @assert_passes(run_in_both_module_modes=True)
    def test_generic(self):
        from dataclasses import dataclass, replace

        from typing_extensions import Generic, TypeVar, assert_type

        from pycroscope.extensions import Exact

        T = TypeVar("T")

        @dataclass
        class Box(Generic[T]):
            value: T

        def check(box: Exact[Box[int]], other: Box[str]) -> None:
            assert_type(replace(other, value="ok"), Box[str])
            replace(other, value=2)  # E: incompatible_argument
            assert_type(replace(box, value=2), Exact[Box[int]])
            replace(box, value="oops")  # E: incompatible_argument
            replace(Box[str]("x"), value=1)  # E: incompatible_argument

    @assert_passes(run_in_both_module_modes=True)
    def test_kwargs(self):
        from dataclasses import dataclass, replace

        from typing_extensions import TypedDict

        @dataclass
        class C:
            x: int

        class Changes(TypedDict, total=False):
            x: int

        class Bad(TypedDict, total=False):
            x: str

        def check(good: Changes, bad: Bad, dynamic: dict[str, object]) -> None:
            c = C(1)
            replace(c, **good)
            replace(c, **bad)  # E: incompatible_argument
            replace(c, **{"x": "oops"})  # E: incompatible_argument
            replace(c, **dynamic)
            replace(c, x="oops", **dynamic)  # E: incompatible_argument

    @assert_passes(run_in_both_module_modes=True)
    def test_inherited_and_union(self):
        from dataclasses import dataclass, replace

        from typing_extensions import Generic, TypeVar

        from pycroscope.extensions import Exact

        T = TypeVar("T")

        @dataclass
        class Base(Generic[T]):
            data: T

        @dataclass
        class Child(Base[int]):
            extra: str

        class Derived(Child):
            pass

        def check(
            base: Base[int],
            child: Exact[Child],
            other: Exact[Derived],
            either: Exact[Child] | Exact[Base[str]],
        ) -> None:
            replace(base, extra="new")  # E: incompatible_call
            if isinstance(base, Child):
                replace(base, extra="new")
            replace(child, data=1)
            replace(child, data="wrong")  # E: incompatible_argument
            replace(other, extra="new")
            replace(other, extra=42)  # E: incompatible_argument
            replace(either, data=42)  # E: incompatible_argument

    @assert_passes(run_in_both_module_modes=True)
    def test_forwarded_fields(self):
        from dataclasses import InitVar, dataclass, replace

        @dataclass
        class C:
            x: int

            def __init__(self, y: int) -> None:
                self.x = y

        @dataclass
        class D:
            x: int
            token: InitVar[str] = "default"

            def __init__(self, x: int, token: str) -> None:
                self.x = x

        def check() -> None:
            replace(C(1), y=1)  # E: incompatible_call
            replace(D(1, "test"))

    @assert_passes(run_in_both_module_modes=True)
    def test_replacement_on_union(self):
        from dataclasses import dataclass, replace

        @dataclass
        class Single:
            name: str
            enabled: bool

        @dataclass(init=False)
        class Group:
            names: tuple[str, ...]

            def __init__(self, items: list[str]) -> None:
                self.names = tuple(items)

        def change(value: Single | Group, new_name: object) -> None:
            replace(value, enabled=True)  # E: incompatible_call
            if isinstance(value, Single):
                replace(value, enabled=True)
                replace(value, name=new_name)  # E: incompatible_argument
                if isinstance(new_name, str):
                    replace(value, name=new_name)

    @assert_passes(run_in_both_module_modes=True)
    def test_inherited_fields_with_custom_init(self):
        from dataclasses import dataclass, replace

        @dataclass
        class Container:
            size: int

        @dataclass(init=False)
        class Batch(Container):
            items: list[int]

            def __init__(self, items: list[int]) -> None:
                super().__init__(len(items))
                self.items = items

        def update(batch: Batch, items: list[int]) -> None:
            replace(batch, items=items)  # E: incompatible_call
