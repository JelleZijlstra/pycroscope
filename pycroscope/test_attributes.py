# static analysis: ignore

import sys
from typing import Generic, TypeVar

import pytest
from typing_extensions import assert_type, deprecated

from .extensions import LiteralOnly, overload
from .test_name_check_visitor import TestNameCheckVisitorBase
from .test_node_visitor import (
    assert_passes,
    skip_before,
    skip_if,
    skip_if_not_installed,
)
from .value import (
    AnnotatedValue,
    AnySource,
    AnyValue,
    CustomCheckExtension,
    KnownValue,
    SubclassValue,
    TypedValue,
    TypeVarMap,
    assert_is_value,
    get_self_param,
)

_global_dict: dict[int | str, bytes] = {}
EXPECTED_ASCII_TYPEVARS = TypeVarMap(
    typevars={
        get_self_param(str): AnnotatedValue(
            KnownValue("ascii"), [CustomCheckExtension(LiteralOnly())]
        )
    }
)

_T = TypeVar("_T")


class _RuntimeOverloadedProperty(Generic[_T]):
    """Imported fixture that exercises runtime property metadata construction."""

    @property
    @overload
    def value(self: "_RuntimeOverloadedProperty[int]") -> int: ...

    @property
    @overload
    def value(self: "_RuntimeOverloadedProperty[str]") -> str: ...

    @property
    def value(self) -> int | str:
        return 1

    @value.setter
    @overload
    def value(self: "_RuntimeOverloadedProperty[int]", value: int) -> None: ...

    @value.setter
    @overload
    def value(self: "_RuntimeOverloadedProperty[str]", value: str) -> None: ...

    @value.setter
    def value(self, value: int | str) -> None: ...

    @value.deleter
    @overload
    @deprecated("deleting the int fixture is deprecated")
    def value(self: "_RuntimeOverloadedProperty[int]") -> None: ...

    @value.deleter
    @overload
    def value(self: "_RuntimeOverloadedProperty[str]") -> None: ...

    @value.deleter
    def value(self) -> None: ...


class TestAttributes(TestNameCheckVisitorBase):
    @skip_if_not_installed("attr")
    @assert_passes()
    def test_attrs(self):
        import attr

        @attr.s(frozen=True)
        class Capybara(object):
            value = attr.ib()
            int_value = attr.ib(type=int)

        def kerodon():
            c = Capybara(42, 43)
            assert_is_value(c.value, AnyValue(AnySource.unannotated))
            assert_type(c.int_value, int)

    @assert_passes()
    def test_attribute_in_annotations(self):
        class Capybara:
            capybara_id: int
            kerodon_id: object = None

        def capybara():
            assert_type(Capybara.kerodon_id, object)
            c = Capybara()
            assert_type(c.capybara_id, int)
            assert_type(c.kerodon_id, object)

    @assert_passes()
    def test_attribute_in_base_class(self):
        from typing import Optional

        from typing_extensions import Literal, assert_type

        class Capybara:
            capybara_id: Optional[int] = None

            @classmethod
            def clsmthd(cls):
                assert_type(cls.capybara_id, int | None)

        class DefiniteCapybara(Capybara):
            capybara_id = 3

            @classmethod
            def clsmthd(cls):
                assert_type(cls.capybara_id, Literal[3])

        def capybara(cls: type[Capybara]) -> None:
            assert_type(cls.capybara_id, int | None)
            assert_type(Capybara().capybara_id, int | None)
            assert_type(Capybara.capybara_id, int | None)
            assert_type(DefiniteCapybara().capybara_id, Literal[3])
            assert_type(DefiniteCapybara.capybara_id, Literal[3])

    @assert_passes()
    def test_subclass_special_attributes(self):
        class Base:
            pass

        def capybara(cls: type[Base]) -> None:
            assert_is_value(cls.__class__, SubclassValue(TypedValue(type)))
            assert_type(cls.__bases__, tuple[type[object], ...])

    @assert_passes(run_in_both_module_modes=True)
    def test_readonly_attribute_assignment_and_deletion(self):
        from typing import ClassVar, Protocol

        from typing_extensions import Final, ReadOnly

        class Base:
            id: ReadOnly[int]
            token: ClassVar[ReadOnly[str]]

            def __init__(self, value: int) -> None:
                self.id = value
                self.id = value + 1

        class Child(Base):
            def __init__(self, value: int) -> None:
                super().__init__(value)
                self.id = value

            def __init_subclass__(cls) -> None:
                cls.token = cls.__name__

        class HasId(Protocol):
            id: ReadOnly[int]

            def __init__(self) -> None:
                self.id = 1  # E: incompatible_assignment

        class InitializedProtocol(Protocol):
            id: ReadOnly[int] = 1  # E: incompatible_assignment

        InitializedProtocol.id  # E: undefined_attribute

        class ProtocolChild(HasId, Protocol):
            def __init__(self) -> None:
                self.id = 1  # E: incompatible_assignment

        class ProtocolImplementation(HasId):
            def __init__(self) -> None:
                self.id = 1

        class Factory:
            value: ReadOnly[int]

            def __new__(cls, value: int) -> "Factory":
                instance: Factory = object.__new__(cls)
                instance.value = value
                return instance

            @classmethod
            def make(cls, value: int) -> "Factory":
                instance: Factory = object.__new__(cls)
                instance.value = value
                return instance

            @classmethod
            def reinitialize(cls, instance: "Factory", value: int) -> None:
                # PEP 767 permits type checkers to allow this simpler, less sound
                # classmethod form without proving that instance is fresh.
                instance.value = value

            def mutate_other(self, other: "Factory") -> None:
                other.value = 1  # E: incompatible_assignment

            def nested_factories(self) -> None:
                def __new__(cls: "Factory") -> None:
                    cls.value = 1  # E: incompatible_assignment

                @classmethod
                def make(cls, instance: "Factory") -> None:
                    instance.value = 1  # E: incompatible_assignment

        class Inline:
            def __init__(self, name: str) -> None:
                self.name: ReadOnly[str] = name
                self.name = name.upper()

            def rename(self, name: str) -> None:
                self.name = name  # E: incompatible_assignment
                del self.name  # E: incompatible_assignment

        class Config:
            version: ReadOnly[int] = 1
            token: ClassVar[ReadOnly[str]]

            def __init_subclass__(cls) -> None:
                cls.token = cls.__name__

            def bump(self) -> None:
                self.version = 2  # E: incompatible_assignment

        class FinalAttr:
            def __init__(self) -> None:
                self.value: Final[int] = 1

            def clear(self) -> None:
                del self.value  # E: incompatible_assignment

        def mutate(inline: Inline) -> None:
            inline.name = "y"  # E: incompatible_assignment
            del inline.name  # E: incompatible_assignment

        inline = Inline("x")
        Config.version = 2  # E: incompatible_assignment
        Config.token = "override"  # E: incompatible_assignment
        mutate(inline)
        print(
            Base,
            Child,
            HasId,
            InitializedProtocol,
            ProtocolChild,
            ProtocolImplementation,
            Factory,
            Config,
            FinalAttr,
            inline,
        )

    @assert_passes()
    def test_known_value_hook(self):
        from typing_extensions import Literal

        from pycroscope.test_config import SPECIAL_STRING

        def capybara():
            assert_type(SPECIAL_STRING.special, Literal["special"])

    @assert_passes()
    def test_default_known_attribute_hook(self):
        import sys
        import types
        from typing import Any

        def capybara() -> None:
            assert_is_value(Any.whatever, AnyValue(AnySource.explicit))
            assert_type(sys.modules, dict[str, types.ModuleType])

    @assert_passes()
    def test_intersection_attribute_candidates(self):
        from typing import Annotated, Any, NewType, Protocol, TypeAlias, TypeVar

        from typing_extensions import Literal, assert_type, final

        from pycroscope.extensions import Intersection, Not

        class P1(Protocol):
            @property
            def attr(self) -> int | str:
                raise NotImplementedError

        class P2(Protocol):
            @property
            def attr(self) -> str | bytes:
                raise NotImplementedError

        class C:
            pass

        class HasAttr:
            attr: int

        @final
        class FinalNoAttr:
            pass

        FinalNoAttrAlias: TypeAlias = FinalNoAttr
        NewBool = NewType("NewBool", bool)
        T = TypeVar("T")
        BoundFinal = TypeVar("BoundFinal", bound=FinalNoAttr)

        def protocol_attribute_candidates(value: Intersection[P1, P2, C]) -> None:
            assert_type(value.attr, str)
            value.other_attr  # E: attribute_is_never_set

        def ordinary_class_candidate_wins_over_indeterminate(
            value: Intersection[HasAttr, C],
        ) -> None:
            assert_type(value.attr, int)

        def nonexistent_candidate_wins(value: Intersection[bool, Any]) -> None:
            value.attr  # E: undefined_attribute

        def final_class_nonexistent_candidate_wins(
            value: Intersection[FinalNoAttr, Any],
        ) -> None:
            value.attr  # E: undefined_attribute

        def literal_nonexistent_candidate_wins(
            value: Intersection[Literal[True], Any],
        ) -> None:
            value.attr  # E: undefined_attribute

        def union_of_nonexistent_candidates_wins(
            value: Intersection[Literal[True] | Literal[False], Any],
        ) -> None:
            value.attr  # E: undefined_attribute

        def union_with_nonexistent_arm_errors(
            value: Intersection[C | FinalNoAttr, Any],
        ) -> None:
            value.attr  # E: undefined_attribute

        def annotated_final_nonexistent_candidate_wins(
            value: Intersection[Annotated[FinalNoAttr, "metadata"], Any],
        ) -> None:
            value.attr  # E: undefined_attribute

        def alias_nonexistent_candidate_wins(
            value: Intersection[FinalNoAttrAlias, Any],
        ) -> None:
            value.attr  # E: undefined_attribute

        def newtype_fallback_nonexistent_candidate_wins(
            value: Intersection[NewBool, Any],
        ) -> None:
            value.attr  # E: undefined_attribute

        def any_candidate_wins_over_indeterminate(value: Intersection[C, Any]) -> None:
            assert_type(value.attr, Any)

        def any_candidate_wins_over_unbounded_typevar(
            value: Intersection[T, Any],
        ) -> None:
            assert_type(value.attr, Any)

        def any_candidate_wins_over_nonfinal_class_object(
            value: Intersection[type[C], Any],
        ) -> None:
            assert_type(value.attr, Any)

        def final_class_object_nonexistent_candidate_wins(
            value: Intersection[type[FinalNoAttr], Any],
        ) -> None:
            value.attr  # E: undefined_attribute

        def bounded_typevar_nonexistent_candidate_wins(
            value: Intersection[BoundFinal, Any],
        ) -> None:
            value.attr  # E: undefined_attribute

        def not_candidate_is_indeterminate(value: Intersection[Not[int], Any]) -> None:
            assert_type(value.attr, Any)

    @assert_passes(run_in_both_module_modes=True)
    def test_inherited_generic_method_on_narrowed_intersection(self):
        from collections.abc import Sequence
        from typing import Any, Generic, TypeVar

        T = TypeVar("T")

        class Field(Generic[T]):
            def deserialize(self, raw: str) -> T:
                raise NotImplementedError

        class SequenceField(Field[Sequence[T]]):
            pass

        def deserialize_sequence(field: Field[Any], raw: str) -> Sequence[Any]:
            if not isinstance(field, SequenceField):
                raise TypeError
            return field.deserialize(raw)

    @assert_passes()
    def test_generic(self):
        from typing import Generic, TypeVar

        T = TypeVar("T")
        U = TypeVar("U")

        class X(Generic[T]):
            x: T

        class Child1(X[str]):
            pass

        class Child2(X[U]):
            pass

        def capybara(obj: X[int], c1: Child1, c2: Child2[bool]) -> None:
            assert_type(obj.x, int)
            assert_type(c1.x, str)
            assert_type(c2.x, bool)

    @assert_passes()
    def test_attribute_union(self):
        class A:
            x: int

        class B:
            x: str

        class C(B):
            y: bytes

        def capybara() -> None:
            assert_type(A().x, int)
            assert_type(C().y, bytes)
            assert_type(C().x, str)

    @assert_passes()
    def test_name_py3(self):

        def capybara():
            assert_type(KnownValue.__name__, str)

    @assert_passes()
    def test_attribute_type_inference(self):
        from pycroscope.extensions import Exact
        from pycroscope.tests import PropertyObject

        class Capybara(object):
            def init(self, aid):
                self.answer = PropertyObject(aid)

            def tree(self):
                assert_type(self.answer, Exact[PropertyObject])
                return []

    @assert_passes()
    def test_property_on_unhashable_object(self):
        from typing import Any

        from typing_extensions import assert_type

        class CustomDescriptor(object):
            __hash__ = None

            def __get__(self, obj, typ):
                if obj is None:
                    return self
                return 3

        class Unhashable(object):
            __hash__ = None

            prop = CustomDescriptor()

        def use_it():
            assert_type(Unhashable().prop, Any)

    @assert_passes(run_in_both_module_modes=True)
    def test_overloaded_property_setter(self):
        from typing import overload

        from typing_extensions import assert_type, deprecated

        class Capybara:
            @property
            def age(self) -> int:
                return 1

            @age.setter
            @overload
            @deprecated("None is deprecated")
            def age(self, value: None) -> None: ...

            @age.setter
            @overload
            def age(self, value: int) -> None: ...

            @age.setter
            def age(self, value: int | None) -> None: ...

        def use_it(capybara: Capybara) -> None:
            capybara.age = None  # E: deprecated
            capybara.age = 1
            capybara.age = "old"  # E: incompatible_argument
            assert_type(capybara.age, int)

    @assert_passes(run_in_both_module_modes=True)
    def test_all_property_accessors_overloaded(self):
        from typing import Generic, TypeVar, overload

        from typing_extensions import assert_type, deprecated

        T = TypeVar("T")

        class Box(Generic[T]):
            @property
            @overload
            def value(self: "Box[int]") -> int: ...

            @property
            @overload
            def value(self: "Box[str]") -> str: ...

            @property
            def value(self) -> int | str:
                return 1

            @value.setter
            @overload
            def value(self: "Box[int]", value: int) -> None: ...

            @value.setter
            @overload
            def value(self: "Box[str]", value: str) -> None: ...

            @value.setter
            def value(self, value: int | str) -> None: ...

            @value.deleter
            @overload
            @deprecated("deleting an int box is deprecated")
            def value(self: "Box[int]") -> None: ...

            @value.deleter
            @overload
            def value(self: "Box[str]") -> None: ...

            @value.deleter
            def value(self) -> None: ...

        def use_it(int_box: Box[int], str_box: Box[str]) -> None:
            assert_type(int_box.value, int)
            assert_type(str_box.value, str)
            int_box.value = 1
            int_box.value = "wrong"  # E: incompatible_argument
            str_box.value = "right"
            str_box.value = 1  # E: incompatible_argument
            del int_box.value  # E: deprecated
            del str_box.value

    @assert_passes()
    def test_runtime_overloaded_property_accessors(self):
        from typing_extensions import assert_type

        from pycroscope.test_attributes import _RuntimeOverloadedProperty

        def use_it(
            int_box: _RuntimeOverloadedProperty[int],
            str_box: _RuntimeOverloadedProperty[str],
        ) -> None:
            assert_type(int_box.value, int)
            assert_type(str_box.value, str)
            int_box.value = 1
            int_box.value = "wrong"  # E: incompatible_argument
            str_box.value = "right"
            str_box.value = 1  # E: incompatible_argument
            del int_box.value  # E: deprecated
            del str_box.value

    @assert_passes(run_in_both_module_modes=True)
    def test_property_deleter(self):
        from typing_extensions import deprecated

        class Capybara:
            @property
            def name(self) -> str:
                return "Mindy"

            @name.deleter
            @deprecated("keep the name")
            def name(self) -> None: ...

        class BadDeleter:
            @property
            def name(self) -> str:
                return "Mindy"

            @name.deleter  # E: incompatible_argument
            def name(self, extra: int) -> None: ...

        class NoDeleter:
            @property
            def name(self) -> str:
                return "Mindy"

        def use_it(capybara: Capybara, bad: BadDeleter, missing: NoDeleter) -> None:
            del capybara.name  # E: deprecated
            del bad.name  # E: incompatible_call
            del missing.name  # E: incompatible_assignment

    @assert_passes(run_in_both_module_modes=True)
    def test_property_setter_type_can_differ_from_getter_type(self):
        from typing_extensions import assert_type

        class Capybara:
            @property
            def name(self) -> int:
                return 1

            @name.setter
            def name(self, value: str) -> None: ...

        def use_it(capybara: Capybara) -> None:
            capybara.name = "Mindy"
            capybara.name = 1  # E: incompatible_argument
            assert_type(capybara.name, int)

    @assert_passes(run_in_both_module_modes=True)
    def test_property_decorator_recognized_by_value(self):
        from typing_extensions import assert_type

        property_alias = property

        class Capybara:
            @property_alias
            def name(self) -> str:
                return "Mindy"

        def use_it(capybara: Capybara) -> None:
            assert_type(capybara.name, str)

    @assert_passes(run_in_both_module_modes=True)
    def test_unrelated_decorator_named_property(self):
        from typing import TypeVar

        from typing_extensions import assert_type

        T = TypeVar("T")

        def property(function: T) -> T:
            return function

        class Capybara:
            @property
            def name(self) -> str:
                return "Mindy"

        def use_it(capybara: Capybara) -> None:
            assert_type(capybara.name(), str)

    @assert_passes()
    def test_protocol_property_assignment_does_not_internal_error_in_function_scope(
        self,
    ):
        def capybara() -> None:
            from typing import Protocol

            class WantsSettable(Protocol):
                @property
                def value(self) -> int: ...

                @value.setter
                def value(self, new_value: int) -> None: ...

            class WeirdProperty:
                value = property(None, object())  # E: incompatible_argument

            maybe_ok: WantsSettable = WeirdProperty()  # E: incompatible_assignment
            print(maybe_ok)

    @assert_passes(run_in_both_module_modes=True)
    def test_property_on_class_object(self):
        from typing_extensions import assert_type

        class Capybara:
            @property
            def p(self) -> int:
                return 3

        def use_it() -> None:
            assert_type(Capybara().p, int)
            prop: property = Capybara.p
            prop2: int = Capybara.p  # E: incompatible_assignment
            print(prop, prop2)

    @assert_passes()
    def test_custom_descriptor_on_class_object(self):
        from typing import Any

        from typing_extensions import assert_type

        class CustomDescriptor:
            def __get__(self, obj, typ):
                if obj is None:
                    return self
                return 3

        class TypedCustomDescriptor:
            def __get__(self, obj, typ) -> int:
                if obj is None:
                    return self  # E: incompatible_return_value
                return 3

        class Capybara:
            prop = CustomDescriptor()
            typed_prop = TypedCustomDescriptor()

        def use_it(cls: type[Capybara]) -> None:
            assert_type(cls.prop, Any)
            assert_type(cls.typed_prop, int)

    @assert_passes()
    def test_tuple_subclass_with_getattr(self):
        # Inspired by pyspark.sql.types.Row
        class Row(tuple):
            def __getattr__(self, attr):
                if attr.startswith("__"):
                    raise AttributeError(attr)
                return attr.upper()

        def capybara():
            x = Row()
            return x.capybaras

    @skip_if_not_installed("pydantic")
    @assert_passes()
    def test_only_known_attributes_pydantic(self):
        from pydantic import BaseModel

        class BM(BaseModel):
            a: int

        def capybara(bm: BM) -> None:
            assert_type(bm.a, int)

            bm.b  # E: undefined_attribute

    @assert_passes()
    def test_annotated_known(self):
        from typing_extensions import Annotated, Literal

        from pycroscope.extensions import LiteralOnly
        from pycroscope.test_attributes import EXPECTED_ASCII_TYPEVARS
        from pycroscope.value import KnownValueWithTypeVars

        def capybara():
            encoding: Annotated[Literal["ascii"], LiteralOnly()] = "ascii"
            assert_is_value(
                encoding.encode,
                KnownValueWithTypeVars(encoding.encode, EXPECTED_ASCII_TYPEVARS),
            )

    @skip_before((3, 12))
    def test_annotated_plus_alias(self):
        self.assert_passes("""
            from typing import Annotated, Literal, assert_type

            type X = Annotated[str, "hi"]

            def capybara(x: str):
                assert_type(x.isnumeric(), bool)
            """)

    @assert_passes()
    def test_optional_operation(self):
        from typing import Optional

        def capybara(x: Optional[str]):
            print(x[1:])  # E: unsupported_operation

    @assert_passes()
    def test_optional(self):
        from typing import Optional

        def capybara(x: Optional[str]):
            x.split()  # E: undefined_attribute

    @assert_passes()
    def test_type_attribute(self):
        from typing_extensions import assert_type

        class Capybara:
            @classmethod
            def capy(cls):
                assert_type(cls.__doc__, str | None)
                assert_type(cls.__name__, str)

        def bara(c: type[Capybara]):
            assert_type(c.__doc__, str | None)
            assert_type(c.__name__, str)

    @assert_passes()
    def test_exact_class_object_identity_attributes(self):
        from typing_extensions import assert_type

        def capybara() -> None:
            assert_type(str.__module__, str)

    @assert_passes()
    def test_enum_members_attribute(self):
        import enum
        import types

        from typing_extensions import assert_type

        class Color(enum.Enum):
            RED = 1

            @classmethod
            def capy(cls) -> None:
                assert_type(cls.__members__, types.MappingProxyType[str, Color])

        def bara(cls: type[Color]) -> None:
            assert_type(cls.__members__, types.MappingProxyType[str, Color])

    @assert_passes()
    def test_typeshed(self):
        # missing_generic_parameters is a bit questionable here, but the
        # class really is defined as generic in typeshed.
        def capybara(c: staticmethod):  # E: missing_generic_parameters
            assert_type(c.__isabstractmethod__, bool)

    @assert_passes()
    def test_no_attribute_for_typeshed_class():
        def capybara(c: staticmethod):  # E: missing_generic_parameters
            c.no_such_attribute  # E: undefined_attribute

    @assert_passes()
    def test_typeshed_getattr(self):
        # has __getattr__
        from codecs import StreamWriter

        # has __getattribute__ in typeshed
        from types import SimpleNamespace

        def capybara(sn: SimpleNamespace, sw: StreamWriter):
            assert_is_value(sn.whatever, AnyValue(AnySource.inference))
            assert_is_value(sw.whatever, AnyValue(AnySource.inference))

    @assert_passes()
    def test_allow_function(self):
        def decorator(f):
            return f

        def capybara():
            @decorator
            def f():
                pass

            f.attr = 42
            print(f.attr)

    @assert_passes()
    def test_enum_name(self):
        import enum

        class E(enum.Enum):
            name = 1  # E: incompatible_override
            no_name = 2

        def capybara():
            assert_is_value(E.no_name, KnownValue(E.no_name))
            assert_is_value(E.name, KnownValue(E.name))
            E.what_is_this  # E: undefined_attribute

    @assert_passes()
    def test_module_annotations(self):
        from typing import Optional

        from pycroscope import test_attributes

        annotated_global: Optional[str] = None

        def capybara():
            assert_type(test_attributes._global_dict, dict[int | str, bytes])
            assert_type(annotated_global, str | None)

    @assert_passes()
    def test_enum_class_name_is_undefined(self):
        import enum

        class Rodent(enum.Enum):
            capybara = 1

        class Cavy(enum.Enum):
            paca = 1

        def capybara(flag: bool) -> None:
            Rodent.name  # E: undefined_attribute
            enum_type = Rodent if flag else Cavy
            enum_type.name  # E: undefined_attribute

    @assert_passes()
    def test_unwrap_mvv(self):
        def render_task(name: str):
            if not (name or "").strip():
                name = "x"
            assert_type(name, str)

    @assert_passes()
    def test_raising_prop(self):
        class HasProp:
            @property
            def does_it_really(self) -> int:
                raise Exception("fooled you")

        has_prop = HasProp()

        def capybara():
            has_prop.does_it_really  # E: undefined_attribute

    @assert_passes()
    def test_super_descriptor_binding(self):
        class Base:
            @classmethod
            def make_name(cls) -> str:
                return cls.__name__

            @property
            def payload(self) -> bytes:
                return b"x"

            def scale(self, x: float) -> float:
                return x

        class Child(Base):
            @classmethod
            def read_classmethod(cls) -> None:
                assert_type(super().make_name(), str)

            def read_property(self) -> None:
                assert_type(super().payload, bytes)

            def read_method(self) -> None:
                assert_type(super().scale(1.0), float)

    @assert_passes()
    def test_direct_super_objects(self):
        class Base:
            @classmethod
            def make_name(cls) -> str:
                return cls.__name__

            def scale(self, x: float) -> float:
                return x

        class Child(Base):
            @classmethod
            def read_classmethod(cls) -> None:
                bound = super(Child, cls).make_name
                assert_type(bound(), str)

            def read_method(self) -> None:
                bound = super(Child, self).scale
                assert_type(bound(1.0), float)

    def test_super_special_attributes(self):
        class Base:
            pass

        class Child(Base):
            def read_instance_super(self) -> None:
                receiver: object = super().__self__
                owner: object = super().__thisclass__
                print(receiver, owner)

            @classmethod
            def read_class_super(cls) -> None:
                receiver: object = super().__self__
                print(receiver)

    @assert_passes()
    def test_explicit_super_receiver_variants(self):
        class Base:
            @classmethod
            def make_name(cls) -> str:
                return cls.__name__

            def scale(self, x: float) -> float:
                return x

        class Child(Base):
            pass

        instance_super = super(Child, Child())
        class_super = super(Child, Child)

        def capybara() -> None:
            receiver1: object = instance_super.__self__
            receiver2: object = class_super.__self__
            assert_type(instance_super.scale(1.0), float)
            assert_type(class_super.make_name(), str)
            print(receiver1, receiver2)

    @assert_passes()
    def test_super_staticmethod(self):
        class Base:
            @staticmethod
            def label() -> int:
                return 1

        class Child(Base):
            def read_staticmethod(self) -> None:
                assert_type(super().label(), int)

    @assert_passes(run_in_both_module_modes=True)
    def test_dataclass_staticmethod_access_through_instance(self):
        from dataclasses import dataclass

        @dataclass
        class Visitor:
            @staticmethod
            def is_literal(node: object) -> bool:
                return True

            def visit(self, node: object) -> None:
                if self.is_literal(node):
                    pass

    @assert_passes()
    def test_super_new_attribute(self):
        class Base:
            def __new__(cls) -> "Base":
                return super().__new__(cls)

        class Child(Base):
            @classmethod
            def make(cls) -> "Child":
                ctor = super().__new__
                # TODO: This should be inferred as Child once super().__new__ is specialized.
                return ctor(cls)  # E: incompatible_return_value

    @assert_passes()
    def test_function_annotations_and_unhashable_hash(self):
        from typing import Any

        def f(x: int) -> str:
            return str(x)

        class Unhashable:
            __hash__ = None

        def capybara(u: Unhashable) -> None:
            assert_type(f.__annotations__, dict[str, Any])
            assert_is_value(u.__hash__, KnownValue(None))

    @assert_passes(ignore_none_attributes=True)
    def test_ignore_none_attributes_option(self):
        value = None

        def capybara() -> None:
            print(value.missing)

    @assert_passes()
    def test_runtime_type_alias_attributes(self):
        from typing_extensions import Literal, TypeAliasType

        Alias = TypeAliasType("Alias", int)

        def capybara() -> None:
            assert_type(Alias.__name__, Literal["Alias"])
            Alias.unknown  # E: undefined_attribute

    @skip_before((3, 12))
    def test_pep695_runtime_type_alias_attributes(self):
        self.assert_passes("""
            type Alias = tuple[int, str]

            def capybara() -> None:
                print(Alias.__module__)
                print(Alias.__value__)
                print(Alias.__type_params__)
                Alias.no_such_attribute  # E: undefined_attribute
            """)

    @assert_passes(run_in_both_module_modes=True)
    def test_typevar_bound_self_attributes(self):
        from typing import TypeVar

        from typing_extensions import Self, assert_type

        class Base:
            peer: Self

            @property
            def prop(self) -> Self:
                return self

            @classmethod
            def make(cls) -> Self:
                return cls()

        T = TypeVar("T", bound="Base")

        def use_instance(x: T) -> None:
            assert_type(x.peer, T)
            assert_type(x.prop, T)
            assert_type(x.make(), T)

        def use_class(cls: type[T]) -> None:
            assert_type(cls().peer, T)
            assert_type(cls.make(), T)

    @assert_passes()
    def test_broken_attrs_metadata_does_not_crash_lookup(self):
        class BrokenAttrsMeta(type):
            def __getattribute__(self, name: str):
                if name == "__attrs_attrs__":
                    raise RuntimeError("boom")
                return super().__getattribute__(name)

        class Broken(metaclass=BrokenAttrsMeta):
            pass

        def capybara(obj: Broken) -> None:
            Broken.missing  # E: undefined_attribute  # E: attribute_is_never_set
            obj.missing  # E: attribute_is_never_set

    @assert_passes()
    def test_broken_class_dict_does_not_crash_lookup(self):
        class BrokenDictMeta(type):
            def __getattribute__(self, name: str):
                if name == "__dict__":
                    raise RuntimeError("boom")
                return super().__getattribute__(name)

        class Broken(metaclass=BrokenDictMeta):
            pass

        def capybara(obj: Broken) -> None:
            Broken.missing  # E: undefined_attribute  # E: attribute_is_never_set
            obj.missing  # E: attribute_is_never_set

    @assert_passes()
    def test_broken_annotations_do_not_crash_classvar_lookup(self):
        from typing import ClassVar

        from typing_extensions import assert_type

        class BrokenAnnotationsMeta(type):
            def __getattribute__(self, name: str):
                if name == "__annotations__":
                    raise RuntimeError("boom")
                return super().__getattribute__(name)

        class Broken(metaclass=BrokenAnnotationsMeta):
            value: ClassVar[int] = 1

        def capybara(obj: Broken) -> None:
            assert_type(obj.value, int)

    @assert_passes()
    def test_property_with_invalid_signature_metadata(self):
        from typing import Any

        from typing_extensions import assert_type

        class BrokenProperty:
            @property
            def value(self) -> int:
                return 1

        fget = BrokenProperty.value.fget
        if fget is not None:
            fget.__signature__ = 0

        def capybara(obj: BrokenProperty) -> None:
            assert_type(obj.value, Any)

    @assert_passes(run_in_both_module_modes=True)
    def test_metatype_instance_attributes(self):
        from typing import Any

        from typing_extensions import assert_type

        def capybara(typ: type) -> None:
            assert_type(typ.__name__, str)
            assert_type(typ.__qualname__, str)
            assert_type(typ.__module__, str)
            assert_type(typ.__annotations__, dict[str, Any])
            assert_type(typ.__bases__, tuple[type, ...])
            assert_type(typ.__mro__, tuple[type, ...])

    @assert_passes()
    def test_enum_value_type(self):
        import enum

        from typing_extensions import Literal

        class Mixed(enum.Enum):
            INT = 1
            STR = "x"

        def capybara(value: Mixed) -> None:
            assert_type(value.value, Literal[1, "x"])

    @assert_passes(allow_import_failures=True)
    def test_synthetic_enum_value_type(self):
        import enum

        import does_not_exist  # noqa: F401

        class Mixed(enum.Enum):
            INT = 1
            STR = "x"

        def capybara(value: Mixed) -> None:
            print(value.value)

    @pytest.mark.filterwarnings(
        "ignore:private variables, such as .* will be normal attributes in 3\\.11:"
        "DeprecationWarning"
    )
    @assert_passes()
    def test_private_enum_nonmember_attribute(self):
        import enum
        import sys

        from typing_extensions import Literal, assert_type

        class Example2(enum.Enum):
            __B = 2

            def method(self) -> None:
                if sys.version_info < (3, 11):
                    assert_type(Example2.__B, Literal[Example2._Example2__B])
                else:
                    assert_type(Example2.__B, Literal[2])

    @assert_passes(allow_import_failures=True)
    def test_private_synthetic_enum_nonmember_attribute(self):
        import enum

        import does_not_exist  # noqa: F401

        class Example2(enum.Enum):
            __B = 2

            def method(self) -> None:
                print(Example2.__B)

    @assert_passes(allow_import_failures=True)
    def test_synthetic_typevar_bound_class_attribute_after_import_failure(self):
        from typing import ClassVar, TypeVar

        import does_not_exist  # noqa: F401
        from typing_extensions import assert_type

        class Base:
            value: ClassVar[int]

            @classmethod
            def build(cls) -> type["Base"]:
                return cls

        T = TypeVar("T", bound="Base")

        def capybara(cls: type[T]) -> None:
            assert_type(cls.value, int)
            print(cls.build())

    @assert_passes(allow_import_failures=True)
    def test_synthetic_sequence_base_attributes_after_import_failure(self):
        from collections.abc import Sequence

        import does_not_exist  # noqa: F401
        from typing_extensions import assert_type

        class Base(Sequence[int]):
            def __getitem__(self, index: int) -> int:
                return index

            def __len__(self) -> int:
                return 0

        class Child(Base):
            pass

        def capybara(child: Child) -> None:
            print(child.__dict__)
            assert_type(child.count(1), int)

    @assert_passes(allow_import_failures=True)
    def test_synthetic_inherited_call_after_import_failure(self):
        from typing import Any

        import does_not_exist  # noqa: F401
        from typing_extensions import assert_type

        class Base:
            def __call__(self, x: int) -> int:
                return x

        class Child(Base):
            pass

        def capybara(child: Child) -> None:
            assert_type(child(1), Any)

    @assert_passes(allow_import_failures=True)
    def test_synthetic_module_attribute_lookup_after_import_failure(self):
        import does_not_exist

        def capybara() -> None:
            print(does_not_exist.__name__)
            print(does_not_exist.no_such_attribute)

    @assert_passes(allow_import_failures=True)
    def test_synthetic_static_and_class_method_wrappers_after_import_failure(self):
        import does_not_exist  # noqa: F401
        from typing_extensions import Self, assert_type

        class Base:
            @staticmethod
            def parse(x: int) -> int:
                return x

            @classmethod
            def make(cls, x: int) -> Self:
                return cls()

        class Child(Base):
            pass

        def capybara(child: Child, cls: type[Child]) -> None:
            assert_type(child.parse(1), int)
            assert_type(Child.parse(1), int)
            assert_type(cls.parse(1), int)
            assert_type(child.make(1), Child)
            assert_type(Child.make(1), Child)
            print(cls.make(1))

    @assert_passes(allow_import_failures=True)
    def test_synthetic_descriptor_signature_matching_after_import_failure(self):
        from typing import Annotated, Any

        import does_not_exist  # noqa: F401

        class DefaultDescriptor:
            def __get__(
                self, instance: object | None, owner: Any, extra: int = 0
            ) -> int:
                return extra

        class VariadicDescriptor:
            def __get__(
                self, instance: object | None, owner: Any, *extra: object
            ) -> int:
                return len(extra)

        class BrokenDescriptor:
            def __get__(self, instance: object | None, owner: Any, extra: int) -> int:
                return extra

        class Box:
            default: DefaultDescriptor = DefaultDescriptor()
            variadic: VariadicDescriptor = VariadicDescriptor()
            annotated: Annotated[DefaultDescriptor, "x"] = DefaultDescriptor()
            broken: BrokenDescriptor = BrokenDescriptor()

        def capybara(box: Box) -> None:
            print(box.default)
            print(box.variadic)
            print(box.annotated)
            # TODO: This error is a bit cryptic, it doesn't tell us that
            # the problem was the __get__ call
            # (it's just "Missing required argument 'extra'").
            # I think a good solution would require that the call checking mechanism
            # can return a CanAssignError instead of a value, and we wrap that up
            # with some extra information saying we called BrokenDescriptor.__get__.
            print(box.broken)  # E: incompatible_call

    @assert_passes(run_in_both_module_modes=True)
    def test_descriptor_assert_types_in_both_module_modes(self):
        from typing import Any, Generic, TypeVar, cast, overload

        from typing_extensions import Self, assert_type

        T = TypeVar("T")

        class Descriptor(Generic[T]):
            @overload
            def __get__(self, instance: None, owner: Any) -> "Descriptor[T]": ...

            @overload
            def __get__(self, instance: object, owner: Any) -> T: ...

            def __get__(
                self, instance: object | None, owner: Any
            ) -> "Descriptor[T] | T":
                if instance is None:
                    return self
                return cast(T, 0)

        class Base(Generic[T]):
            field: Descriptor[T] = Descriptor()

            @property
            def payload(self) -> T:
                return cast(T, 0)

            @classmethod
            def make(cls, value: T) -> Self:
                return cls()

        class Child(Base[int]):
            pass

        def capybara(inst: Child, cls: type[Child]) -> None:
            # TODO: Restore precise assert_type() checks for these once
            # descriptor/classmethod generic specialization matches across
            # importable and unimportable module modes.
            print(inst.field)
            print(Child.field)
            print(cls.field)
            assert_type(inst.payload, int)
            print(cls.make(1))

    @assert_passes(run_in_both_module_modes=True)
    def test_private_attribute_lookup(self):
        from typing_extensions import Literal, assert_type

        class Base:
            def __init__(self) -> None:
                self.__secret = 1

            def reveal(self) -> None:
                assert_type(self.__secret, Literal[1])

    @assert_passes(run_in_both_module_modes=True)
    def test_private_dataclass_attribute_lookup(self):
        from dataclasses import dataclass

        from typing_extensions import assert_type

        @dataclass
        class Base:
            __secret: int

            def reveal(self) -> None:
                assert_type(self.__secret, int)

        def capybara(base: Base) -> None:
            assert_type(base.reveal(), None)

    @assert_passes()
    def test_descriptor_instance_access_strips_descriptor_self(self):
        from typing import Any, Generic, TypeVar, Union, cast

        from typing_extensions import Self, assert_type

        T = TypeVar("T")

        class Descriptor(Generic[T]):
            def __get__(self, instance: object | None, owner: Any) -> T | Self:
                return self if instance is None else cast(Any, instance)

        class Related:
            name: str

        class Model:
            related = Descriptor[Related | None]()

            def get_name(self) -> str | None:
                if self.related is not None:
                    return self.related.name
                return None

        def capybara(model: Model) -> None:
            # TODO: Doesn't work if you use | instead of Union.
            assert_type(model.related, Union[Descriptor[Related | None], Related, None])

    @assert_passes(allow_import_failures=True)
    def test_synthetic_generic_descriptor_and_private_attributes(self):
        from typing import Any, Generic, TypeVar, overload

        import does_not_exist  # noqa: F401
        from typing_extensions import Self

        T = TypeVar("T")

        class Descriptor(Generic[T]):
            @overload
            def __get__(self, instance: None, owner: Any) -> "Descriptor[T]": ...

            @overload
            def __get__(self, instance: object, owner: Any) -> T: ...

            def __get__(
                self, instance: object | None, owner: Any
            ) -> "Descriptor[T] | T":
                raise NotImplementedError

        class Base(Generic[T]):
            data: T
            __secret: int
            desc: Descriptor[T] = Descriptor()

            def __init__(self, data: T, secret: int) -> None:
                self.data = data
                self.__secret = secret

            @property
            def payload(self) -> T:
                return self.data

            @classmethod
            def make(cls, data: T, secret: int) -> Self:
                return cls(data, secret)

            def reveal(self) -> int:
                return self.__secret

        class Child(Base[int]):
            pass

        def capybara(cls: type[Child], inst: Child) -> None:
            print(Child.__dict__)
            print(cls.make(1, 2))
            print(inst.data)
            print(inst.desc)
            print(inst.payload)
            print(inst.reveal())

    @assert_passes(allow_import_failures=True)
    def test_synthetic_dataclass_descriptor_generic_base_attributes(self):
        from dataclasses import dataclass
        from typing import Any, Generic, TypeVar, cast, overload

        import does_not_exist  # noqa: F401

        T = TypeVar("T")

        class ReadDescriptor(Generic[T]):
            @overload
            def __get__(self, instance: None, owner: Any) -> "ReadDescriptor[T]": ...

            @overload
            def __get__(self, instance: object, owner: Any) -> T: ...

            def __get__(
                self, instance: object | None, owner: Any
            ) -> "ReadDescriptor[T] | T":
                if instance is None:
                    return self
                return cast(T, 0)

        @dataclass
        class Base(Generic[T]):
            value: T
            __secret: int
            extra: ReadDescriptor[T] = ReadDescriptor()

            @property
            def payload(self) -> T:
                return self.value

            def reveal(self) -> int:
                return self.__secret

        @dataclass
        class Child(Base[int]):
            label: str = "x"

        def capybara(inst: Child) -> None:
            print(Child.__class__)
            print(Child.__dict__)
            print(Child.extra)
            print(inst.value)
            print(inst.extra)
            print(inst.payload)
            print(inst.reveal())

    @assert_passes(run_in_both_module_modes=True)
    def test_module_mode_dataclass_descriptor_generic_base_attributes(self):
        from dataclasses import dataclass
        from typing import Any, Generic, TypeVar, cast, overload

        T = TypeVar("T")

        class ReadDescriptor(Generic[T]):
            @overload
            def __get__(self, instance: None, owner: Any) -> "ReadDescriptor[T]": ...

            @overload
            def __get__(self, instance: object, owner: Any) -> T: ...

            def __get__(
                self, instance: object | None, owner: Any
            ) -> "ReadDescriptor[T] | T":
                if instance is None:
                    return self
                return cast(T, 0)

        @dataclass
        class Base(Generic[T]):
            value: T
            __secret: int
            extra: ReadDescriptor[T] = ReadDescriptor()

            @property
            def payload(self) -> T:
                return self.value

            def reveal(self) -> int:
                return self.__secret

        @dataclass
        class Child(Base[int]):
            label: str = "x"

        def capybara(inst: Child) -> None:
            print(Child.__class__)
            print(Child.__dict__)
            print(Child.extra)
            print(inst.value)
            print(inst.extra)
            print(inst.payload)
            print(inst.reveal())

    @skip_if_not_installed("qcore")
    # qcore can crash before pycroscope runs when its Cython wrapper copies
    # a Python 3.14 PEP 649 __annotate__ function from an annotated method.
    @skip_if(sys.version_info >= (3, 14))
    @assert_passes()
    def test_cached_per_instance(self):
        from qcore.caching import cached_per_instance

        class C:
            @cached_per_instance()
            def f(self) -> int:
                return 42

        def capybara():
            c = C()
            assert_type(c.f(), int)


class TestHasAttr(TestNameCheckVisitorBase):
    @assert_passes(run_in_both_module_modes=True)
    def test_hasattr_protocol_metadata(self):
        from typing import Any

        from typing_extensions import assert_type

        def check(obj: object) -> None:
            assert hasattr(obj, "__origin__")
            assert hasattr(obj, "__metadata__")
            assert_type(obj.__origin__, Any)
            assert_type(obj.__metadata__, Any)

    @assert_passes(run_in_both_module_modes=True)
    def test_hasattr_protocol(self):
        from typing import Any, Protocol

        from typing_extensions import assert_type

        class Readable(Protocol):
            @property
            def name(self) -> object: ...

        class Writable(Protocol):
            name: Any

        def read(obj: Readable) -> None: ...
        def write(obj: Writable) -> None: ...

        def check(obj: object) -> None:
            read(obj)  # E: incompatible_argument
            if hasattr(obj, "name"):
                read(obj)
                write(obj)  # E: incompatible_argument
                assert_type(obj.name, Any)
            read(obj)  # E: incompatible_argument
            if hasattr(obj, "self"):
                assert_type(obj.self, Any)

    @assert_passes()
    def test_hasattr(self):
        from typing import Any

        from typing_extensions import Literal, Never, assert_type

        def capybara(x: Literal[1], y: object) -> None:
            if hasattr(x, "x"):
                assert_type(x, Never)
            if hasattr(y, "x"):
                assert_type(y.x, Any)

    @assert_passes()
    def test_multi_hasattr(self):
        from typing import Any, Union

        from typing_extensions import assert_type

        class A:
            pass

        class B:
            pass

        def capybara(x: Union[A, B]):
            if hasattr(x, "a") and hasattr(x, "b"):
                assert_type(x.a, Any)
                assert_type(x.b, Any)

    @assert_passes()
    def test_hasattr_plus_call(self):
        class X:
            @classmethod
            def types(cls):
                return []

        def capybara(x: X) -> None:
            cls = X
            if hasattr(cls, "types"):  # E: value_always_true
                assert_is_value(cls.types(), AnyValue(AnySource.unannotated))

    @assert_passes()
    def test_safe_hasattr(self):
        from pycroscope.safe import safe_hasattr

        def get_fully_qualified_name(obj: object) -> str | None:
            if safe_hasattr(obj, "__module__") and safe_hasattr(obj, "__qualname__"):
                return f"{obj.__module__}.{obj.__qualname__}"
            return None


class TestClassAttributeTransformer(TestNameCheckVisitorBase):
    @assert_passes()
    def test(self):
        from pycroscope.test_config import StringField

        class Capybara:
            foo = StringField()

        def capybara(c: Capybara, cls: type[Capybara]):
            assert_type(c.foo, str)
            assert_type(cls.foo, str)


class TestSelfCheckRegressions(TestNameCheckVisitorBase):
    @assert_passes()
    def test_builtin_descriptor_aliases_use_typeshed_attribute_types(self):
        import types

        from typing_extensions import assert_type

        def traceback_case() -> None:
            try:
                raise RuntimeError("boom")
            except RuntimeError as error:
                tb = error.__traceback__
                assert tb is not None
                assert_type(tb, types.TracebackType)
                assert_type(tb.tb_frame, types.FrameType)
                assert_type(tb.tb_frame.f_code, types.CodeType)
                assert_type(tb.tb_frame.f_code.co_filename, str)

        def method_descriptor_case(obj: types.MethodDescriptorType) -> None:
            assert_type(obj.__objclass__, type)
            assert_type(obj.__objclass__.__module__, str)

    @assert_passes()
    def test_text_mode_open_yields_str_lines(self):
        from typing_extensions import assert_type

        def capybara() -> None:
            with open("test_file.txt") as f:
                lines = f.readlines()
                assert_type(lines, list[str])
            with open("test_file.txt") as f:
                for line in f:
                    assert_type(line, str)
                    stripped = line.strip()
                    assert_type(stripped, str)

    @assert_passes()
    def test_defaultdict_get_default_binds_method_on_known_instance(self):
        from collections import defaultdict

        from typing_extensions import assert_type

        def capybara() -> None:
            d = defaultdict(set)
            assert_type(d.get("a", ()), set | tuple[()])

    @assert_passes()
    def test_types_dunder_dict_items_does_not_crash(self):
        import types

        def capybara() -> None:
            for _name, _typ in types.__dict__.items():
                return

    @assert_passes()
    def test_importfrom_level_prefers_typeshed_annotation(self):
        import ast

        from typing_extensions import assert_type

        def capybara(x: ast.ImportFrom) -> None:
            assert_type(x.level, int)


class TestAttributeWrites(TestNameCheckVisitorBase):
    @assert_passes(run_in_both_module_modes=True)
    def test_getset_descriptor_accessors(self):
        from typing_extensions import assert_type

        class C:
            pass

        def check(number: int, instance: C) -> None:
            assert_type(number.real, int)
            number.real = 1  # E: incompatible_assignment
            del number.real  # E: incompatible_assignment
            instance.__class__ = C

    @skip_before((3, 14))
    @assert_passes(run_in_both_module_modes=True)
    def test_template_values_read_only(self):
        from string.templatelib import Template

        def check(message: Template) -> None:
            message.values = ()  # E: incompatible_assignment
            del message.values  # E: incompatible_assignment

    @assert_passes()
    def test_unannotated_in_body(self):
        from typing_extensions import Literal, assert_type

        class Capybara:
            flag = False

            def __init__(self) -> None:
                self.flag = True

            def method(self) -> None:
                # TODO should be bool
                assert_type(self.flag, Literal[False])


class TestCallableAttributes(TestNameCheckVisitorBase):
    @assert_passes()
    def test_callable_attribute(self):
        from typing import Callable

        from typing_extensions import assert_type

        def capybara(c: Callable[[int], str]) -> None:
            assert_type(c.__name__, str)
            assert_type(c.__module__, str)
            assert_type(c.__qualname__, str)
