# static analysis: ignore
import pytest

from .test_name_check_visitor import TestNameCheckVisitorBase
from .test_node_visitor import (
    assert_passes,
    only_before,
    skip_before,
    skip_if_not_installed,
)
from .value import (
    AnySource,
    AnyValue,
    TypedDictEntry,
    TypedDictValue,
    TypedValue,
    assert_is_value,
)


class TestExtraKeys(TestNameCheckVisitorBase):
    @assert_passes()
    def test_signature(self):
        from typing_extensions import TypedDict

        from pycroscope.extensions import has_extra_keys

        @has_extra_keys(int)
        class TD(TypedDict):
            a: str

        def capybara() -> None:
            x = TD(a="a", b=1)
            assert_is_value(
                x,
                TypedDictValue(
                    {"a": TypedDictEntry(TypedValue(str))}, extra_keys=TypedValue(int)
                ),
            )

            TD(a="a", b="b")  # E: incompatible_argument

    @assert_passes()
    def test_methods(self):
        from typing import Union

        from typing_extensions import Literal, TypedDict

        from pycroscope.extensions import has_extra_keys

        @has_extra_keys(int)
        class TD(TypedDict):
            a: str

        class NormalTD(TypedDict):
            a: str

        def getitem(td: TD, ntd: NormalTD) -> None:
            td["b"] = 3
            ntd["b"] = 3  # E: invalid_typeddict_key

        def setitem(td: TD) -> None:
            assert_type(td["b"], int)

        def get(td: TD) -> None:
            assert_type(td.get("b", "x"), Union[int, Literal["x"]])

        def pop(td: TD) -> None:
            assert_type(td.pop("b"), int)

        def setdefault(td: TD) -> None:
            assert_type(td.setdefault("b", "x"), Union[int, Literal["x"]])

    @assert_passes()
    def test_kwargs_annotation(self):
        from typing_extensions import TypedDict, Unpack

        from pycroscope.extensions import has_extra_keys

        @has_extra_keys(int)
        class TD(TypedDict):
            a: str

        def caller(**kwargs: Unpack[TD]) -> None:
            assert_type(kwargs["b"], int)

        def capybara() -> None:
            caller(a="x", b=1)
            caller(a="x", b="y")  # E: incompatible_argument

    @assert_passes()
    def test_compatibility(self):
        from typing import Any, Dict

        from typing_extensions import ReadOnly, TypedDict

        from pycroscope.extensions import has_extra_keys

        @has_extra_keys(int)
        class TD(TypedDict):
            a: str

        @has_extra_keys(bool)
        class TD2(TypedDict):
            a: str

        @has_extra_keys(bytes)
        class TD3(TypedDict):
            a: str

        @has_extra_keys(ReadOnly[int])
        class TD4(TypedDict):
            a: str

        def want_td(td: TD) -> None:
            pass

        def want_td4(td: TD4) -> None:
            pass

        def capybara(td: TD, td2: TD2, td3: TD3, anydict: Dict[str, Any]) -> None:
            want_td(td)
            want_td(td2)  # E: incompatible_argument
            want_td(td3)  # E: incompatible_argument
            want_td(anydict)  # E: incompatible_argument

            want_td4(td)
            want_td4(td2)
            want_td4(td3)  # E: incompatible_argument
            want_td4(anydict)  # E: incompatible_argument

    @assert_passes()
    def test_iteration(self):
        from typing import Union

        from typing_extensions import Literal, TypedDict

        from pycroscope.extensions import has_extra_keys

        @has_extra_keys(int)
        class TD(TypedDict):
            a: str

        class TD2(TypedDict):
            a: str

        def capybara(td: TD, td2: TD2) -> None:
            for k, v in td.items():
                assert_type(k, str)
                assert_type(v, Union[int, str])
            for k in td:
                assert_type(k, Union[str, Literal["a"]])

            for k, v in td2.items():
                assert_type(k, str)
                assert_type(v, str)
            for k in td2:
                assert_type(k, Union[str, Literal["a"]])

    @assert_passes()
    def test_explicit_items_compatible_with_extra_items(self):
        from typing_extensions import NotRequired, ReadOnly, TypedDict

        class MovieBase2(TypedDict, extra_items=int | None):
            name: str

        class MovieDetails(TypedDict, extra_items=int | None):
            name: str
            year: NotRequired[int]

        class MovieWithYear2(TypedDict, extra_items=int | None):
            name: str
            year: int | None

        class MovieSI(TypedDict, extra_items=ReadOnly[str | int]):
            name: str

        class MovieDetails5(TypedDict, extra_items=int):
            name: str
            actors: list[str]

        details2: MovieDetails = {"name": "Kill Bill Vol. 1", "year": 2003}
        movie2: MovieBase2 = details2  # E: incompatible_assignment

        details3: MovieWithYear2 = {"name": "Kill Bill Vol. 1", "year": 2003}
        movie3: MovieBase2 = details3  # E: incompatible_assignment

        details5: MovieDetails5 = {
            "name": "Kill Bill Vol. 2",
            "actors": ["Uma Thurman"],
        }
        movie5: MovieSI = details5  # E: incompatible_assignment
        print(movie2, movie3, movie5)

    @assert_passes()
    def test_closed_constructor(self):
        from typing_extensions import TypedDict

        class ClosedMovie(TypedDict, closed=True):
            name: str

        ClosedMovie(name="No Country for Old Men")
        # E: incompatible_argument
        ClosedMovie(name="No Country for Old Men", year=2007)

    @assert_passes()
    def test_extra_items_mutation_and_functional_constructor(self):
        from typing_extensions import NotRequired, ReadOnly, TypedDict

        class MovieExtra(TypedDict, extra_items=int):
            name: ReadOnly[str]
            year: NotRequired[int]

        title = "No Country for Old Men"

        MovieExtra(name=title, language=1)
        MovieExtra(name=title, language="English")  # E: incompatible_argument

        MovieFunctional = TypedDict("MovieFunctional", {"name": str}, extra_items=int)
        movie_dict = {"name": title}

        MovieFunctional(name=title, language=1)
        MovieFunctional(movie_dict, language=1)  # E: incompatible_call

        def capybara(movie: MovieExtra) -> None:
            movie["language"] = 1
            movie["language"] = "English"  # E: incompatible_argument
            movie["name"] = "No Country for Old Men"  # E: readonly_typeddict
            movie["year"] = "2007"  # E: incompatible_argument

    @assert_passes()
    def test_extra_items_conformance_operations(self):
        from typing_extensions import TypedDict, Unpack

        class MovieEI(TypedDict, extra_items=int):
            name: str

        def del_items(movie: MovieEI) -> None:
            del movie["name"]  # E: incompatible_argument
            del movie["year"]

        class MovieNoExtra(TypedDict):
            name: str

        class MovieExtra(TypedDict, extra_items=int):
            name: str

        def unpack_no_extra(**kwargs: Unpack[MovieNoExtra]) -> None:
            pass

        def unpack_extra(**kwargs: Unpack[MovieExtra]) -> None:
            pass

        title = "No Country for Old Men"
        unpack_no_extra(name=title, year=2007)  # E: incompatible_call
        unpack_extra(name=title, year=2007)


class TestTypedDict(TestNameCheckVisitorBase):
    @assert_passes(run_in_both_module_modes=True)
    def test_mapping_consistency(self):
        from typing import Any, Mapping, MutableMapping

        from typing_extensions import NotRequired, ReadOnly, TypedDict, assert_type

        class DefaultOpen(TypedDict):
            x: int
            y: int

        class ExtraInt(TypedDict, extra_items=int):
            x: NotRequired[int]

        class ReadOnlyExtraInt(TypedDict, extra_items=ReadOnly[int]):
            x: NotRequired[int]

        class RequiredExtraInt(TypedDict, extra_items=int):
            x: int

        def check(
            default_open: DefaultOpen,
            extra_int: ExtraInt,
            readonly_extra_int: ReadOnlyExtraInt,
            required_extra_int: RequiredExtraInt,
        ) -> None:
            assert_type(default_open["x"], int)
            assert_type(default_open.get("x"), int)
            mapping_object: Mapping[str, object] = default_open
            mapping_any: Mapping[str, Any] = default_open
            mapping_int: Mapping[str, int] = default_open  # E: incompatible_assignment
            dict_int: dict[str, int] = default_open  # E: incompatible_assignment
            dict_object: dict[str, object] = default_open  # E: incompatible_assignment
            dict_any: dict[Any, Any] = default_open  # E: incompatible_assignment

            precise_mapping: Mapping[str, int] = extra_int
            precise_dict: dict[str, int] = extra_int
            precise_mutable_mapping: MutableMapping[str, int] = extra_int

            readonly_dict: dict[str, int] = (  # E: incompatible_assignment
                readonly_extra_int
            )

            required_dict: dict[str, int] = (  # E: incompatible_assignment
                required_extra_int
            )
            print(
                mapping_object,
                mapping_any,
                mapping_int,
                dict_int,
                dict_object,
                dict_any,
                precise_mapping,
                precise_dict,
                precise_mutable_mapping,
                readonly_dict,
                required_dict,
            )

    def test_recursive_gradual_typeddict_materializations(self):
        self.assert_passes("""
            from __future__ import annotations

            from typing import Any

            from typing_extensions import ReadOnly, TypedDict

            class TDR(TypedDict):
                items: list[tuple[Any, TDR]]

            class TDInnerUnion(TypedDict):
                items: list[tuple[int, TDInnerUnion] | tuple[str, TDInnerUnion]]

            class TDAlternatingInt(TypedDict):
                items: list[tuple[int, TDAlternatingStr]]

            class TDAlternatingStr(TypedDict):
                items: list[tuple[str, TDAlternatingInt]]

            class TDAllFloat(TypedDict):
                items: list[tuple[float, TDAllFloat]]

            class TDAnyTail(TypedDict):
                items: list[tuple[int, TDAnyTail | Any]]

            class TDAltTail(TypedDict):
                items: list[tuple[int, list[tuple[str, TDAltTail]]]]

            def takes_r(x: TDR) -> None:
                pass

            def takes_inner_union(x: TDInnerUnion) -> None:
                pass

            def takes_alternating(x: TDAlternatingInt) -> None:
                pass

            def takes_any_tail(x: TDAnyTail) -> None:
                pass

            def takes_alt_tail(x: TDAltTail) -> None:
                pass

            def accepts_materializations(
                inner_union: TDInnerUnion,
                alternating: TDAlternatingInt,
                all_float: TDAllFloat,
            ) -> None:
                takes_r(inner_union)
                takes_r(alternating)
                takes_r(all_float)

            def rejects_static_mismatches(all_float: TDAllFloat) -> None:
                takes_inner_union(all_float)  # E: incompatible_argument
                takes_alternating(all_float)  # E: incompatible_argument

            def rejects_gradual_tail_mismatches(
                any_tail: TDAnyTail, alt_tail: TDAltTail
            ) -> None:
                takes_any_tail(alt_tail)  # E: incompatible_argument
                takes_alt_tail(any_tail)  # E: incompatible_argument

            class TDReadOnlyAnyTail(TypedDict):
                items: ReadOnly[list[tuple[int, TDReadOnlyAnyTail | Any]]]

            class TDReadOnlyAltTail(TypedDict):
                items: ReadOnly[list[tuple[int, list[tuple[str, TDReadOnlyAltTail]]]]]

            def takes_readonly_any_tail(x: TDReadOnlyAnyTail) -> None:
                pass

            def takes_readonly_alt_tail(x: TDReadOnlyAltTail) -> None:
                pass

            def readonly_caller(
                any_tail: TDReadOnlyAnyTail, alt_tail: TDReadOnlyAltTail
            ) -> None:
                takes_readonly_any_tail(alt_tail)  # E: incompatible_argument
                takes_readonly_alt_tail(any_tail)  # E: incompatible_argument
        """)

    @skip_before((3, 14))
    @assert_passes()
    def test_deferred_recursive_typeddicts(self):
        from typing import TypedDict

        from typing_extensions import assert_type

        class Node(TypedDict):
            child: Node
            value: int

        class Left(TypedDict):
            right: Right | None

        class Right(TypedDict):
            left: Left
            value: str

        def check(node: Node, left: Left, right: Right) -> None:
            assert_type(node["child"]["child"]["value"], int)
            node["child"]["value"] = "bad"  # E: incompatible_argument
            assert_type(right["left"]["right"], Right | None)
            if left["right"] is not None:
                assert_type(left["right"]["value"], str)

    @assert_passes()
    def test_recursive_typeddict_union(self):
        from typing import TypedDict, Union

        from typing_extensions import assert_type

        class Node0(TypedDict):
            field0: "Schema"
            field1: "Schema"
            value: int

        class Node1(TypedDict):
            field0: "Schema"
            field1: "Schema"
            value: int

        class Node2(TypedDict):
            field0: "Schema"
            field1: "Schema"
            value: int

        class Node3(TypedDict):
            field0: "Schema"
            field1: "Schema"
            value: int

        Schema = Union[Node0, Node1, Node2, Node3]

        def check(node: Schema) -> None:
            assert_type(node["value"], int)
            node["field0"]["value"] = "bad"  # E: incompatible_argument

    @skip_if_not_installed("pydantic")
    @assert_passes()
    def test_pydantic_type_adapter_recursive_schema(self):
        from pydantic import TypeAdapter

        adapter = TypeAdapter(int)
        assert_type(adapter.validate_json("1"), int)

    @skip_before((3, 14))
    @assert_passes()
    def test_deferred_recursive_typeddict_union(self):
        from typing import TypedDict, Union

        from typing_extensions import assert_type

        class Node0(TypedDict):
            field0: Schema
            field1: Schema
            value: int

        class Node1(TypedDict):
            field0: Schema
            field1: Schema
            value: int

        class Node2(TypedDict):
            field0: Schema
            field1: Schema
            value: int

        class Node3(TypedDict):
            field0: Schema
            field1: Schema
            value: int

        Schema = Union[Node0, Node1, Node2, Node3]

        def check(node: Schema) -> None:
            assert_type(node["value"], int)
            node["value"] = "bad"  # E: incompatible_argument

    def test_future_recursive_typeddict_union(self):
        self.assert_passes("""
            from __future__ import annotations
            from typing import Union
            from typing_extensions import Literal, TypedDict, assert_type

            class Node0(TypedDict):
                field0: Schema
                field1: Schema
                kind: Literal[0]

            class Node1(TypedDict):
                field0: Schema
                field1: Schema
                kind: Literal[1]

            class Node2(TypedDict):
                field0: Schema
                field1: Schema
                kind: Literal[2]

            class Node3(TypedDict):
                field0: Schema
                field1: Schema
                kind: Literal[3]

            Schema = Union[Node0, Node1, Node2, Node3]

            def check(node: Schema) -> None:
                assert_type(node["kind"], Literal[0, 1, 2, 3])
        """)

    @skip_before((3, 14))
    @assert_passes()
    def test_recursive_typeddicts_with_same_name(self):
        from typing import TypedDict

        from typing_extensions import assert_type

        class A:
            class Node(TypedDict):
                child: A.Node
                value: int

        class B:
            class Node(TypedDict):
                child: B.Node
                value: str

        class Pair(TypedDict):
            a: A.Node
            b: B.Node

        def check(pair: Pair) -> None:
            assert_type(pair["a"]["child"]["child"]["value"], int)
            assert_type(pair["b"]["child"]["child"]["value"], str)

    def test_mutually_recursive_typeddicts_do_not_recurse_forever(self):
        self.assert_passes("""
            from __future__ import annotations

            from typing_extensions import TypedDict

            class A1(TypedDict):
                x: A2

            class A2(TypedDict):
                x: A1

            class B1(TypedDict):
                x: B2

            class B2(TypedDict):
                x: B1

            def takes_a(x: A1) -> None:
                pass

            def caller(b: B1) -> None:
                takes_a(b)
        """)

    @assert_passes()
    def test_constructor(self):
        from typing_extensions import NotRequired, TypedDict

        class Capybara(TypedDict):
            x: int
            y: str

        class MaybeCapybara(TypedDict):
            x: int
            y: NotRequired[str]

        def capybara():
            cap = Capybara(x=1, y="2")
            assert_is_value(
                cap,
                TypedDictValue(
                    {
                        "x": TypedDictEntry(TypedValue(int)),
                        "y": TypedDictEntry(TypedValue(str)),
                    }
                ),
            )
            Capybara(x=1)  # E: incompatible_call

            maybe_cap = MaybeCapybara(x=1)
            assert_is_value(
                maybe_cap,
                TypedDictValue(
                    {
                        "x": TypedDictEntry(TypedValue(int)),
                        "y": TypedDictEntry(TypedValue(str), required=False),
                    }
                ),
            )

    @assert_passes()
    def test_function_scope_constructor_and_isinstance(self):
        from typing import TypedDict

        def run(movie: dict[str, object]) -> None:
            class Movie(TypedDict):
                name: str
                year: int

            m = Movie(name="Blade Runner", year=1982)
            assert_is_value(
                m,
                TypedDictValue(
                    {
                        "name": TypedDictEntry(TypedValue(str)),
                        "year": TypedDictEntry(TypedValue(int)),
                    }
                ),
            )

            if isinstance(movie, Movie):  # E: incompatible_argument
                pass

    @assert_passes()
    def test_function_scope_class_assignable_to_type(self):
        from typing import TypedDict

        def run() -> None:
            class Movie(TypedDict):
                name: str

            cls: type = Movie
            assert_type(cls, type)

    @assert_passes()
    def test_typevar_bound_disallows_typeddict(self):
        from typing import TypeVar

        from typing_extensions import TypedDict

        TypeVar("T", bound=TypedDict)  # E: invalid_annotation

    @assert_passes()
    def test_typevar_bound_allows_typeddict_class(self):
        from typing import TypeVar

        from typing_extensions import TypedDict

        class Movie(TypedDict):
            name: str

        TypeVar("T", bound=Movie)

        def run() -> None:
            class InnerMovie(TypedDict):
                name: str

            TypeVar("InnerT", bound=InnerMovie)

    @assert_passes()
    def test_unknown_key(self):
        from typing_extensions import TypedDict

        class Capybara(TypedDict):
            x: int

        def user(c: Capybara):
            assert_type(c["x"], int)
            c["y"]  # E: invalid_typeddict_key

    @assert_passes()
    def test_basic(self):
        from typing_extensions import TypedDict as TETypedDict

        T2 = TETypedDict("T2", {"a": int, "b": str})

        def capybara(y: T2):
            assert_is_value(
                y,
                TypedDictValue(
                    {
                        "a": TypedDictEntry(TypedValue(int)),
                        "b": TypedDictEntry(TypedValue(str)),
                    }
                ),
            )
            assert_type(y["a"], int)

    @skip_before((3, 15))
    @assert_passes(run_in_both_module_modes=True)
    def test_required_fields(self):
        from typing import TypedDict

        from typing_extensions import TypedDict as TETypedDict

        def f() -> None:
            TypedDict("A")  # E: incompatible_call
            TypedDict("B", None)  # E: incompatible_argument
            TypedDict("C", {})
            TypedDict("D", x=int)  # E: incompatible_call
            TETypedDict("A")  # E: incompatible_call
            TETypedDict("B", None)  # E: incompatible_argument
            TETypedDict("C", {})
            TETypedDict("D", x=int)  # E: incompatible_call

    @only_before((3, 15))
    @assert_passes(run_in_both_module_modes=True)
    def test_optional_fields(self):
        from typing import TypedDict

        from typing_extensions import TypedDict as TETypedDict

        def f() -> None:
            TypedDict("A")
            TypedDict("B", None)
            TypedDict("C", {})
            TETypedDict("A")
            TETypedDict("B", None)
            TETypedDict("C", {})

    @assert_passes()
    def test_functional_syntax_validation(self):
        from typing_extensions import TypedDict

        T = TypedDict("T", {"a": int})
        my_dict = {"a": int}
        Bad1 = TypedDict("Bad1", my_dict)  # E: incompatible_call
        Bad2 = TypedDict("Bad2", {1: int})  # E: incompatible_call
        Bad3 = TypedDict("WrongName", {"a": int})  # E: must_have_same_name

        def capybara(x: T) -> None:
            assert_type(x["a"], int)
            print(Bad1, Bad2, Bad3)

    @assert_passes(run_in_both_module_modes=True)
    def test_class_syntax_method_validation(self):
        from typing import Generic, TypeVar

        from typing_extensions import TypedDict

        class Movie(TypedDict):
            director: "Person"

        class Person(TypedDict):
            name: str

        class BadTypedDict(TypedDict):
            name: str

            def method(self):  # E: invalid_typeddict
                pass

        T = TypeVar("T")

        class GenericTypedDict(TypedDict, Generic[T]):
            value: T

        def capybara(
            movie: Movie,
            generic_typed_dict: GenericTypedDict,  # E: missing_generic_parameters
            specialized_generic_typed_dict: GenericTypedDict[int],
        ) -> str:
            print(generic_typed_dict)
            print(specialized_generic_typed_dict)
            return movie["director"]["name"]

    @skip_before((3, 11))
    @assert_passes(run_in_both_module_modes=True)
    def test_stdlib_typeddict_class_syntax_and_newtype_base(self):
        from typing import Generic, NewType, TypedDict, TypeVar

        class Movie(TypedDict):
            director: "Person"

        class Person(TypedDict):
            name: str

        T = TypeVar("T")

        class GenericMovie(TypedDict, Generic[T]):
            value: T

        BadMovieId = NewType("BadMovieId", Movie)  # E: incompatible_call

        def capybara(movie: Movie, generic_movie: GenericMovie[int]) -> str:
            print(BadMovieId)
            print(generic_movie)
            return movie["director"]["name"]

    @only_before((3, 15))
    @pytest.mark.filterwarnings(
        "ignore:The kwargs-based syntax for TypedDict definitions is deprecated.*:"
        "DeprecationWarning"
    )
    @pytest.mark.filterwarnings(
        "ignore:Failing to pass a value for the 'fields' parameter is deprecated.*:"
        "DeprecationWarning"
    )
    @assert_passes()
    def test_functional_syntax_keyword_fields(self):
        from typing_extensions import TypedDict

        try:
            Movie = TypedDict("Movie", name=str, year=int)
        except TypeError:
            Movie = TypedDict("Movie", {"name": str, "year": int})
        ok: Movie = {"name": "Blade Runner", "year": 1982}
        bad: Movie = {"name": "Blade Runner", "year": ""}  # E: incompatible_assignment
        print(ok, bad)

    @assert_passes()
    def test_functional_syntax_qualifiers(self):
        from typing_extensions import NotRequired, ReadOnly, Required, TypedDict

        Band = TypedDict("Band", {"name": str, "members": ReadOnly[list[str]]})
        RecursiveMovie = TypedDict(
            "RecursiveMovie",
            {"title": Required[str], "predecessor": NotRequired["RecursiveMovie"]},
        )

        band: Band = {"name": "blur", "members": []}
        band["members"] = ["Damon Albarn"]  # E: readonly_typeddict
        movie: RecursiveMovie = {
            "title": "Beethoven 3",
            "predecessor": {"title": "Beethoven 2"},
        }
        print(movie)

    @skip_if_not_installed("mypy_extensions")
    @pytest.mark.filterwarnings(
        "ignore:mypy_extensions.TypedDict is deprecated.*:DeprecationWarning"
    )
    @assert_passes()
    def test_mypy_extensions(self):
        from mypy_extensions import TypedDict as METypedDict

        T = METypedDict("T", {"a": int, "b": str})

        def capybara(x: T):
            assert_is_value(
                x,
                TypedDictValue(
                    {
                        "a": TypedDictEntry(TypedValue(int)),
                        "b": TypedDictEntry(TypedValue(str)),
                    }
                ),
            )
            assert_type(x["a"], int)

    @assert_passes()
    def test_unknown_key_unresolved(self):
        from typing_extensions import TypedDict

        T = TypedDict("T", {"a": int, "b": str})

        def capybara(x: T):
            val = x["not a key"]  # E: invalid_typeddict_key
            assert_is_value(val, AnyValue(AnySource.error))

    @assert_passes()
    def test_invalid_key(self):
        from typing_extensions import TypedDict

        T = TypedDict("T", {"a": int, "b": str})

        def capybara(x: T):
            x[0]  # E: invalid_typeddict_key

    @assert_passes()
    def test_total(self):
        from typing_extensions import TypedDict

        class TD(TypedDict, total=False):
            a: int
            b: str

        class TD2(TD):
            c: float

        def f(td: TD) -> None:
            pass

        def g(td2: TD2) -> None:
            pass

        def caller() -> None:
            f({})
            f({"a": 1})
            f({"a": 1, "b": "c"})
            f({"a": "a"})  # E: incompatible_argument
            g({"c": 1.0})
            g({})  # E: incompatible_argument

    @assert_passes()
    def test_disallow_non_typeddict_base(self):
        from typing import Generic, TypeVar

        from typing_extensions import TypedDict

        T = TypeVar("T")

        def capybara() -> None:
            class NonTypedDict:
                pass

            class BadTypedDict(TypedDict, NonTypedDict):  # E: invalid_base
                x: int

            class BadGenericTypedDict(TypedDict, Generic):  # E: invalid_base
                x: int

            class GenericTypedDict(TypedDict, Generic[T]):
                x: T

    @assert_passes()
    def test_typeddict_assignment_key_checks(self):
        from typing_extensions import TypedDict

        class Movie(TypedDict):
            name: str
            year: int

        def capybara(variable_key: str) -> None:
            movie: Movie
            movie = {"name": "Blade Runner"}  # E: incompatible_assignment
            print(movie)
            movie = {  # E: incompatible_assignment
                "name": "Blade Runner",
                "year": 1982.1,
            }
            print(movie)
            movie = {"name": "", "year": 1900, "other": 2}  # E: incompatible_assignment
            print(movie)
            movie = {variable_key: "", "year": 1900}  # E: incompatible_assignment
            print(movie)

    @assert_passes()
    def test_typeddict_clear_variants(self):
        from typing_extensions import NotRequired, ReadOnly, TypedDict

        class NonClosed(TypedDict):
            optional: NotRequired[int]

        class ClosedRequired(TypedDict, closed=True):
            required: int

        class ClosedOptional(TypedDict, closed=True):
            optional: NotRequired[int]

        class ClosedReadonly(TypedDict, closed=True):
            optional: ReadOnly[NotRequired[int]]

        class ClosedReadonlyExtra(TypedDict, extra_items=ReadOnly[int]):
            optional: NotRequired[int]

        class ClosedMutableExtra(TypedDict, extra_items=int):
            optional: NotRequired[int]

        def capybara(
            non_closed: NonClosed,
            closed_required: ClosedRequired,
            closed_optional: ClosedOptional,
            closed_readonly: ClosedReadonly,
            closed_readonly_extra: ClosedReadonlyExtra,
            closed_mutable_extra: ClosedMutableExtra,
        ) -> None:
            non_closed.clear()  # E: incompatible_call
            closed_required.clear()  # E: incompatible_call
            closed_optional.clear()
            closed_readonly.clear()  # E: incompatible_call
            closed_readonly_extra.clear()  # E: incompatible_call
            closed_mutable_extra.clear()

    @assert_passes()
    def test_typeddict_popitem_variants(self):
        from typing_extensions import (
            Never,
            NotRequired,
            ReadOnly,
            TypedDict,
            assert_type,
        )

        class NonClosed(TypedDict):
            optional: NotRequired[int]

        class ClosedRequired(TypedDict, closed=True):
            required: int

        class ClosedOptional(TypedDict, closed=True):
            optional: NotRequired[int]

        class ClosedReadonly(TypedDict, closed=True):
            optional: ReadOnly[NotRequired[int]]

        class ClosedReadonlyExtra(TypedDict, extra_items=ReadOnly[int]):
            optional: NotRequired[int]

        class ClosedMutableExtra(TypedDict, extra_items=int):
            optional: NotRequired[int]

        class ClosedEmpty(TypedDict, closed=True):
            pass

        def capybara(
            non_closed: NonClosed,
            closed_required: ClosedRequired,
            closed_optional: ClosedOptional,
            closed_readonly: ClosedReadonly,
            closed_readonly_extra: ClosedReadonlyExtra,
            closed_mutable_extra: ClosedMutableExtra,
            closed_empty: ClosedEmpty,
        ) -> None:
            # E: incompatible_call
            assert_type(non_closed.popitem()[1], object)
            closed_required.popitem()  # E: incompatible_call
            closed_optional.popitem()
            closed_readonly.popitem()  # E: incompatible_call
            closed_readonly_extra.popitem()  # E: incompatible_call
            closed_mutable_extra.popitem()
            assert_type(closed_empty.popitem()[1], Never)


class TestTypedDictImportFailures(TestNameCheckVisitorBase):
    @assert_passes(run_in_both_module_modes=True)
    def test_typeddict_fallback_after_import_failure(self):
        from typing import TypedDict

        from typing_extensions import NotRequired, ReadOnly, Required

        class F1(TypedDict):
            a: Required[int]
            b: ReadOnly[NotRequired[int]]
            c: ReadOnly[Required[int]]

        class TD_A1(TypedDict):
            x: int
            y: ReadOnly[int]

        class TD_A2(TypedDict):
            x: float
            y: ReadOnly[float]

        class TD_B1(TypedDict):
            x: ReadOnly[NotRequired[int]]
            y: ReadOnly[Required[int]]

        class TD_B2(TypedDict):
            x: ReadOnly[Required[int]]
            y: ReadOnly[NotRequired[int]]

        def capybara() -> None:
            class F3(F1):
                a: ReadOnly[int]  # E: invalid_typeddict

            class F4(F1):
                a: NotRequired[int]  # E: invalid_typeddict

            class F5(F1):
                b: ReadOnly[Required[int]]

            class F6(F1):
                c: ReadOnly[NotRequired[int]]  # E: invalid_typeddict

            class TD_A(TD_A1, TD_A2): ...  # E: invalid_base

            class TD_B(TD_B1, TD_B2): ...  # E: invalid_base

    @assert_passes(run_in_both_module_modes=True)
    def test_typeddict_extra_items_and_unpack_after_import_failure(self):
        from typing_extensions import TypedDict, Unpack

        class Movie(TypedDict, extra_items=bool):
            name: str

        MovieFunctional = TypedDict("MovieFunctional", {"name": str}, extra_items=bool)

        a: Movie = {"name": "Blade Runner", "year": 1982}  # E: incompatible_assignment
        # E: incompatible_assignment
        b: MovieFunctional = {"name": "Blade Runner", "year": 1982}

        class MovieNoExtra(TypedDict):
            name: str

        class MovieExtra(TypedDict, extra_items=int):
            name: str

        def unpack_no_extra(**kwargs: Unpack[MovieNoExtra]) -> None: ...

        def unpack_extra(**kwargs: Unpack[MovieExtra]) -> None: ...

        # E: incompatible_call
        unpack_no_extra(name="No Country for Old Men", year=2007)
        unpack_extra(name="No Country for Old Men", year=2007)

    @assert_passes(run_in_both_module_modes=True)
    def test_typeddict_class_syntax_after_import_failure(self):
        from typing import TypedDict

        class Movie(TypedDict):
            director: "Person"

        class Person(TypedDict):
            name: str

        def capybara() -> None:
            class BadTypedDict1(TypedDict):
                name: str

                def method(self):  # E: invalid_typeddict
                    pass

            class BadTypedDict2(TypedDict, metaclass=type):  # E: invalid_typeddict
                name: str

            class BadTypedDict3(TypedDict, other=True):  # E: invalid_typeddict
                name: str

    @assert_passes(run_in_both_module_modes=True)
    def test_synthetic_typeddict_inheritance_edge_cases_after_import_failure(self):
        from typing_extensions import NotRequired, ReadOnly, TypedDict

        class ClosedBase(TypedDict, closed=True):
            name: str

        class BadClosedChild(ClosedBase):
            year: int  # E: invalid_typeddict

        class ReadOnlyExtraBase(TypedDict, extra_items=ReadOnly[int]):
            name: str

        class BadReadOnlyExtraChild(ReadOnlyExtraBase):
            year: str  # E: invalid_typeddict

        class MutableExtraBase(TypedDict, extra_items=int):
            name: str

        class BadRequiredExtraChild(MutableExtraBase):
            year: int  # E: invalid_typeddict

        class BadOptionalExtraChild(MutableExtraBase):
            year: NotRequired[str]  # E: invalid_typeddict

        class MutableBase(TypedDict):
            x: int

        class BadMutableOverride(MutableBase):
            x: float  # E: invalid_typeddict

        class MutableLeft(TypedDict):
            x: int

        class ReadOnlyRight(TypedDict):
            x: ReadOnly[int]

        class BadBaseMutability(MutableLeft, ReadOnlyRight): ...  # E: invalid_base

        class ReadOnlyLeft(TypedDict):
            x: ReadOnly[int]

        class ReadOnlyWrongType(TypedDict):
            x: ReadOnly[str]

        class BadReadonlyTypes(ReadOnlyLeft, ReadOnlyWrongType): ...  # E: invalid_base

        class OptionalRight(TypedDict):
            x: NotRequired[int]

        class BadBaseRequiredness(MutableLeft, OptionalRight): ...  # E: invalid_base

    @assert_passes(run_in_both_module_modes=True)
    def test_typeddict_keyword_and_extra_items_validation_after_import_failure(self):
        from random import random

        from typing_extensions import NotRequired, ReadOnly, Required, TypedDict

        maybe_total = True if random() else 1
        maybe_closed = False if random() else 1

        class MutableExtraBase(TypedDict, extra_items=int):
            name: str

        class ReadOnlyExtraBase(TypedDict, extra_items=ReadOnly[int]):
            name: str

        class BadTotal(TypedDict, total=maybe_total):  # E: invalid_typeddict
            name: str

        class BadClosed(TypedDict, closed=maybe_closed):  # E: invalid_typeddict
            name: str

        class BadRequiredExtra(
            TypedDict, extra_items=Required[int]  # E: invalid_qualifier
        ):
            name: str

        class BadNotRequiredExtra(
            TypedDict, extra_items=NotRequired[int]  # E: invalid_qualifier
        ):
            name: str

        class BadClosedChild(MutableExtraBase, closed=True):  # E: invalid_typeddict
            pass

        class BadChangedExtra(  # E: invalid_typeddict
            MutableExtraBase, extra_items=str
        ):
            pass

        class ClosedChild(ReadOnlyExtraBase, closed=True):
            pass

        def capybara(value: ClosedChild) -> None:
            print(value["name"])

    @assert_passes(run_in_both_module_modes=True)
    def test_typeddict_closed_false_conflicts_with_closed_or_extra_items_base(self):
        from typing_extensions import TypedDict

        class ClosedBase(TypedDict, closed=True):
            name: str

        class ExtraItemsBase(TypedDict, extra_items=int):
            name: str

        class BadOpenClosedBase(ClosedBase, closed=False):  # E: invalid_typeddict
            pass

        class BadOpenExtraItemsBase(  # E: invalid_typeddict
            ExtraItemsBase, closed=False
        ):
            pass

    @assert_passes(allow_import_failures=True)
    def test_typeddict_kwargs_keyword_validation_after_import_failure(self):
        from typing_extensions import TypedDict

        extra_kwargs = {"other": True}

        class BadKwargs(TypedDict, **extra_kwargs):  # E: invalid_typeddict
            name: str


class TestTypedDictFunctionScope(TestNameCheckVisitorBase):
    @assert_passes()
    def test_function_scope_typeddict_readonly_inheritance(self):
        from typing import TypedDict

        from typing_extensions import NotRequired, ReadOnly, Required

        def run() -> None:
            class F1(TypedDict):
                a: Required[int]
                b: ReadOnly[NotRequired[int]]
                c: ReadOnly[Required[int]]

            class F3(F1):
                a: ReadOnly[int]  # E: invalid_typeddict

            class F4(F1):
                a: NotRequired[int]  # E: invalid_typeddict

            class F5(F1):
                b: ReadOnly[Required[int]]

            class F6(F1):
                c: ReadOnly[NotRequired[int]]  # E: invalid_typeddict

            class TD_A1(TypedDict):
                x: int
                y: ReadOnly[int]

            class TD_A2(TypedDict):
                x: float
                y: ReadOnly[float]

            class TD_A(TD_A1, TD_A2): ...  # E: invalid_base

            class TD_B1(TypedDict):
                x: ReadOnly[NotRequired[int]]
                y: ReadOnly[Required[int]]

            class TD_B2(TypedDict):
                x: ReadOnly[Required[int]]
                y: ReadOnly[NotRequired[int]]

            class TD_B(TD_B1, TD_B2): ...  # E: invalid_base

    @assert_passes()
    def test_function_scope_typeddict_values(self):
        from typing import TypedDict

        from typing_extensions import NotRequired, ReadOnly, Required

        def run() -> None:
            class OptionalName(TypedDict):
                name: ReadOnly[NotRequired[str]]

            class RequiredName(OptionalName):
                name: ReadOnly[Required[str]]

            d: RequiredName = {}  # E: incompatible_assignment
            print(d)

            class Movie(TypedDict):
                title: ReadOnly[str]

            movie: Movie = {"title": ""}
            movie["title"] = "x"  # E: readonly_typeddict


class TestReadOnly(TestNameCheckVisitorBase):
    @assert_passes()
    def test_basic(self):
        from typing import Any, Dict

        from typing_extensions import NotRequired, ReadOnly, TypedDict

        class TD(TypedDict):
            a: ReadOnly[NotRequired[int]]
            b: ReadOnly[str]

        def capybara(td: TD, anydict: Dict[str, Any]) -> None:
            td["a"] = 1  # E: readonly_typeddict
            td["b"] = "a"  # E: readonly_typeddict
            td.update(anydict)  # E: invalid_typeddict_key
            td.setdefault("a", 1)  # E: readonly_typeddict
            td.setdefault("b", "a")  # E: readonly_typeddict
            td.pop("a")  # E: readonly_typeddict
            td.pop("b")  # E: incompatible_argument
            del td["a"]  # E: readonly_typeddict
            del td["b"]  # E: readonly_typeddict

    @assert_passes()
    def test_compatibility(self):
        from typing import Any, Dict

        from typing_extensions import ReadOnly, TypedDict

        class TD(TypedDict):
            a: int

        class TD2(TypedDict):
            a: ReadOnly[int]

        class TD3(TypedDict):
            a: bool

        class TD4(TypedDict):
            a: str

        def want_td(td: TD) -> None:
            pass

        def want_td2(td: TD2) -> None:
            pass

        def capybara(
            td: TD, td2: TD2, td3: TD3, td4: TD4, anydict: Dict[str, Any]
        ) -> None:
            want_td(td)
            want_td(td2)  # E: incompatible_argument
            want_td(td3)  # E: incompatible_argument
            want_td(td4)  # E: incompatible_argument
            want_td(anydict)  # E: incompatible_argument

            want_td2(td)
            want_td2(td2)
            want_td2(td3)
            want_td2(td4)  # E: incompatible_argument
            want_td2(anydict)  # E: incompatible_argument

    @assert_passes(run_in_both_module_modes=True)
    def test_inheritance_validation_at_module_scope(self):
        from typing_extensions import NotRequired, ReadOnly, Required, TypedDict

        class F1(TypedDict):
            a: Required[int]
            b: ReadOnly[NotRequired[int]]
            c: ReadOnly[Required[int]]

        class F3(F1):
            a: ReadOnly[int]  # E: invalid_typeddict

        class F4(F1):
            a: NotRequired[int]  # E: invalid_typeddict

        class F5(F1):
            b: ReadOnly[Required[int]]

        class F6(F1):
            c: ReadOnly[NotRequired[int]]  # E: invalid_typeddict

        class TD_A1(TypedDict):
            x: int
            y: ReadOnly[int]

        class TD_A2(TypedDict):
            x: float
            y: ReadOnly[float]

        class TD_A(TD_A1, TD_A2): ...  # E: invalid_base

        class TD_B1(TypedDict):
            x: ReadOnly[NotRequired[int]]
            y: ReadOnly[Required[int]]

        class TD_B2(TypedDict):
            x: ReadOnly[Required[int]]
            y: ReadOnly[NotRequired[int]]

        class TD_B(TD_B1, TD_B2): ...  # E: invalid_base

    @assert_passes()
    def test_update_ignores_uninhabitable_optional_key(self):
        from typing_extensions import Never, NotRequired, ReadOnly, TypedDict

        class A(TypedDict):
            x: ReadOnly[int]
            y: int

        class B(TypedDict):
            x: NotRequired[Never]
            y: ReadOnly[int]

        def capybara(a: A, b: B) -> None:
            a.update(a)  # E: readonly_typeddict
            a.update(b)

    @assert_passes()
    def test_annotated_plus_qualifier(self):
        from typing_extensions import Annotated, ReadOnly, TypedDict

        class TD(TypedDict):
            a: Annotated[ReadOnly[int], ""]

        td: TD = {"a": 1}  # OK
        td2: TD = {"a": "x"}  # E: incompatible_assignment

        def capybara(td: TD) -> None:
            assert_type(td["a"], int)
            td["a"] = 1  # E: readonly_typeddict

    @assert_passes()
    def test_annotated_plus_multiple_qualifiers(self):
        from typing_extensions import (
            Annotated,
            NotRequired,
            ReadOnly,
            Required,
            TypedDict,
        )

        class Movie2(TypedDict):
            title: Required[ReadOnly[str]]  # OK
            year: Annotated[NotRequired[ReadOnly[int]], ""]  # OK

        m2: Movie2 = {"title": "", "year": 1991}
        m2["title"] = ""  # E: readonly_typeddict
        m2["year"] = 1992  # E: readonly_typeddict


class TestClosed(TestNameCheckVisitorBase):
    @assert_passes()
    def test_basic(self):
        from typing import Any, Dict

        from typing_extensions import NotRequired, TypedDict

        class Closed(TypedDict, closed=True):
            a: NotRequired[int]
            b: str

        class Open(TypedDict):
            a: NotRequired[int]
            b: str

        def want_closed(td: Closed) -> None:
            pass

        def want_open(td: Open) -> None:
            pass

        def capybara(closed: Closed, open: Open, anydict: Dict[str, Any]) -> None:
            closed["a"] = 1
            closed["b"] = "a"
            closed["a"] = "x"  # E: incompatible_argument

            open["a"] = 1
            open["b"] = "a"
            open["a"] = "x"  # E: incompatible_argument

            closed.update(anydict)  # E: invalid_typeddict_key
            open.update(anydict)  # E: invalid_typeddict_key

            x: Closed = {"a": 1, "b": "a", "c": "x"}  # E: incompatible_assignment
            y: Open = {"a": 1, "b": "a"}
            print(x, y)

            want_closed(closed)
            want_closed(open)  # E: incompatible_argument

            want_open(open)
            want_open(closed)
