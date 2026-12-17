"""

Extensions to the type system supported by pycroscope. These can be imported at runtime and used in
user code.

Several type system extensions are used with the ``Annotated`` type from
`PEP 593 <https://www.python.org/dev/peps/pep-0593/>`_. This allows them to
be gracefully ignored by other type checkers.

"""

import enum
import types
import typing
from collections import defaultdict
from collections.abc import Callable, Container, Generator, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any, Literal, NoReturn, TypeVar
from typing import overload as real_overload

import typing_extensions

import pycroscope

if TYPE_CHECKING:
    from .value import AnySource, CanAssign, CanAssignContext, TypeVarMap, Value


class CustomCheck:
    """A mechanism for extending the type system with user-defined checks.

    To use this, create a subclass of ``CustomCheck`` that overrides the
    ``can_assign`` method, and place it in an ``Annotated`` annotation. The
    return value is equivalent to that of :meth:`pycroscope.value.Value.can_assign`.

    A simple example is :class:`LiteralOnly`, which is also exposed by pycroscope
    itself::

        class LiteralOnly(CustomCheck):
            def can_assign(self, value: "Value", ctx: "CanAssignContext") -> "CanAssign":
                for subval in pycroscope.value.flatten_values(value):
                    if not isinstance(subval, pycroscope.value.KnownValue):
                        return pycroscope.value.CanAssignError("Value must be a literal")
                return {}

        def func(arg: Annotated[str, LiteralOnly()]) -> None:
            ...

        func("x")  # ok
        func(str(some_call()))  # error

    It is also possible to customize checks in the other direction
    by overriding the ``can_be_assigned()`` method. For example, if
    the above ``CustomCheck`` overrode the ``can_be_assigned`` method
    instead, a value of type ``Annotated[str, LiteralOnly()]`` could
    only be passed to functions that take a ``Literal`` parameter.

    A ``CustomCheck`` can also be generic over a ``TypeVar``. To implement support
    for ``TypeVar``, two more methods must be overridden:

    - ``walk_values()`` should yield all ``TypeVar`` objects contained in the check,
      wrapped in a :class:`pycroscope.value.TypeVarValue`.
    - ``substitute_typevars()`` takes a map from ``TypeVar`` to
      :class:`pycroscope.value.Value` objects and returns a new ``CustomCheck``.

    """

    def can_assign(self, __value: "Value", __ctx: "CanAssignContext") -> "CanAssign":
        return {}

    def can_be_assigned(
        self, __value: "Value", __ctx: "CanAssignContext"
    ) -> "CanAssign":
        return {}

    def walk_values(self) -> Iterable["Value"]:
        return []

    def substitute_typevars(self, typevars: "TypeVarMap") -> "CustomCheck":
        return self


class PredicateCheck(CustomCheck):
    """Base class for checks that represent a predicate constraint."""

    def substitute_typevars(self, typevars: "TypeVarMap") -> "PredicateCheck":
        return self


@dataclass(frozen=True)
class LiteralOnly(CustomCheck):
    """Custom check that allows only values pycroscope infers as literals.

    Example::

        def func(arg: Annotated[str, LiteralOnly()]) -> None:
            ...

        func("x")  # ok
        func(str(some_call()))  # error

    This can be useful to prevent user-controlled input in security-sensitive
    APIs.

    """

    def can_assign(self, value: "Value", ctx: "CanAssignContext") -> "CanAssign":
        for subval in pycroscope.value.flatten_values(value):
            if not isinstance(subval, pycroscope.value.KnownValue):
                return pycroscope.value.CanAssignError("Value must be a literal")
        return {}


@dataclass(frozen=True)
class NoAny(CustomCheck):
    """Custom check that disallows passing `Any`."""

    deep: bool = False
    """If true, disallow `Any` in nested positions (e.g., `list[Any]`)."""
    allowed_sources: Container["AnySource"] = field(
        default_factory=lambda: frozenset({pycroscope.value.AnySource.unreachable})
    )
    """Allow `Any` with these sources."""

    def can_assign(self, value: "Value", ctx: "CanAssignContext") -> "CanAssign":
        if self.deep:
            vals = value.walk_values()
        else:
            vals = pycroscope.value.flatten_values(value)
        for subval in vals:
            if self._is_disallowed(subval):
                return pycroscope.value.CanAssignError(f"Value may not be {subval}")
        return {}

    def _is_disallowed(self, value: "Value") -> bool:
        return (
            isinstance(value, pycroscope.value.AnyValue)
            and value.source not in self.allowed_sources
        )


@dataclass(frozen=True)
class ValidRegex(CustomCheck):
    """Custom check that allows only values that are valid regular expressions.

    Example::

        def func(arg: Annotated[str, ValidRegex()]) -> None:
            ...

        func(".*")  # ok
        func("[")  # error

    """

    def can_assign(self, value: "Value", ctx: "CanAssignContext") -> "CanAssign":
        error = pycroscope.regex_check.check_regex_in_value(value)
        if error is not None:
            return error
        return {}


class _AsynqCallableMeta(type):
    def __getitem__(
        self, params: tuple[Literal[Ellipsis] | list[object], object]
    ) -> Any:
        if not isinstance(params, tuple) or len(params) != 2:
            raise TypeError(
                "AsynqCallable[...] should be instantiated "
                "with two arguments (the argument list and a type)."
            )
        if not isinstance(params[0], list) and params[0] is not Ellipsis:
            raise TypeError("The first argument to AsynqCallable must be a list or ...")
        return AsynqCallable(
            Ellipsis if params[0] is Ellipsis else tuple(params[0]), params[1]
        )


@dataclass(frozen=True)
class AsynqCallable(metaclass=_AsynqCallableMeta):
    """Represents an `asynq <https://github.com/quora/asynq>`_ function (a function decorated with
    ``@asynq()``).

    Similar to ``Callable``, but ``AsynqCallable`` also supports calls
    through ``.asynq()``. Because asynq functions can also be called synchronously,
    an asynq function is assignable to a non-asynq function, but not the reverse.

    The first argument should be the argument list, as for ``Callable``. Examples::

        AsynqCallable[..., int]  # may take any arguments, returns an int
        AsynqCallable[[int], str]  # takes an int, returns a str

    """

    args: Literal[Ellipsis] | tuple[object, ...]
    return_type: object

    # Returns AsynqCallable but pycroscope interprets that as AsynqCallable[..., Any]
    def __getitem__(self, item: object) -> Any:
        if not isinstance(item, tuple):
            item = (item,)
        params = self.__parameters__
        if len(params) != len(item):
            raise TypeError(f"incorrect argument count for {self}")
        substitution = dict(zip(params, item))

        def replace_type(arg: object) -> object:
            if isinstance(arg, TypeVar):
                return substitution[arg]
            elif hasattr(arg, "__parameters__"):
                # static analysis: ignore[unsupported_operation]
                return arg[tuple(substitution[param] for param in arg.__parameters__)]
            else:
                return arg

        if self.args is Ellipsis:
            new_args = Ellipsis
        else:
            new_args = tuple(replace_type(arg) for arg in self.args)
        new_return_type = replace_type(self.return_type)
        return AsynqCallable(new_args, new_return_type)

    @property
    def __parameters__(self) -> tuple["TypeVar", ...]:
        params = []
        for arg in self._inner_types:
            if isinstance(arg, TypeVar):
                params.append(arg)
            elif hasattr(arg, "__parameters__"):
                params += arg.__parameters__
        return tuple(dict.fromkeys(params))

    @property
    def _inner_types(self) -> Iterable[object]:
        if self.args is not Ellipsis:
            yield from self.args
        yield self.return_type

    def __or__(self, other: object) -> Any:
        return typing.Union[self, other]  # noqa: UP007

    def __ror__(self, other: object) -> Any:
        return typing.Union[other, self]  # noqa: UP007

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError(f"{self} is not callable")


class Exact:
    """Instances whose runtime class is exactly the given class."""

    def __class_getitem__(cls, arg: object) -> Any:
        return types.GenericAlias(cls, arg)

    def __new__(cls) -> NoReturn:
        raise TypeError("Exact cannot be instantiated")


@dataclass(frozen=True)
class Intersection:
    """An intersection of two (or more) types.

    The intersection of two fully static types is the static type that contains
    all elements common to both types. The intersection of two gradual types is a
    gradual type that can materialize to all types that are materializations of both
    elements of the intersection.

    """

    args: tuple[object, ...]

    def __class_getitem__(cls, params: tuple[object, ...]) -> Any:
        if not isinstance(params, tuple):
            raise TypeError(f"{cls.__name__}[...] should be instantiated with a tuple")
        return cls(params)

    @property
    def __parameters__(self) -> tuple["TypeVar", ...]:
        params = []
        for arg in self.args:
            if isinstance(arg, TypeVar):
                params.append(arg)
            elif hasattr(arg, "__parameters__"):
                params += arg.__parameters__
        return tuple(dict.fromkeys(params))

    def __getitem__(self, item: object) -> Any:
        return types.GenericAlias(
            self, item  # static analysis: ignore[incompatible_argument]
        )

    def __or__(self, other: object) -> Any:
        return typing.Union[self, other]  # noqa: UP007

    def __ror__(self, other: object) -> Any:
        return typing.Union[other, self]  # noqa: UP007

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError(f"{self} is not callable")


@dataclass(frozen=True)
class Not:
    """The negation of another type.

    ``Not[T]`` contains all values that are not members of ``T``. This is most
    useful in intersections such as ``Intersection[Sequence[str], Not[str]]``.

    """

    arg: object

    def __class_getitem__(cls, param: object) -> Any:
        if isinstance(param, tuple):
            if len(param) != 1:
                raise TypeError(f"{cls.__name__}[...] should have exactly one argument")
            (param,) = param
        return cls(param)

    @property
    def __parameters__(self) -> tuple["TypeVar", ...]:
        if isinstance(self.arg, TypeVar):
            return (self.arg,)
        if hasattr(self.arg, "__parameters__"):
            return self.arg.__parameters__
        return ()

    def __getitem__(self, item: object) -> Any:
        return types.GenericAlias(
            self, item  # static analysis: ignore[incompatible_argument]
        )

    def __or__(self, other: object) -> Any:
        return typing.Union[self, other]  # noqa: UP007

    def __ror__(self, other: object) -> Any:
        return typing.Union[other, self]  # noqa: UP007

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError(f"{self} is not callable")


@dataclass(frozen=True)
class Overlapping:
    """A type that accepts values whose type overlaps with another type.

    ``Overlapping[T]`` accepts a value of type ``U`` if ``T & U`` is not ``Never``.

    """

    arg: object

    def __class_getitem__(cls, param: object) -> Any:
        if isinstance(param, tuple):
            if len(param) != 1:
                raise TypeError(f"{cls.__name__}[...] should have exactly one argument")
            (param,) = param
        return cls(param)

    @property
    def __parameters__(self) -> tuple["TypeVar", ...]:
        if isinstance(self.arg, TypeVar):
            return (self.arg,)
        if hasattr(self.arg, "__parameters__"):
            return self.arg.__parameters__
        return ()

    def __getitem__(self, item: object) -> Any:
        return types.GenericAlias(
            self, item  # static analysis: ignore[incompatible_argument]
        )

    def __or__(self, other: object) -> Any:
        return typing.Union[self, other]  # noqa: UP007

    def __ror__(self, other: object) -> Any:
        return typing.Union[other, self]  # noqa: UP007

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError(f"{self} is not callable")


class _ParameterGuardMeta(type):
    def __getitem__(self, params: tuple[str, object]) -> Any:
        if not isinstance(params, tuple) or len(params) != 2:
            raise TypeError(
                f"{self.__name__}[...] should be instantiated "
                "with two arguments (a variable name and a type)."
            )
        if not isinstance(params[0], str):
            raise TypeError(f"The first argument to {self.__name__} must be a string")
        return self(params[0], params[1])


@dataclass(frozen=True)
class ParameterTypeGuard(metaclass=_ParameterGuardMeta):
    """A guard on an arbitrary parameter. Used with ``Annotated``.

    Example usage::

        def is_int(arg: object) -> Annotated[bool, ParameterTypeGuard["arg", int]]:
            return isinstance(arg, int)

    """

    varname: str
    guarded_type: object


@dataclass(frozen=True)
class NoReturnGuard(metaclass=_ParameterGuardMeta):
    """A no-return guard on an arbitrary parameter. Used with ``Annotated``.

    If the function returns, then the condition is true.

    Example usage::

        def assert_is_int(arg: object) -> Annotated[bool, NoReturnGuard["arg", int]]:
            assert isinstance(arg, int)

    """

    varname: str
    guarded_type: object


class _TypeGuardMeta(type):
    def __getitem__(self, params: object) -> "TypeGuard":
        return TypeGuard(params)


@dataclass(frozen=True)
class TypeGuard(metaclass=_TypeGuardMeta):
    """Type guards, as defined in `PEP 647 <https://www.python.org/dev/peps/pep-0647/>`_.

    New code should instead use ``typing_extensions.TypeGuard`` or
    (in Python 3.10 and higher) ``typing.TypeGuard``.

    Example usage::

        def is_int_list(arg: list[Any]) -> TypeGuard[list[int]]:
            return all(isinstance(elt, int) for elt in arg)

    """

    guarded_type: object


class _ExternalTypeMeta(type):
    def __getitem__(self, params: str) -> "ExternalType":
        if not isinstance(params, str):
            raise TypeError(f"ExternalType expects a string, not {params!r}")
        return ExternalType(params)


@dataclass(frozen=True)
class ExternalType(metaclass=_ExternalTypeMeta):
    """`ExternalType` is a way to refer to a type that is not imported at runtime.
    The type must be given as a string representing a fully qualified name.

    Example usage::

        from pycroscope.extensions import ExternalType

        def function(arg: ExternalType["other_module.Type"]) -> None:
            pass

    To resolve the type, pycroscope will import `other_module`, but the module
    using `ExternalType` does not have to import `other_module`.

    `typing.TYPE_CHECKING` can be used in a similar fashion, but `ExternalType`
    can be more convenient when programmatically generating types. Our motivating
    use case is our database schema definition file: we would like to map each
    column to the enum it corresponds to, but those enums are defined in code
    that should not be imported by the schema definition.

    """

    type_path: str

    # This makes it possible to use ExternalType within e.g. Annotated
    def __call__(self) -> NoReturn:
        raise NotImplementedError("just here to fool typing._type_check")

    def __or__(self, other: object) -> Any:
        return typing.Union[self, other]  # noqa: UP007

    def __ror__(self, other: Any) -> Any:
        return typing.Union[other, self]  # noqa: UP007


_T = TypeVar("_T")


def reveal_type(value: _T) -> _T:
    """Inspect the inferred type of an expression.

    Calling this function will make pycroscope print out the argument's
    inferred value in a human-readable format. At runtime it does nothing.

    This is automatically exposed as a global during type checking, so in
    code that is not run at import, `reveal_type()` can be used without
    being imported.

    Example::

        def f(x: int) -> None:
            reveal_type(x)  # Revealed type is "int"

    At runtime this returns the argument unchanged.

    """
    return value


def reveal_locals() -> None:
    """Reveal the types of all local variables.

    When the type checker encounters a call to this function,
    it prints the type of all variables in the local scope.

    This does nothing at runtime.

    """
    pass


def assert_type(val: _T, typ: Any) -> _T:
    """Assert the inferred static type of an expression.

    When a static type checker encounters a call to this function,
    it checks that the inferred type of `val` matches the `typ`
    argument, and if it dooes not, it emits an error.

    Example::

        def f(x: int) -> None:
            assert_type(x, int)  # ok
            assert_type(x, str)  # error

    This is useful for checking that the type checker interprets
    a complicated set of type annotations in the way the user intended.

    At runtime this returns the first argument unchanged.

    """
    return val


@contextmanager
def assert_error() -> Generator[None]:
    """Context manager that asserts that code produces a type checker error.

    Example::

        with assert_error():  # ok
            1 + "x"

        with assert_error():  # error: no error found in this block
            1 + 1

    """
    yield


def deprecated(__msg: str) -> typing.Callable[[_T], _T]:
    """Indicate that a class, function or overload is deprecated.

    Usage::

        @deprecated("Use B instead")
        class A:
            pass
        @deprecated("Use g instead")
        def f():
            pass
        @deprecated("int support is deprecated")
        @overload
        def g(x: int) -> int: ...
        @overload
        def g(x: str) -> int: ...

    When this decorator is applied to an object, the type checker
    will generate a diagnostic on usage of the deprecated object.

    No runtime warning is issued. The decorator sets the ``__deprecated__``
    attribute on the decorated object to the deprecation message
    passed to the decorator.

    See PEP 702 for details.
    """

    def decorator(__arg: _T) -> _T:
        __arg.__deprecated__ = __msg
        return __arg

    return decorator


_overloads: dict[str, list[Callable[..., Any]]] = defaultdict(list)
_type_evaluations: dict[str, list[Callable[..., Any]]] = defaultdict(list)


def get_overloads(fully_qualified_name: str) -> list[Callable[..., Any]]:
    """Return all defined runtime overloads for this fully qualified name."""
    return _overloads[fully_qualified_name]


def get_type_evaluations(fully_qualified_name: str) -> Sequence[Callable[..., Any]]:
    """Return the type evaluation function for this fully qualified name, or None."""
    return _type_evaluations[fully_qualified_name]


if TYPE_CHECKING:
    from typing import overload as overload

else:

    def overload(func: Callable[..., Any]) -> Callable[..., Any]:
        """A version of `typing.overload` that is inspectable at runtime.

        If this decorator is used for a function `some_module.some_function`, calling
        ``pycroscope.extensions.get_overloads("some_module.some_function")`` will
        return all the runtime overloads.

        """
        from .safe import get_fully_qualified_name

        key = get_fully_qualified_name(func)
        if key is not None:
            _overloads[key].append(func)
        return real_overload(func)


def patch_typing_overload() -> None:
    """Monkey-patch ``typing.overload`` with our custom ``@overload`` decorator.

    This allows files imported after this file to use the ``@overload`` decorator
    and have it be recognized by pycroscope.

    """
    typing.overload = overload
    typing_extensions.overload = overload


def evaluated(func: Callable[..., Any]) -> Callable[..., Any]:
    """Marks a type evaluation function."""
    key = f"{func.__module__}.{func.__qualname__}"
    _type_evaluations[key].append(func)
    func.__is_type_evaluation__ = True
    return func


def is_provided(arg: Any) -> bool:
    """Helper function for type evaluators.

    May not be called at runtime.

    """
    raise NotImplementedError(
        "is_provided() may only be called in type evaluation functions"
    )


def is_positional(arg: Any) -> bool:
    """Helper function for type evaluators.

    May not be called at runtime.

    """
    raise NotImplementedError(
        "is_positional() may only be called in type evaluation functions"
    )


def is_keyword(arg: Any) -> bool:
    """Helper function for type evaluators.

    May not be called at runtime.

    """
    raise NotImplementedError(
        "is_keyword() may only be called in type evaluation functions"
    )


def is_of_type(arg: Any, type: Any, *, exclude_any: bool = False) -> bool:
    """Helper function for type evaluators.

    May not be called at runtime.

    """
    raise NotImplementedError(
        "is_of_type() may only be called in type evaluation functions"
    )


def show_error(message: str, *, argument: Any | None = None) -> bool:
    """Helper function for type evaluators.

    May not be called at runtime.

    """
    raise NotImplementedError(
        "show_error() may only be called in type evaluation functions"
    )


def has_extra_keys(value_type: object = Any) -> Callable[[_T], _T]:
    """Decorator for ``TypedDict`` types, indicating that the dict
    has additional keys of the given type.

    This is an experimental feature.

    Example usage::

        @has_extra_keys(str)
        class TD(TypedDict):
            a: int

        def f(x: TD) -> None:
            assert_type(x["a"], int)
            assert_type(x["arbitrary_key"], str)

    """

    def decorator(cls: _T) -> _T:
        cls.__extra_keys__ = value_type
        return cls

    return decorator


class EnumName:
    """A type representing the names of members of an enum.

    Equivalent to a Literal type, but using this will produce nicer error messages
    for users.

    """

    def __class_getitem__(self, enum_cls: type[enum.Enum]) -> Any:
        return Annotated[str, pycroscope.annotated_types.EnumName(enum_cls)]
