# Type system

Pycroscope supports most of the Python type system, as specified in [PEP 484](https://www.python.org/dev/peps/pep-0484/) and various later PEPs and in the [Python documentation](https://docs.python.org/3/library/typing.html). It uses type annotations to infer types and checks for type compatibility in calls and return types. Supported type system features include generics like `List[int]`, `NewType`, `TypedDict`, `TypeVar`, and `Callable`.

Classes declared with `NamedTuple` in stubs expose generated methods such as
`_replace`, `_asdict`, and `_make`, including when the runtime class inherits from
a `collections.namedtuple` class. Methods returning `Self`, such as `_replace`
and `_make`, preserve the concrete subclass type.

On Python 3.14 and later, pycroscope infers `string.templatelib.Template` for
template strings such as `t"Hi {name}"`. It checks expressions in interpolations
and format specifications, including both `value` and `width` in `t"{value:{width}}"`.

For direct calls to named tuples and frozen `@dataclass` classes, pycroscope
can narrow read-only fields to the types of the supplied arguments. For
example, given a named tuple `Event` with fields `kind: str` and `data: object`,
`Event("start", data)` has a `kind` of type `Literal["start"]`. Indexing and
unpacking the named tuple preserve the same field types.

The result is an intersection of the original instance type and an anonymous
protocol describing the narrower fields. It remains assignable to the class,
although an exact `assert_type` check against the original type may fail.

When a field is omitted, pycroscope uses its known default or the inferred
return type of its default factory. For example, if `count: int = 0` is
omitted, its type narrows to `Literal[0]`. An optional key in `**kwargs`
can supply a value or leave the default in place, so both types are possible.

For frozen dataclasses, pycroscope requires a generated initializer and
skips narrowing when a custom `__post_init__` could change the stored values.

Pycroscope checks `dataclasses.replace()` against the constructor of the
dataclass's static type, even when the instance could be a subclass.
For example, given a dataclass `Point` with integer fields `x` and `y`
and a parameter `p: Point`, `replace(p, x="bad")` is an error. The
constructor receives the original `y` and the new `x`. To change a field
defined only on a subclass, first narrow `p` to that subclass.

A replacement must supply every `InitVar` without a default and cannot
specify fields declared with `init=False`. For frozen dataclasses, the
result keeps the declared field types because replacement can change the
values inferred from the original constructor arguments.

After a successful `hasattr(obj, "name")` check, pycroscope intersects the
original type of `obj` with an anonymous protocol that exposes a readable
`name` attribute of type `Any`. This lets you pass `obj` to a function that
expects a protocol with a read-only `name` property. The check alone does
not establish that the attribute is writable.

## Extensions

In addition to the standard Python type system, pycroscope supports a number of non-standard extensions:

- Callable literals: you can declare a parameter as `Literal[some_function]` and it will accept any callable assignable to `some_function`. Pycroscope also supports Literals of various other types in addition to those supported by [PEP 586](https://www.python.org/dev/peps/pep-0586/).
- `pycroscope.extensions.AsynqCallable` is a variant of `Callable` that applies to `asynq` functions.
- `pycroscope.extensions.Exact[C]` requires an instance whose runtime class is exactly `C`.
- `pycroscope.extensions.Overlapping[T]` accepts values whose types overlap with `T` (that is, where `T & U` is not `Never`).
- `pycroscope.extensions.Intersection[A, B]` describes values satisfying both
  types. For example, `Intersection[tuple[int | str, bytes], tuple[str, bytes | float]]`
  simplifies to `tuple[str, bytes]`. Each position uses the usual intersection
  rules, so intersecting `tuple[int, ...]` with `tuple[Any, int | str]` gives
  `tuple[Intersection[int, Any], int]`. When one tuple has a fixed length, it
  determines how many positions a repeated element occupies in the other tuple.
  For example, `tuple[*tuple[str, ...], int]` intersected with `tuple[object, object, object]`
  gives `tuple[str, str, int]`.
- `pycroscope.extensions.Not[T]` is a negation type that accepts values outside `T`; it is most useful together with `pycroscope.extensions.Intersection`.
- `pycroscope.extensions.ParameterTypeGuard` is a generalization of PEP 649's `TypeGuard` that allows guards on any parameter to a function. To use it, return `Annotated[bool, ParameterTypeGuard["arg", SomeType]]`.
- `pycroscope.extensions.ExternalType` is a way to refer to a type that cannot
  be referenced by name in contexts where using `if TYPE_CHECKING` is not possible.
- `pycroscope.extensions.CustomCheck` is a powerful mechanism to extend the type system
  with custom user-defined checks.

They are explained in more detail below.

### Exact types

`Exact[C]` means that `type(x) is C`. An `Exact[C]` can be used wherever `C`
is expected. A subclass instance cannot satisfy `Exact[C]`, even when the
subclass is final. Numeric promotions do not apply inside `Exact`, so
`Exact[float]` excludes integers and `Exact[int]` excludes booleans.

```python
from pycroscope.extensions import Exact

def encode(value: Exact[int]) -> str:
    return str(value)

def example(value: int) -> None:
    encode(1)
    encode(True)  # error
    encode(value)  # error, value could be an instance of a subclass
    if type(value) is int:
        encode(value)
```

Pycroscope recognizes literals, instances of final classes, and direct
constructor calls when it can determine the result's class. For a direct
call `C()`, pycroscope infers `Exact[C]` if the selected `__new__` returns
`Self`, including when the method is inherited. A factory that can return
a subclass should annotate `__new__` with `C` instead. Calls through a
variable of type `type[C]` do not imply an exact result.

For a custom metaclass, pycroscope follows `__new__` when the metaclass
inherits `type.__call__`, omits the return annotation on `__call__`, or
returns the instance type of its receiver, as in
`def __call__(cls: type[T], *args, **kwargs) -> T`. An explicit return
annotation of `C` leaves the result broad, while `Exact[C]` requires an
exact instance.

An identity check works in either order. The negative branch excludes
alternatives known to have that exact class, while retaining possible
subclasses.

`assert_type` checks type equivalence. For a non-final class `C` with an
ordinary constructor, `assert_type(C(), Exact[C])` passes and
`assert_type(C(), C)` fails. Assigning the result to a variable of type `C`
is still valid.

When inferring generic arguments, pycroscope widens exact types wherever it
widens literals. For example, suppose `Box[T]` stores its argument in a
mutable field of type `T`. Given `x: Exact[C]`, pycroscope infers `Box[C]`
for `Box(x)`. To restrict the field to exact instances, write
`Box[Exact[C]](x)`.

Use a single class as the argument. `Any`, protocols, and unions are invalid.
Generic arguments keep their ordinary variance, so `Exact[list[int]]`
requires a built-in list with element type `int`. The annotation
`type[Exact[C]]` denotes the class object `C` itself. At runtime, use
`type(x) is C` to test membership.

### Extended literals

Literal types are specified by [PEP 586](https://www.python.org/dev/peps/pep-0586/). The PEP only supports Literals of int, str, bytes, bool, Enum, and None objects, but pycroscope accepts Literals over all Python objects.

If you want strict PEP 586 validation, enable the `invalid_literal` error code. It is off by default.

As an extension, pycroscope accepts any compatible callable for a Literal over a function type. This allows more flexible callable types.

For example:

```python
from typing_extensions import Literal

def template(x: int, y: str = "") -> None:
    pass

def takes_template(func: Literal[template]) -> None:
    func(x=1, y="x")

def good_callable(x: int, y: str = "default", z: float = 0.0) -> None:
    pass

takes_template(good_callable)  # accepted

def bad_callable(not_x: int, y: str = "") -> None:
    pass

takes_template(bad_callable)  # rejected
```

### Negation types

`Not[T]` represents values that are not members of `T`. For example, `Not[int]`
accepts a `str` but rejects an `int` or a `bool`. The implementation simplifies
basic intersections with negation types, so `Intersection[int | str, Not[str]]`
is treated as `int`.

```python
from pycroscope.extensions import Intersection, Not

def takes_not_str(x: Not[str]) -> None:
    pass

takes_not_str(1)  # accepted
takes_not_str("x")  # rejected

def takes_int_but_not_bool(x: Intersection[int, Not[bool]]) -> None:
    pass
```

### AsynqCallable

The `@asynq()` callable in the [asynq](https://www.github.com/quora/asynq) framework produces a special callable that can either be called directly (producing a synchronous call) or through the special `.asynq()` attribute (producing an asynchronous call). For decorated functions and methods returning `T`, pycroscope also checks `.asyncio()` against the same parameters and infers `Coroutine[Any, Any, T]`. Awaiting the call produces `T`.

The `AsynqCallable` special form is similar to `Callable`, but describes a callable with an extra `.asynq()` attribute.

The `impure_async_call` check flags synchronous calls to these functions inside
`async def` and `@asynq()` functions. Use `await fn.asyncio(...)` in the former
and `yield fn.asynq(...)` in the latter. If only some possible callees are
`asynq` functions, pycroscope warns without suggesting an automatic edit.

For example, this construct can be used to implement the `asynq.tools.amap` helper function:

```python
from asynq import asynq
from pycroscope.extensions import AsynqCallable
from typing import TypeVar, List, Iterable

T = TypeVar("T")
U = TypeVar("U")

@asynq()
def amap(function: AsynqCallable[[T], U], sequence: Iterable[T]) -> List[U]:
    return (yield [function.asynq(elt) for elt in sequence])
```

Because of limitations in the runtime typing library, some generic aliases involving AsynqCallable will not work at runtime. For example, given a generic alias `L = List[AsynqCallable[[T], int]]`, `L[str]` will throw an error. Quoting the type annotation works around this.

### ParameterTypeGuard

[PEP 647](https://www.python.org/dev/peps/pep-0647/) added support for type guards, a mechanism to narrow the type of a variable. However, it only supports narrowing the first argument to a function.

Pycroscope supports an extended version that combines with [PEP 593](https://www.python.org/dev/peps/pep-0593/)'s `Annotated` type to support guards on any function parameter.

For example, the below function narrows the type of two of its parameters:

```python
from typing import Iterable, Annotated
from pycroscope.extensions import ParameterTypeGuard
from pycroscope.value import KnownValue, Value


def _can_perform_call(
    args: Iterable[Value], keywords: Iterable[Value]
) -> Annotated[
    bool,
    ParameterTypeGuard["args", Iterable[KnownValue]],
    ParameterTypeGuard["keywords", Iterable[KnownValue]],
]:
    return all(isinstance(arg, KnownValue) for arg in args) and all(
        isinstance(kwarg, KnownValue) for kwarg in keywords
    )
```

### ExternalType

`ExternalType` is a way to refer to a type that is not imported at runtime.
The type must be fully qualified.

```python
from pycroscope.extensions import ExternalType

def function(arg: ExternalType["other_module.Type"]) -> None:
    pass
```

To resolve the type, pycroscope will import `other_module`, but the module
using `ExternalType` does not have to import `other_module`.

`typing.TYPE_CHECKING` can be used in a similar fashion, but `ExternalType`
can be more convenient when programmatically generating types. Our motivating
use case is our database schema definition file: we would like to map each
column to the enum it corresponds to, but those enums are defined in code
that should not be imported by the schema definition.

### CustomCheck

`CustomCheck` is a mechanism that allows users to define additional checks
that are not natively supported by the type system. To use it, create a
new subclass of `CustomCheck` that overrides the `can_assign` method. Such
objects can then be placed in `Annotated` annotations.

For example, the following creates a custom check that allows only literal
values:

```python
from pycroscope.extensions import CustomCheck
from pycroscope.value import Value, CanAssign, CanAssignContext, CanAssignError, KnownValue, flatten_values

class LiteralOnly(CustomCheck):
    def can_assign(self, value: Value, ctx: CanAssignContext) -> CanAssign:
        for subval in flatten_values(value):
            if not isinstance(subval, KnownValue):
                return CanAssignError("Value must be a literal")
        return {}
```

It is used as follows:

```python
def func(arg: Annotated[str, LiteralOnly()]) -> None:
    ...

func("x")  # ok
func(str(some_call()))  # error
```

Custom checks can also be generic. For example, the following custom check
implements basic support for integers with a limited range:

```python
from dataclasses import dataclass
from pycroscope.extensions import CustomCheck
from pycroscope.value import (
    AnyValue,
    flatten_values,
    CanAssign,
    CanAssignError,
    CanAssignContext,
    KnownValue,
    TypeVarMap,
    TypeVarValue,
    Value,
)
from typing_extensions import Annotated, TypeGuard
from typing import Iterable, TypeVar, Union

# Annotated[] annotations must be hashable
@dataclass(frozen=True)
class GreaterThan(CustomCheck):
    # The value can be either an integer or a TypeVar. In the latter case,
    # the check hasn't been specified yet, and we let everything through.
    value: Union[int, TypeVar]

    def can_assign(self, value: Value, ctx: CanAssignContext) -> CanAssign:
        if isinstance(self.value, TypeVar):
            return {}
        # flatten_values() unwraps unions, but we don't want to unwrap
        # Annotated, so we can accept other Annotated objects.
        for subval in flatten_values(value, unwrap_annotated=False):
            if isinstance(subval, AnnotatedValue):
                # If the inner value isn't valid, error immediately (for example,
                # if it's an int that's too small).
                can_assign = self._can_assign_inner(subval.value)
                if not isinstance(can_assign, CanAssignError):
                    return can_assign
                gts = list(subval.get_custom_check_of_type(GreaterThan))
                if not gts:
                    # We reject values that are just ints with no GreaterThan
                    # annotation.
                    return CanAssignError(f"Size of {value} is not known")
                # If a value winds up with multiple GreaterThan annotations,
                # we allow it if at least one is bigger than or equal to our value.
                if not any(
                    check.value >= self.value
                    for check in gts
                    if isinstance(check.value, int)
                ):
                    return CanAssignError(f"{subval} is too small")
            else:
                can_assign = self._can_assign_inner(subval)
                if isinstance(can_assign, CanAssignError):
                    return can_assign
        return {}

    def _can_assign_inner(self, value: Value) -> CanAssign:
        if isinstance(value, KnownValue):
            if not isinstance(value.val, int):
                return CanAssignError(f"Value {value.val!r} is not an int")
            if value.val <= self.value:
                return CanAssignError(
                    f"Value {value.val!r} is not greater than {self.value}"
                )
        elif isinstance(value, AnyValue):
            # We let Any through.
            return {}
        else:
            # Should be mostly TypedValue.
            return CanAssignError(f"Size of {value} is not known")

    def walk_values(self) -> Iterable[Value]:
        if isinstance(self.value, TypeVar):
            yield TypeVarValue(self.value)

    def substitute_typevars(self, typevars: TypeVarMap) -> "GreaterThan":
        if isinstance(self.value, TypeVar) and self.value in typevars:
            value = typevars[self.value]
            if isinstance(value, KnownValue) and isinstance(value.val, int):
                return GreaterThan(value.val)
        return self

def more_than_two(x: Annotated[int, GreaterThan(2)]) -> None:
    pass

IntT = TypeVar("IntT", bound=int)

def is_greater_than(
    x: int, limit: IntT
) -> TypeGuard[Annotated[int, GreaterThan(IntT)]]:
    return x > limit

def caller(x: int) -> None:
    more_than_two(x)  # E: incompatible_argument
    if is_greater_than(x, 2):
        more_than_two(x)  # ok
    more_than_two(3)  # ok
    more_than_two(2)  # E: incompatible_argument
```

This is not a full, usable implementation of ranged integers; for that we would
also need to add support for this check to operators like `int.__add__`.

Two custom checks are exposed by `pycroscope.extensions`:

- `pycroscope.extensions.LiteralOnly`, which allows only literal values (as discussed above)
- `pycroscope.extensions.NoAny`, which disallows passing untyped values

## Limitations

Although pycroscope aims to support the full Python type system, support for some features is still missing or incomplete, including many more advanced aspects of generics.

More generally, Python is sufficiently dynamic that almost any check like the ones run by pycroscope will inevitably have false positives: cases where the script sees an error, but the code in fact runs fine. Attributes may be added at runtime in hard-to-detect ways, variables may be created by direct manipulation of the `globals()` dictionary, and the `unittest.mock` module can change anything into anything. Although pycroscope has a number of configuration mechanisms to deal with these false positives, it is usually better to write code in a way that doesn't require use of these knobs: code that's easier for the script to understand is probably also easier for humans to understand.

Just as the tool inevitably has false positives, it equally inevitably cannot find all code that will throw a runtime error. It is generally impossible to statically determine what a program does or whether it runs successfully without actually running the program. Pycroscope doesn't check program logic and it cannot always determine exactly what value a variable will have. It is no substitute for unit tests.
