# static analysis: ignore
import pytest

from .error_code import ErrorCode
from .test_name_check_visitor import TestNameCheckVisitorBase
from .test_node_visitor import assert_passes, only_before
from .tests import make_simple_sequence
from .value import (
    AnySource,
    AnyValue,
    KnownValue,
    SequenceValue,
    TypedValue,
    assert_is_value,
)

_IGNORE_ASYNCIO_COROUTINE_WARNING = pytest.mark.filterwarnings(
    'ignore:"@coroutine" decorator is deprecated since Python 3.8, use "async def" '
    "instead:DeprecationWarning"
)


class TestAsyncDef(TestNameCheckVisitorBase):
    @assert_passes()
    def test_missing_return(self):
        async def capybara() -> int:  # E: missing_return
            pass

        async def acouchy(cond: bool) -> int:  # E: missing_return
            if cond:
                return 4


class TestAsyncAwait(TestNameCheckVisitorBase):
    @assert_passes()
    def test_type_inference(self):
        from typing_extensions import Literal

        async def capybara(x):
            assert_is_value(x, AnyValue(AnySource.unannotated))
            return "hydrochoerus"

        async def kerodon(x):
            task = capybara(x)
            val = await task
            assert_type(val, Literal["hydrochoerus"])

    @assert_passes()
    def test_type_error(self):
        async def capybara():
            await None  # E: unsupported_operation

    @assert_passes()
    def test_exotic_awaitable(self):
        from typing import Awaitable, Iterable, TypeVar

        T = TypeVar("T")
        U = TypeVar("U")

        class Aww(Iterable[T], Awaitable[U]):
            pass

        async def capybara(aw: Aww[int, str]) -> None:
            assert_type(await aw, str)

    @assert_passes()
    def test_dunder_await_only(self):
        from typing import Generator

        class CustomAwaitable:
            def __await__(self) -> Generator[None, None, int]:
                if False:
                    yield None
                return 42

        async def capybara() -> int:
            x = await CustomAwaitable()
            assert_type(x, int)
            return x

    @assert_passes()
    def test_generic_awaitable(self):
        from typing import Awaitable

        async def capybara(task: Awaitable[int]) -> int:
            x = await task
            assert_type(x, int)
            return x

    @assert_passes()
    def test_async_comprehension(self):
        from typing_extensions import Self

        class ANext:
            def __aiter__(self) -> Self:
                return self

            async def __anext__(self) -> int:
                return 42

        class AIter:
            def __aiter__(self) -> ANext:
                return ANext()

        async def f():
            x = [y async for y in AIter()]
            assert_is_value(x, SequenceValue(list, [(True, TypedValue(int))]))

    @assert_passes()
    def test_bad_async_comprehension(self):
        async def f():
            return [x async for x in []]  # E: unsupported_operation


class TestMissingAwait(TestNameCheckVisitorBase):
    @only_before((3, 11))
    @_IGNORE_ASYNCIO_COROUTINE_WARNING
    @assert_passes()
    def test_asyncio_coroutine_internal(self):
        import asyncio

        @asyncio.coroutine
        def f():
            yield from asyncio.sleep(3)

        @asyncio.coroutine
        def g():
            f()  # E: missing_await

    @only_before((3, 11))
    @_IGNORE_ASYNCIO_COROUTINE_WARNING
    @assert_passes()
    def test_yield_from(self):
        import asyncio

        @asyncio.coroutine
        def f():
            yield from asyncio.sleep(3)

        @asyncio.coroutine
        def g():
            yield from f()

    @only_before((3, 11))
    @_IGNORE_ASYNCIO_COROUTINE_WARNING
    @assert_passes()
    def test_asyncio_coroutine_external(self):
        import asyncio

        @asyncio.coroutine
        def f():
            asyncio.sleep(3)  # E: missing_await

    @only_before((3, 11))
    @_IGNORE_ASYNCIO_COROUTINE_WARNING
    def test_add_yield_from(self):
        self.assert_is_changed(
            """
            import asyncio

            @asyncio.coroutine
            def f():
                asyncio.sleep(3)
            """,
            """
            import asyncio

            @asyncio.coroutine
            def f():
                yield from asyncio.sleep(3)
            """,
        )

    @only_before((3, 11))
    @_IGNORE_ASYNCIO_COROUTINE_WARNING
    @assert_passes()
    def test_has_yield_from_external(self):
        import asyncio

        @asyncio.coroutine
        def f():
            yield from asyncio.sleep(3)

    @assert_passes()
    def test_async_def_internal(self):
        async def f():
            return 42

        async def g():
            f()  # E: missing_await

    @assert_passes()
    def test_sync_def_internal_missing_await(self):
        async def f():
            return 42

        def g():
            f()  # E: missing_await

    @assert_passes()
    def test_async_def_internal_has_await(self):
        async def f():
            return 42

        async def g():
            await f()

    @assert_passes()
    def test_async_def_external(self):
        import asyncio

        async def f():
            asyncio.sleep(1)  # E: missing_await

    @pytest.mark.parametrize(
        "line",
        [
            "if flag: asyncio.sleep(1)",
            "print(flag); asyncio.sleep(1)",
            "asyncio.sleep(1); print(flag)",
            "asyncio.sleep(\n        1\n    ); print(flag)",
        ],
    )
    def test_no_await_rewrite_on_shared_line(self, line):
        code = f"import asyncio\nasync def f(flag):\n    {line}\n"
        self.assert_fails(ErrorCode.missing_await, code)
        self.assert_is_changed(code, code)

    def test_async_def_external_add_await(self):
        self.assert_is_changed(
            """
            import asyncio

            async def f():
                asyncio.sleep(1)
            """,
            """
            import asyncio

            async def f():
                await asyncio.sleep(1)
            """,
        )

    @assert_passes()
    def test_async_def_external_has_await(self):
        import asyncio

        async def f():
            await asyncio.sleep(1)


class TestArgSpec(TestNameCheckVisitorBase):
    @only_before((3, 11))
    @_IGNORE_ASYNCIO_COROUTINE_WARNING
    @assert_passes()
    def test_asyncio_coroutine(self):
        import asyncio

        from typing_extensions import Literal

        @asyncio.coroutine
        def f():
            yield from asyncio.sleep(3)
            return 42

        @asyncio.coroutine
        def g():
            assert_type((yield from f()), Literal[42])

    @assert_passes()
    def test_coroutine_from_typeshed(self):
        import asyncio

        from pycroscope.value import make_coro_type

        async def capybara():
            assert_is_value(asyncio.sleep(3), make_coro_type(KnownValue(None)))
            return 42

    @assert_passes()
    def test_async_def_from_typeshed(self):
        from asyncio.streams import StreamReader, StreamWriter, open_connection

        from pycroscope.value import make_coro_type

        async def capybara():
            # annotated as async def in typeshed
            assert_is_value(
                open_connection(),
                make_coro_type(
                    make_simple_sequence(
                        tuple, [TypedValue(StreamReader), TypedValue(StreamWriter)]
                    )
                ),
            )
            return 42

    @assert_passes()
    def test_async_def(self):
        from typing_extensions import Literal

        async def f():
            return 42

        async def g():
            assert_type(await f(), Literal[42])


class TestNoReturn(TestNameCheckVisitorBase):
    @assert_passes()
    def test(self):
        from typing import NoReturn

        async def noret() -> NoReturn:
            raise NotImplementedError

        async def capybara(cond) -> int:
            if cond:
                return 3
            else:
                await noret()

        async def pacarana(cond) -> int:  # E: missing_return
            if cond:
                return 3
            else:
                x = noret()
                print(x)

        async def hutia(cond) -> int:  # E: missing_return
            if cond:
                return 3


class TestAsyncGenerator(TestNameCheckVisitorBase):
    @assert_passes()
    def test_async_iterator(self):
        from typing import AsyncIterator

        from typing_extensions import assert_type

        async def gen() -> AsyncIterator[int]:
            yield 3
            yield "not an int"  # E: incompatible_yield

        async def capybara() -> None:
            assert_type(gen(), AsyncIterator[int])
            async for i in gen():
                assert_type(i, int)

    @assert_passes()
    def test_async_generator(self):
        from typing import AsyncGenerator

        from typing_extensions import assert_type

        async def gen() -> AsyncGenerator[int, None]:
            yield 3
            yield "not an int"  # E: incompatible_yield

        async def capybara() -> None:
            assert_type(gen(), AsyncGenerator[int, None])  # E: must_use
            async for i in gen():
                assert_type(i, int)

    @assert_passes()
    def test_async_for_not_async_iterable(self):
        async def capybara() -> None:
            async for i in [1, 2, 3]:  # E: unsupported_operation  # E: unused_variable
                pass

    @assert_passes()
    def test_async_comprehension_over_generator(self):
        from typing import AsyncIterator

        from typing_extensions import assert_type

        async def f() -> AsyncIterator[int]:
            yield 1
            yield 2

        async def capybara():
            x = f()
            assert_type(x, AsyncIterator[int])
            ints = [i async for i in x]
            assert_is_value(ints, SequenceValue(list, [(True, TypedValue(int))]))

    @assert_passes()
    def test_send_type(self):
        from typing import AsyncGenerator

        async def capybara() -> AsyncGenerator[int, str]:
            x = yield 1
            assert_type(x, str)
            yield x  # E: incompatible_yield
