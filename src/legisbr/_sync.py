"""Private stdlib-only sync bridge (lazy event-loop thread + bounded DocumentStream)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
import weakref
from collections import deque
from collections.abc import AsyncIterator, Callable, Coroutine, Iterator
from contextlib import AbstractAsyncContextManager
from typing import TYPE_CHECKING, Any, Generic, Self, TypeVar

if TYPE_CHECKING:
    from legisbr.core.document import Document

_T = TypeVar("_T")


def _cancel_all_tasks(loop: asyncio.AbstractEventLoop) -> None:
    to_cancel = asyncio.all_tasks(loop)
    if not to_cancel:
        return
    for task in to_cancel:
        task.cancel()
    loop.run_until_complete(asyncio.gather(*to_cancel, return_exceptions=True))


class _LoopThread:
    """Lazy daemon thread running a private ``asyncio`` event loop.

    Never creates a thread or loop at import or construction time; starts on the first
    ``submit()`` / ``start_future()`` call. Safe from both plain sync threads and threads
    that already have an active event loop (e.g. Jupyter / IPython / FastAPI).
    """

    def __init__(self, *, name: str = "legisbr-sync") -> None:
        self._name = name
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._closed = False

    @property
    def is_running(self) -> bool:
        return self._loop is not None and not self._closed

    def is_on_loop_thread(self) -> bool:
        thread = self._thread
        return thread is not None and threading.current_thread() is thread

    def _ensure_started_locked(self) -> asyncio.AbstractEventLoop:
        if self._closed:
            raise RuntimeError("Client is closed")
        if self._loop is not None:
            return self._loop

        ready = threading.Event()
        holder: list[asyncio.AbstractEventLoop] = []
        startup_error: list[BaseException] = []

        def _run() -> None:
            try:
                ev_loop = asyncio.new_event_loop()
                asyncio.set_event_loop(ev_loop)
                holder.append(ev_loop)
            except BaseException as exc:
                startup_error.append(exc)
                return
            finally:
                ready.set()
            try:
                ev_loop.run_forever()
            finally:
                try:
                    _cancel_all_tasks(ev_loop)
                    ev_loop.run_until_complete(ev_loop.shutdown_asyncgens())
                    ev_loop.run_until_complete(ev_loop.shutdown_default_executor())
                finally:
                    asyncio.set_event_loop(None)
                    ev_loop.close()

        thread = threading.Thread(target=_run, name=self._name, daemon=True)
        thread.start()
        ready.wait()
        if startup_error:
            thread.join(timeout=1.0)
            raise startup_error[0]
        self._loop = holder[0]
        self._thread = thread
        return self._loop

    def start_future(
        self, coro: Coroutine[Any, Any, _T]
    ) -> concurrent.futures.Future[_T]:
        """Schedule *coro* on the private loop and return its concurrent Future."""
        try:
            with self._lock:
                loop = self._ensure_started_locked()
                return asyncio.run_coroutine_threadsafe(coro, loop)
        except BaseException:
            coro.close()
            raise

    def submit(self, coro: Coroutine[Any, Any, _T]) -> _T:
        """Run *coro* on the private loop and return its result synchronously."""
        if self.is_on_loop_thread():
            coro.close()
            raise RuntimeError(
                "Cannot block synchronously on Client's internal event loop thread"
            )
        future = self.start_future(coro)
        try:
            return future.result()
        except KeyboardInterrupt:
            future.cancel()
            try:
                future.result(timeout=1.0)
            except (concurrent.futures.CancelledError, TimeoutError, Exception):
                pass
            raise

    def close(self, timeout: float = 5.0) -> None:
        """Stop the private loop, cancel remaining tasks, and join the thread."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            loop = self._loop
            thread = self._thread
            self._loop = None

        if loop is not None:
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
            if not thread.is_alive():
                with self._lock:
                    if self._thread is thread:
                        self._thread = None


class _StreamDone:
    __slots__ = ()


_STREAM_DONE = _StreamDone()


class _StreamError:
    __slots__ = ("exc",)

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc


class _StreamState(Generic[_T]):
    """Finalizer-safe shared state for bridging an async stream to a sync iterator."""

    def __init__(
        self,
        *,
        maxsize: int,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        self.maxsize = max(1, int(maxsize))
        self.cond = threading.Condition()
        self.buf: deque[Any] = deque()
        self.closed = False
        self._terminated = False
        self.producer_waiting = False
        self.loop: asyncio.AbstractEventLoop | None = None
        self.space_event: asyncio.Event | None = None
        self.future: concurrent.futures.Future[None] | None = None
        self._loop_thread: _LoopThread | None = None
        self._on_close = on_close

    def _on_future_done(self, fut: concurrent.futures.Future[None]) -> None:
        with self.cond:
            if self._terminated or self.closed:
                return
            self._terminated = True
            if fut.cancelled():
                self.buf.append(_STREAM_DONE)
            else:
                exc = fut.exception()
                if exc is not None:
                    self.buf.append(_StreamError(exc))
                else:
                    self.buf.append(_STREAM_DONE)
            self.cond.notify_all()

    def start(
        self,
        loop_thread: _LoopThread,
        async_cm_factory: Callable[[], AbstractAsyncContextManager[AsyncIterator[_T]]],
        *,
        before_enter: Callable[[], Coroutine[Any, Any, None]] | None = None,
    ) -> None:
        self._loop_thread = loop_thread

        async def _produce() -> None:
            ev_loop = asyncio.get_running_loop()
            space_event = asyncio.Event()
            space_event.set()
            with self.cond:
                if self.closed:
                    return
                self.loop = ev_loop
                self.space_event = space_event

            try:
                if before_enter is not None:
                    await before_enter()
                async with async_cm_factory() as items:
                    async for item in items:
                        while True:
                            with self.cond:
                                if self.closed:
                                    return
                                if len(self.buf) < self.maxsize:
                                    self.buf.append(item)
                                    self.cond.notify()
                                    break
                                space_event.clear()
                                self.producer_waiting = True
                            await space_event.wait()
                with self.cond:
                    if not self.closed:
                        self._terminated = True
                        self.buf.append(_STREAM_DONE)
                        self.cond.notify_all()
            except asyncio.CancelledError:
                with self.cond:
                    if not self.closed:
                        self._terminated = True
                        self.buf.append(_STREAM_DONE)
                        self.cond.notify_all()
                raise
            except BaseException as exc:
                with self.cond:
                    if not self.closed:
                        self._terminated = True
                        self.buf.append(_StreamError(exc))
                        self.cond.notify_all()

        fut = loop_thread.start_future(_produce())
        self.future = fut
        fut.add_done_callback(self._on_future_done)

    def close(self, error: BaseException | None = None) -> None:
        with self.cond:
            if self.closed:
                return
            self.closed = True
            self.producer_waiting = False
            self.buf.clear()
            if error is not None:
                self.buf.append(_StreamError(error))
            self.cond.notify_all()
            ev_loop = self.loop
            space_event = self.space_event

        on_loop_thread = (
            self._loop_thread is not None and self._loop_thread.is_on_loop_thread()
        )
        if ev_loop is None and self._loop_thread is not None:
            ev_loop = self._loop_thread._loop

        try:
            if ev_loop is not None and space_event is not None:
                try:
                    if on_loop_thread:
                        space_event.set()
                    else:
                        ev_loop.call_soon_threadsafe(space_event.set)
                except RuntimeError:
                    pass

            future = self.future
            if future is not None:
                if not future.done():
                    future.cancel()
                if not on_loop_thread:
                    try:
                        future.result(timeout=5.0)
                    except (concurrent.futures.CancelledError, TimeoutError, Exception):
                        pass
        finally:
            on_close = self._on_close
            if on_close is not None:
                self._on_close = None
                if on_loop_thread and ev_loop is not None:
                    try:
                        ev_loop.call_soon(on_close)
                    except RuntimeError:
                        pass
                else:
                    on_close()


class _BridgeStream(Iterator[_T]):
    """Bounded synchronous iterator over an async context-managed async iterator."""

    def __init__(
        self,
        loop_thread: _LoopThread,
        async_cm_factory: Callable[[], AbstractAsyncContextManager[AsyncIterator[_T]]],
        *,
        maxsize: int = 16,
        before_enter: Callable[[], Coroutine[Any, Any, None]] | None = None,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        self._state: _StreamState[_T] = _StreamState(maxsize=maxsize, on_close=on_close)
        self._exhausted = False
        self._finalizer = weakref.finalize(self, self._state.close)
        try:
            self._state.start(loop_thread, async_cm_factory, before_enter=before_enter)
        except BaseException:
            self.close()
            raise

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> _T:
        state = self._state
        if state._loop_thread is not None and state._loop_thread.is_on_loop_thread():
            raise RuntimeError(
                "Cannot block synchronously on Client's internal event loop thread"
            )
        if self._exhausted:
            raise StopIteration
        try:
            with state.cond:
                while not state.buf:
                    if state.closed:
                        self._exhausted = True
                        raise StopIteration
                    state.cond.wait()
                if state.closed and not isinstance(state.buf[0], _StreamError):
                    state.buf.clear()
                    self._exhausted = True
                    raise StopIteration
                item = state.buf.popleft()
                if state.producer_waiting:
                    state.producer_waiting = False
                    ev_loop = state.loop
                    space_event = state.space_event
                    if ev_loop is not None and space_event is not None:
                        try:
                            ev_loop.call_soon_threadsafe(space_event.set)
                        except RuntimeError:
                            pass
        except KeyboardInterrupt:
            self._exhausted = True
            self.close()
            raise

        if isinstance(item, _StreamDone):
            self._exhausted = True
            self.close()
            raise StopIteration
        if isinstance(item, _StreamError):
            self._exhausted = True
            self.close()
            raise item.exc
        return item

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _close_with_error(self, error: BaseException) -> None:
        self._finalizer.detach()
        self._state.close(error=error)

    def close(self) -> None:
        """Deterministically cancel the background producer and release resources."""
        self._exhausted = True
        self._finalizer()
        with self._state.cond:
            self._state.buf.clear()


class DocumentStream(_BridgeStream["Document"]):
    """Bounded synchronous stream of validated ``Document`` objects with clean teardown.

    Supports both direct iteration (``for doc in stream:``) and context-manager usage
    (``with client.scrape(...) as stream:``). Early ``break`` or ``close()`` cancels
    the background scraper cleanly and releases any owned temporary client.
    """

    if TYPE_CHECKING:

        def __next__(self) -> Document: ...
