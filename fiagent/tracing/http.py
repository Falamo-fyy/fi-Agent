"""provider 原始 HTTP 抓取。

通过 httpx transport tee 请求/响应 body：

* 请求体在发送前读取并缓存（``request.read()`` 后 httpx 会把它换成 ByteStream，
  SDK 仍能正常发送）；
* 响应体用生成器包装，边交给 SDK 边累积，流结束时落库；
* 没有活动 trace sink 时零拷贝直接透传。

contextvars 栈把当前模型 run 关联到 HTTP 交换：回调在发起 HTTP 之前 push，
在 ``on_llm_end`` / ``on_llm_error`` pop，因此并发线程 / 异步任务互不干扰。
"""

from __future__ import annotations

import contextvars
import time
from collections.abc import Callable
from typing import Any, Protocol

import httpx

try:
    import httpx2
except Exception:  # pragma: no cover - 仅在 Anthropic SDK 存在时可用
    httpx2 = None


class HttpSink(Protocol):
    """接收 HTTP 交换的回调对象。"""

    def http_request_started(
        self,
        *,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes,
        started_at: float,
    ) -> None: ...

    def http_response_finished(
        self,
        *,
        status_code: int,
        headers: dict[str, str],
        body: bytes,
        duration_ms: int,
    ) -> None: ...


_sinks: contextvars.ContextVar[tuple[HttpSink, ...]] = contextvars.ContextVar(
    "fiagent_trace_http_sinks", default=()
)


def push_sink(sink: HttpSink) -> None:
    _sinks.set((*_sinks.get(), sink))


def pop_sink() -> None:
    stack = _sinks.get()
    if stack:
        _sinks.set(stack[:-1])


def current_sink() -> HttpSink | None:
    stack = _sinks.get()
    return stack[-1] if stack else None


def _finish(
    sink: HttpSink,
    *,
    response: Any,
    chunks: list[bytes],
    started: float,
) -> None:
    try:
        sink.http_response_finished(
            status_code=response.status_code,
            headers={str(k): str(v) for k, v in response.headers.items()},
            body=b"".join(chunks),
            duration_ms=int(round((time.monotonic() - started) * 1000)),
        )
    except Exception:
        return


def _capture_request(sink: HttpSink, request: Any, *, body: bytes, started: float) -> None:
    try:
        sink.http_request_started(
            method=request.method,
            url=str(request.url),
            headers={str(k): str(v) for k, v in request.headers.items()},
            body=body,
            started_at=time.time(),
        )
    except Exception:
        return


class _Accumulator:
    """同步 / 异步流共用的 body 累积与原流关闭逻辑。"""

    def __init__(self, original: Any, sink: HttpSink, response: Any, started: float) -> None:
        self.original = original
        self.sink = sink
        self.response = response
        self.started = started
        self.chunks: list[bytes] = []

    def feed(self, chunk: bytes) -> None:
        self.chunks.append(chunk)

    def finish(self) -> None:
        _finish(self.sink, response=self.response, chunks=self.chunks, started=self.started)

    def close(self) -> None:
        close = getattr(self.original, "close", None)
        if callable(close):
            close()

    async def aclose(self) -> None:
        close = getattr(self.original, "aclose", None)
        if callable(close):
            await close()


def _iter_sync(original: Any, acc: _Accumulator) -> Any:
    try:
        for chunk in original:
            acc.feed(chunk)
            yield chunk
    finally:
        acc.finish()


async def _aiter_async(original: Any, acc: _Accumulator) -> Any:
    try:
        async for chunk in original:
            acc.feed(chunk)
            yield chunk
    finally:
        acc.finish()


class _TracingSyncStream:
    def __init__(self, original: Any, sink: HttpSink, response: Any, started: float) -> None:
        self._acc = _Accumulator(original, sink, response, started)

    def __iter__(self) -> Any:
        return _iter_sync(self._acc.original, self._acc)

    def close(self) -> None:
        self._acc.close()


class _TraceSyncStream(_TracingSyncStream, httpx.SyncByteStream):
    """httpx 要求 transport 返回 SyncByteStream；这里包装原流并累积 body。"""


class _TracingAsyncStream:
    def __init__(self, original: Any, sink: HttpSink, response: Any, started: float) -> None:
        self._acc = _Accumulator(original, sink, response, started)

    def __aiter__(self) -> Any:
        return _aiter_async(self._acc.original, self._acc)

    async def aclose(self) -> None:
        await self._acc.aclose()


class _TraceAsyncStream(_TracingAsyncStream, httpx.AsyncByteStream):
    """httpx 异步字节流包装（保留给 SDK 异步客户端）。"""


if httpx2 is not None:

    class _TraceSyncStream2(_TracingSyncStream, httpx2.SyncByteStream):
        """httpx2 版本的流包装（Anthropic SDK 使用 httpx2）。"""

else:  # pragma: no cover - 未安装 httpx2 时仅保留占位类

    class _TraceSyncStream2(_TracingSyncStream):
        pass


def _read_request_body(request: Any) -> bytes:
    try:
        return bytes(request.read())
    except Exception:
        return b""


async def _aread_request_body(request: Any) -> bytes:
    try:
        return bytes(await request.aread())
    except Exception:
        return b""


class _SyncTeeTransport:
    """同步 transport 公共逻辑：包装实际 transport 并 tee 响应流。"""

    _stream_cls: Any = None
    _inner: Any

    def _handle(self, request: Any) -> Any:
        sink = current_sink()
        if sink is None:
            return self._inner.handle_request(request)
        started = time.monotonic()
        body = _read_request_body(request)
        _capture_request(sink, request, body=body, started=started)
        response = self._inner.handle_request(request)
        if response.stream is None:
            _finish(sink, response=response, chunks=[], started=started)
            return response
        response.stream = self._stream_cls(response.stream, sink, response, started)
        return response

    def close(self) -> None:
        self._inner.close()


class TraceTransport(_SyncTeeTransport, httpx.BaseTransport):
    """同步 transport：包装实际 transport 并 tee 响应流。"""

    _stream_cls = _TraceSyncStream

    def __init__(self, inner: httpx.BaseTransport | None = None) -> None:
        self._inner = inner or httpx.HTTPTransport()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        return self._handle(request)


if httpx2 is not None:

    class TraceTransport2(_SyncTeeTransport, httpx2.BaseTransport):
        """httpx2 同步 transport。"""

        _stream_cls = _TraceSyncStream2

        def __init__(self, inner: Any = None) -> None:
            self._inner = inner or httpx2.HTTPTransport()

        def handle_request(self, request: Any) -> Any:
            return self._handle(request)

else:  # pragma: no cover - 未安装 httpx2 时仅保留占位类

    class TraceTransport2:
        def __init__(self, inner: Any = None) -> None:
            raise RuntimeError("httpx2 未安装，无法创建 Anthropic trace transport")


class _AsyncTeeTransport:
    """异步 transport 公共逻辑（当前同步 Agent 不直接用，保留给 SDK 异步客户端）。"""

    _stream_cls: Any = None
    _inner: Any

    async def _handle_async(self, request: Any) -> Any:
        sink = current_sink()
        if sink is None:
            return await self._inner.handle_async_request(request)
        started = time.monotonic()
        body = await _aread_request_body(request)
        _capture_request(sink, request, body=body, started=started)
        response = await self._inner.handle_async_request(request)
        if response.stream is None:
            _finish(sink, response=response, chunks=[], started=started)
            return response
        response.stream = self._stream_cls(response.stream, sink, response, started)
        return response

    async def aclose(self) -> None:
        await self._inner.aclose()


class AsyncTraceTransport(_AsyncTeeTransport, httpx.AsyncBaseTransport):
    """异步 transport（当前同步 Agent 不直接用，保留给 SDK 异步客户端）。"""

    _stream_cls = _TraceAsyncStream

    def __init__(self, inner: httpx.AsyncBaseTransport | None = None) -> None:
        self._inner = inner or httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self._handle_async(request)


def build_http_client() -> httpx.Client:
    """构造带 TraceTransport 的同步客户端。"""
    return httpx.Client(transport=TraceTransport(), follow_redirects=True)


def build_async_http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=AsyncTraceTransport(), follow_redirects=True)


def build_httpx2_client(*, proxy: Any = None) -> Any:
    if httpx2 is None:
        raise RuntimeError("httpx2 未安装")
    kwargs: dict[str, Any] = {"transport": TraceTransport2(), "follow_redirects": True}
    if proxy:
        kwargs["proxy"] = proxy
    return httpx2.Client(**kwargs)


def install_anthropic_trace_client(model: Any) -> bool:
    """给 ChatAnthropic 预置抓取客户端。

    ``ChatAnthropic`` 当前没有公开的 ``http_client`` 字段，``_client`` 是
    ``cached_property``；直接写入实例 ``__dict__`` 可在首次访问前覆盖它。
    ``_client_params`` 是 ChatAnthropic 准备传给 anthropic.Client 的参数集合，
    整体透传才能保留 timeout / max_retries 等配置。
    """
    try:
        import anthropic
    except Exception:
        return False
    try:
        client_params = dict(model._client_params)
    except Exception:
        return False
    if "base_url" in client_params and not client_params["base_url"]:
        client_params.pop("base_url")
    proxy = getattr(model, "anthropic_proxy", None)
    try:
        client_params["http_client"] = build_httpx2_client(proxy=proxy)
        model.__dict__["_client"] = anthropic.Client(**client_params)
        return True
    except Exception:
        return False


_CLIENT_KWARG_BUILDERS: dict[str, Callable[[], dict[str, Any]]] = {
    "openai": lambda: {"http_client": build_http_client()},
}

_POST_INIT_INSTRUMENTS: dict[str, Callable[[Any], bool]] = {
    "anthropic": install_anthropic_trace_client,
}


def trace_client_kwargs(provider: str) -> dict[str, Any]:
    """返回构造模型前需要注入的 provider 专属 trace 客户端参数。"""
    builder = _CLIENT_KWARG_BUILDERS.get(provider)
    return builder() if builder is not None else {}


def instrument_model(model: Any, provider: str) -> None:
    """对初始化后的模型执行 provider 专属 trace 注入。"""
    hook = _POST_INIT_INSTRUMENTS.get(provider)
    if hook is not None:
        hook(model)
