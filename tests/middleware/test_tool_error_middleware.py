"""工具错误包装器：可预期的工具异常转成模型可见的消息，其余继续抛出。"""

from __future__ import annotations

import pytest
from langchain_core.tools import ToolException
from langgraph.prebuilt.tool_node import ToolCallRequest

from fiagent.orchestration.tool_wrappers import make_tool_error_wrapper


def _request(name: str = "shell") -> ToolCallRequest:
    return ToolCallRequest(
        tool_call={"name": name, "args": {}, "id": "c1", "type": "tool_call"},
        tool=None,
        state={},
        runtime=None,
    )


def _raise(exc: Exception):
    def handler(request: ToolCallRequest):
        raise exc

    return handler


def test_tool_exception_is_surfaced() -> None:
    wrapper = make_tool_error_wrapper()
    message = wrapper(_request(), _raise(ToolException("命令不存在")))
    assert "命令不存在" in message.content
    assert "shell" in message.content
    assert message.status == "error"


def test_file_not_found_is_surfaced() -> None:
    wrapper = make_tool_error_wrapper()
    message = wrapper(_request("file_view"), _raise(FileNotFoundError("nope")))
    assert "不存在" in message.content


def test_permission_error_is_surfaced() -> None:
    wrapper = make_tool_error_wrapper()
    message = wrapper(_request("file_view"), _raise(PermissionError("denied")))
    assert "权限" in message.content


def test_unknown_exception_propagates() -> None:
    wrapper = make_tool_error_wrapper()
    with pytest.raises(RuntimeError):
        wrapper(_request(), _raise(RuntimeError("内部细节")))


def test_success_passes_through() -> None:
    from langchain_core.messages import ToolMessage

    wrapper = make_tool_error_wrapper()

    def handler(request: ToolCallRequest) -> ToolMessage:
        return ToolMessage(content="ok", tool_call_id="c1")

    assert wrapper(_request(), handler).content == "ok"
