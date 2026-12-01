"""工具注册表测试：开关生效、schema 正确。"""

from __future__ import annotations

from fiagent.config import Settings
from fiagent.tools import TOOL_REGISTRY, get_tools
from fiagent.tools.file_view import file_view
from fiagent.tools.text_search import text_search


def test_default_tool_set() -> None:
    names = [tool.name for tool in get_tools(Settings(_env_file=None))]
    assert names == ["file_view", "text_search", "file_edit", "skill_read", "ask_user"]


def test_disabling_a_tool_shortens_the_list() -> None:
    settings = Settings(_env_file=None, tool_enable_text_search=False)
    names = [tool.name for tool in get_tools(settings)]
    assert names == ["file_view", "file_edit", "skill_read", "ask_user"]
    assert "text_search" not in names


def test_enabling_shell_adds_the_tool() -> None:
    settings = Settings(_env_file=None, tool_enable_shell=True)
    names = [tool.name for tool in get_tools(settings)]
    assert "shell" in names


def test_registry_covers_all_tools() -> None:
    assert set(TOOL_REGISTRY) == {
        "file_view",
        "text_search",
        "file_edit",
        "shell",
        # 目录式 Skill 的参考资料读取：只读、限定 references/*.md，默认启用
        "skill_read",
        # 信息不足时向用户提问；不产生副作用，默认启用
        "ask_user",
    }


def test_docstring_is_parsed_into_schema() -> None:
    schema = file_view.tool_call_schema.model_json_schema()
    assert schema["description"]
    assert schema["properties"]["path"]["description"]
    assert schema["required"] == ["path"]


def test_injected_runtime_is_hidden_from_model() -> None:
    for tool in TOOL_REGISTRY.values():
        properties = tool.tool_call_schema.model_json_schema()["properties"]
        assert "runtime" not in properties


def test_search_tool_optional_args() -> None:
    schema = text_search.tool_call_schema.model_json_schema()
    assert schema["required"] == ["query"]
    assert set(schema["properties"]) == {"query", "path", "mode"}
