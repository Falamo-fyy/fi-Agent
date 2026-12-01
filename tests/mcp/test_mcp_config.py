"""MCP 配置解析测试（纯单元，不启动子进程、不联网）。

覆盖的是"开发者写错配置时的行为"：配置错误必须在启动期暴露，
而不是变成"工具清单少了几项但没人报错"。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fiagent.mcp.config import MCPConfigError, load_server_specs


def _write(tmp_path: Path, document: object) -> Path:
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    return path


def test_stdio_is_inferred_from_command(tmp_path: Path) -> None:
    """不写 transport 时按 command 推断 stdio：方便直接粘贴常见配置片段。"""
    path = _write(
        tmp_path,
        {"servers": {"fs": {"command": "npx", "args": ["-y", "server-filesystem", "/srv"]}}},
    )

    specs = load_server_specs(path)

    assert len(specs) == 1
    spec = specs[0]
    assert spec.name == "fs"
    assert spec.transport == "stdio"
    assert spec.command == "npx"
    assert spec.args == ("-y", "server-filesystem", "/srv")
    # 默认要求审批：外部工具的语义未知，先拦下来由人判断
    assert spec.approval is True
    assert spec.env == {}


def test_http_is_inferred_from_url_and_env_placeholders_expand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """http 传输由 url 推断；``${VAR}`` 从环境变量取值，令牌不落配置文件。"""
    monkeypatch.setenv("MCP_TEST_TOKEN", "s3cret")
    path = _write(
        tmp_path,
        {
            "servers": {
                "metrics": {
                    "url": "https://mcp.internal/mcp",
                    "headers": {"Authorization": "Bearer ${MCP_TEST_TOKEN}"},
                    "approval": False,
                }
            }
        },
    )

    spec = load_server_specs(path)[0]

    assert spec.transport == "http"
    assert spec.url == "https://mcp.internal/mcp"
    assert spec.headers == {"Authorization": "Bearer s3cret"}
    assert spec.approval is False


def test_missing_placeholder_variable_fails_fast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """占位符指向未设置的变量时启动失败，而不是发出一个空令牌。"""
    monkeypatch.delenv("MCP_TEST_ABSENT", raising=False)
    path = _write(
        tmp_path,
        {"servers": {"m": {"url": "https://x.test/mcp", "headers": {"X": "${MCP_TEST_ABSENT}"}}}},
    )

    with pytest.raises(MCPConfigError, match="MCP_TEST_ABSENT"):
        load_server_specs(path)


def test_relative_cwd_is_resolved_against_config_file(tmp_path: Path) -> None:
    """``cwd`` 相对路径按配置文件目录解析，不受"从哪个目录启动服务"影响。"""
    path = _write(tmp_path, {"servers": {"s": {"command": "python", "cwd": "sandbox"}}})

    spec = load_server_specs(path)[0]

    assert spec.cwd == str((tmp_path / "sandbox").resolve())


def test_disabled_server_is_skipped(tmp_path: Path) -> None:
    """``enabled=false`` 的 server 不参与连接，但仍留在文件里便于临时关闭。"""
    path = _write(
        tmp_path,
        {
            "servers": {
                "on": {"command": "python"},
                "off": {"command": "python", "enabled": False},
            }
        },
    )

    names = [spec.name for spec in load_server_specs(path)]

    assert names == ["on"]


def test_approval_exclude_is_parsed_and_stripped(tmp_path: Path) -> None:
    """``approval_exclude`` 名单解析成裸工具名元组，条目自动去首尾空白。"""
    path = _write(
        tmp_path,
        {
            "servers": {
                "dbx": {
                    "command": "python",
                    "approval": True,
                    "approval_exclude": ["dbx_list_tables", " dbx_describe_table "],
                }
            }
        },
    )

    spec = load_server_specs(path)[0]

    assert spec.approval is True
    assert spec.approval_exclude == ("dbx_list_tables", "dbx_describe_table")


def test_approval_exclude_defaults_to_empty(tmp_path: Path) -> None:
    """未配置名单时为空元组：全部工具仍需审批，行为与改造前一致。"""
    path = _write(tmp_path, {"servers": {"s": {"command": "python"}}})

    spec = load_server_specs(path)[0]

    assert spec.approval_exclude == ()


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ({"servers": {"bad.name": {"command": "python"}}}, "server 名不合法"),
        ({"servers": {"s": {"transport": "websocket", "url": "https://x.test"}}}, "transport 不支持"),
        ({"servers": {"s": {"url": "ftp://x.test/mcp"}}}, "绝对地址"),
        ({"servers": {"s": {}}}, "缺少传输定义"),
        # 空 command 会被当成"没写 command"，因此落到传输推断的报错分支
        ({"servers": {"s": {"command": ""}}}, "缺少传输定义"),
        ({"servers": {"s": {"command": "python", "args": "-y"}}}, "args 必须是字符串数组"),
        ({"servers": {"s": {"command": "python", "approval": "yes"}}}, "approval 必须是布尔值"),
        ({"servers": {"s": {"command": "python", "timeout_seconds": 0}}}, "timeout_seconds 必须是正数"),
        (
            {"servers": {"s": {"command": "python", "approval_exclude": "dbx_list_tables"}}},
            "approval_exclude 必须是字符串数组",
        ),
        (
            {"servers": {"s": {"command": "python", "approval_exclude": ["ok", 1]}}},
            "approval_exclude 必须是字符串数组",
        ),
        (
            {"servers": {"s": {"command": "python", "approval_exclude": ["  "]}}},
            "approval_exclude 不能包含空条目",
        ),
        (
            {"servers": {"s": {"command": "python", "approval": False, "approval_exclude": ["t"]}}},
            "approval=false 时本来就全部免审批",
        ),
    ],
)
def test_invalid_documents_are_rejected(tmp_path: Path, document: object, message: str) -> None:
    """字段写错时给出可定位的错误，而不是等到运行时才出问题。"""
    path = _write(tmp_path, document)

    with pytest.raises(MCPConfigError, match=message):
        load_server_specs(path)


def test_bare_mapping_and_claude_style_key_are_accepted(tmp_path: Path) -> None:
    """兼容两种外层写法：裸映射与 ``mcpServers``（从别的工具复制配置时常见）。"""
    bare = _write(tmp_path, {"s": {"command": "python"}})
    assert [spec.name for spec in load_server_specs(bare)] == ["s"]

    claude_style = tmp_path / "claude.json"
    claude_style.write_text(json.dumps({"mcpServers": {"t": {"command": "python"}}}), encoding="utf-8")
    assert [spec.name for spec in load_server_specs(claude_style)] == ["t"]


def test_missing_file_and_invalid_json_are_rejected(tmp_path: Path) -> None:
    """文件不存在与语法错误都必须在启动期抛错。"""
    with pytest.raises(MCPConfigError, match="不存在"):
        load_server_specs(tmp_path / "absent.json")

    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(MCPConfigError, match="不是合法 JSON"):
        load_server_specs(broken)


def test_too_many_servers_is_rejected(tmp_path: Path) -> None:
    """server 数量上限：一个笔误不该同时拉起几十个子进程。"""
    document = {"servers": {f"s{index}": {"command": "python"} for index in range(33)}}
    path = _write(tmp_path, document)

    with pytest.raises(MCPConfigError, match="超过上限"):
        load_server_specs(path)
