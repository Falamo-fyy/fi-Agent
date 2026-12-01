"""安全护栏测试：无需模型即可断言拦截行为。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from langchain_core.messages import ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest

from fiagent.config import Settings
from fiagent.guardrails.command_policy import CommandPolicy
from fiagent.guardrails.safety import extract_command_paths
from fiagent.orchestration.tool_wrappers import make_safety_wrapper


def _request(name: str, args: dict[str, object]) -> ToolCallRequest:
    """构造一个工具调用请求。"""
    return ToolCallRequest(
        tool_call={"name": name, "args": args, "id": "call-1", "type": "tool_call"},
        tool=None,
        state={},
        runtime=None,
    )


def _handler(_request: ToolCallRequest) -> ToolMessage:
    """模拟工具执行成功。"""
    return ToolMessage(content="executed", tool_call_id="call-1")


def _wrap(settings: Settings, name: str, args: dict[str, object]) -> ToolMessage:
    return make_safety_wrapper(settings)(_request(name, args), _handler)


def test_dangerous_command_is_blocked() -> None:
    result = _wrap(Settings(_env_file=None), "shell", {"command": "rm -rf /"})
    assert result.status == "error"
    assert "safety" in result.content


def test_safe_command_is_executed() -> None:
    result = _wrap(Settings(_env_file=None), "shell", {"command": "pytest -q"})
    assert result.content == "executed"


def test_path_outside_workspace_is_blocked(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, workspace_root=tmp_path)
    outside = tmp_path.parent / "outside.txt"
    result = _wrap(settings, "file_view", {"path": str(outside)})
    assert result.status == "error"


def test_path_inside_workspace_is_allowed(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, workspace_root=tmp_path)
    inside = tmp_path / "inside.txt"
    result = _wrap(settings, "file_view", {"path": str(inside)})
    assert result.content == "executed"


# --------------------------------------------------- 禁止片段的匹配语义


@pytest.mark.parametrize(
    "path",
    [
        "fiagent/processes.py",
        "fiagent/orchestration/runtime.py",
        "src/binz/combine.py",
        "docs/dev/proc.md",
        "fiagent/dev/tools.py",
        "config/etc.conf",
    ],
)
def test_legitimate_workspace_paths_are_not_blocked(path: str, tmp_path: Path) -> None:
    """回归：禁止片段按"绝对前缀 / 路径段"匹配，不能退化成子串包含。

    真实事故：``fiagent/processes.py`` 含子串 ``/proc``、``src/binz`` 含 ``/bin``，
    子串匹配会把合法项目文件永久拦下。模型只能反复换写法重试，最终把一轮
    对话拖到超时——看起来像"模型卡住"，实际是护栏误伤。
    """
    settings = Settings(_env_file=None, workspace_root=tmp_path)
    result = _wrap(settings, "file_view", {"path": path})
    assert result.content == "executed", result.content


@pytest.mark.parametrize(
    ("path", "fragment", "expected"),
    [
        ("/proc/cpuinfo", "/proc", True),
        ("/etc/passwd", "/etc", True),
        ("/usr/bin/python", "/usr/bin", True),
        ("D:/proj/src/etc.conf", "/etc", False),
        ("D:/proj/src/binz/combine.py", "/bin", False),
        ("D:/proj/fiagent/processes.py", "/proc", False),
        ("C:/Windows/System32/a.dll", "C:/Windows", True),
        ("D:/proj/c/windows/a.txt", "C:/Windows", False),
        ("D:/proj/.ssh/id_rsa", ".ssh", True),
        ("D:/proj/.sshconfig", ".ssh", False),
    ],
)
def test_deny_fragment_matching_semantics(
    path: str, fragment: str, expected: bool
) -> None:
    from fiagent.guardrails.safety import matches_deny_fragment

    assert matches_deny_fragment(path, fragment) is expected


def test_custom_deny_fragment_blocks_sensitive_segment(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        workspace_root=tmp_path,
        safety_deny_path_fragments=[".ssh", "id_rsa"],
    )
    (tmp_path / ".ssh").mkdir()
    blocked = _wrap(settings, "file_view", {"path": str(tmp_path / ".ssh" / "id_rsa")})
    assert blocked.status == "error"
    assert "禁止片段" in blocked.content

    allowed = _wrap(settings, "file_view", {"path": str(tmp_path / "notes.md")})
    assert allowed.content == "executed"


def test_safety_wrapper_is_skipped_when_disabled() -> None:
    """开关关闭时编排层不挂该包装器（图里没有它），行为等同于直接执行。"""
    from fiagent.config import Settings as S

    settings = S(_env_file=None, middleware_enable_safety=False)
    # 关闭后即便命中越界路径，也不经过护栏包装器；这里直接断言配置字段的语义。
    assert settings.middleware_enable_safety is False


# ------------------------------------------------------------------ 命令内路径检查


def test_command_with_out_of_scope_absolute_path_is_blocked(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, workspace_root=tmp_path)
    result = _wrap(settings, "shell", {"command": 'type "C:\\Windows\\win.ini"'})
    assert result.status == "error"
    assert "越界路径" in result.content or "禁止路径" in result.content


def test_command_with_workspace_relative_path_is_allowed(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, workspace_root=tmp_path)
    result = _wrap(settings, "shell", {"command": "type build\\temp.txt"})
    assert result.content == "executed"


def test_url_in_command_is_not_treated_as_local_path(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, workspace_root=tmp_path)
    result = _wrap(settings, "shell", {"command": "curl https://example.com/download"})
    assert result.content == "executed"


def test_path_check_in_commands_can_be_disabled(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None, workspace_root=tmp_path, safety_check_paths_in_commands=False
    )
    result = _wrap(settings, "shell", {"command": 'type "C:\\Windows\\win.ini"'})
    assert result.content == "executed"


def test_extract_command_paths() -> None:
    paths = extract_command_paths("cp /etc/passwd C:\\temp\\x.txt")
    assert "/etc/passwd" in paths
    assert "C:\\temp\\x.txt" in paths


# ------------------------------------------------- 绕过回归


@pytest.mark.parametrize(
    "command",
    [
        "rmdir /s /q build",
        'rmdir "build"',
        'del "build\\artifact.txt"',
        "del /q build\\artifact.txt",
        "rm -rf build",
        "erase build\\artifact.txt",
        'powershell -Command "Remove-Item -Recurse build"',
        "python -c \"import shutil; shutil.rmtree('build')\"",
        "node -e \"require('fs').rmSync('build', {recursive:true})\"",
    ],
)
def test_deletion_commands_require_approval(command: str, tmp_path: Path) -> None:
    """删除类命令：不再直接拒绝，而是**需要人工授权**。

    真实事故：模型被拦住 ``rmdir /s /q build`` 后改用 ``rmdir build`` /
    ``del build\\artifact.txt`` 绕过了按开关匹配的 deny-list。
    现在这些写法全部命中"需授权"规则，不会被静默执行。
    """
    settings = Settings(_env_file=None, workspace_root=tmp_path)
    policy = CommandPolicy(settings)
    decision = policy.evaluate(command)
    assert decision.needs_approval, f"未被识别为需授权：{command}"

    # 安全护栏不再直接拒绝（放行给审批节点），但绝不会静默执行
    result = _wrap(settings, "shell", {"command": command})
    assert result.content == "executed"


def test_deletion_commands_are_blocked_when_approval_is_disabled(tmp_path: Path) -> None:
    """审批停用时，删除类命令退化为直接拒绝（宁可不做）。"""
    settings = Settings(_env_file=None, workspace_root=tmp_path, middleware_enable_approval=False)
    result = _wrap(settings, "shell", {"command": "rmdir /s /q build"})
    assert result.status == "error"
    assert "需要人工授权" in result.content


@pytest.mark.parametrize(
    "command",
    ["pytest -q", "git status", "echo hello", "npm run build", "uv run pytest tests/"],
)
def test_harmless_commands_are_allowed(command: str, tmp_path: Path) -> None:
    settings = Settings(_env_file=None, workspace_root=tmp_path)
    assert _wrap(settings, "shell", {"command": command}).content == "executed"


def test_absolute_deny_is_never_approvable(tmp_path: Path) -> None:
    """绝对禁止的命令不进入审批流程。"""
    settings = Settings(_env_file=None, workspace_root=tmp_path)
    policy = CommandPolicy(settings)
    for command in (
        "rm -rf /",
        "mkfs.ext4 /dev/sda",
        "dd if=/dev/zero of=/dev/sda",
        "shutdown -h now",
    ):
        assert policy.evaluate(command).action == "deny", f"未被绝对禁止：{command}"

    assert _wrap(settings, "shell", {"command": "rm -rf /"}).status == "error"


def test_allow_list_overrides_deny_list(tmp_path: Path) -> None:
    """白名单优先级高于 deny-list：用于精确放行个别命令。"""
    settings = Settings(
        _env_file=None,
        workspace_root=tmp_path,
        safety_allowed_command_patterns=[r"^git rm\b"],
    )
    assert _wrap(settings, "shell", {"command": "git rm old.txt"}).content == "executed"


def test_allow_list_does_not_open_other_commands(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        workspace_root=tmp_path,
        safety_allowed_command_patterns=[r"^git rm\b"],
    )
    assert _wrap(settings, "shell", {"command": "rm -rf /"}).status == "error"


def test_extract_skips_the_executable() -> None:
    command = f'"{sys.executable}" -m pytest test_demo.py'
    assert extract_command_paths(command) == []
    assert extract_command_paths(command, skip_executable=False) != []


def test_interpreter_outside_workspace_is_allowed(tmp_path: Path) -> None:
    """解释器在工作目录之外是常态，不应被边界检查拦下。"""
    settings = Settings(_env_file=None, workspace_root=tmp_path)
    command = f'"{sys.executable}" -m pytest -q'
    assert _wrap(settings, "shell", {"command": command}).content == "executed"
