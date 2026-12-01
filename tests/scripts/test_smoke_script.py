"""冒烟脚本自身的回归保障：以子进程方式跑 ``scripts/smoke_test.py --fake``。

这样脚本的断言逻辑、工具调用轨迹解析、工作区准备都会被 pytest 覆盖，
不会等到"真跑模型时"才发现脚本本身坏了。

**工具未启用视为跳过**：脚本按本进程实际装配到的工具集决定是否执行某个用例，
所以这些集成用例只断言"没有 FAIL，且每个用例都出现 PASS 或 SKIP"——本机 ``.env``
可能关掉了文件工具，此时 ``read/search/edit`` 理应被跳过。跳过判定本身另有单测
（不依赖 ``.env``，用构造的 ``Settings`` 直接验证）。
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from fiagent.config import Settings
from fiagent.tools import get_tools
from scripts import smoke_test

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "smoke_test.py"

#: 用例名 → PASS/SKIP/FAIL。只匹配行首的状态标记，避免命中详情里的同名文字。
_STATUS_RE = re.compile(r"^\[(PASS|SKIP|FAIL)\] (\w+):", re.MULTILINE)


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    # 子进程统一用 UTF-8 输出（Windows 默认 GBK 会把中文输出弄成乱码）。
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=ROOT,
        env=env,
    )


def _statuses(stdout: str) -> dict[str, str]:
    return {name: status for status, name in _STATUS_RE.findall(stdout)}


# ------------------------------------------------------------------ 集成用例
def test_smoke_script_passes_in_fake_mode() -> None:
    """每个用例要么通过要么被跳过；不出现 FAIL，退出码为 0。"""
    result = _run("--fake", "--enable-shell")
    output = result.stdout + result.stderr
    assert result.returncode == 0, output

    statuses = _statuses(result.stdout)
    assert set(statuses) == {"read", "search", "edit", "shell", "guard"}
    assert "FAIL" not in statuses.values(), result.stdout
    # shell 由 --enable-shell 强制启用，必须真的跑过（防止"全跳过也算通过"）
    assert statuses["shell"] == "PASS"
    assert statuses["guard"] == "PASS"
    assert "全部通过" in result.stdout


def test_smoke_script_can_select_single_task() -> None:
    result = _run("--fake", "--enable-shell", "--task", "read")
    assert result.returncode == 0, result.stdout + result.stderr
    statuses = _statuses(result.stdout)
    assert set(statuses) == {"read"}
    assert statuses["read"] in {"PASS", "SKIP"}


def test_smoke_script_reports_unknown_task() -> None:
    result = _run("--fake", "--task", "nope")
    assert result.returncode == 2
    assert "没有匹配的用例" in result.stdout


def test_skip_reason_names_the_config_key() -> None:
    """被跳过的用例必须给出可操作的配置项，而不是只说"工具未启用"。"""
    result = _run("--fake", "--task", "read")
    if _statuses(result.stdout).get("read") == "PASS":
        # 运行环境启用了 file_view，本用例的前提不成立；跳过判定由下面的单测覆盖
        return
    assert "TOOL_ENABLE_FILE_VIEW=true" in result.stdout


# ------------------------------------------------------------ 跳过判定（单测）
def _all_tools_enabled() -> Settings:
    """显式打开全部内置工具开关的配置（不读 ``.env``）。"""
    return Settings(
        _env_file=None,
        workspace_root=Path(tempfile.mkdtemp()),
        tool_enable_file_view=True,
        tool_enable_text_search=True,
        tool_enable_file_edit=True,
        tool_enable_shell=True,
    )


def test_every_case_runs_when_all_tools_enabled() -> None:
    """工具全开时不能有任何用例被跳过——否则"跳过"会掩盖真正的脚本问题。"""
    available = {tool.name for tool in get_tools(_all_tools_enabled())}
    for case in smoke_test.build_cases():
        assert smoke_test.unavailable_tools(case, available) == (), case.name


def test_unavailable_tool_is_reported_by_name() -> None:
    """缺哪个工具就报哪个，且只报缺的。"""
    available = {"file_view", "shell"}
    by_name = {case.name: case for case in smoke_test.build_cases()}

    assert smoke_test.unavailable_tools(by_name["read"], available) == ()
    assert smoke_test.unavailable_tools(by_name["search"], available) == ("text_search",)
    assert smoke_test.unavailable_tools(by_name["edit"], available) == ("file_edit",)
    assert smoke_test.unavailable_tools(by_name["shell"], available) == ()


def test_required_tools_come_from_fake_calls() -> None:
    """工具要求只有一个来源：假模型的调用清单。"""
    for case in smoke_test.build_cases():
        expected = {call["name"] for call in case.fake_calls}
        assert set(smoke_test.required_tools(case)) == expected


def test_tool_hint_uses_config_field_name() -> None:
    """提示文案里的环境变量由 ``config_key_of`` 反推，不手写字符串。"""
    assert smoke_test._tool_hint("file_view") == "file_view（TOOL_ENABLE_FILE_VIEW=true 启用）"
    assert "未登记启用开关" in smoke_test._tool_hint("some_runtime_tool")
