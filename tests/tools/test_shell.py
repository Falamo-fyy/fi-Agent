"""shell 业务逻辑测试（纯函数 + 工具包装）。"""

from __future__ import annotations

import sys
from pathlib import Path

from fiagent.config import Settings
from fiagent.tools.shell import format_shell_result, run_command, truncate_output
from tests.support import make_tool_runtime


def _python(code: str) -> str:
    """构造一条跨平台的 python 命令。"""
    return f'"{sys.executable}" -c "{code}"'


def _run(command: str, cwd: Path, **kwargs):
    params = {"cwd": cwd, "timeout": 30.0, "max_output_chars": 8000}
    params.update(kwargs)
    return run_command(command, **params)


# ------------------------------------------------------------------ 纯逻辑


def test_successful_command(tmp_path: Path) -> None:
    result = _run(_python("print('hello')"), tmp_path)
    assert result.ok
    assert result.exit_code == 0
    assert "hello" in result.stdout


def test_failing_command_reports_exit_code(tmp_path: Path) -> None:
    result = _run(_python("import sys; sys.exit(3)"), tmp_path)
    assert result.ok is False
    assert result.exit_code == 3


def test_stderr_is_captured(tmp_path: Path) -> None:
    result = _run(_python("import sys; sys.stderr.write('bad')"), tmp_path)
    assert "bad" in result.stderr
    assert "bad" in format_shell_result(result)


def test_command_runs_in_workspace_root(tmp_path: Path) -> None:
    result = _run(_python("import os; print(os.getcwd())"), tmp_path)
    assert str(tmp_path).lower() in result.stdout.lower()


def test_timeout_kills_command(tmp_path: Path) -> None:
    result = _run(_python("import time; time.sleep(5)"), tmp_path, timeout=0.5)
    assert result.timed_out is True
    assert result.ok is False
    assert result.exit_code == 124


def test_output_is_truncated(tmp_path: Path) -> None:
    result = _run(_python("print('x'*5000)"), tmp_path, max_output_chars=200)
    assert result.truncated is True
    assert len(result.stdout) <= 200
    assert "输出已截断" in result.stdout


def test_truncate_output_is_pure() -> None:
    text, truncated = truncate_output("abcdef" * 20, 50)
    assert truncated is True
    assert len(text) <= 50
    assert "输出已截断" in text

    text, truncated = truncate_output("ab", 10)
    assert truncated is False
    assert text == "ab"


def test_truncate_output_never_exceeds_limit() -> None:
    text, truncated = truncate_output("abcdef", 4)
    assert truncated is True
    assert len(text) <= 4


def test_format_reports_exit_code(tmp_path: Path) -> None:
    result = _run(_python("print('ok')"), tmp_path)
    text = format_shell_result(result)
    assert "[shell] exit=0" in text
    assert "ok" in text


def test_format_of_empty_output(tmp_path: Path) -> None:
    result = _run(_python("pass"), tmp_path)
    assert "（无输出）" in format_shell_result(result)


# ------------------------------------------------------------------ 工具包装


def test_tool_wrapper_executes(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, workspace_root=tmp_path)
    runtime = make_tool_runtime(settings)
    from fiagent.tools.shell import shell

    output = shell.invoke({"command": _python("print('via-tool')"), "runtime": runtime})
    assert "[shell] exit=0" in output
    assert "via-tool" in output


def test_tool_wrapper_reports_failure(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, workspace_root=tmp_path)
    runtime = make_tool_runtime(settings)
    from fiagent.tools.shell import shell

    output = shell.invoke({"command": _python("import sys; sys.exit(2)"), "runtime": runtime})
    assert "[shell] exit=2" in output
