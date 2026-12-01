"""提示词纯函数测试：无需启动 Agent 即可断言。"""

from __future__ import annotations

from pathlib import Path

from fiagent.config import Settings
from fiagent.prompts.system import build_system_prompt


def test_prompt_is_pure_and_deterministic() -> None:
    settings = Settings(_env_file=None)
    assert build_system_prompt(settings) == build_system_prompt(settings)


def test_prompt_contains_tool_selection_mapping() -> None:
    prompt = build_system_prompt(Settings(_env_file=None))
    assert "查看文件或目录内容 → file_view" in prompt
    assert "按内容关键字或文件名搜索 → text_search" in prompt


def test_prompt_omits_shell_bypass_warning_without_shell() -> None:
    prompt = build_system_prompt(Settings(_env_file=None, tool_enable_shell=False))
    assert "禁止用 shell 的" not in prompt


def test_prompt_contains_shell_bypass_warning_with_shell() -> None:
    prompt = build_system_prompt(Settings(_env_file=None, tool_enable_shell=True))
    assert "禁止用 shell 的" in prompt


def test_prompt_rules_adapt_to_shell_switch() -> None:
    without_shell = build_system_prompt(Settings(_env_file=None, tool_enable_shell=False))
    assert "shell 未启用" in without_shell

    with_shell = build_system_prompt(Settings(_env_file=None, tool_enable_shell=True))
    assert "shell 使用边界" in with_shell


def test_prompt_reflects_runtime_context() -> None:
    prompt = build_system_prompt(Settings(_env_file=None), {"thread_id": "t-42"})
    assert "t-42" in prompt


def test_prompt_hides_physical_workspace_path(tmp_path: Path) -> None:
    """环境段的工作目录固定为 '.'：物理路径会诱导模型把服务器目录结构抄进回答。"""
    prompt = build_system_prompt(Settings(_env_file=None, workspace_root=tmp_path))
    assert "工作目录：." in prompt
    assert str(tmp_path) not in prompt


def test_prompt_forbids_absolute_paths_in_answers() -> None:
    prompt = build_system_prompt(Settings(_env_file=None))
    assert "不要输出服务器绝对路径" in prompt


def test_prompt_requires_asking_when_parameters_missing() -> None:
    """参数不全时先问用户，不猜默认值。"""
    prompt = build_system_prompt(Settings(_env_file=None))
    assert "ask_user 使用边界" in prompt
    assert "一次把本次任务需要的信息问全" in prompt


def test_prompt_lists_enabled_tools() -> None:
    prompt = build_system_prompt(Settings(_env_file=None, tool_enable_shell=False))
    assert "file_view" in prompt
    assert "shell" not in prompt.split("可用工具：")[1]


def test_prompt_contains_edit_workflow() -> None:
    prompt = build_system_prompt(Settings(_env_file=None))
    assert "确认 diff 正确后" in prompt
    assert "confirm=true" in prompt


def test_prompt_contains_write_bypass_counter_example() -> None:
    prompt = build_system_prompt(Settings(_env_file=None, tool_enable_shell=True))
    assert "反例（禁止）" in prompt
    assert "不要用 bash 写文件" in prompt
    assert "sed -i" in prompt


def test_prompt_hides_disabled_file_tools() -> None:
    """文件读写工具关闭后，提示词不得再声称具备这些能力，也不得引用工具名。"""
    prompt = build_system_prompt(
        Settings(
            _env_file=None,
            tool_enable_file_view=False,
            tool_enable_text_search=False,
            tool_enable_file_edit=False,
            tool_enable_shell=False,
            tool_enable_skill_read=False,
        )
    )
    assert "文件读写" not in prompt
    assert "查看文件" not in prompt
    assert "修改文件" not in prompt
    assert "file_view" not in prompt
    assert "text_search" not in prompt
    assert "file_edit" not in prompt
    assert "当前没有文件读取工具" in prompt


def test_prompt_capabilities_follow_enabled_tools() -> None:
    view_only = build_system_prompt(
        Settings(
            _env_file=None,
            tool_enable_file_view=True,
            tool_enable_text_search=False,
            tool_enable_file_edit=False,
            tool_enable_shell=False,
            tool_enable_ask_user=False,
            tool_enable_skill_read=False,
        )
    )
    assert "你的能力来自查看文件。" in view_only
    assert "内容检索" not in view_only
    assert "修改文件" not in view_only


def test_prompt_declares_shell_scope() -> None:
    prompt = build_system_prompt(Settings(_env_file=None, tool_enable_shell=True))
    assert "shell 使用边界（最后手段）" in prompt
    assert "适用：运行测试" in prompt
    assert "禁止：代替查看" in prompt


def test_prompt_prefers_runtime_context_tools() -> None:
    prompt = build_system_prompt(Settings(_env_file=None), {"tools": ["file_view", "text_search"]})
    assert "可用工具：file_view, text_search" in prompt
