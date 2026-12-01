"""CLI 斜杠命令接入测试：/help、未知命令、Skill 注入、开关关闭。

Skill 只有标准目录包一种来源：用例先在临时目录写 ``SKILL.md``，再通过
:func:`fiagent.main.load_cli_skills` 按启动口径装载。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from fiagent.config import Settings
from fiagent.main import apply_overrides, build_parser, load_cli_skills, run_once, run_repl
from fiagent.orchestration.runtime import RuntimeContext
from fiagent.skills.registry import SKILL_BLOCK_START


class _RecordingAgent:
    """记录每次 invoke 收到的用户文本，返回一条普通的最终回答。"""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def invoke(
        self,
        messages: Any,
        *,
        config: Any = None,
        context: Any = None,
        durability: Any = None,
    ) -> dict[str, Any]:
        self.prompts.append(messages["messages"][0]["content"])
        return {"messages": [AIMessage(content="回答")]}


def _runtime(settings: Settings) -> tuple[RuntimeContext, dict[str, Any]]:
    context = RuntimeContext(settings=settings)
    return context, {"configurable": context.configurable()}


def _write_package(root: Path, name: str, instruction: str) -> None:
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: 审查或解释代码\nargument_hint: <文件或目录>\n"
        f"---\n\n{instruction}\n",
        encoding="utf-8",
    )


def _cli_settings(tmp_path: Path) -> Settings:
    """带两个目录包（review / explain）的 CLI 配置。"""
    root = tmp_path / "skills"
    _write_package(root, "review", "任务：审查 {arguments}。先查看目标文件，列出问题。")
    _write_package(root, "explain", "任务：解释 {arguments} 的实现。")
    return Settings(_env_file=None, skill_packages_root=str(root))


def test_no_skills_cli_override() -> None:
    args = build_parser().parse_args(["--no-skills", "/review", "app.py"])
    overridden = apply_overrides(Settings(_env_file=None), args)
    assert overridden.skill_enabled is False
    assert apply_overrides(Settings(_env_file=None), build_parser().parse_args([])).skill_enabled is True


def test_load_cli_skills_installs_packages(tmp_path: Path) -> None:
    """CLI 启动装载目录包；包目录为空时返回 0 且注册表为空。"""
    settings = _cli_settings(tmp_path)
    assert load_cli_skills(settings) == 2

    empty = Settings(_env_file=None, skill_packages_root=str(tmp_path / "missing"))
    assert load_cli_skills(empty) == 0


def test_run_once_help_and_unknown_do_not_call_agent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = _cli_settings(tmp_path)
    load_cli_skills(settings)
    context, config = _runtime(settings)
    agent = _RecordingAgent()

    assert run_once(agent, context, config, "/help", settings=settings) == 0
    captured = capsys.readouterr()
    assert "/review" in captured.out and agent.prompts == []

    assert run_once(agent, context, config, "/ghost", settings=settings) == 0
    captured = capsys.readouterr()
    assert "未知 Skill" in captured.err and agent.prompts == []


def test_run_once_injects_skill_prompt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = _cli_settings(tmp_path)
    load_cli_skills(settings)
    context, config = _runtime(settings)
    agent = _RecordingAgent()

    assert run_once(agent, context, config, "/review fiagent/graph.py", settings=settings) == 0
    assert len(agent.prompts) == 1
    assert agent.prompts[0].startswith(SKILL_BLOCK_START.format(name="review"))
    assert "fiagent/graph.py" in agent.prompts[0]
    assert "[skill] 已加载 /review" in capsys.readouterr().out


def test_run_once_plain_prompt_and_disabled_setting(tmp_path: Path) -> None:
    settings = _cli_settings(tmp_path)
    load_cli_skills(settings)
    context, config = _runtime(settings)

    plain = _RecordingAgent()
    run_once(plain, context, config, "看看 README.md", settings=settings)
    assert plain.prompts == ["看看 README.md"]

    disabled = _RecordingAgent()
    run_once(
        disabled,
        context,
        config,
        "/review app.py",
        settings=settings.model_copy(update={"skill_enabled": False}),
    )
    assert disabled.prompts == ["/review app.py"]


def test_repl_handles_commands_in_one_loop(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    settings = _cli_settings(tmp_path)
    load_cli_skills(settings)
    context, config = _runtime(settings)
    agent = _RecordingAgent()
    answers = iter(["/help", "/ghost", "/explain app.py", "exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))

    assert run_repl(agent, context, config, settings=settings) == 0
    output = capsys.readouterr()
    assert "/review" in output.out
    assert "未知 Skill" in output.err
    assert len(agent.prompts) == 1
    assert agent.prompts[0].startswith(SKILL_BLOCK_START.format(name="explain"))
