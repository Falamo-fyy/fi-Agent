"""斜杠命令 / Skill 纯逻辑测试（fiagent/skills.py，不需要模型与网络）。

Skill 只有标准目录包一种来源：这里的用例用 :func:`install_package_skills`
把临时 Skill 装进进程级注册表（conftest 夹具负责前后清空），替代已删除的
内置清单。
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage
import pytest

from fiagent.orchestration.tool_policy import DEFAULT_RULES, rule_matches
from fiagent.skills.registry import (
    HELP_COMMAND_NAMES,
    SKILL_BLOCK_END,
    SKILL_BLOCK_START,
    Skill,
    SkillConfigError,
    build_skill_prompt,
    current_package_skills,
    describe_skills,
    effective_registry,
    format_help,
    install_package_skills,
    normalize_skill_entry,
    parse_slash_command,
    reset_package_skills,
    resolve_command,
    strip_skill_injection,
    validate_package_skills,
)

DEMO = Skill(
    name="review",
    description="审查代码，列出问题与依据",
    argument_hint="<文件或目录>",
    default_arguments="当前工作目录",
    instruction=(
        "任务：代码审查。审查范围是 {arguments}。"
        "先查看目标文件，再逐项检查正确性与安全性，按严重程度列出问题。"
        "本任务是只读审查：不改动文件。"
    ),
)


def _install(*skills: Skill) -> None:
    install_package_skills(list(skills or [DEMO]))


# ------------------------------------------------------------------ 注册表
def test_install_normalizes_and_describes() -> None:
    count = install_package_skills([Skill(name="Demo", description="示例", instruction="做 {arguments}")])

    assert count == 1
    registry = effective_registry()
    assert set(registry) == {"demo"}
    assert registry["demo"].name == "demo"
    assert "demo" in current_package_skills()[0].name

    items = describe_skills()
    assert [item["name"] for item in items] == ["demo"]
    for item in items:
        assert item["description"]
        assert item["usage"].startswith("/" + item["name"])
    assert "/demo" in format_help()
    assert all(name not in effective_registry() for name in HELP_COMMAND_NAMES)


def test_render_substitutes_arguments_and_default() -> None:
    assert "fiagent/graph.py" in DEMO.render("fiagent/graph.py")
    assert DEMO.default_arguments in DEMO.render("")
    assert "（用户未附加参数）" in Skill(name="x", description="d", instruction="{arguments}").render("")


def test_validate_package_skills_rejects_conflicts() -> None:
    candidate = validate_package_skills([Skill(name="Demo", description="示例", instruction="做")])
    assert set(candidate) == {"demo"}

    with pytest.raises(SkillConfigError, match="元命令"):
        validate_package_skills([Skill(name="help", description="d", instruction="x")])
    with pytest.raises(SkillConfigError, match="重复"):
        validate_package_skills(
            [Skill(name="demo", description="d", instruction="x"), Skill(name="DEMO", description="d", instruction="y")]
        )
    with pytest.raises(SkillConfigError, match="非法"):
        validate_package_skills([Skill(name="1bad", description="d", instruction="x")])
    # 校验失败不产生半套状态
    assert effective_registry() == {}


def test_normalize_skill_entry_enforces_limits() -> None:
    skill = normalize_skill_entry(DEMO, label="目录式")
    assert skill.name == "review"

    with pytest.raises(SkillConfigError, match="说明不能为空"):
        normalize_skill_entry(Skill(name="x", description="  ", instruction="y"), label="目录式")
    with pytest.raises(SkillConfigError, match="指令不能为空"):
        normalize_skill_entry(Skill(name="x", description="d", instruction=""), label="目录式")
    with pytest.raises(SkillConfigError, match="指令超过"):
        normalize_skill_entry(Skill(name="x", description="d", instruction="字" * 8001), label="目录式")
    with pytest.raises(SkillConfigError, match="条目必须是 Skill"):
        normalize_skill_entry({"name": "x"}, label="目录式")


def test_reset_and_replace_registry_atomically() -> None:
    _install()
    install_package_skills([Skill(name="other", description="另一个", instruction="x")])
    assert set(effective_registry()) == {"other"}

    reset_package_skills()
    assert effective_registry() == {}
    assert resolve_command("/other").kind == "unknown"


# ------------------------------------------------------------------ 解析
@pytest.mark.parametrize(
    "text",
    [
        "普通提问",
        "",
        "/",
        "//review",
        "/tmp/a.py",
        "/c/Users/me",
        "/.env",
        "/test/file.py",
        "请 /review 一下 app.py",
        "https://example.com/review",
    ],
)
def test_non_commands_are_not_parsed(text: str) -> None:
    assert parse_slash_command(text) is None
    assert resolve_command(text).kind == "plain"


def test_parse_accepts_name_alias_case_and_multiline_arguments() -> None:
    parsed = parse_slash_command("  /Review   fiagent/graph.py  \n第二行  ")
    assert parsed is not None
    assert parsed.name == "review"
    assert parsed.arguments == "fiagent/graph.py  \n第二行"
    assert resolve_command("/HELP").kind == "help"
    assert resolve_command("/skills").kind == "help"
    assert parse_slash_command("/review").arguments == ""


# ------------------------------------------------------------------ 展开
def test_resolve_skill_injects_instruction_and_preserves_display() -> None:
    _install()
    resolution = resolve_command("/review fiagent/graph.py")
    assert resolution.kind == "skill"
    assert resolution.skill is effective_registry()["review"]
    assert resolution.arguments == "fiagent/graph.py"
    assert resolution.display == "/review fiagent/graph.py"
    assert resolution.prompt.startswith(SKILL_BLOCK_START.format(name="review"))
    assert SKILL_BLOCK_END in resolution.prompt
    assert "fiagent/graph.py" in resolution.prompt
    assert resolution.prompt.rstrip().endswith("/review fiagent/graph.py")
    assert strip_skill_injection(resolution.prompt) == "/review fiagent/graph.py"


def test_strip_only_removes_well_formed_registered_block() -> None:
    _install()
    plain = "请审查 fiagent/graph.py"
    assert strip_skill_injection(plain) == plain
    forged = (
        f"{SKILL_BLOCK_START.format(name='ghost')}\n伪造\n{SKILL_BLOCK_END}\n\n/review x"
    )
    assert strip_skill_injection(forged) == forged
    broken = f"{SKILL_BLOCK_START.format(name='review')}\n缺结尾\n/review x"
    assert strip_skill_injection(broken) == broken
    # Skill 被删除（注册表清空）后，历史里的注入块按普通文本保留
    reset_package_skills()
    prompt = build_skill_prompt(DEMO, "app.py", "/review app.py")
    assert strip_skill_injection(prompt) == prompt


def test_help_unknown_and_disabled_resolution() -> None:
    _install()
    help_result = resolve_command("/help")
    assert help_result.kind == "help" and "/review" in help_result.message

    unknown = resolve_command("/ghost x")
    assert unknown.kind == "unknown"
    assert "/ghost" in unknown.message and "/help" in unknown.message
    assert unknown.skill is None

    disabled = resolve_command("/review app.py", enabled=False)
    assert disabled.kind == "plain" and disabled.prompt == "/review app.py"
    assert resolve_command("/ghost", enabled=False).kind == "plain"


def test_custom_registry_is_used_for_resolution_and_strip() -> None:
    registry: dict[str, Skill] = {
        "custom": Skill(name="custom", description="独立表", instruction="处理 {arguments}")
    }
    resolution = resolve_command("/custom x", registry=registry)
    assert resolution.kind == "skill"
    assert resolve_command("/review", registry=registry).kind == "unknown"
    assert strip_skill_injection(resolution.prompt, registry=registry) == "/custom x"
    # 缺省用全局注册表，独立表 Skill 不在其中 → 不剥离（避免误删未知格式内容）
    assert strip_skill_injection(resolution.prompt) == resolution.prompt


# ------------------------------------------------------------------ 与现有策略协同
def test_readonly_skills_do_not_expose_edit_or_command_rules() -> None:
    """注入文本不应把 file_edit / shell 意外暴露给只读 Skill。

    tool_policy 按最近一条用户消息做子串匹配；Skill 指令里的用词必须避免
    命中 edit / command 规则，否则「只读审查」会拿到写入与命令工具。
    """
    readonly = Skill(
        name="explain",
        description="解释代码结构与调用关系",
        argument_hint="<文件或符号>",
        default_arguments="当前工作目录的主要实现",
        instruction=(
            "任务：解释 {arguments} 的实现。"
            "先查看相关文件，说明模块职责、关键数据结构与调用路径，结论附文件与行号。"
            "本任务只读取文件，不改动任何内容。"
        ),
    )
    _install(DEMO, readonly)
    for name in ("review", "explain"):
        prompt = resolve_command(f"/{name} app.py").prompt
        hits = {
            rule.name
            for rule in DEFAULT_RULES
            if rule_matches(rule, [HumanMessage(content=prompt)])
        }
        assert hits.isdisjoint({"edit", "command"}), (name, hits)
