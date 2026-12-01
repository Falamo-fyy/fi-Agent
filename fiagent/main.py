"""入口层：CLI 解析 / REPL 循环，**不含业务逻辑**。

这里只做四件事：解析命令行 → 构造配置与运行时上下文 → 解析 ``/`` 斜杠命令 →
调用 Agent 并打印结果。斜杠命令的注册表与展开规则在 :mod:`fiagent.skills.registry`，
入口层只负责把展开后的文本交给 Agent、把帮助/错误文本打印出来。
所有策略（工具、提示词、安全）都在各自的层里，入口层不感知细节。
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.errors import GraphInterrupt
from langgraph.types import Command

from .orchestration.factory import build_agent, build_model
from .guardrails.approval import build_decisions, extract_action_requests, format_request
from .compaction.service import bind_compaction_service
from .compaction.store import LangGraphHistoryStore
from .config import Settings, configure_logging, get_settings, validate_settings
from .mcp import start_mcp_runtime
from .questions import build_answers_resume, extract_question_requests
from .orchestration.runtime import RuntimeContext, build_checkpointer
from .skills.packages import install_skills_from_root, resolve_packages_root
from .skills.registry import resolve_command

EXIT_WORDS = {"exit", "quit", ":q"}


def build_parser() -> argparse.ArgumentParser:
    """构造命令行解析器。"""
    parser = argparse.ArgumentParser(
        prog="fiagent",
        description="fiAgent：一个通过工具完成用户任务的通用 Agent（命令行 / REPL）",
    )
    parser.add_argument("prompt", nargs="*", help="一次性任务描述；留空则进入交互式 REPL")
    parser.add_argument("--model", dest="model", default=None, help="覆盖模型标识，如 openai:gpt-4o-mini")
    parser.add_argument("--thread-id", dest="thread_id", default=None, help="会话 ID（用于会话恢复）")
    parser.add_argument("--cwd", dest="workspace_root", default=None, help="工作目录（默认当前目录）")
    parser.add_argument("--enable-shell", action="store_true", help="启用 shell 工具（默认关闭）")
    parser.add_argument(
        "--checkpoint",
        choices=("none", "memory", "sqlite", "postgres"),
        default=None,
        help="会话检查点：none / memory / sqlite / postgres（默认取配置）",
    )
    parser.add_argument("--no-safety", action="store_true", help="停用安全护栏（仅调试用）")
    parser.add_argument(
        "--no-skills", action="store_true", help="停用 / 斜杠命令（以 / 开头的输入按普通提问处理）"
    )
    parser.add_argument(
        "--resume-approval",
        choices=("approve", "reject"),
        default=None,
        help=(
            "恢复该会话挂起的人工授权：approve / reject；"
            "使用该参数时忽略位置参数 prompt，需配合 --thread-id 指定会话"
        ),
    )
    return parser


def apply_overrides(settings: Settings, args: argparse.Namespace) -> Settings:
    """把命令行覆盖项合并进配置（返回新对象，不修改原对象）。"""
    updates: dict[str, Any] = {}
    if args.model:
        updates["model"] = args.model
    if args.thread_id:
        updates["session_thread_id"] = args.thread_id
    if args.workspace_root:
        updates["workspace_root"] = Path(args.workspace_root).expanduser().resolve()
    if args.enable_shell:
        updates["tool_enable_shell"] = True
    if args.checkpoint:
        updates["checkpointer_type"] = args.checkpoint
    if args.no_safety:
        updates["middleware_enable_safety"] = False
    if args.no_skills:
        updates["skill_enabled"] = False
    return settings.model_copy(update=updates) if updates else settings


def _compact_before_turn(
    agent: Any,
    context: RuntimeContext,
    config: dict[str, Any],
    prompt: str,
) -> None:
    """CLI 的自动压缩：与 Web 共用同一服务入口，只在普通新轮次执行。

    结果只打印一行提示：CLI 没有事件流，压缩失败时留痕即可，不中断本轮。
    """
    service = bind_compaction_service(context.settings)
    outcome = service.maybe_compact(
        LangGraphHistoryStore(agent, config),
        model=context.model,
        model_id=context.model_id,
        pending=[HumanMessage(content=prompt)],
        trigger="auto",
    )
    if outcome.compacted:
        print(  # noqa: T201 - CLI 输出
            f"[compact] {outcome.message}"
            f"（约 {outcome.tokens_before} → {outcome.tokens_after} tokens）"
        )
    elif outcome.status == "failed":
        print(f"[compact] 压缩失败：{outcome.reason}", file=sys.stderr)  # noqa: T201


def _compact_now(agent: Any, context: RuntimeContext, config: dict[str, Any]) -> None:
    """``/compact``：无条件压缩一次并把结果打印给用户。"""
    service = bind_compaction_service(context.settings)
    outcome = service.compact(
        LangGraphHistoryStore(agent, config),
        model=context.model,
        model_id=context.model_id,
        trigger="manual",
    )
    if outcome.compacted:
        print(  # noqa: T201 - CLI 输出
            f"[compact] {outcome.message}"
            f"（约 {outcome.tokens_before} → {outcome.tokens_after} tokens）"
        )
        return
    if outcome.status == "skipped":
        print(f"[compact] 未压缩：{outcome.reason}")  # noqa: T201
        return
    print(f"[compact] 压缩失败：{outcome.message or outcome.reason}", file=sys.stderr)  # noqa: T201


def _invoke_with_approval(
    agent: Any,
    context: RuntimeContext,
    config: dict[str, Any],
    prompt: str,
    *,
    auto_approve: bool = False,
    initial_input: Any = None,
) -> Any:
    """调用 Agent；遇到人工授权或提问请求时询问用户并恢复执行。

    中断流程（LangGraph interrupt → 恢复）：

    1. 危险操作 / ``ask_user`` 触发中断：根图上 ``invoke()`` 的返回值里带
       ``__interrupt__``；（子图内中断则以 ``GraphInterrupt`` 异常形式浮现）
    2. 按载荷类型分别处理：``action_requests`` 收集"批 / 不批"，
       ``question_requests`` 收集选项与自定义输入；
    3. 用对应的 ``Command(resume=...)`` 恢复同一 ``thread_id`` 的运行。

    ``durability`` 取配置值：重试与幂等键都以"上一 super-step 已落盘"为前提，
    默认 ``sync``；CLI 单用户场景可下调为 ``async`` 换取响应速度。

    ``initial_input`` 不为 ``None`` 时（``Command(resume=...)``）从该输入开始
    执行并忽略 ``prompt``，供跨进程恢复已持久化的中断使用。
    """
    messages: Any = (
        initial_input
        if initial_input is not None
        else {"messages": [{"role": "user", "content": prompt}]}
    )
    # 自动压缩只发生在普通新轮次：恢复轮（Command(resume=...)）的图状态停在中断上，
    # 写 checkpoint 会破坏挂起载荷，服务层也会跳过。
    if initial_input is None:
        _compact_before_turn(agent, context, config, prompt)
    # 最多处理 10 轮人工交互，避免异常情况下死循环
    for _ in range(10):
        try:
            result = agent.invoke(
                messages,
                config=config,
                context=context,
                durability=context.settings.agent_checkpoint_durability,
            )
        except GraphInterrupt as exc:
            resume = _cli_resume(exc, auto_approve=auto_approve)
            if resume is None:
                raise
            messages = resume
            continue

        interrupts = result.get("__interrupt__") if isinstance(result, dict) else None
        if not interrupts:
            return result
        resume = _cli_resume(interrupts, auto_approve=auto_approve)
        if resume is None:
            return result
        messages = resume
    raise RuntimeError("人工交互轮次过多，已中止本次运行。")


def _cli_resume(source: Any, *, auto_approve: bool) -> Command | None:
    """把一个中断载荷转成 CLI 的恢复输入；不认识的载荷返回 ``None``。

    顺序与服务端一致：``Command(resume=...)`` 只会被重放节点里第一个
    ``interrupt()`` 消费，因此必须先判断挂起类型再决定恢复值的结构。
    """
    questions = extract_question_requests(source)
    if questions:
        payload = _ask_for_questions(questions, auto_approve=auto_approve)
        return Command(resume=build_answers_resume(questions, payload))
    requests = extract_action_requests(source)
    if not requests:
        return None
    approvals = _ask_for_approval(requests, auto_approve=auto_approve)
    return Command(resume=build_decisions(approvals))


def _pending_question_requests(agent: Any, config: dict[str, Any]) -> list[dict[str, Any]]:
    """读取会话当前挂起的提问；无检查点或状态读取失败时返回空表。"""
    try:
        state = agent.get_state(config)
    except Exception:  # noqa: BLE001 - 无检查点 / 状态损坏时按「没有挂起」处理
        return []
    interrupts: list[Any] = []
    for task in getattr(state, "tasks", None) or []:
        interrupts.extend(getattr(task, "interrupts", None) or ())
    return extract_question_requests(interrupts)


def _pending_approval_requests(agent: Any, config: dict[str, Any]) -> list[dict[str, Any]]:
    """读取会话当前挂起的审批动作；无检查点或状态读取失败时返回空表。

    ``CHECKPOINTER_TYPE=none`` 时 ``get_state`` 没有检查点可读，这里按
    "没有挂起"处理，由 :func:`validate_settings` 在启动阶段给出配置告警。
    """
    try:
        state = agent.get_state(config)
    except Exception:  # noqa: BLE001 - 无检查点 / 状态损坏时按「没有挂起」处理
        return []
    interrupts: list[Any] = []
    for task in getattr(state, "tasks", None) or []:
        interrupts.extend(getattr(task, "interrupts", None) or ())
    return extract_action_requests(interrupts)


def resume_pending_approval(
    agent: Any,
    context: RuntimeContext,
    config: dict[str, Any],
    approved: bool,
    *,
    auto_approve: bool = False,
) -> Any | None:
    """恢复该会话挂起的审批；没有挂起请求时返回 ``None``。

    恢复输入与 Web 审批链路一致：``Command(resume=build_decisions([...]))``，
    并沿用同一个 ``thread_id``。恢复过程中再次触发审批时，继续走
    :func:`_invoke_with_approval` 的交互式询问。
    """
    requests = _pending_approval_requests(agent, config)
    if not requests:
        return None
    resume = Command(resume=build_decisions([approved] * len(requests)))
    return _invoke_with_approval(
        agent,
        context,
        config,
        "",
        auto_approve=auto_approve,
        initial_input=resume,
    )


def _ask_for_approval(requests: list[dict[str, Any]], *, auto_approve: bool) -> list[bool]:
    """展示待审批动作并收集用户选择。"""
    approvals: list[bool] = []
    for request in requests:
        print("\n⚠ 需要授权", file=sys.stderr)  # noqa: T201
        print(format_request(request), file=sys.stderr)  # noqa: T201
        if auto_approve:
            print("（非交互模式：自动批准）", file=sys.stderr)  # noqa: T201
            approvals.append(True)
            continue
        try:
            answer = input("批准执行？(y/N) ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = "n"
        approvals.append(answer in {"y", "yes", "是", "同意"})
    return approvals


def _ask_for_questions(
    requests: list[dict[str, Any]], *, auto_approve: bool
) -> dict[str, Any]:
    """在终端展示问题并收集答案，返回 ``answer`` 端点的同形请求体。

    输入约定：选项序号（多选时用逗号分隔）表示选中；其它文本作为自定义输入；
    直接回车表示跳过该题。``auto_approve``（一次性脚本 / 无人值守）时整卡跳过，
    避免在非交互环境里阻塞等待 stdin。
    """
    if auto_approve:
        print("（非交互模式：跳过提问）", file=sys.stderr)  # noqa: T201
        return {"skipped": True, "answers": []}
    answers: list[dict[str, Any]] = []
    for request in requests:
        purpose = str(request.get("purpose") or "需要补充信息")
        print(f"\n[提问] {purpose}", file=sys.stderr)  # noqa: T201
        for question in request.get("questions") or []:
            print(str(question.get("question") or ""), file=sys.stderr)  # noqa: T201
            options = question.get("options") or []
            for index, option in enumerate(options, start=1):
                label = str(option.get("label") or option.get("value") or "")
                print(f"  {index}. {label}", file=sys.stderr)  # noqa: T201
            if question.get("allow_custom"):
                print("  （也可直接输入内容；留空跳过）", file=sys.stderr)  # noqa: T201
            try:
                raw = input("你的回答： ").strip()
            except (EOFError, KeyboardInterrupt):
                raw = ""
            selected: list[str] = []
            custom_parts: list[str] = []
            for part in raw.split(","):
                token = part.strip()
                if not token:
                    continue
                if token.isdigit() and 1 <= int(token) <= len(options):
                    value = str(options[int(token) - 1].get("value") or "")
                    if value and value not in selected:
                        selected.append(value)
                elif question.get("allow_custom"):
                    custom_parts.append(token)
            if not question.get("multi_select") and len(selected) > 1:
                selected = selected[:1]
            answers.append(
                {
                    "question_id": str(question.get("id") or ""),
                    "selected": selected,
                    "custom": "、".join(custom_parts),
                    "skipped": not raw,
                }
            )
    return {"skipped": False, "answers": answers}


def _resolve_cli_prompt(
    prompt: str,
    settings: Settings | None,
    *,
    compact: Callable[[], None] | None = None,
) -> str | None:
    """解析斜杠命令；返回送入 Agent 的文本，``None`` 表示命令已就地处理。

    ``/help`` 打印清单、未知命令打印错误，两者都不调用模型；命中 Skill 时把
    注入了指令的文本交给 Agent。``settings`` 缺省（测试直接调用）时按启用处理。
    ``compact`` 是 ``/compact`` 的执行回调（需要 agent 与会话上下文，入口层注入）。
    """
    enabled = settings.skill_enabled if settings is not None else True
    resolution = resolve_command(prompt, enabled=enabled)
    if resolution.kind == "help":
        print(resolution.message)  # noqa: T201
        return None
    if resolution.kind == "unknown":
        print(resolution.message, file=sys.stderr)  # noqa: T201
        return None
    if resolution.kind == "compact":
        if compact is None:
            print("当前上下文不支持 /compact。", file=sys.stderr)  # noqa: T201
        else:
            compact()
        return None
    if resolution.kind == "skill" and resolution.skill is not None:
        print(f"[skill] 已加载 /{resolution.skill.name}：{resolution.skill.description}")  # noqa: T201
        if resolution.arguments:
            print(f"[skill] 参数：{resolution.arguments}")  # noqa: T201
        return resolution.prompt
    return prompt


def run_once(
    agent: Any,
    context: RuntimeContext,
    config: dict[str, Any],
    prompt: str,
    *,
    settings: Settings | None = None,
) -> int:
    """执行一次性任务并打印最终回答。"""
    resolved = _resolve_cli_prompt(
        prompt, settings, compact=lambda: _compact_now(agent, context, config)
    )
    if resolved is None:
        return 0
    result = _invoke_with_approval(agent, context, config, resolved)
    _print_last_message(result)
    return 0


def run_repl(
    agent: Any,
    context: RuntimeContext,
    config: dict[str, Any],
    *,
    settings: Settings | None = None,
) -> int:
    """交互式 REPL 循环。"""
    print("fiAgent 已启动。输入 /help 查看 Skill，exit / quit 退出，Ctrl-C 中断。")  # noqa: T201
    while True:
        try:
            prompt = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()  # noqa: T201
            return 0
        if not prompt:
            continue
        if prompt.lower() in EXIT_WORDS:
            return 0
        resolved = _resolve_cli_prompt(
            prompt, settings, compact=lambda: _compact_now(agent, context, config)
        )
        if resolved is None:
            continue
        try:
            result = _invoke_with_approval(agent, context, config, resolved)
        except Exception as exc:  # noqa: BLE001 - REPL 需要把错误呈现给用户而不是退出
            print(f"error: {exc}", file=sys.stderr)  # noqa: T201
            continue
        _print_last_message(result)


def _print_last_message(result: dict[str, Any]) -> None:
    """打印最后一条消息。"""
    messages = result.get("messages") or []
    if not messages:
        return
    content = messages[-1].content
    print(content if isinstance(content, str) else str(content))  # noqa: T201


def load_cli_skills(settings: Settings) -> int:
    """启动时装载标准目录包，返回生效条数（CLI 与 Web 的 bootstrap 口径一致）。

    Skill 只有一种来源（``skills/<name>/SKILL.md``）；解析失败按 fail closed
    抛 :class:`SkillConfigError`，让启动阶段直接暴露问题。
    """
    root = resolve_packages_root(settings.skill_packages_root)
    return install_skills_from_root(root)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 入口。"""
    args = build_parser().parse_args(argv)
    settings = apply_overrides(get_settings(), args)
    configure_logging(settings)
    # 启动校验放在装配之前：生产档位误配非持久化检查点时直接失败，
    # 不启动 MCP 子进程、也不进入 REPL。
    validate_settings(settings)

    # Skill 包同样要在装配前装载：/help 与斜杠解析都读生效注册表。
    load_cli_skills(settings)

    # MCP 工具必须在装配 Agent 之前注册（``build_agent`` 会固定工具列表）；
    # 退出时关闭，否则 stdio server 的子进程会残留。
    mcp_runtime = start_mcp_runtime(settings)
    try:
        model = build_model(settings)
        agent = build_agent(settings, model=model, checkpointer=build_checkpointer(settings))
        context = RuntimeContext(
            settings=settings,
            thread_id=settings.session_thread_id,
            model=model,
            model_id=settings.model,
        )
        config = {"configurable": context.configurable()}
        pending = _pending_approval_requests(agent, config)
        pending_questions = _pending_question_requests(agent, config)

        # 会话停在 interrupt 上时，普通输入不会恢复该中断；显式给出恢复参数。
        if args.resume_approval is not None:
            if pending_questions:
                print(
                    f"会话 {context.thread_id} 当前挂起的是提问，不是审批；"
                    "请直接运行 fiagent --thread-id ... 在终端回答后继续。",
                    file=sys.stderr,
                )
                return 1
            if not pending:
                print(f"会话 {context.thread_id} 没有挂起的审批请求。", file=sys.stderr)
                return 1
            result = resume_pending_approval(
                agent, context, config, args.resume_approval == "approve"
            )
            _print_last_message(result)
            return 0
        if pending_questions:
            # 跨进程恢复挂起的提问：先让用户在终端作答，再继续本轮任务。
            payload = _ask_for_questions(pending_questions, auto_approve=False)
            resume = Command(resume=build_answers_resume(pending_questions, payload))
            result = _invoke_with_approval(
                agent, context, config, "", initial_input=resume
            )
            _print_last_message(result)
            pending = _pending_approval_requests(agent, config)
        if pending:
            print(
                f"会话 {context.thread_id} 有 {len(pending)} 个挂起审批；"
                f"请先执行 fiagent --thread-id {context.thread_id} "
                "--resume-approval approve|reject，或换一个 --thread-id。",
                file=sys.stderr,
            )
            return 1

        prompt = " ".join(args.prompt).strip()
        if prompt:
            return run_once(agent, context, config, prompt, settings=settings)
        return run_repl(agent, context, config, settings=settings)
    finally:
        mcp_runtime.close()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
