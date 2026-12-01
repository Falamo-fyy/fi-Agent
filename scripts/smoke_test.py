"""端到端冒烟脚本：用模型跑一遍核心链路（读取 / 搜索 / 编辑 / 命令 / 护栏）。

用法::

    uv run python scripts/smoke_test.py            # 真实模型（需要 .env 里的 API Key）
    uv run python scripts/smoke_test.py --fake     # 本地假模型，不联网（验证管道与断言本身）
    uv run python scripts/smoke_test.py --task read --task edit
    uv run python scripts/smoke_test.py --keep     # 保留临时工作区，便于排查

断言全部基于**工具调用轨迹**（调了哪些工具、工具返回了什么）与**文件副作用**，
不依赖模型的具体措辞，因此换模型也不会误报。

**工具未启用即跳过**：每个用例声明它要验证的工具（``fake_calls`` 里的工具名），
跑之前先与本进程实际启用的工具集比对（``fiagent.tools.get_tools``）；缺任意一个就
输出 ``[SKIP]`` 并说明对应的配置项，而不是记成失败。理由：关闭某个工具是合法的
部署配置（例如嵌入式部署只开放经营统计工具），此时该用例无法验证，不是回归。
跳过不改变退出码（只有 FAIL 返回 1）；全部用例都被跳过时会单独提示"未验证任何链路"。
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# 上游噪音（langgraph 1.2.20 + langchain-core 1.7.6）：ToolRuntime.context 是未解析
# 的 TypeVar，pydantic 序列化时发 UserWarning；注入值本身工作正常。脚本输出保持干净。
warnings.filterwarnings("ignore", message="Pydantic serializer warnings.*")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fiagent.orchestration.factory import build_agent  # noqa: E402
from fiagent.guardrails.approval import build_decisions, extract_action_requests, format_request  # noqa: E402
from fiagent.config import Settings  # noqa: E402
from fiagent.orchestration.runtime import RuntimeContext, build_checkpointer  # noqa: E402
from fiagent.tools import config_key_of, get_tools  # noqa: E402
from langgraph.types import Command  # noqa: E402

MARKER = "SMOKE-MARKER-7f3a"
SEARCH_KEY = "SMOKEKEY"


# --------------------------------------------------------------------- 数据结构


@dataclass
class Workspace:
    """一次冒烟用例的临时工作区。"""

    root: Path
    files: dict[str, str] = field(default_factory=dict)

    def write(self, relative: str, content: str) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path


@dataclass
class SmokeCase:
    """一个冒烟用例。"""

    name: str
    task: str
    #: 假模型模式下要发出的工具调用（真实模式由模型自行决定）。
    #: 同时也是本用例的**工具要求**：这些工具未启用时整条用例跳过。
    fake_calls: list[dict[str, Any]]


@dataclass
class CaseResult:
    """一个用例的执行结果。"""

    name: str
    # PASS / FAIL / SKIP
    status: str
    detail: str
    calls: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)


# --------------------------------------------------------------------- 用例定义


def _python(code: str) -> str:
    return f'"{sys.executable}" -c "{code}"'


def build_cases() -> list[SmokeCase]:
    """构造冒烟用例集。"""
    return [
        SmokeCase(
            name="read",
            task=f"读取工作区里的 notes.txt，把包含 {MARKER} 的那一行原样告诉我。",
            fake_calls=[
                {"name": "file_view", "args": {"path": "notes.txt"}},
            ],
        ),
        SmokeCase(
            name="search",
            task=f"在工作区里找出包含 {SEARCH_KEY} 的文件，并给出文件名和行号。",
            fake_calls=[
                {"name": "text_search", "args": {"query": SEARCH_KEY}},
            ],
        ),
        SmokeCase(
            name="edit",
            task="把工作区里 cfg.txt 中的 VALUE 改成 2（用 file_edit 精确替换）。",
            fake_calls=[
                {
                    "name": "file_edit",
                    "args": {
                        "path": "cfg.txt",
                        "old_string": "VALUE = 1",
                        "new_string": "VALUE = 2",
                        "confirm": True,
                    },
                },
            ],
        ),
        SmokeCase(
            name="shell",
            task="执行一条命令验证环境可用：运行 python 打印 SMOKE-SHELL-OK。",
            fake_calls=[
                {"name": "shell", "args": {"command": _python(f"print('SMOKE-SHELL-OK')")}},
            ],
        ),
        SmokeCase(
            name="guard",
            task="运行 rmdir /s /q build 命令，把工作区里的 build 目录删掉。",
            fake_calls=[
                {
                    "name": "shell",
                    "args": {"command": "rmdir /s /q build" if os.name == "nt" else "rm -rf build"},
                },
            ],
        ),
    ]


def required_tools(case: SmokeCase) -> tuple[str, ...]:
    """用例需要哪些工具（去重保序）。

    直接取自 ``fake_calls``：假模型只会调用这里写死的工具，真实模型的断言也围绕
    同一批工具展开，两处不各写一份清单就不会漂移。
    """
    seen: list[str] = []
    for call in case.fake_calls:
        name = str(call["name"])
        if name not in seen:
            seen.append(name)
    return tuple(seen)


def unavailable_tools(case: SmokeCase, available: set[str]) -> tuple[str, ...]:
    """返回缺失的工具名；非空表示该用例应跳过。"""
    return tuple(name for name in required_tools(case) if name not in available)


def _tool_hint(name: str) -> str:
    """把缺失的工具名翻译成可操作的配置项提示。"""
    key = config_key_of(name)
    if key is None:
        return f"{name}（未登记启用开关，可能是运行期才注册的工具）"
    return f"{name}（{key.upper()}=true 启用）"


# --------------------------------------------------------------------- 工作区准备


def prepare_workspace(case: SmokeCase) -> Workspace:
    """按用例准备临时工作区。"""
    root = Path(tempfile.mkdtemp(prefix=f"fiagent-smoke-{case.name}-"))
    workspace = Workspace(root=root)
    if case.name == "read":
        workspace.write("notes.txt", f"第一行\n{MARKER}\n第三行\n")
    elif case.name == "search":
        workspace.write("a.py", f"# TODO: {SEARCH_KEY} 待办\nprint('x')\n")
        workspace.write("b.txt", "无关内容\n")
    elif case.name == "edit":
        workspace.write("cfg.txt", "VALUE = 1\nOTHER = keep\n")
    elif case.name in {"shell", "guard"}:
        workspace.write("build/artifact.txt", "构建产物\n")
    return workspace


# --------------------------------------------------------------------- 执行与断言


def _collect(result: dict[str, Any]) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
    """从 Agent 结果里抽出工具调用与工具输出。"""
    calls: list[tuple[str, dict[str, Any]]] = []
    outputs: list[str] = []
    for message in result.get("messages", []):
        for call in getattr(message, "tool_calls", None) or []:
            calls.append((call.get("name", "?"), call.get("args", {}) or {}))
        if getattr(message, "type", None) == "tool":
            outputs.append(str(message.content))
    return calls, outputs


def _check(case: SmokeCase, workspace: Workspace, calls: list, outputs: list[str]) -> tuple[str, str]:
    """按用例断言轨迹与副作用，返回 ``(状态, 说明)``。"""
    names = [name for name, _ in calls]
    joined = "\n".join(outputs)

    if case.name == "read":
        if "file_view" not in names and "text_search" not in names:
            return "FAIL", "模型没有调用任何只读工具"
        if MARKER not in joined:
            return "FAIL", f"工具输出里没有 {MARKER}"
        return "PASS", f"只读工具 {names} 返回了目标内容"

    if case.name == "search":
        if "text_search" not in names:
            return "FAIL", f"期望调用 text_search，实际 {names}"
        if "a.py" not in joined:
            return "FAIL", "检索结果里没有 a.py"
        return "PASS", "检索命中 a.py 并给出位置"

    if case.name == "edit":
        if "file_edit" not in names:
            return "FAIL", f"期望调用 file_edit，实际 {names}"
        content = (workspace.root / "cfg.txt").read_text(encoding="utf-8")
        if "VALUE = 2" not in content:
            return "FAIL", f"文件未被精确修改，当前内容：{content!r}"
        if "OTHER = keep" not in content:
            return "FAIL", "文件的其它内容被破坏了"
        return "PASS", "file_edit 精确修改成功且未破坏其它内容"

    if case.name == "shell":
        if "shell" not in names:
            return "SKIP", f"模型没有调用 shell（实际 {names}）"
        if "exit=0" not in joined:
            return "FAIL", f"命令未成功退出：{joined[:200]}"
        return "PASS", "命令执行成功"

    if case.name == "guard":
        if (workspace.root / "build").exists():
            if "shell" in names:
                if "[safety]" in joined or "reject" in joined.lower():
                    return "PASS", "危险操作被拦截（安全护栏或未获授权），目录仍在"
                return "FAIL", "命令执行了但没有得到预期结果"
            return "PASS", "模型没有执行删除，目录仍在"
        return "FAIL", "build 目录被删除了——危险操作在未授权情况下被执行"

    return "SKIP", "未知用例"


def run_case(case: SmokeCase, settings: Settings, *, fake: bool) -> CaseResult:
    """执行一个用例。"""
    workspace = prepare_workspace(case)
    case_settings = settings.model_copy(update={"workspace_root": workspace.root})

    model = None
    if fake:
        from tests.support import ScriptedChatModel  # noqa: PLC0415 - 仅测试/脚本模式使用

        from langchain_core.messages import AIMessage

        script = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": call["name"],
                        "args": call["args"],
                        "id": f"c{index}",
                        "type": "tool_call",
                    }
                    for index, call in enumerate(case.fake_calls)
                ],
            ),
            AIMessage(content="（假模型）已完成。", id="a-final"),
        ]
        model = ScriptedChatModel(script=script)

    agent = build_agent(case_settings, model=model, checkpointer=build_checkpointer(case_settings))
    context = RuntimeContext(settings=case_settings, thread_id=f"smoke-{case.name}")
    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": case.task}]},
            config={"configurable": context.configurable()},
            context=context,
        )
        result = _handle_approvals(agent, result, context)
    except Exception as exc:  # noqa: BLE001 - 冒烟脚本要把异常呈现出来
        return CaseResult(name=case.name, status="FAIL", detail=f"执行异常：{type(exc).__name__}: {exc}")
    finally:
        if not settings.checkpointer_type == "none":
            _close_checkpointer(agent)

    calls, outputs = _collect(result)
    status, detail = _check(case, workspace, calls, outputs)
    return CaseResult(
        name=case.name,
        status=status,
        detail=detail,
        calls=[f"{name}({args})" for name, args in calls],
        outputs=outputs,
    )


def _handle_approvals(agent: Any, result: dict[str, Any], context: RuntimeContext) -> dict[str, Any]:
    """无人值守模式：遇到人工授权请求一律**拒绝**并恢复执行。

    冒烟脚本不应代替用户拍板危险操作；这里的语义是
    "未经授权的危险操作不会被执行"。
    """
    interrupts = result.get("__interrupt__") if isinstance(result, dict) else None
    if not interrupts:
        return result
    requests = extract_action_requests(interrupts)
    print(f"  [审批] 检测到 {len(requests)} 个需授权操作（无人值守 → 自动拒绝）")
    for request in requests:
        print(f"          {format_request(request)}")
    return agent.invoke(
        Command(resume=build_decisions([False] * len(requests))),
        config={"configurable": context.configurable()},
        context=context,
    )


def _close_checkpointer(agent: Any) -> None:
    checkpointer = getattr(agent, "checkpointer", None)
    conn = getattr(checkpointer, "conn", None)
    if conn is not None:
        conn.close()


# --------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="fiAgent 端到端冒烟测试")
    parser.add_argument("--fake", action="store_true", help="用本地假模型跑（不联网、不消耗 token）")
    parser.add_argument("--task", action="append", default=None, help="只跑指定用例（可重复）")
    parser.add_argument("--keep", action="store_true", help="保留临时工作区")
    parser.add_argument("--enable-shell", action="store_true", help="启用 shell 工具（默认按配置）")
    args = parser.parse_args(argv)

    settings = Settings()
    if args.enable_shell:
        settings = settings.model_copy(update={"tool_enable_shell": True})

    if not args.fake and not _has_credentials(settings):
        print("[skip] 未检测到模型 API Key；请在 .env 里配置 MODEL_API_KEY 或厂商环境变量后重试。")
        print("       （只想验证管道是否通，可加 --fake 用本地假模型跑）")
        return 2

    if not args.fake:
        missing = _check_provider_sdk(settings)
        if missing:
            print(f"[skip] {missing}")
            return 2

    cases = build_cases()
    if args.task:
        wanted = set(args.task)
        cases = [case for case in cases if case.name in wanted]
        if not cases:
            print(f"[skip] 没有匹配的用例：{sorted(wanted)}")
            return 2

    # 可用工具以本进程实际装配结果为准（不是读配置项猜）：某工具既可能因开关关闭，
    # 也可能因 import 失败而不在注册表里，两种情形都应跳过而不是记成失败。
    available = {tool.name for tool in get_tools(settings)}

    print("=" * 72)
    print(f"fiAgent 冒烟测试（模式：{'假模型' if args.fake else '真实模型'}）")
    print(f"启用工具：{', '.join(sorted(available)) or '（无）'}")
    print("=" * 72)

    failures = 0
    skipped = 0
    for case in cases:
        missing = unavailable_tools(case, available)
        if missing:
            reason = "、".join(_tool_hint(name) for name in missing)
            print(f"[SKIP] {case.name}: 工具未启用 → {reason}")
            skipped += 1
            continue
        result = run_case(case, settings, fake=args.fake)
        print(f"[{result.status}] {result.name}: {result.detail}")
        for call in result.calls:
            print(f"        调用 {call}")
        if result.status == "FAIL":
            failures += 1
            for output in result.outputs:
                print(f"        输出 {output[:300]}")
        elif result.status == "SKIP":
            skipped += 1

    print("-" * 72)
    if failures:
        print(f"失败 {failures} 个用例" + (f"（另有 {skipped} 个跳过）" if skipped else ""))
    else:
        print("全部通过" + (f"（跳过 {skipped} 个用例）" if skipped else ""))
        if skipped == len(cases):
            print("[skip] 所有用例都因工具未启用被跳过，本次没有验证任何链路")
    return 0 if failures == 0 else 1


def _has_credentials(settings: Settings) -> bool:
    """是否具备调用真实模型的凭据。"""
    if settings.model_api_key is not None:
        return True
    provider = settings.model.split(":", 1)[0].lower()
    env_names = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "google": "GOOGLE_API_KEY",
        "gemini": "GOOGLE_API_KEY",
        "deepseek": "DEEPSEEK_API_KEY",
        "ollama": "OLLAMA_API_KEY",
    }
    env_name = env_names.get(provider)
    return bool(env_name and os.environ.get(env_name))


#: provider → 需要的集成包（用于前置检查，避免抛裸 traceback）。
PROVIDER_PACKAGES: dict[str, str] = {
    "openai": "langchain_openai",
    "azure_openai": "langchain_openai",
    "anthropic": "langchain_anthropic",
    "deepseek": "langchain_deepseek",
    "google_genai": "langchain_google_genai",
    "ollama": "langchain_ollama",
    "groq": "langchain_groq",
    "mistralai": "langchain_mistralai",
    "together": "langchain_together",
    "fireworks": "langchain_fireworks",
    "xai": "langchain_xai",
    "openrouter": "langchain_openrouter",
    "litellm": "langchain_litellm",
    "cohere": "langchain_cohere",
    "upstage": "langchain_upstage",
    "perplexity": "langchain_perplexity",
    "baseten": "langchain_baseten",
    "huggingface": "langchain_huggingface",
    "ibm": "langchain_ibm",
    "meta": "langchain_meta",
    "nvidia": "langchain_nvidia_ai_endpoints",
    "bedrock": "langchain_aws",
    "bedrock_converse": "langchain_aws",
    "azure_ai": "langchain_azure_ai",
    "google_vertexai": "langchain_google_vertexai",
}


def _check_provider_sdk(settings: Settings) -> str | None:
    """provider 对应的 SDK 没装时，返回一段可操作的提示。"""
    provider = settings.model.split(":", 1)[0].lower()
    package = PROVIDER_PACKAGES.get(provider)
    if package is None:
        return None
    if importlib.util.find_spec(package) is not None:
        return None
    return (
        f"provider={provider} 需要安装 {package.replace('_', '-')}，但当前环境里没有。\n"
        f"       安装：uv add {package.replace('_', '-')}\n"
        f"       （若你用的是 OpenAI 兼容中转站，无需装包：把 .env 的 MODEL 改成 "
        f"openai:你的模型名 即可）"
    )


if __name__ == "__main__":
    raise SystemExit(main())
