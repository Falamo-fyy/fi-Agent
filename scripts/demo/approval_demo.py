"""人工授权链路演示：用本地假模型触发一次授权请求。

不联网、不消耗 token，用来演示"危险操作 → 挂起 → 询问 → 恢复"的完整闭环。

用法::

    uv run python scripts/demo/approval_demo.py            # 交互式：自己回答 y/n
    uv run python scripts/demo/approval_demo.py --approve  # 自动批准（会真的删掉临时目录）
    uv run python scripts/demo/approval_demo.py --reject   # 自动拒绝
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage  # noqa: E402

from fiagent.orchestration.factory import build_agent  # noqa: E402
from fiagent.config import Settings  # noqa: E402
from fiagent.main import _invoke_with_approval  # noqa: E402
from fiagent.orchestration.runtime import RuntimeContext, build_checkpointer  # noqa: E402

DANGEROUS = "rmdir /s /q build"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="人工授权链路演示")
    parser.add_argument("--approve", action="store_true", help="自动批准（会真的执行删除）")
    parser.add_argument("--reject", action="store_true", help="自动拒绝")
    args = parser.parse_args(argv)

    # 1) 造一个可删的目标
    workspace = Path(tempfile.mkdtemp(prefix="fiagent-approval-"))
    build = workspace / "build"
    build.mkdir()
    (build / "artifact.txt").write_text("构建产物\n", encoding="utf-8")
    print(f"工作区：{workspace}")
    print(f"待删目标：{build}（含 artifact.txt）\n")

    # 2) 用脚本化假模型触发一次危险命令
    from tests.support import ScriptedChatModel

    model = ScriptedChatModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "shell",
                        "args": {"command": DANGEROUS},
                        "id": "c1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="（演示结束）", id="a1"),
        ]
    )
    settings = Settings(
        _env_file=None,
        workspace_root=workspace,
        tool_enable_shell=True,
        checkpointer_type="memory",
    )
    agent = build_agent(settings, model=model, checkpointer=build_checkpointer(settings))
    context = RuntimeContext(settings=settings, thread_id="approval-demo")
    config = {"configurable": context.configurable()}

    # 3) 走 CLI 的同一条交互路径
    auto_approve = args.approve
    if args.reject:
        import builtins

        builtins.input = lambda *_: "n"  # noqa: PLW0603 - 演示脚本，自动拒绝

    _invoke_with_approval(agent, context, config, "删除 build 目录", auto_approve=auto_approve)

    # 4) 汇报结果
    print()
    print("=" * 60)
    if build.exists():
        print("结果：build 目录仍在 ✅（危险操作没有在未获授权时执行）")
        return 0
    print("结果：build 目录已被删除 ⚠（授权通过，命令已执行）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
