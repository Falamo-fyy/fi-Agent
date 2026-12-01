"""工具选择回归报告：统计典型任务下模型可见的工具集与准确率。

用法::

    uv run python scripts/dev/tool_selection_report.py
    uv run python scripts/dev/tool_selection_report.py --use-env

退出码 0 表示准确率 100%，否则为 1（可直接挂到 CI）。

默认使用 :func:`tests.regression_cases.regression_settings` 构造的固定配置，
不读本地 ``.env``，与 pytest 的结论一致；``--use-env`` 读取本地 ``.env`` 与环境变量，
用于核对真实运行配置。

报告与 ``tests/agent/test_regression.py`` 共用同一份任务集与配置构造函数，
保证"测试断言"与"报告输出"永远一致。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fiagent.config import Settings  # noqa: E402
from fiagent.tools import get_tools  # noqa: E402
from tests.regression_cases import (  # noqa: E402
    CASES,
    evaluate,
    expected_tools_for,
    regression_settings,
    visible_tools,
)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """解析配置来源参数；三种来源互斥。"""
    parser = argparse.ArgumentParser(description="工具选择回归报告")
    parser.add_argument(
        "--use-env",
        action="store_true",
        help="读取本地 .env 与环境变量，核对真实运行配置",
    )
    return parser.parse_args(argv)


def _build_settings(args: argparse.Namespace) -> tuple[Settings, str]:
    """按参数构造配置，并返回用于报告头部展示的配置来源。"""
    if args.use_env:
        return Settings(), "本地 .env / 环境变量"
    return regression_settings(), "固定配置（不读 .env）"


def main(argv: list[str] | None = None) -> int:
    """打印报告并返回退出码。"""
    args = _parse_args(argv)
    settings, source = _build_settings(args)
    accuracy, details = evaluate(settings)

    print("=" * 72)
    print("工具选择回归报告")
    print("=" * 72)
    print(f"配置来源        : {source}")
    print(f"模型            : {settings.model}")
    print(f"启用工具        : {', '.join(t.name for t in get_tools(settings))}")
    print(f"工具选择准确率  : {accuracy:.0%}（{len(CASES) - len(details)}/{len(CASES)}）")
    print()

    for case in CASES:
        visible = visible_tools(case.task, settings)
        expected = expected_tools_for(case, settings)
        ok = "PASS" if visible == expected else "FAIL"
        print(f"[{ok}] {case.name}")
        print(f"       任务：{case.task}")
        print(f"       期望：{', '.join(sorted(expected))}")
        print(f"       实际：{', '.join(sorted(visible))}")

    if details:
        print()
        print("误选模式（建议只调整 prompts/core_rules 或 tool_policy 规则表）：")
        for case, visible in details:
            expected = expected_tools_for(case, settings)
            extra = sorted(visible - expected)
            missing = sorted(expected - visible)
            print(f"  - {case.name}：多出 {extra}，缺少 {missing}")

    return 0 if accuracy == 1.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
