"""一键跑完全量检查：pytest → 工具选择回归报告（两种配置）→ 端到端冒烟（假模型模式）。

用法::

    uv run python scripts/check_all.py            # 全部检查（不需要 API Key）
    uv run python scripts/check_all.py --smoke-real   # 额外用真实模型跑冒烟（需要 API Key）

退出码 0 表示全部通过。
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: (名称, 命令) 列表。
CHECKS: list[tuple[str, list[str]]] = [
    # 不再额外传 -q：pyproject 的 addopts 已经带 -q，叠加成 -qq 会把统计行也藏掉。
    ("单元/集成/回归测试", [sys.executable, "-m", "pytest"]),
    ("工具选择回归报告", [sys.executable, "scripts/dev/tool_selection_report.py"]),
    ("端到端冒烟（假模型）", [sys.executable, "scripts/smoke_test.py", "--fake", "--enable-shell"]),
]


def _env() -> dict[str, str]:
    """子进程统一 UTF-8 输出（Windows 默认 GBK 会让中文变乱码）。"""
    return {**os.environ, "PYTHONIOENCODING": "utf-8"}


def _run(name: str, command: list[str]) -> tuple[bool, str]:
    print("=" * 72)
    print(f"▶ {name}")
    print("=" * 72)
    completed = subprocess.run(command, cwd=ROOT, env=_env(), text=True, encoding="utf-8", errors="replace")
    output = (completed.stdout or "") + (completed.stderr or "")
    tail = "\n".join(output.strip().splitlines()[-12:])
    if tail:
        print(tail)
    print()
    return completed.returncode == 0, name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="fiAgent 全部检查")
    parser.add_argument("--smoke-real", action="store_true", help="额外用真实模型跑冒烟（需要 API Key）")
    args = parser.parse_args(argv)

    checks = list(CHECKS)
    if args.smoke_real:
        checks.append(
            ("端到端冒烟（真实模型）", [sys.executable, "scripts/smoke_test.py", "--enable-shell"])
        )

    results: list[tuple[bool, str]] = []
    for name, command in checks:
        results.append(_run(name, command))

    print("=" * 72)
    print("汇总")
    print("=" * 72)
    for ok, name in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    failed = [name for ok, name in results if not ok]
    if failed:
        print(f"\n失败 {len(failed)} 项：{'、'.join(failed)}")
        return 1
    print("\n全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
