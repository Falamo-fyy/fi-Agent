"""Web 服务启动脚本：解析少量覆盖项 → uvicorn。

用法::

    uv run python scripts/run_web.py                 # 默认 127.0.0.1:8000
    uv run python scripts/run_web.py --port 9000     # 换端口
    uv run python scripts/run_web.py --enable-shell  # 启用 shell 工具（会触发人工授权）

多会话历史恢复依赖 checkpointer，建议 ``CHECKPOINTER_TYPE=sqlite``。
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import uvicorn

from fiagent.config import Settings, configure_logging, get_settings
from fiagent.orchestration.runtime import build_checkpointer
from server.app import create_app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fiagent-web", description="fiAgent Web 服务")
    parser.add_argument("--host", default=None, help="监听地址（默认取 WEB_HOST，缺省 127.0.0.1）")
    parser.add_argument("--port", type=int, default=None, help="监听端口（默认取 WEB_PORT，缺省 8000）")
    parser.add_argument("--enable-shell", action="store_true", help="启用 shell 工具（默认关闭）")
    return parser


def apply_overrides(settings: Settings, args: argparse.Namespace) -> Settings:
    """把命令行覆盖项合并进配置（返回新对象，不修改原对象）。"""
    updates: dict[str, object] = {}
    if args.host:
        updates["web_host"] = args.host
    if args.port:
        updates["web_port"] = args.port
    if args.enable_shell:
        updates["tool_enable_shell"] = True
    return settings.model_copy(update=updates) if updates else settings


def main(argv: Sequence[str] | None = None) -> int:
    """构造应用并启动 uvicorn（阻塞直到服务停止）。"""
    args = build_parser().parse_args(argv)
    settings = apply_overrides(get_settings(), args)
    configure_logging(settings)
    checkpointer = build_checkpointer(settings)
    app = create_app(settings, checkpointer)
    uvicorn.run(app, host=settings.web_host, port=settings.web_port, log_level=settings.log_level.lower())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
