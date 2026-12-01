"""MCP 配置的读写与热应用。

**谁能改**：本模块不做角色判断——单用户本地部署下，所有能访问本服务的调用方
都被视为本机用户。因此：

* 本模块的接口必须是**固定路径**，不接受任何客户端传入的路径片段；
* 不要把本服务暴露到不可信网络；需要多用户时先接入认证中间件。

**配置文件是唯一真相**：``GET`` 每次都读磁盘，``PUT`` 校验后原子写入再热应用。
配置直接决定"启动哪些子进程"，双写会漂移，而漂移的后果不是显示不一致而是行为不一致。

**原子写**：先写同目录临时文件再 ``os.replace``。直接覆盖原文件时，进程在
写入中途被杀会留下半截 JSON；下次启动读到坏配置会让整个 MCP 能力起不来。
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

from fiagent.config import Settings
from fiagent.mcp.config import MCPConfigError, load_config, parse_config
from fiagent.mcp.registry import current_runtime, describe_mcp

log = logging.getLogger(__name__)

#: 保存操作的互斥锁。两个管理员同时保存时，文件写入与热应用必须成对执行，
#: 否则会出现"磁盘是 A 的配置、运行时是 B 的配置"的中间态。
_SAVE_LOCK = threading.Lock()

#: 空配置的初始形态：页面第一次打开时用它作为模板。
EMPTY_CONFIG: dict[str, Any] = {"enabled": False, "servers": {}}


def config_path(settings: Settings) -> Path:
    """取配置文件路径；未配置时抛 :class:`MCPConfigError`。"""
    raw = (settings.mcp_config_file or "").strip()
    if not raw:
        raise MCPConfigError(
            "未配置 MCP_CONFIG_FILE：部署时必须指定配置文件路径，"
            "页面上的配置才有落点"
        )
    return Path(raw).expanduser()


def read_config(settings: Settings) -> dict[str, Any]:
    """读取配置原文 + 运行态。

    Returns:
        ``{path, config, runtime, deployment_enabled}``：

        * ``config``：文件里的原始 JSON（文件不存在时给 :data:`EMPTY_CONFIG`）；
        * ``runtime``：各 server 的连接状态（未启用时为空结构）；
        * ``deployment_enabled``：部署级 ``MCP_ENABLED``，与文档级 ``enabled``
          是两层开关，页面需要同时展示，否则管理员会疑惑"勾了为什么没生效"。

    Raises:
        MCPConfigError: 路径未配置，或文件存在但不是合法 JSON。
    """
    path = config_path(settings)
    if not path.is_file():
        # 首次配置：不报错，给一个空模板让管理员直接编辑
        document: dict[str, Any] = json.loads(json.dumps(EMPTY_CONFIG))
    else:
        text = path.read_text(encoding="utf-8")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise MCPConfigError(f"配置文件 {path} 不是合法 JSON：{exc}") from exc
        if not isinstance(parsed, dict):
            raise MCPConfigError(f"配置文件 {path} 的顶层必须是对象")
        document = parsed

    # 与运行时语义对齐：缺省 enabled 视为 true（load_config 就是这么解析的）。
    # 不补这一行的话，页面开关会显示"关闭"而实际是启用，管理员第一次打开就会困惑。
    document.setdefault("enabled", True)

    return {
        "path": str(path),
        "config": document,
        "runtime": describe_mcp(),
        "deployment_enabled": bool(settings.mcp_enabled),
    }


def save_config(settings: Settings, document: Any) -> dict[str, Any]:
    """校验 → 原子落盘 → 热应用，返回与 :func:`read_config` 相同的结构。

    顺序是刻意的：**先校验、再写盘、最后应用**。反过来（先写盘再校验）会让
    一份坏配置留在磁盘上，进程下次启动直接失败，而页面已经显示"保存成功"。

    Raises:
        MCPConfigError: 文档不合法（此时磁盘与运行时都没有变化）。
    """
    path = config_path(settings)
    # 以配置文件路径为 origin：相对 cwd 的解析基准与后续启动读取时一致
    parsed = parse_config(document, path)

    with _SAVE_LOCK:
        _atomic_write(path, document)
        runtime = current_runtime()
        if runtime is not None:
            runtime.reload()
        log.info(
            "MCP 配置已保存：path=%s，enabled=%s，servers=%d",
            path,
            parsed.enabled,
            len(parsed.servers),
        )

    result = read_config(settings)
    return result


def _atomic_write(path: Path, document: Any) -> None:
    """同目录临时文件 + ``os.replace``，保证读到的永远是完整文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    text = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        # 失败时清理临时文件，避免下次被误读
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:  # pragma: no cover - 清理失败不影响主流程
                pass


def read_specs(settings: Settings):
    """按当前配置解析出可连接的 server 清单（供自检与测试使用）。"""
    return load_config(config_path(settings))


__all__ = [
    "EMPTY_CONFIG",
    "config_path",
    "read_config",
    "read_specs",
    "save_config",
]
