"""MCP server 配置的读取与校验。

**为什么是文件而不是页面配置**：MCP server 的 ``command`` 决定了在本机启动哪个
可执行文件，``headers`` 里通常带访问令牌——这两项一旦允许终端用户修改，
等价于把"在服务器上执行任意程序"和"以服务身份访问外部系统"开放给所有登录用户。
因此配置只认开发者放在磁盘上的 JSON 文件，运行期不允许任何写接口。

配置文件示例（``MCP_CONFIG_FILE`` 指向它）::

    {
      "servers": {
        "fs": {
          "command": "npx",
          "args": ["-y", "@modelcontextprotocol/server-filesystem", "/srv/mcp-data"],
          "approval": true,
          "approval_exclude": ["list_directory", "read_file"]
        },
        "metrics": {
          "transport": "http",
          "url": "https://mcp.internal/mcp",
          "headers": {"Authorization": "Bearer ${MCP_METRICS_TOKEN}"},
          "approval": false
        }
      }
    }

传输方式缺省时按字段推断：有 ``command`` 视为 ``stdio``，有 ``url`` 视为 ``http``。
这样从 Claude Desktop 之类工具复制来的配置片段基本可以直接用。

校验失败一律抛 :class:`MCPConfigError` 并让启动失败（fail closed）：
配置写错属于开发者错误，静默跳过会得到"工具清单少了几个但没人知道为什么"。
与它相对的是**连接失败**——那是运行环境问题，只跳过该 server，见
:mod:`fiagent.mcp.registry`。
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from .constants import valid_segment

MCPTransport = Literal["stdio", "http"]

#: ``${NAME}`` 形式的占位符：用于把令牌、目录等环境相关的值留在环境变量里。
_PLACEHOLDER = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

#: 单个配置最多允许的 server 数。防止一个笔误让进程同时拉起几十个子进程。
MAX_SERVERS = 32

#: 支持的传输别名 → 归一化后的取值。
_TRANSPORT_ALIASES: dict[str, MCPTransport] = {
    "stdio": "stdio",
    "http": "http",
    "streamable-http": "http",
    "streamable_http": "http",
}


class MCPConfigError(RuntimeError):
    """MCP 配置缺失或不合法（启动期失败，不静默回退）。"""


@dataclass(frozen=True)
class MCPServerSpec:
    """一个 MCP server 的配置快照。

    Attributes:
        name: 配置里的键，参与工具名前缀，必须只含安全字符。
        transport: ``stdio``（本地子进程）或 ``http``（Streamable HTTP）。
        command: stdio 传输的可执行文件（不含参数，绝不经 shell 解释）。
        args: stdio 传输的参数列表。
        env: 追加给子进程的环境变量。**不继承完整父进程环境**——
            mcp SDK 默认只透传 PATH/HOME 等白名单变量，其余由这里显式声明，
            避免 MODEL_API_KEY 等密钥泄漏给第三方 server。
        cwd: 子进程工作目录；相对路径按配置文件所在目录解析。
        url: http 传输的端点地址。
        headers: http 传输的请求头（通常含鉴权）。
        approval: 调用该 server 的工具前是否需要人工审批。
        approval_exclude: ``approval=true`` 时免审批的裸工具名清单（server 视角，
            不带 ``mcp__<server>__`` 前缀）。用于"server 整体要审批，但个别工具
            是纯元数据读取"的场景。名单**只做减法**：名单外的工具、以及 server
            以后新增的工具仍需审批——宁可多问一次，不可少问一次。
        timeout_seconds: 单次工具调用超时；缺省用全局配置。
        idempotency_arg: 服务端接受的幂等键参数名。为空表示该 server 不支持
            幂等键；此时只有显式声明 ``retry`` / ``retry_tools`` 的工具才可重试。
        retry: 该 server 的全部工具是否可在传输层失败时重试。只对**只读或
            可重复执行无副作用**的 server 打开；写类 server 必须保持 ``False``。
        retry_tools: ``retry=False`` 时允许重试的裸工具名清单（server 视角，
            不带 ``mcp__<server>__`` 前缀）。用于"server 整体有写操作，但个别
            元数据读取工具可安全重发"的场景。
        retry_exclude: ``retry=True`` 时排除的裸工具名清单。优先级高于
            ``retry``，用于从整个只读 server 中剔除个别有副作用的工具。
    """

    name: str
    transport: MCPTransport
    command: str | None = None
    args: tuple[str, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict)
    cwd: str | None = None
    url: str | None = None
    headers: Mapping[str, str] = field(default_factory=dict)
    approval: bool = True
    approval_exclude: tuple[str, ...] = ()
    timeout_seconds: float | None = None
    idempotency_arg: str | None = None
    retry: bool = False
    retry_tools: tuple[str, ...] = ()
    retry_exclude: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """校验传输方式与必填字段的搭配。

        配置解析（:func:`_parse_server`）已经校验过一次；这里再校验是为了挡住
        **其它构造路径**（测试、未来的配置来源）。没有它，``transport="stdio"``
        但只给了 ``url`` 的对象能构造成功，错误要等到 :meth:`~MCPServerConnection._open_transport`
        才以 ``command 为空`` 的形式暴露，排查时看不出根因。
        """
        if self.transport == "stdio" and not self.command:
            raise ValueError(f"MCP 配置 {self.name}：stdio 传输必须提供 command")
        if self.transport == "http" and not self.url:
            raise ValueError(f"MCP 配置 {self.name}：http 传输必须提供 url")
        if self.retry and self.retry_tools:
            raise ValueError(
                f"MCP 配置 {self.name}：retry=true 与 retry_tools 不能同时设置"
            )
        if self.retry_exclude and not self.retry:
            raise ValueError(
                f"MCP 配置 {self.name}：retry_exclude 只能在 retry=true 时使用"
            )


def _expand(value: str, origin: Path) -> str:
    """展开 ``${ENV}`` 占位符；缺失变量直接报错。

    不保留空串兜底：``Authorization: Bearer `` 这种"看似配置了"的状态最难排查，
    启动期报错比运行时 401 更容易定位。
    """

    def _replace(match: re.Match[str]) -> str:
        name = match.group(1)
        env_value = os.environ.get(name)
        if env_value is None:
            raise MCPConfigError(
                f"MCP 配置文件 {origin} 引用了未设置的环境变量 {name}"
            )
        return env_value

    return _PLACEHOLDER.sub(_replace, value)


def _expand_map(raw: Any, origin: Path, key: str) -> dict[str, str]:
    """把 ``{"K": "V"}`` 形式的字段展开成 ``str -> str``。"""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise MCPConfigError(f"MCP 配置文件 {origin} 的 {key} 必须是对象")
    result: dict[str, str] = {}
    for name, value in raw.items():
        if not isinstance(name, str) or not isinstance(value, str):
            raise MCPConfigError(f"MCP 配置文件 {origin} 的 {key}.{name} 必须是字符串")
        result[name] = _expand(value, origin)
    return result


def _resolve_transport(raw: Mapping[str, Any], name: str, origin: Path) -> MCPTransport:
    """确定传输方式：显式声明优先，否则按 command / url 推断。"""
    declared = raw.get("transport") or raw.get("type")
    if declared is not None:
        if not isinstance(declared, str) or declared.lower() not in _TRANSPORT_ALIASES:
            raise MCPConfigError(
                f"MCP 配置 {name} 的 transport 不支持：{declared!r}（可选 stdio / http）"
            )
        return _TRANSPORT_ALIASES[declared.lower()]
    if raw.get("command"):
        return "stdio"
    if raw.get("url"):
        return "http"
    raise MCPConfigError(
        f"MCP 配置 {name} 缺少传输定义：stdio 需要 command，http 需要 url"
    )


def _parse_server(name: str, raw: Any, origin: Path) -> MCPServerSpec:
    """把单个 server 的原始 JSON 转成 :class:`MCPServerSpec` 并校验。"""
    if not valid_segment(name):
        raise MCPConfigError(
            f"MCP 配置里的 server 名不合法：{name!r}（只允许字母、数字、下划线、连字符，1-48 字符）"
        )
    if not isinstance(raw, Mapping):
        raise MCPConfigError(f"MCP 配置 {name} 必须是对象")

    transport = _resolve_transport(raw, name, origin)
    approval = raw.get("approval", True)
    if not isinstance(approval, bool):
        raise MCPConfigError(f"MCP 配置 {name} 的 approval 必须是布尔值")
    approval_exclude = _parse_approval_exclude(raw.get("approval_exclude"), name, approval)
    if not isinstance(raw.get("enabled", True), bool):
        raise MCPConfigError(f"MCP 配置 {name} 的 enabled 必须是布尔值")

    timeout = raw.get("timeout_seconds")
    if timeout is not None and (not isinstance(timeout, (int, float)) or timeout <= 0):
        raise MCPConfigError(f"MCP 配置 {name} 的 timeout_seconds 必须是正数")

    idempotency_arg = raw.get("idempotency_arg")
    if idempotency_arg is not None:
        if not isinstance(idempotency_arg, str) or not idempotency_arg.strip():
            raise MCPConfigError(f"MCP 配置 {name} 的 idempotency_arg 必须是非空字符串")
        idempotency_arg = idempotency_arg.strip()

    retry = raw.get("retry", False)
    if not isinstance(retry, bool):
        raise MCPConfigError(f"MCP 配置 {name} 的 retry 必须是布尔值")
    retry_tools = _parse_tool_list(raw.get("retry_tools"), name, "retry_tools")
    retry_exclude = _parse_tool_list(raw.get("retry_exclude"), name, "retry_exclude")
    if retry and retry_tools:
        # 两种写法同时出现时语义有歧义（并集还是二者取一），启动期直接拒绝。
        raise MCPConfigError(
            f"MCP 配置 {name} 不能同时设置 retry=true 与 retry_tools；"
            "整体可重试用 retry，个别工具可重试用 retry_tools"
        )
    if retry_exclude and not retry:
        raise MCPConfigError(
            f"MCP 配置 {name} 的 retry_exclude 只能在 retry=true 时使用；"
            "未整体开启重试时，请用 retry_tools 列出可重试的工具"
        )

    if transport == "stdio":
        command = raw.get("command")
        if not isinstance(command, str) or not command.strip():
            raise MCPConfigError(f"MCP 配置 {name} 的 command 不能为空")
        args_raw = raw.get("args") or []
        if not isinstance(args_raw, list) or any(not isinstance(a, str) for a in args_raw):
            raise MCPConfigError(f"MCP 配置 {name} 的 args 必须是字符串数组")
        cwd = raw.get("cwd")
        if cwd is not None:
            if not isinstance(cwd, str):
                raise MCPConfigError(f"MCP 配置 {name} 的 cwd 必须是字符串")
            # 相对目录按配置文件所在目录解析：避免"从哪个目录启动进程"改变语义。
            cwd = str((origin.parent / _expand(cwd, origin)).resolve())
        return MCPServerSpec(
            name=name,
            transport="stdio",
            command=_expand(command, origin).strip(),
            args=tuple(_expand(item, origin) for item in args_raw),
            env=_expand_map(raw.get("env"), origin, f"{name}.env"),
            cwd=cwd,
            approval=approval,
            approval_exclude=approval_exclude,
            timeout_seconds=None if timeout is None else float(timeout),
            idempotency_arg=idempotency_arg,
            retry=retry,
            retry_tools=retry_tools,
            retry_exclude=retry_exclude,
        )

    url = raw.get("url")
    if not isinstance(url, str) or not url.strip():
        raise MCPConfigError(f"MCP 配置 {name} 的 url 不能为空")
    expanded_url = _expand(url, origin).strip()
    parsed = urlparse(expanded_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise MCPConfigError(f"MCP 配置 {name} 的 url 必须是 http(s) 绝对地址：{expanded_url!r}")
    return MCPServerSpec(
        name=name,
        transport="http",
        url=expanded_url,
        headers=_expand_map(raw.get("headers"), origin, f"{name}.headers"),
        approval=approval,
        approval_exclude=approval_exclude,
        timeout_seconds=None if timeout is None else float(timeout),
        idempotency_arg=idempotency_arg,
        retry=retry,
        retry_tools=retry_tools,
        retry_exclude=retry_exclude,
    )


def _parse_tool_list(raw: Any, name: str, field_name: str) -> tuple[str, ...]:
    """解析裸工具名清单（``retry_tools`` / ``retry_exclude`` / ``approval_exclude``）。

    与 ``approval_exclude`` 的校验口径一致：必须是字符串数组、条目不能为空。
    不校验工具是否真实存在——工具清单由外部 server 决定，配置先于握手。
    """
    if raw is None:
        return ()
    if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
        raise MCPConfigError(f"MCP 配置 {name} 的 {field_name} 必须是字符串数组")
    values = tuple(item.strip() for item in raw)
    if any(not item for item in values):
        raise MCPConfigError(f"MCP 配置 {name} 的 {field_name} 不能包含空条目")
    return values


def _parse_approval_exclude(raw: Any, name: str, approval: bool) -> tuple[str, ...]:
    """解析并校验 ``approval_exclude`` 名单。

    与 ``approval=false`` 同时出现属于开发者误解（本来就全部免审批），
    按 fail closed 处理而不是静默忽略——"看似配了"的状态最难排查。
    """
    exclude = _parse_tool_list(raw, name, "approval_exclude")
    if exclude and not approval:
        raise MCPConfigError(
            f"MCP 配置 {name}：approval=false 时本来就全部免审批，不应配置 approval_exclude"
        )
    return exclude


def _server_map(document: Any, origin: Path) -> Mapping[str, Any]:
    """从 JSON 文档里取 server 映射：兼容 ``servers`` / ``mcpServers`` / 裸映射。"""
    if not isinstance(document, Mapping):
        raise MCPConfigError(f"MCP 配置文件 {origin} 的顶层必须是对象")
    for key in ("servers", "mcpServers"):
        value = document.get(key)
        if value is not None:
            if not isinstance(value, Mapping):
                raise MCPConfigError(f"MCP 配置文件 {origin} 的 {key} 必须是对象")
            return value
    # 裸映射：排除与文档级字段同名的键，否则 "enabled": true 会被当成一个 server
    return {key: value for key, value in document.items() if key != "enabled"}


@dataclass(frozen=True)
class MCPFileConfig:
    """一份完整配置：文档级开关 + server 清单。

    ``enabled`` 与部署级 ``MCP_ENABLED`` 是**两层开关**，两者都为真才连接：

    * ``MCP_ENABLED``（环境变量）—— 部署闸门，决定这台机器是否允许 MCP 能力；
    * ``enabled``（本文档字段）—— 管理员在页面上随时开关，不需要改部署配置。

    分开的原因：部署闸门由运维控制、业务开关由管理员控制，两者的变更频率与
    责任人不同。只留一个开关时，管理员想临时停用全部 MCP 工具就得找运维改环境变量。
    """

    enabled: bool
    servers: list[MCPServerSpec]


def parse_config(document: Any, origin: str | Path = "<inline>") -> MCPFileConfig:
    """校验一份配置文档并转成 :class:`MCPFileConfig`（不读文件）。

    页面保存时用它做**落盘前校验**：先确认整份文档合法再写文件，
    避免把坏配置写进磁盘导致下次启动失败。

    Args:
        document: 已解析的 JSON 对象（``dict``）。
        origin: 来源标识，用于错误消息与相对 ``cwd`` 的解析基准。

    Raises:
        MCPConfigError: 任一字段不合法。
    """
    origin_path = Path(origin)
    if not isinstance(document, Mapping):
        raise MCPConfigError("MCP 配置的顶层必须是对象")

    enabled = document.get("enabled", True)
    if not isinstance(enabled, bool):
        raise MCPConfigError("MCP 配置的 enabled 必须是布尔值")

    raw_servers = _server_map(document, origin_path)
    if len(raw_servers) > MAX_SERVERS:
        raise MCPConfigError(f"MCP 配置的 server 数量 {len(raw_servers)} 超过上限 {MAX_SERVERS}")

    specs: list[MCPServerSpec] = []
    for name, raw in raw_servers.items():
        if not isinstance(name, str):
            raise MCPConfigError(f"MCP 配置里的 server 名必须是字符串：{name!r}")
        if name.startswith("_"):
            # 下划线开头按 JSON 注释约定处理（示例文件用 _comment 写说明），
            # 不当作 server，避免"示例文件直接可用"这个好处被字段校验打掉。
            continue
        if isinstance(raw, Mapping) and raw.get("enabled") is False:
            continue
        specs.append(_parse_server(name, raw, origin_path))
    return MCPFileConfig(enabled=enabled, servers=specs)


def load_config(path: str | Path) -> MCPFileConfig:
    """读取并校验配置文件。

    Raises:
        MCPConfigError: 文件不存在、不是合法 JSON、或任一字段不合法。
    """
    origin = Path(path).expanduser()
    if not origin.is_file():
        raise MCPConfigError(f"MCP 配置文件不存在：{origin}")
    try:
        document = json.loads(origin.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise MCPConfigError(f"MCP 配置文件 {origin} 不是合法 JSON：{exc}") from exc
    return parse_config(document, origin)


def load_server_specs(path: str | Path) -> list[MCPServerSpec]:
    """读取配置文件并返回 server 清单（保持声明顺序）。

    兼容入口：只关心清单、不关心文档级开关的调用方用它。

    Args:
        path: JSON 配置文件路径。

    Returns:
        server 配置列表；``enabled=false`` 的项已被剔除。
    """
    return load_config(path).servers


__all__ = [
    "MAX_SERVERS",
    "MCPConfigError",
    "MCPFileConfig",
    "MCPServerSpec",
    "MCPTransport",
    "load_config",
    "load_server_specs",
    "parse_config",
]
