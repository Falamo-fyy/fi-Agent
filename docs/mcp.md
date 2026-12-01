# MCP 外部工具

MCP 让 Agent 调用开发者配置的外部工具，支持 `stdio`（本地子进程）与
Streamable HTTP 两种传输。配置只由开发者维护，页面上没有修改入口（`/api/mcp-servers`
仅供本机管理使用）。

## 启用

```bash
MCP_ENABLED=true
MCP_CONFIG_FILE=mcp.servers.json
```

`MCP_ENABLED` 是部署闸门；配置文件里的 `enabled` 是逐 server 开关，两者都为真才连接。
配置错误让启动失败（fail closed），单个 server 连不上只跳过并在 `/api/tools` 里标记。

## 配置格式

见仓库根目录 `mcp.servers.example.json`。字段：

| 字段 | 说明 |
| --- | --- |
| `transport` | `stdio` / `http`，缺省按 `command` / `url` 推断 |
| `command`、`args`、`env`、`cwd` | 仅 stdio；`env` 为追加变量，不继承完整父进程环境 |
| `url`、`headers` | 仅 http；header 值支持 `${ENV_VAR}` 占位 |
| `approval` | 调用前是否需要人工审批，默认 `true` |
| `approval_exclude` | `approval=true` 时免审批的裸工具名清单（只做减法） |
| `idempotency_arg` | 服务端接受的幂等键参数名 |
| `retry` / `retry_tools` / `retry_exclude` | 传输层失败时是否重发（默认全部不可重发） |
| `timeout_seconds` | 单次调用超时，缺省用 `MCP_TOOL_CALL_TIMEOUT_SECONDS` |
| `enabled` | 是否启用，默认 `true` |

## 工具命名与策略

MCP 工具注册为 `mcp__<server>__<tool>`：

- **审批**：`approval=true` 的 server 的工具全部需要审批；`approval_exclude` 可豁免个别只读工具；
- **可见性**：MCP 工具始终可见，不参与按意图收窄（规则表无法枚举外部工具名）；
- **重试**：默认不重试。`tools/call` 不保证幂等，重试可能重复写库；只对确认幂等的只读
  server 打开 `retry`，或用 `retry_tools` 精确列出；
- **热刷新**：保存配置后重建连接并驱逐已装配的 Agent 实例，新工具立即进入对话。

## 实现分层

```
config.py      JSON → MCPServerSpec（启动期校验，错误直接失败）
loop.py        后台事件循环：同步执行链 ↔ 异步传输的桥接
connection.py  单 server 长连接（握手、重连冷却、健康检查、清单变更通知）
tools.py       MCP 工具 → LangChain 同步工具（结果渲染与截断）
registry.py    注册进 TOOL_REGISTRY、审批集合、不可重试集合、生命周期
```

`non_retryable_tools()` 每次调用都读当前运行时：工具清单热刷新后，新增的写类工具
必须立即进入不可重试集合。
