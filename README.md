# fiAgent

基于**显式 LangGraph StateGraph** 的通用 Agent 框架：一个可独立部署的 Agent 运行时，带 CLI、Web 服务与 Vue 控制台。不含任何业务系统耦合。

核心能力：

- **单一编排链路**：`prepare → model →（question / approval / tools）→ prepare` 的显式状态图，节点、条件边、重试与补偿全部可见；
- **工具**：文件查看 / 文本检索 / 精确编辑 / 命令执行 / Skill 资料读取 / 向用户提问，另有开发者配置的 MCP 外部工具；
- **人工授权**：删除、改写类命令挂起等待批准，批准后执行、拒绝后把结果交回模型；
- **中断与恢复**：用户停止、审批、提问都走 LangGraph `interrupt()`，跨进程用 checkpointer 恢复；
- **上下文压缩**：接近窗口上限时自动摘要，`/compact` 可手动触发；
- **节点缓存**：仅 `model` 节点可缓存，默认关闭；
- **Skill**：标准目录包 `skills/<name>/SKILL.md`，输入框 `/name` 调用；
- **Web + 前端**：FastAPI + SSE、Vue 3 + Ant Design X 控制台（流式、工具卡片、审批 / 提问卡片、工作区抽屉）。

## 快速开始

```bash
uv sync
cp .env.example .env          # 填入模型 API Key
uv run fiagent "看一下 README.md"     # 一次性任务
uv run fiagent --thread-id demo      # 进入 REPL
```

Web 控制台：

```bash
uv sync --group web
uv run python scripts/run_web.py     # API 服务 http://127.0.0.1:8000
cd frontend && npm install && npm run dev   # 界面 http://localhost:5173
```

生产部署：`cd frontend && npm run build`，之后只启动 `run_web.py`（自动托管 `frontend/dist`）。

## 分层结构

```
fiagent/
├── main.py            # 入口：CLI 解析 / REPL 循环，不含业务逻辑
├── config.py          # 配置兼容入口（re-export）
├── settings/          # 环境分层配置（BaseAppSettings / DevSettings / ProdSettings）
├── orchestration/     # 编排：graph（显式图）/ factory（模型与装配）/ runtime / tool_policy / tool_wrappers
├── guardrails/        # 纯策略：approval / command_policy / safety / path_sanitize
├── session/           # cache / cache_observability / cancellation / resilience / tokens
├── compaction/        # 上下文压缩：判定 → 摘要 → 注入（10 个模块）
├── skills/            # registry（斜杠命令）/ packages（目录包）
├── tools/             # 只暴露 @tool 函数与注册表
├── mcp/               # MCP 外部工具：config / loop / connection / tools / registry
└── prompts/           # system.py：唯一的提示词组装入口（纯函数）

server/                # FastAPI + SSE：装配、会话、事件流、工作区、模型与 Skill 管理
frontend/              # Vue 3 + Vite + Ant Design X 控制台
skills/                # 目录式 Skill 根（随仓库发布的示例包）
tests/                 # 单元 / 集成 / 回归（假模型驱动，不需要 API Key）
```

依赖方向单向：`main → orchestration.factory → {orchestration, tools, prompts, skills, mcp} → config`；
`server → fiagent`，`fiagent` 不感知 Web；`frontend` 只消费 SSE/REST 契约。

## 编排图

```
START → prepare → model ─┬─ 无 tool_calls ────────────→ END
                         ├─ 含 ask_user → question ───┬→ approval → tools
                         │                            ├→ tools → prepare（循环）
                         │                            └→ END
                         ├─ 命中审批策略 → approval ──┬→ tools → prepare（循环）
                         │                            └→ END（全部被拒）
                         └─ 其余 tool_calls ──────────→ tools → prepare（循环）
```

- `prepare`：按消息历史计算可见工具集、组装系统提示词；
- `model`：绑定收窄后的工具并调用模型，节点级重试 + `error_handler` 补偿，可挂节点缓存；
- `question` / `approval`：`interrupt()` 挂起，恢复后只写状态，结果由工具节点短路产出；
- `tools`：`ToolNode` + 包装链（拒绝 → 回答 → 中断 → 幂等 → 错误转换 → 路径归一化 → 安全护栏 → 重试）。

## 扩展契约（稳定 API）

1. **新增工具**：在 `fiagent/tools/` 新建文件实现 `@tool` → 在 `tools/__init__.py` 的 `TOOL_REGISTRY` 登记 → 需要特殊可见性时在 `orchestration/tool_policy.py` 加规则。*不要改 `graph.py` 或 `factory.py`。*
2. **新增横切策略**：在 `orchestration/tool_wrappers.py` 增加一个 `(request, handler)` 包装器，并在 `graph.build_graph` 的 `wrappers` 列表里按层级插入。判定逻辑优先写成纯函数，便于单测。
3. **新增配置项**：在 `fiagent/settings/base.py` 加字段 → 在 `.env.example` 给模板；环境差异在 `dev.py` / `prod.py` 覆盖。*业务代码不得直接读 `os.environ`。*
4. **新增节点**：在 `graph.py` 声明节点与条件边；含 `interrupt()` 的节点不要挂重试与缓存。
5. **新增 Skill**：标准目录包 `skills/<name>/SKILL.md`（长文放 `references/`，由 `skill_read` 按需读取）。
6. **自定义模型**：下拉框「设置模型…」写入 `.fiagent/model-profiles/<principal>/models.json`，由 `server/model_profiles.py` 管理；密钥加密后落盘、不回显。

## 测试

```bash
uv run python scripts/check_all.py                # 【推荐】pytest + 工具选择回归 + 假模型冒烟
uv run pytest                                     # 单元 / 集成 / 回归
uv run python scripts/dev/tool_selection_report.py
uv run python scripts/smoke_test.py --fake        # 端到端冒烟（不联网）
```

假模型位于 `tests/support.py`（`ScriptedChatModel` / `ChunkedChatModel`），测试不需要 API Key。

## 安全边界

- 命令三层：**绝对禁止**（拒绝）/ **需人工授权**（挂起）/ 放行，规则由 `SAFETY_*` 配置；
- 工作区边界：文件工具与 shell 的 `cd` / 重定向目标都必须落在 `WORKSPACE_ROOT` 内；
- 路径清洗：工具结果、历史消息、SSE 输出三层统一把工作区绝对路径相对化；
- 单用户本地部署：身份由 `LOCAL_PRINCIPAL` 固定注入，**不要暴露到不可信网络**；接入认证时替换 `server/local_principal.py` 的中间件即可。
