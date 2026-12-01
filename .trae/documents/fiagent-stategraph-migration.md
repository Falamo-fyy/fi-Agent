# fiAgent：从 flashAgent 迁移 stategraph 通用 Agent 框架

## 一、摘要

把 `d:\flashAgent` 中 `ORCHESTRATOR=stategraph` 这条显式 LangGraph `StateGraph` 编排链路，以及它依赖的工作区、人工审批、中断/恢复、节点缓存、模型调用循环、Skill、MCP、Web 服务与 Vue 前端，迁移成 `d:\fiAgent` 下一个**独立、通用**的 Agent 框架。

- 目标项目 `d:\fiAgent` 当前是**空目录**，本次是从零搭建骨架 + 搬运框架层代码。
- 迁移后 `fiAgent` 不再是被 Java 主系统嵌入的助手：删除 HMAC 内部签名、委派令牌、Java 回调工具、dbx/SQL 自动审批、定时对账业务。
- 只保留**一条**编排链路：显式 `StateGraph`。`create_agent` 链路与 15 个 `AgentMiddleware` 类整体退役，其中可复用的策略下沉为纯函数或工具调用包装器。
- 源项目 `d:\flashAgent` **只读**，全程不修改。

规模预估：Python 约 60 个模块（含 server），前端 14 个源文件，测试约 55 个文件。分 8 个阶段，每阶段有独立验收。

## 二、现状分析

### 2.1 源项目 flashAgent 分层（已确认）

```
agent/           编排与 Agent 内核
├── settings/    BaseAppSettings / DevSettings / ProdSettings（43KB 字段定义）
├── orchestration/ agent_factory（模型接入 + 双链路分发）/ graph（显式图）/ runtime / messages / message_repair
├── guardrails/  approval / command_policy / path_sanitize / permission / sql_guard / auto_approval / schedule_run_analysis
├── session/     cache / cache_observability / cancellation / resilience / tokens
├── skills/      registry（斜杠命令）/ packages（目录包）/ implicit（业务隐式加载）
├── middleware/  15 个 AgentMiddleware（仅 create_agent 链路使用；stategraph 复用其纯函数）
├── tools/       file_view / text_search / file_edit / shell / skill_read / ask_user + 5 个业务对账工具
├── mcp/         config / loop / connection / tools / registry / constants
├── compaction/  10 个模块（自动压缩 / 阈值 / 摘要模板 / overflow 补救）
├── prompts/     system.py（唯一提示词组装入口，含业务措辞）
└── main.py      CLI（一次任务 + REPL）

server/          FastAPI + SSE（16 个模块 + 6 个路由）
frontend/        Vue 3 + Vite + Ant Design X Vue（14 个源文件）
tests/           55 个测试文件，827 用例
```

关键事实：

- `agent/orchestration/agent_factory.py:200-219` 是双链路分发点，`settings.orchestrator == "stategraph"` 时调用 `build_graph()`。
- `agent/orchestration/graph.py:187-635` 是显式图实现：`prepare → model →（question / approval / tools）→ prepare` 循环；`model` 节点挂 `retry_policy` / `cache_policy` / `error_handler=recover`；工具节点用 `ToolNode(..., wrap_tool_call=_compose_wrappers(wrappers))`。
- `server/runner.py:410-553` 是 SSE 事件核心：`step / reasoning / token / tool_call / tool_result / approval_required / approval_auto / question_required / skill / done / aborted / error`。
- `d:\fiAgent` 已多次 `LS` / `Glob` / `Grep` 验证为空目录，无任何 scaffold。

### 2.2 业务耦合清单（不迁移）

| 文件 / 区域 | 业务内容 |
| --- | --- |
| `agent/tools/java_reconcile.py` | Java 主系统经营统计回调（85 处业务引用） |
| `agent/tools/reconcile_schedule_runs.py`、`reconcile_schedule_run_sample.py`、`schedule_run_renderer.py` | 定时对账运行记录查询与样本 |
| `agent/guardrails/sql_guard.py`、`auto_approval.py` | dbx 单条只读 SQL 的 AST 自动放行（依赖 sqlglot） |
| `agent/guardrails/schedule_run_analysis.py` | 运行记录分析上下文与样本门面 |
| `agent/middleware/schedule_run_analysis.py`、`schedule_run_skill.py`、`auto_skill.py` | 业务中间件 |
| `agent/skills/implicit.py` | 工具结论异常后自动加载对账 Skill |
| `agent/guardrails/permission.py`、`agent/middleware/permission.py` | Java 权限拒绝收口（PERMISSION_DENIED 指令） |
| `server/auth.py` | HMAC-SHA256 内部签名中间件（嵌入方网关签发） |
| `server/auto_approval.py` | 减少审批的会话开关与审计落库 |
| `agent/orchestration/runtime.py` 的 `delegation` / `tool_scope` / `auto_approval*` | 委派令牌与 Java 工具权限 |
| `agent/settings/base.py` 的 `java_*`、`agent_shared_secret`、`agent_require_signature`、`agent_signature_ttl_seconds`、`tool_enable_java_reconcile` | 嵌入部署配置 |
| `agent/mcp/config.py` 的 `SqlAutoApprove` / `auto_approve_sql` | SQL 自动放行规则 |
| `skills/reconcile-guide/` | 业务 Skill 包 |
| 前端 `ApprovalCard.vue` 的"批准，且减少审批"分支、`api.setAutoApproval`、`types.ts` 的 `approval_auto` | 业务审批简化 |
| `tests/approval/test_auto_approval_flow.py`、`test_schedule_run_sample.py`、`test_sql_guard.py`、`tests/server/test_agent_isolation.py`、`tests/skills/test_implicit_skills.py`、`tests/middleware/test_schedule_run*.py`、`test_permission.py`、`tests/tools/test_reconcile_schedule_runs.py`、`tests/mcp/test_retry_java_mcp.py` | 业务测试 |

## 三、目标架构

### 3.1 目录结构

```
d:\fiAgent\
├── pyproject.toml                 # name = "fiagent"；CLI: fiagent = "fiagent.main:main"
├── .env.example / .gitignore / AGENTS.md / README.md
├── mcp.servers.example.json
├── fiagent/                       # 框架内核（原 agent/，包名改为 fiagent）
│   ├── __init__.py  config.py  paths.py  processes.py  questions.py  main.py
│   ├── settings/{__init__,base,dev,prod}.py
│   ├── orchestration/{__init__,graph,factory,runtime,messages,message_repair,tool_policy,tool_wrappers}.py
│   ├── guardrails/{__init__,approval,command_policy,path_sanitize}.py
│   ├── session/{__init__,cache,cache_observability,cancellation,resilience,tokens}.py
│   ├── compaction/             # 10 个模块原样迁移
│   ├── skills/{__init__,registry,packages}.py
│   ├── tools/{__init__,ask_user,file_edit,file_view,shell,skill_read,text_search}.py
│   ├── mcp/{__init__,config,constants,connection,loop,registry,tools}.py
│   └── prompts/{__init__,system}.py
├── server/                        # FastAPI + SSE（与 flashAgent 同构，去嵌入化）
│   ├── app.py deps.py sessions.py models.py model_profiles.py crypto.py
│   ├── runner.py runs.py limits.py notices.py retention.py isolation.py
│   ├── lifespan.py selfcheck.py serialization.py streaming.py sse.py tools.py
│   ├── workspace.py skill_admin.py mcp_admin.py compact_events.py local_principal.py
│   └── routers/{__init__,admin,models,skills,workspace,sessions,chat}.py
├── frontend/                      # Vue 3 + Vite + Ant Design X（品牌改名、去减少审批）
├── skills/                        # 目录式 Skill 根（随仓库发布示例包）
├── scripts/{check_all.py,run_web.py,smoke_test.py,dev/{tool_selection_report.py,backup_state.py,prune_checkpoints.py}}
└── tests/                         # 见 §7.1
```

依赖方向保持原样：`main → orchestration/factory → {orchestration, tools, prompts, skills, mcp} → config`；`server → fiagent`；`frontend` 只消费 SSE/REST 契约。

### 3.2 全局重命名表

| flashAgent | fiAgent |
| --- | --- |
| Python 包 `agent` | `fiagent`（所有 `from agent...` / `import agent...` 改前缀） |
| 发行名 / CLI `flashagent` | `fiagent` |
| `settings.app_name = "flashAgent"` | `"fiAgent"` |
| 数据目录 `.flashagent` | `.fiagent`（checkpoints / cache / background / model-profiles / sessions） |
| Skill 注入标记 `<!-- flashagent-skill:{name} -->` | `<!-- fiagent-skill:{name} -->` |
| 前端 `X-Flashagent-User` / `localStorage['flashagent.user']` | 删除（单用户） |
| 前端包名 `flashagent-web` / localStorage 键 | `fiagent-web` / `fiagent.*` |
| 提示词身份"知隅系统助手" | "fiAgent，一个通用任务执行 Agent" |

**方法**：一律先 `Copy-Item` 复制后 `Edit` 改造，不要从零重写，避免丢失已验证的边界处理。

### 3.3 编排：只保留显式 StateGraph

`fiagent/orchestration/graph.py` 节点与边保持不变：

```
START → prepare → model ─┬─ 无 tool_calls → END
                         ├─ 含 ask_user → question ─┬→ approval → tools
                         │                          └→ tools → prepare
                         ├─ 命中审批 → approval ────┬→ tools → prepare
                         │                          └→ END（全部被拒）
                         └─ 其余 tool_calls ────────→ tools → prepare
```

保留：`model` 节点的 `retry_policy`、`cache_policy`（仅 model）、`error_handler=recover`；`interrupt()` 审批与提问；`rejected_calls` / `answered_calls` 短路；`compacted_view` + `repair_tool_call_pairs`；`_compose_wrappers` 工具洋葱链。

删除：`agent_factory.build_middleware()`、`create_agent` 分支、`middleware_enable_model_retry`、`--orchestrator` 与 `settings.orchestrator`。`factory.build_agent()` 直接 `return build_graph(...)`。

`fiagent/orchestration/tool_wrappers.py`（新建，承接原中间件的工具侧逻辑，顺序即洋葱层次序，第 1 个最外层）：

1. `reject_rejected_call`（原 `middleware/rejection.py` 的纯函数，逻辑搬到 `tool_wrappers.py` 内的包装器）
2. `answer_answered_call`（原 `middleware/ask_user.py::answered_call_message`）
3. `wrap_cancellation`（原 `middleware/cancellation.py`）
4. `wrap_idempotency`（原 `middleware/idempotency.py`，只记日志 + 异常 note）
5. `wrap_tool_error`（原 `middleware/tool_error.py`）
6. `wrap_workspace_paths`（原 `middleware/workspace_paths.py`）
7. `wrap_safety`（原 `middleware/safety.py`，去掉 shell 业务词）
8. `wrap_tool_retry`（原 `middleware/tool_retry.py` + `session/resilience.py`）

`fiagent/orchestration/tool_policy.py`：保留 `ToolPolicyRule` / `select_visible_tools` / `latest_user_text` / `used_tool_names`，删除 `ToolPolicyMiddleware` 类与 `permission_denied_in_turn` / `analysis_context` / `RECONCILE_GUIDE` / `SAMPLE_TOOL` 依赖，规则表精简为 `read_only` / `edit` / `command` 三条通用意图。

## 四、分阶段实施

### P0 骨架与配置层

**新建**

- `pyproject.toml`：`name = "fiagent"`、`requires-python = ">=3.11"`；deps 删除 `sqlglot`，保留 `langchain`、`langchain-core`、`langgraph`、`langchain-openai`、`langchain-anthropic`、`langgraph-checkpoint-sqlite`、`langgraph-checkpoint-postgres`、`psycopg[binary]`、`psycopg-pool`、`pydantic`、`pydantic-settings`、`cryptography`、`mcp`；`[project.scripts] fiagent = "fiagent.main:main"`；`[dependency-groups] dev=[pytest,httpx]`、`web=[fastapi,uvicorn]`；`[tool.hatch.build.targets.wheel] packages = ["fiagent"]`；pytest 配置沿用（`testpaths=["tests"]`、`pythonpath=["."]`、`integration` marker、pydantic serializer warning 过滤）。
- `fiagent/settings/base.py`：从 `d:\flashAgent\agent\settings\base.py` 复制后删除以下字段与常量：
  - `java_base_url` / `java_tool_timeout_seconds` / `java_tool_result_max_chars`
  - `tool_enable_java_reconcile`
  - `agent_shared_secret` / `agent_require_signature` / `agent_signature_ttl_seconds` / `agent_forbidden_workspace_roots`
  - `orchestrator` 字段与 `OrchestratorType`
  - `skill_auto_enabled`（隐式 Skill 已删）
  - 常量 `DEFAULT_IGNORE_DIRS` 中 `.flashagent` 改 `.fiagent`；`app_name` 默认 `"fiAgent"`；`checkpointer_path` / `cache_path` / `web_sessions_path` / `web_model_profiles_dir` / `agent_workspace_root` / `agent_state_root` 路径改 `.fiagent`
  - 新增 `local_principal: str = "local"`（单用户身份）
- `fiagent/settings/{dev,prod,__init__}.py`：原样复制，`__init__.py` 的 `configure_logging` / `get_settings` / `load_settings` 保留；`validate_settings` 删除"生产必须 postgres"以外的业务措辞但保留该校验。
- `fiagent/config.py`：re-export 清单同步（去掉 `OrchestratorType`）。
- `fiagent/paths.py`、`fiagent/questions.py`：原样复制，仅把注释里"两条编排链路"改为"编排图"。
- `.env.example`：按新字段重写（模板，无真实密钥）。
- `AGENTS.md`：沿用 `d:\flashAgent\AGENTS.md` 的两条约定（禁行尾注释、`uv run python scripts/check_all.py`）。
- `.gitignore`：`.venv/`、`.fiagent/`、`.env*`（保留 `.env.example`）、`frontend/node_modules/`、`frontend/dist/`、`__pycache__/`。

**验收**：`uv sync` 成功；`uv run python -c "from fiagent.config import get_settings; print(get_settings().app_name)"` 输出 `fiAgent`。

### P1 工具与护栏（通用部分）

**复制并改造**

- `fiagent/tools/{ask_user,file_edit,file_view,shell,skill_read,text_search}.py`：原样复制，仅改 import 前缀与 `.flashagent` 路径常量。
- `fiagent/tools/__init__.py`：`TOOL_REGISTRY` 只保留 6 个通用工具；`_ENABLE_FLAGS` 保留 `file_view / text_search / file_edit / shell / skill_read / ask_user`；删除 5 个业务工具 import 与 `__all__` 条目。
- `fiagent/guardrails/command_policy.py`、`path_sanitize.py`：原样复制（改 import 前缀）。
- `fiagent/guardrails/approval.py`：删除 `SAMPLE_TOOL` 依赖、`describe_schedule_run_sample_call`、`describe_call` 的样本分支；保留 `needs_approval`（MCP + shell 两级）、`describe_mcp_call`、`describe_shell_call`、`extract_action_requests`、`format_request`、`build_decisions`。
- `fiagent/prompts/system.py`：重写业务段落——
  - `HEADER_IDENTITY` 改为通用身份与"结论必须来自工具输出或用户回答"；
  - `_capability_labels` 删除 `reconcile` 归类，保留 file_view / text_search / skill_read / file_edit / shell / MCP / ask_user；
  - `build_core_rules` 删除"经营统计四段回答""参数只能来自用户""权限不足处理"三段；保留工具选择映射、shell 边界、只读优先、截断提示、先看后改、引用相对路径、file_edit diff 两阶段、ask_user 使用边界；
  - `PROMPT_VERSION` 随文本自动变化，无需手工改。

**验收**：`uv run pytest tests/tools tests/agent/test_path_sanitize.py tests/middleware/test_safety_middleware.py`（测试文件在 P7 一并搬入；此阶段可先 `uv run python -c "from fiagent.tools import get_tools; ..."` 冒烟）。

### P2 编排图（核心）

**复制并改造**

- `fiagent/session/{cancellation,resilience}.py`：原样复制；`resilience.py` 中"Java 回调与 MCP 传输层"措辞改为"MCP 传输层"。
- `fiagent/orchestration/{messages,message_repair,runtime}.py`：
  - `runtime.py` 删除 `delegation` / `tool_scope` / `auto_approval` / `auto_approval_check` / `on_auto_approval` 字段与 `delegation_from_runtime` / `tool_scope_from_runtime`；保留 `settings`、`thread_id`、`workspace_root`、`cancellation`、`model`、`model_id`、`compaction_model`、`compaction_model_id`、`root`、`configurable()`、`collect_interrupts`、`build_checkpointer`、`settings_from_runtime`、`workspace_root_from_runtime`、`thread_id_from_runtime`、`idempotency_key_from_runtime`、`node_attempt_from_runtime`。
  - `build_checkpointer` 保留 none/memory/sqlite/postgres 四态与 WAL 设置。
- `fiagent/orchestration/tool_policy.py`：见 §3.3。
- `fiagent/orchestration/tool_wrappers.py`：见 §3.3，全部改写为 `(request, handler) -> ToolMessage` 纯包装器函数，不再继承 `AgentMiddleware`。
- `fiagent/orchestration/graph.py`：以 `d:\flashAgent\agent\orchestration\graph.py` 为基线，按下列点改造：
  1. 删除 `guardrails.permission`、`guardrails.schedule_run_analysis`、`middleware/auto_skill`、`middleware/schedule_run_*`、`middleware/permission`、`middleware/approval`、`middleware/ask_user`（改用 `tool_wrappers`）的 import；
  2. `OrchestrationState` 删除 `schedule_run_approved_calls`；
  3. `prepare`：删除 `permission_denied_in_turn` / `PERMISSION_DENIED_DIRECTIVE` / `schedule_run_skill_message` / `auto_skill_message` 分支，保留 `compacted_view` → `select_visible_tools` → `build_system_prompt`，写入 `visible_tools` / `system_prompt` / `recovered_from=None` / `rejected_calls={}` / `answered_calls={}`；
  4. `model_update` 删除 `guard_schedule_run_output`，简化为 `{"messages": [message]}`，`call_model` 直接返回 `{"messages": [...]}`；
  5. `approval`：删除 `SAMPLE_TOOL` 分支与 `approved_samples`；其余保持"保留全部 tool_call、被拒调用由包装器短路成 ToolMessage"；
  6. `route_after_model` / `route_after_question` / `route_after_approval` 去掉业务判断，语义不变；
  7. `recover` 原文保留（`TurnCancelled` 直接 END，其余写 `[recover]` AIMessage）；
  8. `wrappers` 列表按 §3.3 顺序组装；
  9. `CachePolicy` 仍只挂 `model` 节点；`build_cache_key_func` 的 `prompt_version` 取新 `PROMPT_VERSION`。
- `fiagent/orchestration/factory.py`（由 `agent_factory.py` 改造）：只保留 `build_model()` 与 `build_agent()`；`build_agent` 固定调用 `build_graph`，删除 `build_middleware` 与 `create_agent` import。

**验收**：用假模型（`tests/support.py` 的 `ScriptedChatModel`）跑通一次完整循环——工具调用 → 工具结果 → 再进模型 → 结束；再跑通审批 reject 与 ask_user 中断恢复。

### P3 会话、节点缓存与上下文压缩

- `fiagent/session/{cache,cache_observability,tokens}.py`：原样复制；`cache.py` 的 `principal` 参数默认值保留 `"default"`（`server` 传 `"local"`）。
- `fiagent/compaction/*.py`：10 个模块整体复制；`templates.py` / `service.py` 中"经营统计"示例文案改为通用示例；`capabilities.py` 的 provider 白名单保留。
- `fiagent/orchestration/tool_wrappers.py` 的压缩视图已由 `prepare` / `call_model` 的 `compacted_view` 覆盖，不引入中间件。

**验收**：`pytest tests/compaction tests/agent/test_node_cache.py tests/agent/test_cache_observability.py`（P7 搬入后跑）。

### P4 Skill 与 MCP

**Skill**

- `fiagent/skills/registry.py`：复制后删除 `AUTO_SKILL_HEADER`、`build_auto_skill_followup`、`SCHEDULE_RUN_SKILL_HEADER`、`build_schedule_run_skill_followup`；`SKILL_BLOCK_START` / `SKILL_BLOCK_END` / `_INJECTION_RE` 改为 `fiagent-skill`；其余（注册表整体替换、`parse_slash_command`、`resolve_command`、`strip_skill_injection`、`format_help`、`describe_skills`）保持不变。
- `fiagent/skills/packages.py`：原样复制（`SKILL.md` 解析、`references/`、原子写、`write_skill_package`）。
- `skills/review/SKILL.md`：新增一个通用示例 Skill（只读代码审查，指令中不得出现"修改/写入/执行/测试"以免触发写入类工具），作为 `/review` 示例。
- 删除 `fiagent/skills/implicit.py`。

**MCP**

- `fiagent/mcp/*`：整体复制，`config.py` 删除 `SqlAutoApprove`、`_parse_auto_approve_sql`、`MCPServerSpec.auto_approve_sql` 及文档串中的 SQL 放行说明；`registry.py` 删除 auto-approve 相关状态与日志，保留 `approval_required_tools` / `non_retryable_tools` / `MCPRuntime`（懒连接、重连冷却、健康检查、热刷新回调）/ `start_mcp_runtime` / `reset_runtime` / `describe_mcp`。
- `mcp.servers.example.json`：删除 `auto_approve_sql` 字段说明，保留 stdio / http 两种传输示例。

**验收**：`pytest tests/skills tests/mcp`；MCP 用 `tests/fixtures/echo_mcp_server.py` 起 stdio server 验证工具注册与审批集合。

### P5 Web 服务（单用户本地）

**新增 / 替换**

- `server/local_principal.py`（新建，替代 `server/auth.py`）：一个 ASGI 中间件，把 `settings.local_principal` 写入 `scope["state"]["agent_principal"]`；不校验任何签名。删除 `server/auth.py`（HMAC / `canonical_string` / `verify` / `SignatureMiddleware` / `_replay`）。

**复制并改造**

- `server/app.py`：注册 `LocalPrincipalMiddleware` 代替 `SignatureMiddleware`；`create_app` 参数保持 `settings / checkpointer / agent / state_root / checkpointer_for`；MCP 启动、`CheckpointerPool`、`ModelRegistry`、`ConcurrencyGuard`、`ThreadNotices`、静态托管原样；删除 `settings.agent_shared_secret` 读取。
- `server/deps.py`：`ServerContext.context()` 去掉 `delegation` / `tool_scope` / `auto_approval*` 参数与赋值；其余（`principal`、`space`、`sessions_path`、`require_thread`、`flush_background_notices`、`resume_stream`、`purge_session_artifacts`、`enforce_session_cap`）保留。
- `server/isolation.py`：保留每 principal 目录布局与 `thread_id_belongs_to` / `new_thread_id` / `workspace_usage_bytes` / `ensure_private_dir` / `close_saver`；默认 principal 为 `settings.local_principal`。
- `server/selfcheck.py`：删除"嵌入方仓库路径"的禁根清单（`agent_forbidden_workspace_roots`），保留锚点/敏感子目录/权限检查。
- `server/sessions.py`：删除 `set_auto_approval` / `get_auto_approval` / `append_auto_approval` / `list_auto_approvals` 与 `auto_approval` 表；保留会话 CRUD、`touch_session`、会话-模型映射、`prune_to_limit`、`expired_thread_ids`、旧 JSON 迁移。
- `server/runner.py`：删除 `AUTO_APPROVALS_PER_TURN`、`_AutoGate`、`_auto_approval_gate`、`_record_auto_approval`、`_schedule_run_skill_event`、`_auto_skill_event`、`auto_approval_service` / `schedule_run_skill` / `implicit` import 与 `approval_auto` / `skill(auto=true)` 事件；保留 `_stream_segment`（step/reasoning/token/tool_call/tool_result）、`_stream_once`（question/approval/done）、`iter_agent_events`、`sanitize_events`、`append_notes`、`pending_*_requests`、`resume_input`、`answer_input`、中断标记与 `aborted`。
- `server/models.py`、`model_profiles.py`、`crypto.py`：原样复制；`crypto.key_from_settings` 使用 `agent_secret_key`（保留），删除 `agent_shared_secret` 派生分支；`model_profiles` 目录改 `.fiagent/model-profiles`。
- `server/{lifespan,retention,runs,limits,notices,serialization,streaming,sse,tools,workspace,skill_admin,mcp_admin,compact_events}.py`：原样复制，改 import 前缀与 `.fiagent` 路径。
- `server/routers/admin.py`：保留 `/api/health`、`/api/tools`、`/api/mcp-servers` GET/PUT；删除 Java 网关注释。
- `server/routers/models.py`、`skills.py`、`workspace.py`：原样复制。
- `server/routers/sessions.py`：删除 `auto_approval` 字段与 `/auto-approvals` 接口；保留列表/新建/重命名/删除/历史（含 `pending_approval` / `pending_questions`）。
- `server/routers/chat.py`：`ChatRequest` 删除 `delegation` / `tool_scope`；`ApprovalDecision` 删除 `reduce` 与 `delegation` / `tool_scope`；删除 `POST /api/sessions/{id}/auto-approval`；保留 `/api/chat`（Skill 解析、`/compact` 旁路、SSE）、`/approval`、`/answer`、`/stop`、`/processes`、`/processes/{pid}/stop`。

**验收**：`uv run python scripts/run_web.py` 启动；`GET /api/health` 返回 200；`POST /api/sessions` 建会话；`POST /api/chat`（假模型或真实模型）返回 SSE 且事件类型符合 §2.1 契约；审批与提问可通过 CLI/HTTP 恢复。

### P6 前端

- 复制 `frontend/` 全量（含 `package.json`、`vite.config.ts`、`tsconfig*.json`、`index.html`、`src/`），删除 `dist/` 与 `.playwright-cli/`。
- `package.json`：`name` 改 `fiagent-web`。
- `src/api.ts`：删除 `PRINCIPAL_KEY` / `principalId()` / `principalHeaders()` 与所有请求头注入；删除 `setAutoApproval`；其余 REST 与 `streamAgent` 保留。
- `src/types.ts`：删除 `approval_auto` 事件、`auto_approval` 字段、`approval_auto` 相关工具类型；`skill` 事件的 `auto` 字段改为可选（显式 `/skill` 仍用）。
- `src/components/chat/ApprovalCard.vue`：删除"批准，且减少审批"复选框与 `reduce` 提交字段，只保留批准 / 拒绝。
- `src/composables/useChat.ts`：删除 `approval_auto` 事件处理与减少审批相关状态；保留流式 token / reasoning / 工具卡片 / 审批卡 / 提问卡 / 停止 / 会话恢复。
- `src/App.vue`、`src/style.css`、`src/toolMeta.ts`：品牌与文案改 fiAgent；`toolMeta.ts` 删除 5 个对账工具的展示元数据。
- `vite.config.ts`：代理目标保持 `http://127.0.0.1:8000`。

**验收**：`cd frontend && npm install && npm run build` 成功；`dist` 产出可被 `server.app` 静态托管；浏览器打开后能发消息、看到流式回答与工具卡片。

### P7 CLI、脚本、测试与文档

- `fiagent/main.py`：复制后删除 `--orchestrator` 选项与 `settings.orchestrator` 覆盖；保留 prompt / REPL / `--model` / `--thread-id` / `--cwd` / `--enable-shell` / `--checkpoint` / `--no-safety` / `--no-skills` / `--resume-approval`；`prog="fiagent"`；删除 `compaction` 业务分支以外的 Java 委派逻辑。
- `scripts/run_web.py`：复制，改 import 与端口说明。
- `scripts/check_all.py`：删除"经营统计工具开启"那一项，保留 pytest + 工具选择回归 + 冒烟（假模型）。
- `scripts/smoke_test.py`：复制后删除 Java 委派 / 对账断言，保留只读工具 + 审批 + 中断冒烟。
- `scripts/dev/tool_selection_report.py`：规则表改通用三规则后同步期望。
- `scripts/dev/{backup_state,prune_checkpoints}.py`：复制，路径改 `.fiagent`。

**测试目录搬迁（源 → 目标，删除业务用例）**

保留并改 import：

- `tests/conftest.py`、`tests/support.py`、`tests/regression_cases.py`（删除业务回归条目）、`tests/fixtures/echo_mcp_server.py`
- `tests/agent/`：`test_assembly`、`test_cache_observability`、`test_cancellation`、`test_config`、`test_message_repair`、`test_model_config`、`test_node_cache`、`test_path_sanitize`、`test_policy_effect`、`test_prompts`、`test_readonly_flow`、`test_regression`、`test_resilience_retry`、`test_session_resume`、`test_settings_environments`、`test_stategraph_orchestration`
- `tests/approval/`：`test_approval`、`test_cli_approval`
- `tests/compaction/`：3 个文件
- `tests/mcp/`：`test_mcp_config`（删 `auto_approve_sql` 用例）、`test_mcp_policy`、`test_mcp_runtime`、`test_mcp_selfheal`、`test_mcp_unit`
- `tests/middleware/`：`test_safety_middleware`、`test_tool_error_middleware`、`test_tool_policy`（规则改通用）
- `tests/scripts/`：3 个文件
- `tests/server/`：`test_server_api`、`test_server_models`、`test_server_runner`、`test_server_sessions`、`test_server_skills`、`test_server_stop`、`test_server_tools`、`test_server_workspace`、`test_session_cap`、`test_checkpointer_postgres`、`test_checkpointer_postgres_integration`、`test_crypto`、`test_model_profiles`、`test_mcp_admin`、`test_notices`、`test_response_sanitize`、`test_retention`
- `tests/skills/`：`test_cli_skills`、`test_skills`、`test_skill_admin_packages`、`test_skill_packages`
- `tests/tools/`：`test_ask_user`、`test_file_edit`、`test_file_view`、`test_new_tool_extension`、`test_shell`、`test_shell_flow`、`test_text_search`、`test_tools_registry`（工具数改 6）

不迁移：`tests/server/test_agent_isolation.py`、`tests/approval/{test_auto_approval_flow,test_schedule_run_sample,test_sql_guard}.py`、`tests/middleware/{test_schedule_run_analysis,test_schedule_run_skill,test_permission}.py`、`tests/tools/test_reconcile_schedule_runs.py`、`tests/skills/test_implicit_skills.py`、`tests/mcp/test_retry_java_mcp.py`。

**文档**

- `README.md`：框架定位、分层结构、快速开始（`uv sync` → `.env` → CLI / Web）、编排结构图（Mermaid 或文本）、扩展契约（新增工具 / 新增节点 / 新增配置 / 新增 Skill / 自定义模型）、验证命令。
- `docs/settings.md`、`docs/web.md`、`docs/mcp.md`、`docs/skills.md`、`docs/compaction.md`、`docs/testing.md`、`docs/providers.md`：从 flashAgent 对应文档裁剪业务段落后搬入。

## 五、假设与决策

1. **只保留 stategraph**：`fiagent` 唯一编排是显式图；`create_agent`、`AgentMiddleware` 体系、`ORCHESTRATOR` 配置不再存在。纯策略（`CommandPolicy`、`select_visible_tools`、`needs_approval`、`build_system_prompt`）保留为纯函数并在节点/包装器内调用。
2. **单用户本地 + 预留 principal**：默认 principal 为 `settings.local_principal = "local"`，无签名校验、无委派令牌；`isolation` / `ModelRegistry` / 会话库仍按 principal 维度组织，后续接认证只需替换 `server/local_principal.py`。
3. **审批只保留 approve / reject**：dbx SQL 的"减少审批"整体删除；若将来需要，按 `guardrails/approval.py` 的 `needs_approval` 扩展点新增判定，而不是恢复中间件。
4. **隐式 Skill 删除**：`skills/implicit.py` 与工具异常自动加载属于对账业务；保留显式 `/skill` 与 `/help`、`/compact`。
5. **节点缓存只挂 model 节点**：与源实现一致；`cache_enabled` 默认关闭，`memory` / `sqlite` 两种后端。
6. **上下文压缩、自定义模型、后台命令、保留与配额全部迁移**（用户已确认）。
7. **包名 `fiagent`**：所有 `from agent...` 机械改为 `from fiagent...`；数据目录统一 `.fiagent`。
8. **不初始化 git 仓库、不写 CI 配置**：除非后续明确要求。
9. **源项目只读**：所有操作只在 `d:\fiAgent` 内进行，`d:\flashAgent` 仅 `Read` / `Copy-Item` 源文件。

## 六、验证

按顺序执行，全部通过才算迁移完成：

```powershell
# 1. 依赖与静态导入
uv sync
uv run python -c "import fiagent, server.app"

# 2. 全量检查（pytest + 工具选择回归 + 假模型冒烟）
uv run python scripts/check_all.py

# 3. 分域测试
uv run pytest tests/agent tests/tools tests/approval
uv run pytest tests/skills tests/mcp tests/compaction
uv run pytest tests/server

# 4. Web 端到端（假模型）
uv run python scripts/run_web.py
# 另开终端：
curl.exe -s http://127.0.0.1:8000/api/health
curl.exe -s -X POST http://127.0.0.1:8000/api/sessions
# 用返回的 thread_id 发一条 /api/chat，确认 SSE 含 step/token/done

# 5. 前端
cd frontend; npm install; npm run build
```

人工验收清单：

- 一次只读任务（`file_view` / `text_search`）走完 `prepare → model → tools → prepare → model → END`。
- 一次删除类 shell 调用触发 `approval_required`；批准后继续，拒绝后本轮结束且历史里 `tool_call` / `tool_result` 成对。
- `ask_user` 触发 `question_required`；提交答案后恢复执行，`answered_calls` 短路生效。
- `/review <文件>` 命中 Skill，SSE 先发 `skill` 事件，历史恢复后显示原始输入。
- 关闭 `cache_enabled` 与打开时，同一输入第二次请求的 `model` 节点命中/未命中符合预期。
- 上下文超过阈值时出现 `compaction` 事件，`/compact` 可手动触发。
- 刷新页面后会话历史、挂起审批、挂起提问均可恢复。
