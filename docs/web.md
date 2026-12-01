# Web 服务与前端契约

后端是 FastAPI + SSE（`server/`），前端是 Vue 3 + Vite + Ant Design X（`frontend/`）。
后端不引入新的模型接入点或工具实现，装配复用 `fiagent.orchestration.factory.build_agent`。

## 启动

```bash
uv sync --group web
uv run python scripts/run_web.py          # 127.0.0.1:8000
cd frontend && npm run dev                # 5173，/api 代理到 8000
```

生产：`npm run build` 后只启动后端，`frontend/dist` 存在时自动静态托管。

## 身份模型

单用户本地部署：`LocalPrincipalMiddleware` 把 `LOCAL_PRINCIPAL`（默认 `local`）写进请求状态，
路由只从那里取 principal。浏览器不携带任何用户标识。

接入认证时新增一个中间件，在校验通过后写 `scope["state"]["agent_principal"]`，
并在 `server/app.py` 里替换本中间件；路由、会话库与状态目录都不需要改动。

## REST 接口

| 方法 | 路径 | 作用 |
| --- | --- | --- |
| GET | `/api/health` | 存活探测 |
| GET | `/api/models` | 内置 + 自定义模型清单 |
| POST/PUT/DELETE | `/api/model-profiles[/{id}]` | 自定义模型增删改（密钥只写不回显） |
| GET | `/api/tools` | 工具清单（名称、说明、参数 schema、启用状态、来源） |
| GET | `/api/skills` | 斜杠命令清单（输入框候选） |
| GET/POST/PUT/DELETE | `/api/skill-admin/packages[/{name}]` | 目录包管理，保存即热应用 |
| GET/PUT | `/api/mcp-servers` | MCP 配置读写与热应用 |
| GET | `/api/workspace/tree` | 工作区文件树（只读） |
| GET | `/api/workspace/file?path=` | 文件预览（带边界与敏感文件校验） |
| GET/POST | `/api/sessions` | 会话列表 / 新建 |
| PATCH/DELETE | `/api/sessions/{id}` | 重命名 / 删除（连同 checkpoint） |
| GET | `/api/sessions/{id}/messages` | 历史消息 + 挂起审批 / 提问 |
| POST | `/api/chat` | 提问，SSE 流式返回 |
| POST | `/api/sessions/{id}/approval` | 提交审批决策并恢复执行 |
| POST | `/api/sessions/{id}/answer` | 提交提问答案并恢复执行 |
| POST | `/api/sessions/{id}/stop` | 中断当前一轮 |
| GET | `/api/sessions/{id}/processes` | 该会话的后台命令 |
| POST | `/api/sessions/{id}/processes/{pid}/stop` | 结束后台命令 |

## SSE 事件

每行 `data: {json}`，事件之间空行分隔。

| 事件 | 载荷 | 语义 |
| --- | --- | --- |
| `step` | `{id}` | 一次模型调用开始；工具执行后再出现即为下一轮 |
| `reasoning` | `{content}` | 思考链增量（支持扩展思考的模型） |
| `token` | `{content}` | 回答增量 |
| `tool_call` | `{id, name, args}` | 模型发起工具调用 |
| `tool_result` | `{id, name, content, is_error}` | 工具执行完毕（内容已截断） |
| `approval_required` | `{requests: [{name, args, description}]}` | 危险操作挂起 |
| `question_required` | `{requests: [{tool_call_id, purpose, questions}]}` | 缺少参数 / 存在歧义 |
| `skill` | `{name, description, arguments}` | 本轮通过 `/name` 加载了 Skill |
| `skill_list` | `{skills}` | `/help` 清单（不启动 Agent） |
| `compaction` | `{status, trigger, ...}` | 上下文已压缩 / 压缩失败 |
| `done` | `{content, truncated?, recovered_from?}` | 本轮结束 |
| `aborted` | `{message}` | 用户中断（不是故障） |
| `error` | `{message}` | 运行失败 |

`skill` / `skill_list` 由 `/api/chat` 在启动 Agent 前产生；`approval_required`、
`question_required` 是终态事件，恢复走各自端点。

## 恢复语义

- `POST /approval` 的恢复值会被重放节点里第一个 `interrupt()` 消费，因此端点先校验
  当前挂起的是审批还是提问，错序返回 409；
- 提问的答案在服务端按 checkpoint 里读回的问题定义校验，客户端回传的题目与候选项
  一律不信任；
- 同一会话串行：上一轮未退出时新消息返回 409；
- `stop` 会停模型流、强杀前台命令，并等这一轮真正收尾（超时返回 `finished=false`）。

## 前端要点

- `src/api.ts`：REST 封装 + SSE 解析（`ReadableStream`，无额外依赖）；
- `src/composables/useChat.ts`：事件 → 对话条目（思维链、工具卡片、审批 / 提问卡片）；
- `src/components/chat/ApprovalCard.vue`、`QuestionCard.vue`：两类中断的交互；
- `src/components/workspace/`：文件、工具、Skill、MCP、后台命令五个面板。
  抽屉只负责「开关 + 面板注册表」，新增面板只需在 `WorkspaceDrawer.vue` 的
  `panels` 数组登记一行；
- Skill 面板走 `/api/skill-admin/packages`（列表 / 新建 / 编辑 / 删除，保存即热应用），
  MCP 面板走 `/api/mcp-servers`（运行态只读 + 整份 JSON 编辑，保存前先校验）。
