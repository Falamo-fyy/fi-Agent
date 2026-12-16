/** 前后端共享的数据形态（与 server/app.py、server/runner.py 的契约保持一致）。 */

export type MessageRole = 'user' | 'assistant' | 'tool'

/** 每轮模型与输出性能：``done.stats`` 与历史消息上的 ``stats`` 同一形态。 */
export interface TurnStats {
  /** 该轮最终回答对应的消息 id（历史恢复按它回填这一行） */
  message_id: string
  /** 模型展示名，如 deepseek-chat */
  model: string
  /** 输出 token 数（含思考内容） */
  output_tokens: number
  /** output_tokens 是否为按字符数折算的估算值 */
  estimated: boolean
  /** 首字延迟（毫秒） */
  first_token_ms: number
  /** 生成时长（毫秒，只算模型产出时段，不含工具执行） */
  generation_ms: number
  /** 生成速度（token/秒） */
  tokens_per_second: number
}

/** 历史恢复接口返回的消息（GET /api/sessions/{id}/messages）。 */
export interface SerializedMessage {
  role: MessageRole
  content: string
  /** 模型思考链（仅支持扩展思考的模型会有）。 */
  reasoning?: string
  tool_calls?: { id: string; name: string; args: Record<string, unknown> }[]
  name?: string
  tool_call_id?: string
  is_error?: boolean
  /** 该轮模型与输出速度（只在最终回答那条助手消息上有）。 */
  stats?: TurnStats
}

/** 待审批动作（approval_required 事件 / pending_approval 字段）。 */
export interface ApprovalRequest {
  name: string
  args: Record<string, unknown>
  description: string
}

/** 提问的一个候选项；value 是回填给模型的取值。 */
export interface QuestionOption {
  value: string
  label: string
  description: string
}

/** 一道待回答的问题。 */
export interface QuestionSpec {
  id: string
  question: string
  description: string
  options: QuestionOption[]
  multi_select: boolean
  allow_custom: boolean
  required: boolean
  placeholder: string
}

/** 一次 ask_user 调用对应的提问请求。 */
export interface QuestionRequest {
  tool_call_id: string
  purpose: string
  questions: QuestionSpec[]
}

/** 单题答案；skipped 为 true 表示该题未作答。 */
export interface QuestionAnswerItem {
  question_id: string
  selected: string[]
  custom: string
  skipped: boolean
}

/** POST /api/sessions/{id}/answer 的请求体。 */
export interface QuestionAnswerPayload {
  answers: QuestionAnswerItem[]
  skipped: boolean
}

/** GET /api/skills 的一个 Skill（输入框 "/" 候选面板）。 */
export interface SkillInfo {
  name: string
  description: string
  argument_hint: string
  /** 形如 /review <文件或目录> */
  usage: string
}

export interface SkillsResponse {
  enabled: boolean
  skills: SkillInfo[]
}

/** GET /api/skill-admin/packages 的一个目录包（列表不带正文）。 */
export interface SkillPackageSummary {
  name: string
  description: string
  argument_hint: string
  default_arguments: string
  /** 形如 /review <文件或目录> */
  usage: string
  /** 包目录的绝对路径，便于定位 */
  path: string
  /** SKILL.md 的绝对路径 */
  skill_file: string
  /** references/ 下的文件名（不含目录前缀） */
  references: string[]
}

/** GET /api/skill-admin/packages/{name}：编辑回填用，带正文。 */
export interface SkillPackageDetail extends SkillPackageSummary {
  instruction: string
}

/** POST/PUT /api/skill-admin/packages 的请求体。 */
export interface SkillPackagePayload {
  name: string
  description: string
  instruction: string
  argument_hint?: string
  default_arguments?: string
}

export interface SkillPackagesResponse {
  packages_root: string
  packages: SkillPackageSummary[]
  runtime: {
    package_count: number
    effective_count: number
    package_names: string[]
  }
  /** 部署级 SKILL_ENABLED；关闭时斜杠命令不解析 */
  deployment_enabled: boolean
}

/** 单个 MCP server 的运行态。 */
export interface McpServerRuntime {
  name: string
  transport: string
  /** 调用前是否需要人工审批 */
  approval: boolean
  approval_exclude: string[]
  retry: boolean
  retry_tools: string[]
  retry_exclude: string[]
  /** 工具是否已注册进运行时 */
  registered: boolean
  connection_state: string
  generation: number
  tool_count: number
  error: string | null
}

export interface McpRuntimeInfo {
  enabled: boolean
  servers: McpServerRuntime[]
  registered_count: number
  tool_count: number
}

/** GET/PUT /api/mcp-servers：配置原文 + 运行态。 */
export interface McpConfigResponse {
  path: string
  config: Record<string, unknown>
  runtime: McpRuntimeInfo
  /** 部署级 MCP_ENABLED，与文档级 enabled 是两层开关 */
  deployment_enabled: boolean
}

/** SSE 事件（POST /api/chat 与 /approval 的 data 行）。 */
export type AgentEvent =
  | { type: 'step'; id: string }
  | { type: 'reasoning'; content: string }
  | { type: 'token'; content: string }
  | { type: 'tool_call'; id: string; name: string; args: Record<string, unknown> }
  | { type: 'tool_result'; id: string; name: string; content: string; is_error: boolean }
  | { type: 'approval_required'; requests: ApprovalRequest[] }
  | { type: 'question_required'; requests: QuestionRequest[] }
  | { type: 'done'; content: string; truncated?: boolean; stats?: TurnStats }
  /** 本轮被用户中断（正常结束，不是故障） */
  | { type: 'aborted'; message: string }
  | { type: 'error'; message: string }
  /** 本轮命中 Skill：由 /api/chat 在启动 Agent 前发出 */
  | { type: 'skill'; name: string; description: string; arguments: string }
  /** /help 的清单响应：不启动 Agent */
  | { type: 'skill_list'; skills: SkillInfo[] }
  /** 上下文压缩（自动 / /compact / overflow 补救）：一条事件对应一次尝试 */
  | CompactionEvent

/** 压缩事件：status=skipped 时后端不下发，前端只需处理 compacted / failed。 */
export interface CompactionEvent {
  type: 'compaction'
  status: 'compacted' | 'skipped' | 'failed'
  trigger: 'auto' | 'manual' | 'overflow'
  reason: string
  tokens_before: number
  tokens_after: number
  summarized_messages: number
  kept_messages: number
  level: number
  attempts: number
  message?: string
}

export interface SessionInfo {
  id: string
  title: string
  created_at: number
  updated_at: number
}

/** 后台命令（GET /api/sessions/{id}/processes 的一项）。 */
export interface BackgroundProcessInfo {
  pid: number
  command: string
  /** 启动时间（Unix 秒） */
  started_at: number
  running: boolean
  /** 输出日志在工作区内的相对路径 */
  log: string
}

/** 可选模型（GET /api/models 的一项）。 */
export interface ModelOption {
  /** 传给 /api/chat 的模型 id，形如 provider:model_name 或 custom:xxx */
  id: string
  /** 下拉框展示名（内置模型去掉 provider 前缀；自定义模型用用户填的名称） */
  label: string
  /** 是否为「设置模型」创建的自定义模型 */
  custom?: boolean
  provider?: string
  model_name?: string
  /** 上下文窗口（tokens）；null / 缺省表示未指定 */
  context_length?: number | null
  /** 单次回复的最大输出长度（tokens）；null / 缺省表示未指定（沿用全局或厂商默认） */
  max_tokens?: number | null
  base_url?: string
  /** 服务端是否已保存该模型的 API Key（响应永不返回密钥明文） */
  has_api_key?: boolean
}

/** 可选的 API 格式（下拉框数据源来自后端注册表）。 */
export interface ModelFormat {
  id: string
  label: string
}

/** GET /api/models 的响应。 */
export interface ModelsResponse {
  models: ModelOption[]
  /** 默认模型 id（= 配置里的 MODEL） */
  default: string
  providers?: ModelFormat[]
}

/** POST/PUT /api/model-profiles 的请求体。 */
export interface ModelProfilePayload {
  label: string
  provider: string
  model_name: string
  /** 上下文窗口（tokens）；null 表示不指定，沿用厂商默认 */
  context_length: number | null
  /** 单次回复的最大输出长度（tokens）；null 表示不指定，沿用全局或厂商默认 */
  max_tokens: number | null
  base_url: string
  /** 空字符串在新增时表示使用服务端环境变量，在修改时表示保留原值 */
  api_key: string
}

/** 自定义模型的脱敏响应。 */
export interface ModelProfile extends Omit<ModelProfilePayload, 'api_key'> {
  id: string
  has_api_key: boolean
}

export interface HistoryResponse {
  thread_id: string
  messages: SerializedMessage[]
  pending_approval: ApprovalRequest[]
  pending_questions: QuestionRequest[]
  /** 历史不可读时的说明（例如尚未配置模型凭据）；此时 messages 为空 */
  notice?: string
}

/** GET /api/workspace/tree 的节点：path 是相对工作目录根的 POSIX 路径。 */
export interface WorkspaceNode {
  name: string
  path: string
  type: 'file' | 'dir'
  size?: number
  children?: WorkspaceNode[]
  /** 触到深度上限、下面还有内容时为 true。 */
  has_more?: boolean
}

export interface WorkspaceTree extends WorkspaceNode {
  /** 工作目录绝对路径（仅用于展示）。 */
  absolute: string
  /** 深度 / 节点数触顶，树不完整。 */
  truncated: boolean
  total_nodes: number
}

/** GET /api/workspace/file 的响应；binary / too_large 时 content 为空、看 message。 */
export interface WorkspaceFile {
  path: string
  name: string
  kind: 'file' | 'binary' | 'too_large'
  content: string
  size: number
  total_lines: number
  returned_lines: number
  truncated: boolean
  message: string
}

/** GET /api/tools 的一个参数（与 @tool 的函数签名对应）。 */
export interface ToolArg {
  name: string
  type: string
  required: boolean
  description: string
  /** 序列化后的默认值（有值即代表该参数可选）。 */
  default: string | null
  enum: string[] | null
}

/** GET /api/tools 的一个工具定义（右侧抽屉「工具」面板）。 */
export interface AgentTool {
  name: string
  description: string
  /** 是否在当前配置下装配给 Agent（由 TOOL_ENABLE_* 决定）。 */
  enabled: boolean
  /** 对应的配置键；未登记开关的新工具为 null。 */
  config_key: string | null
  args: ToolArg[]
}

export interface ToolsResponse {
  tools: AgentTool[]
  total_count: number
  enabled_count: number
  /** 是否启用「按用户意图动态收窄可见工具」的策略。 */
  policy_enabled: boolean
}

export type ChatKind =
  | 'user'
  | 'assistant'
  | 'thought'
  | 'approval'
  | 'question'
  | 'error'
  | 'skill'
  | 'compaction'

/** 思维链里的一次工具调用（渲染成 ThoughtChain.Item）。 */
export interface ChatTool {
  /** 前端唯一 key */
  id: string
  /** 模型侧的工具调用 id（tool_result 按它回填） */
  callId: string
  name: string
  args: Record<string, unknown>
  status: 'running' | 'done'
  result?: string
  isError?: boolean
}

/** 思维链上的一个节点 = 一次模型调用（推理正文 + 该次发起的工具调用）。 */
export interface ThoughtNode {
  id: string
  /** 推理正文（reasoning 事件） */
  text: string
  /** 调工具前的过渡文字（同一模型调用里的 content，官方示例里的 Text 行） */
  note?: string
  tools: ChatTool[]
}

/** 前端渲染用的对话条目（比后端消息多了思维链与审批卡片）。 */
export interface ChatItem {
  id: string
  kind: ChatKind
  /** user / assistant / error 的文本 */
  content?: string
  /** 是否仍在流式输出（助手气泡 / 思维链） */
  streaming?: boolean
  /** 思维链的节点列表（仅 kind === 'thought'，一次运行一条链） */
  nodes?: ThoughtNode[]
  /** 审批卡片 */
  requests?: ApprovalRequest[]
  /** 提问卡片 */
  questions?: QuestionRequest[]
  state?: 'pending' | 'approved' | 'rejected' | 'running' | 'answered' | 'skipped'
  /** 错误卡片 */
  message?: string
  /** Skill 卡片：kind === 'skill' 时，命中 Skill 与 /help 清单共用此条目 */
  skill?: { name: string; description: string; arguments: string; auto?: boolean }
  skills?: SkillInfo[]
  /** 压缩提示：kind === 'compaction' 时的载荷 */
  compaction?: Omit<CompactionEvent, 'type'>
  /** 该轮模型与输出速度（assistant 气泡底部的 meta 行） */
  stats?: TurnStats
}

/** ---------------------------------------------------------------- 轨迹 */
export type TraceKind =
  | 'system'
  | 'user'
  | 'context'
  | 'compacted'
  | 'message'
  | 'tool'
  | 'subtool'
  | 'approval'

/** 一轮对话的轨迹投影。 */
export interface TraceTurn {
  thread_id: string
  turn_id: string
  turn_index: number
  status: 'running' | 'waiting' | 'done' | 'error' | 'aborted' | string
  started_at: number
  ended_at?: number | null
  model: string
  user_preview: string
  error_code: string
  error_message: string
  incomplete: number
}

/** 一条轨迹记录（事件账本的一行）。 */
export interface TraceRecord {
  thread_id: string
  record_id: string
  turn_id: string
  seq: number
  kind: TraceKind | string
  step_index?: number | null
  attempt?: number | null
  status: string
  label: string
  summary: string
  model: string
  tool_name: string
  call_id: string
  parent_id: string
  started_at?: number | null
  ended_at?: number | null
  ttft_ms?: number | null
  duration_ms?: number | null
  input_tokens?: number | null
  cache_read_tokens?: number | null
  cache_write_tokens?: number | null
  output_tokens?: number | null
  reasoning_tokens?: number | null
  usage_estimated: number
  finish_reason: string
  error_code: string
  error_message: string
  raw_ref: string
}

/** 记录的一个 part 的元信息（正文按需加载）。 */
export interface TracePartMeta {
  part: string
  content_type: string
  original_bytes: number
  truncated: number
  sha256: string
  chars: number
}

export interface TraceRecordDetail extends TraceRecord {
  parts: TracePartMeta[]
}

/** 采集器运行态（队列 / 丢弃 / 写入统计）。 */
export interface TraceCapture {
  enabled: boolean
  queued: number
  dropped: number
  written: number
  errors: number
  part_max_bytes: number
}

/** GET /api/sessions/{id}/trace 的响应。 */
export interface TracePage {
  thread_id: string
  turns: TraceTurn[]
  records: TraceRecord[]
  has_more_before: boolean
  max_seq: number
  running: boolean
  capture: TraceCapture
}

export interface TracePartContent {
  thread_id: string
  record_id: string
  part: string
  content: string
  content_type: string
  original_bytes: number
  truncated: boolean
  sha256: string
}

export interface TraceSessionSearch {
  thread_id: string
  query: string
  record_ids: string[]
}

export interface TraceQuery {
  before_seq?: number
  after_seq?: number
  limit?: number
}
