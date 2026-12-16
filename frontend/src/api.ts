/** REST 封装 + SSE 事件流解析（标准 fetch + ReadableStream，无额外依赖）。 */

import type {
  AgentEvent,
  BackgroundProcessInfo,
  HistoryResponse,
  ModelProfile,
  ModelProfilePayload,
  ModelsResponse,
  SessionInfo,
  SkillPackageDetail,
  SkillPackagePayload,
  SkillPackagesResponse,
  SkillsResponse,
  ToolsResponse,
  McpConfigResponse,
  TracePage,
  TracePartContent,
  TraceQuery,
  TraceRecordDetail,
  TraceSessionSearch,
  WorkspaceFile,
  WorkspaceTree,
} from './types'

/**
 * 单用户本地部署：身份由服务端配置固定注入，浏览器不携带任何用户标识。
 * 接入真实认证后，改由服务端从登录态注入 principal，前端同样无需改动。
 */

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
  })
  if (!response.ok) {
    let detail = `HTTP ${response.status}`
    try {
      const data = (await response.json()) as { detail?: string }
      if (data.detail) detail = data.detail
    } catch {
      // 忽略非 JSON 错误体
    }
    throw new Error(detail)
  }
  return (await response.json()) as T
}

/** 拼查询串：跳过 undefined / null / 空串，保持调用方写法简单。 */
function queryString(params: object): string {
  const search = new URLSearchParams()
  for (const [key, value] of Object.entries(params as Record<string, unknown>)) {
    if (value === undefined || value === null || value === '') continue
    search.set(key, String(value))
  }
  const text = search.toString()
  return text ? `?${text}` : ''
}

export const api = {
  health: () => request<{ status: string; model: string }>('/api/health'),
  models: () => request<ModelsResponse>('/api/models'),

  // 下拉框「设置模型」：密钥只写入服务端，响应中不含 api_key。
  createModelProfile: (payload: ModelProfilePayload) =>
    request<ModelProfile>('/api/model-profiles', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  updateModelProfile: (id: string, payload: ModelProfilePayload) =>
    request<ModelProfile>(`/api/model-profiles/${encodeURIComponent(id)}`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),
  deleteModelProfile: (id: string) =>
    request<{ removed: boolean }>(`/api/model-profiles/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),

  listSessions: () => request<SessionInfo[]>('/api/sessions'),
  createSession: () => request<SessionInfo>('/api/sessions', { method: 'POST' }),
  deleteSession: (id: string) =>
    request<{ removed: boolean }>(`/api/sessions/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  history: (id: string) =>
    request<HistoryResponse>(`/api/sessions/${encodeURIComponent(id)}/messages`),

  // 中断本轮：服务端停模型流、强杀正在执行的前台命令，并等它收尾后返回。
  // 只 abort 浏览器侧的流不够——Agent 仍在服务端继续跑（工具副作用照旧发生）。
  stopSession: (id: string) =>
    request<{ cancelled: boolean; finished: boolean }>(
      `/api/sessions/${encodeURIComponent(id)}/stop`,
      { method: 'POST' },
    ),

  // 后台命令：会话级清单与主动结束（进程树连同子孙一起结束）。
  processes: (id: string) =>
    request<BackgroundProcessInfo[]>(`/api/sessions/${encodeURIComponent(id)}/processes`),
  stopProcess: (id: string, pid: number) =>
    request<{ stopped: boolean; pid: number }>(
      `/api/sessions/${encodeURIComponent(id)}/processes/${pid}/stop`,
      { method: 'POST' },
    ),

  // 右侧工作区抽屉：只读浏览工作目录，路径由后端统一做边界校验。
  workspaceTree: () => request<WorkspaceTree>('/api/workspace/tree'),
  workspaceFile: (path: string) =>
    request<WorkspaceFile>(`/api/workspace/file?path=${encodeURIComponent(path)}`),

  // 工作区「工具」面板：当前 Agent 装配的工具清单（含参数 schema 与启用状态）。
  agentTools: () => request<ToolsResponse>('/api/tools'),

  // 斜杠命令：输入框 "/" 候选面板的数据源。
  skills: () => request<SkillsResponse>('/api/skills'),

  // 工作区「Skill」面板：目录包清单与增删改（保存即热应用）。
  skillPackages: () => request<SkillPackagesResponse>('/api/skill-admin/packages'),
  skillPackage: (name: string) =>
    request<SkillPackageDetail>(
      `/api/skill-admin/packages/${encodeURIComponent(name)}`,
    ),
  createSkillPackage: (payload: SkillPackagePayload) =>
    request<SkillPackagesResponse>('/api/skill-admin/packages', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  updateSkillPackage: (name: string, payload: SkillPackagePayload) =>
    request<SkillPackagesResponse>(
      `/api/skill-admin/packages/${encodeURIComponent(name)}`,
      { method: 'PUT', body: JSON.stringify(payload) },
    ),
  deleteSkillPackage: (name: string) =>
    request<SkillPackagesResponse>(
      `/api/skill-admin/packages/${encodeURIComponent(name)}`,
      { method: 'DELETE' },
    ),

  // 工作区「MCP」面板：配置原文 + 运行态，保存后热应用。
  mcpServers: () => request<McpConfigResponse>('/api/mcp-servers'),
  saveMcpServers: (document: Record<string, unknown>) =>
    request<McpConfigResponse>('/api/mcp-servers', {
      method: 'PUT',
      body: JSON.stringify(document),
    }),

  // 会话轨迹：before_seq 向前补页，after_seq 增量跟随；大 payload 走 part 接口按需加载。
  trace: (id: string, params: TraceQuery = {}) =>
    request<TracePage>(`/api/sessions/${encodeURIComponent(id)}/trace${queryString(params)}`),
  traceRecord: (id: string, recordId: string) =>
    request<TraceRecordDetail>(
      `/api/sessions/${encodeURIComponent(id)}/trace/records/${encodeURIComponent(recordId)}`,
    ),
  tracePart: (id: string, recordId: string, part: string) =>
    request<TracePartContent>(
      `/api/sessions/${encodeURIComponent(id)}/trace/records/${encodeURIComponent(recordId)}` +
        `/parts/${encodeURIComponent(part)}`,
    ),
  traceSearch: (id: string, q: string) =>
    request<TraceSessionSearch>(
      `/api/sessions/${encodeURIComponent(id)}/trace/search${queryString({ q })}`,
    ),
}

/**
 * 消费后端 SSE 事件流。
 *
 * 后端每行 ``data: {json}``、事件间以空行分隔；这里按空行切分并逐条回调，
 * 支持 AbortSignal 中途取消（切换会话 / 停止生成）。
 */
export async function streamAgent(
  path: string,
  body: unknown,
  onEvent: (event: AgentEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
  if (!response.ok || !response.body) {
    let detail = `HTTP ${response.status}`
    try {
      const data = (await response.json()) as { detail?: string }
      if (data.detail) detail = data.detail
    } catch {
      // 忽略非 JSON 错误体
    }
    throw new Error(detail)
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  const flush = (chunk: string) => {
    for (const line of chunk.split('\n')) {
      const trimmed = line.trim()
      if (!trimmed.startsWith('data:')) continue
      const payload = trimmed.slice(5).trim()
      if (!payload) continue
      try {
        onEvent(JSON.parse(payload) as AgentEvent)
      } catch {
        // 单个坏帧不影响整条流
      }
    }
  }

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    let boundary = buffer.indexOf('\n\n')
    while (boundary >= 0) {
      flush(buffer.slice(0, boundary))
      buffer = buffer.slice(boundary + 2)
      boundary = buffer.indexOf('\n\n')
    }
  }
  if (buffer.trim()) flush(buffer)
}
