/** 对话状态：把 SSE 事件流折叠成可渲染的 ChatItem 列表（思考链 / 工具卡片 / 审批卡片）。 */

import { computed, ref } from 'vue'
import { api, streamAgent } from '../api'
import type {
  AgentEvent,
  ApprovalRequest,
  ChatItem,
  ChatTool,
  QuestionAnswerPayload,
  QuestionRequest,
  SerializedMessage,
  ThoughtNode,
} from '../types'

let seq = 0
const uid = (prefix: string) => `${prefix}-${Date.now()}-${seq++}`

/** 一轮 SSE 的结束方式：正常收尾 / 请求失败 / 用户主动中断。 */
type RunOutcome = 'done' | 'failed' | 'aborted'

export function useChat(getThreadId: () => string, onActivity: () => void) {
  const items = ref<ChatItem[]>([])
  const busy = ref(false)
  const errorText = ref('')
  let controller: AbortController | null = null
  /** 正在跑的这一轮属于哪个会话：停止时必须停服务端那一轮，而不是"当前选中"的。 */
  let runningThreadId: string | null = null

  /** 当前挂起中的审批卡片（没有则 undefined）。 */
  const pendingApproval = computed(() => {
    for (let i = items.value.length - 1; i >= 0; i -= 1) {
      const item = items.value[i]
      if (item.kind === 'approval' && item.state === 'pending') return item
    }
    return undefined
  })

  /** 当前挂起中的提问卡片（没有则 undefined）。 */
  const pendingQuestion = computed(() => {
    for (let i = items.value.length - 1; i >= 0; i -= 1) {
      const item = items.value[i]
      if (item.kind === 'question' && item.state === 'pending') return item
    }
    return undefined
  })

  /** 取当前仍在流式输出的助手气泡；没有就新开一个。 */
  function openAssistant(): ChatItem {
    const last = items.value[items.value.length - 1]
    if (last && last.kind === 'assistant' && last.streaming) return last
    const item: ChatItem = { id: uid('ai'), kind: 'assistant', content: '', streaming: true }
    items.value.push(item)
    return item
  }

  /** 关闭当前助手气泡；空内容的气泡直接移除，避免空气泡残留。 */
  function closeAssistant() {
    for (let i = items.value.length - 1; i >= 0; i -= 1) {
      const item = items.value[i]
      if (item.kind === 'assistant' && item.streaming) {
        item.streaming = false
        if (!item.content?.trim()) items.value.splice(i, 1)
        return
      }
    }
  }

  /**
   * 当前运行的思维链：一次运行只有一条链，链上每个节点对应一次模型调用
   * （推理正文 + 该次发起的工具调用），节点之间由官方连接线串联。
   * 链收尾后如果没有别的条目插进来（末尾仍是它自己），可以重新打开继续追加。
   */
  function openThought(): ChatItem {
    const last = items.value[items.value.length - 1]
    if (last && last.kind === 'thought') {
      // 已收尾的链（token / 审批事件会先 closeThought）重新接上新的模型调用时，
      // 必须把 streaming 标志打开：否则该链按「已结束」渲染，新节点不会显示
      // loading，链也会在下一个事件前一直处于静止外观。
      last.streaming = true
      return last
    }
    const item: ChatItem = { id: uid('think'), kind: 'thought', streaming: true, nodes: [] }
    items.value.push(item)
    return item
  }

  /**
   * 思维链的当前节点。节点边界由后端 ``step`` 事件显式给出（一次模型调用一个
   * 节点），这里只做兜底：没有 step 时（旧事件流 / 非流式模型）沿用最后一个节点，
   * 没有节点才新建。
   */
  function currentNode(thought: ChatItem): ThoughtNode {
    const nodes = thought.nodes ?? []
    const node = nodes[nodes.length - 1]
    if (node) return node
    const fresh: ThoughtNode = { id: uid('node'), text: '', tools: [] }
    thought.nodes = [fresh]
    return fresh
  }

  /** 结束思维链；整条链既没有推理也没有工具的空链直接移除。
   *
   * 这里遍历全部条目而不是只处理最后一条：正常流程一轮只有一条活跃链，
   * 但若上一轮在中途被打断（abort / 报错），残留的 streaming 链不会再有人
   * 关它，界面上会一直停在「正在思考…」。统一收尾可以避免这种悬挂状态。
   */
  function closeThought() {
    for (let i = items.value.length - 1; i >= 0; i -= 1) {
      const item = items.value[i]
      if (item.kind !== 'thought' || !item.streaming) continue
      item.streaming = false
      const empty = (item.nodes ?? []).every((node) => !node.text.trim() && !node.tools.length)
      if (empty) items.value.splice(i, 1)
    }
  }

  /** 按工具调用 id 找到所在工具条目（思维链各节点里查找）。 */
  function findTool(callId: string): ChatTool | undefined {
    for (let i = items.value.length - 1; i >= 0; i -= 1) {
      const thought = items.value[i]
      if (thought.kind !== 'thought') continue
      for (const node of thought.nodes ?? []) {
        const tool = node.tools.find((entry) => entry.callId === callId)
        if (tool) return tool
      }
    }
    return undefined
  }

  function applyEvent(event: AgentEvent) {
    switch (event.type) {
      case 'step': {
        // 一次模型调用 = 思维链一个节点；上一步的过渡文字（若还是气泡）先收掉
        closeAssistant()
        const thought = openThought()
        thought.nodes = [...(thought.nodes ?? []), { id: uid('node'), text: '', tools: [] }]
        break
      }
      case 'reasoning': {
        closeAssistant()
        currentNode(openThought()).text += event.content
        break
      }
      case 'token': {
        closeThought()
        const ai = openAssistant()
        ai.content = (ai.content ?? '') + event.content
        break
      }
      case 'tool_call': {
        const tool: ChatTool = {
          id: uid('tool'),
          callId: event.id,
          name: event.name,
          args: event.args,
          status: 'running',
        }
        // 「先说话再调工具」：气泡里的过渡文字属于同一次模型调用，
        // 并回思维链节点（官方示例里工具条目之间的 Text 行），链保持连续
        const last = items.value[items.value.length - 1]
        const prev = items.value[items.value.length - 2]
        const trailing = last?.kind === 'assistant' && last.content?.trim()
        closeAssistant()
        if (trailing && prev?.kind === 'thought') {
          const node = currentNode(prev)
          node.note = last.content
          items.value.pop()
          prev.streaming = true
          currentNode(prev).tools.push(tool)
        } else if (trailing) {
          // 还没有链（本轮开口就是文字）：气泡原位变成链的第一个节点
          const chain: ChatItem = { id: uid('think'), kind: 'thought', streaming: true, nodes: [] }
          chain.nodes!.push({ id: uid('node'), text: '', note: last.content, tools: [tool] })
          items.value.splice(items.value.length - 1, 1, chain)
        } else {
          currentNode(openThought()).tools.push(tool)
        }
        break
      }
      case 'tool_result': {
        const tool = findTool(event.id)
        if (tool) {
          tool.result = event.content
          tool.isError = event.is_error
          tool.status = 'done'
        }
        break
      }
      case 'approval_required': {
        closeThought()
        closeAssistant()
        items.value.push({
          id: uid('approval'),
          kind: 'approval',
          requests: event.requests,
          state: 'pending',
        })
        break
      }
      case 'question_required': {
        closeThought()
        closeAssistant()
        items.value.push({
          id: uid('question'),
          kind: 'question',
          questions: event.requests,
          state: 'pending',
        })
        break
      }
      case 'done': {
        closeThought()
        const ai = [...items.value].reverse().find((item) => item.kind === 'assistant' && item.streaming)
        if (ai) {
          if (event.content) ai.content = event.content
          if (event.stats) ai.stats = event.stats
          ai.streaming = false
        } else if (event.content) {
          items.value.push({
            id: uid('ai'),
            kind: 'assistant',
            content: event.content,
            streaming: false,
            stats: event.stats,
          })
        }
        closeAssistant()
        // 本轮没有完整正文（被输出上限截断 / 模型返回空）：显式说明，不能拿历史文本顶替
        if (event.truncated || (!event.content?.trim() && !ai?.content?.trim())) {
          items.value.push({
            id: uid('error'),
            kind: 'error',
            message: event.truncated
              ? '本轮的回答被截断：模型在思考阶段用尽了输出长度上限（max_tokens），没有留下正文。可以重试，或把问题拆小后再问。'
              : '本轮没有产出正文（模型返回了空回答）。可以重试或换个问法。'
          })
        }
        break
      }
      case 'aborted': {
        // 用户主动中断（可能是另一个标签页 / 网关触发的停止）：只收尾，不显示成错误。
        closeThought()
        closeAssistant()
        break
      }
      case 'error': {
        closeThought()
        closeAssistant()
        items.value.push({ id: uid('error'), kind: 'error', message: event.message })
        break
      }
      case 'skill': {
        // 斜杠命令在启动 Agent 前由服务端发出，先落一张卡片再接后续事件流。
        closeThought()
        closeAssistant()
        items.value.push({
          id: uid('skill'),
          kind: 'skill',
          skill: {
            name: event.name,
            description: event.description,
            arguments: event.arguments,
          },
        })
        break
      }      case 'skill_list': {
        closeThought()
        closeAssistant()
        items.value.push({ id: uid('skill'), kind: 'skill', skills: event.skills })
        break
      }
      case 'compaction': {
        // 压缩发生在回答之前：先收掉上一轮的气泡 / 思维链，再落一条提示，
        // 让用户知道"模型看到的历史变了"，而不是以为丢消息。
        closeThought()
        closeAssistant()
        items.value.push({
          id: uid('compact'),
          kind: 'compaction',
          compaction: {
            status: event.status,
            trigger: event.trigger,
            reason: event.reason,
            tokens_before: event.tokens_before,
            tokens_after: event.tokens_after,
            summarized_messages: event.summarized_messages,
            kept_messages: event.kept_messages,
            level: event.level,
            attempts: event.attempts,
            message: event.message,
          },
        })
        break
      }
    }
  }

  async function run(path: string, body: unknown, onFailure?: () => void): Promise<RunOutcome> {
    errorText.value = ''
    busy.value = true
    controller?.abort()
    const current = new AbortController()
    controller = current
    runningThreadId = getThreadId()
    let outcome: RunOutcome = 'done'
    try {
      await streamAgent(path, body, applyEvent, current.signal)
    } catch (error) {
      const err = error as Error
      if (err.name === 'AbortError') {
        // 本前端不主动收流：断开只可能来自「停止」或新一轮接管。
        outcome = controller === current ? 'aborted' : 'done'
      } else {
        errorText.value = err.message
        const silent = ['该会话没有挂起的审批请求', '该会话没有挂起的提问请求']
        if (!silent.includes(err.message)) {
          items.value.push({ id: uid('error'), kind: 'error', message: err.message })
        }
        outcome = 'failed'
        onFailure?.()
      }
    } finally {
      busy.value = false
      controller = null
      runningThreadId = null
      closeThought()
      closeAssistant()
      onActivity()
    }
    return outcome
  }

  /**
   * 发送提问。
   *
   * ``model`` 为前端下拉框选中的模型 id；省略时后端用默认模型。
   * 审批恢复不传 model——后端按会话记住的模型继续，界面上中途切换下拉框
   * 不会改变挂起中断所用的模型。
   */
  async function send(prompt: string, model?: string) {
    const text = prompt.trim()
    if (!text || busy.value) return
    const threadId = getThreadId()
    if (!threadId) return
    items.value.push({ id: uid('user'), kind: 'user', content: text })
    const body: { thread_id: string; prompt: string; model?: string } = {
      thread_id: threadId,
      prompt: text,
    }
    if (model) body.model = model
    await run('/api/chat', body)
  }

  /**
   * 对当前挂起的审批做决策（决策作用于本批全部动作）。
   *
   * 只支持批准 / 拒绝两种结果；服务端恢复执行后继续跑本轮。
   */
  async function decide(approved: boolean) {
    const approval = pendingApproval.value
    if (!approval || busy.value) return
    const threadId = getThreadId()
    approval.state = approved ? 'approved' : 'rejected'
    await run(`/api/sessions/${encodeURIComponent(threadId)}/approval`, { approved }, () => {
      approval.state = 'pending'
    })
  }

  /**
   * 提交挂起提问的答案。
   *
   * 提交后卡片进入 running，与助手输出同属一轮：输入区显示「停止」，卡片上也提供
   * 「停止本轮」。正常收尾后移除卡片，失败或被中断则还原成 pending 保留草稿。
   */
  async function answer(payload: QuestionAnswerPayload) {
    const question = pendingQuestion.value
    if (!question || busy.value) return
    const threadId = getThreadId()
    question.state = 'running'
    const outcome = await run(`/api/sessions/${encodeURIComponent(threadId)}/answer`, payload, () => {
      question.state = 'pending'
    })
    if (outcome === 'aborted') {
      question.state = 'pending'
    } else if (outcome === 'done') {
      const index = items.value.findIndex((item) => item.id === question.id)
      if (index >= 0) items.value.splice(index, 1)
    }
  }

  /** 从后端历史重建对话（一次运行一条思维链、每条 assistant 消息一个节点）。 */
  function restore(
    messages: SerializedMessage[],
    pending: ApprovalRequest[],
    pendingQuestions: QuestionRequest[] = [],
  ) {
    controller?.abort()
    controller = null
    const toolIndex = new Map<string, ChatTool>()
    const next: ChatItem[] = []
    let chain: ChatItem | null = null

    for (const message of messages) {
      if (message.role === 'user') {
        chain = null
        next.push({ id: uid('user'), kind: 'user', content: message.content })
      } else if (message.role === 'assistant') {
        const calls = message.tool_calls ?? []
        // 推理 / 工具调用 → 追加为当前思维链的一个节点（连续 assistant 消息共享一条链）
        if (message.reasoning?.trim() || calls.length) {
          if (!chain) {
            chain = { id: uid('think'), kind: 'thought', streaming: false, nodes: [] }
            next.push(chain)
          }
          const tools = calls.map((call) => {
            const tool: ChatTool = {
              id: uid('tool'),
              callId: call.id,
              name: call.name,
              args: call.args,
              status: 'running',
            }
            toolIndex.set(call.id, tool)
            return tool
          })
          // 调工具那次的正文是「过渡文字」，进节点 note（官方示例里的 Text 行）
          chain.nodes!.push({
            id: uid('node'),
            text: message.reasoning ?? '',
            note: calls.length ? message.content : '',
            tools,
          })
        }
        // 最终回答（没有工具调用）→ 助手气泡，链到此断开
        if (!calls.length && message.content.trim()) {
          next.push({
            id: uid('ai'),
            kind: 'assistant',
            content: message.content,
            streaming: false,
            stats: message.stats,
          })
          chain = null
        }
      } else if (message.role === 'tool') {
        const tool = toolIndex.get(message.tool_call_id ?? '')
        if (tool) {
          tool.result = message.content
          tool.isError = message.is_error
          tool.status = 'done'
        }
      }
    }

    if (pending.length) {
      next.push({
        id: uid('approval'),
        kind: 'approval',
        requests: pending,
        state: 'pending',
      })
    }
    if (pendingQuestions.length) {
      next.push({
        id: uid('question'),
        kind: 'question',
        questions: pendingQuestions,
        state: 'pending',
      })
    }
    items.value = next
    errorText.value = ''
  }

  /** 切换会话时清空并加载历史。 */
  async function load(threadId: string) {
    items.value = []
    errorText.value = ''
    if (!threadId) return
    const history = await api.history(threadId)
    restore(
      history.messages,
      history.pending_approval,
      history.pending_questions ?? [],
    )
    if (history.notice) {
      // 未配置模型时历史读不出来：把服务端说明直接展示，引导用户先配模型。
      errorText.value = history.notice
    }
  }

  /**
   * 停止本轮。
   *
   * 只 abort 浏览器侧的流是不够的：Agent 在服务端工作线程里继续跑，模型还在流、
   * 正在执行的命令还会继续产生副作用。所以先请服务端中断（停模型流、强杀子进程），
   * 它在返回前会等这一轮真正收尾；之后再断开本地流。
   */
  async function stop() {
    const active = controller
    if (!active) return
    const threadId = runningThreadId
    try {
      if (threadId) await api.stopSession(threadId)
    } catch {
      // 停止请求失败也要断开本地流，至少让界面恢复可输入
    }
    active.abort()
  }

  return {
    items,
    busy,
    errorText,
    pendingApproval,
    pendingQuestion,
    send,
    decide,
    answer,
    load,
    restore,
    stop,
  }
}
