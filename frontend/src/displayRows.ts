import type { ChatItem, ThoughtNode } from './types'

/** 插在思维链上的卡片：审批卡 / 提问卡 / Skill 卡。index = 插在第几个节点之前。 */
export interface ChainSlot {
  kind: 'approval' | 'question' | 'skill'
  item: ChatItem
  index: number
}

/** 一轮展示项：一段思维链 + 插在链上的卡片。 */
export interface DisplayRow {
  /** 主条目：思维链轮次（kind='thought'）；没有链可挂时是卡片本身 */
  item: ChatItem
  /** 插在思维链里的卡片（按位置升序） */
  cards?: ChainSlot[]
}

/** 节点是否没有任何可展示内容（与 ThoughtCard / useChat 的过滤规则保持一致）。 */
function isBlankNode(node: ThoughtNode): boolean {
  return !node.text.trim() && !node.note?.trim() && !node.tools.length
}

/** 链上的一段节点：记住它来自本轮的第几个思维链条目（算卡片插入位置要用）。 */
interface ChainEntry {
  node: ThoughtNode
  /** 来自本轮的第几个思维链条目 */
  order: number
  /** 流式尾节点：没有内容也要留着，链才有"正在思考"的占位 */
  tail: boolean
}

/**
 * 这个条目能不能作为"链上的一项"。
 *
 * - 审批卡 / 提问卡：都是某一轮中途挂起的，属于那一轮；
 * - Skill 卡（`item.skill`）：本轮加载的 Skill，在 Agent 启动前发出，属于这一轮；
 * - `/help` 的命令清单（`item.skills`）：独立菜单，不属于任何一轮，不进链。
 */
function slotKind(item: ChatItem): ChainSlot['kind'] | undefined {
  if (item.kind === 'approval') return 'approval'
  if (item.kind === 'question') return 'question'
  if (item.kind === 'skill' && item.skill) return 'skill'
  return undefined
}

/**
 * 一轮 = 连续的思维链 / 审批卡 / 提问卡。
 *
 * 事件流顺序（useChat + server/runner.py）：
 *   step → reasoning → tool_call（第 1 段，被审批打断）
 *   → approval_required（先 closeThought，再插审批卡）
 *   → step → tool_call → tool_result（恢复执行，第 2 段）
 *
 * 提问同理：question_required 会先 closeThought 再插提问卡，用户答完后
 * 恢复执行、另起一条链。所以一轮里可能有多张卡、链也被切成多段——它们要按
 * 位置排成一条链，卡插在对应位置，而不是各自成块。
 */
function buildRound(round: ChatItem[]): DisplayRow[] {
  const thoughts = round.filter((item) => item.kind === 'thought')
  const cardItems = round.filter((item) => slotKind(item))

  // 没有链可挂（历史恢复时可能只有审批 / 提问记录）：每张卡各自一行
  if (!thoughts.length) return cardItems.map((item) => ({ item }))

  /** 卡片前面隔了几个思维链条目 */
  const cardOrders: { kind: ChainSlot['kind']; order: number; item: ChatItem }[] = []
  let thoughtOrder = 0
  for (const entry of round) {
    const kind = slotKind(entry)
    if (entry.kind === 'thought') {
      thoughtOrder += 1
      continue
    }
    if (!kind) continue
    cardOrders.push({ kind, order: thoughtOrder, item: entry })
  }

  // 1) 拼接本轮所有链的节点：空节点过滤（流式尾节点保留），并记住来源
  const entries: ChainEntry[] = []
  thoughts.forEach((item, order) => {
    const nodes = item.nodes ?? []
    const isLast = order === thoughts.length - 1
    nodes.forEach((node, nodeIndex) => {
      const blank = isBlankNode(node)
      const tail = isLast && Boolean(item.streaming) && nodeIndex === nodes.length - 1
      if (blank && !tail) return
      entries.push({ node, order, tail })
    })
  })

  // 2) 同一个工具调用可能发两次（中断前"请求"一次、恢复后"执行"一次，callId 相同）：
  //    保留最后一次（带执行结果的那条），否则同一次调用会在链上出现两遍。
  //
  //    只在真的去掉重复调用时才复制节点：复制出来的是普通对象，节点里的推理正文
  //    就失去响应性（流式过程中不再刷新）。被复制的都是中断前那条已结束的链，
  //    正文不会再变；正在流式输出的节点永远是"最后一次出现"，不会被复制。
  const seen = new Set<string>()
  for (let i = entries.length - 1; i >= 0; i -= 1) {
    const entry = entries[i]
    const tools = entry.node.tools.filter((tool) => {
      if (seen.has(tool.callId)) return false
      seen.add(tool.callId)
      return true
    })
    if (tools.length !== entry.node.tools.length) {
      entry.node = { ...entry.node, tools }
    }
  }

  // 3) 工具被去重后可能让某个节点变空：再过滤一次（流式尾节点仍然留着）
  const kept = entries.filter((entry) => entry.tail || !isBlankNode(entry.node))

  // 4) 卡片的位置 = 它前面有多少个节点
  const cards: ChainSlot[] = cardOrders
    .map((entry) => ({
      kind: entry.kind,
      item: entry.item,
      index: kept.filter((chain) => chain.order < entry.order).length,
    }))
    .sort((a, b) => a.index - b.index)

  const chain: ChatItem = {
    // 用本轮第一个条目的 id 做锚点：链和卡片先后到达时 id 不变，展开状态不丢
    id: round[0].id,
    kind: 'thought',
    streaming: Boolean(thoughts[thoughts.length - 1]?.streaming),
    nodes: kept.map((entry) => entry.node),
  }
  return [{ item: chain, cards }]
}

/**
 * 展示分组：把连续的思维链 / 审批卡 / 提问卡 / Skill 卡合成一轮，卡片作为链上的
 * 若干项（链在外、卡在内）；其余条目（用户、回答、错误…）各自成行。
 */
export function buildDisplayRows(list: ChatItem[]): DisplayRow[] {
  const rows: DisplayRow[] = []
  let index = 0
  while (index < list.length) {
    const item = list[index]
    if (item.kind !== 'thought' && !slotKind(item)) {
      rows.push({ item })
      index += 1
      continue
    }
    // 一轮 = 连续的思维链 / 卡片
    let end = index
    while (end < list.length && (list[end].kind === 'thought' || slotKind(list[end]))) {
      end += 1
    }
    rows.push(...buildRound(list.slice(index, end)))
    index = end
  }
  return rows
}
