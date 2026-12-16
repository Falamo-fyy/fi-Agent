<script setup lang="ts">
import { computed, defineComponent, h, nextTick, onBeforeUnmount, ref, watch } from 'vue'
import type { PropType } from 'vue'
import { ThoughtChain, ThoughtChainItem } from 'ant-design-x-vue'
import type { ThoughtChainItemType } from 'ant-design-x-vue'
import { BulbOutlined, LoadingOutlined, RightOutlined, ToolOutlined } from '@ant-design/icons-vue'
import { Flex, Typography } from 'ant-design-vue'
import type { ChatItem, ChatTool, QuestionAnswerPayload, ThoughtNode } from '../../types'
import type { ChainSlot } from '../../displayRows'
import { resolveToolMeta } from '../../toolMeta'
import ApprovalCard from './ApprovalCard.vue'
import QuestionCard from './QuestionCard.vue'
import SkillCard from './SkillCard.vue'

const props = defineProps<{
  /** kind === 'thought' 的条目（一次运行一条链） */
  item: ChatItem
  /** 插在链里的卡片（审批卡 / 提问卡）：一轮可能多张 */
  cards?: ChainSlot[]
  /** 卡片上的输入项是否禁用（本轮忙） */
  disabled?: boolean
}>()
const emit = defineEmits<{
  /** 审批卡上的决策（链里的卡是手写渲染的，事件不会自动冒泡） */
  decide: [approved: boolean]
  /** 提问卡的作答 */
  answer: [payload: QuestionAnswerPayload]
  /** 提问卡上的「停止本轮」 */
  stop: []
}>()

const { Text } = Typography

/** 节点是否没有任何可展示内容（无推理正文、无过渡文字、无工具调用）。 */
function isBlankNode(node: ThoughtNode): boolean {
  return !node.text.trim() && !node.note?.trim() && !node.tools.length
}

/**
 * 参与渲染的节点。空白节点必须过滤：`step` 事件会为每次模型调用先建一个
 * 空节点，该次调用若只产出最终回答（无 reasoning、无 tool_call），节点永远
 * 填不进内容，会在展开的链上留下一个只有序号、没有正文的悬挂节点。
 * `useChat#closeThought` 已在收尾时剔除，这里再兜一层（历史数据或异常事件
 * 残留同样不能出现空条目）。
 *
 * 流式期间保留末尾节点：它是本次模型调用的占位，随后到达的 reasoning /
 * tool_call 会填进去；提前隐藏会让链在事件间隙闪动。
 */
const nodes = computed(() => {
  const all = props.item.nodes ?? []
  const tailIndex = all.length - 1
  const keepTail = Boolean(props.item.streaming)
  return all.filter((node, index) => !isBlankNode(node) || (keepTail && index === tailIndex))
})

/** 有内容的节点（流式占位空节点不算），摘要里的步数与工具数据此统计。 */
const contentNodes = computed(() => (props.item.nodes ?? []).filter((node) => !isBlankNode(node)))

/** 摘要统计：步数、工具调用次数、是否出现过推理正文。 */
const stats = computed(() => ({
  steps: contentNodes.value.length,
  tools: contentNodes.value.reduce((sum, node) => sum + node.tools.length, 0),
  hasReasoning: contentNodes.value.some((node) => Boolean(node.text.trim())),
}))

/** 工具失败在摘要上直接提示，不必展开逐个节点找。 */
const hasToolError = computed(() =>
  contentNodes.value.some((node) => node.tools.some((tool) => tool.isError)),
)

/** 当前正在执行的工具（从链尾往前找），流式摘要优先展示它。 */
const runningTool = computed(() => {
  for (let i = contentNodes.value.length - 1; i >= 0; i -= 1) {
    const tool = [...contentNodes.value[i].tools]
      .reverse()
      .find((entry) => entry.status === 'running')
    if (tool) return tool
  }
  return undefined
})

/** 本轮链上挂着的卡片（审批卡 / 提问卡 / Skill 卡，可能多张）。 */
const cardSlots = computed(() => props.cards ?? [])

/** 待处理的卡：链强制展开，否则审批 / 作答入口藏在摘要行后面，用户看不见。 */
const pendingCard = computed(() =>
  cardSlots.value.some((slot) => slot.kind !== 'skill' && slot.item.state === 'pending'),
)

/** 卡片状态的一句话摘要（挂在链的摘要行上，折叠时也能看出这轮发生了什么）。 */
const cardLabel = computed(() => {
  const slots = cardSlots.value
  if (!slots.length) return ''
  if (slots.some((slot) => slot.kind === 'approval' && slot.item.state === 'pending')) {
    return '需要你的授权'
  }
  if (slots.some((slot) => slot.kind === 'question' && slot.item.state === 'pending')) {
    return '需要你补充信息'
  }
  const approvals = slots.filter((slot) => slot.kind === 'approval')
  if (approvals.length) {
    const states = approvals.map((slot) => slot.item.state)
    if (states.every((state) => state === 'approved')) return '已批准'
    if (states.every((state) => state === 'rejected')) return '已拒绝'
    return '已处理审批'
  }
  const skills = slots.filter((slot) => slot.kind === 'skill')
  if (skills.length) return `已加载 /${skills[0].item.skill?.name ?? ''}`
  // 只有提问卡：答完进入 running，本轮结束由 useChat 移除卡片
  return slots.every((slot) => slot.item.state === 'running') ? '信息已补充' : '已提问'
})

/**
 * 展开状态分两层：
 * - `userExpanded` 是用户自己的选择（点摘要行改的就是它）；
 * - 有待处理的卡时链被**强制展开**（审批 / 作答入口不能藏在折叠行后面）。
 *
 * 分两层是为了卡片处理完之后能还原：处理前是折叠的，处理完回到折叠；
 * 处理前就展开着的，处理完仍然展开。
 */
const userExpanded = ref(false)
const expanded = computed(() => (pendingCard.value ? true : userExpanded.value))

// 切到另一轮时回到折叠态
watch(
  () => props.item.id,
  () => {
    userExpanded.value = false
  },
)

/** 摘要行的展开 / 收起：有待处理的卡时不收，入口必须一直看得见。 */
function toggle() {
  if (pendingCard.value) return
  userExpanded.value = !userExpanded.value
}

/**
 * 展开 / 收起动画：v-if 保证折叠时整条链不渲染，Transition 的 JS 钩子
 * 用真实内容高度做 height 过渡（CSS 无法对 auto 高度做动画）。
 */
function resetThoughtCollapse(el: Element) {
  const node = el as HTMLElement
  node.style.height = ''
  node.style.opacity = ''
}

function onThoughtBeforeEnter(el: Element) {
  const node = el as HTMLElement
  // 收起途中再次展开：保留当前高度，从当前状态接着展开，避免先跳回 0 再长出来
  const interrupted = node.style.height !== '' && node.style.height !== '0px'
  if (interrupted) return
  node.style.height = '0'
  node.style.opacity = '0'
}

function onThoughtEnter(el: Element) {
  const node = el as HTMLElement
  // 先读 scrollHeight 强制提交 beforeEnter 的 0 高度，再写目标高度，过渡才会触发
  node.style.height = `${node.scrollHeight}px`
  node.style.opacity = '1'
}

function onThoughtAfterEnter(el: Element) {
  resetThoughtCollapse(el)
}

function onThoughtBeforeLeave(el: Element) {
  const node = el as HTMLElement
  node.style.height = `${node.offsetHeight}px`
  node.style.opacity = '1'
}

function onThoughtLeave(el: Element) {
  const node = el as HTMLElement
  // 等起始高度提交一帧后再收起到 0，否则浏览器可能合并两次赋值、跳过过渡；
  // 收起途中又点开时不再把高度写回 0（展开动画已接管）
  requestAnimationFrame(() => {
    if (expanded.value) return
    node.style.height = '0'
    node.style.opacity = '0'
  })
}

function onThoughtAfterLeave(el: Element) {
  resetThoughtCollapse(el)
}

/** 一行摘要：流式显示当前动作，结束后显示步数与工具次数。 */
const summaryText = computed(() => {
  if (props.item.streaming) {
    const running = runningTool.value
    const activity = running
      ? [`正在执行：${resolveToolMeta(running.name).label}`, summarizeArgs(running)]
          .filter(Boolean)
          .join(' · ')
      : '正在思考…'
    const called = stats.value.tools ? `已调用 ${stats.value.tools} 次工具` : ''
    return [activity, called].filter(Boolean).join(' · ')
  }
  const label = stats.value.hasReasoning ? '思考过程' : '执行过程'
  // 步数 = 链上可见的项数（含插在链里的卡片），与展开后的编号一致
  const stepCount = stats.value.steps + cardSlots.value.length
  // 单步是常态（一次审批一轮），「1 步」只是噪音；多步时才值得写出来
  const steps = stepCount > 1 ? `${stepCount} 步` : ''
  return [
    [label, steps].filter(Boolean).join(' · '),
    stats.value.tools ? `${stats.value.tools} 次工具调用` : '',
    hasToolError.value ? '有工具失败' : '',
    cardLabel.value,
  ]
    .filter(Boolean)
    .join(' · ')
})

/** 按给定 key 顺序取第一个非空字符串参数。 */
function firstArg(args: Record<string, unknown>, keys: string[]): string {
  for (const key of keys) {
    const value = args[key]
    if (typeof value === 'string' && value.trim()) return value.replace(/\s+/g, ' ').trim()
  }
  return ''
}

/**
 * 工具条目的一行描述 = 主参数（按工具语义取，见 TOOL_META.argPriority）
 * + 可选的生效范围（TOOL_META.scopeKey）。
 *
 * 不能用一个全局优先级：text_search 的参数是 query/path/mode，path 排在 query
 * 之前时，描述行显示的会是检索起点（如 server），同一目录下的多次不同搜索
 * 渲染出完全相同的两行，与推理正文里写的关键字对不上。
 */
function summarizeArgs(tool: ChatTool): string {
  const meta = resolveToolMeta(tool.name)
  const primary = firstArg(tool.args, meta.argPriority)
  const rawScope = meta.scopeKey ? firstArg(tool.args, [meta.scopeKey]) : ''
  // 默认检索起点（整个工作目录 / 当前目录）不携带信息，不重复显示
  const scope =
    rawScope && rawScope !== '.' && rawScope !== './' && rawScope !== '/' ? rawScope : ''
  const fallback = Object.values(tool.args).find(
    (value) => typeof value === 'string' && value.trim(),
  )
  const composed = [primary, scope].filter(Boolean).join(' · ')
  const text = composed || (typeof fallback === 'string' ? fallback : '')
  return text.length > 72 ? `${text.slice(0, 72)}…` : text
}

/** 一次工具调用 → 官方 ThoughtChain.Item（solid 变体，icon + title + description）。 */
function toolNode(tool: ChatTool) {
  const meta = resolveToolMeta(tool.name)
  const status = tool.status === 'running' ? 'loading' : tool.isError ? 'error' : undefined
  return h(ThoughtChainItem, {
    key: tool.id,
    variant: 'solid',
    icon: h(meta.icon),
    title: meta.label,
    description: summarizeArgs(tool) || tool.name,
    status,
  })
}

/**
 * 思维链：一次运行一条 ThoughtChain，链上每个节点对应一次模型调用
 * （推理正文 + 该次发起的工具调用），节点间由官方连接线串联。
 *
 * 整轮默认只显示一行摘要，展开后才渲染链：节点本身不再折叠，推理正文直接
 * 铺开（限高滚动），避免「整轮 → 节点 → Think」三层折叠。
 *
 * 注意：`ThoughtChainNode` 在 setup 时对 `info` 做一次性解构，同一个 key 下
 * 图标状态不会随 props 更新（只有 content 里的 NodeContent 是独立组件，能自己
 * patch）。所以 key 必须覆盖图标用到的可变输入：工具调用状态与「是否仍是流式
 * 尾节点」。正文不参与 key——它由 NodeContent 自行响应式更新，长度变化不应
 * 触发节点重建。
 */

/** 工具状态签名：任一调用状态变化就强制官方节点重建。 */
function toolsSignature(node: ThoughtNode): string {
  return node.tools
    .map((tool) => `${tool.callId}:${tool.status}:${tool.isError ? 1 : 0}`)
    .join('|')
}

/** 是否仍是流式尾节点：只有尾节点展示 loading。 */
function isTail(index: number): boolean {
  return Boolean(props.item.streaming) && index === nodes.value.length - 1
}

/** 指定节点是否仍是流式尾节点（供节点内容判断要不要跟随滚动）。 */
function isStreamingNode(node: ThoughtNode): boolean {
  const index = nodes.value.findIndex((entry) => entry.id === node.id)
  return index >= 0 && isTail(index)
}

/** 节点 key：覆盖图标状态（工具状态 / 是否尾节点），正文由 NodeContent 响应式更新。 */
function nodeKeyOf(node: ThoughtNode, index: number): string {
  return [props.item.id, node.id, toolsSignature(node), isTail(index) ? 'tail' : 'settled'].join(
    ':',
  )
}

/** 推理 / 过渡文字的公共样式（官方示例正文很短，聊天场景加保护） */
const TEXT_STYLE = {
  whiteSpace: 'pre-wrap',
  wordBreak: 'break-word',
} as const

/** 推理正文限高滚动（长推理保护）；gutter 稳定避免滚动条出现时文本回流 */
const REASONING_STYLE = {
  maxHeight: '320px',
  overflowY: 'auto',
  scrollbarGutter: 'stable',
} as const

/**
 * 节点 content 必须是独立组件才能响应式更新：`ThoughtChainNode` 对 content
 * 做非响应式解构，prop 变化传不进去。包一层组件后，推理正文、过渡文字和工具
 * 药丸都在组件自己的渲染作用域里读取响应式数据，变化时原位 patch。
 */
const NodeContent = defineComponent({
  props: { node: { type: Object as PropType<ThoughtNode>, required: true } },
  setup(innerProps) {
    /**
     * 推理正文自身就是滚动容器（REASONING_STYLE），不再依赖官方 Think 的
     * styles.content。流式期间正文只在容器内部增长，页面级的贴底逻辑看不到
     * 高度变化，容器会一直停在最早的一段；这里单独维护「是否贴底」：正文新增
     * 时滚到底，用户手动向上翻后停止跟随，翻回底部附近自动恢复。
     */
    let bodyScroll: HTMLElement | null = null
    let followBottom = true
    const BOTTOM_GAP = 24

    function onBodyScroll() {
      const el = bodyScroll
      if (!el) return
      followBottom = el.scrollHeight - el.scrollTop - el.clientHeight < BOTTOM_GAP
    }

    function detachBody() {
      bodyScroll?.removeEventListener('scroll', onBodyScroll)
      bodyScroll = null
    }

    function followBody() {
      const el = bodyScroll
      if (!el || !followBottom) return
      el.scrollTop = el.scrollHeight
    }

    /** 登记的既是正文元素，也是滚动容器（style 里限高 + overflow:auto）。 */
    function setBody(el: unknown) {
      detachBody()
      if (!(el instanceof HTMLElement)) return
      bodyScroll = el
      // 每次挂载（节点重建 / 重新展开）都从跟随状态开始
      followBottom = true
      el.addEventListener('scroll', onBodyScroll, { passive: true })
      // 历史消息不跟随：打开的是已完成的思考时，应该从开头看起
      if (isStreamingNode(innerProps.node)) void nextTick(followBody)
    }

    watch(
      () => innerProps.node.text,
      () => {
        if (!isStreamingNode(innerProps.node)) return
        void nextTick(followBody)
      },
    )

    onBeforeUnmount(detachBody)

    return () => {
      const node = innerProps.node
      const hasText = Boolean(node.text.trim())
      const hasNote = Boolean(node.note?.trim())
      return h(Flex, { gap: 'small', vertical: true }, () => [
        hasText
          ? h('div', { ref: setBody, style: REASONING_STYLE }, [
              h(Text, { type: 'secondary', style: TEXT_STYLE }, () => node.text),
            ])
          : null,
        hasNote ? h(Text, { type: 'secondary', style: TEXT_STYLE }, () => node.note!) : null,
        ...node.tools.map((tool) => toolNode(tool)),
      ])
    }
  },
})

function nodeItem(node: ThoughtNode, index: number): ThoughtChainItemType {
  const streaming = isTail(index)
  return {
    key: nodeKeyOf(node, index),
    // 节点头部只保留左侧步骤序号；状态仅用于序号图标，不再重复「思考过程」标题
    status: streaming ? 'loading' : node.tools.some((tool) => tool.isError) ? 'error' : undefined,
    content: h(NodeContent, { node, key: node.id }),
  }
}

/**
 * 卡片（审批卡 / 提问卡 / Skill 卡）作为链上的**一项**：链在外、卡在内，
 * 卡片正好落在"请求工具 / 提问"和"批准后执行"两个节点之间，读起来就是这一轮
 * 的完整过程。
 *
 * 不给 icon：留空会让官方节点的内容列左移，和其它节点错位；用默认序号
 * 占位则左右对齐，序号也顺带表示它是这一轮的第几步。
 */
function cardChainItem(slot: ChainSlot): ThoughtChainItemType {
  // 链里的卡是 render 函数里手写的，事件不会自动冒泡，得自己转发
  const content =
    slot.kind === 'approval'
      ? h(ApprovalCard, {
          item: slot.item,
          disabled: props.disabled,
          onDecide: (approved: boolean) => emit('decide', approved),
        })
      : slot.kind === 'question'
        ? h(QuestionCard, {
            item: slot.item,
            disabled: props.disabled,
            onAnswer: (payload: QuestionAnswerPayload) => emit('answer', payload),
            onStop: () => emit('stop'),
          })
        : h(SkillCard, { item: slot.item })
  return {
    /**
     * key 必须带上会变的 prop 值。
     *
     * 官方 `ThoughtChainNode` 在 setup 时对 `info` 做一次性解构，`content`
     * 里的 vnode 被冻结：后续父组件重新渲染时 patch 的是同一个 vnode，Vue
     * 直接跳过，卡片再也拿不到新的 props。`item` 这种响应式对象没事（对象
     * 内部变了卡片能看见），但 `disabled` 是普通布尔值——提问卡首帧拿到的是
     * 本轮收尾前的 busy=true，之后永远解冻成禁用状态，选项就点不动了。
     *
     * 所以把这个值写进 key：key 一变，官方节点重建、重新捕获 vnode，卡片
     * 也就拿到了新值。提问卡的 busy 翻转只发生在卡片刚出现的那一瞬间，
     * 重建不会丢掉用户已经填的内容。
     */
    key: [
      slot.kind,
      slot.item.id,
      slot.kind === 'approval'
        ? 'plain'
        : slot.kind === 'question'
          ? props.disabled
            ? 'busy'
            : 'idle'
          : 'plain',
    ].join(':'),
    content,
  }
}

/** 链上各项：模型调用节点 + 按位置插入的卡片。 */
const thoughtItems = computed<ThoughtChainItemType[]>(() => {
  const items = nodes.value.map(nodeItem)
  const slots = cardSlots.value
  if (!slots.length) return items
  const result: ThoughtChainItemType[] = []
  let cursor = 0
  for (const slot of slots) {
    const at = Math.min(Math.max(slot.index, 0), items.length)
    result.push(...items.slice(cursor, at))
    result.push(cardChainItem(slot))
    cursor = at
  }
  result.push(...items.slice(cursor))
  return result
})
</script>

<template>
  <!-- 思维链：整轮收成一行摘要，点击展开完整推理、工具调用，
       审批卡 / 提问卡是链上的一项（链在外、卡在内）。
       节点全被过滤掉时不渲染空卡片，正常流程由 useChat 直接移除该链。 -->
  <div v-if="nodes.length || cardSlots.length" class="thought-card">
    <button
      type="button"
      class="thought-summary"
      :class="{
        'thought-summary-error': hasToolError && !item.streaming,
        'thought-summary-streaming': item.streaming,
        'thought-summary-pending': pendingCard,
      }"
      :aria-expanded="expanded"
      @click="toggle"
    >
      <LoadingOutlined v-if="item.streaming" class="thought-summary-icon" spin />
      <ToolOutlined v-else-if="!stats.hasReasoning" class="thought-summary-icon" />
      <BulbOutlined v-else class="thought-summary-icon" />
      <span class="thought-summary-text">{{ summaryText }}</span>
      <RightOutlined class="thought-summary-arrow" :rotate="expanded ? 90 : 0" />
    </button>
    <Transition
      name="thought-collapse"
      @before-enter="onThoughtBeforeEnter"
      @enter="onThoughtEnter"
      @after-enter="onThoughtAfterEnter"
      @before-leave="onThoughtBeforeLeave"
      @leave="onThoughtLeave"
      @after-leave="onThoughtAfterLeave"
    >
      <div v-if="expanded" class="thought-collapse">
        <div class="thought-body">
          <ThoughtChain :items="thoughtItems" />
        </div>
      </div>
    </Transition>
  </div>
</template>

<style scoped>
/* 思维链：整轮只留一行摘要，展开后再看完整推理与工具调用 */
.thought-card {
  width: 100%;
  min-width: 0;
  max-width: 780px;
}

.thought-summary {
  display: flex;
  gap: 8px;
  align-items: center;
  width: 100%;
  padding: 4px 8px;
  font-size: 12px;
  color: #8c8c8c;
  text-align: left;
  cursor: pointer;
  background: transparent;
  border: 0;
  border-radius: 8px;
  transition: background 0.2s;
}

.thought-summary:hover {
  background: #f5f5f7;
}

.thought-summary-icon {
  flex: none;
  font-size: 13px;
  color: #a6a6a6;
}

.thought-summary-error .thought-summary-icon {
  color: #ff4d4f;
}

.thought-summary-error {
  color: #cf1322;
}

.thought-summary-streaming {
  color: #595959;
}

/* 待审批：摘要行本身就要显眼，否则审批入口藏在折叠行里没人看见 */
.thought-summary-pending {
  color: #b45309;
}

.thought-summary-pending .thought-summary-icon {
  color: #d97706;
}

.thought-summary-text {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.thought-summary-arrow {
  flex: none;
  font-size: 11px;
  color: #bfbfbf;
  transition: transform 0.2s;
}

.thought-collapse {
  overflow: hidden;
  transition:
    height 0.2s ease,
    opacity 0.2s ease;
}

@media (prefers-reduced-motion: reduce) {
  .thought-collapse {
    transition: none;
  }
}

.thought-body {
  padding: 2px 4px 0 10px;
}
</style>
