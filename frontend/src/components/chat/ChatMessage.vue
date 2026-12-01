<script setup lang="ts">
import { computed, defineComponent, h, ref } from 'vue'
import type { PropType } from 'vue'
import { XMarkdown } from '@ant-design-x-vue/x-markdown'
import '@ant-design-x-vue/x-markdown/themes/light.css'
import { Think, ThoughtChain, ThoughtChainItem } from 'ant-design-x-vue'
import type { ThoughtChainItemType } from 'ant-design-x-vue'
import { Card, Flex, Typography } from 'ant-design-vue'
import type { ChatItem, ChatTool, QuestionAnswerPayload, ThoughtNode } from '../../types'
import { resolveToolMeta } from '../../toolMeta'
import ApprovalCard from './ApprovalCard.vue'
import QuestionCard from './QuestionCard.vue'

const props = defineProps<{ item: ChatItem; disabled?: boolean }>()
const emit = defineEmits<{
  decide: [approved: boolean]
  answer: [payload: QuestionAnswerPayload]
  stop: []
}>()

const { Text } = Typography

const text = computed(() => props.item.content ?? '')
const empty = computed(() => !text.value.trim())
const nodes = computed(() => props.item.nodes ?? [])

/** 压缩提示的标题：区分自动 / 手动 / 超长补救三种来源。 */
const compactionTitle = computed(() => {
  const info = props.item.compaction
  if (!info) return '上下文压缩'
  if (info.status === 'failed') return '上下文压缩失败'
  if (info.trigger === 'manual') return '已手动压缩上下文'
  if (info.trigger === 'overflow') return '上下文超长，已压缩后重试'
  return '上下文已自动压缩'
})

/** 压缩提示的副标题：失败显示原因，成功显示规模变化。 */
const compactionDetail = computed(() => {
  const info = props.item.compaction
  if (!info) return ''
  if (info.status === 'failed') return info.message || `原因：${info.reason}`
  return [
    `${info.summarized_messages} 条历史转为摘要`,
    `保留最近 ${info.kept_messages} 条原文`,
    `约 ${info.tokens_before} → ${info.tokens_after} tokens`,
  ].join(' · ')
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
  const scope = rawScope && rawScope !== '.' && rawScope !== './' && rawScope !== '/' ? rawScope : ''
  const fallback = Object.values(tool.args).find((value) => typeof value === 'string' && value.trim())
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
 * （推理正文 + 该次发起的工具调用），节点间由官方连接线串联——与官方示例
 * 「Create Task / Checking Task」双节点同构。
 *
 * 节点 content 与官方示例一致：`Flex(gap="small", vertical)`，里面是
 * `Think`（推理正文的折叠块，流式中 loading + blink「正在思考…」）、
 * `Text type="secondary"`（调工具前的过渡文字）和
 * `ThoughtChain.Item variant="solid"`（工具调用药丸）。
 *
 * 注意：`ThoughtChainNode` 在 setup 时对 `info` 做一次性解构，同一个 key 下
 * 标题 / 描述 / 图标状态都不会随 props 更新（只有 content 里的 NodeContent
 * 是独立组件，能自己patch）。所以 key 必须覆盖节点头部用到的**全部可变输入**：
 * 有无推理正文、工具调用数量与状态、以及「本节点是否仍是流式尾节点」。
 * 最后一项不能省：节点一旦不是尾节点，标题就从「正在思考…」变成「思考过程」，
 * 而正文长度、工具状态此时通常都不再变化，key 不变就永远停在「正在思考…」。
 * 节点折叠用受控 `expandedKeys`、节点内 Think 用受控 `expanded`，都按
 * 「节点稳定 id」记忆，key 重建后不会丢。
 */

/** 工具状态签名：任一调用状态变化就强制官方节点重建。 */
function toolsSignature(node: ThoughtNode): string {
  return node.tools
    .map((tool) => `${tool.callId}:${tool.status}:${tool.isError ? 1 : 0}`)
    .join('|')
}

/** 是否仍是流式尾节点：只有尾节点展示 loading 与「正在思考…」。 */
function isTail(index: number): boolean {
  return Boolean(props.item.streaming) && index === nodes.value.length - 1
}

function nodeKeyOf(node: ThoughtNode, index: number): string {
  return [
    props.item.id,
    node.id,
    node.text.trim() ? 'text' : 'empty',
    node.tools.length,
    toolsSignature(node),
    isTail(index) ? 'tail' : 'settled',
  ].join(':')
}

/** 节点 key 列表（与 nodes 下标一一对应，供展开状态与渲染共用）。 */
const nodeKeys = computed(() => nodes.value.map((node, index) => nodeKeyOf(node, index)))

/** 链节点折叠状态按稳定 id 记忆，默认折叠（undefined = 折叠）。 */
const expandedMap = ref<Record<string, boolean>>({})
const expandedKeys = computed(() =>
  nodes.value.flatMap((node, index) => (expandedMap.value[node.id] === true ? [nodeKeys.value[index]] : [])),
)

/** 节点内 Think（思考过程折叠块）的展开状态，同样按节点稳定 id 记忆——
 * 节点 key 带内容签名会随流式重建，受控展开才能保住用户的折叠操作。 */
const thinkExpanded = ref<Record<string, boolean>>({})

function onThinkExpand(nodeId: string, value: boolean) {
  thinkExpanded.value[nodeId] = value
}

/** 推理 / 过渡文字的公共样式（官方示例正文很短，聊天场景加保护） */
const TEXT_STYLE = {
  whiteSpace: 'pre-wrap',
  wordBreak: 'break-word',
} as const

/** Think 折叠内容限高滚动（长推理保护）；gutter 稳定避免滚动条出现时文本回流 */
const THINK_CONTENT_STYLE = {
  maxHeight: '320px',
  overflowY: 'auto',
  scrollbarGutter: 'stable',
} as const

function onExpand(keys: string[]) {
  nodes.value.forEach((node, index) => {
    expandedMap.value[node.id] = keys.includes(nodeKeys.value[index])
  })
}

/**
 * 节点 content 必须是独立组件才能响应式更新：`ThoughtChainNode` 对 content
 * 做非响应式解构，prop 变化传不进去。包一层组件后，Think 的受控
 * `expanded`、流式标题等都在组件自己的渲染作用域里读取响应式数据，
 * 变化时原位 patch——Think 实例保持挂载，折叠/展开才有过渡动画
 * （若靠节点 key 重建，新实例一挂载就是目标状态，动画会被跳过）。
 */
const NodeContent = defineComponent({
  props: { node: { type: Object as PropType<ThoughtNode>, required: true } },
  setup(innerProps) {
    return () => {
      const node = innerProps.node
      const index = nodes.value.findIndex((entry) => entry.id === node.id)
      const streaming = index >= 0 && isTail(index)
      const hasText = Boolean(node.text.trim())
      const hasNote = Boolean(node.note?.trim())
      return h(Flex, { gap: 'small', vertical: true }, () => [
        hasText
          ? h(
              Think,
              {
                // 推理正文用官方 Think 折叠块展示（同官方示例的「Thinking Process」）
                title: streaming ? '正在思考…' : '思考过程',
                loading: streaming,
                blink: streaming,
                expanded: thinkExpanded.value[node.id] !== false,
                styles: { content: { ...THINK_CONTENT_STYLE } },
                onExpand: (value: boolean) => onThinkExpand(node.id, value),
              },
              () => h(Text, { type: 'secondary', style: TEXT_STYLE }, () => node.text),
            )
          : null,
        hasNote
          ? h(Text, { type: 'secondary', style: TEXT_STYLE }, () => node.note!)
          : null,
        ...node.tools.map((tool) => toolNode(tool)),
      ])
    }
  },
})

function nodeItem(node: ThoughtNode, index: number): ThoughtChainItemType {
  const streaming = isTail(index)
  const hasText = Boolean(node.text.trim())
  return {
    key: nodeKeys.value[index],
    title: streaming ? (hasText ? '正在思考…' : '正在调用工具…') : hasText ? '思考过程' : '工具调用',
    description: streaming
      ? hasText
        ? '模型推理中'
        : '正在执行工具调用'
      : node.tools.length
        ? `包含 ${node.tools.length} 次工具调用`
        : '模型推理过程',
    status: streaming ? 'loading' : 'success',
    collapsible: true,
    blink: streaming,
    content: h(NodeContent, { node, key: node.id }),
  }
}

const thoughtItems = computed<ThoughtChainItemType[]>(() => nodes.value.map(nodeItem))
</script>

<template>
  <div v-if="item.kind === 'user'" class="user-text">{{ item.content }}</div>

  <div v-else-if="item.kind === 'assistant'" class="assistant-text">
    <div v-if="empty && item.streaming" class="typing-dots">
      <i /><i /><i />
    </div>
    <Typography v-else class="assistant-typography">
      <XMarkdown
        class="markdown-body x-markdown-light"
        :class="{ streaming: item.streaming }"
        :content="text"
        :streaming="item.streaming ? { hasNextChunk: true, enableAnimation: true } : false"
      />
    </Typography>
  </div>

  <!-- 官方示例：一条 ThoughtChain（多节点连线）包在 Card 里，无边框 -->
  <Card v-else-if="item.kind === 'thought'" class="thought-card" :bordered="false">
    <ThoughtChain
      :items="thoughtItems"
      :expanded-keys="expandedKeys"
      @expand="onExpand"
    />
  </Card>

  <ApprovalCard
    v-else-if="item.kind === 'approval'"
    :item="item"
    :disabled="disabled"
    @decide="(approved) => emit('decide', approved)"
  />

  <QuestionCard
    v-else-if="item.kind === 'question'"
    :item="item"
    :disabled="disabled"
    @answer="emit('answer', $event)"
    @stop="emit('stop')"
  />

  <!-- 斜杠命令卡片：命中的 Skill，或 /help 返回的清单（不启动 Agent） -->
  <div v-else-if="item.kind === 'skill'" class="skill-card">
    <template v-if="item.skill">
      <div class="skill-line">
        <span class="skill-name">/{{ item.skill.name }}</span>
        <span class="skill-desc">{{ item.skill.description }}</span>
      </div>
      <div v-if="item.skill.arguments" class="skill-args">参数：{{ item.skill.arguments }}</div>
    </template>
    <template v-else>
      <div class="skill-line">
        <span class="skill-name">可用斜杠命令</span>
        <span class="skill-desc">在输入框以 / 开头调用</span>
      </div>
      <div v-for="entry in item.skills ?? []" :key="entry.name" class="skill-line skill-row">
        <span class="skill-name">{{ entry.usage }}</span>
        <span class="skill-desc">{{ entry.description }}</span>
      </div>
      <div class="skill-line skill-row">
        <span class="skill-name">/help</span>
        <span class="skill-desc">显示本清单</span>
      </div>
      <div class="skill-line skill-row">
        <span class="skill-name">/compact</span>
        <span class="skill-desc">立即压缩当前会话的上下文</span>
      </div>
    </template>
  </div>

  <!-- 上下文压缩提示：中性灰一行，与 Skill 卡片同色系；失败时用警示色 -->
  <div
    v-else-if="item.kind === 'compaction'"
    class="compaction-card"
    :class="{ 'compaction-failed': item.compaction?.status === 'failed' }"
  >
    <span class="compaction-title">{{ compactionTitle }}</span>
    <span class="compaction-desc">{{ compactionDetail }}</span>
  </div>

  <div v-else-if="item.kind === 'error'" class="error-text">
    {{ item.message }}
  </div>
</template>

<style scoped>
.user-text {
  white-space: pre-wrap;
  word-break: break-word;
  line-height: 1.7;
}
.assistant-text {
  min-width: 0;
}
/* 官方样板把 XMarkdown 包在 Typography 里：段落边距与链接颜色都由 Typography 统一 */
.assistant-typography {
  min-width: 0;
}
.assistant-typography :deep(.ant-typography) {
  color: inherit;
}
/* 思维链卡片：放宽到聊天区可用宽度，无边框无阴影（整体融入气泡区） */
.thought-card {
  width: 100%;
  max-width: 780px;
  box-shadow: none;
}
/* Skill 卡片：中性灰，与工作区面板的无高亮约定一致 */
.skill-card {
  border: 1px solid #e5e6eb;
  border-radius: 10px;
  background: #fafafa;
  padding: 10px 12px;
  font-size: 13px;
  max-width: 780px;
}
.skill-line {
  display: flex;
  align-items: baseline;
  gap: 12px;
  line-height: 1.9;
}
.skill-name {
  flex: none;
  min-width: 150px;
  color: #262626;
  font-weight: 600;
  white-space: pre-wrap;
}
.skill-desc {
  color: #8c8c8c;
  word-break: break-word;
}
.skill-row {
  border-top: 1px solid #ecedf0;
}
.skill-args {
  color: #8c8c8c;
  margin-top: 4px;
  white-space: pre-wrap;
  word-break: break-word;
}
.error-text {
  color: #b91c1c;
  background: #fef2f2;
  border: 1px solid #fecaca;
  border-radius: 10px;
  padding: 10px 12px;
  font-size: 13px;
  max-width: 780px;
  white-space: pre-wrap;
}
/* 压缩提示：与 Skill 卡片同色系（中性灰），失败时换成警示色 */
.compaction-card {
  display: flex;
  align-items: baseline;
  gap: 12px;
  border: 1px solid #e5e6eb;
  border-radius: 10px;
  background: #fafafa;
  padding: 8px 12px;
  font-size: 12px;
  max-width: 780px;
}
.compaction-failed {
  border-color: #fed7aa;
  background: #fff7ed;
}
.compaction-title {
  flex: none;
  color: #262626;
  font-weight: 600;
}
.compaction-failed .compaction-title {
  color: #b45309;
}
.compaction-desc {
  color: #8c8c8c;
  word-break: break-word;
}
.typing-dots {
  display: inline-flex;
  gap: 4px;
  padding: 8px 2px;
}
.typing-dots i {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #d9d9d9;
  animation: blink 1.2s infinite ease-in-out;
}
.typing-dots i:nth-child(2) {
  animation-delay: 0.18s;
}
.typing-dots i:nth-child(3) {
  animation-delay: 0.36s;
}
@keyframes blink {
  0%,
  80%,
  100% {
    opacity: 0.25;
    transform: translateY(0);
  }
  40% {
    opacity: 1;
    transform: translateY(-2px);
  }
}
</style>
