<script setup lang="ts">
import { computed } from 'vue'
import { XMarkdown } from '@ant-design-x-vue/x-markdown'
import '@ant-design-x-vue/x-markdown/themes/light.css'
import { Typography } from 'ant-design-vue'
import type { ChatItem, QuestionAnswerPayload, TurnStats } from '../../types'
import type { ChainSlot } from '../../displayRows'
import ApprovalCard from './ApprovalCard.vue'
import QuestionCard from './QuestionCard.vue'
import SkillCard from './SkillCard.vue'
import ThoughtCard from './ThoughtCard.vue'

const props = defineProps<{
  item: ChatItem
  disabled?: boolean
  /** 插在思维链里的卡片（审批卡 / 提问卡），一轮可能多张 */
  cards?: ChainSlot[]
}>()
const emit = defineEmits<{
  decide: [approved: boolean]
  answer: [payload: QuestionAnswerPayload]
  stop: []
}>()

const text = computed(() => props.item.content ?? '')
const empty = computed(() => !text.value.trim())

/* ---------------------------------------------------------------- 本轮模型 / 速度
 * 数据来自 done 事件（历史由 /messages 按消息回填）：回答结束后才显示，
 * 流式过程中不占位。估算值（厂商没回 usage）在 token 数前加 ≈，避免把
 * "按字符折算"当成精确计费数字。 */
const stats = computed<TurnStats | undefined>(() => {
  const value = props.item.stats
  // 本轮没有任何输出（截断 / 空回答）时没有可展示的数字，整行不占位
  if (props.item.streaming || !value || value.output_tokens <= 0) return undefined
  return value
})

/** 模型展示名：去掉 provider 前缀（openai:gpt-4o-mini → gpt-4o-mini）。 */
const modelLabel = computed(() => {
  const model = stats.value?.model ?? ''
  const index = model.indexOf(':')
  return index >= 0 ? model.slice(index + 1) : model
})

/** token 数：过千折成 1.2k，保留一位小数。 */
const tokenLabel = computed(() => {
  const tokens = stats.value?.output_tokens ?? 0
  const prefix = stats.value?.estimated ? '≈' : ''
  if (tokens < 1000) return `${prefix}${tokens}`
  return `${prefix}${(tokens / 1000).toFixed(1).replace(/\.0$/, '')}k`
})

const speedLabel = computed(() => {
  const speed = stats.value?.tokens_per_second ?? 0
  return speed > 0 ? speed.toFixed(1) : ''
})

const firstTokenLabel = computed(() => {
  const ms = stats.value?.first_token_ms ?? 0
  return ms > 0 ? `${(ms / 1000).toFixed(1)}s` : ''
})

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
    <!-- 本轮调用信息：模型 · 速度 · token 数 · 首字延迟
         （没有统计的老消息整行不占位；复制按钮仍在气泡底部操作条） -->
    <div v-if="stats" class="assistant-meta">
      <span v-if="modelLabel" class="meta-item">{{ modelLabel }}</span>
      <span v-if="speedLabel" class="meta-item">{{ speedLabel }} tok/s</span>
      <span v-if="stats.output_tokens > 0" class="meta-item">{{ tokenLabel }} tokens</span>
      <span v-if="firstTokenLabel" class="meta-item">首字 {{ firstTokenLabel }}</span>
    </div>
  </div>

  <!-- 思维链：整轮收成一行摘要，点击展开完整推理与工具调用。
       审批卡 / 提问卡是链上的一项（链在外、卡在内），由 ThoughtCard 插到对应位置。 -->
  <ThoughtCard
    v-else-if="item.kind === 'thought'"
    :item="item"
    :cards="cards"
    :disabled="disabled"
    @decide="(approved) => emit('decide', approved)"
    @answer="emit('answer', $event)"
    @stop="emit('stop')"
  />

  <!-- 没有思维链可挂的审批卡（历史恢复时可能只有审批记录） -->
  <ApprovalCard
    v-else-if="item.kind === 'approval'"
    :item="item"
    :disabled="disabled"
    @decide="(approved) => emit('decide', approved)"
  />

  <!-- 没有思维链可挂的提问卡 -->
  <QuestionCard
    v-else-if="item.kind === 'question'"
    :item="item"
    :disabled="disabled"
    @answer="emit('answer', $event)"
    @stop="emit('stop')"
  />

  <!-- 斜杠命令卡片：命中的 Skill，或 /help 返回的清单（不启动 Agent） -->
  <SkillCard v-else-if="item.kind === 'skill'" :item="item" />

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
/* 本轮调用信息：与回答同宽，数字定宽对齐 */
.assistant-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
  margin-top: 6px;
  font-size: 12px;
  font-variant-numeric: tabular-nums;
  color: #8c8c8c;
}
.assistant-meta .meta-item + .meta-item::before {
  margin-right: 8px;
  content: '·';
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
