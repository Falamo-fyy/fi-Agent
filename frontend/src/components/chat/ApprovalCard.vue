<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { DownOutlined, SafetyCertificateOutlined } from '@ant-design/icons-vue'
import { Button, Tag } from 'ant-design-vue'
import type { ChatItem } from '../../types'
import { resolveToolMeta } from '../../toolMeta'

const props = defineProps<{ item: ChatItem; disabled?: boolean }>()
const emit = defineEmits<{
  decide: [approved: boolean]
}>()

const pending = computed(() => props.item.state === 'pending')
/** 已决策的卡片默认折叠，点击表头可重新展开 */
const collapsible = computed(() => !pending.value)

/**
 * 处理完（批准 / 拒绝）后默认折叠成一行，点击表头可重新展开；
 * 失败回滚到 pending 时自动展开。
 */
const collapsed = ref(false)
watch(
  () => props.item.state,
  (state) => {
    collapsed.value = state !== 'pending'
  },
  { immediate: true }
)

const title = computed(() => {
  if (props.item.state === 'approved') return '已批准执行'
  if (props.item.state === 'rejected') return '已拒绝执行'
  return '需要你的授权'
})

/**
 * 折叠后仍保留本次授权涉及的工具名，展开可查看完整参数。
 *
 * MCP 工具名是 `mcp__<server>__<tool>`，整串甩出来对用户没有意义，
 * 这里只留工具名本身（server 由 description 交代）。
 */
const requestSummary = computed(() =>
  (props.item.requests ?? [])
    .map((request) => resolveToolMeta(request.name).label)
    .filter(Boolean)
    .join('、')
)

function toggle() {
  if (collapsible.value) collapsed.value = !collapsed.value
}

function prettyArgs(args: Record<string, unknown> | undefined): string {
  return JSON.stringify(args ?? {}, null, 2)
}
</script>

<template>
  <div class="approval-card" :class="[item.state, { collapsed }]">
    <div
      class="approval-head"
      :class="{ collapsible }"
      :role="collapsible ? 'button' : undefined"
      :tabindex="collapsible ? 0 : undefined"
      :aria-expanded="collapsible ? !collapsed : undefined"
      @click="toggle"
      @keydown.enter.prevent="toggle"
      @keydown.space.prevent="toggle"
    >
      <SafetyCertificateOutlined class="approval-icon" />
      <span class="approval-title">{{ title }}</span>
      <span v-if="collapsed && requestSummary" class="approval-summary">{{ requestSummary }}</span>
      <Tag v-if="item.state === 'approved'" color="green">已批准</Tag>
      <Tag v-else-if="item.state === 'rejected'" color="red">已拒绝</Tag>
      <Tag v-else color="gold">等待决定</Tag>
      <DownOutlined v-if="collapsible" class="approval-chevron" />
    </div>

    <div class="approval-body" :class="{ collapsed }" :aria-hidden="collapsed">
      <div class="approval-body-inner">
        <p class="approval-hint">
          以下操作被判定为高风险，需要你确认。批准后才会真正执行，拒绝则把结果交回
          Agent。
        </p>

        <div v-for="(request, index) in item.requests" :key="index" class="approval-request">
          <div class="request-head">
            <code :title="request.name">{{ resolveToolMeta(request.name).label }}</code>
            <span v-if="request.description" class="request-desc">{{ request.description }}</span>
          </div>
          <pre class="request-args">{{ prettyArgs(request.args) }}</pre>
        </div>

        <div v-if="pending" class="approval-actions">
          <Button danger ghost :disabled="disabled" @click="emit('decide', false)">
            拒绝
          </Button>
          <Button type="primary" :disabled="disabled" @click="emit('decide', true)">
            批准执行
          </Button>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.approval-card {
  border: 1px solid #fcd34d;
  background: linear-gradient(180deg, #fffbeb 0%, #fffdf5 100%);
  border-radius: 12px;
  padding: 14px 16px;
  max-width: 780px;
  box-shadow: 0 1px 2px rgba(180, 83, 9, 0.08);
  transition:
    padding 0.22s ease,
    background-color 0.22s ease,
    border-color 0.22s ease;
}
.approval-card.approved {
  border-color: #86efac;
  background: #f0fdf4;
}
.approval-card.rejected {
  border-color: #fca5a5;
  background: #fef2f2;
}
.approval-card.collapsed {
  padding: 10px 16px;
}
/* 用 grid 行高 1fr → 0fr 过渡，避免 max-height 猜测内容高度 */
.approval-body {
  display: grid;
  grid-template-rows: 1fr;
  opacity: 1;
  transition:
    grid-template-rows 0.22s ease,
    opacity 0.18s ease;
}
.approval-body.collapsed {
  grid-template-rows: 0fr;
  opacity: 0;
}
.approval-body-inner {
  min-height: 0;
  overflow: hidden;
}
.approval-head {
  display: flex;
  align-items: center;
  gap: 8px;
}
.approval-head.collapsible {
  cursor: pointer;
  user-select: none;
}
.approval-icon {
  color: #d97706;
  font-size: 16px;
}
.approval-title {
  font-weight: 600;
  color: #92400e;
  white-space: nowrap;
}
.approval-summary {
  min-width: 0;
  overflow: hidden;
  font-size: 12px;
  color: #78716c;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.approval-head :deep(.ant-tag) {
  margin-left: auto;
}
.approval-chevron {
  font-size: 12px;
  color: #a8a29e;
  transition: transform 0.18s ease;
}
.approval-card.collapsed .approval-chevron {
  transform: rotate(-90deg);
}
.approval-hint {
  margin: 8px 0 10px;
  font-size: 12px;
  color: #78716c;
  line-height: 1.6;
}
.approval-request + .approval-request {
  margin-top: 10px;
}
.request-head {
  display: flex;
  align-items: baseline;
  gap: 8px;
  flex-wrap: wrap;
}
.request-head code {
  font-size: 12px;
  background: #fef3c7;
  color: #92400e;
  padding: 1px 7px;
  border-radius: 999px;
}
.request-desc {
  font-size: 12px;
  color: #57534e;
}
.request-args {
  margin: 6px 0 0;
  padding: 8px 10px;
  background: #1c1917;
  color: #fde68a;
  border-radius: 8px;
  font-size: 12px;
  line-height: 1.55;
  max-height: 180px;
  overflow: auto;
  white-space: pre-wrap;
  word-break: break-all;
}
.approval-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: flex-end;
  gap: 10px;
  margin-top: 14px;
}
</style>
