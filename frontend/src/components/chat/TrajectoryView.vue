<script setup lang="ts">
/**
 * 会话轨迹：面向工程排查的只读事件账本。
 * 结构：工具栏 → 三泳道时间概览 → 虚拟账本 → 右侧检查器。
 */
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { Alert, Button, Empty, Input, Spin, Tag, Tooltip } from 'ant-design-vue'
import {
  CloseOutlined,
  DownOutlined,
  ReloadOutlined,
  RightOutlined,
  SearchOutlined,
  WarningOutlined,
} from '@ant-design/icons-vue'
import { api } from '../../api'
import type {
  TraceCapture,
  TracePartMeta,
  TraceRecord,
  TraceRecordDetail,
  TraceTurn,
} from '../../types'

const props = defineProps<{ threadId: string; busy?: boolean; initialRecord?: string }>()

const ROW_HEIGHT = 30
const OVERSCAN = 8

const records = ref<TraceRecord[]>([])
const turns = ref<TraceTurn[]>([])
const loading = ref(false)
const loadingOlder = ref(false)
const errorText = ref('')
const hasMoreBefore = ref(false)
const maxSeq = ref(0)
const running = ref(false)
const capture = ref<TraceCapture>({
  enabled: false,
  queued: 0,
  dropped: 0,
  written: 0,
  errors: 0,
  part_max_bytes: 0,
})

const selected = ref<TraceRecord | null>(null)
const detail = ref<TraceRecordDetail | null>(null)
const activePart = ref('overview')
const partContent = ref('')
const partMeta = ref<TracePartMeta | null>(null)
const detailLoading = ref(false)

const searchQuery = ref('')
const searchActive = ref(false)
const matched = ref<Set<string>>(new Set())
const searchTimer = ref<ReturnType<typeof setTimeout> | null>(null)

const collapsed = ref<Set<string>>(new Set())
const range = ref<{ start: number; end: number } | null>(null)
const domainOverride = ref<{ start: number; end: number } | null>(null)

const scrollEl = ref<HTMLElement | null>(null)
const scrollTop = ref(0)
const viewportHeight = ref(520)
const timelineBody = ref<HTMLElement | null>(null)
let pollTimer: ReturnType<typeof setInterval> | null = null
let resizeObserver: ResizeObserver | null = null
let dragging: { start: number } | null = null

interface Row {
  key: string
  type: 'turn' | 'record'
  turn?: TraceTurn
  record?: TraceRecord
}

interface Span {
  record: TraceRecord
  lane: number
  left: number
  width: number
}

function mergeRecords(incoming: TraceRecord[]): void {
  const map = new Map(records.value.map((record) => [record.record_id, record]))
  for (const record of incoming) map.set(record.record_id, record)
  records.value = [...map.values()].sort((a, b) => a.seq - b.seq)
}

function mergeTurns(incoming: TraceTurn[]): void {
  const map = new Map(turns.value.map((turn) => [turn.turn_id, turn]))
  for (const turn of incoming) map.set(turn.turn_id, turn)
  turns.value = [...map.values()].sort((a, b) => a.turn_index - b.turn_index)
}

const displayRecords = computed(() => {
  if (!range.value) return records.value
  return records.value.filter((record) => {
    const start = record.started_at ?? 0
    const end = record.ended_at ?? start
    return end >= range.value!.start && start <= range.value!.end
  })
})

const rows = computed<Row[]>(() => {
  const grouped = new Map<string, TraceRecord[]>()
  for (const record of displayRecords.value) {
    const list = grouped.get(record.turn_id) ?? []
    list.push(record)
    grouped.set(record.turn_id, list)
  }
  const result: Row[] = []
  for (const turn of turns.value) {
    const turnRecords = grouped.get(turn.turn_id) ?? []
    if (!turnRecords.length && range.value) continue
    result.push({ key: `turn-${turn.turn_id}`, type: 'turn', turn })
    if (collapsed.value.has(turn.turn_id)) continue
    for (const record of turnRecords)
      result.push({ key: record.record_id, type: 'record', record, turn })
  }
  return result
})

const startIndex = computed(() =>
  Math.max(0, Math.floor(scrollTop.value / ROW_HEIGHT) - OVERSCAN),
)
const endIndex = computed(() =>
  Math.min(
    rows.value.length,
    Math.ceil((scrollTop.value + viewportHeight.value) / ROW_HEIGHT) + OVERSCAN,
  ),
)
const visibleRows = computed(() =>
  rows.value.slice(startIndex.value, endIndex.value).map((row, index) => ({
    ...row,
    top: (startIndex.value + index) * ROW_HEIGHT,
  })),
)
const totalHeight = computed(() => rows.value.length * ROW_HEIGHT)

function onLedgerScroll(): void {
  const el = scrollEl.value
  if (!el) return
  scrollTop.value = el.scrollTop
  if (el.scrollTop < 60 && hasMoreBefore.value && !loadingOlder.value) void loadOlder()
}

async function loadLatest(): Promise<void> {
  if (!props.threadId) return
  loading.value = true
  errorText.value = ''
  try {
    const page = await api.trace(props.threadId, { limit: 100 })
    records.value = page.records
    turns.value = page.turns
    hasMoreBefore.value = page.has_more_before
    maxSeq.value = page.max_seq
    running.value = page.running
    capture.value = page.capture
    await nextTick()
    if (scrollEl.value) {
      scrollEl.value.scrollTop = scrollEl.value.scrollHeight
      scrollTop.value = scrollEl.value.scrollTop
    }
    if (props.initialRecord) {
      const hit = records.value.find((record) => record.record_id === props.initialRecord)
      if (hit) void openRecord(hit)
      else void openRecordById(props.initialRecord)
    }
  } catch (error) {
    errorText.value = error instanceof Error ? error.message : '加载轨迹失败'
  } finally {
    loading.value = false
  }
}

async function loadOlder(): Promise<void> {
  if (!props.threadId || loadingOlder.value) return
  const first = records.value[0]
  if (!first) return
  loadingOlder.value = true
  const el = scrollEl.value
  const oldHeight = el?.scrollHeight ?? 0
  const oldTop = el?.scrollTop ?? 0
  try {
    const page = await api.trace(props.threadId, { before_seq: first.seq, limit: 100 })
    mergeRecords(page.records)
    mergeTurns(page.turns)
    hasMoreBefore.value = page.has_more_before
    await nextTick()
    if (el) {
      el.scrollTop = oldTop + (el.scrollHeight - oldHeight)
      scrollTop.value = el.scrollTop
    }
  } catch (error) {
    errorText.value = error instanceof Error ? error.message : '加载更早记录失败'
  } finally {
    loadingOlder.value = false
  }
}

async function poll(): Promise<void> {
  if (!props.threadId) return
  try {
    const page = await api.trace(props.threadId, { after_seq: maxSeq.value, limit: 200 })
    mergeRecords(page.records)
    mergeTurns(page.turns)
    maxSeq.value = page.max_seq
    capture.value = page.capture
    running.value = page.running
  } catch {
    // 增量失败保留现有数据
  }
}

function stopPolling(): void {
  if (pollTimer) {
    clearInterval(pollTimer)
    pollTimer = null
  }
}

function ensurePolling(): void {
  if (pollTimer || (!running.value && !props.busy)) return
  pollTimer = setInterval(() => {
    if (!running.value && !props.busy) {
      stopPolling()
      return
    }
    void poll()
  }, 1000)
}

async function openRecord(record: TraceRecord): Promise<void> {
  selected.value = record
  activePart.value = 'overview'
  partContent.value = ''
  partMeta.value = null
  detailLoading.value = true
  try {
    detail.value = await api.traceRecord(props.threadId, record.record_id)
  } catch (error) {
    detail.value = null
    errorText.value = error instanceof Error ? error.message : '加载记录详情失败'
  } finally {
    detailLoading.value = false
  }
}

/** 深链接指向的记录不在当前窗口时，按 record_id 直接打开检查器。 */
async function openRecordById(recordId: string): Promise<void> {
  try {
    const result = await api.traceRecord(props.threadId, recordId)
    selected.value = result
    detail.value = result
    activePart.value = 'overview'
  } catch {
    // 记录不存在或已被清理：保留账本，不弹错误打断
  }
}

async function openPart(part: string): Promise<void> {
  const current = detail.value
  if (!current) return
  activePart.value = part
  if (part === 'overview') return
  partContent.value = ''
  partMeta.value = current.parts.find((item) => item.part === part) ?? null
  try {
    const result = await api.tracePart(props.threadId, current.record_id, part)
    partContent.value = result.content
    partMeta.value = {
      part: result.part,
      content_type: result.content_type,
      original_bytes: result.original_bytes,
      truncated: result.truncated ? 1 : 0,
      sha256: result.sha256,
      chars: result.content.length,
    }
  } catch (error) {
    partContent.value = error instanceof Error ? error.message : '加载 part 失败'
  }
}

function closeInspector(): void {
  selected.value = null
  detail.value = null
  partContent.value = ''
  activePart.value = 'overview'
}

function onSearchInput(): void {
  if (searchTimer.value) clearTimeout(searchTimer.value)
  searchTimer.value = setTimeout(() => void runSearch(), 220)
}

async function runSearch(): Promise<void> {
  const query = searchQuery.value.trim()
  if (!query) {
    searchActive.value = false
    matched.value = new Set()
    return
  }
  try {
    const result = await api.traceSearch(props.threadId, query)
    matched.value = new Set(result.record_ids)
    searchActive.value = true
  } catch (error) {
    errorText.value = error instanceof Error ? error.message : '检索失败'
  }
}

function isDimmed(record: TraceRecord): boolean {
  return searchActive.value && !matched.value.has(record.record_id)
}

function toggleTurn(turnId: string): void {
  const next = new Set(collapsed.value)
  if (next.has(turnId)) next.delete(turnId)
  else next.add(turnId)
  collapsed.value = next
}

const domain = computed(() => {
  if (domainOverride.value) return domainOverride.value
  let start = Number.POSITIVE_INFINITY
  let end = 0
  for (const record of records.value) {
    if (record.started_at) start = Math.min(start, record.started_at)
    end = Math.max(end, record.ended_at ?? record.started_at ?? 0)
  }
  if (!Number.isFinite(start) || end <= start) {
    const now = Date.now() / 1000
    return { start: now - 60, end: now }
  }
  const padding = Math.max((end - start) * 0.03, 0.02)
  return { start: start - padding, end: end + padding }
})

function laneOf(record: TraceRecord): number {
  if (record.kind === 'tool' || record.kind === 'subtool') return 3
  if (record.kind === 'message' || record.kind === 'compacted') return 2
  return 1
}

const spans = computed<Span[]>(() => {
  const { start, end } = domain.value
  const total = Math.max(end - start, 0.001)
  return records.value
    .filter((record) => record.started_at || record.ended_at)
    .map((record) => {
      const leftTime = record.started_at ?? record.ended_at ?? start
      const rightTime = record.ended_at ?? leftTime
      return {
        record,
        lane: laneOf(record),
        left: Math.max(0, Math.min(100, ((leftTime - start) / total) * 100)),
        width: Math.max(0.35, Math.min(100, ((rightTime - leftTime) / total) * 100)),
      }
    })
})

function ratioAt(clientX: number): number {
  const el = timelineBody.value
  if (!el) return 0
  const rect = el.getBoundingClientRect()
  return Math.max(0, Math.min(1, (clientX - rect.left) / rect.width))
}

function timeAtRatio(ratio: number): number {
  return domain.value.start + ratio * (domain.value.end - domain.value.start)
}

function onTimelineDown(event: PointerEvent): void {
  if (event.button !== 0) return
  const el = timelineBody.value
  if (!el) return
  dragging = { start: timeAtRatio(ratioAt(event.clientX)) }
  el.setPointerCapture(event.pointerId)
  range.value = null
}

function onTimelineMove(event: PointerEvent): void {
  if (!dragging) return
  const current = timeAtRatio(ratioAt(event.clientX))
  range.value = {
    start: Math.min(dragging.start, current),
    end: Math.max(dragging.start, current),
  }
}

function onTimelineUp(event: PointerEvent): void {
  if (!dragging) return
  const el = timelineBody.value
  if (el) el.releasePointerCapture(event.pointerId)
  const total = domain.value.end - domain.value.start
  if (range.value && range.value.end - range.value.start < total * 0.005) range.value = null
  dragging = null
}

function onWheel(event: WheelEvent): void {
  event.preventDefault()
  const { start, end } = domain.value
  const total = end - start
  if (total <= 0) return
  const anchor = timeAtRatio(ratioAt(event.clientX))
  const factor = event.deltaY > 0 ? 1.25 : 0.8
  domainOverride.value = {
    start: anchor - (anchor - start) * factor,
    end: anchor + (end - anchor) * factor,
  }
}

function clearRange(): void {
  range.value = null
  domainOverride.value = null
}

function formatTime(value?: number | null): string {
  if (!value) return '不可用'
  const date = new Date(value * 1000)
  return `${date.toLocaleTimeString('zh-CN', { hour12: false })}.${String(date.getMilliseconds()).padStart(3, '0')}`
}

function formatDuration(value?: number | null): string {
  if (value === null || value === undefined) return '不可用'
  return value < 1000 ? `${value}ms` : `${(value / 1000).toFixed(2)}s`
}

function formatTokens(record: TraceRecord): string {
  const parts: string[] = []
  if (record.input_tokens !== null && record.input_tokens !== undefined)
    parts.push(`in ${record.input_tokens}`)
  if (record.output_tokens !== null && record.output_tokens !== undefined)
    parts.push(`out ${record.output_tokens}`)
  if (record.reasoning_tokens) parts.push(`think ${record.reasoning_tokens}`)
  if (record.cache_read_tokens) parts.push(`cache ${record.cache_read_tokens}`)
  return parts.length ? parts.join(' · ') : '未报告用量'
}

function kindClass(kind: string): string {
  return `kind-${kind}`
}

function onKeydown(event: KeyboardEvent): void {
  if (event.key !== 'Escape') return
  if (selected.value) closeInspector()
  else if (range.value || domainOverride.value) clearRange()
}

function onResize(): void {
  if (scrollEl.value) viewportHeight.value = scrollEl.value.clientHeight
}

watch(
  () => props.threadId,
  () => {
    stopPolling()
    records.value = []
    turns.value = []
    selected.value = null
    detail.value = null
    range.value = null
    domainOverride.value = null
    void loadLatest().then(() => ensurePolling())
  },
  { immediate: true },
)

watch(
  () => props.busy,
  () => ensurePolling(),
)

onMounted(() => {
  window.addEventListener('keydown', onKeydown)
  onResize()
  resizeObserver = new ResizeObserver(onResize)
  if (scrollEl.value) resizeObserver.observe(scrollEl.value)
  void nextTick(() => {
    if (scrollEl.value && records.value.length) {
      scrollEl.value.scrollTop = scrollEl.value.scrollHeight
      scrollTop.value = scrollEl.value.scrollTop
    }
  })
})

onBeforeUnmount(() => {
  stopPolling()
  window.removeEventListener('keydown', onKeydown)
  resizeObserver?.disconnect()
  if (searchTimer.value) clearTimeout(searchTimer.value)
})
</script>

<template>
  <section class="trajectory">
    <header class="trajectory-toolbar">
      <div class="trajectory-title">
        <strong>轨迹</strong>
        <Tag v-if="capture.enabled" color="green">采集中</Tag>
        <Tag v-else>采集未开启</Tag>
        <span class="muted">{{ records.length }} 条记录 · {{ turns.length }} 轮</span>
        <Tooltip v-if="capture.dropped" :title="`队列满丢弃 ${capture.dropped} 条`">
          <Tag color="orange"><WarningOutlined /> 不完整</Tag>
        </Tooltip>
      </div>
      <div class="trajectory-actions">
        <Input
          v-model:value="searchQuery"
          allow-clear
          size="small"
          placeholder="搜索当前会话（空格分词 AND）"
          class="trajectory-search"
          @input="onSearchInput"
        >
          <template #prefix><SearchOutlined /></template>
        </Input>
        <Button
          size="small"
          class="trajectory-refresh"
          :loading="loading"
          aria-label="刷新"
          @click="loadLatest"
        >
          <template #icon><ReloadOutlined /></template>
        </Button>
      </div>
    </header>

    <Alert
      v-if="errorText"
      class="trajectory-error"
      type="error"
      :message="errorText"
      closable
      @close="errorText = ''"
    />

    <div class="trajectory-body">
      <div class="trajectory-main">
        <div class="timeline" @contextmenu.prevent="clearRange">
          <div class="timeline-labels"><span>输入</span><span>模型</span><span>工具</span></div>
          <div
            ref="timelineBody"
            class="timeline-body"
            @pointerdown="onTimelineDown"
            @pointermove="onTimelineMove"
            @pointerup="onTimelineUp"
            @pointercancel="onTimelineUp"
            @wheel="onWheel"
          >
            <div v-for="lane in 3" :key="lane" class="timeline-lane" />
            <button
              v-for="span in spans"
              :key="`${span.record.record_id}-${span.lane}`"
              class="timeline-span"
              :class="[
                kindClass(span.record.kind),
                { selected: selected?.record_id === span.record.record_id },
              ]"
              :style="{
                left: `${span.left}%`,
                width: `${span.width}%`,
                top: `${(span.lane - 1) * 15 + 1}px`,
              }"
              :title="`${span.record.label} · ${formatDuration(span.record.duration_ms)}`"
              @click.stop="openRecord(span.record)"
            />
            <div
              v-if="range"
              class="timeline-range"
              :style="{
                left: `${Math.max(0, ((range.start - domain.start) / (domain.end - domain.start)) * 100)}%`,
                width: `${Math.min(100, ((range.end - range.start) / (domain.end - domain.start)) * 100)}%`,
              }"
            />
          </div>
        </div>

        <div class="trajectory-toolbar secondary">
          <span class="muted">{{
            range ? '已按时间区间过滤' : '拖动时间线选择区间 · 滚轮缩放 · 右键清除'
          }}</span>
          <Button v-if="range" size="small" type="link" @click="clearRange">清除区间</Button>
          <Button
            size="small"
            type="link"
            :disabled="!hasMoreBefore"
            :loading="loadingOlder"
            @click="loadOlder"
            >加载更早</Button
          >
        </div>

        <div class="ledger-head">
          <span class="col-event">事件</span>
          <span class="col-summary">摘要</span>
          <span class="col-time">耗时</span>
          <span class="col-token">用量</span>
          <span class="col-model">模型 / 工具</span>
        </div>

        <div ref="scrollEl" class="ledger-scroll" @scroll="onLedgerScroll">
          <Spin v-if="loading && !records.length" />
          <Empty v-if="!loading && !records.length" description="暂无轨迹" />
          <div v-else class="ledger-spacer" :style="{ height: `${totalHeight}px` }">
            <div
              v-for="row in visibleRows"
              :key="row.key"
              class="ledger-row"
              :class="{
                'turn-row': row.type === 'turn',
                'is-dimmed': row.record && isDimmed(row.record),
                selected: row.record && selected?.record_id === row.record.record_id,
              }"
              :style="{ transform: `translateY(${row.top}px)` }"
              @click="row.record && openRecord(row.record)"
            >
              <template v-if="row.type === 'turn' && row.turn">
                <span class="col-event turn-label" @click.stop="toggleTurn(row.turn.turn_id)">
                  <DownOutlined v-if="!collapsed.has(row.turn.turn_id)" />
                  <RightOutlined v-else />
                  第 {{ row.turn.turn_index }} 轮
                </span>
                <span class="col-summary">
                  {{ row.turn.user_preview || '—' }}
                  <Tag v-if="row.turn.status === 'running'" color="blue">运行中</Tag>
                  <Tag v-else-if="row.turn.status === 'waiting'" color="orange">等待审批/回答</Tag>
                  <Tag v-else-if="row.turn.status === 'error'" color="red">失败</Tag>
                  <Tag v-else-if="row.turn.status === 'aborted'">已中断</Tag>
                  <Tag v-if="row.turn.incomplete" color="orange">不完整</Tag>
                </span>
                <span class="col-time">{{
                  row.turn.ended_at
                    ? formatDuration(Math.round((row.turn.ended_at - row.turn.started_at) * 1000))
                    : '运行中'
                }}</span>
                <span class="col-token" />
                <span class="col-model">{{ row.turn.model || '—' }}</span>
              </template>
              <template v-else-if="row.record">
                <span class="col-event">
                  <span class="seq">#{{ row.record.seq }}</span>
                  <span class="kind-tag" :class="kindClass(row.record.kind)">{{
                    row.record.label || row.record.kind
                  }}</span>
                </span>
                <span class="col-summary" :title="row.record.summary">{{
                  row.record.summary || '—'
                }}</span>
                <span class="col-time">{{ formatDuration(row.record.duration_ms) }}</span>
                <span class="col-token" :title="formatTokens(row.record)">{{
                  formatTokens(row.record)
                }}</span>
                <span class="col-model">{{ row.record.tool_name || row.record.model || '—' }}</span>
              </template>
            </div>
          </div>
        </div>
      </div>

      <aside v-if="selected" class="inspector" aria-label="轨迹记录检查器">
        <header class="inspector-head">
          <div>
            <strong>{{ selected.label || selected.kind }}</strong>
            <span class="muted">#{{ selected.seq }} · {{ selected.record_id }}</span>
          </div>
          <Button size="small" type="text" aria-label="关闭检查器" @click="closeInspector"
            ><CloseOutlined
          /></Button>
        </header>
        <div class="inspector-tabs">
          <button :class="{ active: activePart === 'overview' }" @click="openPart('overview')"
            >概述</button
          >
          <button
            v-for="part in detail?.parts ?? []"
            :key="part.part"
            :class="{ active: activePart === part.part }"
            @click="openPart(part.part)"
            >{{ part.part }}</button
          >
        </div>
        <div class="inspector-content">
          <Spin v-if="detailLoading" />
          <template v-else-if="activePart === 'overview' && detail">
            <dl>
              <dt>类型</dt><dd>{{ detail.kind }}</dd> <dt>状态</dt><dd>{{ detail.status }}</dd>
              <dt>开始</dt><dd>{{ formatTime(detail.started_at) }}</dd> <dt>结束</dt
              ><dd>{{ formatTime(detail.ended_at) }}</dd> <dt>耗时</dt
              ><dd>{{ formatDuration(detail.duration_ms) }}</dd> <dt>TTFT</dt
              ><dd>{{
                detail.ttft_ms === null || detail.ttft_ms === undefined
                  ? '不可用'
                  : `${detail.ttft_ms}ms`
              }}</dd>
              <dt>用量</dt><dd>{{ formatTokens(detail) }}</dd> <dt>结束原因</dt
              ><dd>{{ detail.finish_reason || '不可用' }}</dd> <dt>模型</dt
              ><dd>{{ detail.model || '—' }}</dd> <dt>工具</dt
              ><dd>{{ detail.tool_name || '—' }}</dd> <dt>call id</dt
              ><dd>{{ detail.call_id || '—' }}</dd> <dt>错误</dt
              ><dd>{{ detail.error_message || '—' }}</dd>
            </dl>
            <p class="muted"
              >parts：{{ (detail.parts ?? []).map((item) => item.part).join(' · ') || '无' }}</p
            >
          </template>
          <template v-else>
            <div v-if="partMeta" class="part-meta">
              <span>{{ partMeta.content_type }}</span>
              <span>{{ partMeta.original_bytes }} bytes</span>
              <span>{{ partMeta.chars }} chars</span>
              <Tag v-if="partMeta.truncated" color="orange">已截断</Tag>
            </div>
            <pre v-if="partContent">{{ partContent }}</pre>
            <p v-else class="muted">正在加载…</p>
          </template>
        </div>
      </aside>
    </div>
  </section>
</template>

<style scoped>
.trajectory {
  display: flex;
  flex-direction: column;
  min-height: 0;
  height: 100%;
  background: #fff;
  color: #1f2329;
}
.trajectory-toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  min-height: 46px;
  padding: 6px 12px;
  border-bottom: 0.5px solid #e5e6eb;
  position: sticky;
  top: 0;
  z-index: 3;
  background: inherit;
}
.trajectory-toolbar.secondary {
  min-height: 34px;
  padding: 2px 10px;
  border-bottom: 0.5px solid #e5e6eb;
}
.trajectory-title,
.trajectory-actions {
  display: flex;
  align-items: center;
  gap: 8px;
  min-width: 0;
}
.trajectory-title strong {
  font-size: 13px;
}
.trajectory-search {
  width: 260px;
}
.trajectory-refresh {
  display: inline-flex;
  align-items: center;
  justify-content: center;
}
.muted {
  color: #86909c;
  font-size: 11px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.trajectory-error {
  margin: 8px 12px;
}
.trajectory-body {
  display: flex;
  min-height: 0;
  flex: 1;
}
.trajectory-main {
  display: flex;
  flex-direction: column;
  min-width: 0;
  flex: 1;
}
.timeline {
  display: flex;
  height: 54px;
  border-bottom: 0.5px solid #e5e6eb;
  padding: 3px 0;
}
.timeline-labels {
  width: 44px;
  display: flex;
  flex-direction: column;
  justify-content: space-around;
  font-size: 10px;
  color: #86909c;
  text-align: right;
  padding-right: 6px;
}
.timeline-body {
  position: relative;
  flex: 1;
  cursor: crosshair;
  touch-action: none;
  overflow: hidden;
}
.timeline-lane {
  height: 15px;
  margin: 1px 0;
  border-top: 0.5px dashed #e5e6eb;
}
.timeline-span {
  position: absolute;
  height: 8px;
  min-width: 2px;
  border: 0;
  border-radius: 1px;
  padding: 0;
  cursor: pointer;
  background: #8c8c8c;
}
.timeline-span.kind-user {
  background: #1677ff;
}
.timeline-span.kind-context {
  background: #52c41a;
}
.timeline-span.kind-message {
  background: #722ed1;
}
.timeline-span.kind-tool {
  background: #d48806;
}
.timeline-span.kind-subtool {
  background: #faad14;
}
.timeline-span.kind-approval {
  background: #fa8c16;
}
.timeline-span.selected {
  outline: 1px solid #1677ff;
  outline-offset: 1px;
}
.timeline-range {
  position: absolute;
  top: 0;
  bottom: 0;
  background: rgba(22, 119, 255, 0.12);
  border-left: 1px solid #1677ff;
  border-right: 1px solid #1677ff;
  pointer-events: none;
}
.ledger-head,
.ledger-row {
  display: grid;
  grid-template-columns: 138px minmax(160px, 1fr) 82px 260px 128px;
  align-items: center;
  gap: 6px;
  padding: 0 8px;
  font-size: 12px;
}
.ledger-head {
  height: 28px;
  font-size: 11px;
  color: #86909c;
  border-bottom: 0.5px solid #e5e6eb;
  background: #fff;
  position: sticky;
  top: 0;
  z-index: 2;
}
.ledger-scroll {
  position: relative;
  flex: 1;
  min-height: 0;
  overflow: auto;
}
.ledger-spacer {
  position: relative;
  width: 100%;
}
.ledger-row {
  position: absolute;
  left: 0;
  right: 0;
  height: 30px;
  border-bottom: 0.5px solid #f0f1f3;
  cursor: pointer;
}
.ledger-row:hover {
  background: #f7f8fa;
}
.ledger-row.selected {
  background: rgba(22, 119, 255, 0.08);
  box-shadow: inset 3px 0 0 #1677ff;
}
.ledger-row.is-dimmed {
  opacity: 0.24;
}
.ledger-row.turn-row {
  background: #fafafa;
  font-weight: 500;
}
.col-summary,
.col-token,
.col-model {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.col-time,
.col-token {
  font-variant-numeric: tabular-nums;
  color: #4e5969;
}
.col-event {
  display: flex;
  align-items: center;
  gap: 5px;
  overflow: hidden;
}
.seq {
  width: 28px;
  color: #a9aeb8;
  font-variant-numeric: tabular-nums;
  text-align: right;
}
.kind-tag {
  display: inline-block;
  max-width: 92px;
  height: 19px;
  line-height: 19px;
  padding: 0 5px;
  border-radius: 2px;
  font-size: 10px;
  font-weight: 650;
  color: #fff;
  background: #8c8c8c;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.kind-tag.kind-user {
  background: #1677ff;
}
.kind-tag.kind-context {
  background: #52c41a;
}
.kind-tag.kind-message {
  background: #722ed1;
}
.kind-tag.kind-tool {
  background: #d48806;
}
.kind-tag.kind-subtool {
  background: #faad14;
}
.kind-tag.kind-approval {
  background: #fa8c16;
}
.turn-label {
  cursor: pointer;
  color: #4e5969;
  white-space: nowrap;
}
.inspector {
  width: clamp(320px, 30vw, 440px);
  min-width: 320px;
  border-left: 0.5px solid #e5e6eb;
  display: flex;
  flex-direction: column;
  min-height: 0;
}
.inspector-head {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 8px;
  padding: 8px 10px;
  min-height: 42px;
  border-bottom: 0.5px solid #e5e6eb;
}
.inspector-head strong,
.inspector-head span {
  display: block;
}
.inspector-head strong {
  font-size: 13px;
}
.inspector-tabs {
  display: flex;
  gap: 2px;
  overflow-x: auto;
  padding: 4px 6px;
  border-bottom: 0.5px solid #e5e6eb;
}
.inspector-tabs button {
  border: 0;
  background: transparent;
  padding: 3px 6px;
  border-radius: 3px;
  cursor: pointer;
  font-size: 11px;
  white-space: nowrap;
  color: #4e5969;
}
.inspector-tabs button.active {
  background: rgba(22, 119, 255, 0.1);
  color: #1677ff;
}
.inspector-content {
  flex: 1;
  min-height: 0;
  overflow: auto;
  padding: 10px;
  font-size: 13px;
  line-height: 20px;
}
.inspector-content dl {
  display: grid;
  grid-template-columns: 84px minmax(0, 1fr);
  gap: 4px 8px;
  margin: 0;
}
.inspector-content dt {
  color: #86909c;
  font-size: 11px;
}
.inspector-content dd {
  margin: 0;
  word-break: break-all;
}
.inspector-content pre {
  margin: 6px 0 0;
  padding: 8px;
  border: 0.5px solid #e5e6eb;
  border-radius: 4px;
  background: #fafafa;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace;
  font-size: 12px;
  line-height: 19px;
  white-space: pre-wrap;
  word-break: break-all;
  tab-size: 2;
}
.part-meta {
  display: flex;
  gap: 8px;
  align-items: center;
  color: #86909c;
  font-size: 11px;
  margin-bottom: 4px;
}
@media (max-width: 1100px) {
  .trajectory-search {
    width: 180px;
  }
  .inspector {
    width: 340px;
    min-width: 300px;
  }
}
@media (max-width: 900px) {
  .inspector {
    position: absolute;
    right: 0;
    top: 0;
    bottom: 0;
    z-index: 5;
    background: #fff;
    box-shadow: -8px 0 24px rgba(0, 0, 0, 0.12);
  }
  .ledger-head,
  .ledger-row {
    grid-template-columns: 110px minmax(140px, 1fr) 70px 140px;
  }
  .col-model {
    display: none;
  }
}
@media (prefers-reduced-motion: reduce) {
  * {
    transition: none !important;
  }
}
</style>
