<script setup lang="ts">
/**
 * 工作区抽屉的第二个功能面板：当前 Agent 具备的工具（只读）。
 *
 * 页面只呈现用户视角的信息——工具名称、作用、是否可用。参数 schema、
 * 配置键、可见性策略与编排方式属于内部实现细节，保留在 GET /api/tools
 * 的契约里，不写在页面上。
 */
import { computed, onMounted, ref, watch } from 'vue'
import type { Component } from 'vue'
import { Button, Spin, Tag, Tooltip } from 'ant-design-vue'
import { ReloadOutlined } from '@ant-design/icons-vue'
import { api } from '../../api'
import { resolveToolMeta } from '../../toolMeta'
import type { AgentTool, ToolsResponse } from '../../types'

const props = defineProps<{ refreshToken?: number }>()

const data = ref<ToolsResponse | null>(null)
const loading = ref(false)
const errorText = ref('')

function iconOf(tool: AgentTool): Component {
  return resolveToolMeta(tool.name).icon
}
function labelOf(tool: AgentTool): string {
  return resolveToolMeta(tool.name).label
}
function summaryOf(tool: AgentTool): string {
  return resolveToolMeta(tool.name).summary
}

const overview = computed(() =>
  data.value ? `共 ${data.value.total_count} 个工具 · ${data.value.enabled_count} 个可用` : '',
)

async function load() {
  loading.value = true
  errorText.value = ''
  try {
    data.value = await api.agentTools()
  } catch (error) {
    errorText.value = error instanceof Error ? error.message : '读取工具清单失败'
  } finally {
    loading.value = false
  }
}

watch(
  () => props.refreshToken,
  (value, previous) => {
    if (value !== undefined && value !== previous) void load()
  },
)

onMounted(load)
</script>

<template>
  <div class="ws-tools">
    <div class="ws-toolbar">
      <div class="ws-root">
        <ToolOutlined class="ws-root-icon" />
        <span class="ws-root-path">Agent 工具</span>
      </div>
      <Tooltip title="刷新工具清单">
        <Button type="text" size="small" :loading="loading" @click="load">
          <template #icon><ReloadOutlined /></template>
        </Button>
      </Tooltip>
    </div>

    <div v-if="data" class="ws-tools-summary">{{ overview }}</div>

    <div class="ws-tools-scroll">
      <div v-if="loading && !data" class="ws-state"><Spin size="small" /> 正在读取工具清单…</div>
      <div v-else-if="errorText" class="ws-state ws-state-error">{{ errorText }}</div>
      <div v-else-if="data" class="ws-tools-list">
        <div v-for="tool in data.tools" :key="tool.name" class="ws-tool-row" :class="{ off: !tool.enabled }">
          <span class="ws-tool-icon"><component :is="iconOf(tool)" /></span>
          <div class="ws-tool-text">
            <div class="ws-tool-line">
              <span class="ws-tool-label">{{ labelOf(tool) }}</span>
              <Tag class="ws-tool-tag" :class="{ off: !tool.enabled }">
                {{ tool.enabled ? '可用' : '未启用' }}
              </Tag>
            </div>
            <p v-if="summaryOf(tool)" class="ws-tool-summary">{{ summaryOf(tool) }}</p>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>
