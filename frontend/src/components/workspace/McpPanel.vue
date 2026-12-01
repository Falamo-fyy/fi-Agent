<script setup lang="ts">
/**
 * 工作区「MCP」面板：外部工具 server 的运行态与配置入口。
 *
 * 两层开关必须同时展示，否则用户会疑惑「勾了为什么没生效」：
 *   - 部署级 ``MCP_ENABLED``（环境变量 / .env，面板只读）；
 *   - 文档级 ``config.enabled``（可在 JSON 编辑器里改）。
 *
 * 配置以整份 JSON 编辑：``PUT /api/mcp-servers`` 先校验再落盘再热应用，
 * 校验失败时磁盘与运行时都不变，因此这里只要把错误原样展示即可。
 */
import { computed, onMounted, ref, watch } from 'vue'
import { Button, Input, Modal, Spin, Tag, Tooltip } from 'ant-design-vue'
import { ApiOutlined, ReloadOutlined } from '@ant-design/icons-vue'
import { api } from '../../api'
import type { McpConfigResponse, McpServerRuntime } from '../../types'

const props = defineProps<{ refreshToken?: number }>()

const data = ref<McpConfigResponse | null>(null)
const loading = ref(false)
const errorText = ref('')

const overview = computed(() => {
  const runtime = data.value?.runtime
  if (!runtime) return ''
  return `${runtime.servers.length} 个 server · 已注册 ${runtime.registered_count} 个 · ${runtime.tool_count} 个工具`
})

function stateColor(state: string): string {
  if (state === 'connected') return 'green'
  if (state === 'connecting') return 'blue'
  if (state === 'disconnected') return 'red'
  return 'default'
}

function stateLabel(state: string): string {
  if (state === 'connected') return '已连接'
  if (state === 'connecting') return '连接中'
  if (state === 'disconnected') return '已断开'
  if (state === 'closed') return '已关闭'
  return state
}

function serverTitle(server: McpServerRuntime): string {
  return `${server.name}（${server.transport}）`
}

async function load() {
  loading.value = true
  errorText.value = ''
  try {
    data.value = await api.mcpServers()
  } catch (error) {
    errorText.value = error instanceof Error ? error.message : '读取 MCP 配置失败'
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

/* ------------------------------------------------------------------ 编辑器 */
const editorOpen = ref(false)
const saving = ref(false)
const editorError = ref('')
const draft = ref('')

function openEditor() {
  draft.value = JSON.stringify(data.value?.config ?? { enabled: true, servers: {} }, null, 2)
  editorError.value = ''
  editorOpen.value = true
}

async function submit() {
  let document: Record<string, unknown>
  try {
    document = JSON.parse(draft.value) as Record<string, unknown>
  } catch (error) {
    editorError.value = `JSON 解析失败：${error instanceof Error ? error.message : '格式错误'}`
    return
  }
  if (!document || typeof document !== 'object' || Array.isArray(document)) {
    editorError.value = '顶层必须是 JSON 对象'
    return
  }
  saving.value = true
  editorError.value = ''
  try {
    data.value = await api.saveMcpServers(document)
    editorOpen.value = false
  } catch (error) {
    editorError.value = error instanceof Error ? error.message : '保存失败'
  } finally {
    saving.value = false
  }
}

onMounted(load)
</script>

<template>
  <div class="ws-tools">
    <div class="ws-toolbar">
      <div class="ws-root">
        <ApiOutlined class="ws-root-icon" />
        <span class="ws-root-path" :title="data?.path">{{ data?.path || 'MCP 配置' }}</span>
      </div>
      <Tooltip title="刷新运行态">
        <Button type="text" size="small" :loading="loading" @click="load">
          <template #icon><ReloadOutlined /></template>
        </Button>
      </Tooltip>
      <Tooltip title="编辑配置">
        <Button type="text" size="small" :disabled="!data" @click="openEditor">编辑配置</Button>
      </Tooltip>
    </div>

    <div v-if="data" class="ws-tools-summary">
      {{ overview }}
      <Tag v-if="!data.deployment_enabled" color="orange">部署级未启用（MCP_ENABLED=false）</Tag>
      <Tag v-else-if="!data.runtime.enabled" color="orange">配置已关闭（enabled=false）</Tag>
    </div>

    <div class="ws-tools-scroll">
      <div v-if="loading && !data" class="ws-state"><Spin size="small" /> 正在读取 MCP 状态…</div>
      <div v-else-if="errorText" class="ws-state ws-state-error">{{ errorText }}</div>
      <div v-else-if="data && !data.runtime.servers.length" class="ws-state">
        还没有 MCP server。点右上角「编辑配置」按 mcp.servers.example.json 的格式添加。
      </div>
      <div v-else-if="data" class="ws-tools-list">
        <div
          v-for="server in data.runtime.servers"
          :key="server.name"
          class="ws-tool-row"
          :class="{ off: !server.registered }"
        >
          <span class="ws-tool-icon"><ApiOutlined /></span>
          <div class="ws-tool-text">
            <div class="ws-tool-line">
              <span class="ws-tool-label" :title="serverTitle(server)">{{ server.name }}</span>
              <Tag :color="stateColor(server.connection_state)">
                {{ stateLabel(server.connection_state) }}
              </Tag>
              <Tag v-if="server.approval" class="mcp-tag">需审批</Tag>
              <Tag class="mcp-tag">{{ server.tool_count }} 个工具</Tag>
            </div>
            <p class="ws-tool-summary">
              {{ server.transport }} · {{ server.registered ? '已注册' : '未注册' }}
            </p>
            <p v-if="server.error" class="mcp-error">{{ server.error }}</p>
          </div>
        </div>
      </div>
    </div>

    <Modal
      v-model:open="editorOpen"
      title="编辑 MCP 配置"
      ok-text="校验并保存"
      cancel-text="取消"
      :confirm-loading="saving"
      :width="760"
      @ok="submit"
    >
      <div class="mcp-editor">
        <p class="mcp-hint">
          保存时先校验再落盘再热应用：校验失败不会改动磁盘与运行中的连接。
          字段说明见仓库根目录的 mcp.servers.example.json。
        </p>
        <Input.TextArea v-model:value="draft" :rows="20" class="mcp-textarea" spellcheck="false" />
        <p v-if="editorError" class="mcp-error">{{ editorError }}</p>
      </div>
    </Modal>
  </div>
</template>

<style scoped>
.mcp-tag {
  font-size: 11px;
}
.mcp-error {
  margin: 4px 0 0;
  font-size: 12px;
  color: #dc2626;
  word-break: break-word;
}
.mcp-editor {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.mcp-hint {
  margin: 0;
  font-size: 12px;
  color: #a8a29e;
  line-height: 1.6;
}
.mcp-textarea {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 12px;
  line-height: 1.6;
}
</style>
