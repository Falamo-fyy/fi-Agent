<script setup lang="ts">
/**
 * 右侧工作区抽屉（官方 ant-design-vue Drawer）。
 *
 * 扩展约定：抽屉本身只负责「开关 + 功能面板注册表」，不关心任何面板的内容。
 * 未来增加功能时，只需两步：
 *   1. 在 components/workspace/ 下新建一个面板组件；
 *   2. 在下面的 panels 数组里登记 { key, label, icon, component }。
 * 左侧 rail 会自动多一个入口，抽屉布局、开关状态、刷新时机都不用改。
 *
 * 面板可选声明 ``refreshToken?: number`` prop：App 在一轮对话结束后会递增它，
 * 抽屉把变化透传给当前面板，由面板决定是否需要重新拉数据（如文件树）。
 *
 * 左边缘的拖拽手柄调整 ``v-model:width``：App 同时用它同步主区留白，
 * 因此拖的是「抽屉 / 聊天区」的分界比例，而不是单纯把浮层拉宽。
 */
import { computed, onBeforeUnmount, ref } from 'vue'
import type { Component } from 'vue'
import { Drawer, Tooltip } from 'ant-design-vue'
import { ApiOutlined, FolderOpenOutlined, ReadOutlined, StopOutlined, ToolOutlined } from '@ant-design/icons-vue'
import { DEFAULT_WORKSPACE_WIDTH, clampWorkspaceWidth } from '../../composables/useWorkspaceWidth'
import FilesPanel from './FilesPanel.vue'
import McpPanel from './McpPanel.vue'
import ProcessesPanel from './ProcessesPanel.vue'
import SkillsPanel from './SkillsPanel.vue'
import ToolsPanel from './ToolsPanel.vue'

const props = defineProps<{
  open: boolean
  width: number
  refreshToken?: number
  threadId?: string
}>()
const emit = defineEmits<{
  'update:open': [value: boolean]
  'update:width': [value: number]
}>()

/** 把父组件的 v-model:open 代理给官方 Drawer。 */
const drawerOpen = computed({
  get: () => props.open,
  set: (value: boolean) => emit('update:open', value),
})

/* ------------------------------------------------------------ 拖拽调整宽度 */
const resizing = ref(false)
/** 当前占视口的百分比，拖动时显示在手柄旁的浮标上。 */
const ratio = computed(() => Math.round((props.width / Math.max(1, window.innerWidth)) * 100))
let startX = 0
let startWidth = 0

function onResizeStart(event: PointerEvent) {
  if (event.button !== 0) return
  startX = event.clientX
  startWidth = props.width
  resizing.value = true
  // 拖动期间全局锁定光标 / 禁止选中文本，并暂时关掉主区的宽度过渡（否则手感粘滞）。
  document.body.classList.add('ws-resizing')
  window.addEventListener('pointermove', onResizeMove)
  window.addEventListener('pointerup', stopResize)
  window.addEventListener('pointercancel', stopResize)
}

function onResizeMove(event: PointerEvent) {
  // 手柄在抽屉左边缘：往左拖 = 变宽，往右拖 = 变窄。
  emit('update:width', clampWorkspaceWidth(startWidth + startX - event.clientX))
}

function stopResize() {
  if (!resizing.value) return
  resizing.value = false
  document.body.classList.remove('ws-resizing')
  window.removeEventListener('pointermove', onResizeMove)
  window.removeEventListener('pointerup', stopResize)
  window.removeEventListener('pointercancel', stopResize)
}

function onResizeDblClick() {
  emit('update:width', clampWorkspaceWidth(DEFAULT_WORKSPACE_WIDTH))
}

onBeforeUnmount(stopResize)

interface WorkspacePanel {
  key: string
  label: string
  icon: Component
  component: Component
}

const panels: WorkspacePanel[] = [
  { key: 'files', label: '文件', icon: FolderOpenOutlined, component: FilesPanel },
  { key: 'tools', label: '工具', icon: ToolOutlined, component: ToolsPanel },
  { key: 'skills', label: 'Skill', icon: ReadOutlined, component: SkillsPanel },
  { key: 'mcp', label: 'MCP', icon: ApiOutlined, component: McpPanel },
  { key: 'processes', label: '后台命令', icon: StopOutlined, component: ProcessesPanel },
]

const activeKey = ref(panels[0]!.key)
const activePanel = computed(() => panels.find((panel) => panel.key === activeKey.value) ?? panels[0]!)

/**
 * 官方 Drawer 的 after-open-change：抽屉动画结束后才挂载面板。
 * 面板的 onMounted 就是拉数据的时机——抽屉关着时不请求、不保留过期状态；
 * 每次重新打开都会拿到最新的工作目录。
 */
const contentReady = ref(false)
function afterOpenChange(open: boolean) {
  contentReady.value = open
}
</script>

<template>
  <Drawer
    v-model:open="drawerOpen"
    title="工作区"
    placement="right"
    class="workspace-drawer"
    :width="width"
    :mask="false"
    :mask-closable="false"
    :body-style="{ padding: '0', height: '100%', overflow: 'hidden' }"
    @after-open-change="afterOpenChange"
  >
    <div class="ws-body">
      <!-- 左边缘拖拽手柄：调整抽屉与聊天区的显示比例，双击恢复默认宽度 -->
      <div
        class="ws-resizer"
        role="separator"
        aria-orientation="vertical"
        aria-label="拖动调整工作区宽度"
        :aria-valuenow="ratio"
        aria-valuemin="20"
        aria-valuemax="80"
        :title="`拖动调整宽度 · 当前 ${ratio}%（双击恢复默认）`"
        @pointerdown="onResizeStart"
        @dblclick="onResizeDblClick"
      >
        <span v-if="resizing" class="ws-resizer-badge">{{ ratio }}%</span>
      </div>

      <!-- 功能入口：新增面板时自动增加一个图标，不需要改模板 -->
      <nav class="ws-rail" aria-label="工作区功能">
        <Tooltip v-for="panel in panels" :key="panel.key" :title="panel.label" placement="left">
          <button
            type="button"
            class="ws-rail-btn"
            :class="{ active: activeKey === panel.key }"
            :aria-label="panel.label"
            :aria-pressed="activeKey === panel.key"
            @click="activeKey = panel.key"
          >
            <component :is="panel.icon" />
          </button>
        </Tooltip>
      </nav>

      <section class="ws-panel">
        <!-- 后台命令面板需要 thread_id，单独渲染，避免把会话 id 透给其它面板 -->
        <ProcessesPanel
          v-if="contentReady && activePanel.key === 'processes'"
          :key="activePanel.key"
          :refresh-token="refreshToken"
          :thread-id="threadId"
        />
        <component
          v-else-if="contentReady"
          :is="activePanel.component"
          :key="activePanel.key"
          :refresh-token="refreshToken"
        />
      </section>
    </div>
  </Drawer>
</template>
