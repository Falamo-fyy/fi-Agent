<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { Actions, Bubble, Conversations, Sender, XProvider } from 'ant-design-x-vue'
import {
  DeleteOutlined,
  DownOutlined,
  FolderOpenOutlined,
  MenuFoldOutlined,
  MenuUnfoldOutlined,
  PlusOutlined,
  RobotOutlined,
} from '@ant-design/icons-vue'
import { h } from 'vue'
import { Alert, Button, Dropdown, Menu, Segmented } from 'ant-design-vue'
import { api } from './api'
import { buildDisplayRows } from './displayRows'
import { useSessions } from './composables/useSessions'
import { useChat } from './composables/useChat'
import { useWorkspaceWidth } from './composables/useWorkspaceWidth'
import ChatMessage from './components/chat/ChatMessage.vue'
import TrajectoryView from './components/chat/TrajectoryView.vue'
import ModelSettings from './components/settings/ModelSettings.vue'
import WorkspaceDrawer from './components/workspace/WorkspaceDrawer.vue'
import type { ModelFormat, ModelOption, QuestionAnswerPayload, SkillInfo } from './types'

const { sessions, activeId, ready, refresh, select, create, remove } = useSessions()
const { items, busy, errorText, send, decide, answer, load, stop } = useChat(
  () => activeId.value,
  () => void refresh(),
)

const input = ref('')
const health = ref<{ ok: boolean; model: string }>({ ok: false, model: '' })
const connecting = ref(true)

/** 主区视图：对话 / 轨迹（轨迹为只读事件账本，轮询跟随运行中的一轮）。 */
const viewMode = ref<'chat' | 'trajectory'>('chat')

/** 右侧工作区抽屉：默认关闭；宽度可拖动并记忆；一轮对话结束后递增 token 重新拉树。 */
const drawerOpen = ref(false)
const workspaceRefreshToken = ref(0)
const { workspaceWidth } = useWorkspaceWidth()

/* ---------------------------------------------------------------- 模型选择
 * 清单由后端 /api/models 提供：只含当前用户在「设置模型」里添加的自定义模型
 * （内置 MODEL / MODEL_OPTIONS 不再展示，仅在用户一条都没配时作为默认项返回）。
 * 选择记忆在 localStorage，刷新后沿用；实际生效位置是 POST /api/chat
 * 的 model 字段。自定义模型的凭据只存服务端，弹窗只拿到脱敏信息。 */
const MODEL_KEY = 'fiagent.model'
const models = ref<ModelOption[]>([])
const selectedModel = ref('')
const modelFormats = ref<ModelFormat[]>([])
const settingsOpen = ref(false)
const builtinModels = computed(() => models.value.filter((option) => !option.custom))
const customModels = computed(() => models.value.filter((option) => option.custom))

function shortModelName(id: string): string {
  const index = id.indexOf(':')
  return index >= 0 ? id.slice(index + 1) : id
}

const selectedModelLabel = computed(() => {
  const current = selectedModel.value || health.value.model
  const hit = models.value.find((option) => option.id === current)
  return hit ? hit.label : current ? shortModelName(current) : '未连接'
})

function onPickModel(id: string) {
  if (!models.value.some((option) => option.id === id)) return
  selectedModel.value = id
  localStorage.setItem(MODEL_KEY, id)
}

/** Menu 的 click 事件回调：__settings__ 打开设置弹窗，其余按模型 id 选中。 */
function onModelMenuClick(info: { key: string | number }) {
  const key = String(info.key)
  if (key === '__settings__') {
    settingsOpen.value = true
    return
  }
  onPickModel(key)
}

/** 设置弹窗保存 / 删除后刷新清单；新增项自动选中，删除当前项则回落默认模型。 */
async function onModelSettingsChanged(createdId?: string) {
  await loadModels()
  if (createdId && models.value.some((option) => option.id === createdId)) {
    onPickModel(createdId)
  } else if (!models.value.some((option) => option.id === selectedModel.value)) {
    selectedModel.value = models.value[0]?.id ?? ''
    if (selectedModel.value) localStorage.setItem(MODEL_KEY, selectedModel.value)
  }
}

/** Sender 的暴露方法（只用到 focus）。 */
const senderRef = ref<InstanceType<typeof Sender> | null>(null)

/**
 * footer 行的空白处不属于 textarea，点上去不会聚焦；这里手动聚焦，
 * 避免输入框底部出现"点了没反应"的死区（点在选择器上时不拦截）。
 *
 * 必须 preventDefault：mousedown 的默认动作会把焦点移到 body，
 * 只调用 focus() 会被随后的默认动作覆盖，表现为"点了没反应"。
 */
function onModelBarMousedown(event: MouseEvent) {
  const target = event.target as HTMLElement | null
  if (target?.closest('.model-picker')) return
  event.preventDefault()
  senderRef.value?.focus()
}

async function loadModels() {
  try {
    const result = await api.models()
    models.value = result.models
    modelFormats.value = result.providers ?? []
    // 记忆值失效（模型已从配置里移除）时回落到默认模型
    const stored = localStorage.getItem(MODEL_KEY)
    const picked = result.models.find((option) => option.id === stored)
    selectedModel.value = picked ? picked.id : result.default
  } catch {
    models.value = []
    selectedModel.value = ''
  }
}

/* ---------------------------------------------------------------- 斜杠命令
 * 清单来自 /api/skills（与 CLI 共用同一份注册表）。只有输入以 / 开头、
 * 且还没有输入参数（没有空白）时才展开候选；服务端负责最终解析，前端只做
 * 补全，因此 SKILL_ENABLED=false 或接口失败时输入框退化为普通文本框。 */
const HELP_OPTION: SkillInfo = {
  name: 'help',
  description: '显示可用 Skill 清单',
  argument_hint: '',
  usage: '/help',
}
/** 压缩是元命令（服务端直接执行，不进入 Agent），与 /help 一样由前端补全。 */
const COMPACT_OPTION: SkillInfo = {
  name: 'compact',
  description: '立即压缩当前会话的上下文',
  argument_hint: '',
  usage: '/compact',
}
const skills = ref<SkillInfo[]>([])
const skillsEnabled = ref(false)
const skillActiveIndex = ref(0)
const skillDismissed = ref(false)

const skillQuery = computed<string | null>(() => {
  if (!skillsEnabled.value || skillDismissed.value) return null
  const text = input.value
  if (!text.startsWith('/') || /\s/.test(text)) return null
  return text.slice(1).toLowerCase()
})

const skillOptions = computed(() => {
  const query = skillQuery.value
  if (query === null) return []
  return [HELP_OPTION, COMPACT_OPTION, ...skills.value].filter((option) => option.name.startsWith(query))
})
const skillMenuOpen = computed(() => skillQuery.value !== null && skillOptions.value.length > 0)

watch(input, () => {
  skillDismissed.value = false
  skillActiveIndex.value = 0
})

async function loadSkills() {
  try {
    const result = await api.skills()
    skillsEnabled.value = result.enabled
    skills.value = result.enabled ? result.skills : []
  } catch {
    skillsEnabled.value = false
    skills.value = []
  }
}

function pickSkill(index: number) {
  const option = skillOptions.value[index]
  if (!option) return
  input.value = `/${option.name} `
  skillActiveIndex.value = 0
  senderRef.value?.focus()
}

/**
 * 候选面板的键盘操作必须在捕获阶段拦截：Sender 自己监听 textarea 的 keydown，
 * 其中 Enter 会直接提交消息。stopPropagation 阻止事件到达目标监听器，
 * 于是 Enter 只做补全、不发送。
 */
function onSkillKeydown(event: KeyboardEvent) {
  if (!skillMenuOpen.value || busy.value) return
  const count = skillOptions.value.length
  const stop = () => {
    event.preventDefault()
    event.stopPropagation()
  }
  if (event.key === 'ArrowDown') {
    stop()
    skillActiveIndex.value = (skillActiveIndex.value + 1) % count
  } else if (event.key === 'ArrowUp') {
    stop()
    skillActiveIndex.value = (skillActiveIndex.value - 1 + count) % count
  } else if ((event.key === 'Enter' && !event.shiftKey) || event.key === 'Tab') {
    // 输入已经精确等于当前候选项（例如手打完整 /help）时，Enter 直接提交，
    // 不再要求「先补全、再发送」两次按键；其余情况 Enter 只补全不发送。
    const active = skillOptions.value[skillActiveIndex.value]
    const exact = active && input.value.trim() === `/${active.name}`
    if (event.key === 'Enter' && exact) return
    stop()
    pickSkill(skillActiveIndex.value)
  } else if (event.key === 'Escape') {
    stop()
    skillDismissed.value = true
  }
}

/** 侧栏收起状态（记忆到 localStorage，刷新后保持）。 */
const SIDEBAR_KEY = 'fiagent.sidebarCollapsed'
const sidebarCollapsed = ref(localStorage.getItem(SIDEBAR_KEY) === '1')

function toggleSidebar() {
  sidebarCollapsed.value = !sidebarCollapsed.value
  if (sidebarCollapsed.value) localStorage.setItem(SIDEBAR_KEY, '1')
  else localStorage.removeItem(SIDEBAR_KEY)
}

/** 会话分组：今天 / 昨天 / 更早（Conversations 的 groupable 按这个字段聚合）。 */
function groupOf(updatedAt: number): string {
  const date = new Date(updatedAt * 1000)
  const today = new Date()
  const startOfToday = new Date(today.getFullYear(), today.getMonth(), today.getDate()).getTime()
  if (date.getTime() >= startOfToday) return '今天'
  if (date.getTime() >= startOfToday - 86_400_000) return '昨天'
  return '更早'
}

const conversationItems = computed(() =>
  sessions.value.map((session) => ({
    key: session.id,
    label: session.title,
    group: groupOf(session.updated_at),
  })),
)

/** Conversations 官方 creation 配置：新建会话按钮直接长在组件里。 */
const creationConfig = {
  label: '新建会话',
  align: 'start' as const,
  icon: h(PlusOutlined),
  onClick: () => void newSession(),
}

/** Conversations 官方 menu 配置：每个会话项悬停出现操作菜单。 */
const conversationMenu = (conversation: { key: string }) => ({
  items: [{ key: 'delete', label: '删除会话', icon: h(DeleteOutlined), danger: true }],
  onClick: (info: { key: string | number; domEvent: { stopPropagation(): void } }) => {
    info.domEvent.stopPropagation()
    if (info.key === 'delete') void deleteSession(String(conversation.key))
  },
})

/** Bubble.List 的数据源：按展示行合并思维链与插在链上的审批 / 提问 / Skill 卡。 */
const displayRows = computed(() => buildDisplayRows(items.value))
const bubbleItems = computed(() =>
  displayRows.value.map((row) => ({
    key: row.item.id,
    // 注意：'system' 在 Bubble.List 里是特殊角色（渲染 System 组件、不支持 content 插槽），
    // 思维链 / 审批 / 错误卡片必须用普通角色，否则内容会被吞掉。
    role:
      row.item.kind === 'user' ? 'user' : row.item.kind === 'assistant' ? 'assistant' : 'tool',
    content: row.item.kind === 'user' ? (row.item.content ?? '') : '',
  })),
)

const rowMap = computed(() => new Map(displayRows.value.map((row) => [row.item.id, row])))

const roles = {
  user: { placement: 'end' },
  assistant: {
    placement: 'start',
    // 官方样板同款：助手回答用 borderless 气泡（无底色、无描边），
    // 底部挂一个“复制”操作条。
    variant: 'borderless',
    // 注意：content 参数是 #content 插槽渲染出的 VNode（被 BubbleList 当作
    // content prop 传入），不能直接复制它；用 info.key（= ChatItem id）
    // 从 rowMap 取回消息原文。
    footer: (_content: unknown, info: { key?: string | number }) => {
      const source = rowMap.value.get(String(info.key))?.item
      return h(Actions, {
        items: [{ key: 'copy', actionRender: h(Actions.Copy, { text: source?.content ?? '' }) }],
      })
    },
  },
  tool: { placement: 'start', variant: 'borderless' },
} as const

function rowOf(item: { key?: string | number }) {
  return rowMap.value.get(String(item.key))
}

async function boot() {
  try {
    const result = await api.health()
    health.value = { ok: result.status === 'ok', model: result.model }
  } catch {
    health.value.ok = false
  } finally {
    connecting.value = false
  }

  await loadModels()
  await loadSkills()
  await refresh()
  if (!sessions.value.length) await create()
  if (activeId.value) await load(activeId.value)
}

onMounted(boot)

async function switchSession(id: string) {
  if (busy.value) await stop()
  select(id)
  await load(id)
  jumpToBottom()
}

async function newSession() {
  if (busy.value) await stop()
  await create()
  await load(activeId.value)
  input.value = ''
  jumpToBottom()
}

/** 删除指定会话（由 Conversations 的 menu 调用）。 */
async function deleteSession(id: string) {
  if (!id) return
  if (busy.value) await stop()
  await remove(id)
  if (!sessions.value.length) await create()
  await load(activeId.value)
  jumpToBottom()
}

async function onSend(message: string) {
  const text = message.trim()
  if (!text || busy.value) return
  if (!activeId.value) await create()
  input.value = ''
  await send(text, selectedModel.value || undefined)
  await refresh()
  workspaceRefreshToken.value++
}

async function onDecide(approved: boolean) {
  await decide(approved)
  await refresh()
  workspaceRefreshToken.value++
}

async function onAnswer(payload: QuestionAnswerPayload) {
  await answer(payload)
  await refresh()
  workspaceRefreshToken.value++
}

const canSend = computed(() => Boolean(activeId.value) && !connecting.value)

/* ---------------------------------------------------------------- 自动滚动
 * Bubble.List 的 auto-scroll 作用于它自己的滚动容器，而这里真正的滚动容器是
 * `.chat-scroll`，所以由页面自己维护“是否贴底 + 流式期间跟随”。 */
const chatScroll = ref<HTMLElement | null>(null)
const chatInner = ref<HTMLElement | null>(null)
const stickToBottom = ref(true)
let scrollTimer: ReturnType<typeof setTimeout> | null = null
let resizeObserver: ResizeObserver | null = null

function onChatScroll() {
  const el = chatScroll.value
  if (!el) return
  stickToBottom.value = el.scrollHeight - el.scrollTop - el.clientHeight < 80
}

/**
 * 贴底滚动。
 *
 * 用 setTimeout 而不是 requestAnimationFrame：标签页在后台时 rAF 会被节流甚至
 * 永不回调，流式输出就会“卡住”不跟随。setTimeout 在后台同样会执行（只是被降频），
 * 行为更可预期。
 */
function scrollToBottom() {
  if (scrollTimer) clearTimeout(scrollTimer)
  scrollTimer = setTimeout(() => {
    scrollTimer = null
    const el = chatScroll.value
    if (!el) return
    el.scrollTop = el.scrollHeight
    // 内容可能还在增长（Markdown 二次渲染 / 流式增量），再贴一次
    if (el.scrollHeight - el.scrollTop - el.clientHeight > 4) {
      scrollToBottom()
    }
  }, 16)
}

/** 强制回到底部（切换会话 / 新建 / 删除后）。 */
function jumpToBottom() {
  stickToBottom.value = true
  scrollToBottom()
}

/**
 * 跟随输出：除了 items 变化，还要监听气泡区高度变化
 *（XMarkdown 渲染完表格/代码块后高度会二次变化）。
 */
watch(
  items,
  () => {
    if (stickToBottom.value) scrollToBottom()
  },
  { deep: true },
)

onMounted(() => {
  if (!chatInner.value) return
  resizeObserver = new ResizeObserver(() => {
    if (stickToBottom.value) scrollToBottom()
  })
  resizeObserver.observe(chatInner.value)
})

onBeforeUnmount(() => {
  resizeObserver?.disconnect()
  resizeObserver = null
  if (scrollTimer) clearTimeout(scrollTimer)
  scrollTimer = null
})
</script>

<template>
  <XProvider>
    <div
      class="app-shell"
      :class="{ 'sidebar-collapsed': sidebarCollapsed, 'workspace-open': drawerOpen }"
      :style="{ '--workspace-w': workspaceWidth + 'px' }"
    >
      <!-- 左侧会话栏：官方 Conversations（creation / groupable / menu） -->
      <aside class="sidebar">
        <div class="brand">
          <span class="brand-logo"><img src="/flash.svg" alt="fiAgent logo" /></span>
          <span class="brand-name">fiAgent</span>
          <Button
            type="text"
            size="small"
            class="sidebar-toggle"
            title="收起侧栏"
            @click="toggleSidebar"
          >
            <MenuFoldOutlined />
          </Button>
        </div>

        <div class="conversation-scroll">
          <Conversations
            :items="conversationItems"
            :active-key="activeId"
            :creation="creationConfig"
            :menu="conversationMenu"
            :groupable="true"
            @active-change="switchSession"
          />
          <p v-if="ready && !sessions.length" class="empty-hint">还没有会话</p>
        </div>

        <div class="sidebar-footer">
          <span class="status-dot" :class="{ online: health.ok }" />
          <span class="status-text">{{ health.ok ? '已连接' : '未连接' }}</span>
        </div>
      </aside>

      <!-- 右侧：对话区 + Sender（布局对齐官方 ultramodern 样板） -->
      <main class="main">
        <!-- 二级顶栏：Chat / 轨迹切换与工作区入口是真实布局行，
             正文滚动区从顶栏下边缘开始，滚出的内容由滚动容器自身裁切。 -->
        <header class="main-topbar">
          <Button
            v-if="sidebarCollapsed"
            type="text"
            class="sidebar-expand"
            title="展开侧栏"
            @click="toggleSidebar"
          >
            <MenuUnfoldOutlined />
          </Button>
          <Segmented
            v-model:value="viewMode"
            :options="[
              { label: 'Chat', value: 'chat' },
              { label: '轨迹', value: 'trajectory' },
            ]"
          />
          <Button
            v-if="viewMode === 'chat'"
            type="text"
            class="workspace-trigger"
            title="打开工作区"
            @click="drawerOpen = true"
          >
            <FolderOpenOutlined />
            <span>工作区</span>
          </Button>
        </header>
        <template v-if="viewMode === 'chat'">
        <section ref="chatScroll" class="chat-scroll" @scroll="onChatScroll">
          <div
            ref="chatInner"
            class="chat-inner"
            :class="{ empty: !items.length }"
          >
            <!-- 空态：官方样板就是一个居中标题 -->
            <div v-if="!items.length" class="welcome-panel">
              <h1 class="welcome-title">fiAgent 助手</h1>
            </div>

            <Bubble.List v-else :items="bubbleItems" :roles="roles" :auto-scroll="true">
              <template #content="{ item }">
                <ChatMessage
                  v-if="rowOf(item)"
                  :item="rowOf(item)!.item"
                  :cards="rowOf(item)!.cards"
                  :disabled="busy"
                  @decide="onDecide"
                  @answer="onAnswer"
                  @stop="stop"
                />
              </template>
            </Bubble.List>
          </div>
        </section>

        <footer class="composer">
          <div class="composer-inner" @keydown.capture="onSkillKeydown">
            <!-- "/" 候选面板：数据来自 /api/skills，选中后只补全输入、不发送消息 -->
            <div v-if="skillMenuOpen" class="skill-menu">
              <div class="skill-menu-title">选择 Skill（↑↓ 选择 · Enter 插入或执行 · Esc 关闭）</div>
              <div
                v-for="(option, index) in skillOptions"
                :key="option.name"
                class="skill-menu-item"
                :class="{ active: index === skillActiveIndex }"
                @mousedown.prevent="pickSkill(index)"
              >
                <span class="skill-menu-usage">{{ option.usage }}</span>
                <span class="skill-menu-desc">{{ option.description }}</span>
              </div>
            </div>
            <Alert
              v-if="errorText"
              class="composer-error"
              type="error"
              :message="errorText"
              show-icon
              closable
              @close="errorText = ''"
            />
            <Sender
              ref="senderRef"
              v-model:value="input"
              :loading="busy"
              :disabled="!canSend"
              :auto-size="{ minRows: 3, maxRows: 8 }"
              :placeholder="
                skillsEnabled ? '点击 Enter 发送消息，输入 / 可使用 Skill' : '点击 Enter 发送消息'
              "
              @submit="onSend"
              @cancel="stop"
            >
              <!-- 模型下拉框放在 Sender 的 footer 插槽（输入框内、文本区下方独立一行）。
                   注意：不要放进 #prefix——它和 textarea 同属 .ant-sender-content 这一 flex 行，
                   会把 textarea 从左边缘推开（实测输入文字起点右移 198px，点击左侧空白光标不落位）。 -->
              <template #footer>
                <div class="model-bar" @mousedown="onModelBarMousedown">
                  <Dropdown :disabled="busy" :trigger="['click']" placement="topLeft" arrow>
                    <Button type="text" size="small" class="model-picker" :disabled="busy">
                      <RobotOutlined />
                      <span class="model-picker-label">{{ selectedModelLabel }}</span>
                      <DownOutlined class="model-picker-arrow" />
                    </Button>
                    <template #overlay>
                      <Menu
                        selectable
                        :selected-keys="[selectedModel]"
                        @click="onModelMenuClick"
                      >
                        <Menu.Item v-for="option in builtinModels" :key="option.id">
                          {{ option.label }}
                        </Menu.Item>
                        <Menu.Item v-for="option in customModels" :key="option.id">
                          {{ option.label }}
                          <span class="custom-model-badge">自定义</span>
                        </Menu.Item>
                        <!-- 分隔线用 CSS 画在菜单项上，避免引入 Menu.Divider 的版本差异 -->
                        <Menu.Item key="__settings__" class="model-settings-entry">
                          设置模型…
                        </Menu.Item>
                      </Menu>
                    </template>
                  </Dropdown>
                </div>
              </template>
            </Sender>
          </div>
        </footer>
        </template>
        <TrajectoryView
          v-else
          class="trajectory-wrap"
          :thread-id="activeId || ''"
          :busy="busy"
        />
      </main>
    </div>

    <!-- 右侧工作区抽屉：官方 Drawer 浮层，不占用 flex 布局；功能面板可继续扩展 -->
    <WorkspaceDrawer
      v-model:open="drawerOpen"
      v-model:width="workspaceWidth"
      :refresh-token="workspaceRefreshToken"
      :thread-id="activeId || undefined"
    />

    <!-- 模型下拉框里的「设置模型」弹窗：凭据只提交到服务端，页面不持有密钥 -->
    <ModelSettings
      v-model:open="settingsOpen"
      :profiles="customModels"
      :providers="modelFormats"
      @changed="onModelSettingsChanged"
    />
  </XProvider>
</template>
