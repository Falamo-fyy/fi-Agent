/**
 * 右侧工作区抽屉的宽度：唯一数据源。
 *
 * App 持有这个 ref，同时驱动两处：Drawer 的 ``width`` prop 与
 * ``--workspace-w`` CSS 变量（主区留白）。拖动时只改这一个值，
 * 抽屉和聊天区始终保持 100% 互补，不会出现遮挡或空隙。
 *
 * 宽度记忆在 localStorage（与侧栏收起状态同一套约定），刷新后沿用；
 * 视口变小时自动 clamp，保证聊天区至少还有 MIN_MAIN_WIDTH。
 */
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'

const STORAGE_KEY = 'fiagent.workspaceWidth'

export const DEFAULT_WORKSPACE_WIDTH = 560
export const MIN_WORKSPACE_WIDTH = 300
export const MIN_MAIN_WIDTH = 280

/** 把宽度限制在 [300, 视口宽 - 280] 内（纯函数，便于单测与组件复用）。 */
export function clampWorkspaceWidth(value: number, viewport = window.innerWidth): number {
  const max = Math.max(MIN_WORKSPACE_WIDTH, viewport - MIN_MAIN_WIDTH)
  return Math.min(max, Math.max(MIN_WORKSPACE_WIDTH, Math.round(value)))
}

export function useWorkspaceWidth() {
  const stored = Number(localStorage.getItem(STORAGE_KEY))
  const workspaceWidth = ref(
    clampWorkspaceWidth(Number.isFinite(stored) && stored > 0 ? stored : DEFAULT_WORKSPACE_WIDTH),
  )

  // 拖动过程中会连续变化：防抖写入，避免每次 pointermove 都同步写 localStorage。
  let saveTimer: ReturnType<typeof setTimeout> | null = null
  watch(workspaceWidth, (value) => {
    if (saveTimer) clearTimeout(saveTimer)
    saveTimer = setTimeout(() => {
      localStorage.setItem(STORAGE_KEY, String(value))
      saveTimer = null
    }, 150)
  })

  const onWindowResize = () => {
    workspaceWidth.value = clampWorkspaceWidth(workspaceWidth.value)
  }
  onMounted(() => window.addEventListener('resize', onWindowResize))
  onBeforeUnmount(() => {
    window.removeEventListener('resize', onWindowResize)
    if (saveTimer) {
      clearTimeout(saveTimer)
      localStorage.setItem(STORAGE_KEY, String(workspaceWidth.value))
    }
  })

  return { workspaceWidth }
}
