/** 会话列表状态：加载 / 新建 / 切换 / 删除 + localStorage 记忆。 */

import { ref } from 'vue'
import { api } from '../api'
import type { SessionInfo } from '../types'

const STORAGE_KEY = 'fiagent.activeSession'

export function useSessions() {
  const sessions = ref<SessionInfo[]>([])
  const activeId = ref('')
  const ready = ref(false)

  function select(id: string) {
    activeId.value = id
    localStorage.setItem(STORAGE_KEY, id)
  }

  /** 拉取会话列表；优先恢复上次选中的会话，找不到就选最近更新的。 */
  async function refresh() {
    sessions.value = await api.listSessions()
    const remembered = localStorage.getItem(STORAGE_KEY)
    const exists = sessions.value.some((item) => item.id === remembered)
    if (exists && remembered) {
      activeId.value = remembered
    } else if (sessions.value.length) {
      select(sessions.value[0].id)
    }
    ready.value = true
  }

  /** 新建会话并立即选中。 */
  async function create(): Promise<SessionInfo> {
    const session = await api.createSession()
    sessions.value = [session, ...sessions.value]
    select(session.id)
    return session
  }

  /** 删除会话；若删的是当前会话，回落到列表里的下一个。 */
  async function remove(id: string) {
    await api.deleteSession(id)
    sessions.value = sessions.value.filter((item) => item.id !== id)
    if (activeId.value === id) {
      if (sessions.value.length) select(sessions.value[0].id)
      else activeId.value = ''
    }
  }

  /** 用首条提问刷新标题（后端会话注册表已更新，这里同步本地显示）。 */
  function syncTitle(session: { id: string; title: string }) {
    const target = sessions.value.find((item) => item.id === session.id)
    if (target) target.title = session.title
  }

  return { sessions, activeId, ready, refresh, select, create, remove, syncTitle }
}
