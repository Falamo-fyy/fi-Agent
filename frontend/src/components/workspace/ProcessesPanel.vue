<script setup lang="ts">
/**
 * 工作区抽屉的第三个功能面板：该会话启动的后台命令。
 *
 * 后台命令刻意脱离这一轮的事件流（开发服务器 / watch 要活到用户主动结束），
 * 所以「停止生成」停不到它。这里提供主动结束的入口：后端会强杀整棵进程树，
 * 日志文件仍留在工作区的 ``.fiagent/background`` 下，方便回看输出。
 */
import { onMounted, ref, watch } from 'vue'
import { Button, Spin, Tag, Tooltip } from 'ant-design-vue'
import { ReloadOutlined, StopOutlined } from '@ant-design/icons-vue'
import { api } from '../../api'
import type { BackgroundProcessInfo } from '../../types'

const props = defineProps<{ threadId?: string; refreshToken?: number }>()

const processes = ref<BackgroundProcessInfo[]>([])
const loading = ref(false)
const errorText = ref('')
const stopping = ref<number | null>(null)

function startedAt(item: BackgroundProcessInfo): string {
  return new Date(item.started_at * 1000).toLocaleTimeString()
}

async function load() {
  if (!props.threadId) {
    processes.value = []
    return
  }
  loading.value = true
  errorText.value = ''
  try {
    processes.value = await api.processes(props.threadId)
  } catch (error) {
    errorText.value = error instanceof Error ? error.message : '读取后台命令失败'
  } finally {
    loading.value = false
  }
}

async function stop(item: BackgroundProcessInfo) {
  if (!props.threadId) return
  stopping.value = item.pid
  errorText.value = ''
  try {
    await api.stopProcess(props.threadId, item.pid)
    await load()
  } catch (error) {
    errorText.value = error instanceof Error ? error.message : '结束后台命令失败'
  } finally {
    stopping.value = null
  }
}

watch(
  () => [props.threadId, props.refreshToken],
  (value, previous) => {
    if (value[0] !== previous[0] || value[1] !== previous[1]) void load()
  },
)

onMounted(load)
</script>

<template>
  <div class="ws-tools">
    <div class="ws-toolbar">
      <div class="ws-root">
        <StopOutlined class="ws-root-icon" />
        <span class="ws-root-path">后台命令</span>
      </div>
      <Tooltip title="刷新后台命令">
        <Button type="text" size="small" :loading="loading" @click="load">
          <template #icon><ReloadOutlined /></template>
        </Button>
      </Tooltip>
    </div>

    <div v-if="processes.length" class="ws-tools-summary">
      共 {{ processes.length }} 条 · {{ processes.filter((item) => item.running).length }} 条运行中
    </div>

    <div class="ws-tools-scroll">
      <div v-if="loading && !processes.length" class="ws-state"><Spin size="small" /> 正在读取后台命令…</div>
      <div v-else-if="errorText" class="ws-state ws-state-error">{{ errorText }}</div>
      <div v-else-if="!processes.length" class="ws-state">该会话没有后台命令</div>
      <div v-else class="ws-tools-list">
        <div v-for="item in processes" :key="item.pid" class="ws-tool-row" :class="{ off: !item.running }">
          <div class="ws-tool-text">
            <div class="ws-tool-line">
              <span class="ws-tool-label">#{{ item.pid }}</span>
              <Tag class="ws-tool-tag" :class="{ off: !item.running }">
                {{ item.running ? '运行中' : '已结束' }}
              </Tag>
            </div>
            <p class="ws-tool-summary">{{ item.command }}</p>
            <p class="ws-tool-summary">启动于 {{ startedAt(item) }} · {{ item.log }}</p>
          </div>
          <Tooltip :title="item.running ? '结束后台命令（含子进程）' : '进程已结束'">
            <Button
              type="text"
              size="small"
              danger
              :disabled="!item.running"
              :loading="stopping === item.pid"
              @click="stop(item)"
            >
              <template #icon><StopOutlined /></template>
            </Button>
          </Tooltip>
        </div>
      </div>
    </div>
  </div>
</template>
