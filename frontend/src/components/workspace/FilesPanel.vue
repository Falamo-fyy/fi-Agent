<script setup lang="ts">
/**
 * 工作区抽屉的第一个功能面板：只读浏览工作目录。
 *
 * 数据来自 /api/workspace/tree（整棵树，后端已做忽略 / 深度 / 节点上限）与
 * /api/workspace/file?path=（点文件时按需读取，带字节 / 行数截断）。
 * 面板不持有任何写操作，也不感知会话与 Agent，未来可独立替换。
 */
import { computed, onMounted, ref, watch } from 'vue'
import { Button, Input, Spin, Tooltip, Tree } from 'ant-design-vue'
import {
  CloseOutlined,
  FileOutlined,
  FolderOpenOutlined,
  FolderOutlined,
  ReloadOutlined,
  SearchOutlined,
} from '@ant-design/icons-vue'
import { api } from '../../api'
import type { WorkspaceFile, WorkspaceNode, WorkspaceTree } from '../../types'

const props = defineProps<{ refreshToken?: number }>()

interface TreeItem {
  key: string
  title: string
  type: 'file' | 'dir'
  has_more?: boolean
  isLeaf: boolean
  children?: TreeItem[]
}

const root = ref<WorkspaceTree | null>(null)
const loading = ref(false)
const treeError = ref('')
const keyword = ref('')
const expandedKeys = ref<string[]>([])
const selectedKeys = ref<string[]>([])

const currentPath = ref('')
const currentFile = ref<WorkspaceFile | null>(null)
const fileLoading = ref(false)
const fileError = ref('')
/** 防止快速连点文件时旧响应盖掉新响应。 */
let fileRequestSeq = 0

function toTreeItem(node: WorkspaceNode): TreeItem {
  const children = node.type === 'dir' ? (node.children ?? []).map(toTreeItem) : undefined
  return {
    key: node.path,
    title: node.name,
    type: node.type,
    has_more: node.has_more,
    isLeaf: node.type === 'file' || !children?.length,
    children,
  }
}

/** 目录自身命中时保留其全部子节点；否则只保留含匹配项的分支。 */
function filterNodes(nodes: WorkspaceNode[], text: string): WorkspaceNode[] {
  const kw = text.trim().toLowerCase()
  if (!kw) return nodes
  const result: WorkspaceNode[] = []
  for (const node of nodes) {
    const selfMatch = node.name.toLowerCase().includes(kw)
    const children = selfMatch ? node.children : filterNodes(node.children ?? [], kw)
    if (selfMatch || (children && children.length)) {
      result.push({ ...node, children })
    }
  }
  return result
}

const treeData = computed<TreeItem[]>(() => {
  if (!root.value) return []
  return [toTreeItem({ ...root.value, children: filterNodes(root.value.children ?? [], keyword.value) })]
})

/** 搜索时自动展开所有命中的父目录，不用用户一层层点开。 */
function collectDirKeys(items: TreeItem[]): string[] {
  const keys: string[] = []
  for (const item of items) {
    if (item.type === 'dir' && item.children?.length) {
      keys.push(item.key)
      keys.push(...collectDirKeys(item.children))
    }
  }
  return keys
}

const effectiveExpandedKeys = computed(() =>
  keyword.value.trim() ? ['', ...collectDirKeys(treeData.value)] : expandedKeys.value,
)

/** path → 节点：选中回调只用 key 反查，不依赖 Tree 内部节点对象的结构。 */
const nodeIndex = computed(() => {
  const map = new Map<string, WorkspaceNode>()
  const visit = (node: WorkspaceNode) => {
    map.set(node.path, node)
    node.children?.forEach(visit)
  }
  if (root.value) visit(root.value)
  return map
})

/* Tree 的 #title 插槽参数由 vc-tree 提供，字段不稳定；只取它一定有的 key，
   再用 path 反查原始节点，避免把插槽参数的具体形态写死在模板里。 */
function slotNode(node: unknown): WorkspaceNode | undefined {
  if (typeof node !== 'object' || node === null) return undefined
  const key = (node as { key?: unknown }).key
  return nodeIndex.value.get(String(key ?? ''))
}
function slotTitle(node: unknown): string {
  const hit = slotNode(node)
  if (hit) return hit.name
  if (typeof node === 'object' && node !== null) {
    const title = (node as { title?: unknown }).title
    if (typeof title === 'string') return title
  }
  return ''
}

function onExpand(keys: (string | number)[]) {
  expandedKeys.value = keys.map(String)
}

function onSelect(keys: (string | number)[]) {
  if (!keys.length) return
  const key = String(keys[0])
  const node = nodeIndex.value.get(key)
  if (!node || node.type !== 'file') return
  selectedKeys.value = [key]
  void openFile(node.path)
}

async function loadTree() {
  loading.value = true
  treeError.value = ''
  try {
    const data = await api.workspaceTree()
    root.value = data
    // 初次加载展开根目录；之后保留用户手动展开的状态。
    if (!expandedKeys.value.length) expandedKeys.value = ['']
  } catch (error) {
    treeError.value = error instanceof Error ? error.message : '读取工作目录失败'
  } finally {
    loading.value = false
  }
}

async function openFile(path: string) {
  const seq = ++fileRequestSeq
  currentPath.value = path
  currentFile.value = null
  fileError.value = ''
  fileLoading.value = true
  try {
    const file = await api.workspaceFile(path)
    if (seq === fileRequestSeq) currentFile.value = file
  } catch (error) {
    if (seq === fileRequestSeq) {
      fileError.value = error instanceof Error ? error.message : '读取文件失败'
    }
  } finally {
    if (seq === fileRequestSeq) fileLoading.value = false
  }
}

function closePreview() {
  fileRequestSeq++
  currentPath.value = ''
  currentFile.value = null
  fileError.value = ''
  selectedKeys.value = []
}

/** 一轮对话结束后 App 会递增 refreshToken：Agent 可能改过文件，重新拉树。 */
watch(
  () => props.refreshToken,
  (value, previous) => {
    if (value !== undefined && value !== previous) void loadTree()
  },
)

onMounted(loadTree)

const fileLines = computed(() => currentFile.value?.content.split('\n') ?? [])
const isTextFile = computed(() => currentFile.value?.kind === 'file')

function sizeLabel(value?: number): string {
  if (value === undefined) return ''
  if (value < 1024) return `${value} B`
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`
  return `${(value / (1024 * 1024)).toFixed(1)} MB`
}

const metaText = computed(() => {
  const file = currentFile.value
  if (!file) return ''
  const parts = [currentPath.value, sizeLabel(file.size)]
  if (isTextFile.value) parts.push(`${file.total_lines} 行`)
  if (file.truncated) parts.push(`仅显示前 ${file.returned_lines} 行`)
  return parts.join(' · ')
})
</script>

<template>
  <div class="ws-files">
    <div class="ws-toolbar">
      <div class="ws-root" :title="root?.absolute ?? ''">
        <FolderOpenOutlined class="ws-root-icon" />
        <span class="ws-root-path">{{ root?.absolute ?? '工作目录' }}</span>
      </div>
      <Tooltip title="刷新文件树">
        <Button type="text" size="small" :loading="loading" @click="loadTree">
          <template #icon><ReloadOutlined /></template>
        </Button>
      </Tooltip>
    </div>

    <div class="ws-search">
      <Input v-model:value="keyword" placeholder="筛选文件或目录名" allow-clear>
        <template #prefix><SearchOutlined /></template>
      </Input>
    </div>

    <div class="ws-tree-scroll">
      <div v-if="loading && !root" class="ws-state"><Spin size="small" /> 正在读取工作目录…</div>
      <div v-else-if="treeError" class="ws-state ws-state-error">{{ treeError }}</div>
      <Tree
        v-else-if="treeData.length"
        class="ws-tree"
        :tree-data="treeData"
        :expanded-keys="effectiveExpandedKeys"
        :selected-keys="selectedKeys"
        :show-line="false"
        @expand="onExpand"
        @select="onSelect"
      >
        <template #title="node">
          <span class="ws-tree-node" :title="slotNode(node)?.path">
            <FolderOutlined v-if="slotNode(node)?.type === 'dir'" class="ws-icon-dir" />
            <FileOutlined v-else class="ws-icon-file" />
            <span class="ws-tree-name">{{ slotTitle(node) }}</span>
          </span>
        </template>
      </Tree>
      <div v-else class="ws-state">没有匹配的文件</div>
      <p v-if="root?.truncated" class="ws-truncated">
        目录层级或节点数已达上限，仅显示部分内容（可在 .env 调整 WEB_WORKSPACE_MAX_*）。
      </p>
    </div>

    <div v-if="currentPath" class="ws-preview">
      <div class="ws-preview-head">
        <span class="ws-preview-name">{{ currentFile?.name ?? currentPath }}</span>
        <Button type="text" size="small" title="关闭预览" @click="closePreview">
          <template #icon><CloseOutlined /></template>
        </Button>
      </div>
      <div class="ws-preview-meta">{{ metaText }}</div>
      <div class="ws-preview-scroll">
        <div v-if="fileLoading" class="ws-state"><Spin size="small" /> 正在读取文件…</div>
        <div v-else-if="fileError" class="ws-state ws-state-error">{{ fileError }}</div>
        <div v-else-if="currentFile && !isTextFile" class="ws-state">{{ currentFile.message }}</div>
        <div v-else class="ws-code">
          <div v-for="(line, index) in fileLines" :key="index" class="ws-code-line">
            <span class="ws-line-no">{{ index + 1 }}</span>
            <span class="ws-line-text">{{ line || ' ' }}</span>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>
