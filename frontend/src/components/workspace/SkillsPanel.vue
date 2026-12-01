<script setup lang="ts">
/**
 * 工作区「Skill」面板：目录式 Skill 包的清单与增删改。
 *
 * 数据源是 ``GET /api/skill-admin/packages``（磁盘扫描 + 运行态），保存后服务端
 * 立即重扫整目录并整表替换运行时注册表，因此这里不需要触发页面刷新。
 *
 * 编辑采用独立弹窗：列表不返回正文（避免一次把几十份指令塞进抽屉），
 * 点「编辑」时再拉 ``GET /api/skill-admin/packages/{name}`` 回填。
 */
import { computed, onMounted, ref, watch } from 'vue'
import { Button, Input, Modal, Popconfirm, Spin, Tag, Tooltip } from 'ant-design-vue'
import { PlusOutlined, ReadOutlined, ReloadOutlined } from '@ant-design/icons-vue'
import { api } from '../../api'
import type {
  SkillPackagePayload,
  SkillPackageSummary,
  SkillPackagesResponse,
} from '../../types'

const props = defineProps<{ refreshToken?: number }>()

const data = ref<SkillPackagesResponse | null>(null)
const loading = ref(false)
const errorText = ref('')

const overview = computed(() => {
  if (!data.value) return ''
  const { package_count, effective_count } = data.value.runtime
  return `${package_count} 个目录包 · ${effective_count} 条命令生效`
})

async function load() {
  loading.value = true
  errorText.value = ''
  try {
    data.value = await api.skillPackages()
  } catch (error) {
    errorText.value = error instanceof Error ? error.message : '读取 Skill 清单失败'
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
const editorMode = ref<'create' | 'edit'>('create')
const saving = ref(false)
const editorError = ref('')
const form = ref<SkillPackagePayload>({
  name: '',
  description: '',
  instruction: '',
  argument_hint: '',
  default_arguments: '',
})

function resetForm(payload?: SkillPackagePayload) {
  form.value = {
    name: payload?.name ?? '',
    description: payload?.description ?? '',
    instruction: payload?.instruction ?? '',
    argument_hint: payload?.argument_hint ?? '',
    default_arguments: payload?.default_arguments ?? '',
  }
  editorError.value = ''
}

function openCreate() {
  editorMode.value = 'create'
  resetForm()
  editorOpen.value = true
}

async function openEdit(pkg: SkillPackageSummary) {
  editorMode.value = 'edit'
  resetForm({ ...pkg, instruction: '' })
  editorOpen.value = true
  editorError.value = ''
  loading.value = true
  try {
    const detail = await api.skillPackage(pkg.name)
    resetForm(detail)
  } catch (error) {
    editorError.value = error instanceof Error ? error.message : '读取 Skill 内容失败'
  } finally {
    loading.value = false
  }
}

async function submit() {
  const payload = form.value
  if (!payload.name.trim()) {
    editorError.value = '名称不能为空'
    return
  }
  if (!payload.description.trim()) {
    editorError.value = '说明不能为空'
    return
  }
  if (!payload.instruction.trim()) {
    editorError.value = '指令正文不能为空'
    return
  }
  saving.value = true
  editorError.value = ''
  try {
    const body: SkillPackagePayload = {
      name: payload.name.trim(),
      description: payload.description.trim(),
      instruction: payload.instruction,
      argument_hint: payload.argument_hint?.trim() ?? '',
      default_arguments: payload.default_arguments?.trim() ?? '',
    }
    data.value =
      editorMode.value === 'create'
        ? await api.createSkillPackage(body)
        : await api.updateSkillPackage(body.name, body)
    editorOpen.value = false
  } catch (error) {
    editorError.value = error instanceof Error ? error.message : '保存失败'
  } finally {
    saving.value = false
  }
}

async function remove(pkg: SkillPackageSummary) {
  errorText.value = ''
  try {
    data.value = await api.deleteSkillPackage(pkg.name)
  } catch (error) {
    errorText.value = error instanceof Error ? error.message : '删除失败'
  }
}

onMounted(load)
</script>

<template>
  <div class="ws-tools">
    <div class="ws-toolbar">
      <div class="ws-root">
        <ReadOutlined class="ws-root-icon" />
        <span class="ws-root-path" :title="data?.packages_root">
          {{ data?.packages_root || 'Skill 目录包' }}
        </span>
      </div>
      <Tooltip title="刷新 Skill 清单">
        <Button type="text" size="small" :loading="loading" @click="load">
          <template #icon><ReloadOutlined /></template>
        </Button>
      </Tooltip>
      <Tooltip title="新建 Skill">
        <Button type="text" size="small" @click="openCreate">
          <template #icon><PlusOutlined /></template>
        </Button>
      </Tooltip>
    </div>

    <div v-if="data" class="ws-tools-summary">
      {{ overview }}
      <Tag v-if="!data.deployment_enabled" color="orange">已停用（SKILL_ENABLED=false）</Tag>
    </div>

    <div class="ws-tools-scroll">
      <div v-if="loading && !data" class="ws-state"><Spin size="small" /> 正在读取 Skill 清单…</div>
      <div v-else-if="errorText" class="ws-state ws-state-error">{{ errorText }}</div>
      <div v-else-if="data && !data.packages.length" class="ws-state">
        还没有 Skill 包。新建后立即生效，输入框以 / 开头即可调用。
      </div>
      <div v-else-if="data" class="ws-tools-list">
        <div v-for="pkg in data.packages" :key="pkg.name" class="ws-tool-row skill-row">
          <span class="ws-tool-icon"><ReadOutlined /></span>
          <div class="ws-tool-text">
            <div class="ws-tool-line">
              <span class="ws-tool-label">/{{ pkg.name }}</span>
              <Tag v-if="pkg.references.length" class="skill-tag">
                {{ pkg.references.length }} 份资料
              </Tag>
            </div>
            <p class="ws-tool-summary">{{ pkg.description }}</p>
            <p v-if="pkg.usage" class="skill-usage">{{ pkg.usage }}</p>
          </div>
          <div class="skill-actions">
            <Button type="text" size="small" @click="openEdit(pkg)">编辑</Button>
            <Popconfirm
              title="删除这个 Skill？"
              description="目录包会被移除，操作不可撤销。"
              ok-text="删除"
              cancel-text="取消"
              @confirm="remove(pkg)"
            >
              <Button type="text" size="small" danger>删除</Button>
            </Popconfirm>
          </div>
        </div>
      </div>
    </div>

    <Modal
      v-model:open="editorOpen"
      :title="editorMode === 'create' ? '新建 Skill' : `编辑 /${form.name}`"
      :ok-text="editorMode === 'create' ? '创建' : '保存'"
      cancel-text="取消"
      :confirm-loading="saving"
      :width="640"
      @ok="submit"
    >
      <div class="skill-form">
        <label>名称</label>
        <Input
          v-model:value="form.name"
          :disabled="editorMode === 'edit'"
          placeholder="review（字母开头，仅字母/数字/_-）"
        />
        <label>说明</label>
        <Input v-model:value="form.description" placeholder="一句话说明这个 Skill 做什么" />
        <div class="skill-form-row">
          <div>
            <label>参数提示</label>
            <Input v-model:value="form.argument_hint" placeholder="&lt;文件或目录&gt;" />
          </div>
          <div>
            <label>默认参数</label>
            <Input v-model:value="form.default_arguments" placeholder="用户没写参数时使用" />
          </div>
        </div>
        <label>指令正文</label>
        <Input.TextArea
          v-model:value="form.instruction"
          :rows="12"
          placeholder="写给模型的执行步骤；用 {arguments} 引用用户参数"
        />
        <p class="skill-hint">
          只读类 Skill 的正文不要出现「修改 / 写入 / 执行 / 测试」，否则会把写入与命令工具
          暴露给模型。
        </p>
        <p v-if="editorError" class="skill-error">{{ editorError }}</p>
      </div>
    </Modal>
  </div>
</template>

<style scoped>
.skill-row {
  align-items: flex-start;
  gap: 10px;
}
.skill-actions {
  display: flex;
  flex-shrink: 0;
  gap: 2px;
  align-items: center;
  opacity: 0;
  transition: opacity 0.15s ease;
}
.skill-row:hover .skill-actions,
.skill-actions:focus-within {
  opacity: 1;
}
.skill-tag {
  font-size: 11px;
}
.skill-usage {
  margin: 2px 0 0;
  font-size: 12px;
  color: #a8a29e;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
.skill-form {
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.skill-form label {
  margin-top: 6px;
  font-size: 12px;
  color: #57534e;
}
.skill-form-row {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
}
.skill-hint {
  margin: 6px 0 0;
  font-size: 12px;
  color: #a8a29e;
  line-height: 1.6;
}
.skill-error {
  margin: 4px 0 0;
  font-size: 12px;
  color: #dc2626;
}
</style>
