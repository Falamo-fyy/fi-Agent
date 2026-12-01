<script setup lang="ts">
/** 下拉框「设置模型」弹窗：新增 / 编辑 / 删除自定义模型。 */
import { computed, ref, watch } from 'vue'
import { Alert, Button, Input, InputNumber, Modal, Popconfirm, Select, Tag } from 'ant-design-vue'
import { api } from '../../api'
import type { ModelFormat, ModelOption, ModelProfilePayload } from '../../types'

const props = defineProps<{
  open: boolean
  profiles: ModelOption[]
  providers: ModelFormat[]
}>()

const emit = defineEmits<{
  'update:open': [value: boolean]
  /** id 非空表示刚新增了模型，父组件可据此自动选中 */
  changed: [id?: string]
}>()

const InputPassword = Input.Password

function emptyForm(): ModelProfilePayload {
  return {
    label: '',
    provider: 'openai',
    model_name: '',
    context_length: null,
    max_tokens: null,
    base_url: '',
    api_key: '',
  }
}

const form = ref<ModelProfilePayload>(emptyForm())
const editingId = ref('')
const saving = ref(false)
const error = ref('')

/**
 * InputNumber 的 v-model 只接受 ValueType | undefined，不接受 null；
 * 表单里 null 表示「不指定，沿用模型默认」，所以在绑定层做一次映射。
 */
const contextLength = computed<number | string | undefined>({
  get: () => form.value.context_length ?? undefined,
  set: (value) => {
    const parsed = typeof value === 'number' ? value : Number(value)
    form.value.context_length = Number.isFinite(parsed) && parsed > 0 ? parsed : null
  },
})

const maxTokens = computed<number | string | undefined>({
  get: () => form.value.max_tokens ?? undefined,
  set: (value) => {
    const parsed = typeof value === 'number' ? value : Number(value)
    form.value.max_tokens = Number.isFinite(parsed) && parsed > 0 ? parsed : null
  },
})

const providerOptions = computed(() => {
  const items = props.providers.map((item) => ({ value: item.id, label: item.label }))
  return items.length
    ? items
    : [
        { value: 'openai', label: 'OpenAI 格式' },
        { value: 'anthropic', label: 'Claude / Anthropic 格式' },
      ]
})

function providerLabel(id?: string): string {
  return providerOptions.value.find((item) => item.value === id)?.label ?? id ?? '自定义'
}

function contextLabel(value?: number | null): string {
  return value ? `上下文 ${value.toLocaleString()} tokens` : ''
}

function maxTokensLabel(value?: number | null): string {
  return value ? `输出 ${value.toLocaleString()} tokens` : ''
}

function reset() {
  form.value = emptyForm()
  editingId.value = ''
  error.value = ''
}

watch(
  () => props.open,
  (open) => {
    if (open) reset()
  },
)

function edit(profile: ModelOption) {
  form.value = {
    label: profile.label,
    provider: profile.provider ?? 'openai',
    model_name: profile.model_name ?? '',
    context_length: profile.context_length ?? null,
    max_tokens: profile.max_tokens ?? null,
    base_url: profile.base_url ?? '',
    // 密钥不回显；留空提交表示保留原值
    api_key: '',
  }
  editingId.value = profile.id
  error.value = ''
}

function close() {
  emit('update:open', false)
}

async function save() {
  if (saving.value) return
  error.value = ''
  saving.value = true
  try {
    if (editingId.value) {
      await api.updateModelProfile(editingId.value, { ...form.value })
      emit('changed')
    } else {
      const created = await api.createModelProfile({ ...form.value })
      emit('changed', created.id)
    }
    reset()
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    saving.value = false
  }
}

async function remove(id: string) {
  error.value = ''
  try {
    await api.deleteModelProfile(id)
    if (editingId.value === id) reset()
    emit('changed')
  } catch (e) {
    error.value = (e as Error).message
  }
}
</script>

<template>
  <Modal
    :open="open"
    title="设置模型"
    :width="580"
    :confirm-loading="saving"
    ok-text="保存"
    cancel-text="取消"
    @ok="save"
    @cancel="close"
  >
    <div class="model-settings">
      <Alert
        v-if="error"
        class="settings-error"
        type="error"
        :message="error"
        show-icon
        closable
        @close="error = ''"
      />

      <div class="section-title">
        <span>已添加的自定义模型</span>
        <Button type="text" size="small" @click="reset">+ 新建</Button>
      </div>
      <div v-if="!profiles.length" class="settings-empty">还没有自定义模型，填写下方表单即可添加。</div>
      <div v-for="profile in profiles" :key="profile.id" class="profile-row">
        <div class="profile-main">
          <span class="profile-label">{{ profile.label }}</span>
          <span class="profile-meta">
            {{ providerLabel(profile.provider) }} · {{ profile.model_name }}
            <template v-if="profile.context_length">
              · {{ contextLabel(profile.context_length) }}
            </template>
            <template v-if="profile.max_tokens"> · {{ maxTokensLabel(profile.max_tokens) }}</template>
          </span>
        </div>
        <Tag v-if="profile.has_api_key" class="key-tag">已设置密钥</Tag>
        <Button type="text" size="small" @click="edit(profile)">编辑</Button>
        <Popconfirm title="删除这个模型？" ok-text="删除" cancel-text="取消" @confirm="remove(profile.id)">
          <Button type="text" size="small" danger>删除</Button>
        </Popconfirm>
      </div>

      <div class="section-title form-title">{{ editingId ? '编辑模型' : '新建模型' }}</div>
      <div class="form-grid">
        <label class="field">
          <span>显示名</span>
          <Input v-model:value="form.label" placeholder="例如：我的中转站" />
        </label>
        <label class="field">
          <span>API 格式</span>
          <Select v-model:value="form.provider" :options="providerOptions" />
        </label>
        <label class="field">
          <span>模型名</span>
          <Input v-model:value="form.model_name" placeholder="按服务商文档填写" />
        </label>
        <label class="field">
          <span>上下文长度</span>
          <InputNumber
            v-model:value="contextLength"
            class="context-length"
            :min="1"
            :max="10000000"
            :step="1000"
            :precision="0"
            placeholder="tokens；留空则由模型默认"
          />
        </label>
        <label class="field">
          <span>最大输出长度</span>
          <InputNumber
            v-model:value="maxTokens"
            class="context-length"
            :min="1"
            :max="1000000"
            :step="1000"
            :precision="0"
            placeholder="tokens；留空则由全局或模型默认"
          />
        </label>
        <label class="field">
          <span>baseURL</span>
          <Input v-model:value="form.base_url" placeholder="留空用官方地址；OpenAI 兼容端点通常带 /v1" />
        </label>
        <label class="field">
          <span>API Key</span>
          <InputPassword
            v-model:value="form.api_key"
            :placeholder="editingId ? '留空保持原值' : '留空则使用服务端环境变量'"
            autocomplete="off"
          />
        </label>
      </div>
      <p class="settings-hint">
        API 格式按服务商文档选择：/v1/chat/completions 用 OpenAI，/v1/messages 用 Claude。
        上下文长度按服务商文档填写（如 128000）；留空表示沿用模型默认值。
        最大输出长度是模型一次回复的 token 上限（含思考）：太小会导致回答被截断，建议 ≥ 16000；留空沿用服务端全局配置。
        密钥只保存在服务端，不会回显到页面。
      </p>
    </div>
  </Modal>
</template>

<style scoped>
.model-settings {
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.settings-error {
  border-radius: 8px;
}
.section-title {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 13px;
  font-weight: 600;
  color: #262626;
}
.form-title {
  margin-top: 6px;
  padding-top: 10px;
  border-top: 1px solid #ecedf0;
}
.settings-empty,
.settings-hint {
  margin: 0;
  font-size: 12px;
  color: #8c8c8c;
  line-height: 1.7;
}
.profile-row {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 6px 8px;
  border: 1px solid #e5e6eb;
  border-radius: 8px;
  background: #fafafa;
}
.profile-main {
  flex: 1;
  min-width: 0;
  display: flex;
  flex-direction: column;
}
.profile-label {
  font-size: 13px;
  color: #262626;
}
.profile-meta {
  font-size: 12px;
  color: #8c8c8c;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.key-tag {
  margin: 0;
  font-size: 11px;
}
.form-grid {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.field {
  display: grid;
  grid-template-columns: 84px 1fr;
  align-items: center;
  gap: 8px;
  font-size: 13px;
  color: #595959;
}
.context-length {
  width: 100%;
}
</style>
