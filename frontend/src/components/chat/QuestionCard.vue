<script setup lang="ts">
  /**
   * 提问卡片：一次只渲染一道题，答完进入下一题，可返回上一题修改。
   *
   * 后端恢复端点要求一次提交全部问题的答案，所以逐题只是**界面状态**：
   * 每题草稿留在本地，最后一题点「提交并继续」时汇总成一份答案提交。
   * 提交后卡片进入 running（与助手输出同一轮），提供「停止本轮」；
   * 本轮正常结束由 useChat 移除卡片，不落成「已提交」终态。
   * 提交的是逐题结构而不是文本：服务端按 checkpoint 里的问题定义校验选项值、
   * 必填与多选规则，再格式化成工具结果交回模型。
   */
  import { computed, nextTick, ref, watch } from 'vue'
  import { QuestionCircleOutlined } from '@ant-design/icons-vue'
  import { Button, Tag } from 'ant-design-vue'
  import type { ChatItem, QuestionAnswerPayload, QuestionSpec } from '../../types'

  interface Draft {
    selected: string[]
    custom: string
  }

  const EMPTY_QUESTION: QuestionSpec = {
    id: '',
    question: '',
    description: '',
    options: [],
    multi_select: false,
    allow_custom: true,
    required: false,
    placeholder: ''
  }

  const props = defineProps<{ item: ChatItem; disabled?: boolean }>()
  const emit = defineEmits<{
    answer: [payload: QuestionAnswerPayload]
    stop: []
  }>()

  const drafts = ref<Record<string, Draft>>({})
  /** 当前展示的题目下标；切换会话 / 新卡片时归零。 */
  const currentIndex = ref(0)
  /** 题目内容滚动容器：换题后回到顶部，避免停在上一题的滚动位置。 */
  const itemRef = ref<HTMLElement | null>(null)

  watch(currentIndex, async () => {
    await nextTick()
    itemRef.value?.scrollTo({ top: 0 })
  })

  watch(
    () => props.item.questions,
    (requests) => {
      const next: Record<string, Draft> = {}
      for (const request of requests ?? []) {
        for (const question of request.questions ?? []) {
          next[question.id] = { selected: [], custom: '' }
        }
      }
      drafts.value = next
      currentIndex.value = 0
    },
    { immediate: true }
  )

  const pending = computed(() => props.item.state === 'pending')
  /** 答案已提交、助手仍在输出：与输入区「停止」按钮同一轮，不是终态。 */
  const running = computed(() => props.item.state === 'running')
  const questions = computed<QuestionSpec[]>(() =>
    (props.item.questions ?? []).flatMap((request) => request.questions ?? [])
  )
  const purposes = computed(() =>
    (props.item.questions ?? []).map((request) => request.purpose).filter(Boolean)
  )
  const current = computed<QuestionSpec>(
    () => questions.value[currentIndex.value] ?? EMPTY_QUESTION
  )
  const isLast = computed(() => currentIndex.value >= questions.value.length - 1)

  function draftOf(question: QuestionSpec): Draft {
    if (!drafts.value[question.id]) {
      drafts.value[question.id] = { selected: [], custom: '' }
    }
    return drafts.value[question.id]
  }

  function isActive(question: QuestionSpec, value: string): boolean {
    return draftOf(question).selected.includes(value)
  }

  function answered(question: QuestionSpec): boolean {
    const draft = draftOf(question)
    return draft.selected.length > 0 || draft.custom.trim().length > 0
  }

  /** 当前题是否允许推进：必填题需要至少一项答案，「跳过本题」是显式的例外。 */
  const canProceed = computed(
    () => pending.value && (!current.value.required || answered(current.value))
  )

  function onCustomInput(question: QuestionSpec, event: Event) {
    draftOf(question).custom = (event.target as HTMLTextAreaElement).value
  }

  function toggle(question: QuestionSpec, value: string) {
    const draft = draftOf(question)
    if (question.multi_select) {
      const index = draft.selected.indexOf(value)
      if (index >= 0) draft.selected.splice(index, 1)
      else draft.selected.push(value)
    } else {
      draft.selected = draft.selected[0] === value ? [] : [value]
    }
    // 单选且不允许自定义输入时，选中即视为答完并进入下一题；
    // 多选 / 可输入的题需要用户点「下一题」确认，避免输入过程中跳走。
    if (
      !question.multi_select &&
      !question.allow_custom &&
      !isLast.value &&
      answered(question) &&
      pending.value
    ) {
      currentIndex.value += 1
    }
  }

  function goPrev() {
    if (pending.value && currentIndex.value > 0) currentIndex.value -= 1
  }

  function goNext() {
    if (!canProceed.value) return
    if (isLast.value) submit()
    else currentIndex.value += 1
  }

  function skipCurrent() {
    if (!pending.value) return
    if (isLast.value) submit()
    else currentIndex.value += 1
  }

  function submit() {
    if (!pending.value) return
    emit('answer', {
      skipped: false,
      answers: questions.value.map((question) => {
        const draft = draftOf(question)
        return {
          question_id: question.id,
          selected: [...draft.selected],
          custom: draft.custom.trim(),
          // 未作答的题显式标记跳过：服务端据此放行，且不会把空答案当成必填遗漏。
          skipped: !answered(question)
        }
      })
    })
  }

  function skipAll() {
    if (!pending.value) return
    emit('answer', { skipped: true, answers: [] })
  }
</script>

<template>
  <div class="question-card" :class="item.state">
    <div class="question-head">
      <QuestionCircleOutlined class="question-icon" />
      <span class="question-title">需要你补充信息</span>
      <Tag v-if="running" color="blue">正在继续</Tag>
      <Tag v-else-if="pending" color="gold">等待作答</Tag>
      <Tag v-else color="default">本轮已结束</Tag>
    </div>

    <p v-if="purposes.length" class="question-purpose">{{ purposes.join(' · ') }}</p>

    <div v-if="pending && questions.length" class="question-step">
      <div class="question-progress">
        <span class="progress-text">第 {{ currentIndex + 1 }} / {{ questions.length }} 题</span>
        <div class="progress-dots">
          <span
            v-for="(question, index) in questions"
            :key="question.id"
            class="progress-dot"
            :class="{ active: index === currentIndex, done: answered(question) }"
          />
        </div>
      </div>

      <div ref="itemRef" class="question-item">
        <div class="question-line">
          <span class="question-index">{{ currentIndex + 1 }}.</span>
          <span class="question-text">{{ current.question }}</span>
          <span v-if="current.required" class="question-required">必填</span>
          <span v-else class="question-optional">可选</span>
        </div>
        <p v-if="current.description" class="question-desc">{{ current.description }}</p>

        <div v-if="current.options.length" class="question-options">
          <button
            v-for="option in current.options"
            :key="option.value"
            type="button"
            class="question-option"
            :class="{ active: isActive(current, option.value) }"
            :disabled="disabled"
            @click="toggle(current, option.value)"
          >
            <span class="option-label">{{ option.label || option.value }}</span>
            <span v-if="option.description" class="option-desc">{{ option.description }}</span>
          </button>
        </div>

        <textarea
          v-if="current.allow_custom"
          class="question-custom"
          rows="2"
          :value="draftOf(current).custom"
          :disabled="disabled"
          :placeholder="current.placeholder || '也可以填写其它内容'"
          @input="onCustomInput(current, $event)"
        />
      </div>

      <div class="question-actions">
        <div class="nav-left">
          <Button v-if="currentIndex > 0" :disabled="disabled" @click="goPrev">上一题</Button>
          <Button :disabled="disabled" @click="skipCurrent">
            {{ isLast ? '跳过并提交' : '跳过本题' }}
          </Button>
        </div>
        <div class="nav-right">
          <Button type="link" size="small" :disabled="disabled" @click="skipAll"> 跳过全部 </Button>
          <Button type="primary" :disabled="disabled || !canProceed" @click="goNext">
            {{ isLast ? '提交并继续' : '下一题' }}
          </Button>
        </div>
      </div>
    </div>

    <div v-else-if="running" class="question-running">
      <span class="running-text">已回答 {{ questions.length }} 题，助手正在继续处理…</span>
      <!-- 本轮 busy=true，不能套用 disabled：停止按钮必须始终可点。 -->
      <Button danger ghost size="small" @click="emit('stop')">停止本轮</Button>
    </div>
  </div>
</template>

<style scoped>
  .question-card {
    /* 独立前端没有全局主题变量：在卡片上声明一份浅色回退，子元素按继承取值。 */
    --theme-color: #1677ff;
    --art-gray-100: #f9fafb;
    --art-gray-200: #f3f4f6;
    --art-gray-300: #e5e7eb;
    --art-gray-600: #6b7280;
    --art-gray-700: #4b5563;
    --art-gray-900: #1f2937;
    --default-box-color: #fff;
    --default-border: #e2e8ee;

    display: flex;
    flex-direction: column;
    max-width: 780px;

    /* 高度固定：题目长短、选项多少只影响内部滚动，切换题目时卡片不跳动。 */
    height: clamp(380px, 56vh, 480px);
    padding: 14px 16px;
    background: var(--default-box-color);
    border: 1px solid var(--default-border);
    border-radius: calc(var(--custom-radius, 10px) / 2 + 6px);
    box-shadow: 0 1px 2px rgb(0 0 0 / 6%);
  }

  .question-head {
    display: flex;
    flex-shrink: 0;
    gap: 8px;
    align-items: center;
  }

  .question-icon {
    font-size: 16px;
    color: var(--theme-color);
  }

  .question-title {
    font-weight: 600;
    color: var(--art-gray-900);
  }

  .question-head :deep(.ant-tag) {
    margin-left: auto;
  }

  .question-purpose {
    flex-shrink: 0;
    margin: 8px 0 0;
    font-size: 12px;
    line-height: 1.6;
    color: var(--art-gray-600);
  }

  .question-step {
    display: flex;
    flex: 1;
    flex-direction: column;
    min-height: 0;
    margin-top: 12px;
  }

  .question-item {
    flex: 1;
    min-height: 0;
    padding-right: 4px;
    overflow-y: auto;

    /* 始终预留滚动条槽：题目长短不同时内容区宽度不跳动。 */
    scrollbar-gutter: stable;
  }

  .question-progress {
    display: flex;
    flex-shrink: 0;
    gap: 10px;
    align-items: center;
    margin-bottom: 12px;
  }

  .progress-text {
    font-size: 11px;
    color: var(--art-gray-600);
  }

  .progress-dots {
    display: flex;
    gap: 5px;
  }

  .progress-dot {
    width: 6px;
    height: 6px;
    background: var(--art-gray-300);
    border-radius: 50%;
  }

  .progress-dot.done {
    background: var(--theme-color);
  }

  .progress-dot.active {
    width: 14px;
    background: var(--theme-color);
    border-radius: 3px;
  }

  .question-line {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: baseline;
    font-size: 13px;
    color: var(--art-gray-900);
  }

  .question-index {
    color: var(--theme-color);
  }

  .question-text {
    font-weight: 600;
  }

  .question-required,
  .question-optional {
    font-size: 11px;
    color: var(--art-gray-600);
  }

  .question-required {
    color: var(--theme-color);
  }

  .question-desc {
    margin: 6px 0 0;
    font-size: 12px;
    line-height: 1.6;
    color: var(--art-gray-600);
  }

  .question-options {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 10px;
  }

  .question-option {
    display: flex;
    flex: 1 1 calc(50% - 4px);
    flex-direction: column;
    gap: 2px;
    min-width: 0;
    max-width: calc(50% - 4px);
    padding: 7px 12px;
    font-size: 12px;
    color: var(--art-gray-900);
    text-align: left;
    word-break: break-word;
    cursor: pointer;
    background: var(--art-gray-100);
    border: 1px solid var(--default-border);
    border-radius: calc(var(--custom-radius, 10px) / 3 + 4px);
  }

  .question-option:hover:not(:disabled) {
    border-color: var(--theme-color);
  }

  .question-option.active {
    color: var(--theme-color);
    background: var(--art-gray-200);
    border-color: var(--theme-color);
  }

  .question-option:disabled {
    cursor: default;
    opacity: 0.6;
  }

  .option-label {
    font-weight: 600;
  }

  .option-desc {
    font-size: 11px;
    color: var(--art-gray-600);
  }

  .question-custom {
    display: block;
    width: 100%;
    padding: 8px 10px;
    margin-top: 10px;
    font-size: 12px;
    line-height: 1.6;
    color: var(--art-gray-900);
    resize: vertical;
    background: var(--art-gray-100);
    border: 1px solid var(--default-border);
    border-radius: calc(var(--custom-radius, 10px) / 3 + 4px);
    outline: none;
  }

  .question-custom:focus {
    border-color: var(--theme-color);
  }

  .question-custom::placeholder {
    color: var(--art-gray-600);
  }

  .question-actions {
    display: flex;
    flex-shrink: 0;
    gap: 10px;
    align-items: center;
    justify-content: space-between;
    margin-top: 14px;
  }

  .nav-left,
  .nav-right {
    display: flex;
    gap: 8px;
    align-items: center;
  }

  .question-running {
    display: flex;
    flex: 1;
    gap: 10px;
    align-items: center;
    justify-content: space-between;
    margin-top: 12px;
    font-size: 12px;
    color: var(--art-gray-600);
  }

  .running-text {
    line-height: 1.6;
  }

  /* 窄屏选项改为单列，避免两列文字被压得过窄。 */
  @media (width <= 560px) {
    .question-option {
      flex-basis: 100%;
      max-width: 100%;
    }
  }
</style>
