<script setup lang="ts">
/**
 * 斜杠命令卡片：命中的 Skill，或 /help 返回的清单（不启动 Agent）。
 *
 * 两种形态：
 * - `item.skill`：本轮加载的 Skill（自动加载或用户显式 /xxx），是某一轮的一部分，
 *   会作为思维链上的一项渲染；
 * - `item.skills`：`/help` 的可用命令清单，是独立菜单，不属于任何一轮。
 */
import type { ChatItem } from '../../types'

defineProps<{ item: ChatItem }>()
</script>

<template>
  <div class="skill-card">
    <template v-if="item.skill">
      <div class="skill-line">
        <span class="skill-name">{{
          item.skill.auto ? `自动加载 · /${item.skill.name}` : `/${item.skill.name}`
        }}</span>
        <span class="skill-desc">{{ item.skill.description }}</span>
      </div>
      <div v-if="item.skill.arguments" class="skill-args">参数：{{ item.skill.arguments }}</div>
    </template>
    <template v-else>
      <div class="skill-line">
        <span class="skill-name">可用斜杠命令</span>
        <span class="skill-desc">在输入框以 / 开头调用</span>
      </div>
      <div v-for="entry in item.skills ?? []" :key="entry.name" class="skill-line skill-row">
        <span class="skill-name">{{ entry.usage }}</span>
        <span class="skill-desc">{{ entry.description }}</span>
      </div>
      <div class="skill-line skill-row">
        <span class="skill-name">/help</span>
        <span class="skill-desc">显示本清单</span>
      </div>
      <div class="skill-line skill-row">
        <span class="skill-name">/compact</span>
        <span class="skill-desc">立即压缩当前会话的上下文</span>
      </div>
    </template>
  </div>
</template>

<style scoped>
/* Skill 卡片：中性灰，与工作区面板的无高亮约定一致 */
.skill-card {
  max-width: 780px;
  padding: 10px 12px;
  font-size: 13px;
  background: #fafafa;
  border: 1px solid #e5e6eb;
  border-radius: 10px;
}

.skill-line {
  display: flex;
  gap: 12px;
  align-items: baseline;
  line-height: 1.9;
}

.skill-name {
  flex: none;
  min-width: 150px;
  font-weight: 600;
  color: #262626;
  white-space: pre-wrap;
}

.skill-desc {
  color: #8c8c8c;
  word-break: break-word;
}

.skill-row {
  border-top: 1px solid #ecedf0;
}

.skill-args {
  margin-top: 4px;
  color: #8c8c8c;
  word-break: break-word;
  white-space: pre-wrap;
}
</style>
