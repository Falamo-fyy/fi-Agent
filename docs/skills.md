# Skill（斜杠命令）

Skill 是把一段固定的排查 / 执行流程交给 Agent 的方式：用户在输入框输入 `/name 参数`，
框架把 Skill 指令注入本轮用户消息，模型按指令继续执行。

## 目录包格式

唯一的来源是标准目录包：

```
skills/<name>/SKILL.md      # 必需；frontmatter + 指令正文
skills/<name>/references/   # 可选；长文资料，由 skill_read 按需读取
```

`SKILL.md` 的 frontmatter：

```markdown
---
name: review
description: 只读代码审查：按严重程度列出问题，并给出文件名与行号依据
argument_hint: <文件或目录>
default_arguments: 当前工作目录下的主要源码
---

# 正文（指令）
```

| 字段 | 约束 |
| --- | --- |
| `name` | 字母开头，仅字母/数字/下划线/连字符；不得占用元命令名（`help` / `skills` / `compact`） |
| `description` | 非空，≤ 200 字符；用于 `/help` 与候选面板 |
| `instruction` | 正文，≤ 8000 字符；`{arguments}` 会被替换成用户参数 |
| `argument_hint` | ≤ 80 字符，仅展示 |
| `default_arguments` | ≤ 500 字符，用户未给参数时替换 `{arguments}` |

## 运行链路

1. `skills/registry.py::resolve_command` 只把「整条输入以 `/` 开头且命令名合法」识别为命令；
   `/tmp/a.py`、`//x`、正文中的 `/` 都按普通提问处理；
2. 命中 Skill 时把渲染后的指令以固定标记块注入本轮用户消息：
   `<!-- fiagent-skill:<name> --> ... <!-- /fiagent-skill -->`；
3. 工具可见性仍按注入后的文本收窄（`orchestration/tool_policy.py`）；
4. 历史恢复由 `strip_skill_injection` 剥离注入块，界面显示原始 `/name ...`；
5. `/help` 与未知命令不启动模型：分别返回 `skill_list` / `error` 事件（CLI 直接打印）。

## 编写约束

- **指令用词参与工具可见性匹配**：只读 Skill 的指令不要出现「修改 / 写入 / 执行 / 测试」
  等关键词，否则会把 `file_edit`、`shell` 暴露给模型；
- 需要读取详细资料时，在指令里明确写出 `references/xxx.md` 的路径，由 `skill_read` 读取；
- Skill 指令是磁盘上的静态文本，用户参数原样拼入；它与普通提问权限相同，
  不额外授予工具或文件系统权限。

## 管理

`GET/POST/PUT/DELETE /api/skill-admin/packages[/{name}]` 支持页面新建 / 编辑 / 删除，
保存后立即重扫整目录并整表替换运行时注册表，不需要重启进程。
`SKILL_ENABLED=false`（CLI 也可用 `--no-skills`）关闭解析，斜杠输入按普通提问处理。
