/**
 * 工具展示元数据：思维链的工具药丸与工作区「工具」面板共用一份。
 *
 * 后端新增工具时这里没登记也能正常显示（回退到工具名 + 默认图标），
 * 想给中文标题 / 专属图标时只改这一处。
 *
 * MCP 工具（`mcp__<server>__<tool>`）由外部配置决定，无法预先登记，
 * 统一走 :func:`resolveToolMeta` 的兜底分支：标题只显示工具名本身，
 * 说明标注来源 server，避免把整串带下划线的原始名称甩给用户。
 */
import type { Component } from 'vue'
import {
  ApiOutlined,
  CodeOutlined,
  EditOutlined,
  FileTextOutlined,
  QuestionCircleOutlined,
  SearchOutlined,
  ToolOutlined,
} from '@ant-design/icons-vue'

export interface ToolMeta {
  label: string
  icon: Component
  /** 面向用户的一句话作用说明（不写参数 / 配置 / 实现机制）。 */
  summary: string
  /**
   * 思维链工具条目的描述行取哪个参数：按数组顺序取第一个非空字符串。
   * 必须按工具语义逐一定义——通用的「path 优先」顺序会让 text_search 显示
   * 检索起点而不是关键字（同一目录下的不同搜索会渲染成一模一样的两行）。
   */
  argPriority: string[]
  /** 需要一并展示的生效范围参数（与主参数用「 · 」连接），如检索起点。 */
  scopeKey?: string
}

/** 未登记工具的参数优先级：按"最能区分这次调用"的顺序猜。 */
export const DEFAULT_ARG_PRIORITY = ['command', 'path', 'query', 'old_string', 'pattern']

/** MCP 工具名：`mcp__<server>__<tool>`，与后端 agent/mcp/constants.py 一致。 */
const MCP_TOOL_PATTERN = /^mcp__(.+?)__(.+)$/

export const TOOL_META: Record<string, ToolMeta> = {
  file_view: {
    label: '查看文件',
    icon: FileTextOutlined,
    summary: '查看文件内容，或列出目录下的文件与子目录。',
    argPriority: ['path'],
  },
  text_search: {
    label: '搜索文本',
    icon: SearchOutlined,
    summary: '按关键字检索文件内容，或按名称查找文件。',
    // 关键字才是这次调用之间唯一可区分的参数；path 只作为范围附在后面。
    argPriority: ['query', 'pattern'],
    scopeKey: 'path',
  },
  file_edit: {
    label: '编辑文件',
    icon: EditOutlined,
    summary: '精确修改文件里的局部内容。',
    argPriority: ['path'],
  },
  shell: {
    label: '执行命令',
    icon: CodeOutlined,
    summary: '执行一条命令行命令。',
    argPriority: ['command'],
  },
  ask_user: {
    label: '向你提问',
    icon: QuestionCircleOutlined,
    summary: '缺少参数或存在歧义时，请你在候选项或自定义输入中补充信息。',
    argPriority: ['purpose'],
  },
}

/**
 * 取工具展示元数据；未登记时按名称生成兜底值。
 *
 * 返回值一定存在，调用方不需要再写 `?? 默认值`——三处调用点各自兜底时
 * 一旦漏掉一处就会出现"面板里有标题、思维链里是原始名"的不一致。
 */
export function resolveToolMeta(name: string): ToolMeta {
  const registered = TOOL_META[name]
  if (registered) return registered

  const mcp = MCP_TOOL_PATTERN.exec(name)
  if (mcp) {
    const [, server, tool] = mcp
    return {
      label: tool,
      icon: ApiOutlined,
      summary: `由外部服务 ${server} 提供的工具。`,
      argPriority: DEFAULT_ARG_PRIORITY,
    }
  }

  return { label: name, icon: ToolOutlined, summary: '', argPriority: DEFAULT_ARG_PRIORITY }
}
