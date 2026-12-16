"""公共配置基类：所有环境共享的字段与默认值。

分层规则：

* :class:`BaseAppSettings` 只放"公共默认值"，具体环境的差异由
  :class:`fiagent.settings.dev.DevSettings` / :class:`fiagent.settings.prod.ProdSettings`
  覆盖；
* 本模块**不得** import 任何工具 / 中间件 / Agent 代码，依赖方向永远是
  ``入口 → orchestration.factory → {orchestration, tools, prompts} → settings``；
* 敏感值统一用 ``SecretStr`` 包裹，避免在日志、异常回显中泄露；
* 不为 DSN、密码等敏感项提供真实默认值。
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

log = logging.getLogger(__name__)

AppEnv = Literal["dev", "staging", "prod"]
CheckpointerType = Literal["none", "memory", "sqlite", "postgres"]
CacheBackendType = Literal["memory", "sqlite"]

#: 允许的日志级别；配置值统一归一化为大写。
LOG_LEVELS: frozenset[str] = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})

#: 各 provider 由 SDK 直接读取的 API Key 环境变量。
#: 未列出的 provider 视为由 SDK 自行处理，不做“缺少凭据”拦截。
PROVIDER_API_KEY_ENV: dict[str, tuple[str, ...]] = {
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
}


class CheckpointerConfigError(RuntimeError):
    """checkpointer 配置缺失或初始化失败（启动期直接失败，不静默回退）。"""


@dataclass(frozen=True)
class ModelCredentials:
    """单个模型的凭据覆盖（自定义模型用），与全局 ``Settings`` 相互独立。

    空字符串表示**不传该参数**：``api_key`` 由 SDK 从环境变量读取，``base_url``
    用 SDK 的官方地址；不会继承 ``MODEL_API_KEY`` / ``MODEL_BASE_URL``。
    这样同一个服务里，自定义模型与 ``.env`` 的默认模型可以使用不同端点。
    """

    api_key: str = ""
    base_url: str = ""


DEFAULT_IGNORE_DIRS: tuple[str, ...] = (
    ".git",
    ".hg",
    ".svn",
    ".idea",
    ".vscode",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    "dist",
    "build",
    ".fiagent",
)

DEFAULT_IGNORE_GLOBS: tuple[str, ...] = (
    "*.pyc",
    "*.pyo",
    "*.so",
    "*.dll",
    "*.exe",
    "*.zip",
    "*.tar.gz",
    "*.lock",
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.gif",
    "*.pdf",
)

#: 工作区抽屉默认隐藏的敏感文件（浏览器是新的入口，不能把密钥直接吐给页面）。
#: 这些规则同时作用于"列树"与"读文件"——树里隐藏的文件也不能靠拼 URL 读到。
DEFAULT_WEB_WORKSPACE_IGNORE_GLOBS: tuple[str, ...] = (
    *DEFAULT_IGNORE_GLOBS,
    ".env*",
    "*.pem",
    "*.key",
    "id_rsa*",
    "*credentials*.json",
)

#: 配置模板：不含真实密钥，即使命中上面的隐藏规则也始终可见。
WEB_WORKSPACE_ALWAYS_VISIBLE_FILES: frozenset[str] = frozenset({".env.example"})

DEFAULT_DENY_COMMAND_PATTERNS: tuple[str, ...] = (
    # —— 绝对禁止：即使人工审批也不放行 ——
    # 删除整个根目录 / 家目录（比普通删除更致命，单独一条）
    r"\brm\s+(-[^\s]+\s+)*-[a-z]*r[a-z]*f\s+(/|~|\$HOME)(?:\s|/|$)",
    r"\brmdir\s+/(?:\s|$)",
    r"\bmkfs(\.\w+)?\b",
    r"\bdd\s+if=",
    r"\bformat\s+[a-zA-Z]:",
    r"\bdiskpart\b",
    r"\bchmod\s+-R\s+777\b",
    r"\bshutdown\b",
    r"\breboot\b",
    r"\binit\s+0\b",
    r"\bsudo\b",
    r"\bsu\s+-\s*root\b",
    r":\(\)\s*\{\s*:\|:&\s*\};:",
    r"\bcurl\b[^\n|]*\|\s*(sudo\s+)?(ba|z|k)?sh\b",
    r"\bwget\b[^\n|]*\|\s*(sudo\s+)?(ba|z|k)?sh\b",
    r"\bgit\s+push\b[^\n]*(--force|-f)\b",
    r"\bhistory\s+-c\b",
)

DEFAULT_APPROVAL_COMMAND_PATTERNS: tuple[str, ...] = (
    # —— 需人工审批：删除 / 改写类操作 ——
    # 阶段 3 真实事故复盘：原先 deny-list 按"命令+开关"匹配，模型换个写法
    # （"rmdir /s /q x" → "rmdir x"）就绕过去了。现在删除类动词按**命令名**拦截，
    # 且不再直接拒绝，而是**申请授权**：由用户决定是否执行。
    r"(?<![\w.-])(rm|rmdir|rd|del|erase|shred|unlink|ri)(?![\w.-])",
    r"\bRemove-Item\b",
    r"\bMove-Item\b",
    r"(?<![\w.-])(mv)(?![\w.-])",
    # 解释器绕开形态：python / node 里直接调删除 API
    r"\b(shutil\.rmtree|shutil\.move|os\.remove|os\.unlink|os\.rmdir|os\.removedirs"
    r"|fs\.rm|fs\.unlink|fs\.rmdir|rimraf|rmSync|unlinkSync)\b",
    # 版本控制里的破坏性操作
    r"\bgit\s+rm\b",
    r"\bgit\s+clean\b",
    r"\bfind\b[^\n]*-delete\b",
)

DEFAULT_DENY_PATH_FRAGMENTS: tuple[str, ...] = (
    "/etc",
    "/boot",
    "/dev",
    "/proc",
    "/sys",
    "/bin",
    "/sbin",
    "/usr/bin",
    "/usr/sbin",
    "C:/Windows",
    "C:/Program Files",
    "C:/Program Files (x86)",
)

#: 压缩整数字段的（默认值, 下限, 上限）。上限只为拦住明显手误
#: （例如把 token 数多写四个零），不表达"合理"区间。
_COMPACTION_INT_RULES: dict[str, tuple[int, int, int]] = {
    "compaction_keep_tokens": (15_000, 1_000, 1_000_000),
    "compaction_buffer_min_tokens": (16_000, 0, 1_000_000),
    "compaction_context_window_tokens": (0, 0, 10_000_000),
    "compaction_tail_tool_output_chars": (2_000, 200, 200_000),
}

#: 合法策略名的形状（字母开头，仅小写字母/数字/下划线/连字符）。
#: 只校验形状、不校验存在性：新增策略只需注册，见 BaseAppSettings 里的说明。
_STRATEGY_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")


class BaseAppSettings(BaseSettings):
    """Agent 的全部可变配置（公共默认值）。

    每个字段都可通过同名大写环境变量或 ``.env`` 覆盖，例如
    ``MODEL=openai:gpt-4o-mini``、``TOOL_ENABLE_SHELL=true``。
    列表类型字段在环境变量中使用 JSON 数组写法。

    环境差异由子类覆盖字段默认值实现；进程环境变量与 ``.env`` 的优先级
    高于类默认值，因此部署时注入的值始终生效。
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=(),
    )

    # ------------------------------------------------------------------ 应用
    app_name: str = Field(default="fiAgent", description="应用名称（日志与 API 文档标题）")
    app_env: AppEnv = Field(default="dev", description="运行环境标识：dev / staging / prod")
    log_level: str = Field(default="INFO", description="日志级别：DEBUG / INFO / WARNING / ERROR / CRITICAL")
    debug: bool = Field(default=False, description="开发态调试标志；dev 环境默认开启")
    local_principal: str = Field(
        default="local",
        description=(
            "单用户本地部署的身份标识。所有请求都以该 principal 归属会话与状态目录；"
            "接入真实认证时替换 server/local_principal.py 的中间件即可"
        ),
    )
    workspace_root: Path = Field(
        default_factory=Path.cwd,
        description="所有工具操作的工作目录边界（相对路径以此为基准）",
    )

    # ------------------------------------------------------------------ 模型
    model: str = Field(default="openai:gpt-4o-mini", description="模型标识，格式 provider:model_name")
    model_options: list[str] = Field(
        default_factory=list,
        description=(
            "前端可切换的模型清单（provider:model_name）。"
            "为空表示只有 MODEL 一个选项；MODEL 始终作为默认项排在第一位"
        ),
    )
    model_api_key: SecretStr | None = Field(
        default=None,
        description="模型 API Key；留空则回退到厂商自带的环境变量",
    )
    model_base_url: str | None = Field(
        default=None,
        description=(
            "模型服务的 base_url（OpenAI 兼容端点）。"
            "官方 API 留空；用中转站/自建网关时填完整前缀，如 https://your-proxy.example.com/v1"
        ),
    )
    model_temperature: float = Field(default=0.0, ge=0.0, le=2.0, description="采样温度")
    model_timeout: float = Field(default=60.0, gt=0, description="单次模型调用超时（秒）")
    model_max_retries: int = Field(
        default=1,
        ge=0,
        description=(
            "模型 SDK 层的单次请求重试次数（429 / 5xx / 连接错误）。"
            "只由 SDK 处理限流；节点级重试在 agent.session.resilience 里另行配置，两者相乘"
        ),
    )
    model_max_tokens: int | None = Field(
        default=None,
        gt=0,
        description=(
            "单次模型调用的最大输出 tokens；留空则用厂商默认（Anthropic 兼容端点常为 4096）。"
            "扩展思考的 thinking 也计入这个预算：值太小时模型可能思考未完就撞上上限，"
            "本轮只剩思考块、没有正文。"
        ),
    )

    # -------------------------------------------------------------- 工具开关
    tool_enable_file_view: bool = Field(default=True, description="是否启用 file_view 工具")
    tool_enable_text_search: bool = Field(default=True, description="是否启用 text_search 工具")
    tool_enable_skill_read: bool = Field(
        default=True,
        description=(
            "是否启用 skill_read 工具。该工具只读取目录式 Skill 包 references/ 下的资料，"
            "不受工作区隔离影响；关闭后 Skill 指令里引用的详细资料不可达"
        ),
    )
    tool_enable_file_edit: bool = Field(default=True, description="是否启用 file_edit 工具")
    tool_enable_shell: bool = Field(
        default=False,
        description="是否启用 shell 工具（最后手段，默认关闭）",
    )
    tool_enable_ask_user: bool = Field(
        default=True,
        description=(
            "是否启用 ask_user 提问工具。关闭后模型不再向用户收集缺失参数或澄清歧义；"
            "提问的挂起 / 恢复由 LangGraph interrupt 实现，要求 checkpointer 不为 none"
        ),
    )

    # -------------------------------------------------------------- MCP 工具
    mcp_enabled: bool = Field(
        default=False,
        description=(
            "是否启用 MCP 工具。默认关闭——MCP server 由开发者通过配置文件声明，"
            "不存在页面配置入口；开关打开但缺少配置文件时启动失败"
        ),
    )
    mcp_config_file: str = Field(
        default="",
        description=(
            "MCP server 配置文件路径（JSON）。仅开发者可写，"
            "格式见 docs/mcp.md 与仓库根目录 mcp.servers.example.json"
        ),
    )
    mcp_connect_timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        description="单个 MCP server 的握手超时（秒）：含启动子进程、initialize 与 tools/list",
    )
    mcp_tool_call_timeout_seconds: float = Field(
        default=120.0,
        gt=0,
        description="单次 MCP 工具调用超时（秒）；可被配置文件中单个 server 的 timeout_seconds 覆盖",
    )
    mcp_tool_result_max_chars: int = Field(
        default=8000,
        gt=0,
        description="MCP 工具返回文本的截断上限（字符），与 shell 输出上限同量级",
    )
    mcp_reconnect_cooldown_seconds: float = Field(
        default=2.0,
        ge=0,
        description=(
            "重连冷却（秒）。重连失败后，冷却窗口内的调用直接返回错误，"
            "避免每次请求都重启一个子进程（重连风暴）"
        ),
    )
    mcp_retry_on_disconnect: bool = Field(
        default=False,
        description=(
            "连接中断时是否自动重试当前调用。默认关闭：MCP 的 tools/call 不保证幂等，"
            "若工具已在 server 侧执行成功而响应丢失，重试会重复执行（重复写库/扣款）。"
            "只对确认幂等的只读 server 打开"
        ),
    )
    mcp_health_check_seconds: float = Field(
        default=0.0,
        ge=0,
        description=(
            "后台健康检查周期（秒），0 表示关闭。关闭时依赖调用失败触发惰性重连；"
            "打开后会周期性 ping，更早发现失效连接，代价是一个常驻线程"
        ),
    )
    mcp_resource_max_listed: int = Field(
        default=20,
        ge=1,
        description="资源读取工具的描述里列出的资源条数上限，避免描述随资源数量无限增长",
    )

    # -------------------------------------------------- Skill（/ 斜杠命令）
    skill_enabled: bool = Field(
        default=True,
        description=(
            "是否启用斜杠命令调用 Skill。关闭后以 / 开头的输入按普通提问处理。"
            "Skill 装载与解析在 fiagent/skills.py，CLI 与 Web 共用"
        ),
    )
    skill_packages_root: str = Field(
        default="skills",
        description=(
            "目录式 Skill 包的根目录：每个子目录放一个 SKILL.md，参考资料放 references/。"
            "相对路径以仓库根目录为基准；目录不存在时视为没有 Skill。"
            "管理面板的新建/编辑也写这里，见 docs/skills.md"
        ),
    )

    # -------------------------------------------------------------- 工具参数
    tool_shell_timeout_seconds: float = Field(default=60.0, gt=0, description="shell 单条命令超时（秒）")
    tool_shell_max_output_chars: int = Field(default=8000, gt=0, description="shell 输出截断上限（字符）")
    tool_file_view_max_lines: int = Field(default=120, gt=0, description="file_view 返回行数上限")
    tool_file_view_max_line_chars: int = Field(default=2000, gt=0, description="file_view 单行截断长度")
    tool_file_view_max_bytes: int = Field(default=1_000_000, gt=0, description="file_view 可读取的最大字节数")
    tool_skill_read_max_chars: int = Field(
        default=30_000, gt=0, description="skill_read 单次返回的字符上限"
    )
    tool_skill_read_max_bytes: int = Field(
        default=1_000_000, gt=0, description="skill_read 可读取的单个参考资料字节上限"
    )
    tool_file_edit_max_bytes: int = Field(default=1_000_000, gt=0, description="file_edit 可写入的最大文件字节数")
    tool_file_edit_max_diff_lines: int = Field(default=60, gt=0, description="file_edit 返回 diff 的最大行数")
    tool_search_max_depth: int = Field(default=10, ge=1, description="text_search 递归深度上限")
    tool_search_max_results: int = Field(default=200, gt=0, description="text_search 命中总条数上限")
    tool_search_max_matches_per_file: int = Field(default=50, gt=0, description="text_search 单文件命中条数上限")
    tool_search_max_file_bytes: int = Field(default=2_000_000, gt=0, description="text_search 参与检索的最大文件字节数")
    tool_search_max_line_chars: int = Field(
        default=200, gt=0, description="text_search 命中行的展示长度上限"
    )
    tool_file_view_binary_sniff_bytes: int = Field(
        default=8192, gt=0, description="file_view 探测二进制文件时读取的字节数"
    )
    tool_search_ignore_dirs: list[str] = Field(
        default_factory=lambda: list(DEFAULT_IGNORE_DIRS),
        description="text_search 忽略的目录名",
    )
    tool_search_ignore_globs: list[str] = Field(
        default_factory=lambda: list(DEFAULT_IGNORE_GLOBS),
        description="text_search 忽略的文件通配符",
    )

    # -------------------------------------------------------------- 状态目录
    agent_state_root: Path = Field(
        default_factory=lambda: Path(".fiagent") / "state",
        description=(
            "按 principal 隔离的状态目录父路径："
            "<root>/<principal>/checkpoints.sqlite 与 sessions.db"
        ),
    )
    agent_secret_key: SecretStr | None = Field(
        default=None,
        description=(
            "模型凭据的加密主密钥。留空时退回本地密钥文件；只从环境变量读取"
        ),
    )

    # ------------------------------------------------------------------ Trace
    trace_enabled: bool = Field(
        default=True,
        description=(
            "全链路轨迹采集总开关。单用户本地部署默认开启；关闭后轨迹页只展示"
            "已有记录，不再产生新轨迹"
        ),
    )
    trace_part_max_bytes: int = Field(
        default=262_144,
        ge=1024,
        le=4_194_304,
        description="单个 trace part 的 UTF-8 字节上限；超限截断并保留原始大小与 sha256",
    )
    trace_queue_size: int = Field(
        default=10_000,
        ge=100,
        le=1_000_000,
        description="Trace 有界队列长度；队列满时丢弃 trace 并把该轮标记为 incomplete",
    )

    agent_session_retention_days: int = Field(
        default=3,
        ge=0,
        description=(
            "会话保留天数：最后更新时间早于该天数的会话连同检查点一起清理。"
            "0 表示不自动清理（需自行管理磁盘）"
        ),
    )
    agent_session_max_per_user: int = Field(
        default=50,
        ge=0,
        description=(
            "单用户会话数量上限：新建会话后若活跃会话数超过该值，按最后更新时间"
            "从早到晚删除多余会话（连同检查点）。0 表示不限制"
        ),
    )
    agent_session_sweep_seconds: int = Field(
        default=3600,
        ge=60,
        description="过期会话清理任务的执行间隔（秒），启动后立即执行首轮",
    )

    # ---------------------------------------------------------- 资源上限
    agent_max_active_threads_per_user: int = Field(
        default=3,
        ge=1,
        description="单用户同时进行的会话轮次上限，超限返回 429",
    )
    agent_workspace_quota_bytes: int = Field(
        default=200 * 1024 * 1024,
        gt=0,
        description="单用户工作区磁盘占用上限（字节），超限返回 413",
    )
    agent_turn_timeout_seconds: float = Field(
        default=600.0,
        gt=0,
        description=(
            "单轮对话最长耗时（秒），超限以 error 事件终止并给出 code。"
            "默认 600：带扩展思考的模型 + 多轮工具循环（每轮 2~3 次工具调用）"
            "在 300 秒内容易误伤；可用 AGENT_TURN_TIMEOUT_SECONDS 调整"
        ),
    )
    agent_turn_max_tokens: int = Field(
        default=200_000,
        gt=0,
        description=(
            "单轮对话 token 上限。优先用模型返回的 usage_metadata 累加；"
            "厂商不返回用量时按 agent_token_chars_per_token 估算"
        ),
    )
    agent_token_chars_per_token: float = Field(
        default=4.0,
        gt=0,
        description="无 usage_metadata 时把字符数折算成 token 的系数（估算，非精确计数）",
    )

    # ------------------------------------------------------------------ 安全
    safety_deny_command_patterns: list[str] = Field(
        default_factory=lambda: list(DEFAULT_DENY_COMMAND_PATTERNS),
        description="shell 命令拒绝执行的正则（绝对禁止，由 safety 中间件直接拦截）",
    )
    safety_approval_command_patterns: list[str] = Field(
        default_factory=lambda: list(DEFAULT_APPROVAL_COMMAND_PATTERNS),
        description="需要人工授权才能执行的命令正则（由 approval 中间件挂起并询问用户）",
    )
    safety_allowed_command_patterns: list[str] = Field(
        default_factory=list,
        description=(
            "允许执行的命令正则（优先级高于 deny-list）。"
            "用于精确放行个别命令，例如放行 git rm：[\"^git rm \"]"
        ),
    )
    safety_deny_path_fragments: list[str] = Field(
        default_factory=lambda: list(DEFAULT_DENY_PATH_FRAGMENTS),
        description=(
            "禁止访问的路径：含 / 的条目按绝对前缀匹配（/etc 命中 /etc/passwd），"
            "不含 / 的条目按路径段精确匹配（.ssh 命中 a/.ssh/id_rsa）"
        ),
    )
    safety_check_paths_in_commands: bool = Field(
        default=True,
        description="是否检查命令串中出现的绝对路径是否越界",
    )
    safety_allowed_roots: list[str] = Field(
        default_factory=list,
        description="额外允许访问的根目录；为空表示仅允许 workspace_root",
    )

    # ------------------------------------------------------------ 编排与工具策略
    middleware_enable_context: bool = Field(default=True, description="是否在 prepare 节点组装动态系统提示词")
    middleware_enable_tool_policy: bool = Field(default=True, description="是否按用户意图收窄模型可见的工具集")
    middleware_enable_safety: bool = Field(default=True, description="是否启用安全护栏（危险命令与越界路径拦截）")
    middleware_enable_approval: bool = Field(
        default=True,
        description=(
            "是否启用人工授权：删除/改写类命令会挂起 Agent 并询问用户。"
            "关闭后这些命令会被安全护栏直接拒绝（更保守）。"
        ),
    )
    middleware_enable_tool_error: bool = Field(
        default=True, description="是否启用工具错误转消息（工具失败不终止整次运行）"
    )
    middleware_enable_workspace_paths: bool = Field(
        default=True,
        description=(
            "是否启用工具结果的工作区路径归一化中间件：把工具输出里的工作区绝对路径替换为 '.'，"
            "避免模型复述或 tool_result 事件把服务器目录结构带给前端。关闭后路径原样透出。"
        ),
    )
    # ---------------------------------------------------- 路径泄露防护（三层共用）
    path_sanitize_mode: str = Field(
        default="relative",
        description=(
            "绝对路径清洗模式，三层（工具返回值 / 历史消息 / 响应输出）共用。"
            "relative=工作区内绝对路径转相对路径、工作区外原样；"
            "redact=在 relative 基础上把无法相对化的绝对路径遮蔽为 <path>；"
            "audit=只记审计日志、不改写（上线前度量泄漏面用）。"
        ),
    )
    # ------------------------------------------------------------ 上下文压缩
    # 触发阈值 = 窗口 − max(窗口 × buffer_ratio, buffer_min_tokens)；
    # 判定逻辑与全部依据见 fiagent/compaction/（阈值公式在 threshold.py）。
    compaction_auto: bool = Field(
        default=True,
        description=(
            "是否启用自动上下文压缩。关闭后仅在 /compact 或 provider 报输入过长时"
            "（且 COMPACTION_AUTO 打开）才会压缩；已压缩过的会话仍按 checkpoint 过滤历史"
        ),
    )
    compaction_keep_tokens: int = Field(
        default=15_000,
        description=(
            "压缩后保留的最近原文预算（token）。约等于 6k~7k 汉字或 300~500 行代码，"
            "足以覆盖正在处理的文件与最近几次工具调用"
        ),
    )
    compaction_buffer_ratio: float = Field(
        default=0.15,
        description=(
            "预留缓冲区占窗口的比例（0~0.5）。压缩后紧接着的一轮工具循环通常占 8k~25k "
            "token，15% 在 200k 窗口下留 30k；0 表示只用 buffer_min_tokens"
        ),
    )
    compaction_buffer_min_tokens: int = Field(
        default=16_000,
        description=(
            "缓冲区绝对下限（token）。小窗口模型（32k/64k）按比例只留 4.8k/9.6k，"
            "不足以放下一次工具循环，故设下限"
        ),
    )
    compaction_strategy: str = Field(
        default="summary",
        description=(
            "压缩策略：summary（不带工具的模型按模板产出摘要）/ native（provider 原生压缩）。"
            "native 需要 provider 在 fiagent/compaction/capabilities.py 白名单里，否则报不支持"
        ),
    )
    compaction_model: str = Field(
        default="",
        description=(
            "压缩专用模型（provider:model 或自定义模型 id）。留空用当前会话模型；"
            "解析失败回退当前会话模型并记录告警"
        ),
    )
    compaction_context_window_tokens: int = Field(
        default=0,
        description=(
            "上下文窗口覆盖值（token）。0 表示自动解析：优先取模型的 "
            "profile.max_input_tokens（自定义模型即「设置模型」里的上下文长度）；"
            "解析不到视为窗口未知，不自动触发压缩"
        ),
    )
    compaction_tail_tool_output_chars: int = Field(
        default=2_000,
        description=(
            "注入 <recent-context> 时单条工具输出的字符上限。与 SSE 展示截断同量级，"
            "使模型看到的细节程度与用户看到的一致"
        ),
    )
    compaction_template_profile: str = Field(
        default="default",
        description=(
            "摘要模板 profile（见 fiagent/compaction/templates.py 的 TEMPLATE_PROFILES），"
            "用于按语言或团队切换模板；未知值回退 default"
        ),
    )
    compaction_template_file: str = Field(
        default="",
        description=(
            "外部摘要模板文件（JSON，字段全部可选）。非空时覆盖 profile 里的对应字段，"
            "读取或解析失败回退内置模板；格式见 docs/compaction.md"
        ),
    )

    # ------------------------------------------------------------------ 会话
    session_thread_id: str = Field(default="default", description="默认会话 thread_id")
    checkpointer_type: CheckpointerType = Field(
        default="memory",
        description="检查点类型：none / memory / sqlite / postgres",
    )
    checkpointer_path: Path = Field(
        default_factory=lambda: Path(".fiagent/checkpoints.sqlite"),
        description="SQLite checkpointer 的数据库文件路径",
    )
    agent_checkpoint_dsn: SecretStr | None = Field(
        default=None,
        description=(
            "PostgreSQL checkpointer 连接串（CHECKPOINTER_TYPE=postgres 时必填）。"
            "推荐使用同实例下的独立 schema（连接串 options=-c search_path=fiagent）"
            "或独立 database + 独立账号，因为 setup() 需要建表/建索引权限。"
            "敏感项，无默认值，只从环境变量注入"
        ),
    )
    agent_checkpoint_pool_size: int = Field(
        default=10,
        ge=1,
        le=100,
        description="PostgreSQL checkpointer 连接池上限（max_size）；默认 10",
    )
    agent_checkpoint_skip_setup: bool = Field(
        default=False,
        description=(
            "跳过 PostgresSaver.setup()。仅在已用 DDL 账号预先建好 checkpoint 表、"
            "运行账号没有建表权限时打开；默认 false（首次启动自动建表，重复调用幂等）"
        ),
    )
    agent_checkpoint_durability: Literal["sync", "async", "exit"] = Field(
        default="sync",
        description=(
            "检查点落盘时机：sync（每个 super-step 同步落盘）/ async（异步，写入更快）"
            " / exit（只在结束时写）。重试与幂等键都以「上一 super-step 已落盘」为前提，"
            "弱于 sync 时会放大「恢复点回退导致外部副作用被重放」的窗口；"
            "Postgres 写入延迟高时可下调为 async 换取吞吐"
        ),
    )

    # -------------------------------------------------------------- 节点缓存
    cache_enabled: bool = Field(
        default=False,
        description=(
            "是否启用 LangGraph 节点缓存。只有 model 节点挂 cache_policy；"
            "approval / question 含 interrupt()、tools 有副作用，均不缓存。默认关闭"
        ),
    )
    cache_backend: CacheBackendType = Field(
        default="memory",
        description=(
            "缓存后端：memory（进程内，重启失效）/ sqlite（按 principal+model 分文件落盘）。"
            "两种后端都没有条目数上限，过期项只在读取时惰性删除"
        ),
    )
    cache_ttl_seconds: int = Field(
        default=300,
        gt=0,
        description="缓存条目存活时间（秒）。必须为正值，否则条目永不过期且无淘汰策略",
    )
    cache_path: Path = Field(
        default_factory=lambda: Path(".fiagent/cache.sqlite"),
        description="sqlite 缓存后端的基础路径；实际文件按 principal+model 派生独立后缀",
    )

    # ------------------------------------------------------------------ Web 服务
    web_host: str = Field(default="127.0.0.1", description="Web 服务监听地址")
    web_port: int = Field(default=8000, ge=1, le=65535, description="Web 服务监听端口")
    web_sessions_path: Path = Field(
        default_factory=lambda: Path(".fiagent/sessions.json"),
        description=(
            "旧版会话注册表（JSON）。仅作为迁移来源保留：同名目录下会生成 "
            "sessions.db，首次访问时自动导入并改名为 .migrated.bak"
        ),
    )
    web_frontend_dist: Path = Field(
        default_factory=lambda: Path("frontend/dist"),
        description="前端构建产物目录；存在时由 Web 服务直接托管",
    )
    web_model_profiles_dir: Path = Field(
        default_factory=lambda: Path(".fiagent/model-profiles"),
        description=(
            "自定义模型配置目录；按 principal 分为 <principal>/models.json。"
            "API Key 保存在服务端，响应中只回显脱敏信息"
        ),
    )

    # ------------------------------------------------- Web 工作区抽屉（只读浏览）
    web_workspace_ignore_dirs: list[str] = Field(
        default_factory=lambda: list(DEFAULT_IGNORE_DIRS),
        description="工作区抽屉隐藏的目录名（.venv / node_modules 等）",
    )
    web_workspace_ignore_globs: list[str] = Field(
        default_factory=lambda: list(DEFAULT_WEB_WORKSPACE_IGNORE_GLOBS),
        description="工作区抽屉隐藏的文件通配符（含 .env 等敏感文件）",
    )
    web_workspace_max_depth: int = Field(default=8, ge=1, le=32, description="文件树最大递归深度")
    web_workspace_max_nodes: int = Field(default=2000, ge=1, description="单次返回的文件树节点上限")
    web_workspace_file_max_bytes: int = Field(
        default=500_000, gt=0, description="工作区抽屉可读取的最大文件字节数"
    )
    web_workspace_file_max_lines: int = Field(
        default=500, gt=0, description="工作区抽屉单次返回的最大行数"
    )

    # -------------------------------------------------------------- 运行能力
    @property
    def is_production(self) -> bool:
        """当前配置是否生产档位；用于启动预热等差异化行为。"""
        return False

    def has_model_credentials(self, model_id: str | None = None) -> bool:
        """判断某个模型是否有可用的全局凭据。

        检查顺序：``MODEL_API_KEY`` → 该 provider 的 SDK 环境变量
        （如 ``OPENAI_API_KEY`` / ``ANTHROPIC_API_KEY``）。未登记的 provider
        返回 ``True``，交给 SDK 自己判断，避免误伤其它厂商。
        """
        if self.model_api_key is not None and self.model_api_key.get_secret_value().strip():
            return True
        target = (model_id or self.model).strip()
        provider = target.partition(":")[0].strip().lower()
        env_names = PROVIDER_API_KEY_ENV.get(provider)
        if env_names is None:
            return True
        return any((os.getenv(name) or "").strip() for name in env_names)

    # -------------------------------------------------------------- 校验器
    @field_validator("workspace_root")
    @classmethod
    def _resolve_workspace_root(cls, value: Path) -> Path:
        """把工作目录固化为绝对路径，避免运行期漂移。"""
        return value.expanduser().resolve()

    @field_validator("agent_state_root")
    @classmethod
    def _resolve_agent_roots(cls, value: Path) -> Path:
        """状态根固化为绝对路径：启动自检与目录拼装都依赖绝对路径。"""
        return value.expanduser().resolve()

    @field_validator("model")
    @classmethod
    def _validate_model(cls, value: str) -> str:
        """模型标识不能为空，且必须是 provider:model 或裸模型名。"""
        if not value.strip():
            raise ValueError("model 不能为空")
        return value.strip()

    @field_validator("model_options")
    @classmethod
    def _validate_model_options(cls, value: list[str]) -> list[str]:
        """去掉空白项：``["a", "", " "]`` 只保留 ``["a"]``。"""
        return [item.strip() for item in value if item.strip()]

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        """日志级别统一大写，并拒绝拼写错误，避免启动后才暴露。"""
        normalized = value.strip().upper()
        if normalized not in LOG_LEVELS:
            raise ValueError(f"log_level 必须是 {sorted(LOG_LEVELS)} 之一，当前为 {value!r}")
        return normalized

    # ---------------------------------------------------- 压缩配置（非法值回退）
    # 压缩不是启动硬依赖：配置写错时夹紧到默认值并告警，而不是让服务起不来。
    # 与 log_level 之类"必须正确才能运行"的配置区别对待。
    @field_validator("compaction_auto", mode="before")
    @classmethod
    def _validate_compaction_auto(cls, value: object) -> bool:
        """布尔开关；无法识别时按默认（开启）处理。"""
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        text = str(value).strip().lower()
        if text in {"1", "true", "yes", "on", "y"}:
            return True
        if text in {"0", "false", "no", "off", "n"}:
            return False
        log.warning("COMPACTION_AUTO=%r 非法，回退默认值 true", value)
        return True

    @field_validator(
        "compaction_keep_tokens",
        "compaction_buffer_min_tokens",
        "compaction_context_window_tokens",
        "compaction_tail_tool_output_chars",
        mode="before",
    )
    @classmethod
    def _validate_compaction_int(cls, value: object, info: ValidationInfo) -> int:
        """整数字段：不可解析 → 默认值；越界 → 夹紧到边界。"""
        default, minimum, maximum = _COMPACTION_INT_RULES[info.field_name]
        try:
            # 允许 "15000" 与 "15000.0" 两种写法（dotenv / YAML 都可能给出浮点串）。
            number = (
                int(float(str(value).strip()))
                if isinstance(value, str)
                else int(value)  # type: ignore[arg-type]
            )
        except (TypeError, ValueError):
            log.warning("%s=%r 非法，回退默认值 %d", info.field_name.upper(), value, default)
            return default
        if number < minimum:
            log.warning(
                "%s=%d 低于下限 %d，夹紧到下限", info.field_name.upper(), number, minimum
            )
            return minimum
        if number > maximum:
            log.warning(
                "%s=%d 超过上限 %d，夹紧到上限", info.field_name.upper(), number, maximum
            )
            return maximum
        return number

    @field_validator("compaction_buffer_ratio", mode="before")
    @classmethod
    def _validate_compaction_ratio(cls, value: object) -> float:
        """缓冲区比例：允许 0（只用绝对下限），上限 0.5（再大等于不压缩）。"""
        try:
            number = float(str(value).strip()) if isinstance(value, str) else float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            log.warning("COMPACTION_BUFFER_RATIO=%r 非法，回退默认值 0.15", value)
            return 0.15
        if number < 0 or number > 0.5:
            log.warning("COMPACTION_BUFFER_RATIO=%r 越界（0~0.5），回退默认值 0.15", value)
            return 0.15
        return number

    @field_validator("compaction_strategy", mode="before")
    @classmethod
    def _validate_compaction_strategy(cls, value: object) -> str:
        """策略名：只校验"是否像一个策略标识"，不认识的名字交给运行时。

        **刻意不在这里列出 summary / native**：策略是扩展点，新增策略只需实现
        ``Compactor`` 并注册（见 fiagent/compaction/strategy.py）；把名单写进配置层
        会让"新增策略"退化成两处改动。未知名字由 ``get_compactor`` 回退 summary
        并记 warning——配置层不 import Agent 代码是分层约束。
        """
        normalized = str(value or "").strip().lower()
        if normalized and _STRATEGY_NAME_RE.fullmatch(normalized):
            return normalized
        log.warning("COMPACTION_STRATEGY=%r 非法，回退 summary", value)
        return "summary"

    @field_validator(
        "compaction_model",
        "compaction_template_profile",
        "compaction_template_file",
        mode="before",
    )
    @classmethod
    def _validate_compaction_text(cls, value: object) -> str:
        """字符串字段：``None`` → 空串，其余去首尾空白。"""
        return "" if value is None else str(value).strip()


    @field_validator("model_max_tokens", mode="before")
    @classmethod
    def _blank_max_tokens(cls, value: object) -> object:
        """``MODEL_MAX_TOKENS=`` 留空表示"用厂商默认"，按 ``None`` 处理。

        dotenv 里写空值是常见写法；不处理会让整份配置解析失败（int 字段收到空串），
        而写的人本意恰恰是"不设上限"。
        """
        if value is None:
            return None
        if isinstance(value, str) and not value.strip():
            return None
        return value


def validate_settings(settings: BaseAppSettings) -> None:
    """启动期显式校验：配置不满足运行条件时直接失败，不做静默降级。

    校验项：

    * 生产档位（``ENVIRONMENT=prod``）必须使用 PostgreSQL 检查点，且
      ``durability=sync``。进程内或单文件检查点在重启后无法恢复会话、人工授权
      中断与幂等键；``async`` / ``exit`` 会扩大「恢复点回退导致外部副作用被
      重放」的窗口。环境变量覆盖类默认值时同样受此约束。
    * ``CHECKPOINTER_TYPE=postgres`` 时必须由进程环境变量注入
      ``AGENT_CHECKPOINT_DSN``。
    * ``CHECKPOINTER_TYPE=none`` 且启用审批 / 提问时记录告警：没有检查点，
      ``interrupt()`` 无处写入，人工授权无法跨轮次或跨进程恢复。

    Raises:
        CheckpointerConfigError: 生产档位不满足持久化要求，或 postgres 缺 DSN。
    """
    if settings.is_production:
        if settings.checkpointer_type != "postgres":
            raise CheckpointerConfigError(
                "生产档位要求 CHECKPOINTER_TYPE=postgres，当前为 "
                f"{settings.checkpointer_type!r}。memory / sqlite / none 无法在进程重启后"
                "恢复会话与人工授权中断；请改用 postgres 并注入 AGENT_CHECKPOINT_DSN，"
                "非持久化检查点仅用于 dev / test。"
            )
        if settings.agent_checkpoint_durability != "sync":
            raise CheckpointerConfigError(
                "生产档位要求 AGENT_CHECKPOINT_DURABILITY=sync，当前为 "
                f"{settings.agent_checkpoint_durability!r}。async / exit 会扩大"
                "恢复点回退窗口，已执行的外部副作用可能被重放。"
            )
    if settings.checkpointer_type == "none" and (
        settings.middleware_enable_approval or settings.tool_enable_ask_user
    ):
        log.warning(
            "CHECKPOINTER_TYPE=none 且启用了人工授权 / 提问工具："
            "interrupt() 没有检查点可写入，挂起的交互无法跨轮次或跨进程恢复；"
            "请改用 sqlite / postgres，或关闭审批与提问工具。"
        )
    if settings.checkpointer_type != "postgres":
        return
    dsn = settings.agent_checkpoint_dsn
    if dsn is None or not dsn.get_secret_value().strip():
        raise CheckpointerConfigError(
            "CHECKPOINTER_TYPE=postgres 但 AGENT_CHECKPOINT_DSN 为空。"
            "请通过环境变量 AGENT_CHECKPOINT_DSN 注入 PostgreSQL 连接串；"
            "推荐同实例下的独立 schema（如 fiagent）或独立 database + 独立账号。"
            "本服务不会降级到 sqlite。"
        )
