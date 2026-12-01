"""路径归一化 / 脱敏：全项目唯一实现，供工具层、历史序列化、响应输出三层共用。

**为什么需要**：工作区物理路径会从三条通道漏到客户端——工具返回值、历史消息序列化、
以及流式响应本身。提示词里"不要输出绝对路径"只是软约束，模型仍可能复述工具输出或
自行拼装。这里做确定性处理：识别文本里的绝对路径，按模式相对化或遮蔽。

**三种模式**（由 ``Settings.path_sanitize_mode`` 选择，一处配置三层生效）：

* ``relative``（默认）：落在工作区内的绝对路径转成相对路径（``D:\\ws\\a.txt`` → ``a.txt``），
  工作区外的路径原样保留。系统路径（``/usr/lib/python3.12/...``）是排错线索，替换掉
  只会让 traceback 无法定位，因此默认不动。
* ``redact``：在 ``relative`` 的基础上，把无法相对化的绝对路径遮蔽为 ``<path>``。
  需要"响应里不出现任何绝对路径"时用这一档。
* ``audit``：只检测、只记审计日志，不改写文本。用于上线前度量泄漏面，或临时关掉改写。

**覆盖的写法**：Windows 盘符（正/反斜杠、大小写混写）、``\\\\?\\`` 长路径前缀、UNC
（``\\\\server\\share\\...``）、以及常见 POSIX 顶层目录。判定是否在工作区内交给
``ntpath`` / ``posixpath`` 的 ``relpath``，由它处理大小写与分隔符差异，不靠字符串前缀
比对。

**已知边界**（不做隐藏）：含中文的目录名会截断匹配（中文标点与汉字不在路径字符集里），
结果是工作区前缀被相对化、剩余中文段以相对形式留下；这不是物理路径泄漏。
"""

from __future__ import annotations

import logging
import ntpath
import posixpath
import re
from enum import Enum
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: redact 模式下替换无法相对化路径的占位符
REDACTED_PLACEHOLDER = "<path>"

#: 绝对路径的终止字符：空白、引号、反引号、中英文标点、各类括号、竖线、尖括号、星号
_STOP = '\\s"\'`，。；：、！？（）【】《》,;()\\[\\]{}<>|*'

#: ``\\?\D:\a\b`` 长路径前缀（Windows API 的扩展写法）
_LONG_PATH = r"\\\\\?\\[A-Za-z]:\\[^" + _STOP + r"]*"
#: UNC：``\\server\share\a``
_UNC_PATH = r"\\\\[^\\" + _STOP + r"]+\\[^" + _STOP + r"]*"
#: 盘符：``D:\a``、``D:/a``
_DRIVE_PATH = r"[A-Za-z]:[\\/][^" + _STOP + r"]*"
#: POSIX：只认常见顶层目录，避免把 ``3/4``、``a/b`` 当成绝对路径；lookbehind 排除
#: 紧跟在单词、点、冒号、斜杠之后的 ``/``，URL（``https://host/home/x``）因此不会误伤
_POSIX_PATH = (
    r"(?<![\w:.~/-])/(?:home|root|opt|var|tmp|app|srv|mnt|media|data|usr|etc|Users|Volumes|workspaces|private)"
    r"[^" + _STOP + r"]*"
)

_ABS_PATTERN = re.compile(
    "|".join(f"(?:{pattern})" for pattern in (_LONG_PATH, _UNC_PATH, _DRIVE_PATH, _POSIX_PATH))
)

#: 只用于流式判定：找出「可能已经开始但还没结束」的绝对路径起点
_INCOMPLETE_DRIVE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:$")

#: Windows 长路径前缀：``\\?\``。``ntpath.abspath`` 会把带前缀的路径判成 UNC，
#: 比对前要先剥掉，否则一律被判为"工作区外"
_LONG_PATH_PREFIX = "\\\\?\\"


class SanitizeMode(str, Enum):
    """清洗模式。"""

    RELATIVE = "relative"
    REDACT = "redact"
    AUDIT = "audit"

    @classmethod
    def parse(cls, value: object, *, default: "SanitizeMode | None" = None) -> "SanitizeMode":
        """把配置里的字符串解析成枚举；非法值告警后回落到 ``relative``。"""
        fallback = default or cls.RELATIVE
        if isinstance(value, cls):
            return value
        text = str(value or "").strip().lower()
        try:
            return cls(text)
        except ValueError:
            if text:
                logger.warning("未知的 path_sanitize_mode=%r，按 %s 处理", value, fallback.value)
            return fallback


def _is_windows_style(path: str) -> bool:
    """判断一段路径文本是 Windows 形态（盘符或 UNC）还是 POSIX 形态。"""
    return bool(re.match(r"^(?:[A-Za-z]:|\\\\)", path))


def _relativize(raw: str, root: Path | str | None) -> str | None:
    """把绝对路径转成相对工作区的路径；不在工作区内则返回 ``None``。

    用 ``ntpath`` / ``posixpath`` 的 ``relpath`` 而不是字符串前缀替换：它按各自平台的
    规则比较大小写与分隔符（Windows 路径大小写不敏感、``/`` 与 ``\\`` 等价），
    前缀替换会漏掉 ``d:\\ws`` 这类写法。
    """
    if root is None:
        return None
    root_text = str(root)
    # 长路径前缀（\\?\D:\a）先剥掉：保留它会让 abspath 把路径当成 UNC，永远落在工作区外
    candidate = raw[len(_LONG_PATH_PREFIX):] if raw.startswith(_LONG_PATH_PREFIX) else raw
    if not root_text or _is_windows_style(candidate) != _is_windows_style(root_text):
        return None
    module = ntpath if _is_windows_style(candidate) else posixpath
    try:
        relative = module.relpath(candidate, root_text)
    except ValueError:
        # 不同盘符 / 不同根：无法相对化
        return None
    if relative == module.pardir or relative.startswith(module.pardir + module.sep):
        return None
    return relative


def _audit(layer: str, mode: SanitizeMode, hits: list[str], max_samples: int) -> None:
    """记录命中。``audit`` 模式用 WARNING（这是要看的信号），其它模式降为 DEBUG。"""
    if not hits:
        return
    level = logging.WARNING if mode is SanitizeMode.AUDIT else logging.DEBUG
    logger.log(
        level,
        "路径归一化 layer=%s mode=%s hits=%d samples=%s",
        layer or "-",
        mode.value,
        len(hits),
        [sample[:160] for sample in hits[:max_samples]],
    )


def sanitize_paths(
    text: str,
    root: Path | str | None,
    mode: SanitizeMode | str = SanitizeMode.RELATIVE,
    *,
    layer: str = "",
    max_samples: int = 3,
) -> str:
    """清洗一段文本里的绝对路径（纯函数，不改动入参）。

    Args:
        text: 待清洗文本（工具输出、助手正文、历史消息内容等）。
        root: 本次运行的工作区根；``None`` 时只能做检测，不做相对化。
        mode: ``relative`` / ``redact`` / ``audit``，见模块文档。
        layer: 调用层标识，仅用于审计日志（``tool_result`` / ``history.assistant`` / ``stream.token``）。
        max_samples: 审计日志里保留的样本条数。

    Returns:
        清洗后的文本；``audit`` 模式或无命中时与入参内容相同。
    """
    if not text:
        return text
    resolved_mode = SanitizeMode.parse(mode)
    hits: list[str] = []
    edits: list[tuple[int, int, str]] = []

    for match in _ABS_PATTERN.finditer(text):
        raw = match.group(0)
        relative = _relativize(raw, root)
        if relative is not None:
            hits.append(raw)
            # 匹配在分隔符处被中文段截断时（``D:\ws\新项目\a.txt``），``.`` 会和剩下的
            # 中文段粘成 ``.新项目``；此时直接丢掉根前缀，得到 ``新项目\a.txt``
            replacement = "" if relative == "." and raw.endswith(("/", "\\")) else relative
            if replacement != raw:
                edits.append((match.start(), match.end(), replacement))
        elif resolved_mode is SanitizeMode.REDACT:
            hits.append(raw)
            edits.append((match.start(), match.end(), REDACTED_PLACEHOLDER))
        elif resolved_mode is SanitizeMode.AUDIT:
            hits.append(raw)

    _audit(layer, resolved_mode, hits, max_samples)
    if resolved_mode is SanitizeMode.AUDIT or not edits:
        return text

    cleaned = text
    # 从后往前替换，避免前面的长度变化影响后面的偏移
    for start, end, replacement in reversed(edits):
        cleaned = cleaned[:start] + replacement + cleaned[end:]
    return cleaned


def sanitize_content(
    content: Any,
    root: Path | str | None,
    mode: SanitizeMode | str = SanitizeMode.RELATIVE,
    *,
    layer: str = "",
) -> Any:
    """清洗 LangChain 消息内容：纯字符串，或内容块列表（只处理 ``text`` 块）。"""
    if isinstance(content, str):
        return sanitize_paths(content, root, mode, layer=layer)
    if isinstance(content, list):
        cleaned: list[Any] = []
        for block in content:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                cleaned.append({**block, "text": sanitize_paths(block["text"], root, mode, layer=layer)})
            else:
                cleaned.append(block)
        return cleaned
    return content


def sanitize_args(
    value: Any,
    root: Path | str | None,
    mode: SanitizeMode | str = SanitizeMode.RELATIVE,
    *,
    layer: str = "",
) -> Any:
    """递归清洗工具参数里的字符串（``dict`` / ``list`` / ``str``）。"""
    if isinstance(value, str):
        return sanitize_paths(value, root, mode, layer=layer)
    if isinstance(value, dict):
        return {key: sanitize_args(item, root, mode, layer=layer) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize_args(item, root, mode, layer=layer) for item in value]
    return value


class StreamPathSanitizer:
    """流式文本的增量清洗器：扣住「尚未结束」的绝对路径，其余立即放行。

    流式 delta 会把一条路径切成多段（``D:`` / ``\\agent\\data`` / ``\\workspaces\\u7``），
    逐段清洗会漏，且已下发的字符无法回收。因此按事件累积：只有当缓冲区尾部存在
    **可能还没写完**的绝对路径时，才从该路径起点扣住；一旦出现终止符（空白/标点）或
    路径补全，立即清洗并放行。

    代价：路径本身会在缓冲里等待（通常一两个 token），正文与普通文字不受影响。
    缓冲超过 ``hold_limit`` 仍未结束则强制放行，避免长文本被永久扣住。
    """

    def __init__(
        self,
        root: Path | str | None,
        mode: SanitizeMode | str = SanitizeMode.RELATIVE,
        *,
        layer: str = "",
        hold_limit: int = 512,
    ) -> None:
        self._root = root
        self._mode = SanitizeMode.parse(mode)
        self._layer = layer
        self._hold_limit = hold_limit
        self._pending = ""

    def feed(self, chunk: str) -> str:
        """喂入一段增量，返回此刻可以安全下发的文本（可能为空）。"""
        if not chunk:
            return ""
        buffer = self._pending + chunk
        cut = self._safe_cut(buffer)
        if cut <= 0:
            if len(buffer) >= self._hold_limit:
                # 迟迟不结束：放弃继续等待，避免长文本被卡住
                self._pending = ""
                return sanitize_paths(buffer, self._root, self._mode, layer=self._layer)
            self._pending = buffer
            return ""
        head, self._pending = buffer[:cut], buffer[cut:]
        return sanitize_paths(head, self._root, self._mode, layer=self._layer)

    def flush(self) -> str:
        """结束流：把扣住的尾巴清洗后交出。"""
        tail, self._pending = self._pending, ""
        return sanitize_paths(tail, self._root, self._mode, layer=self._layer)

    def _safe_cut(self, buffer: str) -> int:
        """可安全下发的前缀长度；``0`` 表示整段都得继续扣住。"""
        for match in _ABS_PATTERN.finditer(buffer):
            if match.end() == len(buffer):
                # 匹配一直到结尾：路径可能还没写完（还差分隔符或后续段）
                return match.start()
        # 盘符已经到达但分隔符还没到（``D:``）：扣住这两字符，否则后续段无法识别
        partial = _INCOMPLETE_DRIVE.search(buffer)
        if partial is not None:
            return partial.start()
        return len(buffer)
