"""Trace 写入前的脱敏与截断。

所有持久化内容都必须先经过本模块：

* 请求头黑名单（大小写不敏感）；
* JSON key 黑名单（``api_key`` / ``token`` / ``secret`` / ``password`` 等）；
* 文本值黑名单（Bearer token、``sk-`` 密钥）；
* 单 part 字节上限，超限保留 ``original_bytes`` 与 ``sha256``，绝不静默截断。

本模块不依赖 Web 框架，可独立单测。
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

#: 永不落库的请求/响应头。
SENSITIVE_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "x-api-key",
        "api-key",
        "x-auth-token",
        "cookie",
        "set-cookie",
        "anthropic-api-key",
        "openai-api-key",
    }
)

#: key 名命中即整体替换。
SENSITIVE_KEY_PATTERN = re.compile(
    r"(?i)(?:^|[_-])(api[_-]?key|authorization|auth|cookie|token|secret|password|passwd)(?:$|[_-])"
)
#: 非 JSON 文本里的 Bearer / sk- 密钥。
BEARER_PATTERN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")
SK_PATTERN = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}")
#: 常见的 ``key=value`` / ``key: value`` 形态。
KV_SECRET_PATTERN = re.compile(
    r"(?i)\b(api[_-]?key|token|secret|password|passwd)\b(\s*[:=]\s*)([^\s,;\"'}]+)"
)

REDACTED = "[REDACTED]"


def _is_sensitive_key(key: str) -> bool:
    """key 是否命中敏感规则。"""
    normalized = key.strip().lower()
    if normalized in SENSITIVE_HEADERS:
        return True
    return bool(SENSITIVE_KEY_PATTERN.search(normalized))


def redact_headers(headers: Any) -> dict[str, str]:
    """返回脱敏后的 header 字典；值统一转成字符串。"""
    result: dict[str, str] = {}
    items = headers.items() if hasattr(headers, "items") else headers
    for key, value in items:
        name = str(key)
        if name.lower() in SENSITIVE_HEADERS:
            continue
        result[name] = redact_text(str(value))
    return result


def redact_text(text: str) -> str:
    """脱敏自由文本中的密钥模式。"""
    if not text:
        return text
    redacted = BEARER_PATTERN.sub(f"Bearer {REDACTED}", text)
    redacted = SK_PATTERN.sub(f"sk-{REDACTED}", redacted)
    return KV_SECRET_PATTERN.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", redacted)


def redact_value(value: Any) -> Any:
    """递归脱敏 JSON 兼容结构。"""
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, item in value.items():
            name = str(key)
            result[name] = REDACTED if _is_sensitive_key(name) else redact_value(item)
        return result
    if isinstance(value, (list, tuple)):
        return [redact_value(item) for item in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


def dumps_redacted(value: Any, *, indent: int | None = None) -> str:
    """先脱敏再 JSON 序列化；非 JSON 对象回退为 ``repr`` 后脱敏。"""
    try:
        safe = redact_value(value)
        return json.dumps(safe, ensure_ascii=False, indent=indent, default=str)
    except Exception:
        return redact_text(repr(value))


def redact_body_text(body: bytes, *, content_type: str = "") -> str:
    """把 HTTP body 解码、脱敏；JSON 结构按 key 处理，其余走文本规则。"""
    text = body.decode("utf-8", errors="replace")
    stripped = text.lstrip()
    if "json" in content_type.lower() or stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(text)
        except Exception:
            return redact_text(text)
        return dumps_redacted(parsed)
    return redact_text(text)


def truncate_part(content: str, max_bytes: int) -> dict[str, Any]:
    """按 UTF-8 字节数截断，返回落库所需的完整元数据。

    截断点不会切坏多字节字符：从字节上限向前回退到合法的 UTF-8 边界。
    """
    raw = content.encode("utf-8")
    original_bytes = len(raw)
    digest = hashlib.sha256(raw).hexdigest()
    truncated = original_bytes > max_bytes
    if truncated:
        cut = max(max_bytes, 0)
        while cut > 0:
            try:
                content = raw[:cut].decode("utf-8")
                break
            except UnicodeDecodeError:
                cut -= 1
        else:
            content = ""
    return {
        "content": content,
        "original_bytes": original_bytes,
        "truncated": truncated,
        "sha256": digest,
    }
