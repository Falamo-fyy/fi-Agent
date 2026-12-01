"""自定义模型配置：按用户标识（principal）隔离的本地文件存储。

设计目标是让模型凭据**不落到浏览器**，同时不把所有用户的配置混在一份全局文件里：

```
.fiagent/model-profiles/<principal>/models.json
```

``principal`` 是隔离键，由 Web 层从请求中解析。当前版本没有认证体系，由请求头
``X-Flashagent-User`` 提供、缺省 ``default``；**这不是安全边界**（请求头可伪造），
接入认证后应由服务端从登录态注入 principal，存储层与路由层无需改动。

边界说明：

* API Key 以 AES-256-GCM 密文保存在服务端文件里（密钥见 :mod:`server.crypto`），
  目录同时受文件系统权限保护；响应中永不回显密钥，只返回 ``has_api_key``。
* 本模块只负责配置的持久化与校验；Agent 装配在 :mod:`server.models`。
* 全部函数不依赖 FastAPI，可直接单测。
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from server import crypto

log = logging.getLogger(__name__)

CUSTOM_ID_PREFIX = "custom:"
PRINCIPAL_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MODEL_NAME_PATTERN = re.compile(r"^[^\s:]{1,128}$")
MAX_PROFILES = 20
MAX_API_KEY_CHARS = 4096
MAX_BASE_URL_CHARS = 512
MIN_CONTEXT_LENGTH = 1
MAX_CONTEXT_LENGTH = 10_000_000
MIN_MAX_TOKENS = 1
MAX_MAX_TOKENS = 1_000_000

#: 支持的两种 API 格式。值会作为 ``provider:model_name`` 的前缀传给 init_chat_model。
PROVIDERS: dict[str, str] = {
    "openai": "OpenAI 格式（/chat/completions）",
    "anthropic": "Claude / Anthropic 格式（/v1/messages）",
}


class InvalidProfileError(ValueError):
    """配置字段不合法。"""


class InvalidPrincipalError(ValueError):
    """用户标识不合法（防止路径穿越与不受控的目录数量）。"""


@dataclass(frozen=True)
class ModelProfile:
    """一条自定义模型配置。

    Attributes:
        id: 服务端生成的唯一 id，形如 ``custom:1a2b3c4d5e6f``，也是 ``/api/chat``
            的 ``model`` 字段值。
        label: 下拉框展示名。
        provider: ``openai`` 或 ``anthropic``。
        model_name: 传给模型服务的模型名（可含中转站的渠道前缀 ``/``）。
        context_length: 模型上下文窗口（tokens）；``None`` 表示不指定、由厂商默认，
            非空时作为 LangChain ``profile.max_input_tokens`` 传给模型。
        max_tokens: 单次回复的最大输出长度（tokens）；``None`` 表示不指定，回退
            全局 ``MODEL_MAX_TOKENS``（也未配置时用厂商默认）。扩展思考的
            thinking 计入这个预算，值太小时模型会思考未完就被截断。
        base_url: 端点前缀；空串表示使用 SDK 官方地址，不继承全局 ``MODEL_BASE_URL``。
        api_key: 密钥；空串表示不传，由 SDK 从环境变量读取。
        api_key_enc: 落盘用的密文原值。非空时直接写回、不重新加密——这样解密
            失败（例如密钥轮换后）的条目在后续无关写入中被原样保留，不会被
            空串覆盖而永久丢失。正常读写的条目也复用它，避免每次写入都换 nonce。
    """

    id: str
    label: str
    provider: str
    model_name: str
    context_length: int | None = None
    max_tokens: int | None = None
    base_url: str = ""
    api_key: str = ""
    api_key_enc: str = field(default="", repr=False)

    @property
    def target(self) -> str:
        """``init_chat_model`` 需要的 ``provider:model_name``。"""
        return f"{self.provider}:{self.model_name}"

    def public(self) -> dict[str, Any]:
        """返回给浏览器的脱敏形态（绝不包含 api_key）。"""
        return {
            "id": self.id,
            "label": self.label,
            "provider": self.provider,
            "model_name": self.model_name,
            "context_length": self.context_length,
            "max_tokens": self.max_tokens,
            "base_url": self.base_url,
            "has_api_key": bool(self.api_key),
        }


# --------------------------------------------------------------------------- 校验
def validate_principal(principal: str) -> str:
    """校验并归一化用户标识。"""
    value = (principal or "default").strip()
    if not PRINCIPAL_PATTERN.fullmatch(value):
        raise InvalidPrincipalError(
            "用户标识只能包含字母、数字、下划线和连字符，长度 1-64"
        )
    return value


def normalize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """校验并规范化提交的表单字段（不含 id / 不含"保留原密钥"逻辑）。

    ``api_key`` 允许为空：新增时表示由 SDK 读环境变量，更新时表示保留原值。
    ``context_length`` 允许为空（``None`` / 空串）：表示不指定上下文窗口。
    """
    label = str(payload.get("label") or "").strip()
    if not 1 <= len(label) <= 64:
        raise InvalidProfileError("显示名不能为空，且不超过 64 字符")

    provider = str(payload.get("provider") or "").strip().lower()
    if provider not in PROVIDERS:
        raise InvalidProfileError(f"API 格式只支持：{' / '.join(PROVIDERS)}")

    model_name = str(payload.get("model_name") or "").strip()
    if not MODEL_NAME_PATTERN.fullmatch(model_name):
        raise InvalidProfileError("模型名不能含空白或冒号，长度 1-128")

    context_length = _normalize_context_length(payload.get("context_length"))
    max_tokens = _normalize_max_tokens(payload.get("max_tokens"))

    base_url = str(payload.get("base_url") or "").strip()
    if len(base_url) > MAX_BASE_URL_CHARS or re.search(r"\s", base_url):
        raise InvalidProfileError("baseURL 过长或含空白字符")
    if base_url:
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise InvalidProfileError("baseURL 必须以 http:// 或 https:// 开头并包含主机名")

    api_key = str(payload.get("api_key") or "").strip()
    if len(api_key) > MAX_API_KEY_CHARS or re.search(r"[\r\n]", api_key):
        raise InvalidProfileError("API Key 过长或含换行符")

    return {
        "label": label,
        "provider": provider,
        "model_name": model_name,
        "context_length": context_length,
        "max_tokens": max_tokens,
        "base_url": base_url,
        "api_key": api_key,
    }


def _normalize_context_length(value: Any) -> int | None:
    """把上下文长度收敛成正整数或 ``None``。

    ``None`` / 空串 / ``0`` 都表示"不指定"（兼容旧前端与旧配置文件）；
    其余非整数或越界值直接报错，避免把 token 上限写成 0 或负数后在
    模型装配阶段才炸。
    """
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise InvalidProfileError("上下文长度必须是正整数（tokens）")
    if isinstance(value, float) and not value.is_integer():
        raise InvalidProfileError("上下文长度必须是正整数（tokens）")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise InvalidProfileError("上下文长度必须是正整数（tokens）") from exc
    if number == 0:
        return None
    if not MIN_CONTEXT_LENGTH <= number <= MAX_CONTEXT_LENGTH:
        raise InvalidProfileError(
            f"上下文长度必须在 {MIN_CONTEXT_LENGTH}-{MAX_CONTEXT_LENGTH} 之间"
        )
    return number


def _normalize_max_tokens(value: Any) -> int | None:
    """把最大输出长度收敛成正整数或 ``None``。

    口径与 :func:`_normalize_context_length` 一致：``None`` / 空串 / ``0`` 都
    表示"不指定"（回退全局 ``MODEL_MAX_TOKENS``，也未配置时用厂商默认）。
    """
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise InvalidProfileError("最大输出长度必须是正整数（tokens）")
    if isinstance(value, float) and not value.is_integer():
        raise InvalidProfileError("最大输出长度必须是正整数（tokens）")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise InvalidProfileError("最大输出长度必须是正整数（tokens）") from exc
    if number == 0:
        return None
    if not MIN_MAX_TOKENS <= number <= MAX_MAX_TOKENS:
        raise InvalidProfileError(
            f"最大输出长度必须在 {MIN_MAX_TOKENS}-{MAX_MAX_TOKENS} 之间"
        )
    return number


def new_profile_id() -> str:
    """生成自定义模型 id（不接受客户端指定，避免覆盖或路径穿越）。"""
    return CUSTOM_ID_PREFIX + uuid.uuid4().hex[:12]


# --------------------------------------------------------------------------- 存储
class ModelProfileStore:
    """按 principal 分目录读写自定义模型清单（纯文件逻辑）。

    ``api_key`` 以 AES-256-GCM 密文落盘（见 :mod:`server.crypto`）。读取时
    自动兼容历史明文：发现 ``api_key`` 字段就立即用当前密钥重写为 ``api_key_enc``，
    因此升级后第一次访问即完成迁移，不需要单独的迁移脚本。
    """

    def __init__(self, root: Path, *, key: bytes | None = None) -> None:
        self._root = root
        # 未显式注入密钥时落到配置目录下的本地密钥文件（开发/测试路径）。
        # 生产由 create_app 用 AGENT_SECRET_KEY / AGENT_SHARED_SECRET 派生后传入。
        self._key = key or crypto.load_or_create_key(root / crypto.KEY_FILE_NAME)

    @property
    def root(self) -> Path:
        return self._root

    def _path(self, principal: str) -> Path:
        return self._root / validate_principal(principal) / "models.json"

    def _read(self, path: Path) -> list[ModelProfile]:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        records = raw.get("profiles", []) if isinstance(raw, dict) else raw
        if not isinstance(records, list):
            return []

        result: list[ModelProfile] = []
        needs_rewrite = False
        for item in records:
            if not isinstance(item, dict):
                continue
            try:
                encrypted = str(item.get("api_key_enc") or "")
                api_key = ""
                if encrypted:
                    try:
                        api_key = crypto.decrypt(self._key, encrypted)
                    except Exception as exc:  # noqa: BLE001 - 单条坏密文不影响列表
                        # 不把损坏密文当成空密钥静默吞掉：保留配置、记录告警，
                        # 由用户重新填写密钥即可恢复。密文本身经 api_key_enc
                        # 原样保留，避免后续无关写入把它覆盖成空串。
                        log.warning(
                            "自定义模型密钥解密失败 %s（%s）：%s",
                            item.get("id"),
                            type(exc).__name__,
                            exc,
                        )
                else:
                    # 历史明文：先读出来，循环结束后统一重写为密文。
                    api_key = str(item.get("api_key") or "")
                    needs_rewrite = needs_rewrite or bool(api_key)
                try:
                    context_length = _normalize_context_length(item.get("context_length"))
                except InvalidProfileError:
                    # 历史/手工编辑的非法值不应让整条配置不可用：按"未指定"处理。
                    context_length = None
                try:
                    max_tokens = _normalize_max_tokens(item.get("max_tokens"))
                except InvalidProfileError:
                    max_tokens = None
                result.append(
                    ModelProfile(
                        id=str(item["id"]),
                        label=str(item["label"]),
                        provider=str(item["provider"]),
                        model_name=str(item["model_name"]),
                        context_length=context_length,
                        max_tokens=max_tokens,
                        base_url=str(item.get("base_url") or ""),
                        api_key=api_key,
                        api_key_enc=encrypted,
                    )
                )
            except (KeyError, TypeError, ValueError):
                # 单条损坏不影响其它配置
                continue
        if needs_rewrite:
            self._write(path, result)
        return result

    def _write(self, path: Path, profiles: list[ModelProfile]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "version": 2,
                    "profiles": [
                        {
                            "id": profile.id,
                            "label": profile.label,
                            "provider": profile.provider,
                            "model_name": profile.model_name,
                            "context_length": profile.context_length,
                            "max_tokens": profile.max_tokens,
                            "base_url": profile.base_url,
                            "api_key_enc": profile.api_key_enc
                            or crypto.encrypt(self._key, profile.api_key),
                        }
                        for profile in profiles
                    ],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        tmp.replace(path)

    # ------------------------------------------------------------------ 查询
    def list(self, principal: str) -> list[ModelProfile]:
        return self._read(self._path(principal))

    def get(self, principal: str, profile_id: str) -> ModelProfile | None:
        return next(
            (profile for profile in self.list(principal) if profile.id == profile_id),
            None,
        )

    def describe(self, principal: str) -> list[dict[str, Any]]:
        """供 ``GET /api/models`` 合并的脱敏清单。"""
        return [profile.public() for profile in self.list(principal)]

    # ------------------------------------------------------------------ 写入
    def create(self, principal: str, payload: dict[str, Any]) -> ModelProfile:
        fields = normalize_payload(payload)
        path = self._path(principal)
        profiles = self._read(path)
        if len(profiles) >= MAX_PROFILES:
            raise InvalidProfileError(f"每个用户最多保存 {MAX_PROFILES} 个自定义模型")
        profile = ModelProfile(id=new_profile_id(), **fields)
        profiles.append(profile)
        self._write(path, profiles)
        return profile

    def update(self, principal: str, profile_id: str, payload: dict[str, Any]) -> ModelProfile | None:
        """更新条目；``api_key`` 留空表示保留已保存的密钥。

        留空时不重新加密，而是沿用原密文：解密失败的条目（密钥已轮换）因此
        在改名等操作中保持原值，用户补填新密钥时才替换。
        """
        fields = normalize_payload(payload)
        path = self._path(principal)
        profiles = self._read(path)
        for index, existing in enumerate(profiles):
            if existing.id != profile_id:
                continue
            encrypted = ""
            if not fields["api_key"]:
                fields["api_key"] = existing.api_key
                encrypted = existing.api_key_enc
            updated = ModelProfile(id=profile_id, api_key_enc=encrypted, **fields)
            profiles[index] = updated
            self._write(path, profiles)
            return updated
        return None

    def delete(self, principal: str, profile_id: str) -> bool:
        path = self._path(principal)
        profiles = self._read(path)
        kept = [profile for profile in profiles if profile.id != profile_id]
        if len(kept) == len(profiles):
            return False
        self._write(path, kept)
        return True
