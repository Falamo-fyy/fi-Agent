"""模型凭据的对称加密（AES-256-GCM）。

边界说明：

* 只加密**需要还原**的凭据（当前只有自定义模型的 ``api_key``）。目录权限
  （``0700``）与磁盘加密解决的是"整机被拿走"，本模块解决的是"备份/拷贝
  数据目录时密钥跟着明文跑"。
* 密文自带格式版本前缀 ``v1:``，为将来换算法/换密钥留出识别位；解密时按
  前缀分派，未带前缀的值只可能是历史明文，由调用方决定是否迁移。
* 密钥来源优先级：
  1. ``AGENT_SECRET_KEY``（推荐，独立于签名密钥）；
  2. 由 ``AGENT_SHARED_SECRET`` 经 HKDF-SHA256 派生——零配置，但与签名
     共用主密钥，轮换签名密钥会同时改变密文密钥；
  3. 都没有时在配置目录生成 ``.models.key``（``0600``），仅用于开发/测试。

取不到密钥时**不静默降级为明文**：宁可在写入时失败，也不把密钥写成明文。
"""

from __future__ import annotations

import base64
import os
import secrets
from pathlib import Path
from typing import TYPE_CHECKING

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

if TYPE_CHECKING:
    from fiagent.config import Settings

#: 密文版本前缀；修改算法时必须换前缀，保证旧数据仍可解密。
CIPHERTEXT_PREFIX = "v1:"

#: 每条密文随机生成的 nonce 长度（AES-GCM 标准值）。
NONCE_BYTES = 12

#: AES-256 密钥长度。
KEY_BYTES = 32

#: 派生密钥时使用的上下文串；与签名密钥隔离，避免同一主密钥另作他用。
_HKDF_INFO = b"fiagent:model-profile:v1"
_HKDF_SALT = b"fiagent"

#: 没有显式密钥时，落在模型配置目录下的密钥文件名。
KEY_FILE_NAME = ".models.key"


class CredentialKeyError(RuntimeError):
    """无法取得可用的加密密钥。"""


def derive_key(secret: str) -> bytes:
    """把任意长度的主密钥派生成 32 字节 AES 密钥（HKDF-SHA256）。"""
    if not secret:
        raise CredentialKeyError("主密钥为空，无法派生加密密钥")
    return HKDF(
        algorithm=hashes.SHA256(),
        length=KEY_BYTES,
        salt=_HKDF_SALT,
        info=_HKDF_INFO,
    ).derive(secret.encode("utf-8"))


def load_or_create_key(path: Path) -> bytes:
    """读取本地密钥文件；不存在时生成并收紧权限。

    文件内容为 base64 编码的 32 字节随机密钥。写入走临时文件 + ``replace``，
    避免两个进程同时首次启动时读到半截内容。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            raw = base64.b64decode(path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError) as exc:
            raise CredentialKeyError(f"模型密钥文件不可读：{path}") from exc
        if len(raw) != KEY_BYTES:
            raise CredentialKeyError(f"模型密钥文件长度不合法：{path}")
        return raw

    key = secrets.token_bytes(KEY_BYTES)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(base64.b64encode(key).decode("ascii"), encoding="utf-8")
    if os.name == "posix":
        try:
            tmp.chmod(0o600)
        except OSError:
            # 挂载点可能忽略权限位；至少保证文件不在共享目录下。
            pass
    tmp.replace(path)
    return key


def key_from_settings(settings: "Settings", *, fallback_dir: Path) -> bytes:
    """按优先级为模型配置选一把密钥。

    ``fallback_dir`` 是本地密钥文件的落点（通常为 ``web_model_profiles_dir``）。
    """
    explicit = settings.agent_secret_key
    if explicit is not None and explicit.get_secret_value():
        return derive_key(explicit.get_secret_value())
    return load_or_create_key(fallback_dir / KEY_FILE_NAME)


def is_encrypted(value: str) -> bool:
    """是否为本模块产出的密文。"""
    return bool(value) and value.startswith(CIPHERTEXT_PREFIX)


def encrypt(key: bytes, plaintext: str) -> str:
    """加密一段文本；空串原样返回空串（表示"未配置"）。"""
    if not plaintext:
        return ""
    nonce = secrets.token_bytes(NONCE_BYTES)
    sealed = AESGCM(key).encrypt(nonce, plaintext.encode("utf-8"), None)
    return CIPHERTEXT_PREFIX + base64.b64encode(nonce + sealed).decode("ascii")


def decrypt(key: bytes, token: str) -> str:
    """解密本模块产出的密文；格式不符或认证失败直接抛错。

    历史明文不在这里兜底——调用方需要区分"明文"与"密文损坏"，前者可以迁移，
    后者应保留原值并告警，不能当成空密钥静默处理。
    """
    if not token:
        return ""
    if not is_encrypted(token):
        raise ValueError("不是本模块的密文格式")
    raw = base64.b64decode(token[len(CIPHERTEXT_PREFIX) :], validate=True)
    if len(raw) <= NONCE_BYTES:
        raise ValueError("密文长度不合法")
    nonce, sealed = raw[:NONCE_BYTES], raw[NONCE_BYTES:]
    return AESGCM(key).decrypt(nonce, sealed, None).decode("utf-8")
