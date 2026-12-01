"""模型凭据加密（server.crypto）单测：不依赖网络与真实密钥。"""

from __future__ import annotations

from pathlib import Path

import pytest

from server import crypto


def test_encrypt_roundtrip_and_random_nonce() -> None:
    key = crypto.derive_key("master-secret")
    first = crypto.encrypt(key, "sk-secret")
    second = crypto.encrypt(key, "sk-secret")

    assert first != second
    assert first.startswith(crypto.CIPHERTEXT_PREFIX)
    assert crypto.decrypt(key, first) == "sk-secret"


def test_empty_value_stays_empty() -> None:
    key = crypto.derive_key("master-secret")
    assert crypto.encrypt(key, "") == ""
    assert crypto.decrypt(key, "") == ""


def test_tampered_ciphertext_is_rejected() -> None:
    key = crypto.derive_key("master-secret")
    token = crypto.encrypt(key, "sk-secret")
    # 改最后一个字符后 GCM 认证失败
    broken = token[:-1] + ("A" if token[-1] != "A" else "B")
    with pytest.raises(Exception):
        crypto.decrypt(key, broken)


def test_plaintext_is_not_accepted_as_ciphertext() -> None:
    key = crypto.derive_key("master-secret")
    with pytest.raises(ValueError):
        crypto.decrypt(key, "sk-legacy-plain")


def test_key_file_is_created_and_reused(tmp_path: Path) -> None:
    path = tmp_path / ".models.key"
    first = crypto.load_or_create_key(path)
    assert len(first) == crypto.KEY_BYTES
    assert crypto.load_or_create_key(path) == first
