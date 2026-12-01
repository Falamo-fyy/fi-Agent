"""共享测试夹具：让测试不依赖真实厂商密钥与本地 .env。"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from fiagent.config import Settings
from fiagent.skills.registry import reset_package_skills


@pytest.fixture(autouse=True)
def _dummy_openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """用假密钥满足模型客户端的初始化校验（测试不发起真实请求）。"""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")


@pytest.fixture(autouse=True)
def _isolate_skills(monkeypatch: pytest.MonkeyPatch, tmp_path) -> Iterator[None]:
    """目录式 Skill 注册表是进程级状态。

    每个测试用独立的包根目录，否则仓库里的 ``skills/`` 会被 ``create_app``
    的 bootstrap 或 CLI 装载读进全局注册表，使「恰好 N 条」这类断言随仓库
    内容变化。测试内显式传入 ``skill_packages_root`` 的优先级更高。
    """
    monkeypatch.setenv("SKILL_PACKAGES_ROOT", str(tmp_path / "skill-packages"))
    reset_package_skills()
    yield
    reset_package_skills()


@pytest.fixture
def settings() -> Settings:
    """不读取本地 .env 的默认配置。"""
    return Settings(_env_file=None)
