"""模型选择：可选模型清单 + 按模型缓存 Agent 实例。

模型选择是**请求级**变量，不下沉到 ``fiagent/``：

* 内置清单来自配置——``Settings.model`` 为默认项且永远排第一，
  其后是 ``Settings.model_options``（去重、保序）；
* 自定义清单来自 :class:`server.model_profiles.ModelProfileStore`，按用户标识
  （principal）隔离。每条自定义模型带独立的 provider / 模型名 / base_url / API Key，
  构造模型时用 :class:`fiagent.config.ModelCredentials` 覆盖全局配置；
* 每个模型对应一个 ``build_agent`` 实例，**共享同一个 checkpointer**。
  缓存键是 ``(principal, model_id)``，避免不同用户的同名自定义模型互相串用；
  节点缓存后端同键隔离一份实例，``key_func`` 取不到用户维度，共用后端会跨用户串结果；
* 某个 thread 使用的模型与 principal 一起记在内存里，并持久化到
  ``sessions.db`` 的 ``session_model`` 表，审批恢复与历史读取据此保持同一个
  模型实例（前端切换下拉框不会让挂起的中断换到另一个模型上继续跑）。

进程重启后内存映射清空，``_owned`` 会按 thread 从注册表惰性读回并回填缓存；
未注入 ``sessions_path_for`` 时（CLI / 纯逻辑单测）退化为纯内存映射。
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from fiagent.orchestration.factory import build_agent, build_model
from fiagent.session.cache import build_cache
from fiagent.config import ModelCredentials, Settings
from server import sessions
from server.model_profiles import CUSTOM_ID_PREFIX, ModelProfileStore

log = logging.getLogger(__name__)

__all__ = [
    "ModelNotConfiguredError",
    "ModelRegistry",
    "UnknownModelError",
    "ThreadOwnershipError",
    "label_of",
    "normalize_ids",
]


class ModelNotConfiguredError(RuntimeError):
    """内置模型没有任何可用凭据（生产环境常见：用户尚未配置自定义模型）。"""

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        super().__init__(
            f"模型 {model_id} 未配置可用凭据。"
            "请打开「设置模型」为自定义模型填写 API Key，"
            "或选择已配置凭据的模型；保存后再发送。"
        )


class UnknownModelError(LookupError):
    """请求的模型不在可选清单内。"""

    def __init__(self, name: str, allowed: Iterable[str]) -> None:
        self.name = name
        self.allowed = list(allowed)
        super().__init__(f"不支持的模型：{name}（可选：{', '.join(self.allowed)}）")


class ThreadOwnershipError(LookupError):
    """会话不属于当前 principal。

    路由层必须把它映射成 **404** 而不是 403：403 等于确认"该会话存在"，
    会给越权探测提供有效信号。
    """

    def __init__(self, thread_id: str) -> None:
        self.thread_id = thread_id
        super().__init__(f"会话不属于当前用户：{thread_id}")


def label_of(model_id: str) -> str:
    """展示名：``provider:model`` 只保留 model 部分。

    同一份配置里 provider 基本固定，模型名本身已经能区分。
    """
    _provider, sep, name = model_id.partition(":")
    return name if sep and name else model_id


def normalize_ids(values: Iterable[str]) -> list[str]:
    """去空白、去重并保持声明顺序（首个元素即默认模型）。"""
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        item = value.strip()
        if item and item not in seen:
            seen.add(item)
            result.append(item)
    return result


class ModelRegistry:
    """内置 + 自定义模型清单、``thread_id`` → 模型记忆、Agent 实例缓存。

    Args:
        settings: 配置对象（决定内置清单与模型参数）。
        checkpointer: 所有模型实例共享的检查点；``None`` 表示不做会话恢复。
            多用户部署改用 ``checkpointer_for``，不要同时传两个。
        builder: 模型 id → Agent 实例的构造函数覆盖（测试注入假模型用）；
            缺省走 ``build_model`` + ``build_agent``。
        profiles: 自定义模型存储；``None`` 表示不启用自定义模型（CLI / 旧测试）。
        checkpointer_for: principal → checkpointer。多用户部署下每个用户一份
            独立持久化（独立 SQLite 文件），因此不能再共享单个实例。
        sessions_path_for: principal → 会话注册表路径。注入后 thread → 模型的
            映射会持久化到 ``sessions.db``；``None`` 表示只保留内存映射。
    """

    def __init__(
        self,
        settings: Settings,
        checkpointer: Any | None = None,
        *,
        builder: Callable[[str], Any] | None = None,
        profiles: ModelProfileStore | None = None,
        checkpointer_for: Callable[[str], Any] | None = None,
        sessions_path_for: Callable[[str], Path] | None = None,
    ) -> None:
        self._settings = settings
        self._checkpointer = checkpointer
        self._checkpointer_for = checkpointer_for
        self._builder = builder
        self._profiles = profiles
        self._sessions_path_for = sessions_path_for
        self._agents: dict[tuple[str, str], Any] = {}
        #: (principal, model_id) → (模型实例, 真实模型标识)。上下文压缩需要读模型的
        #: ``profile.max_input_tokens`` 判断窗口；与 Agent 同键缓存，避免每次
        #: 请求都重新构造客户端。
        self._models: dict[tuple[str, str], tuple[Any, str]] = {}
        # 与 _agents 同键：缓存后端按用户 + 模型隔离，驱逐实例时一并 clear。
        self._caches: dict[tuple[str, str], Any] = {}
        self._thread_models: dict[str, tuple[str, str]] = {}
        self._ids = normalize_ids([settings.model, *settings.model_options])
        self.default = self._ids[0]

    def _checkpointer_of(self, principal: str) -> Any:
        """取该 principal 的 checkpointer（未配置工厂时回落到共享实例）。"""
        if self._checkpointer_for is not None:
            return self._checkpointer_for(principal)
        return self._checkpointer

    # ------------------------------------------------------------------ 清单
    def _custom_profiles(self, principal: str) -> list[Any]:
        return self._profiles.list(principal) if self._profiles is not None else []

    def _custom_ids(self, principal: str) -> list[str]:
        return [profile.id for profile in self._custom_profiles(principal)]

    def available(self, principal: str = "default") -> list[dict[str, Any]]:
        """前端下拉框的数据源（顺序即展示顺序，首项为默认）。

        **只返回当前 principal 的自定义模型**：内置模型（``MODEL`` / ``MODEL_OPTIONS``）
        是运维侧的兜底配置，用户配了自己的模型后再混进同一个下拉框，就会出现
        "同一能力两条入口"——同名模型尤其分不清哪条用的是谁的密钥。

        例外：一条自定义模型都没有时退回配置里的默认模型，否则下拉框为空、
        ``default`` 指向清单之外，前端连"当前用的是哪个模型"都展示不出来。

        自定义条目带 ``custom=True`` 与脱敏后的配置字段，供「设置模型」表单回填；
        ``api_key`` 永不出现在返回值里。
        """
        items: list[dict[str, Any]] = [
            {**profile.public(), "custom": True}
            for profile in self._custom_profiles(principal)
        ]
        if items:
            return items
        return [{"id": self.default, "label": label_of(self.default), "custom": False}]

    def default_for(self, principal: str = "default") -> str:
        """清单里的默认项：有自定义模型取第一条，否则回落到配置里的默认模型。"""
        profiles = self._custom_profiles(principal)
        return profiles[0].id if profiles else self.default

    @property
    def ids(self) -> list[str]:
        return list(self._ids)

    # ------------------------------------------------------------------ 解析
    def resolve(self, name: str | None, principal: str = "default") -> str:
        """把请求里的模型名收敛成清单内的模型 id；留空取默认。

        自定义 id 必须属于当前 principal，否则按未知模型处理（跨用户不可见）。

        Raises:
            UnknownModelError: 模型不在清单内。
        """
        candidate = (name or "").strip()
        if not candidate:
            return self.default_for(principal)
        if candidate in self._ids:
            return candidate
        if self._is_custom(candidate, principal):
            return candidate
        raise UnknownModelError(candidate, [*self._ids, *self._custom_ids(principal)])

    def _is_custom(self, model_id: str, principal: str) -> bool:
        return (
            self._profiles is not None
            and model_id.startswith(CUSTOM_ID_PREFIX)
            and self._profiles.get(principal, model_id) is not None
        )

    # ------------------------------------------------------------------ 装配
    def agent_for(self, name: str | None, *, principal: str = "default") -> Any:
        """取某个模型对应的 Agent 实例（首次使用时装配并缓存）。

        Raises:
            UnknownModelError: 模型不在该 principal 的清单内。
            Exception: 装配失败（缺 SDK / key 缺失等）原样抛给调用方。
        """
        model_id = self.resolve(name, principal)
        key = (principal, model_id)
        cached = self._agents.get(key)
        if cached is None:
            cached = self._build(model_id, principal)
            self._agents[key] = cached
        return cached

    def _cache_of(self, key: tuple[str, str], principal: str, model_id: str) -> Any:
        """取该 ``(principal, model_id)`` 专属的缓存后端；同一实例随 Agent 复用。"""
        if key not in self._caches:
            self._caches[key] = build_cache(
                self._settings, principal=principal, model_id=model_id
            )
        return self._caches[key]

    def _build(self, model_id: str, principal: str) -> Any:
        if self._builder is not None:
            return self._builder(model_id)
        model, target_id = self._model_for(model_id, principal)
        return build_agent(
            self._settings,
            model=model,
            checkpointer=self._checkpointer_of(principal),
            cache=self._cache_of((principal, model_id), principal, model_id),
            model_id=target_id,
        )

    def _model_for(self, model_id: str, principal: str) -> tuple[Any, str]:
        """取（必要时构建）某个模型的实例与真实模型标识。

        与 :meth:`_build` 共用同一份缓存：Agent 装配时构造的实例就是压缩判定时
        读窗口用的实例，不会出现"两个客户端、两套 profile"。
        """
        key = (principal, model_id)
        cached = self._models.get(key)
        if cached is None:
            cached = self._create_model(model_id, principal)
            self._models[key] = cached
        return cached

    def _create_model(self, model_id: str, principal: str) -> tuple[Any, str]:
        """按模型 id 构造聊天模型（自定义模型用其凭据与上下文长度）。"""
        profile = (
            self._profiles.get(principal, model_id)
            if self._profiles is not None and model_id.startswith(CUSTOM_ID_PREFIX)
            else None
        )
        # 自定义模型用的是 profile.target，缓存键应反映真实模型标识。
        target_id = profile.target if profile is not None else model_id
        if profile is None:
            if not self._settings.has_model_credentials(model_id):
                raise ModelNotConfiguredError(model_id)
            return build_model(self._settings, model_id), target_id
        if not profile.api_key and not self._settings.has_model_credentials(profile.target):
            raise ModelNotConfiguredError(model_id)
        return (
            build_model(
                self._settings,
                profile.target,
                credentials=ModelCredentials(api_key=profile.api_key, base_url=profile.base_url),
                context_length=profile.context_length,
                max_tokens=profile.max_tokens,
            ),
            target_id,
        )

    def runtime_model(self, model_id: str, *, principal: str = "default") -> tuple[Any, str]:
        """取某个模型的实例与标识（供压缩判定读取上下文窗口）。

        ``builder`` 覆盖生效时（测试注入假模型）没有真实模型实例，返回 ``(None, id)``：
        压缩按"窗口未知"处理，不会触发自动压缩。
        """
        if self._builder is not None:
            return None, model_id
        return self._model_for(model_id, principal)

    def compaction_model_for(
        self,
        *,
        principal: str = "default",
        session_model: Any = None,
        session_model_id: str = "",
    ) -> tuple[Any, str] | None:
        """解析 ``COMPACTION_MODEL`` 指定的压缩专用模型。

        未配置、不在该用户清单内、缺凭据时返回 ``None``——调用方回退会话模型
        （压缩服务本身也会兜底），配置错误只记日志，不影响对话。
        """
        target = (self._settings.compaction_model or "").strip()
        if not target:
            return None
        try:
            model_id = self.resolve(target, principal)
        except UnknownModelError as exc:
            log.warning("COMPACTION_MODEL=%r 不在当前用户清单内，回退会话模型：%s", target, exc)
            return None
        try:
            return self._model_for(model_id, principal)
        except Exception as exc:  # noqa: BLE001 - 压缩模型不可用属于可选能力缺失
            log.warning("COMPACTION_MODEL=%r 不可用，回退会话模型：%s", target, exc)
            return None

    # -------------------------------------------------------------- 会话记忆
    # 前三个方法是注册表访问层：读写失败只降级为内存映射，不阻断对话。
    def _persisted(self, thread_id: str, principal: str) -> tuple[str, str] | None:
        """从会话注册表读回模型映射；读取失败时按"没有映射"处理。"""
        if self._sessions_path_for is None:
            return None
        try:
            record = sessions.get_session_model(self._sessions_path_for(principal), thread_id)
        except Exception as exc:  # noqa: BLE001 - 注册表损坏不应阻断历史读取
            log.warning("读取会话模型映射失败 thread=%s：%s", thread_id, exc)
            return None
        if record is None:
            return None
        return record["model_id"], record["principal"]

    def _save(self, thread_id: str, model_id: str, principal: str) -> None:
        """把模型映射写入会话注册表；写入失败只降级为内存映射。"""
        if self._sessions_path_for is None:
            return
        try:
            sessions.set_session_model(
                self._sessions_path_for(principal), thread_id, model_id, principal
            )
        except Exception as exc:  # noqa: BLE001 - 落库失败不应让本轮对话失败
            log.warning("写入会话模型映射失败 thread=%s：%s", thread_id, exc)

    def _drop(self, thread_id: str, principal: str) -> None:
        """删除持久化映射；``sessions.remove_session`` 已级联，这里兼容单独调用。"""
        if self._sessions_path_for is None:
            return
        try:
            sessions.remove_session_model(self._sessions_path_for(principal), thread_id)
        except Exception as exc:  # noqa: BLE001 - 注册表已删，清理失败不影响响应
            log.warning("删除会话模型映射失败 thread=%s：%s", thread_id, exc)

    # 以下方法都要求调用方**先证明归属**：会话标识由客户端提交，映射表本身
    # 无法区分"这个 id 属于谁"。把校验放在这里而不是散落在路由里，业务代码就
    # 没有机会直接读 ``_thread_models``。
    def _owned(self, thread_id: str, principal: str) -> tuple[str, str] | None:
        """取会话记忆并校验归属；内存未命中时从注册表读回并回填缓存。

        持久化记录里的 principal 与请求 principal 不同时抛异常，不回落到
        默认模型继续执行不属于当前用户的会话。
        """
        remembered = self._thread_models.get(thread_id)
        if remembered is None:
            remembered = self._persisted(thread_id, principal)
            if remembered is not None:
                self._thread_models[thread_id] = remembered
        if remembered is None:
            return None
        if remembered[1] != principal:
            raise ThreadOwnershipError(thread_id)
        return remembered

    def remember(self, thread_id: str, name: str | None, *, principal: str = "default") -> str:
        """记录某个会话本次使用的模型与 principal，返回收敛后的模型 id。

        Raises:
            ThreadOwnershipError: 该会话已记在另一个 principal 名下。
        """
        model_id = self.resolve(name, principal)
        if thread_id:
            self._owned(thread_id, principal)
            self._thread_models[thread_id] = (model_id, principal)
            self._save(thread_id, model_id, principal)
        return model_id

    def model_for(self, thread_id: str, fallback: str | None = None, *, principal: str = "default") -> str:
        """取某个会话当前使用的模型（没有有效记忆时取 ``fallback`` / 默认）。

        配置被删除后，记忆里的自定义 id 不再有效，回落到默认模型，
        避免 ``agent_for`` 抛 ``UnknownModelError``。

        映射缺失时（注册表记录被删除，或未注入 ``sessions_path_for``），生产
        环境可能没有全局默认模型凭据，直接回落到内置默认模型会让历史读取/
        审批恢复失败；因此优先选该用户第一个**有凭据**的自定义模型。图结构
        相同、检查点共享，读取与恢复仍然正确，只是可能换成另一个模型继续生成。
        """
        remembered = self._owned(thread_id, principal)
        if remembered is not None:
            model_id, saved_principal = remembered
            if model_id in self._ids or self._is_custom(model_id, saved_principal):
                return model_id
        if fallback is not None:
            return self.resolve(fallback, principal)
        return self._fallback_model_id(principal)

    def _fallback_model_id(self, principal: str) -> str:
        """默认模型无凭据时，退回该用户第一个有凭据的自定义模型。"""
        if self._settings.has_model_credentials(self.default):
            return self.default
        for profile in self._custom_profiles(principal):
            if profile.api_key or self._settings.has_model_credentials(profile.target):
                return profile.id
        return self.default

    def principal_for(self, thread_id: str, *, principal: str = "default") -> str:
        """取某个会话记住的 principal（必须与调用方一致，否则抛异常）。"""
        remembered = self._owned(thread_id, principal)
        return remembered[1] if remembered is not None else principal

    def agent_for_thread(self, thread_id: str, *, principal: str = "default") -> Any:
        """按会话记忆取 Agent（审批恢复 / 历史读取用）。

        不依赖本次请求头里的模型选择，但**依赖本次请求的 principal**：
        归属不符即抛 :class:`ThreadOwnershipError`。
        """
        return self.agent_for(
            self.model_for(thread_id, principal=principal),
            principal=self.principal_for(thread_id, principal=principal),
        )

    def evict(self, principal: str, model_id: str) -> None:
        """丢弃某个模型的 Agent 缓存（配置变更 / 删除后必须调用）。

        否则编辑过的 base_url / API Key 不会生效，已删掉的自定义模型仍可被调用。
        节点缓存条目同步清空：模型标识虽已进缓存键，但凭据与端点变更不属于
        键维度，保留旧条目会让新配置沿用旧模型的输出。
        """
        key = (principal, model_id)
        self._agents.pop(key, None)
        self._models.pop(key, None)
        cache = self._caches.pop(key, None)
        if cache is not None:
            cache.clear()

    def evict_all(self) -> None:
        """丢弃全部 Agent 实例（工具清单变化后必须调用）。

        ``build_agent`` 在装配时把工具列表固化进图（``create_agent`` 的 ``tools``
        参数、``build_graph`` 的 ``get_tools``），因此 MCP 工具热更新后，
        已缓存的实例仍持有旧工具集——不驱逐就会出现"清单里有、对话里调不到"。
        工具集变化会改变 ``visible_tools`` 与提示词，因此缓存条目一并清空。
        会话记忆（``_thread_models``）保留：它记录的是模型选择，与工具无关。
        """
        for cache in self._caches.values():
            if cache is not None:
                cache.clear()
        self._caches.clear()
        self._agents.clear()
        self._models.clear()

    def forget(self, thread_id: str, *, principal: str = "default") -> None:
        """会话删除时清理内存记忆与持久化映射，避免映射无界增长。

        归属不符时静默不删：调用方此时本就应该返回 404，不应顺带清掉他人映射。
        """
        remembered = self._thread_models.get(thread_id)
        if remembered is None:
            remembered = self._persisted(thread_id, principal)
        if remembered is not None and remembered[1] == principal:
            self._thread_models.pop(thread_id, None)
            self._drop(thread_id, principal)
