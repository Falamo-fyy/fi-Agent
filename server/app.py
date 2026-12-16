"""FastAPI 装配层：只负责装配，路由按领域放在 :mod:`server.routers`。

会话与审批业务分别在 :mod:`server.sessions` 与 :mod:`server.runner`；
Agent 装配复用 ``fiagent.orchestration.factory.build_agent``——Web 服务不引入任何
新的模型接入点或工具实现。

接口一览（全部以 ``/api`` 为前缀，实现见 ``server/routers/``）：

| 方法   | 路径                                | 作用 |
| ------ | ----------------------------------- | ---- |
| GET    | ``/api/health``                     | 存活探测（唯一免签名的接口） |
| GET    | ``/api/models``                     | 内置 + 当前用户的自定义模型清单（下拉框） |
| POST   | ``/api/model-profiles``             | 新增自定义模型（API Key 只写不回显） |
| PUT    | ``/api/model-profiles/{id}``        | 修改自定义模型（API Key 留空表示保留原值） |
| DELETE | ``/api/model-profiles/{id}``        | 删除自定义模型 |
| GET    | ``/api/tools``                      | 当前 Agent 的工具清单（右侧抽屉） |
| GET    | ``/api/skills``                     | ``/`` 斜杠命令可调用的 Skill 清单（目录包，输入框候选） |
| GET    | ``/api/skill-admin/packages``       | 标准 Agent Skill 目录包清单 + 运行态（管理员面板） |
| GET/POST   | ``/api/skill-admin/packages[/{name}]`` | 读取 / 新建目录包，立即热应用（不重启进程） |
| PUT/DELETE | ``/api/skill-admin/packages/{name}``   | 更新 / 删除目录包，失败时文件与运行态回滚 |
| GET    | ``/api/workspace/tree``             | **当前用户**工作目录文件树（右侧抽屉） |
| GET    | ``/api/workspace/file?path=``       | 读取**当前用户**工作目录内单个文件的文本预览 |
| GET    | ``/api/sessions``                   | 会话列表（最近更新倒序） |
| POST   | ``/api/sessions``                   | 新建会话（``thread_id`` 由服务端生成） |
| PATCH  | ``/api/sessions/{id}``              | 重命名会话 |
| DELETE | ``/api/sessions/{id}``              | 删除会话（连同 checkpoint 线程） |
| GET    | ``/api/sessions/{id}/messages``     | 历史消息恢复 + 挂起审批查询 |
| POST   | ``/api/chat``                       | 发送提问（可指定模型），SSE 流式返回运行事件 |
| POST   | ``/api/sessions/{id}/approval``     | 对挂起的审批做决策，SSE 流式恢复执行 |
| POST   | ``/api/sessions/{id}/answer``       | 提交挂起提问的答案，SSE 流式恢复执行 |
| POST   | ``/api/sessions/{id}/stop``         | 中断当前一轮（模型流 / 工具执行 / 工具子进程） |
| GET    | ``/api/sessions/{id}/processes``    | 该会话仍在运行的后台命令 |
| POST   | ``/api/sessions/{id}/processes/{pid}/stop`` | 主动结束后台命令 |
| GET    | ``/api/sessions/{id}/trace``        | 会话轨迹：轮次 + 记录（分页 / 增量） |
| GET    | ``/api/sessions/{id}/trace/records/{record_id}`` | 单条轨迹记录与 part 清单 |
| GET    | ``/api/sessions/{id}/trace/records/{record_id}/parts/{part}`` | 按需加载大 payload |
| GET    | ``/api/sessions/{id}/trace/search`` | 会话内轨迹全文检索 |

**身份来源**：本框架默认是单用户本地部署，:class:`server.local_principal.LocalPrincipalMiddleware`
把 ``settings.local_principal`` 写入请求状态；路由层只从那里取 principal，
请求体/查询串里出现的任何用户标识一律忽略。接入真实认证时替换该中间件即可。

**隔离边界**：工作区统一为 ``settings.workspace_root``；状态目录按 principal 分为
``agent_state_root/<principal>/``，其中存放 ``sessions.db`` 与
``checkpoints.sqlite``（配置 ``CHECKPOINTER_TYPE=postgres`` 时改为全进程共享一套
checkpoint 表，隔离由应用层的 ``thread_id`` 前缀校验承担）。跨 principal 访问会话一律 404。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from fiagent.config import Settings, get_settings, validate_settings
from fiagent.mcp import start_mcp_runtime
from fiagent.tracing.run import TraceService
from server import crypto, isolation, selfcheck, skill_admin
from server.deps import ServerContext
from server.isolation import CheckpointerPool
from server.lifespan import make_lifespan
from server.limits import ConcurrencyGuard, LimitExceeded
from server.local_principal import LocalPrincipalMiddleware
from server.model_profiles import ModelProfileStore
from server.models import ModelRegistry
from server.notices import ThreadNotices
from server.routers import build_routers
from server.runs import RunRegistry

log = logging.getLogger(__name__)


def create_app(
    settings: Settings,
    checkpointer: Any | None = None,
    *,
    agent: Any | None = None,
    state_root: Path | None = None,
    checkpointer_for: Any | None = None,
) -> FastAPI:
    """装配 Web 应用。

    Args:
        settings: 配置对象（依赖注入，不在路由里读环境）。
        checkpointer: 所有用户共享的检查点；**仅供测试**注入假实现。
            生产环境留空：``postgres`` 模式内部创建全进程共享 saver，
            ``memory`` / ``sqlite`` 模式按 principal 分配独立实例。
        agent: 预装配的 Agent 图（测试注入假模型用）；缺省按配置装配。
        state_root: 状态父目录覆盖（测试隔离用）；缺省取
            ``settings.agent_state_root``，仍按 principal 分子目录。
        checkpointer_for: ``principal -> checkpointer`` 的显式工厂（测试用）。

    Raises:
        selfcheck.IsolationConfigError: 工作区/状态目录不满足隔离要求。
        agent.orchestration.runtime.CheckpointerConfigError: ``postgres`` 模式配置或建表失败。
    """
    # 启动配置校验放在最前面：缺 DSN 等硬性依赖不满足时直接拒绝启动，
    # 不注册路由、也不降级到 sqlite。装配阶段即启动阶段（uvicorn 在 import
    # 后立刻构造应用），因此错误会在进程起来之前暴露。
    validate_settings(settings)
    # 启动自检放在配置校验之后：隔离目录不合法时同样不注册任何路由。
    # 这样避免"服务正常但边界已错"这种最难排查的状态。
    selfcheck.run(settings)

    # 自定义 Skill 在装配阶段加载：注册表是进程级的，装配完成后再改只影响
    # 后续请求，容易让"刚重启就发的一轮"用旧清单。配置损坏时拒绝启动。
    skill_admin.bootstrap(settings)

    # MCP 工具必须在这里注册：``get_tools`` 在构建 Agent 时取值，
    # 之后的注册不会被已装配的图看到。配置错误让启动失败（fail closed），
    # 单个 server 连不上只跳过（见 agent.mcp.registry 的边界表）。
    mcp_runtime = start_mcp_runtime(settings)

    pool = CheckpointerPool(settings)
    state_root_dir = (state_root or settings.agent_state_root).expanduser().resolve()

    def _user_space(principal: str) -> isolation.UserSpace:
        """该 principal 的存储布局；``state_root`` 覆盖只在测试里生效。"""
        return isolation.user_space(
            settings,
            principal,
            state_root=state_root_dir if state_root is not None else None,
        )

    def _checkpointer_of(principal: str) -> Any:
        """取某个 principal 的 checkpointer（测试可整体替换）。"""
        if checkpointer is not None:
            return checkpointer
        if checkpointer_for is not None:
            return checkpointer_for(principal)
        return pool.get(principal, space=_user_space(principal))

    # postgres 模式在装配阶段就建立共享 saver：DSN 缺失或建表失败时直接起不来，
    # 而不是等到第一个请求（或保留期清理）才暴露配置错误。
    if (
        checkpointer is None
        and checkpointer_for is None
        and settings.checkpointer_type == "postgres"
    ):
        pool.shared()

    traces = TraceService(
        enabled=settings.trace_enabled,
        max_part_bytes=settings.trace_part_max_bytes,
        queue_size=settings.trace_queue_size,
        space_for=_user_space,
    )

    def _shutdown() -> None:
        """释放 MCP 子进程、池内检查点连接、轨迹 writer 与外部注入的共享 saver。"""
        mcp_runtime.close()
        traces.shutdown()
        pool.close()
        # 测试与启动脚本注入的 saver 不在 CheckpointerPool 缓存里，单独关闭。
        if checkpointer is not None:
            isolation.close_saver(checkpointer)

    # 进行中的轮次：同一会话串行、停止接口据此找到中断信号。
    # 提前到 FastAPI 构造之前：生命周期里的数量裁剪要注入"当前有轮次在跑"的会话，
    # 避免把用户正在对话的会话裁掉。
    runs = RunRegistry()

    app = FastAPI(
        title=f"{settings.app_name} Web",
        version=settings.app_env,
        # 保留期清理只用到 postgres 的共享 saver；其它模式传 None，走原 SQLite 文件逻辑。
        lifespan=make_lifespan(
            settings,
            lambda: _checkpointer_of("retention"),
            on_shutdown=_shutdown,
            protected_provider=lambda _principal: runs.active_thread_ids(),
        ),
    )
    # 浏览器不直连生产网关，CORS 只为前端 vite 开发服务器保留。
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    # 身份中间件：必须在任何业务路由之前执行，principal 由它写入 scope。
    app.add_middleware(LocalPrincipalMiddleware, principal=settings.local_principal)

    # 自定义模型按 principal 分目录存储；api_key 用主密钥加密后落盘。
    profile_key = crypto.key_from_settings(
        settings, fallback_dir=settings.web_model_profiles_dir
    )
    profiles = ModelProfileStore(settings.web_model_profiles_dir, key=profile_key)
    # 模型注册表：清单 + thread→模型记忆 + 按 (principal, model_id) 缓存的 Agent 实例。
    # 工作区不进缓存键——它经 RuntimeContext 逐请求注入，同一实例可服务多个用户。
    models = ModelRegistry(
        settings,
        builder=(lambda _model_id: agent) if agent is not None else None,
        profiles=profiles,
        checkpointer_for=_checkpointer_of,
        # thread → 模型映射持久化到该用户的 sessions.db；进程重启后审批恢复
        # 仍按原模型选 Agent。路径规则只由 isolation.user_space 给出。
        sessions_path_for=lambda principal: _user_space(principal).sessions_path,
    )
    # 工具清单热刷新后必须驱逐已装配的 Agent：``build_agent`` 在装配时把工具列表
    # 固化进图，只更新注册表的话对话里仍然调不到新工具，且没有任何报错。
    mcp_runtime.set_tools_changed_callback(models.evict_all)
    # 默认模型预热：有凭据时尽早暴露配置错误（模型名写错、base_url 不通）。
    # 没有凭据时不预热、服务照常启动——首次使用本来就要先在「设置模型」里
    # 添加自定义模型，因为缺 Key 就拒绝启动会让页面根本打不开。
    if settings.has_model_credentials():
        models.agent_for(None)
    else:
        log.warning(
            "未配置全局模型凭据（MODEL_API_KEY），跳过默认模型预热；"
            "请打开「设置模型」添加自定义模型后再对话"
        )
    guard = ConcurrencyGuard(settings.agent_max_active_threads_per_user)
    # 后台命令被用户结束后的通知缓冲：下一轮对话启动前注入 checkpoint（见
    # ``server/notices.py`` 的模块说明——立即写会与运行中的 super-step 并发）。
    background_notices = ThreadNotices()

    @app.exception_handler(LimitExceeded)
    async def _limit_handler(_request: Request, exc: LimitExceeded) -> JSONResponse:
        """资源上限统一映射成业务码，不落到 500。"""
        return JSONResponse(
            status_code=exc.http_status,
            content={"code": exc.code, "detail": exc.message},
        )

    ctx = ServerContext(
        settings=settings,
        models=models,
        profiles=profiles,
        runs=runs,
        guard=guard,
        notices=background_notices,
        user_space_for=_user_space,
        checkpointer_for=_checkpointer_of,
        traces=traces,
    )
    for router in build_routers(ctx):
        app.include_router(router)

    # ------------------------------------------------------------------ 前端静态托管
    dist = settings.web_frontend_dist
    if dist.expanduser().resolve().is_dir():
        from fastapi.staticfiles import StaticFiles

        app.mount("/", StaticFiles(directory=str(dist), html=True), name="frontend")

    return app


def create_default_app() -> FastAPI:
    """按全局配置装配默认应用（uvicorn / 启动脚本入口用）。

    这里是**入口层**：允许调用 ``get_settings()``（全项目唯一一次）。
    """
    return create_app(get_settings())


def __getattr__(name: str) -> Any:
    """惰性提供模块级 ``app``，供 ``uvicorn server.app:app`` 使用。

    不在 import 时就构建：保证 ``import server.app`` 不触发模型客户端
    初始化，维持"测试不需要 API Key"的项目约定。
    """
    if name == "app":
        app = create_default_app()
        globals()["app"] = app
        return app
    raise AttributeError(name)
