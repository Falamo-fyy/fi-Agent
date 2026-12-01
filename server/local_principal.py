"""单用户本地的身份注入。

本框架默认不内置登录体系：每个请求都属于同一个本地用户
（``settings.local_principal``，默认 ``local``）。身份写进 ASGI 的
``scope["state"]["agent_principal"]``，路由层统一从 :meth:`ServerContext.principal`
读取——与将来接入真实认证时保持同一份契约。

**替换方式**：接入认证时新增一个中间件，在校验通过后写入
``scope["state"]["agent_principal"]``（例如从 JWT 的 sub 取值），再在
``server.app.create_app`` 里替换本中间件即可；路由、会话库与工作区隔离都
不需要改动。

**为什么不做签名校验**：原 flashAgent 由上游 Java 网关用 HMAC 签名转发，
principal 来自网关；独立部署时没有网关，强制签名只会让服务无法启动。
本地模式明确"没有认证边界"，不要把它暴露到不可信网络。
"""

from __future__ import annotations

from starlette.types import ASGIApp, Receive, Scope, Send


class LocalPrincipalMiddleware:
    """把配置里的本地身份写入请求状态（不校验任何凭据）。"""

    def __init__(self, app: ASGIApp, *, principal: str) -> None:
        self.app = app
        self.principal = principal

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in ("http", "websocket"):
            state = scope.setdefault("state", {})
            state.setdefault("agent_principal", self.principal)
        await self.app(scope, receive, send)


__all__ = ["LocalPrincipalMiddleware"]
