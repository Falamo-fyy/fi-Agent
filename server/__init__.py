"""Web 服务包：FastAPI + SSE，把 CLI Agent 变成浏览器可用的对话服务。

分层（延续主项目的强分层约定）：

* :mod:`server.sessions` — 会话注册表（纯文件逻辑，不依赖 Web 框架）；
* :mod:`server.runner`   — Agent 运行事件流（纯异步生成器，不依赖 Web 框架）；
* :mod:`server.app`      — FastAPI 装配 + 路由（只做 HTTP/SSE ↔ 事件的协议转换）。

依赖方向：``app → {runner, sessions} → agent（装配层）``，业务逻辑与工具不感知 Web。
"""
