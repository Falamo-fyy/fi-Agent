"""fiAgent：基于显式 LangGraph StateGraph 的通用 Agent 框架。

分层（依赖方向单向）::

    main → orchestration.factory → {orchestration, tools, prompts, skills, mcp} → config

* :mod:`fiagent.config` —— 所有可变配置的唯一来源；
* :mod:`fiagent.tools` —— 只暴露 ``@tool`` 函数与注册表；
* :mod:`fiagent.guardrails` —— 纯策略（命令分级 / 审批判定 / 路径清洗 / 安全护栏）；
* :mod:`fiagent.orchestration` —— 显式状态图、工具可见性、包装链与模型装配；
* :mod:`fiagent.main` —— CLI 入口。
"""

import warnings

__version__ = "0.1.0"

# 上游噪音过滤（langgraph + langchain-core）：
# 工具入参校验时会对包含 ToolRuntime 的 args_schema 做一次 model_dump()，
# 而 ToolRuntime.context 是未解析的 TypeVar，pydantic 会为它发一条 UserWarning。
# 注入值本身完全正常（工具拿到的就是真实 ToolRuntime），所以这里只静音这一条。
warnings.filterwarnings("ignore", message="Pydantic serializer warnings.*")

__all__ = ["__version__"]
