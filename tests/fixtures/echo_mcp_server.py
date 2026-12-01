"""测试用的最小 MCP server（stdio 传输）。

存在的意义：MCP 的连接、握手、调用、重连都必须对着**真实的协议实现**验证。
用 mock 的 ClientSession 只能证明"我们调用了一个同名方法"，
证明不了 JSON-RPC 帧格式、initialize 顺序、stdio 子进程生命周期这些真正会坏的地方。

刻意包含五类能力：

* ``echo`` / ``add``：正常返回，验证参数传递与结果渲染；
* ``fail``：抛异常，验证 ``isError`` → ``ToolException`` 的转换；
* ``crash``：直接结束进程，验证断线检测与自动重连（``os._exit`` 不经过清理，
  与真实的 server 崩溃形态一致）；
* ``add_dynamic``：运行期新增工具并发送 ``notifications/tools/list_changed``，
  验证热刷新；
* ``memo://welcome``：静态资源，验证 resources 能力与读取工具。

启动方式（由测试以子进程方式拉起）::

    python tests/fixtures/echo_mcp_server.py
"""

from __future__ import annotations

import asyncio
import os

from mcp.server.fastmcp import Context, FastMCP

mcp = FastMCP("echo")


@mcp.tool()
def echo(text: str) -> str:
    """原样返回传入的文本。"""
    return text


@mcp.tool()
def add(a: int, b: int) -> int:
    """返回两个整数之和。"""
    return a + b


@mcp.tool()
def fail(reason: str) -> str:
    """始终失败，用于验证错误路径。"""
    raise RuntimeError(f"工具执行失败：{reason}")


@mcp.tool()
def crash() -> str:
    """立刻结束 server 进程，用于验证断线重连。"""
    # 直接退出：不跑任何清理，模拟崩溃而不是"优雅停机"
    os._exit(1)


@mcp.tool()
async def suicide_after(delay: float) -> str:
    """在 delay 秒后结束进程，本次调用立即返回。

    与 ``crash`` 的区别：crash 在调用期间就断开（客户端能立即发现），
    suicide_after 让连接先回到"看起来正常"的状态，只有周期性健康检查
    才会发现它已经死了——用于验证 ``MCP_HEALTH_CHECK_SECONDS`` 这条路径。
    """

    async def _later() -> None:
        await asyncio.sleep(delay)
        os._exit(1)

    asyncio.create_task(_later())
    return f"scheduled:{delay}"


@mcp.tool()
async def add_dynamic(ctx: Context, name: str) -> str:
    """运行期新增一个工具并通知客户端刷新清单。"""

    def dynamic_tool() -> str:
        return f"dynamic:{name}"

    mcp.add_tool(dynamic_tool, name=name, description=f"运行期新增的工具 {name}")
    await ctx.session.send_tool_list_changed()
    return f"added:{name}"


@mcp.resource("memo://welcome", name="welcome", description="一段固定的欢迎文本")
def welcome() -> str:
    """返回固定的资源内容。"""
    return "资源内容：欢迎使用 MCP。"


if __name__ == "__main__":
    mcp.run()
