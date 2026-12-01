"""skill_read 工具：读取目录式 Skill 包 ``references/`` 下的参考资料。

为什么不用 ``file_view``：Skill 包在仓库里，不在用户工作区内；多用户部署时
``file_view`` 只允许访问当前用户的工作区。把 Skill 资料单独做成一个工具，
既能让模型按需读取，又不需要放宽工作区隔离。

安全边界：只读、只允许 ``skills/<name>/references/*.md``，路径越界与其它后缀
一律拒绝；实现见 :mod:`fiagent.skills.packages`。
"""

from __future__ import annotations

from langchain.tools import ToolRuntime, tool

from ..orchestration.runtime import settings_from_runtime
from ..skills.packages import read_reference, resolve_packages_root
from ..skills.registry import SkillConfigError


@tool(parse_docstring=True)
def skill_read(
    name: str,
    path: str,
    *,
    runtime: ToolRuntime,
) -> str:
    """读取 Skill 包 references/ 下的参考资料（只读）。

    仅在 Skill 指令明确提示"详细内容见 references/xxx.md"时使用；不要用它
    读取工作区文件或 Skill 包以外的路径。输出被截断时会给出提示。

    Args:
        name: Skill 名称，例如 "review"。
        path: references/ 下的文件名，例如 "sql-reference.md"；也可以写成 "references/sql-reference.md"。
    """
    settings = settings_from_runtime(runtime)
    root = resolve_packages_root(settings.skill_packages_root)
    try:
        return read_reference(
            root,
            name,
            path,
            max_chars=settings.tool_skill_read_max_chars,
            max_bytes=settings.tool_skill_read_max_bytes,
        )
    except SkillConfigError as exc:
        return f"[skill_read] {exc}"
