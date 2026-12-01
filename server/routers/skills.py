"""Skill 路由：斜杠命令清单与标准目录包管理。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, HTTPException

from fiagent.skills.registry import SkillConfigError, describe_skills
from server import skill_admin
from server.deps import ServerContext


def build_router(ctx: ServerContext) -> APIRouter:
    settings = ctx.settings
    router = APIRouter()

    # ------------------------------------------- 标准 Agent Skill 目录包管理
    # 单用户本地部署，本服务不做角色判断。落点是 ``skills/<name>/SKILL.md``：页面
    # 新建/编辑/删除都写标准目录包。name 走路径参数，由 skill_admin 的命名规则
    # （字母开头，仅字母/数字/_-）校验，``..`` 与绝对路径都进不来。
    # 详见 server/skill_admin.py 的模块说明。
    @router.get("/api/skill-admin/packages")
    def list_skill_packages() -> dict[str, Any]:
        """目录包清单 + 运行态（面板主数据源；包含随仓库发布的包）。"""
        try:
            return skill_admin.read_packages(settings)
        except SkillConfigError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/skill-admin/packages/{name}")
    def get_skill_package(name: str) -> dict[str, Any]:
        """读取一个目录包的完整内容（含正文），供编辑回填。"""
        try:
            return skill_admin.read_package(settings, name)
        except SkillConfigError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.post("/api/skill-admin/packages")
    def post_skill_package(body: Any = Body(...)) -> dict[str, Any]:
        """新建目录包；名称与元命令/已有目录包冲突时拒绝。"""
        if not isinstance(body, dict) or not isinstance(body.get("name"), str):
            raise HTTPException(
                status_code=400, detail="Skill 包请求体必须是包含 name 的 JSON 对象"
            )
        try:
            return skill_admin.save_package(settings, body["name"], body, create=True)
        except SkillConfigError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.put("/api/skill-admin/packages/{name}")
    def put_skill_package(name: str, body: Any = Body(...)) -> dict[str, Any]:
        """更新目录包；名称不可改（目录名就是 Skill 名），失败时文件与运行态回滚。"""
        try:
            return skill_admin.save_package(settings, name, body, create=False)
        except SkillConfigError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.delete("/api/skill-admin/packages/{name}")
    def delete_skill_package(name: str) -> dict[str, Any]:
        """删除目录包；重扫失败时把目录还原。"""
        try:
            return skill_admin.delete_package(settings, name)
        except SkillConfigError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/api/skills")
    def list_skills() -> dict[str, Any]:
        """斜杠命令可调用的 Skill 清单（输入框 ``/`` 候选面板数据源）。

        与 CLI 共用 :func:`fiagent.skills.registry.resolve_command` 的解析逻辑；清单来自
        启动时装载的标准目录包。``enabled=false`` 时前端不展示候选，服务端也把
        斜杠输入按普通提问处理。
        """
        return {"enabled": settings.skill_enabled, "skills": describe_skills()}

    return router
