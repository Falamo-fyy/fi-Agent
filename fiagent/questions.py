"""向用户提问的**纯逻辑**：问题载荷、答案校验与回给模型的文本。

模型在缺少必要参数或存在多种合理解释时调用 ``ask_user`` 工具。工具本身不产生
答案——答案来自界面，链路是：

1. ``AskUserMiddleware`` / 显式 StateGraph 的 ``question`` 节点在**工具执行前**
   用 ``interrupt()`` 挂起，载荷是本模块构造的 ``question_requests``；
2. Web 层把载荷转成 ``question_required`` 事件，界面渲染选项与自定义输入；
3. 用户提交后由 ``POST /api/sessions/{id}/answer`` 把答案经 ``Command(resume=...)``
   交回，本模块校验并格式化成 ``ToolMessage`` 文本，模型据此继续执行原任务。

**为什么校验放这里**：问题定义由模型生成、答案由浏览器提交，两者都不能直接信任。
前端的必填/选项约束只是交互提示，服务端必须独立校验一次，否则自定义输入可以
携带任意长文本、或把未提供的选项值塞进结果里。

本模块不依赖 LangGraph / FastAPI，CLI 与两条编排链路共用同一份规则。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

#: 工具名。中间件、注册表与前端展示元数据共用这一个常量。
ASK_USER_TOOL = "ask_user"

#: 中断载荷里承载问题的键。与审批的 ``action_requests`` 分开，
#: 事件层据此把 ``question_required`` 与 ``approval_required`` 分流。
QUESTION_REQUESTS_KEY = "question_requests"

#: 恢复值里承载答案的键。
ANSWERS_KEY = "answers"

#: 状态里存放"已回答调用"的键：``{tool_call_id: 答案文本}``。
#: 显式 StateGraph 用它在工具节点短路；必须与 ``OrchestrationState`` 的字段名一致，
#: 否则节点返回值会被 TypedDict 丢弃，包装器取不到答案。
ANSWERED_CALLS_KEY = "answered_calls"

MAX_QUESTIONS = 6
MAX_OPTIONS = 12
MAX_QUESTION_CHARS = 500
MAX_DESCRIPTION_CHARS = 500
MAX_OPTION_CHARS = 200
MAX_CUSTOM_CHARS = 2000
MAX_SELECTED = 12

_SKIPPED_NOTE = (
    "[ask_user] 用户跳过了这次提问，没有提供答案。"
    "请基于已有信息继续完成任务；确实无法推进时明确说明还缺什么，"
    "不要重复提出同一组问题。"
)
_NO_ANSWER_NOTE = "[ask_user] 本次提问没有收到答案，不要重复提出同一组问题。"


class QuestionValidationError(ValueError):
    """问题定义或用户答案不符合约定。"""


def _text(value: Any, *, field: str, limit: int, default: str = "") -> str:
    """取一个经过长度限制的文本字段；非字符串一律按缺省值处理。"""
    if value is None:
        return default
    if not isinstance(value, str):
        raise QuestionValidationError(f"{field} 必须是字符串")
    text = value.strip()
    if len(text) > limit:
        raise QuestionValidationError(f"{field} 超过 {limit} 字符")
    return text


def _bool(value: Any, default: bool) -> bool:
    return default if value is None else bool(value)


def normalize_questions(args: Mapping[str, Any], call_id: str) -> list[dict[str, Any]]:
    """把模型生成的工具参数收敛成界面可渲染的问题清单。

    题号以 ``tool_call_id`` 为前缀：同一个 super-step 里出现多次 ``ask_user``
    调用时，答案仍能按 ``question_id`` 路由回各自的调用。前缀只取前 32 字符，
    因此**一次挂起内跨调用**的唯一性由 :func:`build_question_payload` 统一保证。

    Args:
        args: ``ask_user`` 的工具调用参数。
        call_id: 该次工具调用 id。

    Returns:
        问题字典列表，字段见模块文档；``id`` 在本次调用内唯一。

    Raises:
        QuestionValidationError: 问题为空、数量超限、选项值重复等。
    """
    raw = args.get("questions")
    if not isinstance(raw, (list, tuple)) or not raw:
        raise QuestionValidationError("ask_user 至少需要一个 questions 条目")
    if len(raw) > MAX_QUESTIONS:
        raise QuestionValidationError(f"一次最多提出 {MAX_QUESTIONS} 个问题")

    prefix = str(call_id or "call")[:32]
    questions: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise QuestionValidationError(f"questions[{index}] 必须是对象")
        question = _text(
            item.get("question"), field=f"questions[{index}].question", limit=MAX_QUESTION_CHARS
        )
        if not question:
            raise QuestionValidationError(f"questions[{index}].question 不能为空")
        description = _text(
            item.get("description"),
            field=f"questions[{index}].description",
            limit=MAX_DESCRIPTION_CHARS,
        )
        placeholder = _text(
            item.get("placeholder"),
            field=f"questions[{index}].placeholder",
            limit=MAX_OPTION_CHARS,
        )
        raw_options = item.get("options") or []
        if not isinstance(raw_options, (list, tuple)):
            raise QuestionValidationError(f"questions[{index}].options 必须是数组")
        if len(raw_options) > MAX_OPTIONS:
            raise QuestionValidationError(f"单个问题最多 {MAX_OPTIONS} 个选项")

        options: list[dict[str, str]] = []
        seen: set[str] = set()
        for option_index, option in enumerate(raw_options):
            if not isinstance(option, Mapping):
                raise QuestionValidationError(
                    f"questions[{index}].options[{option_index}] 必须是对象"
                )
            value = _text(
                option.get("value"),
                field=f"questions[{index}].options[{option_index}].value",
                limit=MAX_OPTION_CHARS,
            )
            if not value:
                raise QuestionValidationError(f"questions[{index}] 的 option.value 不能为空")
            if value in seen:
                raise QuestionValidationError(f"questions[{index}] 的 option.value 重复：{value}")
            seen.add(value)
            label = _text(
                option.get("label"),
                field=f"questions[{index}].options[{option_index}].label",
                limit=MAX_OPTION_CHARS,
                default=value,
            )
            option_description = _text(
                option.get("description"),
                field=f"questions[{index}].options[{option_index}].description",
                limit=MAX_DESCRIPTION_CHARS,
            )
            options.append({"value": value, "label": label, "description": option_description})

        allow_custom = _bool(item.get("allow_custom"), True)
        if not options and not allow_custom:
            # 无选项又不让用户输入时界面无法作答，此处兜底而不是让会话卡死。
            allow_custom = True
        questions.append(
            {
                "id": f"{prefix}-{index + 1}",
                "question": question,
                "description": description,
                "options": options,
                "multi_select": _bool(item.get("multi_select"), False),
                "allow_custom": allow_custom,
                "required": _bool(item.get("required"), True),
                "placeholder": placeholder,
            }
        )
    return questions


def _ensure_unique_question_ids(requests: list[dict[str, Any]]) -> None:
    """给跨调用撞车的问题 id 补序号后缀（就地修改）。

    ``normalize_questions`` 只取 ``tool_call_id`` 前 32 字符做前缀：两次 id 很长
    且共享前缀的调用会生成同一批问题 id，后果是前端按 id 建的草稿表互相覆盖、
    服务端 ``_question_index`` 后写覆盖前写（答案被路由到错误的调用）。

    这里按出现顺序补 ``-2``、``-3`` 后缀。顺序固定且只依赖载荷本身，节点重放时
    重算结果一致，不会让同一 interrupt 的题目在恢复前后变样。
    """
    used: set[str] = set()
    for request in requests:
        for question in request.get("questions") or []:
            if not isinstance(question, dict):
                continue
            question_id = str(question.get("id") or "")
            if question_id not in used:
                used.add(question_id)
                continue
            suffix = 2
            while f"{question_id}-{suffix}" in used:
                suffix += 1
            unique_id = f"{question_id}-{suffix}"
            used.add(unique_id)
            question["id"] = unique_id


def build_question_payload(calls: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """构造 ``interrupt()`` 载荷：一次挂起携带全部 ``ask_user`` 调用的问题。

    Args:
        calls: ``[{"tool_call_id": str, "args": dict}, ...]``。
    """
    requests: list[dict[str, Any]] = []
    for call in calls:
        call_id = str(call.get("tool_call_id") or "")
        args = call.get("args") or {}
        if not isinstance(args, Mapping):
            raise QuestionValidationError("ask_user 的 args 必须是对象")
        purpose = _text(args.get("purpose"), field="purpose", limit=MAX_DESCRIPTION_CHARS)
        requests.append(
            {
                "tool_call_id": call_id,
                "purpose": purpose,
                "questions": normalize_questions(args, call_id),
            }
        )
    _ensure_unique_question_ids(requests)
    return {QUESTION_REQUESTS_KEY: requests}


def extract_question_requests(source: Any) -> list[dict[str, Any]]:
    """从中断载荷中取出待回答的问题请求清单（兼容多种传参形态）。

    ``source`` 可以是 ``GraphInterrupt`` 异常、``Interrupt`` 对象（列表）、
    或已经取出的 ``value`` 字典。审批中断没有 ``question_requests`` 键，
    本函数对它返回空表——事件层据此分流，不需要再按工具名猜。
    """
    if isinstance(source, BaseException):
        items = source.args[0] if source.args else []
    elif isinstance(source, dict):
        items = [source]
    elif isinstance(source, (list, tuple)):
        items = list(source)
    else:
        items = [source]

    requests: list[dict[str, Any]] = []
    for item in items:
        value = getattr(item, "value", item)
        if not isinstance(value, Mapping):
            continue
        for request in value.get(QUESTION_REQUESTS_KEY) or []:
            if isinstance(request, Mapping):
                requests.append(dict(request))
    return requests


def first_interrupt_is_question(interrupts: Sequence[Any]) -> bool:
    """当前待恢复的第一个中断是否为提问中断。

    ``Command(resume=...)`` 的值会被重放节点里**第一个** ``interrupt()`` 消费。
    若同时挂着两类中断而端点不看顺序，答案会被审批中断当成 decisions（或反过来）。
    端点据此在最前面拒绝错序请求，避免把错误的恢复值写进会话。
    """
    for item in interrupts:
        value = getattr(item, "value", item)
        if isinstance(value, Mapping) and QUESTION_REQUESTS_KEY in value:
            return True
        return False
    return False


def _question_index(
    requests: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """建 ``question_id → 问题`` 与 ``question_id → tool_call_id`` 两张索引。"""
    by_id: dict[str, dict[str, Any]] = {}
    owner: dict[str, str] = {}
    for request in requests:
        call_id = str(request.get("tool_call_id") or "")
        for raw in request.get("questions") or []:
            if not isinstance(raw, Mapping):
                continue
            question_id = str(raw.get("id") or "")
            question = dict(raw)
            by_id[question_id] = question
            owner[question_id] = call_id
    return by_id, owner


def build_answers_resume(
    requests: Sequence[Mapping[str, Any]], payload: Mapping[str, Any]
) -> dict[str, Any]:
    """校验界面提交的答案，并构造交给 ``interrupt()`` 的恢复值。

    Args:
        requests: :func:`extract_question_requests` 的产物（服务端从 checkpoint 读回，
            不信任客户端回传的问题定义）。
        payload: ``{"answers": [{question_id, selected, custom, skipped}], "skipped": bool}``。

    Returns:
        ``{"answers": {tool_call_id: {"answers": [...], "skipped": bool}}}``。

    Raises:
        QuestionValidationError: 答案结构或取值不合法。
    """
    if not requests:
        raise QuestionValidationError("当前没有待回答的问题")
    skipped_all = bool(payload.get("skipped", False))
    raw_answers = payload.get(ANSWERS_KEY) or []
    if not isinstance(raw_answers, (list, tuple)):
        raise QuestionValidationError("answers 必须是数组")
    if len(raw_answers) > MAX_QUESTIONS * MAX_SELECTED:
        raise QuestionValidationError("answers 条目过多")

    by_id, owner = _question_index(requests)
    grouped: dict[str, list[dict[str, Any]]] = {
        str(request.get("tool_call_id") or ""): [] for request in requests
    }
    seen_questions: set[str] = set()

    if not skipped_all:
        for item in raw_answers:
            if not isinstance(item, Mapping):
                raise QuestionValidationError("answers 的每一项必须是对象")
            question_id = str(item.get("question_id") or "")
            question = by_id.get(question_id)
            if question is None:
                raise QuestionValidationError(f"未知的问题标识：{question_id}")
            if question_id in seen_questions:
                raise QuestionValidationError(f"问题 {question_id} 重复作答")
            seen_questions.add(question_id)

            selected_raw = item.get("selected") or []
            if not isinstance(selected_raw, (list, tuple)):
                raise QuestionValidationError("selected 必须是数组")
            allowed = {str(option.get("value")) for option in question.get("options") or []}
            selected: list[str] = []
            for value in selected_raw:
                if not isinstance(value, str):
                    raise QuestionValidationError("selected 的每一项必须是字符串")
                if len(value) > MAX_OPTION_CHARS:
                    raise QuestionValidationError("选项值过长")
                if value not in allowed:
                    raise QuestionValidationError(f"选项 {value!r} 不在该问题的候选项中")
                if value not in selected:
                    selected.append(value)
            if not question.get("multi_select") and len(selected) > 1:
                raise QuestionValidationError("该问题是单选")

            custom = _text(item.get("custom"), field="custom", limit=MAX_CUSTOM_CHARS)
            if custom and not question.get("allow_custom"):
                raise QuestionValidationError("该问题不允许自定义输入")
            skipped = bool(item.get("skipped", False))
            if question.get("required") and not selected and not custom and not skipped:
                raise QuestionValidationError(f"问题 {question_id} 未作答")
            grouped.setdefault(owner[question_id], []).append(
                {
                    "question_id": question_id,
                    "selected": selected,
                    "custom": custom,
                    "skipped": skipped,
                }
            )

        for question_id, question in by_id.items():
            if question_id in seen_questions:
                continue
            if question.get("required"):
                raise QuestionValidationError(f"问题 {question_id} 未作答")

    return {
        ANSWERS_KEY: {
            call_id: {"answers": answers, "skipped": skipped_all}
            for call_id, answers in grouped.items()
        }
    }


def format_answers(questions: Sequence[Mapping[str, Any]], answer: Mapping[str, Any] | None) -> str:
    """把一次 ``ask_user`` 调用的答案渲染成 ``ToolMessage`` 文本（给模型看）。

    文本里同时给出问题、选项值与自定义输入：模型下一轮要据此补全参数继续执行，
    只给一个值容易让它误判这个值对应哪个参数。
    """
    if answer is None:
        return _NO_ANSWER_NOTE
    if bool(answer.get("skipped", False)):
        return _SKIPPED_NOTE
    raw = answer.get(ANSWERS_KEY) or []
    if not isinstance(raw, (list, tuple)):
        return _NO_ANSWER_NOTE
    by_id = {str(item.get("id") or ""): item for item in questions if isinstance(item, Mapping)}
    answered = {
        str(item.get("question_id") or ""): item
        for item in raw
        if isinstance(item, Mapping)
    }

    lines = ["[ask_user] 用户已补充以下信息："]
    for index, question in enumerate(questions, start=1):
        question_id = str(question.get("id") or "")
        item = answered.get(question_id) or {}
        lines.append(f"{index}. 问题：{question.get('question', '')}")
        if bool(item.get("skipped", False)):
            lines.append("   用户回答：跳过（未提供）")
            continue
        selected = item.get("selected") or []
        custom = str(item.get("custom") or "").strip()
        labels = {
            str(option.get("value") or ""): str(option.get("label") or "")
            for option in by_id.get(question_id, {}).get("options") or []
        }
        chosen = [f"{value}（{labels.get(value, value)}）" for value in selected]
        lines.append(f"   选择：{'、'.join(chosen) if chosen else '（无）'}")
        if custom:
            lines.append(f"   自定义输入：{custom}")
    lines.append("请依据上述答案继续执行原任务；不要重复提问已经明确的信息。")
    return "\n".join(lines)


def answers_text_for_call(
    requests: Sequence[Mapping[str, Any]], resume: Mapping[str, Any], call_id: str
) -> str:
    """从恢复值里找出某次调用的问题与答案，生成工具结果文本。"""
    by_call = resume.get(ANSWERS_KEY)
    if not isinstance(by_call, Mapping):
        return _NO_ANSWER_NOTE
    answer = by_call.get(call_id)
    questions: list[Mapping[str, Any]] = []
    for request in requests:
        if str(request.get("tool_call_id") or "") == call_id:
            questions = list(request.get("questions") or [])
            break
    if not isinstance(answer, Mapping):
        return _NO_ANSWER_NOTE
    return format_answers(questions, answer)
