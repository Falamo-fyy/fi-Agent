"""工具选择回归统计；换模型后回归仍通过。"""

from __future__ import annotations

import pytest

from tests.regression_cases import (
    ALWAYS_VISIBLE,
    CASES,
    evaluate,
    regression_settings,
    visible_tools,
)


def test_regression_accuracy_is_perfect() -> None:
    """典型任务：工具选择准确率应为 100%。"""
    accuracy, details = evaluate(regression_settings())
    assert accuracy == 1.0, f"误选用例：{[(case.name, sorted(visible)) for case, visible in details]}"


@pytest.mark.parametrize("model_id", ["openai:gpt-4o-mini", "openai:gpt-4.1-mini", "openai:gpt-4o"])
def test_regression_passes_after_model_switch(model_id: str) -> None:
    """验收：只改配置的 model 字段，回归测试仍通过。"""
    accuracy, _ = evaluate(regression_settings(model=model_id))
    assert accuracy == 1.0


def test_visibility_does_not_depend_on_model() -> None:
    """可见工具集由"配置 + 策略"决定，与具体模型无关。"""
    first = visible_tools("把 app.py 里的 VALUE 改成 2", regression_settings(model="openai:gpt-4o-mini"))
    second = visible_tools("把 app.py 里的 VALUE 改成 2", regression_settings(model="openai:gpt-4.1-mini"))
    assert first == second == frozenset({"file_view", "text_search", "file_edit"}) | ALWAYS_VISIBLE


def test_every_case_has_expectations() -> None:
    assert len(CASES) >= 6
    for case in CASES:
        assert case.expected_tools
        assert "file_view" in case.expected_tools
