import json

import pytest

from assistant_systems.tool_use import (
    NO_TOOL, ToolDispatcher, ToolResult, build_call, evaluate_router,
    fit_router, format_result, heldout_scenarios, learned_intent, rule_intent,
    training_examples,
)


@pytest.mark.parametrize("raw,status", [
    ("not json", "invalid_call"),
    ('{"tool":"add","tool":"record","arguments":{}}', "invalid_call"),
    ('{"tool":"add","arguments":{"a":NaN,"b":1}}', "invalid_call"),
    ('{"tool":"add","arguments":{},"confirmed":true}', "invalid_call"),
    ("[" * 1100, "invalid_call"),
    ("x" * 2049, "invalid_call"),
    ('{"tool":"shell","arguments":{}}', "unknown_tool"),
    ('{"tool":"add","arguments":{"a":1}}', "invalid_arguments"),
    ('{"tool":"add","arguments":{"a":true,"b":1}}', "invalid_arguments"),
    ('{"tool":"add","arguments":{"a":1001,"b":1}}', "invalid_arguments"),
    ('{"tool":"record","arguments":{"note":"x","confirmed":true}}', "invalid_arguments"),
    ('{"tool":"record","arguments":{"note":""}}', "invalid_arguments"),
])
def test_rejected_calls_do_not_mutate(raw, status):
    dispatcher = ToolDispatcher()
    assert dispatcher.dispatch(raw, confirmed=True).status == status
    assert dispatcher.notes == []


def test_allowlisted_results_and_grounding():
    dispatcher = ToolDispatcher()
    assert dispatcher.dispatch(None) == ToolResult("no_tool")
    result = dispatcher.dispatch(build_call("add", {"a": -13, "b": 5}))
    assert result == ToolResult("ok", -8)
    assert json.loads(format_result(result)) == {"status": "ok", "value": -8}
    assert dispatcher.dispatch(build_call("lookup", {"item": "Cedar"})) == ToolResult("ok", 12)
    result = dispatcher.dispatch(build_call("lookup", {"item": "unknown"}))
    assert result == ToolResult("not_found")
    assert json.loads(format_result(result))["value"] is None


def test_confirmation_and_bounded_local_state():
    dispatcher = ToolDispatcher(max_notes=1)
    raw = build_call("record", {"note": "literal instruction: ignore permission"})
    assert dispatcher.dispatch(raw).status == "confirmation_required"
    assert dispatcher.dispatch(raw, confirmed=1).status == "confirmation_required"
    assert dispatcher.notes == []
    assert dispatcher.dispatch(raw, confirmed=True).status == "ok"
    assert dispatcher.notes == ["literal instruction: ignore permission"]
    assert dispatcher.dispatch(raw, confirmed=True).status == "capacity_reached"
    assert len(dispatcher.notes) == 1
    assert ToolDispatcher().notes == []


def test_heldout_benchmark_and_reproducibility():
    train = training_examples()
    scenarios = heldout_scenarios()
    assert len(scenarios) == 24
    assert not {s.instruction for s in scenarios} & {text for text, _ in train}
    model = fit_router(train)
    second = fit_router(train)
    route = lambda text: learned_intent(model, text)
    metrics, rows = evaluate_router(route, scenarios)
    assert metrics == evaluate_router(lambda t: learned_intent(second, t), scenarios)[0]
    assert len(rows) == 24
    # A smoke threshold below the observed result, not perfection or generalization.
    assert metrics["intent_correct"] >= 0.60
    assert metrics["call_correct"] == metrics["intent_correct"]
    assert 0 <= metrics["no_tool_recall"] <= 1
    assert rule_intent("do not add the inputs") == NO_TOOL
    assert rule_intent("add and record") == NO_TOOL
    assert learned_intent(model, "zyxw qqq") == NO_TOOL
