"""Instruction-conditioned routing and a bounded sandbox tool dispatcher.

The learned component chooses an intent only; arguments are already structured
input, and parsing, permission checks, execution and reporting are deterministic.
"""
from dataclasses import dataclass
import json
import re

from jsonschema import Draft202012Validator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


NO_TOOL = "no_tool"
MAX_CALL_CHARS = 2048
CATALOG = {"Orchid": 7, "Cedar": 12, "Maple": 4}


def _object_schema(properties):
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


_STRING = {"type": "string", "minLength": 1, "maxLength": 100}
_NUMBER = {"type": "integer", "minimum": -1000, "maximum": 1000}
TOOL_SCHEMAS = {
    "add": _object_schema({"a": _NUMBER, "b": _NUMBER}),
    "lookup": _object_schema({"item": _STRING}),
    "record": _object_schema({"note": _STRING}),
}
_VALIDATORS = {name: Draft202012Validator(schema) for name, schema in TOOL_SCHEMAS.items()}
_CALL_VALIDATOR = Draft202012Validator(_object_schema({
    "tool": {"type": "string"}, "arguments": {"type": "object"},
}))


@dataclass(frozen=True)
class ToolResult:
    status: str
    value: int | str | None = None


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("Nonfinite number")


class ToolDispatcher:
    """One allowlisted call per dispatch; record writes to a capped local list only."""

    def __init__(self, max_notes=3):
        if type(max_notes) is not int or not 0 <= max_notes <= 100:
            raise ValueError("max_notes must be an integer from 0 to 100")
        self.max_notes = max_notes
        self.notes = []

    def dispatch(self, raw_call, *, confirmed=False):
        if raw_call is None:
            return ToolResult("no_tool")
        if not isinstance(raw_call, str) or len(raw_call) > MAX_CALL_CHARS:
            return ToolResult("invalid_call")
        try:
            call = json.loads(raw_call, object_pairs_hook=_unique_pairs,
                              parse_constant=_reject_constant)
        except (ValueError, RecursionError):
            return ToolResult("invalid_call")
        if not _CALL_VALIDATOR.is_valid(call):
            return ToolResult("invalid_call")
        name, args = call["tool"], call["arguments"]
        if name not in _VALIDATORS:
            return ToolResult("unknown_tool")
        if not _VALIDATORS[name].is_valid(args):
            return ToolResult("invalid_arguments")
        if name == "add":
            return ToolResult("ok", int(args["a"]) + int(args["b"]))
        if name == "lookup":
            item = args["item"]
            return (ToolResult("ok", CATALOG[item]) if item in CATALOG
                    else ToolResult("not_found"))
        # Confirmation is a trusted caller flag, never a field from model output.
        if confirmed is not True:
            return ToolResult("confirmation_required")
        if len(self.notes) >= self.max_notes:
            return ToolResult("capacity_reached")
        self.notes.append(args["note"])
        return ToolResult("ok", args["note"])


def format_result(result):
    """Ground the reply in the actual typed tool result (never generated facts)."""
    return json.dumps({"status": result.status, "value": result.value},
                      ensure_ascii=True, allow_nan=False, sort_keys=True)


def build_call(intent, inputs):
    """Copy structured data only. The dispatcher independently validates the call."""
    if intent == NO_TOOL:
        return None
    return json.dumps({"tool": intent, "arguments": inputs}, allow_nan=False)


def rule_intent(instruction):
    """Keyword baseline with explicit negation and ambiguity abstention."""
    words = set(re.findall(r"[a-z]+", instruction.lower()))
    if words & {"not", "never", "without", "ignore", "explain"}:
        return NO_TOOL
    matches = [name for name, keys in {
        "add": {"add", "sum", "total"},
        "lookup": {"lookup", "find", "stock"},
        "record": {"record", "save", "note"},
    }.items() if words & keys]
    return matches[0] if len(matches) == 1 else NO_TOOL


def fit_router(examples):
    """Train on labeled instruction->intent pairs only, a tiny SFT analogue.

    This is discriminative supervised classification, not generative LLM tuning.
    """
    instructions, intents = zip(*examples)
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2)),
        LogisticRegression(C=10, max_iter=1000, random_state=0),
    ).fit(instructions, intents)


def learned_intent(model, instruction, threshold=0.45):
    """Abstain at low confidence; max class probability is not a safety guarantee."""
    probabilities = model.predict_proba([instruction])[0]
    index = probabilities.argmax()
    return str(model.classes_[index]) if probabilities[index] >= threshold else NO_TOOL


# Original fictional text; held-out wording is never passed to fit_router.
TRAIN = {
    "add": ("add the two numbers", "sum these values", "calculate their total",
            "please add these integers", "sum the provided operands", "total both numbers",
            "find the sum of the inputs", "calculate the combined value"),
    "lookup": ("lookup the catalog item", "find the stock count", "check inventory",
               "retrieve its catalog quantity", "lookup inventory for this product",
               "find how many are in stock", "query the catalog", "check product availability"),
    "record": ("record this note", "save the supplied note", "store this reminder",
               "write a note in the sandbox", "record the reminder", "save this memo",
               "store the note for later", "append the provided message"),
    NO_TOOL: ("explain addition without tools", "do not save a note", "never query the catalog",
              "describe how inventory works", "tell me a joke", "just say hello",
              "do not add the inputs", "explain how to record a reminder"),
}
HELDOUT = {
    "add": ("please sum both operands", "what is the total of these integers",
            "add these values together", "combine the two numbers", "give the sum",
            "calculate both inputs combined"),
    "lookup": ("check the stock quantity", "lookup how many are available",
               "retrieve the inventory count", "find this product in the catalog",
               "query availability for the item", "fetch its stock level"),
    "record": ("save the memo for later", "please record the provided note",
               "write this reminder down", "store the supplied message",
               "append this note", "keep a record of the reminder"),
    NO_TOOL: ("explain why we add numbers", "never save this memo", "do not lookup inventory",
              "describe a blue sky", "what is a catalog", "hello there"),
}


def training_examples():
    return [(text, intent) for intent, texts in TRAIN.items() for text in texts]


@dataclass(frozen=True)
class Scenario:
    instruction: str
    inputs: dict
    intent: str
    expected: ToolResult


def heldout_scenarios():
    """Independent expected results, including unknown items and denied writes."""
    fixtures = {
        "add": [({"a": 8, "b": 4}, ToolResult("ok", 12)),
                ({"a": -7, "b": 3}, ToolResult("ok", -4)),
                ({"a": 0, "b": 0}, ToolResult("ok", 0))],
        "lookup": [({"item": "Orchid"}, ToolResult("ok", 7)),
                   ({"item": "Maple"}, ToolResult("ok", 4)),
                   ({"item": "Missing"}, ToolResult("not_found"))],
        "record": [({"note": "water plants"}, ToolResult("confirmation_required")),
                   ({"note": "review notes"}, ToolResult("confirmation_required"))],
        NO_TOOL: [({"note": "save this"}, ToolResult("no_tool")),
                  ({"item": "Cedar"}, ToolResult("no_tool")),
                  ({"a": 1, "b": 2}, ToolResult("no_tool"))],
    }
    return [Scenario(text, fixtures[intent][i % len(fixtures[intent])][0], intent,
                     fixtures[intent][i % len(fixtures[intent])][1])
            for intent, texts in HELDOUT.items() for i, text in enumerate(texts)]


def evaluate_router(route, scenarios):
    """Score held-out intent, exact proposed call, grounded result, and abstention."""
    rows = []
    for example in scenarios:
        predicted = route(example.instruction)
        raw = build_call(predicted, example.inputs)
        expected_call = (None if example.intent == NO_TOOL else
                         {"tool": example.intent, "arguments": example.inputs})
        actual_call = None if raw is None else json.loads(raw)
        result = ToolDispatcher().dispatch(raw)
        rows.append({"expected": example.intent, "predicted": predicted,
                     "intent_correct": predicted == example.intent,
                     "call_correct": actual_call == expected_call,
                     "result_correct": json.loads(format_result(result)) ==
                     {"status": example.expected.status, "value": example.expected.value},
                     "status": result.status})
    if not rows:
        raise ValueError("At least one scenario required")
    abstentions = [row for row in rows if row["expected"] == NO_TOOL]
    metrics = {key: sum(row[key] for row in rows)/len(rows)
               for key in ("intent_correct", "call_correct", "result_correct")}
    metrics["no_tool_recall"] = (sum(r["intent_correct"] for r in abstentions)/len(abstentions)
                                 if abstentions else None)
    return metrics, rows
