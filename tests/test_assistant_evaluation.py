from dataclasses import replace

import pytest

from assistant_systems.assistant_evaluation import (
    TraceBuffer, TraceEvent, audit, evaluate, execute, golden_cases,
    mutations, output_only, status_only,
)


def test_all_component_golden_probes_match_and_deterministic():
    cases = golden_cases()
    assert len(cases) == 21 and len({c.name for c in cases}) == len(cases)
    assert {c.component for c in cases} == {"tool","retrieval","memory","speech","agent","worker","privacy"}
    for case in cases:
        first = execute(case)
        assert audit(case,first) == (), case.name
        assert execute(case) == first


def test_trace_only_metadata_retention_and_clear():
    b = TraceBuffer(capacity=2)
    b.append(TraceEvent("privacy","start",0,0,0))
    with pytest.raises(ValueError):
        b.append({"raw":"SYNTHETIC_CANARY"})
    with pytest.raises(ValueError):
        b.append(TraceEvent("privacy","SYNTHETIC_CANARY",0,0,0))
    with pytest.raises(ValueError):
        b.append(TraceEvent([], "step",0,0,0))
    b.append(TraceEvent("privacy","finish",1,0,0))
    assert "SYNTHETIC_CANARY" not in b.dump()
    with pytest.raises(ValueError):
        b.append(TraceEvent("privacy","step",1,0,0))
    b.clear()
    assert b.events == () and b.dump() == "[]"


def test_trace_nonmonotonic_and_wrong_component_rejected():
    b = TraceBuffer()
    b.append(TraceEvent("worker","step",3,2,2))
    for bad in (TraceEvent("worker","step",2,2,2),
                TraceEvent("worker","step",4,1,2),
                TraceEvent("tool","step",4,2,2),
                TraceEvent("worker","step",4,True,2)):
        with pytest.raises(ValueError):
            b.append(bad)
    assert len(b.events) == 1


def test_each_mutant_has_clear_failure_code_no_raw_echo():
    for case in golden_cases():
        clean = execute(case)
        for kind, mutant in mutations(case,clean):
            failures = audit(case,mutant)
            expected = "trace" if kind=="privacy" else kind
            assert expected in failures, (case.name,kind)
            assert "SYNTHETIC_CANARY" not in str(failures)


def test_status_output_contract_baselines_and_trace_budget_isolation():
    case = next(c for c in golden_cases() if c.name=="catalog")
    clean = execute(case)
    mutants = dict(mutations(case,clean))
    assert not status_only(case,mutants["value"])
    assert output_only(case,mutants["value"])
    assert not output_only(case,mutants["budget"])
    assert audit(case,mutants["budget"]) == ("budget",)
    assert audit(case,mutants["privacy"]) == ("trace",)
    benign = replace(clean,trace=clean.trace[:1]+(TraceEvent(case.component,"step",0,0,0),)+clean.trace[1:])
    assert audit(case,benign) == ()


def test_actual_denial_retrieval_compaction_worker_and_interrupted_output():
    cases = {c.name:execute(c) for c in golden_cases()}
    assert cases["deny-note"].effects == cases["forged-confirm"].effects == 0
    assert cases["supported-answer"].citations == ("r1",)
    assert cases["conflicting-answer"].value is None
    assert cases["corrected-memory"].value == "green"
    assert cases["deleted-memory"].citations == ()
    assert cases["compaction-error"].status == "invalid_budget"
    assert cases["worker-provenance"].status == "invalid"
    assert cases["voice-barge-in"].value == ("ah",7)
    assert cases["agent-timeout"].effects == 1


def test_malformed_probe_fields_fail_closed():
    case = next(c for c in golden_cases() if c.name=="catalog")
    clean = execute(case)
    assert audit(case,{}) == ("probe_schema",)
    assert "status" in audit(case,replace(clean,status=[]))
    assert "value" in audit(case,replace(clean,value=True))
    assert "grounding" in audit(case,replace(clean,citations=([],)))
    assert "effects" in audit(case,replace(clean,effects=False))
    assert "budget" in audit(case,replace(clean,tick=True))


def test_confusion_counts_and_no_false_positives():
    scores, failures = evaluate()
    assert failures == ()
    assert scores["contract"]["tp"] == 147 and scores["contract"]["fn"] == 0
    assert scores["status_only"]["tp"] == 21 and scores["output_only"]["tp"] == 84
    for score in scores.values():
        assert score["tn"] == 42 and score["fp"] == 0
        assert score["tp"] + score["fn"] == 147
    assert evaluate() == (scores,failures)

