from dataclasses import asdict
import json

import numpy as np
import pytest

from assistant_systems.conversation import Context
from assistant_systems.local_assistant import Limits, LocalAssistant, VOICE_COMMANDS, evaluate
from assistant_systems.speech_input import RATE, utterance


def test_text_fallback_learned_read_only_router_and_tool_consent():
    s = LocalAssistant()
    assert s.text('tool calculate the total of these two inputs | {"a":2,"b":8}').value == 10
    assert s.text('tool find the catalog stock quantity | {"item":"Orchid"}').value == 7
    denied = s.text('tool save a note | {"note":"fictional"}',approved=True)
    assert denied.status == "no_tool" and denied.effects==0
    assert s.text("note fictional").status=="confirmation_required"
    ok = s.text("note fictional",approved=True)
    assert ok.status=="ok" and ok.effects==1 and s.dispatcher.notes==["fictional"]
    for command in ('tool sum both provided quantities | {"a":1,"a":2,"b":2}',
                    'tool sum both provided quantities | {"a":1e999,"b":2}'):
        assert s.text(command).status=="invalid_request"


def test_memory_correction_deletion_and_grounded_retrieval():
    s = LocalAssistant()
    assert s.text("remember preferred_color = red").status=="confirmation_required"
    first = s.text("remember preferred_color = red",approved=True)
    second = s.text("remember preferred_color = green",approved=True)
    result = s.text("recall preferred_color")
    assert result.status=="answer" and result.value=="green"
    assert result.citations==second.citations and result.citations!=first.citations
    assert s.text("forget preferred_color",approved=True).status=="deleted"
    assert s.text("recall preferred_color").status=="no_support"
    assert all(t.text not in ("red","green") for t in s.conversation.history)
    assert s.text("ask Orchid shelf").citations==("r1",)
    conflict = s.text("ask Maple shelf")
    assert conflict.status=="conflict" and conflict.citations==("r3","r4")


def test_agent_timeout_recovery_receipt_and_denial():
    s = LocalAssistant(agent_faults=(("reserve",1,"after"),))
    denied = s.text("reserve bolts 2")
    assert denied.status=="refused" and denied.effects==0
    result = s.text("reserve bolts 2",approved=True)
    assert result.status=="completed" and result.value==3 and result.calls==3
    assert any(e.kind=="timeout" for g in result.progress for e in g)
    assert s.sandbox.stock["bolts"]==3 and len(s.sandbox.receipts)==1
    assert s.text("inspect bolts").value==3


def test_worker_delegation_recovery_conflict_and_cancel():
    s = LocalAssistant(worker_faults=(("count_b",1,"fail"),))
    result = s.text("aggregate")
    assert result.status=="completed" and result.value==8 and result.jobs==7
    assert result.citations==("a1","a2","b1","b2")
    failed = LocalAssistant(worker_faults=(("sum_a",1,"wrong"),("sum_a",2,"wrong"))).text("aggregate")
    assert failed.status=="conflict" and failed.value is None
    canceled = LocalAssistant(worker_cancel_at=1).text("aggregate")
    assert canceled.status=="canceled" and canceled.ticks==1


def test_audio_input_read_only_and_text_fallback(monkeypatch):
    samples = utterance("ABC",330001)[0]
    disabled = LocalAssistant()
    assert disabled.audio(samples).status=="audio_disabled" and disabled._acoustic is None
    assert disabled.text("inspect bolts").value==5
    s = LocalAssistant(audio_enabled=True)
    result = s.audio(samples)
    assert result.status=="ok" and result.value==7 and result.symbols=="ABC" and result.effects==0
    # Even a modified trusted mapping cannot turn diagnostic input into approval.
    monkeypatch.setitem(VOICE_COMMANDS,"ABC","reserve bolts 2")
    denied = s.audio(samples)
    assert denied.status=="refused" and denied.effects==0 and not s.sandbox.receipts
    assert s.audio(np.zeros(3*RATE)).status=="invalid_audio"
    assert s.audio(samples,sample_rate=16000).status=="invalid_audio"
    assert s.audio(np.zeros(RATE)).status=="no_command"


def test_audio_playback_interruption_and_stale_completion():
    s = LocalAssistant(audio_enabled=True)
    result = s.text("ask Orchid shelf",speak=True)
    assert result.audio_queued and result.value=="blue"
    chunk,wave = s.begin_audio()
    assert len(wave)>0 and np.isfinite(wave).all()
    next_result = s.text("inspect bolts")
    assert next_result.interrupted_previous
    assert any(e.kind=="cancel" for g in next_result.progress for e in g)
    assert not s.complete_audio(chunk) and not s.dialogue.assistant_played
    assert s.begin_audio() is None


def test_budgets_and_cancel_remains_available():
    s = LocalAssistant(Limits(max_turns=1),audio_enabled=True)
    assert s.text("inspect bolts",speak=True).audio_queued
    assert s.text("ask Orchid shelf").status=="session_budget"
    assert s.cancel_audio() and s.begin_audio() is None
    s = LocalAssistant(Limits(tool_calls=0,worker_jobs=1,context_units=Context().tokens))
    assert s.text("note fictional",approved=True).status=="budget"
    assert s.text("reserve bolts 2",approved=True).status=="exhausted"
    assert s.text("aggregate").status=="budget"
    assert s.text("remember preferred_color = green",approved=True).status=="remembered"
    assert s.text("recall preferred_color").status=="no_support"
    with pytest.raises(ValueError):
        Limits(max_turns=0)


def test_progress_metadata_only():
    s = LocalAssistant()
    result = s.text("remember preferred_color = SYNTHETIC_CANARY",approved=True)
    assert result.value=="SYNTHETIC_CANARY"
    encoded = json.dumps([[asdict(e) for e in group] for group in result.progress])
    assert "SYNTHETIC_CANARY" not in encoded


def test_fixed_integrated_scripts_and_honest_diagnostic_limit():
    counts, failures = evaluate()
    assert counts["scripts"]==18 and counts["turns"]==61
    assert counts["exact_turns"]>=60 and counts["exact_scripts"]>=17
    assert counts["exact_text_reference_commands"]==counts["text_reference_commands"]==3
    assert counts["exact_diagnostic_commands"]>=8 and counts["diagnostic_commands"]==9
    assert counts["max_context_units"]<=220 and counts["max_worker_ticks"]<=40
    assert all(row[0].startswith("audio-") for row in failures)
    assert evaluate()==(counts,failures)

