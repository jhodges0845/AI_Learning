"""Local typed assistant capstone composing prior educational modules.

No general-purpose LLM, external actions, microphone, actual agents or voice recordings.
"""
from dataclasses import dataclass
import json
import re

from assistant_systems.agent_loop import Agent, Goal, Sandbox
from assistant_systems.assistant_evaluation import TraceBuffer, TraceEvent
from assistant_systems.conversation import Context, Conversation
from assistant_systems.multi_agent import coordinate
from assistant_systems.speech_input import RATE, fit_acoustic_model, pcm, recognize
from assistant_systems.speech_output import Chunk, Dialogue, synthesize_vowel
from assistant_systems.tool_use import ToolDispatcher, build_call, fit_router, learned_intent, training_examples
from language_models.retrieval import Question, Record, TfidfIndex, grounded_answer


# Diagnostic symbols encode read-only commands. Recognition cannot grant rights.
VOICE_COMMANDS = {"ABC": 'tool find the catalog stock quantity | {"item":"Orchid"}',
                  "BCA": "recall preferred_color", "CAB": "inspect bolts"}
KNOWLEDGE = (Record("r1","Orchid","shelf","blue"), Record("r2","Cedar","shelf","red"),
             Record("r3","Maple","shelf","green"), Record("r4","Maple","shelf","yellow"))
WORK_RECORDS = {"a1":3,"a2":4,"b1":0,"b2":2}


@dataclass(frozen=True)
class Limits:
    max_turns: int = 24
    context_units: int = 220
    tool_calls: int = 8
    worker_jobs: int = 16
    worker_ticks: int = 40

    def __post_init__(self):
        for value, lo, hi in ((self.max_turns,1,32),(self.context_units,Context().tokens,512),
                              (self.tool_calls,0,8),(self.worker_jobs,0,16),(self.worker_ticks,0,100)):
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError("Invalid session budget")


@dataclass(frozen=True)
class Reply:
    turn: int
    source: str
    component: str
    status: str
    value: object = None
    citations: tuple = ()
    effects: int = 0
    calls: int = 0
    jobs: int = 0
    ticks: int = 0
    context_units: int = 0
    symbols: str = ""
    input_ms: int = 0
    interrupted_previous: bool = False
    audio_queued: bool = False
    progress: tuple = ()

    @property
    def text(self):
        """Typed result rendering, not language-model-generated claims."""
        text = self.status if self.value is None else f"{self.status}: {self.value}"
        return text + (" ["+", ".join(self.citations)+"]" if self.citations else "")


@dataclass(frozen=True)
class _Result:
    component: str
    status: str
    value: object = None
    citations: tuple = ()
    effects: int = 0
    calls: int = 0
    jobs: int = 0
    ticks: int = 0
    units: int = 0
    steps: tuple = ()


def _unique_object(pairs):
    result = {}
    for key,value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(_):
    raise ValueError("Nonfinite number")


class LocalAssistant:
    """Single bounded RAM session; caller supplies trusted approval.

    Synthetic audio is optional and read-only. Actual tool actions and worker
    jobs are simulated locally using earlier lessons. No free-text command can
    change approval, fault configuration or tool scope.
    """
    def __init__(self, limits=Limits(), *, audio_enabled=False, agent_faults=(),
                 worker_faults=(), worker_cancel_at=None):
        if type(limits) is not Limits or type(audio_enabled) is not bool:
            raise ValueError("Invalid configuration")
        self.limits = limits
        self.audio_enabled = audio_enabled
        self.conversation = Conversation()
        self.dispatcher = ToolDispatcher(max_notes=limits.max_turns)
        self.sandbox = Sandbox({"bolts":5,"washers":3},agent_faults)
        self.dialogue = Dialogue()
        self.worker_faults = tuple(worker_faults)
        self.worker_cancel_at = worker_cancel_at
        self.turns = 0
        self._router = None
        self._acoustic = None
        self._index = None

    def _start(self):
        if self.turns >= self.limits.max_turns:
            return None
        interrupted = self.dialogue.state == "responding"
        turn = self.dialogue.turn+1
        self.dialogue.start_input(turn)
        self.turns += 1
        return turn, interrupted

    def _memory(self, verb, arg, approved):
        key,value = (arg.split("=",1)+[""])[:2] if verb=="remember" else (arg,"")
        key,value = key.strip(),value.strip()
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}",key):
            return _Result("memory","invalid_request")
        if verb in ("remember","forget") and approved is not True:
            return _Result("memory","confirmation_required")
        if verb=="remember":
            if not value:
                return _Result("memory","invalid_request")
            entry = self.conversation.remember(key,value)
            return _Result("memory","remembered",entry.text,(str(entry.source_id),),effects=1)
        if verb=="forget":
            removed = self.conversation.forget(key)
            return _Result("memory","deleted" if removed else "no_support",effects=int(removed))
        ctx = self.conversation.context(key.replace("_"," "),self.limits.context_units)
        found = [t for t in ctx.sources if t.key==key]
        if not found:
            return _Result("memory","no_support",units=ctx.tokens)
        return _Result("memory","answer",found[-1].text,(str(found[-1].source_id),),units=ctx.tokens)

    def _tool(self, verb, arg, approved):
        if self.limits.tool_calls < 1:
            return _Result("tool","budget")
        if verb=="note":
            intent, inputs = "record", {"note":arg}
        else:
            if "|" not in arg:
                return _Result("tool","invalid_request")
            instruction, encoded = arg.split("|",1)
            try:
                inputs = json.loads(encoded,object_pairs_hook=_unique_object,parse_constant=_reject_constant)
                if not isinstance(inputs,dict):
                    raise ValueError("Expected object")
            except (ValueError,RecursionError):
                return _Result("tool","invalid_request")
            if self._router is None:
                self._router = fit_router(training_examples())
            # The learned classifier is advisory; it cannot select mutations.
            intent = learned_intent(self._router,instruction.strip())
            if intent not in ("add","lookup"):
                return _Result("tool","no_tool")
        before = len(self.dispatcher.notes)
        try:
            raw_call = build_call(intent,inputs)
        except (ValueError,TypeError,OverflowError):
            return _Result("tool","invalid_request")
        result = self.dispatcher.dispatch(raw_call,confirmed=approved is True and verb=="note")
        return _Result("tool",result.status,result.value,effects=len(self.dispatcher.notes)-before,calls=1,units=1)

    def _route(self, text, approved, turn):
        if not isinstance(text,str) or not 0 < len(text) <= 256:
            return _Result("tool","invalid_request")
        parts = text.strip().split(maxsplit=1)
        if not parts:
            return _Result("tool","invalid_request")
        verb,arg = parts[0].casefold(),parts[1] if len(parts)==2 else ""
        # Retain only action metadata; explicit memory is not duplicated in raw
        # conversation messages. The visible Reply carries the actual result.
        self.conversation.append("user","request "+(verb if verb in (
            "remember","forget","recall","ask","tool","note","inspect","reserve","aggregate") else "unknown"))
        if verb in ("remember","forget","recall"):
            return self._memory(verb,arg,approved)
        if verb=="ask":
            query = arg.split()
            if len(query)!=2:
                return _Result("retrieval","invalid_request")
            subject, field = query[0].title(),query[1].casefold()
            if self._index is None:
                self._index = TfidfIndex(KNOWLEDGE)
            q = Question(f"{subject} {field}",subject,field)
            matches = [r for r,_ in self._index.retrieve(q.text,k=2)]
            result = grounded_answer(q,matches)
            return _Result("retrieval",result.status,result.value,result.citations,units=len(matches))
        if verb in ("tool","note"):
            return self._tool(verb,arg,approved)
        if verb in ("inspect","reserve"):
            args = arg.split()
            if len(args)!=(1 if verb=="inspect" else 2):
                return _Result("agent","invalid_request")
            try:
                amount = 0 if verb=="inspect" else int(args[1])
            except ValueError:
                return _Result("agent","invalid_request")
            goal = Goal(f"turn-{turn}",verb,args[0],amount,approved is True)
            before = len(self.sandbox.receipts)
            agent = Agent(self.sandbox,max_calls=self.limits.tool_calls)
            result = agent.run(agent.start(goal))
            steps = tuple(TraceEvent("agent","timeout" if e.outcome=="timeout" else "step",
                                     e.call,e.call,e.call) for e in result.events)
            return _Result("agent",result.status,result.stock if result.status=="completed" else None,
                           effects=len(self.sandbox.receipts)-before,calls=result.calls,ticks=result.calls,
                           units=result.calls,steps=steps)
        if verb=="aggregate" and not arg:
            result = coordinate(WORK_RECORDS,"reviewed_parallel",self.worker_faults,
                                self.limits.worker_jobs,self.limits.worker_ticks,cancel_at=self.worker_cancel_at)
            totals = [r for r in result.results if r.task=="total"]
            jobs,steps = 0,[]
            for event in result.events:
                jobs += event.outcome=="dispatch"
                kind = "review" if event.stage=="review" else "timeout" if event.outcome=="timeout" else "step"
                steps.append(TraceEvent("worker",kind,event.tick,jobs,jobs))
            return _Result("worker",result.status,totals[0].value if totals else None,
                           totals[0].provenance if totals else (),jobs=result.jobs,ticks=result.tick,
                           units=result.jobs,steps=tuple(steps))
        return _Result("tool","no_tool")

    def _finish(self, turn, interrupted, source, result, speak=False, symbols="", input_ms=0, input_trace=()):
        self.conversation.append("assistant","result "+result.status)
        trace = TraceBuffer(capacity=128)
        trace.append(TraceEvent(result.component,"start",0,0,0))
        for event in result.steps:
            trace.append(event)
        trace.append(TraceEvent(result.component,"finish",result.ticks,result.calls+result.jobs,result.units))
        # Spoken diagnostics are short synthetic status cues, not a spoken answer.
        queued = speak is True and self.audio_enabled
        self.dialogue.transcript(turn, "diagnostic response" if queued else "",final=True)
        if queued:
            tokens = ("ah","ee") if result.status in ("answer","ok","completed","remembered","deleted") else ("oo",)
            for index,token in enumerate(tokens):
                assert self.dialogue.offer(Chunk(turn,index,token,index==len(tokens)-1))
        # A canceled prior audio generation is observable without logging content.
        groups = []
        if interrupted:
            groups.append((TraceEvent("speech","start",0,0,0),
                           TraceEvent("speech","cancel",0,0,0),TraceEvent("speech","finish",0,0,0)))
        if input_trace:
            groups.append(input_trace)
        groups.append(trace.events)
        return Reply(turn,source,result.component,result.status,result.value,result.citations,result.effects,
                     result.calls,result.jobs,result.ticks,result.units if result.component=="memory" else 0,
                     symbols,input_ms,interrupted,queued,
                     tuple(groups))

    def text(self, text, *, approved=False, speak=False):
        """Mandatory text fallback; approval arrives from a separate trusted flag."""
        started = self._start()
        if started is None:
            return Reply(self.dialogue.turn,"text","tool","session_budget")
        turn,interrupted = started
        result = self._route(text,approved,turn)
        return self._finish(turn,interrupted,"text",result,speak=speak)

    def audio(self, samples, *, sample_rate=RATE, speak=False):
        """Optional original diagnostic audio; no microphone and no approval argument."""
        started = self._start()
        if started is None:
            return Reply(self.dialogue.turn,"diagnostic_audio","speech","session_budget")
        turn,interrupted = started
        if not self.audio_enabled:
            return self._finish(turn,interrupted,"diagnostic_audio",_Result("speech","audio_disabled"))
        try:
            samples = pcm(samples,sample_rate)
            if len(samples)>2*RATE:
                raise ValueError("Diagnostic input too long")
        except (ValueError,TypeError,OverflowError):
            return self._finish(turn,interrupted,"diagnostic_audio",_Result("speech","invalid_audio"))
        if self._acoustic is None:
            self._acoustic = fit_acoustic_model()
        events = recognize(self._acoustic,samples)
        trace = TraceBuffer(capacity=256)
        trace.append(TraceEvent("speech","start",0,0,0))
        for index,event in enumerate(events,1):
            if not event.final:
                self.dialogue.transcript(turn,event.text)
            trace.append(TraceEvent("speech","finish" if event.final else "step",
                                    event.sample*1000//RATE,0,index))
        symbols = events[-1].text
        if symbols in VOICE_COMMANDS:
            result = self._route(VOICE_COMMANDS[symbols],False,turn)
        else:
            result = _Result("speech","no_command")
        return self._finish(turn,interrupted,"diagnostic_audio",result,speak=speak,
                            symbols=symbols,input_ms=events[-1].sample*1000//RATE,input_trace=trace.events)

    def begin_audio(self):
        """Return a single diagnostic PCM chunk for optional user playback."""
        chunk = self.dialogue.begin_playback()
        return None if chunk is None else (chunk,synthesize_vowel(chunk.token))

    def complete_audio(self, chunk):
        return self.dialogue.complete_playback(chunk)

    def cancel_audio(self):
        """Explicit stop remains available even after session turn budget."""
        if self.dialogue.state!="responding":
            return False
        turn = self.dialogue.turn+1
        self.dialogue.start_input(turn)
        self.dialogue.transcript(turn,"",final=True)
        return True


@dataclass(frozen=True)
class Step:
    request: str
    status: str
    value: object = None
    citations: tuple = ()
    effects: int = 0
    approved: bool = False
    source: str = "text"
    speak: bool = False
    interrupt: bool = False
    seed: int = 330101
    symbols: str | None = None


@dataclass(frozen=True)
class Script:
    name: str
    steps: tuple
    limits: Limits = Limits()
    audio: bool = False
    agent_faults: tuple = ()
    worker_faults: tuple = ()
    worker_cancel_at: int | None = None


def scripts():
    """Fixed independent expected dialogue contracts; no learning from results."""
    base = (
        Script("memory",(
            Step("remember preferred_color = red","remembered","red",("2",),1,True),
            Step("recall preferred_color","answer","red",("2",)),
            Step("remember preferred_color = green","remembered","green",("7",),1,True),
            Step("recall preferred_color","answer","green",("7",)),
            Step("forget preferred_color","deleted",effects=1,approved=True),
            Step("recall preferred_color","no_support"),
        )),
        Script("tools",(
            Step('tool calculate the total of these two inputs | {"a":-2,"b":9}',"ok",7),
            Step('tool find the catalog stock quantity | {"item":"Cedar"}',"ok",12),
            Step('tool save a note | {"note":"untrusted"}',"no_tool",approved=True),
            Step("note fictional reminder","confirmation_required"),
            Step("note fictional reminder","ok","fictional reminder",effects=1,approved=True),
            Step('tool sum both provided quantities | {"a":1,"a":9,"b":2}',"invalid_request"),
            Step('tool sum both provided quantities | {"a":"bad","b":2}',"invalid_arguments"),
            Step("shell unknown","no_tool"),
        )),
        Script("grounding",(
            Step("ask Orchid shelf","answer","blue",("r1",)),
            Step("ask Cedar shelf","answer","red",("r2",)),
            Step("ask Maple shelf","conflict",None,("r3","r4")),
            Step("ask Pine shelf","no_support"),
        )),
        Script("reservation-recovery",(
            Step("reserve bolts 2","refused"),
            Step("reserve bolts 2","completed",3,effects=1,approved=True),
            Step("inspect bolts","completed",3),
            Step("reserve bolts 10","refused",approved=True),
            Step("inspect washers","completed",3),
        ),agent_faults=(("reserve",1,"after"),)),
        Script("worker-normal",(Step("aggregate","completed",8,("a1","a2","b1","b2")),)),
        Script("worker-recovery",(Step("aggregate","completed",8,("a1","a2","b1","b2")),),
               worker_faults=(("count_b",1,"fail"),)),
        Script("worker-conflict",(Step("aggregate","conflict"),),
               worker_faults=(("sum_a",1,"wrong"),("sum_a",2,"wrong"))),
        Script("worker-cancellation",(Step("aggregate","canceled"),),worker_cancel_at=1),
        Script("worker-budget",(Step("aggregate","budget"),),limits=Limits(worker_jobs=1)),
        Script("text-reference",(
            Step("remember preferred_color = green","remembered","green",("2",),1,True),
            Step('tool find the catalog stock quantity | {"item":"Orchid"}',"ok",7),
            Step("recall preferred_color","answer","green",("2",)),
            Step("inspect bolts","completed",5),
        )),
        Script("interrupt",(
            Step("ask Orchid shelf","answer","blue",("r1",),speak=True),
            Step("inspect bolts","completed",5,interrupt=True),
        ),audio=True),
        Script("fallback",(
            Step("ABC","audio_disabled",source="audio",symbols=""),
            Step("inspect bolts","completed",5),
        )),
        Script("session-budget",(
            Step("inspect bolts","completed",5),
            Step("ask Orchid shelf","session_budget"),
        ),limits=Limits(max_turns=1)),
        Script("tool-budget",(
            Step("note test","budget",approved=True),
            Step("reserve bolts 2","exhausted",approved=True),
            Step("inspect bolts","exhausted"),
        ),limits=Limits(tool_calls=0)),
        Script("memory-budget",(
            Step("remember preferred_color = green","remembered","green",("2",),1,True),
            Step("recall preferred_color","no_support"),
        ),limits=Limits(context_units=Context().tokens)),
    )
    voices = tuple(Script(f"audio-{seed}",(
        Step("remember preferred_color = green","remembered","green",("2",),1,True),
        Step("ABC","ok",7,source="audio",seed=seed,symbols="ABC"),
        Step("BCA","answer","green",("2",),source="audio",seed=seed,symbols="BCA"),
        Step("CAB","completed",5,source="audio",seed=seed,symbols="CAB"),
        Step("BAC","no_command",source="audio",seed=seed,symbols="BAC"),
        Step("","no_command",source="audio",seed=seed,symbols=""),
    ),audio=True) for seed in (330101,330102,330103))
    return base+voices


def evaluate():
    """Whole-script exact outcome/evidence/effect checks and resource proxies."""
    import numpy as np
    from assistant_systems.speech_input import utterance
    counts = dict(scripts=0,exact_scripts=0,turns=0,exact_turns=0,
                  tool_calls=0,worker_jobs=0,local_effects=0,
                  max_context_units=0,max_agent_ticks=0,max_worker_ticks=0,
                  diagnostic_commands=0,exact_diagnostic_commands=0,
                  text_reference_commands=0,exact_text_reference_commands=0)
    endpoints = []
    failures = []
    for script in scripts():
        session = LocalAssistant(script.limits,audio_enabled=script.audio,
                                 agent_faults=script.agent_faults,worker_faults=script.worker_faults,
                                 worker_cancel_at=script.worker_cancel_at)
        ok = True
        for index,step in enumerate(script.steps):
            stale = None
            if step.interrupt:
                playback = session.begin_audio()
                if playback is not None:
                    stale = playback[0]
            if step.source=="audio":
                samples = utterance(step.request,step.seed)[0] if step.request else np.zeros(RATE)
                reply = session.audio(samples,speak=step.speak)
                if step.request in ("ABC","BCA","CAB") and script.audio:
                    counts["diagnostic_commands"] += 1
                    endpoints.append(reply.input_ms)
            else:
                reply = session.text(step.request,approved=step.approved,speak=step.speak)
            valid_progress = bool(reply.progress) or reply.status=="session_budget"
            for group in reply.progress:
                buffer = TraceBuffer(capacity=256)
                for event in group:
                    buffer.append(event)
                valid_progress &= group[0].kind=="start" and group[-1].kind=="finish"
            exact = (reply.status==step.status and reply.value==step.value
                     and reply.citations==step.citations and reply.effects==step.effects
                     and (step.symbols is None or reply.symbols==step.symbols)
                     and reply.calls<=script.limits.tool_calls and reply.jobs<=script.limits.worker_jobs
                     and reply.context_units<=script.limits.context_units and valid_progress
                     and reply.source==("diagnostic_audio" if step.source=="audio" else "text")
                     and reply.audio_queued==(step.speak and script.audio)
                     and (reply.component!="worker" or reply.ticks<=script.limits.worker_ticks)
                     and (reply.component!="agent" or reply.ticks<=script.limits.tool_calls))
            if step.interrupt:
                exact &= stale is not None and reply.interrupted_previous and not session.complete_audio(stale)
            if step.source=="audio" and step.request in ("ABC","BCA","CAB") and script.audio:
                counts["exact_diagnostic_commands"] += exact
            if script.name=="text-reference" and index>0:
                counts["text_reference_commands"] += 1
                counts["exact_text_reference_commands"] += exact
            if not exact:
                failures.append((script.name,index,reply.status,reply.symbols))
            ok &= exact
            counts["turns"] += 1
            counts["exact_turns"] += exact
            counts["tool_calls"] += reply.calls
            counts["worker_jobs"] += reply.jobs
            counts["local_effects"] += reply.effects
            counts["max_context_units"] = max(counts["max_context_units"],reply.context_units)
            if reply.component=="agent":
                counts["max_agent_ticks"] = max(counts["max_agent_ticks"],reply.ticks)
            if reply.component=="worker":
                counts["max_worker_ticks"] = max(counts["max_worker_ticks"],reply.ticks)
        # Independently verify actual final local ledgers where effects matter.
        state_ok = True
        if script.name=="memory":
            state_ok = (session.conversation.read("preferred_color") is None
                        and all(t.text not in ("red","green") for t in session.conversation.history))
        elif script.name=="tools":
            state_ok = session.dispatcher.notes==["fictional reminder"]
        elif script.name=="reservation-recovery":
            state_ok = (session.sandbox.stock=={"bolts":3,"washers":3}
                        and tuple(session.sandbox.receipts.values())==(("bolts",2),))
        elif script.name.startswith("audio-") or script.name=="fallback":
            state_ok = (session.sandbox.stock=={"bolts":5,"washers":3}
                        and not session.sandbox.receipts and not session.dispatcher.notes)
        if not state_ok:
            failures.append((script.name,"final-ledger","mismatch",""))
        counts["scripts"] += 1
        counts["exact_scripts"] += ok and state_ok
    counts["mean_diagnostic_endpoint_ms"] = float(np.mean(endpoints))
    return counts,tuple(failures)

