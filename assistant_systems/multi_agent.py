"""Deterministic coordinator/worker simulation; no external agents or actions."""
from dataclasses import dataclass
import heapq


POLICIES = ("single", "specialist_sequential", "specialist_parallel", "reviewed_parallel")
OPS = frozenset(("sum", "count_positive", "combine"))
CAPABILITIES = {"generalist": OPS, "summer": frozenset(("sum",)),
                "counter": frozenset(("count_positive",)),
                "combiner": frozenset(("combine",)), "reviewer": OPS}
SPECIALISTS = {"sum": "summer", "count_positive": "counter", "combine": "combiner"}


@dataclass(frozen=True)
class Task:
    name: str
    operation: str
    sources: tuple = ()
    dependencies: tuple = ()


def decompose(records):
    """Two independent record groups, then a dependent aggregation."""
    if (not 2 <= len(records) <= 20
            or any(not isinstance(k, str) or k[:1] not in ("a", "b")
                   or type(v) is not int for k, v in records.items())):
        raise ValueError("Expected 2–20 integer records with a/b IDs")
    a = tuple(sorted(k for k in records if k.startswith("a")))
    b = tuple(sorted(k for k in records if k.startswith("b")))
    if not a or not b:
        raise ValueError("Both groups required")
    return (Task("sum_a", "sum", a), Task("count_b", "count_positive", b),
            Task("total", "combine", dependencies=("sum_a", "count_b")))


def validate_graph(tasks):
    """Reject missing dependencies, repeated names and cycles."""
    index = {t.name: t for t in tasks}
    if len(index) != len(tasks) or any(t.operation not in OPS for t in tasks):
        raise ValueError("Invalid task graph")
    visiting, done = set(), set()
    def visit(name):
        if name in visiting or name not in index:
            raise ValueError("Cycle or unknown dependency")
        if name in done:
            return
        visiting.add(name)
        for dependency in index[name].dependencies:
            visit(dependency)
        visiting.remove(name)
        done.add(name)
    for name in index:
        visit(name)


@dataclass(frozen=True)
class Grant:
    path: tuple
    operations: frozenset
    sources: frozenset


def delegate(parent, worker, operation, sources):
    """Attenuate authority at each edge; worker capabilities cannot add rights."""
    requested = frozenset(sources)
    if (worker not in CAPABILITIES or worker in parent.path
            or len(parent.path) >= 4 or operation not in parent.operations
            or operation not in CAPABILITIES[worker] or not requested <= parent.sources):
        raise ValueError("Delegation not permitted")
    return Grant(parent.path+(worker,), frozenset((operation,)), requested)


@dataclass(frozen=True)
class Result:
    task: str
    attempt: int
    worker: str
    value: int
    provenance: tuple


@dataclass(frozen=True)
class Handoff:
    task: Task
    attempt: int
    grant: Grant
    evidence: tuple
    dependencies: tuple


def make_handoff(task, attempt, worker, parent, records, accepted):
    """Each worker sees only its raw subset or necessary dependency results."""
    grant = delegate(parent, worker, task.operation, task.sources)
    evidence = tuple((key, records[key]) for key in task.sources)
    dependencies = tuple(accepted[key] for key in task.dependencies)
    return Handoff(task, attempt, grant, evidence, dependencies)


def provenance(handoff):
    return tuple(sorted({k for k, _ in handoff.evidence}
                        | {k for result in handoff.dependencies for k in result.provenance}))


def compute(handoff, wrong=False):
    """Worker and reviewer use different arithmetic implementations."""
    task = handoff.task
    worker = handoff.grant.path[-1]
    if (worker not in CAPABILITIES or task.operation not in CAPABILITIES[worker]
            or handoff.grant.operations != frozenset((task.operation,))
            or frozenset(k for k, _ in handoff.evidence) != handoff.grant.sources
            or tuple(k for k, _ in handoff.evidence) != task.sources
            or tuple(r.task for r in handoff.dependencies) != task.dependencies):
        raise ValueError("Handoff outside grant")
    values = [v for _, v in handoff.evidence]
    if task.operation == "combine":
        values = [r.value for r in handoff.dependencies]
    if worker == "reviewer":
        value = 0
        for v in values:
            value += int(v > 0) if task.operation == "count_positive" else v
    elif task.operation == "count_positive":
        value = len([v for v in values if v > 0])
    else:
        value = sum(values)
    return Result(task.name, handoff.attempt, worker, value+int(wrong), provenance(handoff))


class Ledger:
    """Write-once shared result slots; duplicate delivery is a no-op."""
    def __init__(self):
        self.results = {}
        self.closed = False

    def accept(self, handoff, result):
        if self.closed:
            return "closed"
        if (result.task != handoff.task.name or result.attempt != handoff.attempt
                or result.worker != handoff.grant.path[-1]
                or type(result.value) is not int or result.provenance != provenance(handoff)):
            return "invalid"
        previous = self.results.get(result.task)
        if previous is not None:
            return "duplicate" if previous == result else "conflict"
        self.results[result.task] = result
        return "accepted"


@dataclass(frozen=True)
class Event:
    tick: int
    task: str
    stage: str
    worker: str
    outcome: str


@dataclass(frozen=True)
class Outcome:
    status: str
    tick: int
    jobs: int
    repeated_jobs: int
    results: tuple
    events: tuple


def coordinate(records, policy="reviewed_parallel", faults=(), max_jobs=16,
               max_ticks=40, max_attempts=2, cancel_at=None):
    """Virtual-time event scheduler with 1 or 2 slots; no actual concurrency.

    Faults: (task name, primary attempt, "wrong"/"fail"/"timeout").
    A timeout occupies six simulated ticks. Review jobs are independent
    deterministic arithmetic, not assumed to be infallible outside this lab.
    """
    if (policy not in POLICIES or type(max_jobs) is not int or not 0 <= max_jobs <= 64
            or type(max_ticks) is not int or not 0 <= max_ticks <= 100
            or type(max_attempts) is not int or not 1 <= max_attempts <= 3
            or (cancel_at is not None and (type(cancel_at) is not int or cancel_at < 0))):
        raise ValueError("Invalid policy or budget")
    tasks = decompose(records)
    validate_graph(tasks)
    parent = Grant(("coordinator",), OPS, frozenset(records))
    slots = 2 if policy.endswith("parallel") else 1
    review = policy == "reviewed_parallel"
    fault_map = {(name, attempt): mode for name, attempt, mode in faults}
    ledger = Ledger()
    ready = [(t, 1, None, None) for t in tasks if not t.dependencies]
    scheduled = {t.name for t in tasks if not t.dependencies}
    running = []
    events = []
    tick = jobs = repeats = 0
    dispatched = set()

    def outcome(status):
        ledger.closed = True
        return Outcome(status, tick, jobs, repeats, tuple(ledger.results.values()), tuple(events))

    while True:
        if cancel_at is not None and tick >= cancel_at:
            return outcome("canceled")
        if len(ledger.results) == len(tasks):
            return outcome("completed")
        while ready and len(running) < slots:
            if jobs >= max_jobs:
                # Existing jobs can still finish; do not overspend or discard
                # a successful result until the budget actually blocks progress.
                break
            task, attempt, primary_handoff, primary_result = ready.pop(0)
            reviewing = primary_result is not None
            worker = ("reviewer" if reviewing else "generalist" if policy == "single"
                      else SPECIALISTS[task.operation])
            h = make_handoff(task, attempt, worker, parent, records, ledger.results)
            mode = None if reviewing else fault_map.get((task.name, attempt))
            duration = 1 if reviewing else 4 if policy == "single" else 2
            if mode == "timeout":
                duration = 6
            jobs += 1
            repeats += task.name in dispatched
            dispatched.add(task.name)
            stage = "review" if reviewing else "primary"
            events.append(Event(tick, task.name, stage, worker, "dispatch"))
            # Sequence number breaks ties deterministically.
            heapq.heappush(running, (tick+duration, jobs, h, mode, primary_handoff, primary_result))
        if not running:
            return outcome("budget" if ready else "blocked")
        finish = running[0][0]
        if cancel_at is not None and cancel_at <= min(finish, max_ticks):
            tick = cancel_at
            return outcome("canceled")
        if finish > max_ticks:
            tick = max_ticks
            return outcome("timeout")
        tick, _, h, mode, primary_handoff, primary_result = heapq.heappop(running)
        task, attempt = h.task, h.attempt
        worker = h.grant.path[-1]
        if mode in ("fail", "timeout"):
            events.append(Event(tick, task.name, "primary", worker, mode))
            if attempt >= max_attempts:
                return outcome("failed")
            ready.append((task, attempt+1, None, None))
            continue
        result = compute(h, wrong=mode == "wrong")
        if primary_result is not None:
            if result.value != primary_result.value or result.provenance != primary_result.provenance:
                events.append(Event(tick, task.name, "review", worker, "disagreement"))
                if attempt >= max_attempts:
                    return outcome("conflict")
                ready.append((task, attempt+1, None, None))
                continue
            events.append(Event(tick, task.name, "review", worker, "agree"))
            accepted = ledger.accept(primary_handoff, primary_result)
        elif review:
            events.append(Event(tick, task.name, "primary", worker, "candidate"))
            ready.append((task, attempt, h, result))
            continue
        else:
            accepted = ledger.accept(h, result)
        events.append(Event(tick, task.name, "aggregate", worker, accepted))
        if accepted != "accepted":
            return outcome("conflict")
        for dependent in tasks:
            if (dependent.name not in scheduled
                    and all(key in ledger.results for key in dependent.dependencies)):
                ready.append((dependent, 1, None, None))
                scheduled.add(dependent.name)


def evaluate():
    """Fixed 36-case suite per policy; expected values are independent of workers."""
    datasets = (
        {"a1": 3, "a2": 4, "b1": 0, "b2": 2},
        {"a1": -2, "a2": 8, "a3": 1, "b1": -1, "b2": 6},
        {"a1": 0, "a2": 9, "b1": -5, "b2": 0, "b3": 3},
        {"a1": -4, "a2": -2, "b1": 2, "b2": 7},
    )
    templates = (
        ((), 16, 40, None, "completed"),
        ((("sum_a",1,"wrong"),),16,40,None,"completed"),
        ((("total",1,"wrong"),),16,40,None,"completed"),
        ((("count_b",1,"fail"),),16,40,None,"completed"),
        ((("sum_a",1,"timeout"),),16,40,None,"completed"),
        ((("sum_a",1,"wrong"),("sum_a",2,"wrong")),16,40,None,"conflict"),
        ((),16,40,1,"canceled"),
        ((),1,40,None,"budget"),
        ((),16,1,None,"timeout"),
    )
    scores = {}
    for policy in POLICIES:
        exact = bounded = jobs = repeats = normal_ticks = wanted = complete = 0
        cases = 0
        for data in datasets:
            # Independent reference, not a worker/handoff result.
            sum_a = sum(v for k,v in data.items() if k.startswith("a"))
            count_b = sum(1 for k,v in data.items() if k.startswith("b") and v > 0)
            expected_results = {"sum_a": (sum_a, tuple(sorted(k for k in data if k.startswith("a")))),
                                "count_b": (count_b, tuple(sorted(k for k in data if k.startswith("b")))),
                                "total": (sum_a+count_b, tuple(sorted(data)))}
            for index,(faults,budget,deadline,cancel,expected) in enumerate(templates):
                result = coordinate(data,policy,faults,budget,deadline,cancel_at=cancel)
                totals = [r for r in result.results if r.task == "total"]
                correct_total = (len(result.results) == 3
                                 and {r.task:(r.value,r.provenance) for r in result.results} == expected_results)
                exact += (result.status == expected
                          and (correct_total if expected == "completed" else not totals))
                wanted += expected == "completed"
                complete += expected == "completed" and result.status == "completed" and correct_total
                bounded += result.jobs <= budget and result.tick <= deadline
                jobs += result.jobs
                repeats += result.repeated_jobs
                normal_ticks += result.tick if index == 0 else 0
                cases += 1
        scores[policy] = dict(exact=exact,cases=cases,completed=complete,
                              completion_cases=wanted,bounded=bounded,
                              jobs=jobs,repeated_jobs=repeats,
                              mean_normal_ticks=normal_ticks/len(datasets))
    return scores

