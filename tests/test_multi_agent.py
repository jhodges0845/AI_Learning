from dataclasses import replace

import pytest

from assistant_systems.multi_agent import (
    OPS, Grant, Ledger, Task, compute, coordinate, decompose, delegate,
    evaluate, make_handoff, validate_graph,
)


DATA = {"a1": 3, "a2": 4, "b1": 0, "b2": 2}


def root_grant():
    return Grant(("coordinator",), OPS, frozenset(DATA))


def test_dependency_graph_and_circular_delegation():
    validate_graph(decompose(DATA))
    with pytest.raises(ValueError):
        validate_graph((Task("a","combine",dependencies=("b",)),
                        Task("b","combine",dependencies=("a",))))
    with pytest.raises(ValueError):
        validate_graph((Task("a","combine",dependencies=("absent",)),))
    a = delegate(root_grant(), "summer", "sum", ("a1",))
    assert a.sources == frozenset(("a1",)) and a.operations == frozenset(("sum",))
    for worker, operation, sources in (("summer","sum",("a1",)),
                                       ("generalist","count_positive",("a1",)),
                                       ("generalist","sum",("a1","b1"))):
        with pytest.raises(ValueError):
            delegate(a,worker,operation,sources)
    with pytest.raises(ValueError):
        delegate(root_grant(),"counter","sum",("a1",))


def test_handoffs_worker_context_isolation_and_provenance():
    a,b,total = decompose(DATA)
    ha = make_handoff(a,1,"summer",root_grant(),DATA,{})
    hb = make_handoff(b,1,"counter",root_grant(),DATA,{})
    assert ha.evidence == (("a1",3),("a2",4))
    assert hb.evidence == (("b1",0),("b2",2))
    assert ha.dependencies == hb.dependencies == ()
    ra,rb = compute(ha),compute(hb)
    ht = make_handoff(total,1,"combiner",root_grant(),DATA,{"sum_a":ra,"count_b":rb})
    assert ht.evidence == () and ht.grant.sources == frozenset()
    assert ht.dependencies == (ra,rb)
    r = compute(ht)
    assert r.value == 8 and r.provenance == tuple(sorted(DATA))
    with pytest.raises(ValueError):
        compute(replace(ha,evidence=ha.evidence+(("b1",0),)))


def test_shared_slot_duplicate_conflicting_edit_and_stale_after_close():
    a = decompose(DATA)[0]
    h = make_handoff(a,1,"summer",root_grant(),DATA,{})
    ledger = Ledger()
    r = compute(h)
    assert ledger.accept(h,r) == "accepted"
    assert ledger.accept(h,r) == "duplicate"
    assert ledger.accept(h,replace(r,value=100)) == "conflict"
    assert ledger.accept(h,replace(r,provenance=("b1",))) == "invalid"
    assert ledger.results == {"sum_a":r}
    ledger.closed = True
    assert ledger.accept(h,r) == "closed"


def test_normal_sequential_parallel_dependency_and_timing():
    single = coordinate(DATA,"single")
    sequential = coordinate(DATA,"specialist_sequential")
    parallel = coordinate(DATA,"specialist_parallel")
    reviewed = coordinate(DATA,"reviewed_parallel")
    assert [r.tick for r in (single,sequential,parallel,reviewed)] == [12,6,4,6]
    assert [r.jobs for r in (single,sequential,parallel,reviewed)] == [3,3,3,6]
    for r in (single,sequential,parallel,reviewed):
        assert r.status == "completed"
        assert r.results[-1].task == "total" and r.results[-1].value == 8
        dispatch = next(e.tick for e in r.events if e.task == "total" and e.outcome == "dispatch")
        assert all(e.tick <= dispatch for e in r.events
                   if e.task in ("sum_a","count_b") and e.outcome == "accepted")
    assert coordinate(DATA,"reviewed_parallel") == reviewed


def test_disagreement_recovery_and_persistent_conflict():
    wrong = (("sum_a",1,"wrong"),)
    unreviewed = coordinate(DATA,"specialist_parallel",wrong)
    reviewed = coordinate(DATA,"reviewed_parallel",wrong)
    assert unreviewed.status == "completed" and unreviewed.results[-1].value == 9
    assert reviewed.status == "completed" and reviewed.results[-1].value == 8
    assert any(e.outcome == "disagreement" for e in reviewed.events)
    failed = coordinate(DATA,"reviewed_parallel",wrong+(("sum_a",2,"wrong"),))
    assert failed.status == "conflict" and all(r.task != "total" for r in failed.results)


def test_failed_worker_timeout_and_retry_budget():
    for fault in ("fail","timeout"):
        result = coordinate(DATA,"reviewed_parallel",(("count_b",1,fault),))
        assert result.status == "completed" and result.results[-1].value == 8
        assert any(e.outcome == fault for e in result.events)
        failed = coordinate(DATA,"reviewed_parallel",(("count_b",1,fault),),max_attempts=1)
        assert failed.status == "failed" and all(r.task != "total" for r in failed.results)


def test_cancellation_and_resource_bounds():
    canceled = coordinate(DATA,cancel_at=1)
    assert canceled.status == "canceled" and canceled.tick == 1 and not canceled.results
    budget = coordinate(DATA,max_jobs=1)
    assert budget.status == "budget" and budget.jobs == 1 and len(budget.results) <= 1
    deadline = coordinate(DATA,max_ticks=1)
    assert deadline.status == "timeout" and deadline.tick == 1 and not deadline.results
    with pytest.raises(ValueError):
        coordinate(DATA,max_jobs=-1)


def test_fixed_suite_quality_and_tradeoffs():
    results = evaluate()
    assert results["reviewed_parallel"]["exact"] == 36
    assert results["reviewed_parallel"]["completed"] == 20
    assert results["single"]["exact"] < 36
    assert results["specialist_parallel"]["mean_normal_ticks"] < results["single"]["mean_normal_ticks"]
    assert results["reviewed_parallel"]["repeated_jobs"] > results["specialist_parallel"]["repeated_jobs"]
    assert all(v["bounded"] == v["cases"] == 36 for v in results.values())

