from dataclasses import replace

from language_models.retrieval import Record, Question, TfidfIndex, build_context, grounded_answer


def test_stable_ties_zero_overlap_and_citation_context():
    records = [Record("b", "Lumen", "hours", "nine"),
               Record("a", "Lumen", "hours", "nine")]
    index = TfidfIndex(records)
    assert [r.source_id for r, _ in index.retrieve("Lumen hours", k=2)] == ["a", "b"]
    assert index.retrieve("qzxv") == []
    matches = [r for r, _ in index.retrieve("Lumen hours", k=1)]
    assert build_context(matches) == "[a] Lumen hours: nine."
    assert "qzxv" not in index.vectorizer.vocabulary_


def test_conflict_abstain_and_distractor_not_answer():
    q = Question("Lumen hours", "Lumen", "hours")
    a = Record("a", "Lumen", "hours", "nine")
    b = Record("b", "Lumen", "hours", "seven")
    distractor = Record("c", "Lumen", "fee", "five")
    answer = grounded_answer(q, [distractor, a])
    assert answer.status == "answer" and answer.value == "nine" and answer.citations == ("a",)
    conflict = grounded_answer(q, [b, a])
    assert conflict.status == "conflict" and conflict.value is None and conflict.citations == ("a", "b")
    assert grounded_answer(q, [distractor]).status == "no_support"


def test_updated_source_changes_generated_answer_without_model_change():
    q = Question("Lumen hours", "Lumen", "hours")
    old = Record("a", "Lumen", "hours", "nine")
    for record, expected in [(old, "nine"), (replace(old, value="ten"), "ten")]:
        matches = [r for r, _ in TfidfIndex([record]).retrieve(q.text)]
        answer = grounded_answer(q, matches)
        assert answer.value == expected and answer.citations == ("a",)
        assert expected in answer.text
