"""Transparent local retrieval and evidence-conditioned toy text generation."""

from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass(frozen=True)
class Record:
    source_id: str
    subject: str
    field: str
    value: str
    note: str = ""

    @property
    def text(self):
        return f"{self.subject} {self.field}: {self.value}. {self.note}".strip()


@dataclass(frozen=True)
class Question:
    text: str
    subject: str
    field: str


@dataclass(frozen=True)
class Answer:
    status: str
    value: str | None
    citations: tuple[str, ...]
    text: str


class TfidfIndex:
    """Fit corpus only, rank by cosine score, break ties by source ID."""

    def __init__(self, records):
        self.records = tuple(records)
        ids = [record.source_id for record in self.records]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Require nonempty records with unique source IDs.")
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), norm="l2")
        self.matrix = self.vectorizer.fit_transform([r.text for r in self.records])

    def retrieve(self, query, k=2):
        """Return up to k positive-overlap matches as (record, cosine score)."""
        if not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError("k must be positive.")
        vector = self.vectorizer.transform([query])
        scores = (self.matrix @ vector.T).toarray().ravel()
        order = sorted((i for i in range(len(scores)) if scores[i] > 0),
                       key=lambda i: (-scores[i], self.records[i].source_id))
        return [(self.records[i], float(scores[i])) for i in order[:k]]


def build_context(records):
    """Format retrieved source text and stable citation IDs for inspection."""
    return "\n".join(f"[{r.source_id}] {r.text}" for r in records)


def grounded_answer(question, records):
    """Toy structured/extractive generator, not a neural language model.

    Only matching subject/field records are eligible; never invent values.
    Conflicting retrieved values trigger explicit abstention with citations.
    """
    matches = sorted((r for r in records if r.subject == question.subject and
                      r.field == question.field), key=lambda r: r.source_id)
    citations = tuple(r.source_id for r in matches)
    values = sorted({r.value for r in matches})
    if not values:
        return Answer("no_support", None, (), "No matching evidence; unable to answer.")
    refs = " ".join(f"[{i}]" for i in citations)
    if len(values) > 1:
        return Answer("conflict", None, citations, f"Conflicting evidence; unable to answer. {refs}")
    value = values[0]
    return Answer("answer", value, citations, f"{question.subject} {question.field}: {value}. {refs}")
