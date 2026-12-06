"""Shared, versionable input construction for question-aware diagnosis.

Only fields present in the active dataset are used. Previous-attempt features are
intentionally omitted until a reviewed interaction-history dataset is available.
"""
import pandas as pd


def compose_contextual_text(answer, question="", concept=""):
    """Serialize answer + question + concept with stable field boundaries."""
    values = {
        "concept": str(concept or "").strip(),
        "question": str(question or "").strip(),
        "student_answer": str(answer or "").strip(),
    }
    return (
        f"concept: {values['concept']} "
        f"question: {values['question']} "
        f"student answer: {values['student_answer']}"
    )


def contextual_inputs(frame):
    """Build one contextual model input per row; fail rather than silently drop context."""
    required = {"student_answer", "question", "concept"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"contextual diagnosis data is missing fields: {sorted(missing)}")
    if frame[list(required)].fillna("").astype(str).apply(lambda col: col.str.strip().eq("")).any().any():
        raise ValueError("contextual diagnosis requires non-empty answer, question and concept for every row")
    return [
        compose_contextual_text(row.student_answer, row.question, row.concept)
        for row in frame.itertuples(index=False)
    ]
