import pytest

from question_validation import validate_generated_payload, validate_question


def written(question_id="q1", **overrides):
    item = {
        "question_id": question_id,
        "concept": "CNN",
        "question": "What does MaxPooling do?",
        "correct_answer": "It downsamples the feature map.",
        "question_type": "written",
        "answer_options": [],
        "correct_option": None,
    }
    item.update(overrides)
    return item


def test_valid_written_question_passes_structural_validation():
    assert validate_question(written()) == []


def test_mcq_requires_distinct_options_and_matching_answer_key():
    item = written(
        question_type="mcq",
        answer_options=["Downsamples the feature map", "Downsamples the feature map", "Learns filters"],
        correct_option="A",
        correct_answer="Downsamples the feature map",
    )
    errors = validate_question(item)
    assert any("distinct" in error for error in errors)


def test_mcq_rejects_mismatched_answer_key():
    item = written(
        question_type="mcq",
        answer_options=["Learns filters", "Downsamples the feature map"],
        correct_option="A",
        correct_answer="Downsamples the feature map",
    )
    assert any("must match" in error for error in validate_question(item))


def test_written_question_rejects_mcq_fields():
    item = written(answer_options=["A", "B"], correct_option="A")
    assert any("written questions" in error for error in validate_question(item))


def test_duplicate_prompts_are_rejected_even_with_different_ids():
    item = written("q2")
    errors = validate_question(item, [written("q1")])
    assert any("duplicates prompt" in error for error in errors)


def test_generated_batch_is_marked_pending_human_review():
    result = validate_generated_payload([written("q1"), written("q2", question="Explain convolution.")])
    assert result["valid"] is True
    assert result["requires_human_review"] is True
    assert result["approval_status"] == "pending_teacher_review"


def test_generated_batch_rejects_duplicate_ids_and_invalid_json():
    result = validate_generated_payload([written("q1"), written("q1", question="Another prompt?")])
    assert result["valid"] is False
    assert any("duplicate question_id" in error for error in result["errors"])
    assert validate_generated_payload("{not-json")["valid"] is False
