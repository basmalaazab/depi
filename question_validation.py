"""Deterministic quality gates for candidate and reviewed question-bank content.

These checks validate structure and internal consistency; they do not prove
pedagogical correctness. New/generated content still requires human approval.
"""
import json
import re


def normalize_text(value):
    return " ".join(re.findall(r"\w+", str(value or "").casefold(), flags=re.UNICODE))


def validate_question(item, existing_questions=None):
    """Return actionable validation errors for one question-bank record."""
    errors = []
    question_id = str(item.get("question_id", "")).strip()
    concept = str(item.get("concept", "")).strip()
    prompt = " ".join(str(item.get("question", "")).split())
    answer = " ".join(str(item.get("correct_answer", "")).split())
    question_type = str(item.get("question_type", "written")).strip().casefold()
    options = item.get("answer_options") or []
    correct_option = str(item.get("correct_option") or "").strip().upper()

    if not question_id:
        errors.append("question_id is required")
    if not concept:
        errors.append("concept is required")
    if not prompt:
        errors.append("question text is required")
    if not answer:
        errors.append("correct_answer is required")
    if prompt and re.search(r"\[(?:insert|add|placeholder|topic|concept)\]", prompt, re.I):
        errors.append("question contains an unresolved placeholder")
    if question_type not in {"written", "mcq"}:
        errors.append("question_type must be written or mcq")

    if question_type == "mcq":
        if not isinstance(options, list) or not 2 <= len(options) <= 6:
            errors.append("MCQ must contain between 2 and 6 options")
            options = []
        cleaned = [" ".join(str(option).split()) for option in options]
        if any(not option for option in cleaned):
            errors.append("MCQ options must not be empty")
        normalized = [normalize_text(option) for option in cleaned]
        if len(set(normalized)) != len(normalized):
            errors.append("MCQ options must be distinct after normalization")
        keys = [chr(ord("A") + index) for index in range(len(cleaned))]
        if correct_option not in keys:
            errors.append(f"correct_option must be one of {keys}")
        elif normalize_text(answer) != normalize_text(cleaned[keys.index(correct_option)]):
            errors.append("correct_answer must match the selected correct_option text")
    elif question_type == "written":
        if options or correct_option:
            errors.append("written questions must not contain MCQ options or a correct_option")

    if existing_questions:
        current = normalize_text(prompt)
        for other in existing_questions:
            if str(other.get("question_id", "")) == question_id:
                continue
            if current and current == normalize_text(other.get("question", "")):
                errors.append(
                    f"question duplicates prompt for question_id {other.get('question_id', 'unknown')}"
                )
                break

    return errors


def validate_generated_payload(payload, existing_questions=None):
    """Validate a generated question or a list of questions before teacher review."""
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError as exc:
            return {"valid": False, "errors": [f"generated payload is not valid JSON: {exc.msg}"]}
    if isinstance(payload, dict):
        items = [payload]
    elif isinstance(payload, list):
        items = payload
    else:
        return {"valid": False, "errors": ["generated payload must be an object or list of objects"]}

    if not items or not all(isinstance(item, dict) for item in items):
        return {"valid": False, "errors": ["generated payload must contain question objects"]}

    errors = []
    seen_ids, seen_prompts = set(), set()
    for index, item in enumerate(items):
        prefix = f"item {index + 1}: "
        errors.extend(prefix + error for error in validate_question(item, existing_questions))
        qid = str(item.get("question_id", "")).strip()
        prompt = normalize_text(item.get("question", ""))
        if qid and qid in seen_ids:
            errors.append(prefix + f"duplicate question_id {qid}")
        if prompt and prompt in seen_prompts:
            errors.append(prefix + "duplicate prompt within generated batch")
        if qid:
            seen_ids.add(qid)
        if prompt:
            seen_prompts.add(prompt)

    return {
        "valid": not errors,
        "errors": errors,
        "requires_human_review": True,
        "approval_status": "pending_teacher_review",
    }
