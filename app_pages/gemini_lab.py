"""Opt-in synthetic-data research page for the merged Gemini assessor."""
import os

import streamlit as st

from gemini_integration import (
    get_gemini_api_key,
    get_gemini_model,
    gemini_mode_enabled,
    load_gemini_research_data,
    run_linear_svc_fallback,
    run_gemini_with_fallback,
    sample_answer_for_question,
)


st.title("Gemini research lab")
st.write("Experiment with the optional Gemini semantic assessor alongside the existing tutor demo.")
st.warning(
    "Research prototype: the question bank, evidence contracts, and sample answers are synthetic drafts pending "
    "educator/SME review. Use only synthetic or anonymized test text. Submitting sends the selected question and "
    "answer to Google's Gemini API. The result is an uncalibrated candidate; it is not saved, shown as a grade, "
    "or used to update LinearSVC predictions or learner mastery."
)

if not gemini_mode_enabled():
    st.info(
        "Gemini is off by default. In the PowerShell window used to launch Streamlit, set "
        "GEMINI_SHADOW_MODE=true and GEMINI_SYNTHETIC_DATA_ONLY=true, then restart the app."
    )

try:
    questions, _, _, _ = load_gemini_research_data()
except (FileNotFoundError, ValueError) as exc:
    st.error(f"Gemini research materials could not be loaded: {exc}")
    st.stop()

question_ids = questions["question_id"].tolist()
selected_id = st.selectbox(
    "Research question (training split only)",
    question_ids,
    format_func=lambda qid: (
        f"{questions.loc[questions.question_id.eq(qid), 'concept_id'].iloc[0]} — "
        f"{questions.loc[questions.question_id.eq(qid), 'question_text'].iloc[0]}"
    ),
)
selected = questions.loc[questions["question_id"].eq(selected_id)].iloc[0]
st.markdown("**Reference question**")
st.write(selected["question_text"])
st.caption(f"Concept: {selected['concept_id']} · difficulty: {selected['difficulty']} · synthetic research bank")

sample = sample_answer_for_question(selected_id)
answer = st.text_area(
    "Synthetic test answer",
    value=sample,
    height=140,
    help="The prefilled sample comes from the synthetic training split. Do not enter real student data or personal information.",
    key="gemini_lab_answer",
)
confirmed = st.checkbox(
    "I confirm this is synthetic/anonymized test text with no personal information.",
    key="gemini_lab_privacy_confirmed",
)
api_key = get_gemini_api_key()
if not api_key:
    st.caption("Add GEMINI_API_KEY to .streamlit/secrets.toml (local and Git-ignored) to enable the call.")

with st.form("gemini_research_assessment_form"):
    model_name = st.text_input(
        "Gemini model",
        value=get_gemini_model(),
        help="Uses the merged source project's default model unless changed here.",
    )
    submitted = st.form_submit_button("Run Gemini research assessment", type="primary", disabled=not gemini_mode_enabled())

fallback_clicked = st.button(
    "Use LinearSVC instead",
    key="linear_svc_fallback",
    help="Run the existing tutor model without sending data to Gemini.",
)


def _save_linear_fallback(reason):
    try:
        fallback = run_linear_svc_fallback(selected_id, selected["question_text"], answer)
        st.session_state["gemini_lab_result"] = {
            "question_id": selected_id,
            "answer_digest": hashlib.sha256(answer.encode("utf-8")).hexdigest(),
            "provider": "linear_svc",
            "fallback_reason": reason,
            "result": fallback,
        }
        return True
    except Exception as exc:
        st.error(f"Gemini was unavailable and LinearSVC fallback also failed: {exc}")
        return False


import hashlib

if submitted:
    if not confirmed:
        st.error("Confirm that the answer is synthetic/anonymized before sending it to Gemini.")
    elif not answer.strip():
        st.error("Enter a test answer first.")
    elif not api_key:
        st.warning("Gemini API key is missing; continuing with the existing LinearSVC model.")
        _save_linear_fallback("Gemini API key is missing")
    else:
        try:
            outcome = run_gemini_with_fallback(
                selected_id, selected["question_text"], answer, api_key=api_key, model=model_name
            )
            if outcome["provider"] == "linear_svc":
                st.warning("Gemini is unavailable; continuing with the existing LinearSVC model.")
            st.session_state["gemini_lab_result"] = {
                "question_id": selected_id,
                "answer_digest": hashlib.sha256(answer.encode("utf-8")).hexdigest(),
                **outcome,
            }
        except Exception as exc:
            st.error(f"Gemini and LinearSVC could not process this check: {exc}")

if fallback_clicked:
    if not answer.strip():
        st.error("Enter a test answer first.")
    else:
        _save_linear_fallback("LinearSVC selected directly")

saved = st.session_state.get("gemini_lab_result")
answer_digest = hashlib.sha256(answer.encode("utf-8")).hexdigest()
if saved and saved.get("question_id") == selected_id and saved.get("answer_digest") == answer_digest:
    result = saved["result"]
    if saved.get("provider") == "linear_svc":
        st.subheader("LinearSVC fallback result")
        st.caption(f"Used because: {saved['fallback_reason']}. This is the existing tutor model's decision.")
        if result.get("review_reason"):
            st.metric("LinearSVC confidence", "Not reliable for this answer")
        else:
            st.metric("LinearSVC confidence", f"{result['confidence']:.1%}")
            st.caption(f"Decision threshold: {result['tau']:.0%}")
        if result["decision"] == "accept_correct":
            st.success("LinearSVC predicts that this answer is correct.")
        elif result["decision"] == "misconception_hint":
            st.warning(f"LinearSVC detected a possible misconception: {result['misconception'].replace('_', ' ')}.")
            st.markdown("**Try this hint:** " + result["hint"])
        else:
            st.info(result["student_message"])
        st.caption("This research fallback is not saved to student history or the teacher review queue.")
    elif result.get("available") is True and result.get("status") == "completed":
        st.subheader("Gemini candidate assessment")
        left, right = st.columns(2)
        left.metric("Correctness assessment", str(result.get("correctness", "unknown")).replace("_", " ").title())
        right.metric("Self-estimated confidence", f"{float(result.get('confidence', 0.0)):.0%}")
        st.caption("Gemini confidence is not calibrated and must not be compared numerically to LinearSVC confidence.")
        if result.get("feedback"):
            st.markdown("**Draft feedback**")
            st.write(result["feedback"])
        if result.get("key_points"):
            st.markdown("**Key-point coverage**")
            st.dataframe(result["key_points"], hide_index=True)
        candidates = result.get("misconception_candidates", [])
        if candidates:
            st.markdown("**Misconception candidates — pending human review**")
            st.dataframe(candidates, hide_index=True)
        else:
            st.info("No specific misconception candidate passed the response-evidence checks.")
        if result.get("follow_up_question"):
            st.markdown("**Suggested follow-up question (draft)**")
            st.write(result["follow_up_question"])
        st.caption(
            f"Status: {result.get('diagnosis_validation_status', 'unknown')} · "
            "The answer/result remain only in temporary Streamlit session memory; they are not written to the learner database, "
            "teacher queue, model metrics, or mastery."
        )
    else:
        st.error(f"Gemini returned no usable assessment (status: {result.get('status', 'unknown')}).")
