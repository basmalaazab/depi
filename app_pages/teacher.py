import pandas as pd
import streamlit as st

from demo_support import get_engine, get_learner_store, humanize_label, load_project_metrics

st.title("Teacher dashboard")
st.write("Review uncertain answers, save a final label and leave feedback for the student.")

metrics = load_project_metrics()
test = metrics["test"]
st.subheader("Model evaluation")
with st.container(horizontal=True):
    st.metric("Held-out test coverage", f"{test['coverage']:.1%}", border=True)
    st.metric("Sent to review in test", f"{test['review_rate']:.1%}", border=True)
    st.metric("False positives on correct answers", f"{test['false_positive']:.1%}", border=True)
    st.metric("False negatives on misconception answers", f"{test['false_negative']:.1%}", border=True)
st.caption(
    f"Recorded evaluation artifacts: {metrics['dataset_rows']:,} dataset rows and "
    f"{metrics['test_rows']:,} held-out test answers. These are offline test results, not live classroom accuracy."
)

with st.expander("Per-class test results"):
    by_class = metrics["per_class"].copy()
    by_class["class"] = by_class["cls"].map(humanize_label)
    st.bar_chart(by_class.set_index("class")["auto_pct"], y_label="Automatic decision rate")
    st.dataframe(
        by_class[["class", "n", "auto_n", "review_n", "auto_precision", "recall_strict"]],
        column_config={
            "n": st.column_config.NumberColumn("Test answers"),
            "auto_n": st.column_config.NumberColumn("Automatic decisions"),
            "review_n": st.column_config.NumberColumn("Sent to review"),
            "auto_precision": st.column_config.NumberColumn("Auto precision", format="percent"),
            "recall_strict": st.column_config.NumberColumn("Strict recall", format="percent"),
        },
        hide_index=True,
    )

engine = get_engine()
records = engine.reviews.list_all()
pending = [record for record in records if record["status"] == "pending"]
reviewed = [record for record in records if record["status"] == "reviewed"]
st.subheader("Live demo review queue")
with st.container(horizontal=True):
    st.metric("Waiting for review", len(pending), border=True)
    st.metric("Reviewed answers", len(reviewed), border=True)

if not pending:
    st.info("There are no answers waiting for review yet. Low-confidence student answers will appear here.")
else:
    classes = list(engine.teacher_labels)
    pending_by_id = {record["review_id"]: record for record in pending}
    selected_id = st.selectbox(
        "Choose an answer to review",
        options=list(pending_by_id),
        format_func=lambda rid: (
            f"{pending_by_id[rid].get('question_id', rid)} — "
            f"{humanize_label(pending_by_id[rid]['predicted_class'])} — "
            f"{pending_by_id[rid]['confidence']:.0%} confidence"
        ),
        key="selected_review_id",
    )
    record = pending_by_id[selected_id]
    with st.container(border=True):
        st.markdown("**Question**")
        st.write(record.get("question") or "Question text was not saved for this older record.")
        st.caption(f"Demo student ID: {record.get('student_id') or 'not recorded'}")
        st.markdown("**Student answer**")
        st.write(record["student_answer"])
        st.caption(
            f"Model prediction: {humanize_label(record['predicted_class'])} · "
            f"Confidence: {record['confidence']:.1%} · "
            f"Submitted: {record['created_at']}"
        )

    with st.form("teacher_review_form", border=True):
        final_label = st.selectbox(
            "Final label",
            options=classes,
            index=None,
            placeholder="Choose the final label",
            format_func=humanize_label,
            help="Choose the label that best matches the answer. Use Incorrect when the answer is wrong but does not fit a listed misconception. The model's guess is not pre-selected.",
            key="review_final_label",
        )
        reviewer = st.text_input("Teacher name (optional)", max_chars=80, key="reviewer_name")
        feedback = st.text_area("Feedback for the student (optional)", height=100, key="teacher_feedback")
        save = st.form_submit_button("Save teacher review", type="primary", icon=":material/save:", key="save_teacher_review")

    if save and final_label is None:
        st.error("Please choose a final label before saving. The model's guess is not applied automatically.")
    elif save:
        try:
            resolved = engine.apply_review(
                selected_id,
                final_label,
                reviewer_id=reviewer.strip() or None,
                reviewer_feedback=feedback.strip() or None,
            )
            get_learner_store().apply_teacher_review(resolved)
            st.success(f"Review saved with final label: {humanize_label(resolved['final_label'])}.")
            st.rerun()
        except (KeyError, ValueError) as exc:
            st.error(f"This review could not be saved: {exc}")

if reviewed:
    with st.expander("Recently saved teacher reviews"):
        history = pd.DataFrame(reviewed).sort_values("reviewed_at", ascending=False)
        history["predicted_class"] = history["predicted_class"].map(humanize_label)
        history["final_label"] = history["final_label"].map(humanize_label)
        st.dataframe(
            history[["reviewed_at", "student_id", "question", "student_answer", "predicted_class", "final_label", "reviewer_id", "reviewer_feedback"]],
            column_config={"reviewed_at": st.column_config.DatetimeColumn("Reviewed (UTC)")},
            hide_index=True,
        )

st.caption("Human labels are saved separately from model predictions and are not automatically used to retrain the model.")
