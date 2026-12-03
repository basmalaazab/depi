from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research_v0_3" / "data"


def test_research_dataset_is_kept_separate_and_reports_source_counts():
    responses = pd.read_csv(RESEARCH / "processed" / "responses_master.csv", usecols=["response_id", "response_origin", "review_status"])
    questions = pd.read_csv(RESEARCH / "processed" / "questions.csv", usecols=["question_id", "concept_id"])
    labels = pd.read_csv(RESEARCH / "processed" / "misconceptions.csv", usecols=["misconception_id"])

    assert len(responses) == 6600
    assert questions.question_id.nunique() == 160
    assert questions.concept_id.nunique() == 4
    assert labels.misconception_id.nunique() == 12
    assert set(responses.response_origin.unique()) == {"synthetic_procedural"}
    assert set(responses.review_status.unique()) == {"pending_human_review"}
    assert (ROOT / "results" / "calibrated_model.joblib").is_file()


def test_existing_model_artifact_bytes_match_the_original_project():
    original = ROOT.parent / "adaptive_tutor_final" / "results" / "calibrated_model.joblib"
    merged = ROOT / "results" / "calibrated_model.joblib"
    assert original.is_file()
    assert original.read_bytes() == merged.read_bytes()


def test_streamlit_dataset_lab_renders_actual_research_data():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=30)
    app.switch_page("app_pages/dataset_lab.py").run()

    assert not app.exception
    assert "Dataset lab" in [item.value for item in app.title]
    assert "6,600" in [item.value for item in app.metric]
    assert any("synthetic" in item.value.lower() for item in app.warning)
