import os
import sys
import types

import gemini_integration as integration


def test_gemini_shadow_mode_requires_both_explicit_flags(monkeypatch):
    monkeypatch.delenv("GEMINI_SHADOW_MODE", raising=False)
    monkeypatch.delenv("GEMINI_SYNTHETIC_DATA_ONLY", raising=False)
    assert not integration.gemini_mode_enabled()

    monkeypatch.setenv("GEMINI_SHADOW_MODE", "true")
    assert not integration.gemini_mode_enabled()
    monkeypatch.setenv("GEMINI_SYNTHETIC_DATA_ONLY", "true")
    assert integration.gemini_mode_enabled()


def test_gemini_research_inputs_are_training_split_only_and_contracts_match():
    questions, responses, taxonomy, contracts = integration.load_gemini_research_data()
    assert not questions.empty
    assert set(questions["question_split"]) == {"train"}
    assert set(responses["split"]) <= {"train"}
    contract_ids = {item["misconception_id"] for item in contracts["contracts"]}
    assert contract_ids == set(taxonomy)
    assert len(taxonomy) == 12
    assert integration.sample_answer_for_question(questions.iloc[0]["question_id"])


def test_gemini_assessor_reuses_upstream_client(monkeypatch):
    monkeypatch.setenv("GEMINI_SHADOW_MODE", "true")
    monkeypatch.setenv("GEMINI_SYNTHETIC_DATA_ONLY", "true")
    calls = {}

    class FakeAnalyzer:
        def __init__(self):
            self.enabled = True
            calls["api_key_during_init"] = os.environ.get("GEMINI_API_KEY")
            calls["model_during_init"] = os.environ.get("GEMINI_MODEL")

        def analyze(self, **kwargs):
            calls.update(kwargs)
            return {"available": True, "status": "completed", "correctness": "correct"}

    module_name = "gemini_support.core.gemini_service_semantic_validation_candidate_v0_4_3"
    fake_module = types.ModuleType(module_name)
    fake_module.GeminiSemanticAnalyzer = FakeAnalyzer
    monkeypatch.setitem(sys.modules, module_name, fake_module)
    question_id = integration.load_gemini_research_data()[0].iloc[0]["question_id"]

    result = integration.run_gemini_assessment(
        question_id, "synthetic sample answer", api_key="fake-test-key", model="fake-model"
    )

    assert result["status"] == "completed"
    assert calls["question"]["question_id"] == question_id
    assert calls["student_answer"] == "synthetic sample answer"
    assert calls["evidence_contracts"]["status"] == "DRAFT_NOT_APPROVED_FOR_PRODUCTION"
    assert calls["api_key_during_init"] == "fake-test-key"
    assert os.environ.get("GEMINI_API_KEY") != "fake-test-key"


def test_gemini_research_page_loads_with_provider_disabled():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(integration.ROOT / "streamlit_app.py"), default_timeout=30)
    app.switch_page("app_pages/gemini_lab.py").run()
    assert not app.exception
    assert any("Gemini is off by default" in item.value for item in app.info)
