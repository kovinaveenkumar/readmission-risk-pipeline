import os

from src.summarize import summarize, template_summary

RECORD = {
    "n_prior_admissions_12m": 2,
    "is_emergency": 1,
    "n_comorbidities": 3,
    "n_medications": 9,
}


def test_template_summary_lists_risk_factors():
    text = template_summary(RECORD, 0.62)
    assert "62%" in text and "high" in text
    assert "emergency admission" in text
    assert "2 admission(s)" in text


def test_template_summary_handles_low_risk_record():
    text = template_summary({"n_prior_admissions_12m": 0, "is_emergency": 0}, 0.05)
    assert "lower" in text
    assert "no major risk factors" in text


def test_summarize_falls_back_without_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert summarize(RECORD, 0.62) == template_summary(RECORD, 0.62)


def test_summarize_falls_back_when_api_errors(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    def boom(*args, **kwargs):
        raise RuntimeError("network down")

    monkeypatch.setattr("src.summarize.llm_summary", boom)
    assert summarize(RECORD, 0.62) == template_summary(RECORD, 0.62)
