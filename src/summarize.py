"""Plain-language summary of a scored encounter for care-management staff.

Uses the Anthropic API when ANTHROPIC_API_KEY is set; otherwise falls back to a
deterministic template, so the pipeline and tests run offline.

Only the structured risk fields are sent to the model. No identifiers are included.
"""
import os

MODEL = "claude-haiku-5-5"


def template_summary(record: dict, probability: float) -> str:
    level = "high" if probability >= 0.5 else "lower"
    drivers = []
    if record.get("n_prior_admissions_12m", 0) >= 1:
        drivers.append(f"{record['n_prior_admissions_12m']} admission(s) in the past 12 months")
    if record.get("is_emergency"):
        drivers.append("emergency admission")
    if record.get("n_comorbidities", 0) >= 3:
        drivers.append(f"{record['n_comorbidities']} comorbidities")
    if record.get("n_medications", 0) >= 8:
        drivers.append(f"{record['n_medications']} medications")
    driver_text = "; ".join(drivers) if drivers else "no major risk factors recorded"
    return (
        f"Estimated 30-day readmission risk is {probability:.0%} ({level}). "
        f"Main factors: {driver_text}. Model output is for care-team review, not a diagnosis."
    )


def llm_summary(record: dict, probability: float) -> str:
    import anthropic

    client = anthropic.Anthropic()
    prompt = (
        "Write two short sentences for a care-management nurse explaining this patient's "
        "30-day readmission risk. Use plain language and do not give a diagnosis.\n"
        f"Predicted risk: {probability:.0%}\n"
        f"Inputs: {record}"
    )
    msg = client.messages.create(
        model=MODEL,
        max_tokens=150,
        messages=[{"role": "user", "content": prompt}],
    )
    return msg.content[0].text.strip()


def summarize(record: dict, probability: float) -> str:
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return llm_summary(record, probability)
        except Exception:
            # Fall back rather than fail the workflow if the API is unavailable.
            return template_summary(record, probability)
    return template_summary(record, probability)
