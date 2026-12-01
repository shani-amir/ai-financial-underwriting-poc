"""Unit tests for deterministic PII masking (including customer names), DTI math, salary gap, NSF knock-out, and Idempotency Key."""

from __future__ import annotations

from adapters import generate_idempotency_key
from pii import MASKED_ACCOUNT_TOKEN, MASKED_ID_TOKEN, MASKED_NAME_TOKEN, mask_pii, mask_pii_with_report
from rules_engine import evaluate_policy_rules, load_policy
from schemas import (
    BankStatementData,
    ExtractedFloat,
    ExtractedInt,
    ExtractedString,
    ExtractionBundle,
    PayslipData,
)


def _make_sample_bundle(
    payslip_net: float = 18500.0,
    bank_salary: float = 16200.0,
    loan: float = 2800.0,
    rent: float = 5200.0,
    cc: float = 4800.0,
    nsf_count: int = 1,
) -> ExtractionBundle:
    return ExtractionBundle(
        payslip=PayslipData(
            applicant_name=ExtractedString(
                value=MASKED_NAME_TOKEN, confidence=0.99, source_ref="payslip.png", bbox=None
            ),
            employer_name=ExtractedString(
                value='טק-נובה פתרונות בע"מ', confidence=0.99, source_ref="payslip.png", bbox=[72, 680, 112, 955]
            ),
            seniority_years=ExtractedFloat(
                value=2.5, confidence=0.98, source_ref="payslip.png", bbox=[270, 500, 318, 945]
            ),
            gross_salary_ils=ExtractedFloat(
                value=25000.0, confidence=0.99, source_ref="payslip.png", bbox=[568, 55, 622, 940]
            ),
            net_salary_ils=ExtractedFloat(
                value=payslip_net, confidence=0.99, source_ref="payslip.png", bbox=[846, 36, 948, 964]
            ),
        ),
        bank_statement=BankStatementData(
            account_holder_name=ExtractedString(
                value=MASKED_NAME_TOKEN, confidence=0.99, source_ref="bank.png", bbox=None
            ),
            verified_monthly_salary_ils=ExtractedFloat(
                value=bank_salary, confidence=0.98, source_ref="bank.png", bbox=[276, 225, 316, 825]
            ),
            existing_monthly_loan_ils=ExtractedFloat(
                value=loan, confidence=0.97, source_ref="bank.png", bbox=[409, 225, 449, 825]
            ),
            recurring_rent_ils=ExtractedFloat(
                value=rent, confidence=0.96, source_ref="bank.png", bbox=[320, 225, 360, 825]
            ),
            avg_credit_card_ils=ExtractedFloat(
                value=cc, confidence=0.95, source_ref="bank.png", bbox=[922, 650, 964, 955]
            ),
            nsf_return_count=ExtractedInt(
                value=nsf_count, confidence=0.99, source_ref="bank.png", bbox=[630, 225, 672, 825]
            ),
        ),
    )


def test_pii_masking_masks_name_id_and_account_while_preserving_amounts_and_dates() -> None:
    raw_text = (
        'שם העובד/ת: דניאל לוי | ת"ז: 034829104 | מספר חשבון: 445812\n'
        "01/10/2026 העברת משכורת עבור דניאל לוי +16,200 ₪ | שכר נטו: 18,500.00 ₪"
    )
    report = mask_pii_with_report(raw_text)

    assert "דניאל לוי" not in report.masked_text
    assert "034829104" not in report.masked_text
    assert "445812" not in report.masked_text
    assert MASKED_NAME_TOKEN in report.masked_text
    assert MASKED_ID_TOKEN in report.masked_text
    assert MASKED_ACCOUNT_TOKEN in report.masked_text
    assert report.masked_name_count == 2  # Both labeled header and subsequent known-entity mention
    assert report.masked_id_count == 1
    assert report.masked_account_count == 1
    # Ensure dates and financial amounts remain untouched
    assert "01/10/2026" in report.masked_text
    assert "+16,200 ₪" in report.masked_text
    assert "18,500.00 ₪" in report.masked_text

    # Known-Entity Masking without label (Defense-in-Depth post-extraction)
    post_text = mask_pii("הלקוחה מיכל כהן הגישה דף חשבון 778899", known_names=["מיכל כהן"])
    assert "מיכל כהן" not in post_text
    assert MASKED_NAME_TOKEN in post_text
    assert MASKED_ACCOUNT_TOKEN in post_text


def test_deterministic_dti_calculation_uses_verified_bank_income() -> None:
    policy = load_policy()
    bundle = _make_sample_bundle(payslip_net=18500.0, bank_salary=16200.0, loan=2800.0, nsf_count=0)
    result = evaluate_policy_rules(bundle, requested_lease_ils=2450.0, policy=policy)

    expected_dti = round((2800.0 + 2450.0) / 16200.0, 4)
    assert result.metrics.dti_ratio == expected_dti
    assert result.metrics.disposable_income_ils == 950.0


def test_salary_discrepancy_detection() -> None:
    policy = load_policy()
    bundle = _make_sample_bundle(payslip_net=18500.0, bank_salary=16200.0, nsf_count=0)
    result = evaluate_policy_rules(bundle, requested_lease_ils=2450.0, policy=policy)

    flag_codes = {f.code for f in result.risk_flags}
    assert result.metrics.salary_discrepancy_ils == 2300.0
    assert "SALARY_DISCREPANCY" in flag_codes
    assert result.recommendation == "MANUAL_REVIEW"


def test_nsf_return_soft_and_hard_knockout() -> None:
    base_policy = load_policy()

    soft_bundle = _make_sample_bundle(payslip_net=16200.0, bank_salary=16200.0, rent=2000.0, cc=2000.0, nsf_count=1)
    soft_res = evaluate_policy_rules(
        soft_bundle, requested_lease_ils=2000.0, policy={**base_policy, "nsf_knockout_type": "SOFT"}
    )
    assert "NSF_SOFT_KNOCKOUT" in {f.code for f in soft_res.risk_flags}
    assert soft_res.recommendation == "MANUAL_REVIEW"

    hard_res = evaluate_policy_rules(
        soft_bundle, requested_lease_ils=2000.0, policy={**base_policy, "nsf_knockout_type": "HARD"}
    )
    assert "NSF_HARD_KNOCKOUT" in {f.code for f in hard_res.risk_flags}
    assert hard_res.recommendation == "REJECT"


def test_idempotency_key_determinism_and_uniqueness() -> None:
    key1 = generate_idempotency_key("UW-1001", "2026.11-retail-il-v2", "APPROVED_WITH_CONDITIONS")
    key2 = generate_idempotency_key("UW-1001", "2026.11-retail-il-v2", "APPROVED_WITH_CONDITIONS")
    key_diff = generate_idempotency_key("UW-1001", "2026.11-retail-il-v2", "REJECTED")

    assert key1 == key2
    assert key1.startswith("idem_tafnit_")
    assert key1 != key_diff


def test_content_based_doc_index_with_reversed_order_and_duplicate_generic_filenames() -> None:
    from generate_samples import load_sample_document_inputs
    from graph import build_underwriting_graph

    sample_docs = load_sample_document_inputs()
    payslip_png = sample_docs[0]["raw_bytes"]
    bank_png = sample_docs[1]["raw_bytes"]

    # Upload in REVERSED order (#0 = bank statement, #1 = payslip) with IDENTICAL generic filenames
    reversed_generic_docs = [
        {"filename": "Code_Generated_Image.png", "mime_type": "image/png", "raw_bytes": bank_png},
        {"filename": "Code_Generated_Image.png", "mime_type": "image/png", "raw_bytes": payslip_png},
    ]

    graph = build_underwriting_graph()
    cfg = {"configurable": {"thread_id": "TEST-DOC-ROUTING"}}
    graph.invoke(
        {
            "application_id": "TEST-DOC-ROUTING",
            "requested_lease_ils": 2450.0,
            "demo_fallback": True,
            "documents": reversed_generic_docs,
        },
        config=cfg,
    )
    state_vals = graph.get_state(cfg).values
    sanitized = state_vals["sanitized_texts"]
    extraction = state_vals["extraction"]

    # Neither file was overwritten despite identical filenames
    assert len(sanitized) == 2
    assert sanitized[0]["doc_index"] == 0
    assert sanitized[1]["doc_index"] == 1
    assert len(sanitized[0]["redacted_image_bytes"]) != len(sanitized[1]["redacted_image_bytes"])

    # Content-based routing maps Payslip -> Document #1 and Bank Statement -> Document #0
    assert extraction["payslip_doc_index"] == 1
    assert extraction["bank_statement_doc_index"] == 0
