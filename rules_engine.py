"""Deterministic Underwriting Rules & Policy-as-Code Engine.

Zero LLM math: all DTI calculations, cross-document reconciliation, cash-flow buffer checks,
and NSF (אכ"מ) knock-out evaluations execute deterministically in pure Python against policy.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from schemas import (
    ExtractionBundle,
    PolicyEvaluationResult,
    PolicyMetrics,
    RiskFlag,
    TafnitCustomerProfile,
)

DEFAULT_POLICY_PATH = Path(__file__).resolve().parent / "policy.json"


def load_policy(policy_path: Path | str = DEFAULT_POLICY_PATH) -> dict[str, Any]:
    """Load external Policy-as-Code JSON configuration."""
    path = Path(policy_path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _min_confidence(extraction: ExtractionBundle) -> float:
    p = extraction.payslip
    b = extraction.bank_statement
    confidences = [
        p.applicant_name.confidence,
        p.employer_name.confidence,
        p.seniority_years.confidence,
        p.gross_salary_ils.confidence,
        p.net_salary_ils.confidence,
        b.account_holder_name.confidence,
        b.verified_monthly_salary_ils.confidence,
        b.existing_monthly_loan_ils.confidence,
        b.recurring_rent_ils.confidence,
        b.avg_credit_card_ils.confidence,
        b.nsf_return_count.confidence,
    ]
    return round(min(confidences), 3)


def evaluate_policy_rules(
    extraction: ExtractionBundle,
    requested_lease_ils: float,
    policy: dict[str, Any] | None = None,
    tafnit_profile: TafnitCustomerProfile | None = None,
) -> PolicyEvaluationResult:
    """Run deterministic underwriting rules on structured extraction + ERP enrichment."""
    cfg = policy if policy is not None else load_policy()
    policy_version = str(cfg.get("policy_version", "unknown"))

    payslip_net = float(extraction.payslip.net_salary_ils.value)
    verified_income = float(extraction.bank_statement.verified_monthly_salary_ils.value)
    existing_loans = float(extraction.bank_statement.existing_monthly_loan_ils.value)
    recurring_rent = float(extraction.bank_statement.recurring_rent_ils.value)
    avg_cc = float(extraction.bank_statement.avg_credit_card_ils.value)
    nsf_count = int(extraction.bank_statement.nsf_return_count.value)
    seniority_years = float(extraction.payslip.seniority_years.value)
    lowest_conf = _min_confidence(extraction)

    # 1. Cross-Document Reconciliation (Payslip Net vs. Actual Bank Credit)
    salary_discrepancy_ils = round(abs(payslip_net - verified_income), 2)
    salary_discrepancy_pct = round(salary_discrepancy_ils / payslip_net, 4) if payslip_net > 0 else 0.0

    # 2. DTI & Cash-Flow Math (strictly anchored to verified bank income)
    include_rent_in_dti = bool(cfg.get("include_rent_in_dti", False))
    dti_obligations = existing_loans + requested_lease_ils + (recurring_rent if include_rent_in_dti else 0.0)
    total_obligations = existing_loans + requested_lease_ils + recurring_rent + avg_cc

    if verified_income > 0:
        dti_ratio = round(dti_obligations / verified_income, 4)
        total_obligation_ratio = round(total_obligations / verified_income, 4)
    else:
        dti_ratio = 1.0
        total_obligation_ratio = 1.0

    disposable_income_ils = round(verified_income - total_obligations, 2)

    flags: list[RiskFlag] = []

    # Rule A: Verified Income Sanity
    if verified_income <= 0:
        flags.append(
            RiskFlag(
                code="NO_VERIFIED_INCOME",
                severity="CRITICAL",
                title_he="היעדר הכנסה מאומתת בעו\"ש",
                detail_he="לא זוהתה הפקדת משכורת תקינה בדפי העו\"ש.",
            )
        )

    # Rule B: Cross-Document Salary Reconciliation
    max_gap_ils = float(cfg.get("salary_discrepancy_threshold_ils", 500.0))
    max_gap_pct = float(cfg.get("salary_discrepancy_threshold_pct", 0.05))
    if salary_discrepancy_ils > max_gap_ils or salary_discrepancy_pct > max_gap_pct:
        flags.append(
            RiskFlag(
                code="SALARY_DISCREPANCY",
                severity="HIGH",
                title_he="פער מהותי בהצלבת שכר (תלוש מול עו\"ש)",
                detail_he=(
                    f"שכר נטו בתלוש ({payslip_net:,.0f} ₪) גבוה ב-{salary_discrepancy_ils:,.0f} ₪ "
                    f"({salary_discrepancy_pct * 100:.1f}%) מהזיכוי בפועל בעו\"ש ({verified_income:,.0f} ₪). "
                    "חשד להלוואת מעסיק/עיקול/ניכוי במקור שאינו משתקף בשורת הנטו."
                ),
            )
        )

    # Rule C: NSF / Returned Direct Debit (אכ"מ) Knock-Out
    if nsf_count > 0:
        knockout_type = str(cfg.get("nsf_knockout_type", "SOFT")).upper()
        max_soft_nsf = int(cfg.get("max_nsf_for_manual_review", 1))
        if knockout_type == "HARD" or nsf_count > max_soft_nsf:
            flags.append(
                RiskFlag(
                    code="NSF_HARD_KNOCKOUT",
                    severity="CRITICAL",
                    title_he="פסילת סף בגין החזרות אכ\"מ (Hard Knock-Out)",
                    detail_he=f"זוהו {nsf_count} אירועי החזרת הו\"ק/אכ\"מ בדפי הבנק — חריגה מרף המדיניות.",
                )
            )
        else:
            flags.append(
                RiskFlag(
                    code="NSF_SOFT_KNOCKOUT",
                    severity="HIGH",
                    title_he="אירוע החזרת הו\"ק / אכ\"מ (Soft Knock-Out)",
                    detail_he=(
                        f"זוהה אירוע {nsf_count} של החזרת הוראת קבע (אכ\"מ) בעו\"ש. "
                        "מחייב בדיקת חתם אנושי ובחינת בטוחות/מקדמה."
                    ),
                )
            )

    # Rule D: Debt-to-Income (DTI) Thresholds
    max_dti = float(cfg.get("max_dti_ratio", 0.36))
    hard_max_dti = float(cfg.get("hard_max_dti_ratio", 0.48))
    if dti_ratio > hard_max_dti:
        flags.append(
            RiskFlag(
                code="DTI_HARD_LIMIT_EXCEEDED",
                severity="CRITICAL",
                title_he="חריגת קצה ביחס החזר להכנסה (DTI)",
                detail_he=f"יחס ה-DTI המחושב ({dti_ratio * 100:.1f}%) חוצה את תקרת הקצה ({hard_max_dti * 100:.0f}%).",
            )
        )
    elif dti_ratio > max_dti:
        flags.append(
            RiskFlag(
                code="DTI_ABOVE_STANDARD_CAP",
                severity="HIGH",
                title_he="יחס DTI מעל סף אישור אוטומטי",
                detail_he=f"יחס ה-DTI ({dti_ratio * 100:.1f}%) גבוה מסף האישור האוטומטי ({max_dti * 100:.0f}%).",
            )
        )

    # Rule E: Disposable Cash-Flow Buffer (after Rent + Loans + Avg CC + Requested Lease)
    min_disposable = float(cfg.get("min_disposable_income_ils", 2000.0))
    if disposable_income_ils < 0:
        flags.append(
            RiskFlag(
                code="NEGATIVE_DISPOSABLE_CASHFLOW",
                severity="CRITICAL",
                title_he="תזרים פנוי שלילי לאחר התחייבויות קבועות",
                detail_he=f"ההכנסה הפנויה נטו שלילית ({disposable_income_ils:,.0f} ₪) לאחר שכ\"ד, הלוואות, אשראי וליסינג.",
            )
        )
    elif disposable_income_ils < min_disposable:
        flags.append(
            RiskFlag(
                code="LOW_DISPOSABLE_INCOME",
                severity="MEDIUM",
                title_he="מרווח הכנסה פנויה מצומצם",
                detail_he=(
                    f"נותרת הכנסה פנויה של {disposable_income_ils:,.0f} ₪ בלבד לאחר הלוואות, שכ\"ד ({recurring_rent:,.0f} ₪), "
                    f"אשראי ממוצע ({avg_cc:,.0f} ₪) והחזר הליסינג המבוקש — מתחת לרף המומלץ ({min_disposable:,.0f} ₪)."
                ),
            )
        )

    # Rule F: Employment Seniority
    min_seniority = float(cfg.get("min_seniority_years", 1.0))
    if seniority_years < min_seniority:
        flags.append(
            RiskFlag(
                code="LOW_JOB_SENIORITY",
                severity="MEDIUM",
                title_he="ותק תעסוקתי נמוך",
                detail_he=f"ותק אצל המעסיק הנוכחי ({seniority_years:.1f} שנים) נמוך מהמינימום ({min_seniority:.1f} שנים).",
            )
        )

    # Rule G: Tafnit Historical Arrears
    if tafnit_profile and tafnit_profile.historical_late_payments > 0:
        flags.append(
            RiskFlag(
                code="TAFNIT_HISTORICAL_ARREARS",
                severity="HIGH",
                title_he="פיגורי עבר במערכת תפנית",
                detail_he=f"נמצאו {tafnit_profile.historical_late_payments} פיגורי תשלום בעסקאות עבר בתפנית.",
            )
        )

    # Rule H: Extraction Confidence Gate
    min_conf = float(cfg.get("min_extraction_confidence", 0.80))
    if lowest_conf < min_conf:
        flags.append(
            RiskFlag(
                code="LOW_EXTRACTION_CONFIDENCE",
                severity="MEDIUM",
                title_he="רמת ביטחון חילוץ נמוכה בחלק מהשדות",
                detail_he=f"ציון הביטחון המינימלי בחילוץ ({lowest_conf:.2f}) נמוך מסף המדיניות ({min_conf:.2f}).",
            )
        )

    # Final Deterministic Recommendation
    severities = {f.severity for f in flags}
    if "CRITICAL" in severities:
        recommendation = "REJECT"
    elif "HIGH" in severities or "MEDIUM" in severities:
        recommendation = "MANUAL_REVIEW"
    else:
        recommendation = "APPROVE"

    metrics = PolicyMetrics(
        verified_income_ils=verified_income,
        payslip_net_salary_ils=payslip_net,
        salary_discrepancy_ils=salary_discrepancy_ils,
        salary_discrepancy_pct=salary_discrepancy_pct,
        requested_lease_ils=requested_lease_ils,
        existing_loans_ils=existing_loans,
        recurring_rent_ils=recurring_rent,
        avg_credit_card_ils=avg_cc,
        dti_ratio=dti_ratio,
        total_obligation_ratio=total_obligation_ratio,
        disposable_income_ils=disposable_income_ils,
        nsf_return_count=nsf_count,
        lowest_confidence=lowest_conf,
    )

    return PolicyEvaluationResult(
        policy_version=policy_version,
        recommendation=recommendation,
        metrics=metrics,
        risk_flags=flags,
    )
