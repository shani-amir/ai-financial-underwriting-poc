"""Pydantic v2 schemas for structured LLM extraction, Visual Source Grounding (bbox), policy evaluation, and audit payloads."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class ExtractedField(BaseModel):
    """Base metadata shared across all structured extraction fields."""

    confidence: float = Field(ge=0.0, le=1.0, description="Extraction confidence between 0.0 and 1.0")
    source_ref: str = Field(description="Document name and visual section/line reference")
    bbox: list[int] | None = Field(
        default=None,
        description="Optional normalized bounding box [ymin, xmin, ymax, xmax] in 0-1000 coordinates locating this value in its source image",
    )


class ExtractedString(ExtractedField):
    value: str = Field(description="Extracted string value")


class ExtractedFloat(ExtractedField):
    value: float = Field(description="Extracted numeric value (in ILS or years, without currency symbols)")


class ExtractedInt(ExtractedField):
    value: int = Field(description="Extracted integer count")


class PayslipData(BaseModel):
    applicant_name: ExtractedString
    employer_name: ExtractedString
    seniority_years: ExtractedFloat
    gross_salary_ils: ExtractedFloat
    net_salary_ils: ExtractedFloat


class BankStatementData(BaseModel):
    account_holder_name: ExtractedString
    verified_monthly_salary_ils: ExtractedFloat = Field(
        description="Average or recurring actual monthly salary credit deposited into the bank account"
    )
    existing_monthly_loan_ils: ExtractedFloat = Field(
        description="Monthly recurring loan repayment debit in the bank account (0 if none)"
    )
    recurring_rent_ils: ExtractedFloat = Field(
        description="Monthly recurring rent payment/standing transfer detected across months (0 if none)"
    )
    avg_credit_card_ils: ExtractedFloat = Field(
        description="Average monthly credit card debit across the statement period"
    )
    nsf_return_count: ExtractedInt = Field(
        description='Number of NSF / bounced check / returned direct debit events (אכ"מ / החזרת הו"ק)'
    )


class ExtractionBundle(BaseModel):
    """Combined multimodal extraction output returned by Gemini with content-based document routing."""

    payslip_doc_index: int = Field(
        default=0,
        ge=-1,
        description="Zero-based index (Document #<index>) of the document containing the payslip based strictly on content, or -1 if no payslip was uploaded",
    )
    bank_statement_doc_index: int = Field(
        default=1,
        ge=-1,
        description='Zero-based index (Document #<index>) of the document containing the bank statement (עו"ש) based strictly on content, or -1 if no bank statement was uploaded',
    )
    payslip: PayslipData
    bank_statement: BankStatementData


class TafnitCustomerProfile(BaseModel):
    """Enrichment data retrieved from core leasing ERP (Tafnit)."""

    customer_hash: str
    is_existing_customer: bool
    past_closed_contracts: int
    active_exposure_ils: float
    historical_late_payments: int
    payment_morality_tier: Literal["EXCELLENT", "STANDARD", "HIGH_RISK", "NEW_CUSTOMER"]
    summary_he: str


class RiskFlag(BaseModel):
    code: str
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    title_he: str
    detail_he: str


class PolicyMetrics(BaseModel):
    verified_income_ils: float
    payslip_net_salary_ils: float
    salary_discrepancy_ils: float
    salary_discrepancy_pct: float
    requested_lease_ils: float
    existing_loans_ils: float
    recurring_rent_ils: float
    avg_credit_card_ils: float
    dti_ratio: float
    total_obligation_ratio: float
    disposable_income_ils: float
    nsf_return_count: int
    lowest_confidence: float


class PolicyEvaluationResult(BaseModel):
    policy_version: str
    recommendation: Literal["APPROVE", "MANUAL_REVIEW", "REJECT"]
    metrics: PolicyMetrics
    risk_flags: list[RiskFlag]


class UnderwritingMemo(BaseModel):
    """Strictly grounded Hebrew memo drafted by the LLM from deterministic findings."""

    headline_he: str = Field(description="One-sentence executive headline in Hebrew")
    executive_summary_he: str = Field(description="Concise 3-4 sentence underwriting summary in Hebrew")
    key_strengths_he: list[str] = Field(description="Grounded positive indicators in Hebrew")
    key_risks_he: list[str] = Field(description="Grounded risk factors and discrepancies in Hebrew")
    suggested_conditions_he: list[str] = Field(
        description="Suggested stipulations for the human underwriter in Hebrew (if applicable)"
    )


class HumanDecision(BaseModel):
    decision: Literal["APPROVED", "APPROVED_WITH_CONDITIONS", "REJECTED"]
    reviewer_name: str
    notes: str = ""
