"""Decoupled enterprise integration adapters (Tafnit Core ERP & Salesforce CRM).

Provides clean Protocol interfaces and Mock implementations ready to swap for real
REST / Message-Broker clients in production.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Protocol

from pii import MASKED_NAME_TOKEN, hash_identifier, mask_pii
from schemas import HumanDecision, PolicyEvaluationResult, TafnitCustomerProfile

SAMPLE_DANIEL_LEVY_HASH = hash_identifier("034829104")


def generate_idempotency_key(application_id: str, policy_version: str, decision: str) -> str:
    """Deterministic SHA-256 idempotency key preventing duplicate ERP bookings on retries."""
    raw = f"{application_id.strip()}|{policy_version.strip()}|{decision.strip().upper()}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
    return f"idem_tafnit_{digest}"


class BaseTafnitAdapter(Protocol):
    def fetch_customer_enrichment(self, customer_hash: str, applicant_name: str = "") -> TafnitCustomerProfile:
        ...

    def build_async_booking_event(
        self,
        application_id: str,
        customer_hash: str,
        evaluation: PolicyEvaluationResult,
        human_decision: HumanDecision,
    ) -> dict[str, Any]:
        ...


class BaseSalesforceAdapter(Protocol):
    def build_opportunity_update_payload(
        self,
        application_id: str,
        customer_hash: str,
        evaluation: PolicyEvaluationResult,
        human_decision: HumanDecision,
        model_version: str,
        timestamp_iso: str | None = None,
    ) -> dict[str, Any]:
        ...


class MockTafnitAdapter:
    """Mock adapter for Tafnit AS/400 / Core Leasing ERP."""

    def fetch_customer_enrichment(self, customer_hash: str, applicant_name: str = "") -> TafnitCustomerProfile:
        # Built-in sample scenario matched via deterministic hash (even when name is [MASKED_NAME])
        if customer_hash == SAMPLE_DANIEL_LEVY_HASH or "דניאל לוי" in applicant_name:
            return TafnitCustomerProfile(
                customer_hash=customer_hash,
                is_existing_customer=True,
                past_closed_contracts=1,
                active_exposure_ils=0.0,
                historical_late_payments=0,
                payment_morality_tier="EXCELLENT",
                summary_he="לקוח חוזר בתפנית: עסקת ליסינג אחת בעבר שנסגרה תקין ללא פיגורים (חשיפה פעילה: 0 ₪).",
            )

        return TafnitCustomerProfile(
            customer_hash=customer_hash,
            is_existing_customer=False,
            past_closed_contracts=0,
            active_exposure_ils=0.0,
            historical_late_payments=0,
            payment_morality_tier="NEW_CUSTOMER",
            summary_he="לקוח חדש בתפנית ללא היסטוריית עסקאות קודמת.",
        )

    def build_async_booking_event(
        self,
        application_id: str,
        customer_hash: str,
        evaluation: PolicyEvaluationResult,
        human_decision: HumanDecision,
        timestamp_iso: str | None = None,
    ) -> dict[str, Any]:
        ts = timestamp_iso or datetime.now(timezone.utc).isoformat()
        idem_key = generate_idempotency_key(
            application_id=application_id,
            policy_version=evaluation.policy_version,
            decision=human_decision.decision,
        )
        action = (
            "CREATE_CONTRACT_SHELL"
            if human_decision.decision in ("APPROVED", "APPROVED_WITH_CONDITIONS")
            else "ARCHIVE_REJECTED_APPLICATION"
        )
        return {
            "queue_topic": "tafnit.underwriting.decisions.v1",
            "delivery_mode": "ASYNC_OUTBOX",
            "idempotency_key": idem_key,
            "emitted_at": ts,
            "payload": {
                "application_id": application_id,
                "customer_correlation_hash": customer_hash,
                "erp_action": action,
                "underwriting_status": human_decision.decision,
                "approved_monthly_payment_ils": evaluation.metrics.requested_lease_ils,
                "verified_income_ils": evaluation.metrics.verified_income_ils,
                "calculated_dti": round(evaluation.metrics.dti_ratio, 4),
                "underwriter_conditions": mask_pii(human_decision.notes),
                "approved_by": human_decision.reviewer_name,
            },
        }


class MockSalesforceAdapter:
    """Mock adapter for Salesforce Financial Services / Leasing CRM REST API."""

    def build_opportunity_update_payload(
        self,
        application_id: str,
        customer_hash: str,
        evaluation: PolicyEvaluationResult,
        human_decision: HumanDecision,
        model_version: str,
        timestamp_iso: str | None = None,
    ) -> dict[str, Any]:
        ts = timestamp_iso or datetime.now(timezone.utc).isoformat()
        stage_map = {
            "APPROVED": "Credit Approved",
            "APPROVED_WITH_CONDITIONS": "Conditional Credit Approval",
            "REJECTED": "Credit Declined",
        }
        return {
            "method": "PATCH",
            "endpoint": f"/services/data/v61.0/sobjects/Underwriting_Decision__c/External_App_ID__c/{application_id}",
            "body": {
                "Customer_Correlation_Hash__c": customer_hash,
                "Applicant_Display__c": MASKED_NAME_TOKEN,
                "Opportunity_Stage__c": stage_map[human_decision.decision],
                "AI_Recommendation__c": evaluation.recommendation,
                "Final_Human_Decision__c": human_decision.decision,
                "Verified_Income_ILS__c": evaluation.metrics.verified_income_ils,
                "DTI_Ratio_Pct__c": round(evaluation.metrics.dti_ratio * 100, 2),
                "Disposable_Income_ILS__c": evaluation.metrics.disposable_income_ils,
                "Salary_Discrepancy_ILS__c": evaluation.metrics.salary_discrepancy_ils,
                "NSF_Events_Count__c": evaluation.metrics.nsf_return_count,
                "Risk_Flags_Summary__c": "; ".join(f"[{f.severity}] {f.code}" for f in evaluation.risk_flags),
                "Underwriter_Notes__c": mask_pii(human_decision.notes),
                "Audit_Trail__c": {
                    "model_version": model_version,
                    "policy_version": evaluation.policy_version,
                    "approved_by": human_decision.reviewer_name,
                    "timestamp": ts,
                },
            },
        }
