"""Deterministic PII Masking module (Defense-in-Depth).

Masks customer full names ([MASKED_NAME]), 9-digit Israeli IDs ([MASKED_ID]),
and bank account numbers ([MASKED_ACCOUNT]) before text reaches the LLM or logs,
while strictly preserving monetary amounts, dates, and transaction descriptions.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

MASKED_ID_TOKEN = "[MASKED_ID]"
MASKED_ACCOUNT_TOKEN = "[MASKED_ACCOUNT]"
MASKED_NAME_TOKEN = "[MASKED_NAME]"

# 1. Contextual Customer Name pattern (Hebrew & English labels up to delimiter/newline)
_CUSTOMER_NAME_LABEL_RE = re.compile(
    r'((?:שם\s+העובד(?:/ת)?|שם\s+עובד(?:/ת)?|שם\s+הלקוח(?:/ה)?|שם\s+לקוח(?:/ה)?|'
    r'שם\s+בעל(?:/ת)?\s+החשבון|בעל(?:/ת)?\s+החשבון|שם\s+המבקש(?:/ת)?|'
    r'Employee\s+Name|Applicant\s+Name|Account\s+Holder)\s*[:\-]\s*)'
    r'([^\n\r|,;()\[\]\d]{2,40}?)(?=\s*(?:\||,|\n|\r|$|ת"ז|ת\.ז|מספר\s+חשבון|מס[\'׳]?\s+חשבון))',
    flags=re.IGNORECASE,
)

# 2. Contextual Israeli ID pattern (e.g., "ת.ז: 034829104", "ת"ז 034829104")
_CONTEXTUAL_ID_RE = re.compile(
    r'((?:ת"ז|ת\.ז\.?|תעודת\s+זהות|מספר\s+זהות|ID)\s*[:\-]?\s*)(\d{8,9})\b',
    flags=re.IGNORECASE,
)

# 3. Standalone 9-digit sequence not adjacent to digits, commas, dots, or slashes (protects dates & amounts)
_STANDALONE_9DIGIT_ID_RE = re.compile(r"(?<![\d,./\-])\b(\d{9})\b(?![\d,./\-])")

# 4. Contextual bank account patterns (e.g., "מספר חשבון: 445812", "חשבון בנק 12-345-445812")
_BANK_ACCOUNT_RE = re.compile(
    r'((?:מספר\s+חשבון|מס[\'׳]?\s+חשבון|חשבון\s+בנק|חשבון\s+עו"ש|חשבון|ח-ן|Account(?:\s+No\.?)?)\s*[:\-]?\s*)'
    r"((?:\d{2,3}[-\s/])?(?:\d{3}[-\s/])?\d{5,9})\b",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class PiiMaskResult:
    masked_text: str
    masked_id_count: int
    masked_account_count: int
    masked_name_count: int
    customer_correlation_hash: str
    detected_names: list[str] = field(default_factory=list)


def hash_identifier(raw_id: str) -> str:
    """Create a deterministic non-reversible correlation hash for internal ERP lookup."""
    normalized = re.sub(r"\D", "", raw_id).zfill(9)
    digest = hashlib.sha256(f"freesbe-salt:{normalized}".encode("utf-8")).hexdigest()[:16]
    return f"cust_{digest}"


def _clean_candidate_name(name: str) -> str:
    cleaned = name.strip()
    if not cleaned or MASKED_NAME_TOKEN in cleaned or len(cleaned) < 2:
        return ""
    return cleaned


def mask_pii_with_report(text: str, known_names: list[str] | None = None) -> PiiMaskResult:
    """Mask customer names, Israeli IDs, and bank accounts while preserving dates and amounts."""
    if not text:
        return PiiMaskResult(
            masked_text="",
            masked_id_count=0,
            masked_account_count=0,
            masked_name_count=0,
            customer_correlation_hash="cust_anonymous",
            detected_names=[],
        )

    id_matches: list[str] = []
    account_matches: list[str] = []
    discovered_names: list[str] = []
    name_mask_hits = 0

    for kn in known_names or []:
        cleaned_kn = _clean_candidate_name(kn)
        if cleaned_kn and cleaned_kn not in discovered_names:
            discovered_names.append(cleaned_kn)

    def _replace_labeled_name(match: re.Match[str]) -> str:
        nonlocal name_mask_hits
        prefix, raw_name = match.group(1), match.group(2)
        cleaned = _clean_candidate_name(raw_name)
        if not cleaned:
            return match.group(0)
        if cleaned not in discovered_names:
            discovered_names.append(cleaned)
        name_mask_hits += 1
        return f"{prefix}{MASKED_NAME_TOKEN}"

    def _replace_contextual_id(match: re.Match[str]) -> str:
        prefix, digits = match.group(1), match.group(2)
        id_matches.append(digits)
        return f"{prefix}{MASKED_ID_TOKEN}"

    def _replace_standalone_id(match: re.Match[str]) -> str:
        digits = match.group(1)
        id_matches.append(digits)
        return MASKED_ID_TOKEN

    def _replace_account(match: re.Match[str]) -> str:
        prefix, acc = match.group(1), match.group(2)
        account_matches.append(acc)
        return f"{prefix}{MASKED_ACCOUNT_TOKEN}"

    # Step 1: Mask labeled customer names and collect them for Known-Entity Masking
    step1 = _CUSTOMER_NAME_LABEL_RE.sub(_replace_labeled_name, text)

    # Step 2: Known-Entity Masking for any remaining occurrences of discovered/known customer names
    step2 = step1
    for entity_name in sorted(discovered_names, key=len, reverse=True):
        pattern = re.compile(re.escape(entity_name), flags=re.IGNORECASE)
        step2, extra_hits = pattern.subn(MASKED_NAME_TOKEN, step2)
        name_mask_hits += extra_hits

    # Step 3: Mask bank accounts
    step3 = _BANK_ACCOUNT_RE.sub(_replace_account, step2)

    # Step 4: Mask contextual and standalone 9-digit Israeli IDs
    step4 = _CONTEXTUAL_ID_RE.sub(_replace_contextual_id, step3)
    step5 = _STANDALONE_9DIGIT_ID_RE.sub(_replace_standalone_id, step4)

    correlation_hash = hash_identifier(id_matches[0]) if id_matches else "cust_unidentified"

    return PiiMaskResult(
        masked_text=step5,
        masked_id_count=len(id_matches),
        masked_account_count=len(account_matches),
        masked_name_count=name_mask_hits,
        customer_correlation_hash=correlation_hash,
        detected_names=discovered_names,
    )


def mask_pii(text: str, known_names: list[str] | None = None) -> str:
    """Convenience wrapper returning only the masked string."""
    return mask_pii_with_report(text, known_names=known_names).masked_text
