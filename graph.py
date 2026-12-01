"""LangGraph End-to-End Leasing Underwriting Workflow with Real HITL Interrupt/Resume.

Nodes:
1. ingest_and_mask   -> Ingest documents, compute internal correlation hash, mask PII (or flag ZDR external images).
2. extract_documents -> Multimodal Gemini structured extraction (Pydantic schema + confidence + source_ref + bbox)
                        followed by Defense-in-Depth PII masking on extracted names/fields.
3. enrich_tafnit     -> Query Tafnit ERP adapter for historical contracts & payment morality.
4. evaluate_policy   -> Deterministic Python rules engine against external policy.json (zero LLM math).
5. generate_memo     -> Strictly grounded Hebrew underwriting memo via Gemini (100% PII-masked payload).
6. human_review      -> Real LangGraph interrupt() pausing execution for human underwriter action.
7. commit_decision   -> Resumes with human decision, builds Salesforce REST & Tafnit Async payloads + Audit Trail.
"""

from __future__ import annotations

import io
import json
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

from dotenv import load_dotenv
from google import genai
from google.genai import types
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from PIL import Image, ImageDraw
from pypdf import PdfReader

from adapters import MockSalesforceAdapter, MockTafnitAdapter
from pii import MASKED_NAME_TOKEN, mask_pii, mask_pii_with_report
from rules_engine import evaluate_policy_rules, load_policy
from schemas import (
    BankStatementData,
    ExtractedFloat,
    ExtractedInt,
    ExtractedString,
    ExtractionBundle,
    HumanDecision,
    PayslipData,
    PolicyEvaluationResult,
    TafnitCustomerProfile,
    UnderwritingMemo,
)

load_dotenv()

DEFAULT_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-2.5-flash",
]


class DocumentInput(TypedDict, total=False):
    filename: str
    mime_type: str
    raw_bytes: bytes
    companion_text: str
    pii_boxes: list[list[int]]  # Optional [x1, y1, x2, y2] pixel boxes to redact PII on images


class UnderwritingState(TypedDict, total=False):
    application_id: str
    requested_lease_ils: float
    demo_fallback: bool
    documents: list[DocumentInput]

    # Step 1 outputs
    sanitized_texts: list[dict[str, Any]]
    pii_summary: dict[str, Any]
    customer_hash: str
    known_pii_names: list[str]

    # Step 2 outputs
    extraction: dict[str, Any]
    model_version: str

    # Step 3 outputs
    tafnit_profile: dict[str, Any]

    # Step 4 outputs
    policy_evaluation: dict[str, Any]

    # Step 5 outputs
    memo: dict[str, Any]

    # Step 6 & 7 outputs
    human_decision: dict[str, Any]
    salesforce_payload: dict[str, Any]
    tafnit_event_payload: dict[str, Any]
    audit_trail: list[dict[str, Any]]


def _redact_image_boxes(raw_bytes: bytes, boxes: list[list[int]]) -> bytes:
    """Apply solid dark redaction rectangles over known PII bounding boxes on PNG/JPG bytes."""
    if not boxes:
        return raw_bytes
    with Image.open(io.BytesIO(raw_bytes)) as img:
        redacted = img.convert("RGB")
        draw = ImageDraw.Draw(redacted)
        for box in boxes:
            if len(box) == 4:
                draw.rectangle(box, fill=(15, 23, 42))
        buf = io.BytesIO()
        redacted.save(buf, format="PNG")
        return buf.getvalue()


def _extract_pdf_text(raw_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(raw_bytes))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _get_model_chain() -> list[str]:
    configured = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    chain = [configured]
    for m in FALLBACK_MODELS:
        if m not in chain:
            chain.append(m)
    return chain


def _call_gemini_structured(
    contents: list[Any],
    schema_cls: type,
    system_instruction: str,
    max_retries_per_model: int = 2,
) -> tuple[Any, str]:
    """Invoke Gemini with structured Pydantic schema, timeout, retries, and fast model fallback chain."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise RuntimeError(
            "לא הוגדר GEMINI_API_KEY בקובץ .env. הזן מפתח תקין או הפעל מצב 'Demo Fallback' בסרגל הצד."
        )

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=30_000),  # 30s timeout in ms
    )

    last_error: Exception | None = None
    for model_name in _get_model_chain():
        for attempt in range(1, max_retries_per_model + 1):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        response_mime_type="application/json",
                        response_schema=schema_cls,
                        temperature=0.0,
                    ),
                )
                if response.parsed is not None:
                    return response.parsed, model_name
                if response.text:
                    return schema_cls.model_validate_json(response.text), model_name
                raise ValueError(f"Empty structured response from {model_name}")
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                err_str = str(exc).upper()
                # Immediately advance to next model in fallback chain if model slug is unavailable/404
                if "404" in err_str or "NOT_FOUND" in err_str:
                    break
                if attempt < max_retries_per_model:
                    time.sleep(0.8 * attempt)

    raise RuntimeError(f"קריאה ל-Gemini נכשלה בכל המודלים בשרשרת ה-Fallback: {last_error}")


def _infer_fallback_doc_indices(sanitized_texts: list[dict[str, Any]]) -> tuple[int, int]:
    """Infer (payslip_doc_index, bank_statement_doc_index) by content/geometry for Demo Fallback."""
    if not sanitized_texts:
        return -1, -1

    payslip_idx: int | None = None
    bank_idx: int | None = None

    for idx, item in enumerate(sanitized_texts):
        txt = item.get("masked_text", "")
        if "תלוש" in txt or "שכר ברוטו" in txt:
            payslip_idx = idx
        elif 'עו"ש' in txt or "תנועות בחשבון" in txt:
            bank_idx = idx
        elif item.get("redacted_image_bytes"):
            with Image.open(io.BytesIO(item["redacted_image_bytes"])) as img:
                w, h = img.size
                if h / max(w, 1) >= 0.76 and bank_idx is None:
                    bank_idx = idx
                elif payslip_idx is None:
                    payslip_idx = idx

    if len(sanitized_texts) == 1:
        if bank_idx == 0 and payslip_idx is None:
            return -1, 0
        return 0, -1

    if payslip_idx is not None and bank_idx is not None and payslip_idx != bank_idx:
        return payslip_idx, bank_idx
    if bank_idx == 0:
        return 1, 0
    return 0, 1


def _demo_fallback_extraction(sanitized_texts: list[dict[str, Any]] | None = None) -> ExtractionBundle:
    """Realistic fallback extraction with normalized [ymin, xmin, ymax, xmax] (0-1000) bbox coordinates."""
    p_idx, b_idx = _infer_fallback_doc_indices(sanitized_texts or [])
    return ExtractionBundle(
        payslip_doc_index=p_idx,
        bank_statement_doc_index=b_idx,
        payslip=PayslipData(
            applicant_name=ExtractedString(
                value=MASKED_NAME_TOKEN,
                confidence=0.99,
                source_ref="payslip_daniel_levy.png :: פרטי עובד (כותרת ממוסכת)",
                bbox=None,
            ),
            employer_name=ExtractedString(
                value='טק-נובה פתרונות בע"מ',
                confidence=0.98,
                source_ref="payslip_daniel_levy.png :: כותרת מעסיק",
                bbox=[72, 680, 112, 955],
            ),
            seniority_years=ExtractedFloat(
                value=2.5,
                confidence=0.97,
                source_ref="payslip_daniel_levy.png :: ותק בחברה",
                bbox=[270, 500, 318, 945],
            ),
            gross_salary_ils=ExtractedFloat(
                value=25000.0,
                confidence=0.99,
                source_ref='payslip_daniel_levy.png :: סה"כ תשלומים — שכר ברוטו',
                bbox=[568, 55, 622, 940],
            ),
            net_salary_ils=ExtractedFloat(
                value=18500.0,
                confidence=0.99,
                source_ref="payslip_daniel_levy.png :: שכר נטו לתשלום",
                bbox=[846, 36, 948, 964],
            ),
        ),
        bank_statement=BankStatementData(
            account_holder_name=ExtractedString(
                value=MASKED_NAME_TOKEN,
                confidence=0.99,
                source_ref="bank_daniel_levy.png :: כותרת חשבון (ממוסכת)",
                bbox=None,
            ),
            verified_monthly_salary_ils=ExtractedFloat(
                value=16200.0,
                confidence=0.98,
                source_ref="bank_daniel_levy.png :: 01/08/2026 העברת משכורת (+16,200 ₪)",
                bbox=[276, 225, 317, 855],
            ),
            existing_monthly_loan_ils=ExtractedFloat(
                value=2800.0,
                confidence=0.97,
                source_ref='bank_daniel_levy.png :: 15/08/2026 הו"ק הלוואה קיימת (-2,800 ₪)',
                bbox=[416, 225, 456, 855],
            ),
            recurring_rent_ils=ExtractedFloat(
                value=5200.0,
                confidence=0.96,
                source_ref="bank_daniel_levy.png :: 05/09/2026 העברה קבועה - שכר דירה (-5,200 ₪)",
                bbox=[509, 225, 549, 855],
            ),
            avg_credit_card_ils=ExtractedFloat(
                value=4800.0,
                confidence=0.95,
                source_ref="bank_daniel_levy.png :: 10/10/2026 חיוב כרטיס אשראי חודשי (-4,800 ₪)",
                bbox=[788, 225, 828, 855],
            ),
            nsf_return_count=ExtractedInt(
                value=1,
                confidence=0.98,
                source_ref='bank_daniel_levy.png :: 19/09/2026 החזרת הוראת קבע - אכ"מ',
                bbox=[648, 225, 689, 855],
            ),
        ),
    )


def _demo_fallback_memo(evaluation: PolicyEvaluationResult, tafnit: TafnitCustomerProfile) -> UnderwritingMemo:
    m = evaluation.metrics
    return UnderwritingMemo(
        headline_he=(
            f"המלצת מערכת: בדיקת חתם ידנית ({evaluation.recommendation}) — "
            'לקוח חוזר תקין בתפנית, אך קיים פער שכר מול העו"ש ואירוע אכ"מ בודד.'
        ),
        executive_summary_he=(
            f"המבקש ({MASKED_NAME_TOKEN}) מציג ותק תעסוקתי יציב ויחס החזר חוב ישיר תקין של {m.dti_ratio * 100:.1f}% "
            f"על בסיס ההכנסה המאומתת בבנק ({m.verified_income_ils:,.0f} ₪), לצד היסטוריית עסקה קודמת שנסגרה ללא דופי במערכת תפנית. "
            f'עם זאת, נמצא פער של {m.salary_discrepancy_ils:,.0f} ₪ בין תלוש השכר לזיכוי בפועל בעו"ש, אירוע אחד של '
            f'החזרת הו"ק (אכ"מ), ומרווח תזרים פנוי מצומצם של {m.disposable_income_ils:,.0f} ₪ לאחר שכ"ד ואשראי.'
        ),
        key_strengths_he=[
            tafnit.summary_he,
            f"יחס החזר חוב פיננסי (DTI) של {m.dti_ratio * 100:.1f}% עומד מתחת לתקרת המדיניות.",
            "הפקדת משכורת עקבית מדי חודש במשך 3 חודשי הבדיקה.",
        ],
        key_risks_he=[f"{flag.title_he}: {flag.detail_he}" for flag in evaluation.risk_flags],
        suggested_conditions_he=[
            'דרישת הבהרה/אסמכתא להפרש של 2,300 ₪ בין שכר הנטו בתלוש לזיכוי בעו"ש (בדיקת הלוואת מעסיק או עיקול).',
            'אישור בכפוף להגדלת מקדמה בשיעור 15% או צירוף ערב תומך לאור מרווח ההכנסה הפנויה והחזרת ההו"ק.',
        ],
    )


def _append_safe_audit(
    existing_audit: list[dict[str, Any]],
    step: str,
    detail: str,
    known_names: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Append an audit log entry after scrubbing any PII (Defense-in-Depth)."""
    audit = list(existing_audit)
    audit.append(
        {
            "step": step,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "detail": mask_pii(detail, known_names=known_names),
        }
    )
    return audit


# ---------------- LangGraph Nodes ---------------- #


def ingest_and_mask(state: UnderwritingState) -> dict[str, Any]:
    """Node 1: Ingest files, compute ERP hash, mask local PII, and flag external unscanned images transparently."""
    docs = state.get("documents", [])
    sanitized_texts: list[dict[str, Any]] = []
    total_ids = 0
    total_accounts = 0
    total_names = 0
    locally_masked_docs = 0
    external_unscanned_images = 0
    resolved_hash = "cust_anonymous"
    known_names: list[str] = list(state.get("known_pii_names", []))

    for idx, doc in enumerate(docs):
        fname = doc.get("filename", "document")
        mime = doc.get("mime_type", "text/plain")
        raw_bytes = doc.get("raw_bytes", b"")
        companion_text = doc.get("companion_text", "")
        pii_boxes = doc.get("pii_boxes", [])

        extracted_text = companion_text
        if not extracted_text and mime == "text/plain":
            extracted_text = raw_bytes.decode("utf-8", errors="replace")
        elif not extracted_text and mime == "application/pdf":
            extracted_text = _extract_pdf_text(raw_bytes)

        is_external_unscanned_image = bool(mime.startswith("image/") and not extracted_text and not pii_boxes)
        if is_external_unscanned_image:
            external_unscanned_images += 1
        else:
            locally_masked_docs += 1

        mask_report = mask_pii_with_report(extracted_text, known_names=known_names)
        total_ids += mask_report.masked_id_count
        total_accounts += mask_report.masked_account_count
        total_names += mask_report.masked_name_count
        for dn in mask_report.detected_names:
            if dn not in known_names:
                known_names.append(dn)

        if mask_report.customer_correlation_hash not in ("cust_anonymous", "cust_unidentified"):
            resolved_hash = mask_report.customer_correlation_hash

        redacted_bytes = _redact_image_boxes(raw_bytes, pii_boxes) if mime.startswith("image/") else b""

        sanitized_texts.append(
            {
                "doc_index": idx,
                "filename": fname,
                "mime_type": mime,
                "masked_text": mask_report.masked_text,
                "masked_id_count": mask_report.masked_id_count,
                "masked_account_count": mask_report.masked_account_count,
                "masked_name_count": mask_report.masked_name_count,
                "is_external_unscanned_image": is_external_unscanned_image,
                "redacted_image_bytes": redacted_bytes,
            }
        )

    if external_unscanned_images > 0 and locally_masked_docs == 0:
        audit_msg = (
            f"Ingested {external_unscanned_images} external scanned image(s) without local OCR layer "
            "(routed via Private Endpoint / ZDR; post-extraction PII masking enforced)."
        )
    else:
        audit_msg = (
            f"Processed {len(docs)} file(s): masked {total_names} name(s), {total_ids} ID(s), "
            f"{total_accounts} account(s); external_zdr_images={external_unscanned_images}."
        )

    audit = _append_safe_audit(state.get("audit_trail", []), "ingest_and_mask", audit_msg, known_names)

    return {
        "sanitized_texts": sanitized_texts,
        "customer_hash": resolved_hash,
        "known_pii_names": known_names,
        "pii_summary": {
            "files_processed": len(docs),
            "locally_masked_docs": locally_masked_docs,
            "external_unscanned_images": external_unscanned_images,
            "masked_ids": total_ids,
            "masked_accounts": total_accounts,
            "masked_names": total_names,
            "customer_hash": resolved_hash,
        },
        "audit_trail": audit,
    }


def extract_documents(state: UnderwritingState) -> dict[str, Any]:
    """Node 2: Multimodal Gemini extraction (with content-based doc_index & bbox) + PII scrubbing."""
    known_names = list(state.get("known_pii_names", []))
    sanitized_items = state.get("sanitized_texts", [])

    if state.get("demo_fallback", False):
        bundle = _demo_fallback_extraction(sanitized_items)
        model_used = "demo-fallback-mock"
    else:
        parts: list[Any] = [
            'חלץ את נתוני החיתום מתוך המסמכים המצורפים (תלוש שכר ודף תנועות עו"ש ל-3 חודשים). '
            "סווג כל מסמך אך ורק לפי תוכנו הוויזואלי/טקסטואלי בפועל (התעלם משם הקובץ ומסדר ההעלאה!): "
            "הגדר ב-`payslip_doc_index` את מספר ה-`Document #<index>` שמכיל את תלוש השכר (או -1 אם לא צורף תלוש שכר), "
            "וב-`bank_statement_doc_index` את מספר ה-`Document #<index>` שמכיל את דף תנועות העו\"ש (או -1 אם לא צורף דף עו\"ש). "
            "אל תבצע שום חישוב או החלטת אשראי — חלץ אך ורק עובדות מספריות כפי שמופיעים במסמכים, "
            "וציין לכל שדה רמת ביטחון (0-1), מיקום טקסטואלי (source_ref), "
            "וקואורדינטות תיבה תוחמת משוערות `bbox` בפורמט `[ymin, xmin, ymax, xmax]` בטווח מנורמל 0 עד 1000 "
            "ביחס לתמונת המסמך הספציפית שממנה חולץ השדה (תלוש או עו\"ש). "
            "כלל חשוב לדפי עו\"ש: החזר תמיד `bbox` שמצביע ישירות על שורות התנועה עצמן בתוך הטבלה הראשית "
            "(למשל שורת זיכוי המשכורת הראשונה, שורת חיוב ההלוואה, שורת העברת שכר הדירה, שורת חיוב כרטיס האשראי, "
            "ושורת ההחזר/אכ\"מ המודגשת באדום) — לעולם אל תצביע על שורות סיכום או פוטר בתחתית המסמך!"
        ]
        for idx, item in enumerate(sanitized_items):
            doc_idx = item.get("doc_index", idx)
            fname = item["filename"]
            mime = item["mime_type"]
            parts.append(f"\n=== Document #{doc_idx}: filename={fname} ===")
            if mime.startswith("image/") and item.get("redacted_image_bytes"):
                parts.append(types.Part.from_bytes(data=item["redacted_image_bytes"], mime_type="image/png"))
            if item.get("masked_text"):
                parts.append(f"Document #{doc_idx} masked text:\n{item['masked_text']}")

        system_prompt = (
            "אתה מנוע חילוץ מסמכים פיננסיים (Document AI) לחברת ליסינג בישראל. "
            "זהה תחילה איזה Document #<index> הוא תלוש השכר (`payslip_doc_index`) ואיזה Document #<index> הוא דף העו\"ש (`bank_statement_doc_index`) "
            "על פי תוכן התמונה/טקסט בלבד ללא תלות בשם הקובץ. "
            "החזר פלט מובנה תואם סכמה בלבד כולל קואורדינטות bbox מנורמלות [ymin, xmin, ymax, xmax] (0-1000) "
            "ביחס למסמך המתאים לכל שדה. אם שם הלקוח ממוסך בתמונה או בטקסט, החזר [MASKED_NAME]."
        )
        bundle, model_used = _call_gemini_structured(
            contents=parts,
            schema_cls=ExtractionBundle,
            system_instruction=system_prompt,
        )

    # Validate doc indices against uploaded document range (-1 indicates document type not uploaded)
    num_docs = len(sanitized_items)
    if bundle.payslip_doc_index >= num_docs or bundle.payslip_doc_index < -1:
        bundle.payslip_doc_index = -1
    if bundle.bank_statement_doc_index >= num_docs or bundle.bank_statement_doc_index < -1:
        bundle.bank_statement_doc_index = -1

    # Defense-in-Depth: capture any raw customer names extracted from unmasked external images
    # and deterministically mask them before downstream nodes, memo generation, and logs!
    post_masked_names = 0
    for field_obj in (bundle.payslip.applicant_name, bundle.bank_statement.account_holder_name):
        raw_val = field_obj.value.strip()
        if raw_val and MASKED_NAME_TOKEN not in raw_val:
            if raw_val not in known_names:
                known_names.append(raw_val)
            field_obj.value = MASKED_NAME_TOKEN
            post_masked_names += 1

    pii_summary = dict(state.get("pii_summary", {}))
    pii_summary["post_extraction_masked_names"] = post_masked_names

    audit = _append_safe_audit(
        state.get("audit_trail", []),
        "extract_documents",
        f"Structured multimodal extraction + bbox grounding completed via {model_used} (post_masked_names={post_masked_names}).",
        known_names,
    )
    return {
        "extraction": bundle.model_dump(),
        "model_version": model_used,
        "known_pii_names": known_names,
        "pii_summary": pii_summary,
        "audit_trail": audit,
    }


def enrich_tafnit(state: UnderwritingState) -> dict[str, Any]:
    """Node 3: Enrich customer profile from Tafnit Core Leasing ERP adapter via correlation hash."""
    customer_hash = state.get("customer_hash", "cust_anonymous")
    known_names = state.get("known_pii_names", [])
    adapter = MockTafnitAdapter()
    profile = adapter.fetch_customer_enrichment(customer_hash=customer_hash)

    audit = _append_safe_audit(
        state.get("audit_trail", []),
        "enrich_tafnit",
        f"Tafnit enrichment for {customer_hash}: tier={profile.payment_morality_tier}, past_deals={profile.past_closed_contracts}.",
        known_names,
    )
    return {
        "tafnit_profile": profile.model_dump(),
        "audit_trail": audit,
    }


def evaluate_policy(state: UnderwritingState) -> dict[str, Any]:
    """Node 4: Pure deterministic Python policy evaluation (zero LLM math)."""
    extraction = ExtractionBundle.model_validate(state["extraction"])
    tafnit = TafnitCustomerProfile.model_validate(state["tafnit_profile"])
    requested_lease = float(state.get("requested_lease_ils", 2450.0))
    known_names = state.get("known_pii_names", [])
    policy = load_policy()

    evaluation = evaluate_policy_rules(
        extraction=extraction,
        requested_lease_ils=requested_lease,
        policy=policy,
        tafnit_profile=tafnit,
    )

    audit = _append_safe_audit(
        state.get("audit_trail", []),
        "evaluate_policy",
        (
            f"Policy {evaluation.policy_version} -> {evaluation.recommendation} "
            f"(DTI={evaluation.metrics.dti_ratio * 100:.1f}%, flags={len(evaluation.risk_flags)})."
        ),
        known_names,
    )
    return {
        "policy_evaluation": evaluation.model_dump(),
        "audit_trail": audit,
    }


def generate_memo(state: UnderwritingState) -> dict[str, Any]:
    """Node 5: LLM drafts a Hebrew Underwriting Memo from a 100% PII-masked deterministic payload."""
    evaluation = PolicyEvaluationResult.model_validate(state["policy_evaluation"])
    tafnit = TafnitCustomerProfile.model_validate(state["tafnit_profile"])
    extraction = ExtractionBundle.model_validate(state["extraction"])
    known_names = state.get("known_pii_names", [])

    if state.get("demo_fallback", False):
        memo = _demo_fallback_memo(evaluation, tafnit)
        model_used = state.get("model_version", "demo-fallback-mock")
    else:
        grounded_payload = {
            "applicant_ref": MASKED_NAME_TOKEN,
            "employer_name": mask_pii(extraction.payslip.employer_name.value, known_names=known_names),
            "seniority_years": extraction.payslip.seniority_years.value,
            "tafnit_enrichment": tafnit.model_dump(),
            "deterministic_policy_evaluation": evaluation.model_dump(),
        }
        # Defense-in-Depth: run deterministic PII masking over the entire serialized JSON prompt
        sanitized_json = mask_pii(
            json.dumps(grounded_payload, ensure_ascii=False, indent=2),
            known_names=known_names,
        )
        prompt = (
            "להלן התוצאות הדטרמיניסטיות הסופיות ממנוע החוקים ומערכת תפנית (JSON ממוסך מפרטים מזהים):\n"
            f"{sanitized_json}\n\n"
            "נסח תקציר חיתום מקצועי ותמציתי בעברית עבור חתם אנושי. "
            "חובה להסתמך אך ורק על המספרים והדגלים שב-JSON — אסור להמציא חישובים חדשים או לשנות סכומים."
        )
        system_prompt = (
            "אתה אנליסט אשראי בכיר בחברת ליסינג ישראלית. תרגם ממצאי מנוע חוקים דטרמיניסטי "
            "לתקציר מנהלים ברור וממוקד בעברית תקנית לחתם אנושי, ללא שום פרט מזהה אישי."
        )
        memo, model_used = _call_gemini_structured(
            contents=[prompt],
            schema_cls=UnderwritingMemo,
            system_instruction=system_prompt,
        )
        # Scrub generated memo output as final Defense-in-Depth safeguard
        memo = UnderwritingMemo(
            headline_he=mask_pii(memo.headline_he, known_names=known_names),
            executive_summary_he=mask_pii(memo.executive_summary_he, known_names=known_names),
            key_strengths_he=[mask_pii(s, known_names=known_names) for s in memo.key_strengths_he],
            key_risks_he=[mask_pii(r, known_names=known_names) for r in memo.key_risks_he],
            suggested_conditions_he=[mask_pii(c, known_names=known_names) for c in memo.suggested_conditions_he],
        )

    audit = _append_safe_audit(
        state.get("audit_trail", []),
        "generate_memo",
        f"Grounded PII-free Hebrew memo generated via {model_used}.",
        known_names,
    )
    return {
        "memo": memo.model_dump(),
        "model_version": model_used,
        "audit_trail": audit,
    }


def human_review(state: UnderwritingState) -> dict[str, Any]:
    """Node 6: Real LangGraph HITL interrupt() pausing graph execution until underwriter resumes."""
    evaluation = PolicyEvaluationResult.model_validate(state["policy_evaluation"])
    known_names = state.get("known_pii_names", [])

    raw_resume = interrupt(
        {
            "application_id": state.get("application_id", ""),
            "ai_recommendation": evaluation.recommendation,
            "dti_ratio": evaluation.metrics.dti_ratio,
            "risk_flag_codes": [f.code for f in evaluation.risk_flags],
            "prompt_he": "התיק ממתין להחלטת חתם אנושי (אישור / אישור בתנאים / דחייה).",
        }
    )
    decision = HumanDecision.model_validate(raw_resume)
    decision.notes = mask_pii(decision.notes, known_names=known_names)

    audit = _append_safe_audit(
        state.get("audit_trail", []),
        "human_review",
        f"Human underwriter '{decision.reviewer_name}' resumed graph with {decision.decision}.",
        known_names,
    )
    return {
        "human_decision": decision.model_dump(),
        "audit_trail": audit,
    }


def commit_decision(state: UnderwritingState) -> dict[str, Any]:
    """Node 7: Build final Salesforce REST & Tafnit Async Event payloads with PII-free Audit Trail."""
    app_id = state.get("application_id", "APP-UNKNOWN")
    evaluation = PolicyEvaluationResult.model_validate(state["policy_evaluation"])
    decision = HumanDecision.model_validate(state["human_decision"])
    customer_hash = state.get("customer_hash", "cust_anonymous")
    model_version = state.get("model_version", "unknown")
    known_names = state.get("known_pii_names", [])
    commit_ts = datetime.now(timezone.utc).isoformat()

    sf_adapter = MockSalesforceAdapter()
    tafnit_adapter = MockTafnitAdapter()

    sf_payload = sf_adapter.build_opportunity_update_payload(
        application_id=app_id,
        customer_hash=customer_hash,
        evaluation=evaluation,
        human_decision=decision,
        model_version=model_version,
        timestamp_iso=commit_ts,
    )
    tafnit_payload = tafnit_adapter.build_async_booking_event(
        application_id=app_id,
        customer_hash=customer_hash,
        evaluation=evaluation,
        human_decision=decision,
        timestamp_iso=commit_ts,
    )

    audit = _append_safe_audit(
        state.get("audit_trail", []),
        "commit_decision",
        (
            f"Generated Salesforce PATCH payload and Tafnit async event "
            f"(idempotency_key={tafnit_payload['idempotency_key']})."
        ),
        known_names,
    )
    return {
        "salesforce_payload": sf_payload,
        "tafnit_event_payload": tafnit_payload,
        "audit_trail": audit,
    }


def build_underwriting_graph(sqlite_path: str | Path | None = None):
    """Compile the 7-node LangGraph workflow with SqliteSaver (or MemorySaver fallback)."""
    builder = StateGraph(UnderwritingState)
    builder.add_node("ingest_and_mask", ingest_and_mask)
    builder.add_node("extract_documents", extract_documents)
    builder.add_node("enrich_tafnit", enrich_tafnit)
    builder.add_node("evaluate_policy", evaluate_policy)
    builder.add_node("generate_memo", generate_memo)
    builder.add_node("human_review", human_review)
    builder.add_node("commit_decision", commit_decision)

    builder.add_edge(START, "ingest_and_mask")
    builder.add_edge("ingest_and_mask", "extract_documents")
    builder.add_edge("extract_documents", "enrich_tafnit")
    builder.add_edge("enrich_tafnit", "evaluate_policy")
    builder.add_edge("evaluate_policy", "generate_memo")
    builder.add_edge("generate_memo", "human_review")
    builder.add_edge("human_review", "commit_decision")
    builder.add_edge("commit_decision", END)

    if sqlite_path:
        conn = sqlite3.connect(str(sqlite_path), check_same_thread=False)
        checkpointer = SqliteSaver(conn)
    else:
        checkpointer = MemorySaver()

    return builder.compile(checkpointer=checkpointer)
