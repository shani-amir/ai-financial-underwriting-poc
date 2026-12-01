# AI Financial Underwriting System — Architecture & Vertical Slice POC

An end-to-end **Vertical Slice POC** demonstrating an enterprise-grade AI financial underwriting workflow for retail automotive leasing. Built to showcase strict **Separation of Concerns**, **Defense-in-Depth PII protection**, **Visual Source Grounding**, **Policy-as-Code deterministic evaluation**, and **Stateful Human-in-the-Loop (HITL)** orchestration.

---

## Business Problem & Architectural Thesis

Manual retail leasing underwriting suffers from slow turnaround times, inconsistent manual calculations across documents (payslips vs. multi-month bank statements), and fragmented handoffs between CRM and core leasing ERP systems. Conversely, naive "all-in-LLM" approaches introduce unacceptable hallucination and compliance risks when computing financial ratios or handling raw customer PII.

This system enforces a strict **Hybrid Enterprise Architecture**:

1. **Multimodal LLM Strictly for Perception & Narrative (Zero LLM Math):**
   - Google Gemini (`google-genai` SDK with structured Pydantic v2 schemas) performs content-based document classification, multimodal field extraction with `confidence` scores, textual `source_ref`, and normalized `[ymin, xmin, ymax, xmax]` bounding boxes (**Visual Source Grounding**).
   - After deterministic evaluation, the LLM drafts a concise Hebrew **Underwriting Memo** strictly grounded in verified rule-engine outputs.
2. **Pure Deterministic Python Rules Engine & Policy-as-Code:**
   - All financial ratios (**DTI** anchored to verified bank salary credits, net disposable cashflow after recurring obligations), **Cross-Document Reconciliation** (payslip net vs. actual bank deposit gap), and **NSF / Returned Direct Debit (`אכ"מ`)** knock-out rules execute in pure deterministic Python against an external `policy.json` configuration.
3. **Defense-in-Depth PII Protection:**
   - Deterministic regex and Known-Entity masking redact customer names (`[MASKED_NAME]`), 9-digit Israeli IDs (`[MASKED_ID]`), and bank account numbers (`[MASKED_ACCOUNT]`) while preserving dates, amounts, and transaction descriptions.
   - Internal ERP lookups rely on non-reversible SHA-256 correlation hashes; external scanned images without a local OCR layer are transparently flagged under Private Endpoint / Zero-Data-Retention (ZDR) governance with post-extraction PII scrubbing prior to memo generation and audit logging.
4. **Stateful HITL Orchestration (`LangGraph`):**
   - A 7-node `StateGraph` backed by `SqliteSaver` pauses execution via a real LangGraph `interrupt()` at the human review gate and resumes via `Command(resume=...)` only upon human underwriter sign-off.
5. **Decoupled Enterprise Integration Adapters:**
   - Clean protocol interfaces generate synchronous REST `PATCH` payloads for **Salesforce CRM** (with full `Audit_Trail__c` metadata) and asynchronous outbox events for **Tafnit Core ERP** protected by deterministic SHA-256 `idempotency_key` tokens.

---

## Workflow Pipeline (`LangGraph`)

```text
[START]
   │
   ▼
1. ingest_and_mask   ──► Deterministic PII masking + SHA-256 ERP correlation hash
   │
   ▼
2. extract_documents ──► Multimodal Gemini structured output + content doc_index + bbox grounding
   │
   ▼
3. enrich_tafnit     ──► Historical contract & payment morality lookup via TafnitAdapter
   │
   ▼
4. evaluate_policy   ──► Pure Python rules engine against external policy.json (Zero LLM Math)
   │
   ▼
5. generate_memo     ──► Strictly grounded, PII-free Hebrew Underwriting Memo
   │
   ▼
6. human_review      ──► Real LangGraph interrupt() checkpointed to SQLite (HITL Gate)
   │  (Command(resume=...))
   ▼
7. commit_decision   ──► Salesforce REST PATCH + Tafnit Async Outbox Event (idempotency_key)
   │
   ▼
 [END]
```

---

## Project Structure

| File | Responsibility |
| :--- | :--- |
| `policy.json` | External **Policy-as-Code** thresholds (`max_dti_ratio`, `salary_discrepancy_threshold_ils`, `nsf_knockout_type`, `policy_version`). |
| `schemas.py` | Pydantic v2 contracts for multimodal extraction (`value`, `confidence`, `source_ref`, `bbox`), policy metrics, memos, and human decisions. |
| `pii.py` | Deterministic regex & Known-Entity PII masking (`[MASKED_NAME]`, `[MASKED_ID]`, `[MASKED_ACCOUNT]`) and SHA-256 correlation hashing. |
| `rules_engine.py` | Pure Python deterministic underwriting engine (DTI, disposable cashflow, cross-document salary reconciliation, NSF knock-outs). |
| `adapters.py` | Decoupled `TafnitAdapter` (enrichment + idempotent async booking event) and `SalesforceAdapter` (REST `PATCH` + audit metadata). |
| `graph.py` | 7-node `LangGraph` state machine with `SqliteSaver`, Gemini model fallback/retry logic, `interrupt()`, and `Command(resume=...)`. |
| `app.py` | Hebrew RTL `Streamlit` workbench featuring Side-by-Side Visual Source Grounding overlays, risk flags, HITL sign-off, and JSON payload inspection. |
| `generate_samples.py` | Generates crisp synthetic Hebrew PNG & TXT financial documents (`sample_docs/`) for the built-in retail leasing case. |
| `slides.html` | Interactive architecture presentation deck accompanying the system walkthrough. |
| `tests/test_engine.py` | Automated `pytest` suite covering PII masking, DTI math, salary discrepancy, NSF knock-outs, idempotency keys, and content-based document routing. |

---

## Quick Start

### 1. Create Virtual Environment & Install Dependencies

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and set your Gemini API key (a built-in **Demo Fallback** toggle is also available in the UI sidebar for offline inspection):

```powershell
Copy-Item .env.example .env
```

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

### 3. Generate Synthetic Sample Documents (Optional — Pre-Generated in `sample_docs/`)

```powershell
python generate_samples.py
```

### 4. Run Automated Tests

```powershell
pytest -v
```

### 5. Launch the Underwriting Workbench

```powershell
streamlit run app.py
```
