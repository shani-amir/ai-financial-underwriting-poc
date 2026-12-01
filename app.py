"""Streamlit RTL Financial Underwriting Workbench (Vertical Slice POC)."""

from __future__ import annotations

import io
import os
import uuid
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command
from PIL import Image, ImageDraw, ImageFont

try:
    from bidi import get_display
except ImportError:
    from bidi.algorithm import get_display  # type: ignore[no-redef]

from generate_samples import SAMPLE_DIR, load_sample_document_inputs
from graph import DEFAULT_MODEL, DocumentInput, build_underwriting_graph
from rules_engine import load_policy

load_dotenv()

GROUNDING_PALETTE: list[tuple[str, tuple[int, int, int]]] = [
    ("#2563EB", (37, 99, 235)),   # Royal Blue
    ("#059669", (5, 150, 105)),   # Emerald
    ("#7C3AED", (124, 58, 237)),  # Violet
    ("#D97706", (217, 119, 6)),   # Amber
    ("#DC2626", (220, 38, 38)),   # Crimson
]


@st.cache_resource
def get_compiled_graph():
    db_path = Path(__file__).resolve().parent / "underwriting_checkpoints.sqlite"
    return build_underwriting_graph(sqlite_path=db_path)


def _load_badge_font() -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    win_bold = Path(r"C:\Windows\Fonts\arialbd.ttf")
    if win_bold.exists():
        layout = getattr(ImageFont.Layout, "BASIC", None)
        kwargs = {"layout_engine": layout} if layout is not None else {}
        return ImageFont.truetype(str(win_bold), 15, **kwargs)
    return ImageFont.load_default()


def render_grounded_document(image_bytes: bytes, annotations: list[dict[str, Any]]) -> bytes:
    """Draw colored bounding boxes and labels ([ymin, xmin, ymax, xmax] in 0-1000) over a document image."""
    if not image_bytes:
        return b""
    with Image.open(io.BytesIO(image_bytes)) as base_img:
        rgba = base_img.convert("RGBA")
        overlay = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        font = _load_badge_font()
        width, height = rgba.size

        placed_pills: list[tuple[int, int, int, int]] = []
        for ann in annotations:
            bbox = ann.get("bbox")
            if not (isinstance(bbox, list) and len(bbox) == 4):
                continue
            ymin, xmin, ymax, xmax = [max(0, min(1000, int(v))) for v in bbox]
            if ymax <= ymin or xmax <= xmin:
                continue

            x1 = int(xmin / 1000.0 * width)
            y1 = int(ymin / 1000.0 * height)
            x2 = int(xmax / 1000.0 * width)
            y2 = int(ymax / 1000.0 * height)

            rgb: tuple[int, int, int] = ann["rgb"]
            tag_text = str(get_display(ann["tag"], base_dir="R"))

            # Semi-transparent highlight box + crisp border
            draw.rectangle([x1, y1, x2, y2], fill=(*rgb, 36), outline=(*rgb, 245), width=3)

            # Compact label pill with automatic horizontal collision avoidance
            tb = draw.textbbox((0, 0), tag_text, font=font)
            tw = tb[2] - tb[0] + 12
            th = tb[3] - tb[1] + 8
            pill_y1 = max(2, y1 - th - 2)
            pill_x1 = min(max(2, x1), max(2, width - tw - 4))
            while any(
                not (pill_x1 + tw + 4 < px1 or pill_x1 > px2 + 4 or pill_y1 + th + 2 < py1 or pill_y1 > py2 + 2)
                for px1, py1, px2, py2 in placed_pills
            ):
                if pill_x1 + tw + 12 < width - tw:
                    pill_x1 += tw + 10
                else:
                    pill_y1 = min(height - th - 2, pill_y1 + th + 4)
                    break

            placed_pills.append((pill_x1, pill_y1, pill_x1 + tw, pill_y1 + th))
            draw.rounded_rectangle(
                [pill_x1, pill_y1, pill_x1 + tw, pill_y1 + th],
                radius=5,
                fill=(*rgb, 240),
            )
            draw.text((pill_x1 + 6, pill_y1 + 3), tag_text, font=font, fill=(255, 255, 255, 255))

        combined = Image.alpha_composite(rgba, overlay).convert("RGB")
        out = io.BytesIO()
        combined.save(out, format="PNG")
        return out.getvalue()


def _load_uploaded_inputs(uploaded_files: list[Any]) -> list[DocumentInput]:
    """Build list-indexed DocumentInput items (never keyed by filename, preserving duplicate generic names)."""
    docs: list[DocumentInput] = []
    for idx, uf in enumerate(uploaded_files):
        mime = uf.type or "application/octet-stream"
        if uf.name.lower().endswith(".txt"):
            mime = "text/plain"
        elif uf.name.lower().endswith(".pdf"):
            mime = "application/pdf"
        elif uf.name.lower().endswith((".png", ".jpg", ".jpeg")):
            mime = "image/png"
        docs.append(
            DocumentInput(
                filename=uf.name,
                mime_type=mime,
                raw_bytes=uf.getvalue(),
                companion_text="",
                pii_boxes=[],
            )
        )
    return docs


def _conf_badge(conf: float) -> str:
    pct = int(round(conf * 100))
    cls = "badge-approve" if conf >= 0.9 else ("badge-review" if conf >= 0.8 else "badge-reject")
    return f'<span class="badge {cls}">ביטחון: {pct}%</span>'


def _rec_badge(rec: str) -> str:
    mapping = {
        "APPROVE": ("אישור מומלץ (APPROVE)", "badge-approve"),
        "MANUAL_REVIEW": ("בדיקת חתם ידנית (MANUAL_REVIEW)", "badge-review"),
        "REJECT": ("דחייה מומלצת (REJECT)", "badge-reject"),
    }
    label, cls = mapping.get(rec, (rec, "badge-info"))
    return f'<span class="badge {cls}">{label}</span>'


def _render_side_by_side_doc(
    section_title: str,
    resolved_doc_index: int,
    doc_preview: DocumentInput | None,
    sanitized_doc: dict[str, Any] | None,
    field_specs: list[tuple[str, str, str]],
    extracted_section: dict[str, Any],
    enable_grounding_overlay: bool,
    show_redacted_pii: bool,
) -> None:
    """Render Side-by-Side Visual Source Grounding routed by content-classified doc_index."""
    st.markdown(f"### {section_title}")
    annotations: list[dict[str, Any]] = []
    enriched_fields: list[dict[str, Any]] = []

    color_idx = 0
    for key, full_label, short_tag in field_specs:
        item = extracted_section[key]
        bbox = item.get("bbox")
        has_bbox = isinstance(bbox, list) and len(bbox) == 4
        if has_bbox:
            hex_color, rgb = GROUNDING_PALETTE[color_idx % len(GROUNDING_PALETTE)]
            tag_num = color_idx + 1
            color_idx += 1
            badge_label = f"#{tag_num} {short_tag}"
            annotations.append({"bbox": bbox, "rgb": rgb, "hex": hex_color, "tag": badge_label})
        else:
            hex_color = "#CBD5E1"
            tag_num = None

        enriched_fields.append(
            {
                "key": key,
                "label": full_label,
                "item": item,
                "hex": hex_color,
                "tag_num": tag_num,
                "has_bbox": has_bbox,
            }
        )

    col_img, col_fields = st.columns([1.15, 1], gap="large")

    with col_img:
        if doc_preview and doc_preview.get("mime_type", "").startswith("image/"):
            base_bytes = (
                sanitized_doc["redacted_image_bytes"]
                if show_redacted_pii and sanitized_doc and sanitized_doc.get("redacted_image_bytes")
                else doc_preview["raw_bytes"]
            )
            display_bytes = (
                render_grounded_document(base_bytes, annotations)
                if enable_grounding_overlay and annotations
                else base_bytes
            )
            st.image(
                display_bytes,
                caption=f"מסמך מזוהה מתוכן: Document #{resolved_doc_index} ({doc_preview['filename']})",
                width="stretch",
            )
        elif sanitized_doc and sanitized_doc.get("masked_text"):
            st.markdown(f"**טקסט מסמך ממוסך (`Document #{resolved_doc_index} — {sanitized_doc['filename']}`):**")
            st.text(sanitized_doc["masked_text"])
        else:
            st.info("לא נמצא מסמך מתאים לאינדקס שסווג.")

        if sanitized_doc and sanitized_doc.get("masked_text") and doc_preview and doc_preview.get("mime_type", "").startswith("image/"):
            with st.expander("🔍 הצג שכבת טקסט ממוסכת שנשלחה ל-LLM"):
                st.text(sanitized_doc["masked_text"])

    with col_fields:
        for ef in enriched_fields:
            item = ef["item"]
            key = ef["key"]
            val = (
                f"{item['value']:,.0f} ₪"
                if isinstance(item["value"], float) and key.endswith("_ils")
                else item["value"]
            )
            pin_html = (
                f'<span class="badge" style="background:{ef["hex"]}; color:#FFFFFF; margin-left:0.4rem;">#{ef["tag_num"]}</span>'
                if ef["tag_num"]
                else ""
            )
            bbox_html = (
                f' | 🎯 <code>bbox={item["bbox"]}</code>'
                if ef["has_bbox"]
                else ""
            )
            st.markdown(
                f"""
                <div class="card" style="border-right: 5px solid {ef['hex']}; padding: 0.85rem 1rem; margin-bottom: 0.65rem;">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <div>{pin_html}<b>{ef['label']}: <span style="color:#1E40AF;">{val}</span></b></div>
                        {_conf_badge(item['confidence'])}
                    </div>
                    <div style="color:#64748B; font-size:0.81rem; margin-top:0.3rem;">
                        📍 מקור: <code>{item['source_ref']}</code>{bbox_html}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def main() -> None:
    st.set_page_config(
        page_title="מערכת חיתום ליסינג חכמה | AI Underwriting POC",
        page_icon="🚗",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Heebo:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Heebo', 'Segoe UI', Arial, sans-serif;
            direction: rtl;
            text-align: right;
        }
        .stApp {
            background-color: #F8FAFC;
        }
        pre, code, .stJson {
            direction: ltr !important;
            text-align: left !important;
        }
        .hero-banner {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
            color: #FFFFFF;
            padding: 1.35rem 1.75rem;
            border-radius: 14px;
            margin-bottom: 1.1rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.12);
        }
        .hero-banner h1 {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .hero-banner p {
            margin: 0.35rem 0 0 0;
            color: #CBD5E1;
            font-size: 0.96rem;
        }
        .card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .kpi-box {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #2563EB;
            border-radius: 10px;
            padding: 0.9rem 1rem;
            text-align: right;
        }
        .kpi-label {
            color: #64748B;
            font-size: 0.85rem;
            font-weight: 500;
        }
        .kpi-val {
            color: #0F172A;
            font-size: 1.45rem;
            font-weight: 700;
            margin-top: 0.2rem;
        }
        .badge {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
        }
        .badge-approve { background: #DCFCE7; color: #166534; }
        .badge-review  { background: #FEF3C7; color: #92400E; }
        .badge-reject  { background: #FEE2E2; color: #991B1B; }
        .badge-info    { background: #DBEAFE; color: #1E40AF; }
        .flag-critical {
            background: #FEF2F2; border-right: 5px solid #DC2626;
            padding: 0.85rem 1rem; border-radius: 8px; margin-bottom: 0.65rem;
        }
        .flag-high {
            background: #FFFBEB; border-right: 5px solid #D97706;
            padding: 0.85rem 1rem; border-radius: 8px; margin-bottom: 0.65rem;
        }
        .flag-medium {
            background: #EFF6FF; border-right: 5px solid #2563EB;
            padding: 0.85rem 1rem; border-radius: 8px; margin-bottom: 0.65rem;
        }
        .interrupt-banner {
            background: #FFF7ED;
            border: 2px solid #F97316;
            border-radius: 12px;
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if "thread_id" not in st.session_state:
        st.session_state.thread_id = None
    if "uploaded_preview" not in st.session_state:
        st.session_state.uploaded_preview = []
    if "last_error" not in st.session_state:
        st.session_state.last_error = None

    policy_cfg = load_policy()
    graph = get_compiled_graph()

    # ---------------- Sidebar ---------------- #
    with st.sidebar:
        st.markdown("### ⚙️ הגדרות תיק חיתום")
        source_mode = st.radio(
            "מקור מסמכי התיק:",
            options=["תיק דמה מובנה — דניאל לוי", "העלאת מסמכים ידנית"],
            index=0,
        )

        uploaded_files = []
        if source_mode == "העלאת מסמכים ידנית":
            uploaded_files = st.file_uploader(
                'העלה תלוש שכר ודף עו"ש (PNG/JPG/PDF/TXT)',
                type=["png", "jpg", "jpeg", "pdf", "txt"],
                accept_multiple_files=True,
            )

        requested_lease = st.number_input(
            "תשלום ליסינג חודשי מבוקש (₪):",
            min_value=500,
            max_value=15000,
            value=2450,
            step=50,
        )

        st.divider()
        api_key_configured = bool(
            os.getenv("GEMINI_API_KEY", "").strip()
            and os.getenv("GEMINI_API_KEY", "").strip() != "your_gemini_api_key_here"
        )
        configured_model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL

        if api_key_configured:
            st.caption(f"🟢 Gemini API מוגדר (`{configured_model}`)")
        else:
            st.warning("לא זוהה `GEMINI_API_KEY` ב-`.env`. ניתן להפעיל מצב Demo Fallback להדגמה מיידית.")

        demo_fallback = st.toggle(
            "מצב Demo Fallback (ללא קריאת רשת)",
            value=False,
            help="ברירת המחדל היא קריאה חיה ל-Gemini. הפעל מתג זה רק במקרה של היעדר מפתח או תקלת רשת.",
        )

        run_clicked = st.button("🚀 הרץ תהליך חיתום מקצה לקצה", type="primary", width="stretch")

        st.divider()
        st.markdown("### 📜 Policy-as-Code (`policy.json`)")
        st.markdown(
            f'<span class="badge badge-info">גרסה: {policy_cfg["policy_version"]}</span>',
            unsafe_allow_html=True,
        )
        with st.expander("הצג ספי מדיניות פעילים"):
            st.json(policy_cfg)

    # ---------------- Header ---------------- #
    st.markdown(
        """
        <div class="hero-banner">
            <h1>🚗 מערכת חיתום פיננסי חכמה — ליסינג פרטי (AI Underwriting Workbench)</h1>
            <p>ארכיטקטורת Vertical Slice ארגונית: מיסוך PII דטרמיניסטי (Defense-in-Depth) • Visual Source Grounding (bbox) • מנוע חוקים דטרמיניסטי • עצירת HITL אמיתית ב-LangGraph • אינטגרציית תפנית ו-Salesforce</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------- Run Workflow Trigger ---------------- #
    if run_clicked:
        st.session_state.last_error = None
        if source_mode == "תיק דמה מובנה — דניאל לוי":
            docs_to_run = [DocumentInput(**d) for d in load_sample_document_inputs(SAMPLE_DIR)]
        else:
            if not uploaded_files:
                st.error("יש להעלות לפחות מסמך אחד או לבחור בתיק הדמה המובנה.")
                docs_to_run = []
            else:
                docs_to_run = _load_uploaded_inputs(uploaded_files)

        if docs_to_run:
            new_thread_id = f"UW-{uuid.uuid4().hex[:8].upper()}"
            st.session_state.thread_id = new_thread_id
            st.session_state.uploaded_preview = docs_to_run
            config = {"configurable": {"thread_id": new_thread_id}}

            with st.spinner("מריץ צינור LangGraph: מיסוך PII ⬅️ חילוץ מולטימודלי + Grounding ⬅️ העשרת תפנית ⬅️ מנוע חוקים ⬅️ ניסוח תקציר..."):
                try:
                    graph.invoke(
                        {
                            "application_id": new_thread_id,
                            "requested_lease_ils": float(requested_lease),
                            "demo_fallback": bool(demo_fallback),
                            "documents": docs_to_run,
                        },
                        config=config,
                    )
                except Exception as exc:  # noqa: BLE001
                    st.session_state.last_error = str(exc)

    if st.session_state.last_error:
        st.error(f"⚠️ שגיאת הרצה: {st.session_state.last_error}")
        st.info("💡 טיפ: ודא שמשתנה `GEMINI_API_KEY` מוגדר בקובץ `.env`, או הפעל את מתג **Demo Fallback** בסרגל הצד.")

    if not st.session_state.thread_id:
        st.markdown(
            """
            <div class="card">
                <h4>👋 מוכן להדגמה</h4>
                <p>בחר בסרגל הצד את <b>תיק הדמה המובנה (דניאל לוי)</b> או העלה מסמכים, ולחץ על <b>"הרץ תהליך חיתום מקצה לקצה"</b> כדי להתחיל ריצת LangGraph חיה עד לעצירת ה-HITL לחתם.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    active_config = {"configurable": {"thread_id": st.session_state.thread_id}}
    snapshot = graph.get_state(active_config)
    state_vals: dict[str, Any] = snapshot.values or {}

    if not state_vals.get("extraction"):
        return

    is_paused_at_hitl = "human_review" in (snapshot.next or ())
    is_completed = bool(state_vals.get("salesforce_payload"))

    status_col1, status_col2, status_col3, status_col4 = st.columns(4)
    with status_col1:
        st.markdown(f"**מזהה בקשה:** `{state_vals.get('application_id')}`")
    with status_col2:
        st.markdown(f"**מודל פעיל:** `{state_vals.get('model_version')}`")
    with status_col3:
        eval_rec = state_vals.get("policy_evaluation", {}).get("recommendation", "")
        st.markdown(f"**המלצת מנוע חוקים:** {_rec_badge(eval_rec)}", unsafe_allow_html=True)
    with status_col4:
        if is_paused_at_hitl:
            st.markdown(
                '**סטטוס גרף:** <span class="badge badge-review">⏸️ עצור ב-interrupt (ממתין לחתם)</span>',
                unsafe_allow_html=True,
            )
        elif is_completed:
            st.markdown(
                '**סטטוס גרף:** <span class="badge badge-approve">✅ הושלם ונכתב ל-Audit</span>',
                unsafe_allow_html=True,
            )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📄 1. אימות מקור (Visual Grounding) ומיסוך PII",
            "🧮 2. מנוע חוקים דטרמיניסטי והצלבות",
            "🧑‍⚖️ 3. תקציר AI והחלטת חתם (HITL)",
            "🔌 4. Payloads ל-Salesforce, תפנית ו-Audit Trail",
        ]
    )

    # ==================== TAB 1: PII Banner & Side-by-Side Visual Grounding ==================== #
    with tab1:
        pii_sum = state_vals.get("pii_summary", {})
        ext_images = int(pii_sum.get("external_unscanned_images", 0))
        local_docs = int(pii_sum.get("locally_masked_docs", 0))

        if ext_images > 0:
            st.markdown(
                """
                <div class="card" style="background:#FFFBEB; border-color:#FCD34D; border-right: 5px solid #D97706;">
                    <b>🔒 שקיפות פרטיות:</b>
                    תמונה סרוקה חיצונית (ללא שכבת OCR מקומית) — מועברת לחילוץ במצב <b>Private Endpoint / ZDR</b>;
                    מיסוך PII דטרמיניסטי מופעל על הפלט לפני שלב הניסוח והלוגים.
                </div>
                """,
                unsafe_allow_html=True,
            )
        if local_docs > 0:
            st.markdown(
                f"""
                <div class="card" style="background:#EFF6FF; border-color:#BFDBFE; border-right: 5px solid #2563EB;">
                    <b>🛡️ שכבת מיסוך PII דטרמיניסטית מקומית (Pre-LLM Redaction):</b>
                    מוסכו <b>{pii_sum.get('masked_names', 0)}</b> מופעי שם לקוח (<code>[MASKED_NAME]</code>),
                    <b>{pii_sum.get('masked_ids', 0)}</b> מספרי ת"ז (<code>[MASKED_ID]</code>),
                    ו-<b>{pii_sum.get('masked_accounts', 0)}</b> מספרי חשבון בנק (<code>[MASKED_ACCOUNT]</code>) |
                    מזהה התאמה חד-כיווני לתפנית: <code>{pii_sum.get('customer_hash')}</code>
                </div>
                """,
                unsafe_allow_html=True,
            )

        ctrl_col1, ctrl_col2 = st.columns(2)
        with ctrl_col1:
            enable_grounding = st.checkbox(
                "🎯 הדגש מקורות נתונים צבעוניים על גבי המסמך (Visual Source Grounding)",
                value=True,
            )
        with ctrl_col2:
            show_redacted = st.checkbox(
                "🕶️ הצג השחרת PII ויזואלית שנשלחה בפועל ל-Gemini",
                value=False,
            )

        extraction = state_vals["extraction"]
        preview_docs = st.session_state.uploaded_preview
        sanitized_list = state_vals.get("sanitized_texts", [])

        payslip_idx = int(extraction.get("payslip_doc_index", 0))
        bank_idx = int(extraction.get("bank_statement_doc_index", 1))

        payslip_doc = preview_docs[payslip_idx] if 0 <= payslip_idx < len(preview_docs) else None
        payslip_san = sanitized_list[payslip_idx] if 0 <= payslip_idx < len(sanitized_list) else None
        bank_doc = preview_docs[bank_idx] if 0 <= bank_idx < len(preview_docs) else None
        bank_san = sanitized_list[bank_idx] if 0 <= bank_idx < len(sanitized_list) else None

        payslip_specs = [
            ("net_salary_ils", "שכר נטו לתשלום בתלוש", "שכר נטו"),
            ("gross_salary_ils", "שכר ברוטו", "ברוטו"),
            ("seniority_years", "ותק תעסוקתי (שנים)", "ותק"),
            ("employer_name", "שם המעסיק", "מעסיק"),
            ("applicant_name", "מבקש (ממוסך)", "מבקש"),
        ]
        bank_specs = [
            ("verified_monthly_salary_ils", 'זיכוי משכורת מאומת בעו"ש', "זיכוי משכורת"),
            ("existing_monthly_loan_ils", "החזר הלוואות קיימות", "הלוואה"),
            ("recurring_rent_ils", "העברת שכר דירה קבועה", 'שכ"ד'),
            ("avg_credit_card_ils", "חיוב אשראי חודשי ממוצע", "אשראי"),
            ("nsf_return_count", 'אירועי החזרת הו"ק / אכ"מ', 'אכ"מ'),
            ("account_holder_name", "בעל חשבון (ממוסך)", "בעל חשבון"),
        ]

        _render_side_by_side_doc(
            section_title="📑 אימות צד-לצד: תלוש שכר מול שדות מחולצים",
            resolved_doc_index=payslip_idx,
            doc_preview=payslip_doc,
            sanitized_doc=payslip_san,
            field_specs=payslip_specs,
            extracted_section=extraction["payslip"],
            enable_grounding_overlay=enable_grounding,
            show_redacted_pii=show_redacted,
        )

        st.divider()

        _render_side_by_side_doc(
            section_title='🏦 אימות צד-לצד: דף תנועות עו"ש (3 חודשים) מול שדות מחולצים',
            resolved_doc_index=bank_idx,
            doc_preview=bank_doc,
            sanitized_doc=bank_san,
            field_specs=bank_specs,
            extracted_section=extraction["bank_statement"],
            enable_grounding_overlay=enable_grounding,
            show_redacted_pii=show_redacted,
        )

    # ==================== TAB 2 ==================== #
    with tab2:
        pe = state_vals["policy_evaluation"]
        metrics = pe["metrics"]
        tafnit = state_vals["tafnit_profile"]

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(
                f"""
                <div class="kpi-box">
                    <div class="kpi-label">הכנסה חודשית מאומתת (עו"ש)</div>
                    <div class="kpi-val">{metrics['verified_income_ils']:,.0f} ₪</div>
                    <div style="font-size:0.8rem; color:#DC2626;">בתלוש: {metrics['payslip_net_salary_ils']:,.0f} ₪ (פער {metrics['salary_discrepancy_ils']:,.0f} ₪)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                f"""
                <div class="kpi-box">
                    <div class="kpi-label">יחס החזר חוב ישיר (DTI)</div>
                    <div class="kpi-val">{metrics['dti_ratio'] * 100:.1f}%</div>
                    <div style="font-size:0.8rem; color:#64748B;">סף מדיניות: {policy_cfg['max_dti_ratio'] * 100:.0f}% (קצה: {policy_cfg['hard_max_dti_ratio'] * 100:.0f}%)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k3:
            disp_color = (
                "#DC2626" if metrics["disposable_income_ils"] < policy_cfg["min_disposable_income_ils"] else "#16A34A"
            )
            st.markdown(
                f"""
                <div class="kpi-box">
                    <div class="kpi-label">הכנסה פנויה נטו (לאחר כל ההוצאות)</div>
                    <div class="kpi-val" style="color:{disp_color};">{metrics['disposable_income_ils']:,.0f} ₪</div>
                    <div style="font-size:0.8rem; color:#64748B;">מינימום מומלץ: {policy_cfg['min_disposable_income_ils']:,.0f} ₪</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k4:
            st.markdown(
                f"""
                <div class="kpi-box">
                    <div class="kpi-label">אירועי אכ"מ / החזרות הו"ק</div>
                    <div class="kpi-val" style="color:{'#DC2626' if metrics['nsf_return_count'] > 0 else '#16A34A'};">{metrics['nsf_return_count']}</div>
                    <div style="font-size:0.8rem; color:#64748B;">משטר מדיניות: {policy_cfg['nsf_knockout_type']} Knock-Out</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        rec_col1, rec_col2 = st.columns([3, 2])

        with rec_col1:
            st.markdown("#### 🚩 דגלי סיכון וחוקי מדיניות (Deterministic Risk Flags)")
            if not pe["risk_flags"]:
                st.success("לא זוהו דגלי סיכון — התיק עומד בכל ספי המדיניות לאישור אוטומטי.")
            for flag in pe["risk_flags"]:
                css = (
                    "flag-critical"
                    if flag["severity"] == "CRITICAL"
                    else ("flag-high" if flag["severity"] == "HIGH" else "flag-medium")
                )
                st.markdown(
                    f"""
                    <div class="{css}">
                        <b>[{flag['severity']}] {flag['title_he']} (<code>{flag['code']}</code>)</b>
                        <div style="margin-top:0.25rem; font-size:0.93rem;">{flag['detail_he']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with rec_col2:
            st.markdown("#### 🏢 העשרת מערכת ליבה — תפנית (ERP)")
            st.markdown(
                f"""
                <div class="card">
                    <div><b>סיווג מוסר תשלומים:</b> <span class="badge badge-approve">{tafnit['payment_morality_tier']}</span></div>
                    <p style="margin-top:0.6rem;">{tafnit['summary_he']}</p>
                    <ul style="margin-bottom:0; color:#334155; font-size:0.9rem;">
                        <li>חוזים קודמים שנסגרו תקין: <b>{tafnit['past_closed_contracts']}</b></li>
                        <li>חשיפה פעילה נוכחית: <b>{tafnit['active_exposure_ils']:,.0f} ₪</b></li>
                        <li>פיגורי תשלום היסטוריים: <b>{tafnit['historical_late_payments']}</b></li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("#### 📊 פירוק תזרים חודשי דטרמיניסטי")
            st.markdown(
                f"""
                <div class="card" style="font-size:0.92rem;">
                    <div>➕ זיכוי שכר מאומת בבנק: <b>{metrics['verified_income_ils']:,.0f} ₪</b></div>
                    <div>➖ הלוואה קיימת בעו"ש: <b>{metrics['existing_loans_ils']:,.0f} ₪</b></div>
                    <div>➖ החזר ליסינג מבוקש: <b>{metrics['requested_lease_ils']:,.0f} ₪</b></div>
                    <div>➖ שכר דירה חוזר (3 חודשים): <b>{metrics['recurring_rent_ils']:,.0f} ₪</b></div>
                    <div>➖ חיוב אשראי ממוצע: <b>{metrics['avg_credit_card_ils']:,.0f} ₪</b></div>
                    <hr style="margin:0.5rem 0;">
                    <div><b>🟰 יתרה פנויה נטו לחודש: {metrics['disposable_income_ils']:,.0f} ₪</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ==================== TAB 3 ==================== #
    with tab3:
        memo = state_vals["memo"]
        st.markdown(
            f"""
            <div class="card">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <h4 style="margin:0;">📝 תקציר חיתום מנוסח AI (Strictly Grounded & PII-Free Memo)</h4>
                    {_rec_badge(pe['recommendation'])}
                </div>
                <p style="font-weight:600; color:#1E3A8A; margin-top:0.6rem;">{memo['headline_he']}</p>
                <p style="line-height:1.6;">{memo['executive_summary_he']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.markdown("##### ✅ נקודות חוזקה מבוססות נתונים")
            for s in memo["key_strengths_he"]:
                st.markdown(f"- {s}")
        with m_col2:
            st.markdown("##### ⚠️ גורמי סיכון ופערים לתשומת לב החתם")
            for r in memo["key_risks_he"]:
                st.markdown(f"- {r}")

        if memo.get("suggested_conditions_he"):
            st.markdown("##### 💡 תנאים מתלים / בטוחות מוצעות לשיקול החתם")
            for c in memo["suggested_conditions_he"]:
                st.markdown(f"- {c}")

        st.divider()

        if is_paused_at_hitl:
            interrupt_payload = (
                snapshot.tasks[0].interrupts[0].value if snapshot.tasks and snapshot.tasks[0].interrupts else {}
            )
            st.markdown(
                """
                <div class="interrupt-banner">
                    <b>⏸️ עצירת LangGraph אמיתית פעילה (Node: <code>human_review</code> via <code>interrupt()</code>)</b><br>
                    התהליך שמר Checkpoint ב-SQLite וממתין להחלטת חתם אנושי לפני הפקת פקודות הכתיבה לתפנית ול-Salesforce.
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander("🔍 הצג מצב Checkpoint ו-Interrupt גולמי מ-LangGraph"):
                st.json({"next_nodes": list(snapshot.next), "interrupt_payload": interrupt_payload})

            with st.form("human_underwriter_form"):
                st.markdown("#### 🧑‍⚖️ הזנת החלטת חתם אנושי (Human-in-the-Loop)")
                f_col1, f_col2 = st.columns([1, 2])
                with f_col1:
                    reviewer_name = st.text_input("שם החתם המאשר:", value="רונית כהן — חתמת אשראי בכירה")
                    decision_choice = st.selectbox(
                        "החלטת חיתום סופית:",
                        options=[
                            ("APPROVED_WITH_CONDITIONS", "אישור בתנאים (מתלה בבטוחות / הבהרת שכר)"),
                            ("APPROVED", "אישור מלא ללא תנאים"),
                            ("REJECTED", "דחיית הבקשה"),
                        ],
                        format_func=lambda x: x[1],
                    )
                with f_col2:
                    reviewer_notes = st.text_area(
                        "נימוקי חתם ותנאים מתלים לתיעוד ב-Salesforce ובתפנית:",
                        placeholder="לדוגמה: מאושר בכפוף להצגת אישור מעסיק על ניכוי הלוואה בתלוש והעמדת מקדמה של 15%...",
                        height=110,
                    )

                resume_submitted = st.form_submit_button("✅ חתום והמשך ריצת גרף (LangGraph Resume)", type="primary")

                if resume_submitted:
                    graph.invoke(
                        Command(
                            resume={
                                "decision": decision_choice[0],
                                "reviewer_name": reviewer_name,
                                "notes": reviewer_notes.strip(),
                            }
                        ),
                        config=active_config,
                    )
                    st.rerun()
        elif state_vals.get("human_decision"):
            hd = state_vals["human_decision"]
            notes_suffix = f" | הערות: {hd['notes']}" if hd.get("notes") else ""
            st.success(
                f"✅ החלטת חתם נחתמה והגרף הושלם: **{hd['decision']}** על ידי **{hd['reviewer_name']}**{notes_suffix}"
            )

    # ==================== TAB 4 ==================== #
    with tab4:
        if not is_completed:
            st.info(
                "⏳ ה-Payloads למערכות הליבה (Salesforce ו-תפנית) יופקו אוטומטית מיד לאחר חתימת החתם בטאב 3 (`commit_decision`)."
            )
        else:
            sf_payload = state_vals["salesforce_payload"]
            tafnit_payload = state_vals["tafnit_event_payload"]

            p_col1, p_col2 = st.columns(2)
            with p_col1:
                st.markdown("#### ☁️ Salesforce CRM — REST API Payload")
                st.caption("עדכון סינכרוני של אובייקט החיתום וה-Opportunity כולל שדות Audit מלאים:")
                st.json(sf_payload)
            with p_col2:
                st.markdown("#### 🏛️ Tafnit Core ERP — Async Outbox Event")
                st.caption(
                    f"אירוע אסינכרוני מוגן מפני כפילויות באמצעות `idempotency_key`: `{tafnit_payload['idempotency_key']}`"
                )
                st.json(tafnit_payload)

        st.markdown("#### 📋 יומן בקרה מלא (End-to-End PII-Free Audit Trail)")
        audit_rows = state_vals.get("audit_trail", [])
        if audit_rows:
            st.dataframe(audit_rows, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
