"""Generate crisp Hebrew sample financial documents (PNG + TXT backup + PII box manifest).

Scenario: Daniel Levy ("דניאל לוי"), retail car lease request of 2,450 ILS/month.
1. Payslip: Tech-Nova Solutions Ltd, seniority 2.5 yrs, gross 25,000 ILS, net 18,500 ILS, ID 034829104.
2. Bank Statement (3 months): Account 445812, actual salary credit 16,200 ILS/month (2,300 ILS gap!),
   existing loan 2,800 ILS/month, recurring rent 5,200 ILS/month (3 consecutive months),
   average credit card 4,800 ILS/month, and 1 NSF return event (אכ"מ) in month 2.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

try:
    from bidi import get_display
except ImportError:
    from bidi.algorithm import get_display  # type: ignore[no-redef]

SAMPLE_DIR = Path(__file__).resolve().parent / "sample_docs"


def _rtl(text: str) -> str:
    """Convert logical Hebrew string into visual order for Pillow rendering."""
    return str(get_display(text, base_dir="R"))


def _load_fonts() -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, ...]:
    win_fonts = Path(r"C:\Windows\Fonts")
    regular_candidates = [win_fonts / "arial.ttf", win_fonts / "segoeui.ttf", win_fonts / "tahoma.ttf"]
    bold_candidates = [win_fonts / "arialbd.ttf", win_fonts / "segoeuib.ttf", win_fonts / "tahomabd.ttf"]

    reg_path = next((p for p in regular_candidates if p.exists()), None)
    bold_path = next((p for p in bold_candidates if p.exists()), reg_path)

    if reg_path and bold_path:
        layout = getattr(ImageFont.Layout, "BASIC", None)
        kwargs = {"layout_engine": layout} if layout is not None else {}
        return (
            ImageFont.truetype(str(bold_path), 27, **kwargs),  # title
            ImageFont.truetype(str(bold_path), 19, **kwargs),  # section header
            ImageFont.truetype(str(reg_path), 18, **kwargs),   # body
            ImageFont.truetype(str(bold_path), 18, **kwargs),  # body bold
            ImageFont.truetype(str(reg_path), 15, **kwargs),   # small
        )
    default = ImageFont.load_default()
    return default, default, default, default, default


def _draw_right(
    draw: ImageDraw.ImageDraw, x_right: int, y: int, text: str, font, fill=(15, 23, 42)
) -> tuple[int, int, int, int]:
    visual = _rtl(text)
    bbox = draw.textbbox((0, 0), visual, font=font)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = x_right - w
    draw.text((x, y), visual, font=font, fill=fill)
    return (x - 4, y - 2, x_right + 4, y + h + 4)


def _draw_ltr(
    draw: ImageDraw.ImageDraw, x_left: int, y: int, text: str, font, fill=(15, 23, 42)
) -> tuple[int, int, int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    draw.text((x_left, y), text, font=font, fill=fill)
    return (x_left - 4, y - 2, x_left + w + 4, y + h + 4)


def generate_payslip(out_dir: Path) -> dict[str, Any]:
    f_title, f_sec, f_body, f_bold, f_small = _load_fonts()
    width, height = 980, 680
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Top corporate banner
    draw.rectangle([0, 0, width, 86], fill=(30, 58, 138))
    _draw_right(draw, 940, 20, "תלוש משכורת — אוקטובר 2026", f_title, fill=(255, 255, 255))
    _draw_right(draw, 940, 54, 'מעסיק: טק-נובה פתרונות בע"מ | ח.פ 514920381 | הרצליה פיתוח', f_small, fill=(219, 234, 254))

    # Employee Metadata Box (separate label & customer name for precise visual PII redaction)
    draw.rounded_rectangle([35, 108, 945, 225], radius=8, fill=(248, 250, 252), outline=(203, 213, 225), width=2)
    lbl_box = _draw_right(draw, 920, 122, "שם עובד:", f_bold)
    name_box = _draw_right(draw, lbl_box[0] - 8, 122, "דניאל לוי", f_bold)
    _draw_right(draw, 920, 156, "תפקיד: מהנדס מערכות מידע", f_body)
    _draw_right(draw, 920, 188, "ותק בחברה: 2.5 שנים | תחילת עבודה: 01/05/2024", f_bold, fill=(30, 64, 175))

    _draw_right(draw, 430, 122, 'מספר ת"ז:', f_bold)
    id_box = _draw_ltr(draw, 215, 122, "034829104", f_bold, fill=(15, 23, 42))
    _draw_right(draw, 430, 156, "היקף משרה: 100% - משרה מלאה", f_body)
    _draw_right(draw, 430, 188, "בנק להעברת שכר: בנק לאומי 10 | סניף 812", f_small)

    # Earnings & Deductions Table
    draw.rectangle([35, 250, 945, 290], fill=(226, 232, 240))
    _draw_right(draw, 920, 260, "פירוט תשלומים וניכויים", f_sec)
    _draw_right(draw, 220, 260, 'סכום בש"ח', f_sec)

    rows = [
        ("שכר יסוד חודשי", "21,500.00 ₪", False),
        ("תוספת שעות נוספות גלובליות", "3,500.00 ₪", False),
        ('סה"כ תשלומים — שכר ברוטו', "25,000.00 ₪", True),
        ("ניכוי מס הכנסה", "-3,650.00 ₪", False),
        ("ניכוי ביטוח לאומי ודמי בריאות", "-1,550.00 ₪", False),
        ("הפרשות עובד לפנסיה וקרן השתלמות", "-1,300.00 ₪", False),
    ]
    y = 308
    for label, amount, is_bold in rows:
        font_use = f_bold if is_bold else f_body
        if is_bold:
            draw.rectangle([35, y - 6, 945, y + 30], fill=(241, 245, 249))
        _draw_right(draw, 920, y, label, font_use)
        _draw_ltr(draw, 70, y, amount, font_use)
        draw.line([35, y + 32, 945, y + 32], fill=(226, 232, 240), width=1)
        y += 42

    # Net Salary Highlight Box
    draw.rounded_rectangle([35, 575, 945, 645], radius=8, fill=(239, 246, 255), outline=(37, 99, 235), width=2)
    _draw_right(draw, 920, 596, "שכר נטו לתשלום:", f_title, fill=(30, 58, 138))
    _draw_ltr(draw, 70, 596, "18,500.00 ₪", f_title, fill=(30, 58, 138))

    png_path = out_dir / "payslip_daniel_levy.png"
    txt_path = out_dir / "payslip_daniel_levy.txt"
    img.save(png_path, format="PNG")

    txt_content = (
        "תלוש משכורת - אוקטובר 2026\n"
        'מעסיק: טק-נובה פתרונות בע"מ\n'
        'שם עובד: דניאל לוי | ת"ז: 034829104\n'
        "ותק: 2.5 שנים | משרה מלאה 100%\n"
        "----------------------------------------\n"
        "שכר יסוד: 21,500 ₪\n"
        "שעות נוספות גלובליות: 3,500 ₪\n"
        'סה"כ שכר ברוטו: 25,000 ₪\n'
        'סה"כ ניכויי חובה וגמל: 6,500 ₪\n'
        "שכר נטו לתשלום: 18,500 ₪\n"
    )
    txt_path.write_text(txt_content, encoding="utf-8")
    return {
        "png": png_path.name,
        "txt": txt_path.name,
        "pii_boxes": [list(id_box), list(name_box)],
    }


def generate_bank_statement(out_dir: Path) -> dict[str, Any]:
    f_title, f_sec, f_body, f_bold, f_small = _load_fonts()
    width, height = 1040, 860
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Header
    draw.rectangle([0, 0, width, 86], fill=(15, 23, 42))
    _draw_right(
        draw, 1000, 18, 'ריכוז תנועות בחשבון עו"ש — 3 חודשים: 08/2026 עד 10/2026', f_title, fill=(255, 255, 255)
    )
    _draw_right(draw, 1000, 54, 'בנק לאומי לישראל בע"מ | סניף 812 | מטבע: ש"ח', f_small, fill=(203, 213, 225))

    # Account holder box (separate label & customer name for precise visual PII redaction)
    draw.rounded_rectangle([30, 104, 1010, 174], radius=8, fill=(248, 250, 252), outline=(203, 213, 225), width=2)
    holder_lbl_box = _draw_right(draw, 985, 118, "שם בעל החשבון:", f_bold)
    holder_name_box = _draw_right(draw, holder_lbl_box[0] - 8, 118, "דניאל לוי", f_bold)
    _draw_right(draw, 985, 146, 'מסגרת אשראי מאושרת בעו"ש: 15,000 ₪', f_small)
    _draw_right(draw, 440, 118, "מספר חשבון:", f_bold)
    acc_box = _draw_ltr(draw, 220, 118, "445812", f_bold, fill=(15, 23, 42))

    # Table Header
    draw.rectangle([30, 192, 1010, 230], fill=(226, 232, 240))
    _draw_right(draw, 985, 201, "תאריך", f_sec)
    _draw_right(draw, 835, 201, "תיאור התנועה", f_sec)
    _draw_right(draw, 355, 201, "זכות / חובה", f_sec)
    _draw_right(draw, 155, 201, 'יתרה בש"ח', f_sec)

    transactions = [
        # Month 1 (August 2026)
        ("01/08/2026", 'העברת משכורת - טק-נובה פתרונות בע"מ', "+16,200 ₪", "21,400 ₪", "credit"),
        ("05/08/2026", "העברה קבועה - שכר דירה - חודש 1 מתוך 3", "-5,200 ₪", "16,200 ₪", "normal"),
        ("10/08/2026", "חיוב כרטיס אשראי חודשי", "-4,700 ₪", "11,500 ₪", "normal"),
        ("15/08/2026", 'הו"ק הלוואה קיימת - קרן וריבית', "-2,800 ₪", "8,700 ₪", "normal"),
        # Month 2 (September 2026)
        ("01/09/2026", 'העברת משכורת - טק-נובה פתרונות בע"מ', "+16,200 ₪", "24,900 ₪", "credit"),
        ("05/09/2026", "העברה קבועה - שכר דירה - חודש 2 מתוך 3", "-5,200 ₪", "19,700 ₪", "normal"),
        ("10/09/2026", "חיוב כרטיס אשראי חודשי", "-4,900 ₪", "14,800 ₪", "normal"),
        ("15/09/2026", 'הו"ק הלוואה קיימת - קרן וריבית', "-2,800 ₪", "12,000 ₪", "normal"),
        ("19/09/2026", 'החזרת הוראת קבע - אכ"מ - חיוב ביטוח רכב', '0.00 ₪ [אכ"מ]', "12,000 ₪", "alert"),
        # Month 3 (October 2026)
        ("01/10/2026", 'העברת משכורת - טק-נובה פתרונות בע"מ', "+16,200 ₪", "28,200 ₪", "credit"),
        ("05/10/2026", "העברה קבועה - שכר דירה - חודש 3 מתוך 3", "-5,200 ₪", "23,000 ₪", "normal"),
        ("10/10/2026", "חיוב כרטיס אשראי חודשי", "-4,800 ₪", "18,200 ₪", "normal"),
        ("15/10/2026", 'הו"ק הלוואה קיימת - קרן וריבית', "-2,800 ₪", "15,400 ₪", "normal"),
    ]

    y = 242
    for date_s, desc, amt, bal, kind in transactions:
        if kind == "alert":
            draw.rectangle([30, y - 4, 1010, y + 30], fill=(254, 226, 226))
        elif kind == "credit":
            draw.rectangle([30, y - 4, 1010, y + 30], fill=(240, 253, 244))

        row_font = f_bold if kind in ("alert", "credit") else f_body
        txt_color = (185, 28, 28) if kind == "alert" else ((21, 128, 61) if kind == "credit" else (15, 23, 42))

        _draw_ltr(draw, 885, y, date_s, f_body)
        _draw_right(draw, 845, y, desc, row_font, fill=txt_color)
        if kind == "alert":
            _draw_right(draw, 355, y, 'הוחזר - אכ"מ', row_font, fill=txt_color)
        else:
            _draw_ltr(draw, 245, y, amt, row_font, fill=txt_color)
        _draw_ltr(draw, 55, y, bal, f_body)
        draw.line([30, y + 32, 1010, y + 32], fill=(226, 232, 240), width=1)
        y += 40

    # Minimal realistic bank footer with closing balance only (no summary metrics row)
    draw.rounded_rectangle([30, 778, 1010, 828], radius=8, fill=(248, 250, 252), outline=(203, 213, 225), width=1)
    _draw_right(
        draw,
        985,
        793,
        "יתרת סגירה ליום 31/10/2026: +15,400.00 ₪ | אסמכתא: הופק ממערכת בנקאות ישירה",
        f_small,
        fill=(71, 85, 105),
    )

    png_path = out_dir / "bank_daniel_levy.png"
    txt_path = out_dir / "bank_daniel_levy.txt"
    img.save(png_path, format="PNG")

    txt_content = (
        'דף תנועות בחשבון עו"ש - 3 חודשים (08/2026 - 10/2026)\n'
        "שם בעל החשבון: דניאל לוי | מספר חשבון: 445812\n"
        "----------------------------------------------------\n"
        '01/08/2026 | העברת משכורת - טק-נובה פתרונות בע"מ | +16,200 ₪ | יתרה: 21,400 ₪\n'
        "05/08/2026 | העברה קבועה - שכר דירה (חודש 1/3)   | -5,200 ₪  | יתרה: 16,200 ₪\n"
        "10/08/2026 | חיוב כרטיס אשראי חודשי               | -4,700 ₪  | יתרה: 11,500 ₪\n"
        '15/08/2026 | הו"ק הלוואה קיימת                    | -2,800 ₪  | יתרה: 8,700 ₪\n'
        '01/09/2026 | העברת משכורת - טק-נובה פתרונות בע"מ | +16,200 ₪ | יתרה: 24,900 ₪\n'
        "05/09/2026 | העברה קבועה - שכר דירה (חודש 2/3)   | -5,200 ₪  | יתרה: 19,700 ₪\n"
        "10/09/2026 | חיוב כרטיס אשראי חודשי               | -4,900 ₪  | יתרה: 14,800 ₪\n"
        '15/09/2026 | הו"ק הלוואה קיימת                    | -2,800 ₪  | יתרה: 12,000 ₪\n'
        '19/09/2026 | החזרת הוראת קבע (אכ"מ)               | הוחזר     | יתרה: 12,000 ₪\n'
        '01/10/2026 | העברת משכורת - טק-נובה פתרונות בע"מ | +16,200 ₪ | יתרה: 28,200 ₪\n'
        "05/10/2026 | העברה קבועה - שכר דירה (חודש 3/3)   | -5,200 ₪  | יתרה: 23,000 ₪\n"
        "10/10/2026 | חיוב כרטיס אשראי חודשי               | -4,800 ₪  | יתרה: 18,200 ₪\n"
        '15/10/2026 | הו"ק הלוואה קיימת                    | -2,800 ₪  | יתרה: 15,400 ₪\n'
        "----------------------------------------------------\n"
        "יתרת סגירה ליום 31/10/2026: +15,400.00 ₪\n"
    )
    txt_path.write_text(txt_content, encoding="utf-8")
    return {
        "png": png_path.name,
        "txt": txt_path.name,
        "pii_boxes": [list(acc_box), list(holder_name_box)],
    }


def generate_all_samples(out_dir: Path = SAMPLE_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    payslip_meta = generate_payslip(out_dir)
    bank_meta = generate_bank_statement(out_dir)

    manifest = {
        "case_name": "דניאל לוי — ליסינג פרטי (החזר מבוקש 2,450 ₪)",
        "default_requested_lease_ils": 2450.0,
        "documents": [payslip_meta, bank_meta],
    }
    manifest_path = out_dir / "sample_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Generated sample documents in: {out_dir}")
    return manifest_path


def load_sample_document_inputs(out_dir: Path = SAMPLE_DIR) -> list[dict[str, Any]]:
    """Load generated sample documents (generating them first if missing)."""
    manifest_path = out_dir / "sample_manifest.json"
    if not manifest_path.exists():
        generate_all_samples(out_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    docs: list[dict[str, Any]] = []
    for item in manifest["documents"]:
        png_path = out_dir / item["png"]
        txt_path = out_dir / item["txt"]
        docs.append(
            {
                "filename": item["png"],
                "mime_type": "image/png",
                "raw_bytes": png_path.read_bytes(),
                "companion_text": txt_path.read_text(encoding="utf-8"),
                "pii_boxes": item.get("pii_boxes", []),
            }
        )
    return docs


if __name__ == "__main__":
    generate_all_samples()
