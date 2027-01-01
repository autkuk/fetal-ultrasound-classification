import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

from pptx import Presentation
from pptx.dml.color import RGBColor as PptRGB
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt as PptPt

# ---------------------------------------------------------------------------
# Dizinler ve Sabitler
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "outputs" / "teslim"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

DOCX_OUT = BASE_DIR / "Bitirme_Projesi_Kitapcigi_Proje19.docx"
PPTX_OUT = BASE_DIR / "Bitirme_Projesi_Sunumu_Proje19.pptx"

LOGO_SARI_PATH = ASSETS_DIR / "inonu_logo_sari.png"
LOGO_PETROL_PATH = ASSETS_DIR / "inonu_logo_beyaz_petrol.png"
ARCH_PNG_PATH = ASSETS_DIR / "proje_genel_mimarisi.png"

# Mevcut haftalık doğrulanmış grafikler
FIG_H1 = BASE_DIR / "outputs" / "hafta1" / "hafta1_kalite_raporu.png"
FIG_H2 = BASE_DIR / "outputs" / "hafta2" / "hafta2_temizlik_raporu.png"
FIG_H3 = BASE_DIR / "outputs" / "hafta3" / "hafta3_on_isleme_adimlari.png"
FIG_H4_SPLIT = BASE_DIR / "outputs" / "hafta4" / "hafta4_bolunme_ve_dengeleme.png"
FIG_H4_AUG = BASE_DIR / "outputs" / "hafta4" / "hafta4_cogaltma_ornekleri.png"
FIG_H6 = BASE_DIR / "outputs" / "hafta6" / "hafta6_resnet_vs_efficientnet_karsilastirma.png"
FIG_H7 = BASE_DIR / "outputs" / "hafta7" / "hafta7_kfold_sonuclari.png"
FIG_H8_ROC = BASE_DIR / "outputs" / "hafta8" / "hafta8_roc_egri_analizi.png"
FIG_H8_TT = BASE_DIR / "outputs" / "hafta8" / "hafta8_ttesti_analizi.png"
FIG_H8_GC = BASE_DIR / "outputs" / "hafta8" / "hafta8_gradcam_karsilastirma.png"
FIG_H9 = BASE_DIR / "outputs" / "hafta9" / "hafta9_demo_cikti_ornekleri.png"

# Renkler
WORD_BORDO_HEX = "8B3A3A"
WORD_BORDO_RGB = RGBColor(0x8B, 0x3A, 0x3A)
WORD_DARK_RGB = RGBColor(0x1F, 0x29, 0x33)
WORD_GRAY_RGB = RGBColor(0x59, 0x59, 0x59)

PETROL_HEX = "#006278"
PETROL_RGB = PptRGB(0x00, 0x62, 0x78)
PETROL_DARK_RGB = PptRGB(0x00, 0x4A, 0x5B)
SLIDE_BG_RGB = PptRGB(0xF4, 0xF5, 0xF6)
WHITE_RGB = PptRGB(0xFF, 0xFF, 0xFF)
TEXT_DARK_RGB = PptRGB(0x26, 0x32, 0x38)
TEXT_MUTED_RGB = PptRGB(0x54, 0x6E, 0x7A)
ACCENT_TEAL_RGB = PptRGB(0x16, 0xA0, 0x85)
ACCENT_GRAY_RGB = PptRGB(0xB0, 0xBE, 0xC5)

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Tahoma"]
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# 1. Yüksek Çözünürlüklü Logolar ve Genel Mimari Diyagramı
# ---------------------------------------------------------------------------
def _draw_three_i_emblem(draw: ImageDraw.ImageDraw, cx: int, cy: int, scale: float, fg_color: tuple):
    """İnönü Üniversitesi amblemindeki stilize üç 'i' figürünü çizer."""
    # Orta figür (en yüksek)
    specs = [
        # (dx, top_dot_dy, dot_r, body_top_dy, body_w, body_h)
        (-182, -165, 58, -82, 134, 340),
        (0, -238, 63, -148, 152, 412),
        (182, -165, 58, -82, 134, 340),
    ]
    for dx, d_dy, d_r, b_top, b_w, b_h in specs:
        x_c = cx + dx * scale
        y_dot = cy + d_dy * scale
        r = d_r * scale
        draw.ellipse((x_c - r, y_dot - r, x_c + r, y_dot + r), fill=fg_color)

        bw = b_w * scale
        bh = b_h * scale
        x0 = x_c - bw / 2
        x1 = x_c + bw / 2
        y0 = cy + b_top * scale
        y1 = y0 + bh
        # Üstü düz, altı tam yarım daire kavisli (pürüzsüz) gövde
        r_bot = bw / 2.0
        draw.rectangle((x0, y0, x1, y1 - r_bot), fill=fg_color)
        draw.ellipse((x0, y1 - bw, x1, y1), fill=fg_color)


def generate_logos() -> None:
    """Word kapağı (altın sarı) ve PPTX şablonu (beyaz çerçeveli petrol) logolarını üretir."""
    hi = 1600
    cx = cy = hi // 2

    # 1) Altın sarı şeffaf logo (Word kapak)
    img_sari = Image.new("RGBA", (hi, hi), (0, 0, 0, 0))
    d1 = ImageDraw.Draw(img_sari)
    gold = (244, 180, 0, 255)
    outer_r = 740
    ring_w = 24
    d1.ellipse((cx - outer_r, cy - outer_r, cx + outer_r, cy + outer_r), outline=gold, width=ring_w)
    _draw_three_i_emblem(d1, cx, cy + 12, scale=1.55, fg_color=gold)
    img_sari.resize((800, 800), Image.Resampling.LANCZOS).save(LOGO_SARI_PATH, "PNG")

    # 2) Beyaz daire + petrol mavisi halka ve üç figür (PPTX kapak & üst şerit)
    img_petrol = Image.new("RGBA", (hi, hi), (0, 0, 0, 0))
    d2 = ImageDraw.Draw(img_petrol)
    white = (255, 255, 255, 255)
    petrol = (0, 98, 120, 255)
    d2.ellipse((cx - 760, cy - 760, cx + 760, cy + 760), fill=white)
    d2.ellipse((cx - 708, cy - 708, cx + 708, cy + 708), outline=petrol, width=30)
    _draw_three_i_emblem(d2, cx, cy + 10, scale=1.50, fg_color=petrol)
    img_petrol.resize((800, 800), Image.Resampling.LANCZOS).save(LOGO_PETROL_PATH, "PNG")


def generate_architecture_diagram() -> None:
    """Projenin adım adım genel mimari akış diyagramını 300 dpi olarak üretir."""
    fig, ax = plt.subplots(figsize=(14.5, 4.3), dpi=300)
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 4.3)
    ax.axis("off")

    boxes = [
        (0.25, "Adım 1", "Veri Denetimi &\nTemizleme", "2.966 Ham Dosya\n→ 1.334 Tekil US\n(999 Mal / 335 NB)", "#2c3e50"),
        (3.10, "Adım 2", "Ön İşleme, Ayrım &\nVeri Çoğaltma", "224×224 Letterbox\nBilateral+CLAHE+Unsharp\n%80/%20 | +531 Eğt.", "#1f618d"),
        (5.95, "Adım 3", "CNN Model Eğitimi\n(GPU)", "ResNet-50 (23.51M)\nEfficientNet-B0 (4.01M)\nFP16 AMP, 2 Aşama", "#006278"),
        (8.80, "Adım 4", "Doğrulama, ROC,\nt-Testi & Grad-CAM", "5-Kat StratifiedGroup\nAUC: 0.555 / 0.531\nOdak: ~%90 Aktif Alan", "#148f77"),
        (11.65, "Adım 5", "Hekim Karar Destek\nDemo Arayüzü", "Streamlit (3 Sekme)\nYouden-J Eşik + JSON\nGPU ~20–30 ms", "#8b3a3a"),
    ]

    for x, ip_lbl, title, detail, color in boxes:
        card = FancyBboxPatch(
            (x, 0.72),
            2.30,
            2.75,
            boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor="#ffffff",
            edgecolor=color,
            linewidth=2.2,
        )
        ax.add_patch(card)

        header = FancyBboxPatch(
            (x, 2.86),
            2.30,
            0.61,
            boxstyle="round,pad=0.05,rounding_size=0.12",
            facecolor=color,
            edgecolor=color,
            linewidth=0.5,
        )
        ax.add_patch(header)
        ax.text(x + 1.15, 3.16, ip_lbl, color="white", fontsize=9.8, fontweight="bold", ha="center", va="center")
        ax.text(x + 1.15, 2.26, title, color="#1c2833", fontsize=9.5, fontweight="bold", ha="center", va="center")
        ax.plot([x + 0.22, x + 2.08], [1.78, 1.78], color="#d5dbdb", linewidth=1.2)
        ax.text(x + 1.15, 1.26, detail, color="#424949", fontsize=8.2, ha="center", va="center", linespacing=1.45)

    for i in range(len(boxes) - 1):
        x_start = boxes[i][0] + 2.38
        x_end = boxes[i + 1][0] - 0.08
        arr = FancyArrowPatch(
            (x_start, 2.08),
            (x_end, 2.08),
            arrowstyle="-|>,head_length=7.5,head_width=4.8",
            color="#566573",
            linewidth=2.2,
        )
        ax.add_patch(arr)

    ax.text(
        7.25,
        3.92,
        "Fetal Ultrason Otomatik Sınıflandırma ve Karar Destek Sistemi — Uçtan Uca Mimari",
        fontsize=12.5,
        fontweight="bold",
        color="#1c2833",
        ha="center",
        va="center",
    )
    ax.text(
        7.25,
        0.28,
        "Donanım & Yazılım: Windows 11  |  Python 3.13  |  PyTorch 2.14.1+cu126 (GPU)  |  OpenCV  |  Scikit-learn  |  Streamlit 1.57",
        fontsize=8.6,
        color="#5d6d7e",
        ha="center",
        va="center",
    )

    fig.savefig(ARCH_PNG_PATH, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Word (DOCX) Yardımcı Fonksiyonları ve Kitapçık Üretimi
# ---------------------------------------------------------------------------
def set_run_font(run, name="Cambria", size_pt=11, bold=False, italic=False, color=WORD_DARK_RGB):
    run.font.name = name
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.get_or_add_rFonts()
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), name)
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color


def add_page_number_field(paragraph):
    """Alt ortada dinamik Word PAGE alanı ekler."""
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_begin = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    run_begin._r.append(fld_begin)

    run_instr = paragraph.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    run_instr._r.append(instr)

    run_sep = paragraph.add_run()
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    run_sep._r.append(fld_sep)

    run_val = paragraph.add_run("1")
    set_run_font(run_val, size_pt=10, color=WORD_DARK_RGB)

    run_end = paragraph.add_run()
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run_end._r.append(fld_end)


def set_cell_shading(cell, hex_color: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_table_borders(table, border_color="CCCCCC", sz="4", val="single"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="{val}" w:sz="{sz}" w:space="0" w:color="{border_color}"/>'
        f'<w:left w:val="{val}" w:sz="{sz}" w:space="0" w:color="{border_color}"/>'
        f'<w:bottom w:val="{val}" w:sz="{sz}" w:space="0" w:color="{border_color}"/>'
        f'<w:right w:val="{val}" w:sz="{sz}" w:space="0" w:color="{border_color}"/>'
        f'<w:insideH w:val="{val}" w:sz="{sz}" w:space="0" w:color="{border_color}"/>'
        f'<w:insideV w:val="{val}" w:sz="{sz}" w:space="0" w:color="{border_color}"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def remove_table_borders(table):
    set_table_borders(table, border_color="FFFFFF", sz="0", val="none")


def add_section_heading(doc: Document, text: str, centered: bool = True, space_before: int = 12, space_after: int = 8):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if centered else WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size_pt=13, bold=True, color=WORD_BORDO_RGB)
    return p


def add_subheading(doc: Document, text: str, space_before: int = 10, space_after: int = 4):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, size_pt=11.5, bold=True, color=WORD_BORDO_RGB)
    return p


def add_body_p(doc: Document, text: str, space_after: int = 6):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(space_after)
    r = p.add_run(text)
    set_run_font(r, size_pt=10.5, color=WORD_DARK_RGB)
    return p


def add_bullet(doc: Document, lead: str, text: str):
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.12
    p.paragraph_format.space_after = Pt(3)
    if lead:
        r1 = p.add_run(lead)
        set_run_font(r1, size_pt=10.2, bold=True, color=WORD_DARK_RGB)
    r2 = p.add_run(text)
    set_run_font(r2, size_pt=10.2, color=WORD_DARK_RGB)
    return p


def add_figure(doc: Document, img_path: Path, caption: str, width_cm: float = 15.6):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(1)
    p_cap.paragraph_format.space_after = Pt(9)
    r = p_cap.add_run(caption)
    set_run_font(r, size_pt=9.2, italic=True, color=WORD_GRAY_RGB)


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]], caption: str, col_widths_cm: list[float] | None = None):
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(6)
    p_cap.paragraph_format.space_after = Pt(3)
    p_cap.paragraph_format.keep_with_next = True
    rc = p_cap.add_run(caption)
    set_run_font(rc, size_pt=9.5, italic=True, bold=True, color=WORD_GRAY_RGB)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borders(tbl, border_color="BFC9CA", sz="4")

    # Başlık satırı
    hdr_cells = tbl.rows[0].cells
    for j, h_text in enumerate(headers):
        set_cell_shading(hdr_cells[j], WORD_BORDO_HEX)
        hdr_cells[j].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = hdr_cells[j].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(h_text)
        set_run_font(r, size_pt=9.2, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
        if col_widths_cm:
            hdr_cells[j].width = Cm(col_widths_cm[j])

    # Gövde satırları
    for i, r_data in enumerate(rows):
        row_cells = tbl.rows[i + 1].cells
        bg = "F8F9F9" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(r_data):
            set_cell_shading(row_cells[j], bg)
            row_cells[j].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = row_cells[j].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(str(val))
            set_run_font(r, size_pt=9.0, color=WORD_DARK_RGB)
            if col_widths_cm:
                row_cells[j].width = Cm(col_widths_cm[j])

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_after = Pt(4)
    return tbl


def build_docx() -> None:
    doc = Document()

    # Sayfa düzeni: A4, 2.5 cm boşluk
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.3)
    sec.bottom_margin = Cm(2.2)
    sec.left_margin = Cm(2.4)
    sec.right_margin = Cm(2.4)
    sec.footer_distance = Cm(1.2)

    # Alt bilgi: dinamik sayfa numarası
    add_page_number_field(sec.footer.paragraphs[0])

    # ---------------- SAYFA 1: DIŞ KAPAK ----------------
    p_logo = doc.add_paragraph()
    p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_logo.paragraph_format.space_before = Pt(18)
    p_logo.paragraph_format.space_after = Pt(24)
    p_logo.add_run().add_picture(str(LOGO_SARI_PATH), width=Cm(5.0))

    cover_lines = [
        ("T.C.", 13, True, 8),
        ("İNÖNÜ ÜNİVERSİTESİ", 14, True, 8),
        ("MÜHENDİSLİK FAKÜLTESİ", 13, True, 8),
        ("BİLGİSAYAR MÜHENDİSLİĞİ BÖLÜMÜ", 13, True, 18),
        ("BİTİRME PROJESİ RAPORU", 15, True, 14),
        ("Fetal Ultrason Görüntülerinin Derin Öğrenme ile\nOtomatik Sınıflandırılması (Proje No: 19)", 12.5, False, 52),
        ("HAZIRLAYAN", 12, True, 10),
        ("Ahmet Utku KARACA", 12, False, 4),
        ("02235076092", 11.5, False, 118),
        ("MALATYA", 12, True, 3),
        ("2026-2027", 12, True, 0),
    ]
    for txt, sz, bld, sp_after in cover_lines:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(sp_after)
        r = p.add_run(txt)
        set_run_font(r, size_pt=sz, bold=bld, color=WORD_DARK_RGB)

    doc.add_page_break()

    # ---------------- SAYFA 2: İÇ KAPAK / KÜNYE ----------------
    inner_top = [
        ("T.C.", 13, True, 8),
        ("İNÖNÜ ÜNİVERSİTESİ", 14, True, 8),
        ("MÜHENDİSLİK FAKÜLTESİ", 13, True, 8),
        ("BİLGİSAYAR MÜHENDİSLİĞİ BÖLÜMÜ", 13, True, 82),
        ("BİTİRME PROJESİ YAPILAN", 12.5, True, 18),
    ]
    for txt, sz, bld, sp_after in inner_top:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(sp_after)
        r = p.add_run(txt)
        set_run_font(r, size_pt=sz, bold=bld, color=WORD_DARK_RGB)

    info_tbl = doc.add_table(rows=5, cols=2)
    info_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    remove_table_borders(info_tbl)
    info_rows = [
        ("KURUMUN ADI :", "İnönü Üniversitesi"),
        ("KURUMUN ÇALIŞMA ALANI :", "Bilgisayar Bilimi / Yapay Zekâ ve Tıbbi Görüntü İşleme"),
        ("KURUM ADRESİ :", "İnönü Üniversitesi, 44210 Battalgazi / Malatya"),
        ("PROJE DANIŞMANI :", "[Proje Danışmanı Adı Soyadı]"),
        ("BİTİRME PROJESİ KONUSU :", "Fetal Ultrason Görüntülerinin Derin Öğrenme ile Otomatik Sınıflandırılması (Proje No: 19)"),
    ]
    for idx, (k, v) in enumerate(info_rows):
        c0, c1 = info_tbl.rows[idx].cells
        c0.width = Cm(6.4)
        c1.width = Cm(9.6)
        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p0.paragraph_format.space_after = Pt(12)
        rk = p0.add_run(k)
        set_run_font(rk, size_pt=11, bold=True, color=WORD_DARK_RGB)

        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p1.paragraph_format.space_after = Pt(12)
        rv = p1.add_run(v)
        set_run_font(rv, size_pt=11, color=WORD_DARK_RGB)

    p_bot = doc.add_paragraph()
    p_bot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_bot.paragraph_format.space_before = Pt(225)
    p_bot.paragraph_format.space_after = Pt(3)
    set_run_font(p_bot.add_run("MALATYA"), size_pt=12, bold=True, color=WORD_DARK_RGB)
    p_yr = doc.add_paragraph()
    p_yr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(p_yr.add_run("2026-2027"), size_pt=12, bold=True, color=WORD_DARK_RGB)

    doc.add_page_break()

    # ---------------- SAYFA 3: İÇİNDEKİLER ----------------
    add_section_heading(doc, "İÇİNDEKİLER", centered=True, space_before=6, space_after=18)
    toc_entries = [
        ("GİRİŞ", "4"),
        ("Proje için İhtiyaç Duyulan Donanım, Yazılım ve Aşamalar", "5"),
        ("Ham Veri Envanteri, Kalite Denetimi ve Temizleme (İP 1)", "6"),
        ("Görüntü Ön İşleme, Veri Ayrımı ve Çoğaltma (İP 2)", "8"),
        ("Derin Öğrenme Modelleri: ResNet-50 ve EfficientNet-B0 (İP 3)", "10"),
        ("Hiperparametre Optimizasyonu ve 5-Katlı Doğrulama (İP 4.1)", "11"),
        ("ROC Eğrisi, t-Testi ve Grad-CAM Analizleri (İP 4.2)", "12"),
        ("Hekim Karar Destek Demo Arayüzü Uygulaması (İP 5)", "15"),
        ("Uygulama Alanları, Sınırlılıklar ve Gelecek Çalışmalar", "16"),
        ("Kaynakça", "16"),
    ]
    toc_tbl = doc.add_table(rows=len(toc_entries), cols=2)
    toc_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    remove_table_borders(toc_tbl)
    for i, (title, pg) in enumerate(toc_entries):
        c0, c1 = toc_tbl.rows[i].cells
        c0.width = Cm(14.0)
        c1.width = Cm(2.0)
        p0 = c0.paragraphs[0]
        p0.paragraph_format.space_after = Pt(11)
        set_run_font(p0.add_run(title), size_pt=11, color=WORD_DARK_RGB)

        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p1.paragraph_format.space_after = Pt(11)
        set_run_font(p1.add_run(pg), size_pt=11, color=WORD_DARK_RGB)

    doc.add_page_break()

    # ---------------- BÖLÜM 1: GİRİŞ ----------------
    add_section_heading(doc, "GİRİŞ")
    add_body_p(
        doc,
        "Fetal ultrasonografi, gebelik sürecinde fetüsün anatomik gelişimini ve olası anomalileri "
        "invaziv olmayan, radyasyon içermeyen ve düşük maliyetli biçimde değerlendirmeye olanak tanıyan "
        "temel görüntüleme yöntemidir. Ancak ultrason görüntülerinin doğasında bulunan benek (speckle) "
        "gürültüsü, düşük kontrast, cihaz ayarlarına bağlı parlaklık farklılıkları ve operatöre bağlı "
        "yorum değişkenliği nedeniyle doğru ve tekrarlanabilir değerlendirme uzmanlık gerektirmektedir."
    )
    add_body_p(
        doc,
        "Bu bitirme projesinin amacı, fetal ultrason görüntülerinin derin öğrenme tabanlı evrişimli "
        "sinir ağları (ResNet-50 ve EfficientNet-B0) kullanılarak otomatik sınıflandırılmasını, "
        "model kararlarının Grad-CAM ısı haritalarıyla açıklanabilmesini ve hekime yardımcı olacak "
        "yerel GPU hızlandırmalı bir karar destek demo arayüzünün geliştirilmesini sağlamaktır. "
        "Sadeleştirilmiş güncel kapsam doğrultusunda manuel anatomik segmentasyon (U-Net) kapsam dışı "
        "bırakılmış; proje hazır etiketli görüntüler üzerinde bilimsel olarak doğrulanabilir ikili "
        "sınıflandırma (Malignant / Anomali_Var ve Normal_Benign) odağında 9 haftalık planla yürütülmüştür."
    )
    add_figure(doc, ARCH_PNG_PATH, "Şekil 1. Projenin genel yapısı ve 5 iş paketli uçtan uca sistem mimarisi", width_cm=16.0)
    doc.add_page_break()

    # ---------------- BÖLÜM 2: DONANIM, YAZILIM, AŞAMALAR ----------------
    add_section_heading(doc, "Proje için İhtiyaç Duyulan Donanım ve Yazılım Bileşenleri")
    add_bullet(doc, "Donanım: ", "GPU hızlandırmalı geliştirme bilgisayarı (Windows 11).")
    add_bullet(doc, "Programlama ve Derin Öğrenme: ", "Python 3.13.14, PyTorch 2.14.1+cu126, Torchvision 0.29.1+cu126 (FP16 karma hassasiyetli eğitim).")
    add_bullet(doc, "Görüntü İşleme ve Analiz: ", "OpenCV (cv2), NumPy, Pandas, Pillow (PIL), SciPy (t-testleri), Scikit-learn (ROC, çapraz doğrulama, metrikler) ve Matplotlib.")
    add_bullet(doc, "Demo Arayüzü: ", "Streamlit 1.57.0 tabanlı web arayüzü (GPU üzerinde anlık çıkarım ve Grad-CAM görselleştirme).")

    add_section_heading(doc, "Proje Yürütecek Öğrencinin Sahip Olması Gerekli Beceriler", space_before=14)
    add_bullet(doc, "", "Python programlama, derin öğrenme ve transfer öğrenme (PyTorch) bilgisi.")
    add_bullet(doc, "", "Tıbbi görüntü ön işleme (gürültü azaltma, CLAHE, keskinleştirme) ve istatistiksel değerlendirme (ROC-AUC, t-testi) yetkinliği.")
    add_bullet(doc, "", "Veri sızıntısı önleme, açıklanabilir yapay zekâ (Grad-CAM) ve etkileşimli arayüz geliştirme becerisi.")

    add_section_heading(doc, "Projenin Aşamaları", space_before=14)
    add_styled_table(
        doc,
        ["Hafta", "İş Paketi", "Gerçekleştirilen Çalışma"],
        [
            ["1. Hafta", "İP 1.1 (%10)", "Ham veri envanteri (2.966 dosya), kopya, çakışma, maske ve heterojenlik denetimi"],
            ["2. Hafta", "İP 1.2 (%10)", "Salt okunur temizlik (2.966 → 1.334 tekil US), MD5 ve 256-bit dHash doğrulaması"],
            ["3. Hafta", "İP 2.1 (%7.5)", "224×224 Letterbox ölçekleme, Bilateral filtre, CLAHE ve Unsharp Masking"],
            ["4. Hafta", "İP 2.2 (%7.5)", "Grup-duyarlı %80/%20 ayrım (1.067 / 267) ve azınlık eğitim sınıfına +531 çoğaltma"],
            ["5. Hafta", "İP 3.1 (%15)", "ResNet-50 modelinin GPU üzerinde 2 aşamalı eğitimi"],
            ["6. Hafta", "İP 3.2 (%15)", "EfficientNet-B0 eğitimi ve ResNet-50 ile performans/verimlilik karşılaştırması"],
            ["7. Hafta", "İP 4.1 (%12.5)", "Hiperparametre optimizasyonu ve 5-katlı grup-duyarlı çapraz doğrulama"],
            ["8. Hafta", "İP 4.2 (%12.5)", "ROC-AUC (%95 GA, Youden-J), eşleştirilmiş/Welch t-testleri ve Grad-CAM"],
            ["9. Hafta", "İP 5 (%10)", "Streamlit Hekim Karar Destek Demo Arayüzü ve sistem dokümantasyonu"],
        ],
        "Tablo 1. Proje 9 haftalık iş paketi ve ilerleme planı",
        col_widths_cm=[2.2, 3.0, 10.8],
    )
    doc.add_page_break()

    # ---------------- BÖLÜM 3: İP 1 VERİ DENETİMİ VE TEMİZLİK ----------------
    add_section_heading(doc, "Ham Veri Envanteri, Kalite Denetimi ve Temizleme Süreci (İP 1)")
    add_body_p(
        doc,
        "1. haftada (h1.py) Ultrasound Fetus Dataset/Datasets klasörü altındaki 2.966 dosya (2.964 PNG görüntü ve "
        "2 Thumbs.db sistem dosyası) salt okunur biçimde taranmıştır. Yapılan incelemede ham sınıf klasörlerine "
        "999 adet HC18 elips anotasyonu ve 296 adet ikili segmentasyon maskesinin (toplam 1.295 maske/anotasyon) "
        "karıştığı; ayrıca benign ve normal klasörlerindeki 335 gerçek ultrason görüntüsünün MD5 özeti bazında "
        "%100 birebir aynı olduğu tespit edilmiştir. Bunun yanında veri setiyle gelen hazır train/validation/test "
        "klasörlerinde çapraz bölünme veri sızıntısı (35 + 36 dosya) belirlenmiş, FetusDataset.csv dosyasının ise "
        "görüntü etiketi yerine tablosal CTG (fetal_health) verisine ait olduğu görülmüştür."
    )
    add_body_p(
        doc,
        "2. haftada (h2.py) orijinal dosyalara zarar verilmeden tüm maskeler, sistem dosyaları ve birebir çakışan "
        "kopyalar izlenebilir biçimde dışlanmıştır. Ortak 335 görüntü yapay etiket üretmeden normal_benign "
        "(kod=0) sınıfında tekilleştirilmiş; malignant (kod=1, 999 görüntü) ile birlikte 1.334 tekil gerçek "
        "fetal ultrason görüntüsünden oluşan temiz 2 sınıflı nihai etiket tablosu kesinleştirilmiştir."
    )
    add_styled_table(
        doc,
        ["Temizleme Aşaması", "Dosya Sayısı", "Değişim / Açıklama"],
        [
            ["1. Ham Dosya Havuzu (Datasets/)", "2.966", "Başlangıç envanteri (2.964 PNG + 2 Thumbs.db)"],
            ["2. Sistem Dosyaları Hariç", "2.964", "−2 Thumbs.db dışlandı"],
            ["3. Maske & Anotasyon Hariç (Gerçek US)", "1.669", "−999 HC18 anotasyon, −296 ikili maske dışlandı"],
            ["4. Çakışma Tekilleştirme (Nihai Temiz)", "1.334", "−335 birebir benign-normal kopyası tekilleştirildi"],
            ["Nihai Sınıf Dağılımı", "999 / 335", "malignant (%74.9) / normal_benign (%25.1)"],
        ],
        "Tablo 2. Aşamalı veri temizleme hunisi ve nihai etiket tablosu özeti",
        col_widths_cm=[6.5, 2.7, 6.8],
    )
    add_figure(doc, FIG_H1, "Şekil 2. 1. Hafta ham veri bileşimi, kalite bulguları ve maske/çakışma örnekleri", width_cm=15.4)
    add_figure(doc, FIG_H2, "Şekil 3. 2. Hafta veri temizleme hunisi ve nihai 2 sınıflı etiket dağılımı", width_cm=15.4)
    doc.add_page_break()

    # ---------------- BÖLÜM 4: İP 2 ÖN İŞLEME, AYRIM, ÇOĞALTMA ----------------
    add_section_heading(doc, "Görüntü Ön İşleme, Grup-Duyarlı Ayrım ve Veri Çoğaltma (İP 2)")
    add_body_p(
        doc,
        "3. haftada (h3.py) tüm 1.334 temiz görüntü 4 aşamalı biyomedikal ön işleme hattından geçirilmiştir: "
        "(1) anatomik oranı korumak için uzun kenar 224 px olacak şekilde cv2.INTER_AREA ile ölçekleme, "
        "(2) benek (speckle) gürültüsünü kenarları koruyarak azaltan Bilateral filtre (d=5, sigmaColor=30, sigmaSpace=30), "
        "(3) yerel kontrastı artıran CLAHE (clipLimit=2.0, tileGridSize=(8,8)) ve "
        "(4) kontrollü Unsharp Masking (sigma=1.0, 1.35/−0.35). Çerçeve sınırında yapay kenar halesi oluşmaması için "
        "simetrik siyah (0) letterbox dolgulama en son adımda uygulanmıştır."
    )
    add_styled_table(
        doc,
        ["Aktif Bölge Kalite Metriği (n=1.334)", "Ham (Ölçekli)", "Ön İşlenmiş", "Değişim"],
        [
            ["Ortalama Parlaklık (0–255)", "39.79", "60.26", "+%51.5"],
            ["Kontrast (RMS Standart Sapma)", "41.37", "55.86", "+%35.0"],
            ["Kenar Gradyanı (Sobel)", "60.22", "84.48", "+%40.3"],
            ["Shannon Entropisi (bit)", "6.087", "6.706", "+%10.2"],
        ],
        "Tablo 3. 4 aşamalı ön işleme öncesi ve sonrası nicel görüntü kalitesi metrikleri",
        col_widths_cm=[6.5, 3.0, 3.0, 3.5],
    )
    add_figure(doc, FIG_H3, "Şekil 4. 4 aşamalı fetal ultrason görüntü ön işleme akışı (Malignant ve Normal/Benign)", width_cm=15.8)

    add_body_p(
        doc,
        "4. haftada (h4.py) 256-bit dHash (Hamming ≤ 4) ve piksel korelasyonu (r ≥ 0.995) ile tespit edilen 6 "
        "sınıf içi yakın-kopya ardışık kare çifti ortak grup_id altında birleştirilmiş, grup bütünlüğü korunarak "
        "%80 eğitim (1.067 orijinal) ve %20 kilitli test (267 orijinal) ayrımı yapılmıştır (sızıntı = 0). "
        "Eğitim setindeki 2.98:1 dengesizliği gidermek için yalnızca eğitim azınlık sınıfına (268 normal_benign) "
        "ultrason fiziğine uygun dönüşümlerle (yatay çevirme, ±12° döndürme, 0.93–1.07 ölçek, ±%5 kaydırma ve "
        "aktif piksel maskeli kazanç ayarı) +531 varyant üretilerek 1.598 görüntülük 1:1 dengeli eğitim seti oluşturulmuştur."
    )
    add_figure(doc, FIG_H4_SPLIT, "Şekil 5. Grup-duyarlı %80/%20 ayrım, eğitim seti dengeleme ve sıfır sızıntı doğrulaması", width_cm=15.6)
    add_figure(doc, FIG_H4_AUG, "Şekil 6. Azınlık sınıfına uygulanan biyomedikal veri çoğaltma örnekleri", width_cm=14.6)
    doc.add_page_break()

    # ---------------- BÖLÜM 5: İP 3 RESNET-50 VE EFFICIENTNET-B0 ----------------
    add_section_heading(doc, "Derin Öğrenme Modelleri: ResNet-50 ve EfficientNet-B0 Eğitimi (İP 3)")
    add_body_p(
        doc,
        "5. ve 6. haftalarda (h5.py ve h6.py) iki mimari birebir aynı sıfır sızıntılı bölünme "
        "(1.361 iç eğitim, 160 tamamen orijinal iç doğrulama, 267 kilitli test) ve aynı iki aşamalı transfer "
        "öğrenme protokolüyle (5 epoch ısınma + diferansiyel öğrenme oranlı ince ayar, FP16 AMP, "
        "label_smoothing=0.05, Early Stopping patience=7) GPU üzerinde eğitilmiştir."
    )
    add_styled_table(
        doc,
        ["Metrik / Kaynak", "ResNet-50 (5. Hafta)", "EfficientNet-B0 (6. Hafta)", "Fark"],
        [
            ["Parametre Sayısı", "23.51M", "4.01M", "5.86× daha hafif"],
            ["Toplam Eğitim Süresi", "128.0 sn (21 ep.)", "126.9 sn (18 ep.)", "−1.1 sn"],
            ["Maks. GPU VRAM", "1.722,4 MB", "1.494,5 MB", "−%13.2"],
            ["Test Kaybı (Loss)", "0.8603", "0.6970", "−0.1633"],
            ["Doğruluk (Accuracy)", "%62.55", "%66.67", "+4.12 puan"],
            ["Duyarlılık (Malignant)", "%79.00", "%82.00", "+3.00 puan"],
            ["Özgüllük (Normal/Benign)", "%13.43", "%20.90", "+7.47 puan"],
            ["Kesinlik (Precision)", "%73.15", "%75.58", "+2.43 puan"],
            ["F1-Skoru (Malignant) / Macro-F1", "%75.96 / %45.61", "%78.66 / %51.29", "+2.70 / +5.68 p."],
            ["Karışıklık (TN / FP / FN / TP)", "9 / 58 / 42 / 158", "14 / 53 / 36 / 164", "89 vs. 100 hata"],
        ],
        "Tablo 4. ResNet-50 ve EfficientNet-B0 kilitli test seti (n=267) karşılaştırması",
        col_widths_cm=[5.4, 3.6, 3.8, 3.2],
    )
    add_figure(doc, FIG_H6, "Şekil 7. ResNet-50 ve EfficientNet-B0 performans ve donanım verimliliği karşılaştırması", width_cm=15.6)
    doc.add_page_break()

    # ---------------- BÖLÜM 6: İP 4.1 HİPERPARAMETRE & 5-KATLI CV ----------------
    add_section_heading(doc, "Hiperparametre Optimizasyonu ve 5-Katlı Çapraz Doğrulama (İP 4.1)")
    add_body_p(
        doc,
        "7. haftada (h7.py) asimetrik çevrimdışı çoğaltmanın etkisini gidermek amacıyla tüm sınıflara simetrik "
        "çevrimiçi dönüşüm uygulanmış; Kat-1 üzerinde 3 konfigürasyon (HP1 ağırlıksız temel, HP2 ters frekans "
        "ağırlıklı, HP3 kök-ters yüksek düzenlileştirme) denenmiştir. Seçim skoru (0.5×Dengeli Doğruluk + 0.5×Macro-F1) "
        "ile HP1_Temel_Agirliksiz (0.5187) seçilmiş ve tüm 1.334 temiz görüntü üzerinde 5-katlı StratifiedGroupKFold "
        "(sıfır grup_id/MD5 sızıntısı, toplam GPU süresi 808.7 sn) yürütülmüştür."
    )
    add_styled_table(
        doc,
        ["Metrik (Ortalama ± Std, n=1.334)", "ResNet-50 (5-Kat)", "EfficientNet-B0 (5-Kat)"],
        [
            ["Doğruluk (Accuracy)", "%74.81 ± 0.83", "%75.34 ± 0.49"],
            ["Duyarlılık (Malignant)", "%97.60 ± 2.22", "%99.10 ± 1.08"],
            ["Özgüllük (Normal/Benign)", "%6.87 ± 6.30", "%4.48 ± 5.06"],
            ["Kesinlik (Precision)", "%75.78 ± 0.93", "%75.59 ± 0.80"],
            ["Macro-F1", "%48.27 ± 4.71", "%46.79 ± 4.30"],
            ["Dengeli Doğruluk", "%52.23 ± 2.26", "%51.79 ± 2.00"],
            ["Doğrulama Kaybı (Val Loss)", "0.5902 ± 0.0115", "0.5934 ± 0.0081"],
            ["OOF Karışıklık (TN / FP / FN / TP)", "23 / 312 / 24 / 975", "15 / 320 / 9 / 990"],
        ],
        "Tablo 5. 5-katlı grup-duyarlı çapraz doğrulama sonuçları (Ortalama ± Standart Sapma)",
        col_widths_cm=[7.0, 4.5, 4.5],
    )
    add_figure(doc, FIG_H7, "Şekil 8. 5-katlı grup-duyarlı çapraz doğrulama sonuçları ve OOF karışıklık matrisi", width_cm=15.6)
    doc.add_page_break()

    # ---------------- BÖLÜM 7: İP 4.2 ROC, t-TESTİ VE GRAD-CAM ----------------
    add_section_heading(doc, "ROC Eğrisi, t-Testi ve Grad-CAM Analizleri (İP 4.2)")
    add_body_p(
        doc,
        "8. haftada (h8.py) 5-katlı Out-of-Fold (OOF, n=1.334) ve kilitli test tahminleri (n=267) üzerinde "
        "1.000 tekrarlı katmanlı Bootstrap ile ROC-AUC %95 güven aralıkları, Youden-J optimal eşikleri, "
        "eşleştirilmiş (5 kat, df=4) ve bağımsız iki gruplu Welch t-testleri ile Grad-CAM açıklanabilirlik "
        "ısı haritaları hesaplanmıştır."
    )
    add_styled_table(
        doc,
        ["İstatistiksel Test / Metrik", "İstatistik", "p-Değeri", "Yorum (α = 0.05)"],
        [
            ["ResNet-50 OOF ROC-AUC (n=1.334)", "AUC = 0.5551", "GA: 0.520–0.591", "Rastgeleden zayıf yüksek"],
            ["EfficientNet-B0 OOF ROC-AUC (n=1.334)", "AUC = 0.5309", "GA: 0.496–0.564", "0.50 çizgisini kapsar"],
            ["Eşleştirilmiş t-Testi: Accuracy (5 kat)", "t = −1.246", "p = 0.281", "Anlamlı fark yok"],
            ["Eşleştirilmiş t-Testi: Macro-F1 (5 kat)", "t = +0.861", "p = 0.438", "Anlamlı fark yok"],
            ["Eşleştirilmiş t-Testi: Kat AUC (5 kat)", "t = +0.820", "p = 0.458", "Anlamlı fark yok"],
            ["Welch t-Testi: ResNet OOF P(Mal)", "t = +3.669", "p = 0.00027", "Anlamlı (d = +0.234)"],
            ["Welch t-Testi: EffNet OOF P(Mal)", "t = +2.004", "p = 0.04553", "Anlamlı (d = +0.129)"],
            ["Welch t-Testi: Parlaklık / Kontrast", "t = +0.084 / −1.456", "p = 0.933 / 0.146", "Anlamlı fark yok"],
            ["Welch t-Testi: Gradyan / Entropi", "t = −1.172 / +0.375", "p = 0.242 / 0.708", "Anlamlı fark yok"],
        ],
        "Tablo 6. ROC-AUC (%95 Bootstrap GA) ve istatistiksel t-testi özet sonuçları",
        col_widths_cm=[6.2, 3.2, 3.1, 3.5],
    )
    add_figure(doc, FIG_H8_ROC, "Şekil 9. 5-katlı OOF ve kilitli test ROC eğrileri ile Youden-J optimal eşik noktaları", width_cm=15.6)
    add_figure(doc, FIG_H8_TT, "Şekil 10. Eşleştirilmiş model farkları ve Normal_Benign vs. Anomali_Var Welch t-testi dağılımları", width_cm=15.6)
    add_body_p(
        doc,
        "50 dengeli görüntü üzerinde (25 malignant, 25 normal_benign) hesaplanan Grad-CAM aktif ultrason alanı "
        "odak oranı ResNet-50 için %89.8 ± 6.4 ve EfficientNet-B0 için %89.6 ± 7.5 bulunmuştur. Bu sonuç her iki "
        "modelin de siyah letterbox çerçevesi yerine gerçek ultrason bölgesine odaklandığını doğrulamaktadır."
    )
    add_figure(doc, FIG_H8_GC, "Şekil 11. TP, TN, FP ve FN temsili örneklerinde ResNet-50 ve EfficientNet-B0 Grad-CAM karşılaştırması", width_cm=13.4)
    doc.add_page_break()

    # ---------------- BÖLÜM 8: İP 5 DEMO ARAYÜZÜ ----------------
    add_section_heading(doc, "Hekim Karar Destek Demo Arayüzü Uygulaması (İP 5)")
    add_body_p(
        doc,
        "9. haftada modüler çıkarım motoru (demo_engine.py) ve Streamlit tabanlı 3 sekmeli web arayüzü "
        "(app_demo.py) geliştirilmiştir. Sistem, kullanıcının yüklediği ham görüntüye 4 aşamalı ön işlemeyi "
        "otomatik uygular (halihazırda 224×224 ön işlenmiş kilitli test örneklerinde çift CLAHE uygulamasını "
        "önler). Youden-J optimal eşikleri (ResNet-50: 0.721, EfficientNet-B0: 0.703) varsayılan karar eşiği "
        "olarak entegre edilmiş; JSON vaka raporu indirme ve klinik sorumluluk reddi uyarısı eklenmiştir."
    )
    add_body_p(
        doc,
        "h9_dogrulama.py ile yapılan uçtan uca GPU doğrulamasında ham ve ön işlenmiş US_CLN_0002 girişleri "
        "birebir aynı olasılıkları vermiş (ResNet-50: P=0.878, odak %94.4; EfficientNet-B0: P=0.904, odak %95.1), "
        "ısınma sonrası GPU çıkarım + Grad-CAM süresi ResNet-50 için 19.6–20.5 ms ve EfficientNet-B0 için "
        "26.5–29.9 ms ölçülmüştür. Streamlit sunucusu /_stcore/health adresinden HTTP 200 OK yanıtı vermiştir."
    )
    add_figure(doc, FIG_H9, "Şekil 12. Demo motorunun ham ve ön işlenmiş görüntüler üzerinde Grad-CAM doğrulama çıktıları", width_cm=15.6)
    doc.add_page_break()

    # ---------------- BÖLÜM 9: UYGULAMA ALANLARI, SINIRLILIKLAR ----------------
    add_section_heading(doc, "Projenin Olası Uygulama Alanları, Sınırlılıklar ve Gelecek Çalışmalar", space_before=6)
    add_subheading(doc, "Olası Uygulama Alanları")
    add_bullet(doc, "", "Perinatoloji ve kadın doğum kliniklerinde uzman hekim için ikinci görüş karar destek aracı.")
    add_bullet(doc, "", "Tıp eğitimi ve radyoloji asistan eğitiminde Grad-CAM destekli görsel yorumlama materyali.")
    add_bullet(doc, "", "Düşük kaynaklı sağlık merkezlerinde ön tarama ve hızlı triyaj prototipi.")

    add_subheading(doc, "Bilimsel Sınırlılıklar ve Gelecek Çalışmalar")
    add_bullet(doc, "Veri Kalitesi Sınırı: ", "Açık kaynak veri setinde benign ve normal görüntülerinin %100 birebir aynı olması ve sınıflar arası temel piksel özelliklerinde anlamlı fark çıkmaması (p ≥ 0.146), model ayrım gücünü ROC-AUC 0.53–0.56 bandında sınırlamıştır.")
    add_bullet(doc, "Dış Doğrulama ve Çok Kipli Veri: ", "Gelecek çalışmalarda çok merkezli, radyolog onaylı gerçek 3 sınıflı (normal/benign/malignant) harici veri seti ile eğitim yapılması ve gebelik haftası/biyometrik ölçümler gibi klinik meta verilerin modele eklenmesi önerilmektedir.")
    add_bullet(doc, "Gelişmiş Açıklanabilirlik: ", "Grad-CAM++ ve Integrated Gradients yöntemlerinin klinik uzman değerlendirmesiyle kıyaslanması planlanabilir.")

    # ---------------- BÖLÜM 10: KAYNAKÇA ----------------
    add_section_heading(doc, "Kaynakça", space_before=16)
    refs = [
        "He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 770–778.",
        "Tan, M., & Le, Q. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. International Conference on Machine Learning (ICML), PMLR 97, 6105–6114.",
        "Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. IEEE ICCV, 618–626.",
        "van den Heuvel, T. L. A., de Bruijn, D., de Korte, C. L., & van Ginneken, B. (2018). Automated measurement of fetal head circumference using 2D ultrasound images. PLOS ONE, 13(8), e0200412.",
        "Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization. Graphics Gems IV, Academic Press, 474–485.",
        "Tomasi, C., & Manduchi, R. (1998). Bilateral Filtering for Gray and Color Images. IEEE International Conference on Computer Vision (ICCV), 839–846.",
        "Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS 32.",
        "Bradski, G. (2000). The OpenCV Library. Dr. Dobb's Journal of Software Tools.",
        "Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
        "Streamlit Inc. (2025). Streamlit Documentation. https://docs.streamlit.io/",
    ]
    for ref in refs:
        add_bullet(doc, "", ref)

    doc.save(str(DOCX_OUT))


# ---------------------------------------------------------------------------
# 3. PowerPoint (PPTX) Yardımcı Fonksiyonları ve 12 Slaytlık Sunum Üretimi
# ---------------------------------------------------------------------------
def fit_image_in_box(slide, img_path: Path, box_l: float, box_t: float, box_w: float, box_h: float):
    """Görselin en-boy oranını bozmadan verilen kutunun tam ortasına sığdırır."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(box_w / iw, box_h / ih)
    # inç cinsinden boyut
    # ratio hesabı aynı birimde (inç) yapılmalı
    scale = min(box_w / float(iw), box_h / float(ih))
    w = iw * scale
    h = ih * scale
    left = box_l + (box_w - w) / 2.0
    top = box_t + (box_h - h) / 2.0
    return slide.shapes.add_picture(str(img_path), Inches(left), Inches(top), width=Inches(w), height=Inches(h))


def set_slide_bg(slide, color_rgb):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color_rgb


def add_rect(slide, left, top, width, height, fill_rgb, line_rgb=None, line_pt=0):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_rgb
    if line_rgb is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line_rgb
        shp.line.width = PptPt(line_pt)
    return shp


def add_textbox(slide, left, top, width, height, text, font_size=14, bold=False, color=TEXT_DARK_RGB, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.18):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    r = p.add_run()
    r.text = text
    r.font.name = "Calibri"
    r.font.size = PptPt(font_size)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def add_bullets_box(slide, left, top, width, height, items: list[tuple[str, str]], font_size=13.5, space_after=8):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = PptPt(space_after)
        p.line_spacing = 1.16

        r_bul = p.add_run()
        r_bul.text = "▪ "
        r_bul.font.name = "Calibri"
        r_bul.font.size = PptPt(font_size)
        r_bul.font.bold = True
        r_bul.font.color.rgb = PETROL_RGB

        if lead:
            r_lead = p.add_run()
            r_lead.text = lead
            r_lead.font.name = "Calibri"
            r_lead.font.size = PptPt(font_size)
            r_lead.font.bold = True
            r_lead.font.color.rgb = TEXT_DARK_RGB

        r_body = p.add_run()
        r_body.text = body
        r_body.font.name = "Calibri"
        r_body.font.size = PptPt(font_size)
        r_body.font.color.rgb = TEXT_DARK_RGB
    return tb


def apply_content_chrome(slide, title: str, slide_no: int, total_slides: int = 12):
    """İnönü Üniversitesi kurumsal 16:9 slayt şablonunu uygular (Slayt 2–12)."""
    set_slide_bg(slide, SLIDE_BG_RGB)

    # Üst beyaz başlık şeridi
    add_rect(slide, 0.0, 0.34, 11.25, 1.02, WHITE_RGB)
    # İnce alt çizgi
    add_rect(slide, 0.0, 1.36, 13.333, 0.035, PptRGB(0xCF, 0xD8, 0xDC))
    # Sağ üst petrol mavisi logo kutusu
    add_rect(slide, 11.25, 0.34, 2.083, 1.02, PETROL_RGB)
    slide.shapes.add_picture(str(LOGO_PETROL_PATH), Inches(11.90), Inches(0.45), width=Inches(0.80), height=Inches(0.80))

    # Başlık metni
    add_textbox(slide, 0.65, 0.42, 10.4, 0.86, title, font_size=24, bold=True, color=PETROL_RGB, valign=MSO_ANCHOR.MIDDLE)

    # Alt şerit ve sağ alt kurumsal dekoratif bloklar
    add_rect(slide, 0.0, 7.16, 13.333, 0.34, WHITE_RGB)
    add_rect(slide, 10.15, 7.16, 1.85, 0.34, ACCENT_GRAY_RGB)
    add_rect(slide, 12.00, 7.16, 1.333, 0.34, PETROL_RGB)

    add_textbox(
        slide,
        0.55,
        7.17,
        8.5,
        0.30,
        "İnönü Üniversitesi Bilgisayar Mühendisliği  |  Proje No: 19 — Ahmet Utku Karaca",
        font_size=9.5,
        color=TEXT_MUTED_RGB,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_textbox(
        slide,
        12.05,
        7.17,
        1.15,
        0.30,
        f"{slide_no} / {total_slides}",
        font_size=10.5,
        bold=True,
        color=WHITE_RGB,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )


def build_pptx() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    total = 12

    # ---- SLAYT 1: KURUMSAL KAPAK ----
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, PETROL_RGB)
    s1.shapes.add_picture(str(LOGO_PETROL_PATH), Inches(6.02), Inches(0.75), width=Inches(1.30), height=Inches(1.30))
    add_textbox(s1, 2.0, 2.18, 9.333, 0.55, "İNÖNÜ ÜNİVERSİTESİ", font_size=22, bold=True, color=WHITE_RGB, align=PP_ALIGN.CENTER)
    add_textbox(
        s1,
        1.2,
        2.98,
        10.933,
        1.55,
        "FETAL ULTRASON GÖRÜNTÜLERİNİN\nDERİN ÖĞRENME İLE OTOMATİK SINIFLANDIRILMASI",
        font_size=31,
        bold=True,
        color=WHITE_RGB,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
        line_spacing=1.22,
    )
    add_textbox(s1, 2.0, 4.92, 9.333, 0.45, "Ahmet Utku KARACA", font_size=19, bold=True, color=WHITE_RGB, align=PP_ALIGN.CENTER)
    add_textbox(
        s1,
        2.0,
        5.32,
        9.333,
        0.40,
        "02235076092  |  Bilgisayar Mühendisliği Bitirme Projesi  |  Proje No: 19",
        font_size=14,
        color=PptRGB(0xE0, 0xF2, 0xF1),
        align=PP_ALIGN.CENTER,
    )
    add_textbox(
        s1,
        2.0,
        5.72,
        9.333,
        0.36,
        "Danışman: Barış Baykant ALAGÖZ",
        font_size=13.5,
        color=PptRGB(0xE0, 0xF2, 0xF1),
        align=PP_ALIGN.CENTER,
    )
    add_rect(s1, 5.2, 6.22, 2.933, 0.028, WHITE_RGB)
    add_textbox(s1, 2.0, 6.36, 9.333, 0.45, "ARALIK 2026 - MALATYA", font_size=15, bold=True, color=WHITE_RGB, align=PP_ALIGN.CENTER)

    # ---- SLAYT 2: PROJE ÖZETİ, KAPSAM VE MİMARİ ----
    s2 = prs.slides.add_slide(blank)
    apply_content_chrome(s2, "PROJE ÖZETİ, KAPSAM VE SİSTEM MİMARİSİ", 2, total)
    add_bullets_box(
        s2,
        0.65,
        1.62,
        12.0,
        1.75,
        [
            ("Amaç: ", "Fetal ultrason görüntülerinin ResNet-50 ve EfficientNet-B0 ile otomatik sınıflandırılması, Grad-CAM ile açıklanabilirliği ve hekim karar destek arayüzü geliştirilmesi."),
            ("Güncel Kapsam: ", "Manuel segmentasyon (U-Net) çıkarıldı; veri doğrulaması sonrası temiz 2 sınıflı yapıya (Malignant vs. Normal/Benign) odaklanıldı."),
            ("Donanım: ", "GPU hızlandırmalı PyTorch 2.14.1+cu126 ve FP16 karma hassasiyetli eğitim."),
        ],
        font_size=14,
        space_after=7,
    )
    fit_image_in_box(s2, ARCH_PNG_PATH, 0.55, 3.40, 12.23, 3.55)

    # ---- SLAYT 3: HAM VERİ DENETİMİ VE TEMİZLİK ----
    s3 = prs.slides.add_slide(blank)
    apply_content_chrome(s3, "ADIM 1: HAM VERİ DENETİMİ VE TEMİZLEME HUNİSİ", 3, total)
    fit_image_in_box(s3, FIG_H2, 0.45, 1.55, 8.15, 5.45)
    add_bullets_box(
        s3,
        8.75,
        1.85,
        4.10,
        4.7,
        [
            ("Ham Havuz: ", "2.966 dosya (2.964 PNG + 2 Thumbs.db) salt okunur denetlendi."),
            ("Maske Kirliliği: ", "999 HC18 anotasyonu ve 296 ikili maske dışlandı."),
            ("Kritik Çakışma: ", "benign ve normal klasörlerindeki 335 gerçek US %100 MD5 kopyasıydı → normal_benign olarak tekilleştirildi."),
            ("Nihai Havuz: ", "1.334 tekil gerçek US (999 Malignant, 335 Normal/Benign)."),
            ("Sızıntı Önleme: ", "Hazır train/test bölünmesi ve uyumsuz FetusDataset.csv (CTG) kullanılmadı."),
        ],
        font_size=13.2,
        space_after=11,
    )

    # ---- SLAYT 4: 4 AŞAMALI ÖN İŞLEME ----
    s4 = prs.slides.add_slide(blank)
    apply_content_chrome(s4, "ADIM 2: 4 AŞAMALI GÖRÜNTÜ ÖN İŞLEME HATTI", 4, total)
    fit_image_in_box(s4, FIG_H3, 0.45, 1.58, 12.43, 4.35)
    # Alt özet metrik şeridi
    kpi_specs = [
        ("Ortalama Parlaklık", "+%51.5", "39.79 → 60.26"),
        ("Kontrast (RMS Std)", "+%35.0", "41.37 → 55.86"),
        ("Kenar Gradyanı (Sobel)", "+%40.3", "60.22 → 84.48"),
        ("Shannon Entropisi", "+%10.2", "6.09 → 6.71 bit"),
    ]
    for i, (lbl, val, sub) in enumerate(kpi_specs):
        lx = 0.65 + i * 3.08
        add_rect(s4, lx, 6.02, 2.82, 0.96, WHITE_RGB, line_rgb=PETROL_RGB, line_pt=1.2)
        add_textbox(s4, lx + 0.08, 6.06, 2.66, 0.25, lbl, font_size=10.5, bold=True, color=TEXT_MUTED_RGB, align=PP_ALIGN.CENTER)
        add_textbox(s4, lx + 0.08, 6.30, 2.66, 0.36, val, font_size=19, bold=True, color=PETROL_RGB, align=PP_ALIGN.CENTER)
        add_textbox(s4, lx + 0.08, 6.66, 2.66, 0.24, sub, font_size=9.5, color=TEXT_DARK_RGB, align=PP_ALIGN.CENTER)

    # ---- SLAYT 5: %80/%20 AYRIM VE ÇOĞALTMA ----
    s5 = prs.slides.add_slide(blank)
    apply_content_chrome(s5, "ADIM 2: SIZINTISIZ %80 / %20 AYRIM VE VERİ ÇOĞALTMA", 5, total)
    fit_image_in_box(s5, FIG_H4_SPLIT, 0.45, 1.56, 12.43, 4.10)
    add_bullets_box(
        s5,
        0.65,
        5.78,
        12.0,
        1.25,
        [
            ("Grup-Duyarlı Ayrım: ", "6 yüksek benzerlikli ardışık kare çifti bölünmeden ayrıldı (Train ∩ Test MD5 = 0, Grup = 0)."),
            ("Ultrason Fiziğine Uygun Çoğaltma: ", "Yalnızca eğitim azınlığına (268) yatay çevirme, ±12° döndürme, ölçek/kaydırma ve aktif piksel kazanç ayarı ile +531 görüntü → 799 vs. 799 (1:1)."),
        ],
        font_size=13.2,
        space_after=6,
    )

    # ---- SLAYT 6: RESNET-50 VS EFFICIENTNET-B0 ----
    s6 = prs.slides.add_slide(blank)
    apply_content_chrome(s6, "ADIM 3: RESNET-50 VS. EFFICIENTNET-B0 KARŞILAŞTIRMASI", 6, total)
    fit_image_in_box(s6, FIG_H6, 0.45, 1.52, 9.00, 5.48)
    add_bullets_box(
        s6,
        9.55,
        1.88,
        3.40,
        4.7,
        [
            ("Adil Protokol: ", "Aynı bölünme (1.361 / 160 / 267), FP16 AMP, 2 aşamalı eğitim."),
            ("Verimlilik: ", "EfficientNet-B0 5.86× daha hafif (4.01M vs. 23.51M) ve %13.2 daha az VRAM."),
            ("Test Başarımı: ", "EfficientNet-B0 tüm metriklerde önde: Acc %66.7 vs. %62.5 | Macro-F1 %51.3 vs. %45.6."),
            ("Sonraki İhtiyaç: ", "Düşük özgüllük (%13.4–20.9) nedeniyle sonraki adımda optimizasyon ve 5-kat CV yapıldı."),
        ],
        font_size=12.8,
        space_after=12,
    )

    # ---- SLAYT 7: 5-KATLI ÇAPRAZ DOĞRULAMA ----
    s7 = prs.slides.add_slide(blank)
    apply_content_chrome(s7, "ADIM 4: HİPERPARAMETRE OPTİMİZASYONU VE 5-KATLI CV", 7, total)
    fit_image_in_box(s7, FIG_H7, 0.42, 1.52, 8.95, 5.48)
    add_bullets_box(
        s7,
        9.48,
        1.80,
        3.48,
        5.0,
        [
            ("HP Seçimi: ", "Kat-1'de 3 konfigürasyon test edildi; HP1_Temel_Agirliksiz seçildi (ValLoss 0.626)."),
            ("ResNet-50 (5-Kat): ", "Acc %74.8 ± 0.8 | Sens %97.6 | Spec %6.9 | Dengeli %52.2 ± 2.3."),
            ("EfficientNet-B0 (5-Kat): ", "Acc %75.3 ± 0.5 | Sens %99.1 | Spec %4.5 | Dengeli %51.8 ± 2.0."),
            ("Dürüst Yorum: ", "%74.9 çoğunluk oranı nedeniyle ham doğruluk yanıltıcıdır; gerçek ayrım gücü ~%52 bandındadır."),
        ],
        font_size=12.7,
        space_after=11,
    )

    # ---- SLAYT 8: ROC EĞRİSİ VE YOUDEN-J ----
    s8 = prs.slides.add_slide(blank)
    apply_content_chrome(s8, "ADIM 5: ROC EĞRİSİ (%95 GA) VE YOUDEN-J EŞİK ANALİZİ", 8, total)
    fit_image_in_box(s8, FIG_H8_ROC, 0.50, 1.58, 12.33, 4.45)
    add_bullets_box(
        s8,
        0.65,
        6.12,
        12.0,
        0.95,
        [
            ("OOF (n=1.334): ", "ResNet-50 AUC = 0.555 (%95 GA: 0.520–0.591, Youden-J eşik = 0.721 → Spec %66.3)  |  EfficientNet-B0 AUC = 0.531 (eşik = 0.703 → Spec %60.0)."),
        ],
        font_size=12.8,
        space_after=4,
    )

    # ---- SLAYT 9: İSTATİSTİKSEL t-TESTİ ----
    s9 = prs.slides.add_slide(blank)
    apply_content_chrome(s9, "ADIM 5: İSTATİSTİKSEL t-TESTİ ANALİZLERİ", 9, total)
    fit_image_in_box(s9, FIG_H8_TT, 0.50, 1.58, 12.33, 4.28)
    add_bullets_box(
        s9,
        0.65,
        5.96,
        12.0,
        1.10,
        [
            ("Eşleştirilmiş t-Testi (5 Kat): ", "ResNet-50 ve EfficientNet-B0 arasında hiçbir metrikte anlamlı fark yoktur (p ≥ 0.131)."),
            ("Welch t-Testi (Sınıf Grupları): ", "OOF olasılıkları anlamlı (ResNet p=0.00027, EffNet p=0.0455), ancak temel görüntü özelliklerinde fark yoktur (p ≥ 0.146)."),
        ],
        font_size=12.8,
        space_after=5,
    )

    # ---- SLAYT 10: GRAD-CAM ----
    s10 = prs.slides.add_slide(blank)
    apply_content_chrome(s10, "ADIM 5: GRAD-CAM AÇIKLANABİLİR YAPAY ZEKÂ ANALİZİ", 10, total)
    fit_image_in_box(s10, FIG_H8_GC, 0.55, 1.50, 7.60, 5.55)
    add_bullets_box(
        s10,
        8.40,
        1.95,
        4.45,
        4.6,
        [
            ("Hedef Katmanlar: ", "ResNet-50 → layer4[-1]  |  EfficientNet-B0 → features[-1]."),
            ("Nicel Odak Doğrulaması (n=50): ", "Isı haritası enerjisinin aktif ultrason alanına düşme oranı ResNet-50 %89.8 ± 6.4, EfficientNet-B0 %89.6 ± 7.5."),
            ("Klinik Yorum: ", "Her iki model de siyah çerçeve yerine gerçek ultrason bölgesine odaklanmaktadır; ResNet-50 TP/FP örneklerinde fetal baş merkezini daha sıkı işaret etmektedir."),
        ],
        font_size=13.5,
        space_after=14,
    )

    # ---- SLAYT 11: STREAMLIT DEMO ARAYÜZÜ ----
    s11 = prs.slides.add_slide(blank)
    apply_content_chrome(s11, "ADIM 6: HEKİM KARAR DESTEK DEMO ARAYÜZÜ (STREAMLIT)", 11, total)
    fit_image_in_box(s11, FIG_H9, 0.45, 1.58, 12.43, 4.32)
    add_bullets_box(
        s11,
        0.65,
        6.00,
        12.0,
        1.08,
        [
            ("Özellikler: ", "Tekli/ikili model seçimi, 4 aşamalı ön işleme önizlemesi, Youden-J eşik ayarı, Grad-CAM ısı haritası ve JSON vaka raporu indirme."),
            ("Doğrulama & Hız: ", "Streamlit sağlık testi 200 OK; GPU çıkarım + Grad-CAM süresi: ResNet-50 ~20 ms, EfficientNet-B0 ~27–30 ms."),
        ],
        font_size=12.8,
        space_after=5,
    )

    # ---- SLAYT 12: SONUÇ VE TEŞEKKÜR (Şablon Slayt 3 tarzı ortalanmış düzen) ----
    s12 = prs.slides.add_slide(blank)
    apply_content_chrome(s12, "SONUÇ, SINIRLILIKLAR VE GELECEK ÇALIŞMALAR", 12, total)
    add_textbox(
        s12,
        1.35,
        1.95,
        10.633,
        3.20,
        "•  Projenin tüm aşamaları (veri denetimi, 4 aşamalı ön işleme, sızıntısız ayrım, GPU eğitimi, 5-katlı CV, ROC/t-testi, Grad-CAM ve Streamlit demo arayüzü) başarıyla tamamlandı.\n\n"
        "•  Bilimsel şeffaflık gereği sonuçlar şişirilmedi: mevcut açık veri setindeki benign-normal çakışması ve sınıf içi görsel örtüşme nedeniyle gerçek ayrım gücü ROC-AUC 0.53–0.56 bandında kaldı.\n\n"
        "•  Sistem mimarisi tamamen modülerdir; radyolog onaylı, çok merkezli 3 sınıflı harici veri seti ile yeniden eğitime ve klinik doğrulamaya hazırdır.",
        font_size=16,
        color=TEXT_DARK_RGB,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
        line_spacing=1.28,
    )
    add_rect(s12, 4.9, 5.45, 3.533, 0.035, PETROL_RGB)
    add_textbox(
        s12,
        2.0,
        5.68,
        9.333,
        0.95,
        "TEŞEKKÜRLER\nAhmet Utku KARACA  |  02235076092  |  Proje No: 19",
        font_size=20,
        bold=True,
        color=PETROL_RGB,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
        line_spacing=1.35,
    )

    prs.save(str(PPTX_OUT))


def main():
    print("[*] Logolar ve genel mimari diyagramı üretiliyor...")
    generate_logos()
    generate_architecture_diagram()
    print("[*] Bitirme Projesi Kitapçığı (.docx) oluşturuluyor...")
    build_docx()
    print("[*] İnönü Üniversitesi Kurumsal Sunumu (.pptx) oluşturuluyor...")
    build_pptx()
    print(f"[+] DOCX kaydedildi: {DOCX_OUT}")
    print(f"[+] PPTX kaydedildi: {PPTX_OUT}")


if __name__ == "__main__":
    main()
