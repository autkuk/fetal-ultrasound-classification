# -*- coding: utf-8 -*-
"""
Kullanıcının manuel düzenlediği Bitirme_Projesi_Kitapcigi_Proje19.docx dosyasını
%100 koruyarak yerinde (in-place) "adım adım" akademik yapıya dönüştürür,
proje_genel_mimarisi.png ve Bitirme_Projesi_Sunumu_Proje19.pptx dosyalarını günceller,
metin/koruma kontrollerini ve MS Office COM PDF önizleme + TOC senkronizasyonunu yapar.
"""
from __future__ import annotations

import io
import re
import shutil
from copy import deepcopy
from pathlib import Path

from docx import Document
from PIL import Image
from pptx import Presentation

import teslim_belgeleri_olustur as tbo

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "outputs" / "teslim"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

DOCX_PATH = BASE_DIR / "Bitirme_Projesi_Kitapcigi_Proje19.docx"
BACKUP_PATH = ASSETS_DIR / "backup_manuel_kitapcik.docx"
PPTX_PATH = BASE_DIR / "Bitirme_Projesi_Sunumu_Proje19.pptx"
ARCH_PNG_PATH = ASSETS_DIR / "proje_genel_mimarisi.png"

DOCX_PDF = ASSETS_DIR / "_onizleme_kitapcik.pdf"
PPTX_PDF = ASSETS_DIR / "_onizleme_sunum.pdf"

# Yasaklı ifadeler regex'i (rapor ve sunum metninde 0 eşleşme olmalı)
FORBIDDEN_RE = re.compile(
    r"\bİP\s*\d|\bhafta\b|\bHafta\b|\bhaftada\b|\bhaftalarda\b|\bhaftalık\b|\bh[1-9](?:_dogrulama)?\.py\b",
    re.UNICODE,
)


def replace_paragraph_text(paragraph, new_text: str) -> None:
    """Paragrafın ilk run biçimini (font, boyut, renk, kalın/italik) koruyarak metnini değiştirir."""
    if paragraph.runs:
        first_run = paragraph.runs[0]
        rPr_copy = deepcopy(first_run._r.rPr) if first_run._r.rPr is not None else None
        # İlk run dışındakileri temizle
        for r in list(paragraph.runs)[1:]:
            r._element.getparent().remove(r._element)
        first_run.text = new_text
        if rPr_copy is not None and first_run._r.rPr is None:
            first_run._r.insert(0, rPr_copy)
    else:
        paragraph.add_run(new_text)


def replace_cell_text(cell, new_text: str) -> None:
    """Tablo hücresinin ilk paragrafındaki run biçimini koruyarak metni günceller."""
    p = cell.paragraphs[0]
    replace_paragraph_text(p, new_text)


def replace_arch_image_in_docx(doc: Document, new_img_path: Path) -> None:
    """Şekil 1 altyazısından (P027) önceki paragraftaki (P026) gömülü görseli rId ile kesin olarak değiştirir."""
    p_img = doc.paragraphs[26]
    blips = p_img._element.xpath(".//*[local-name()='blip']")
    if len(blips) != 1:
        raise RuntimeError(f"P026 içinde tekil görsel blip bulunamadı (bulunan: {len(blips)})")

    embed_attr = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"
    r_id = blips[0].get(embed_attr)
    if not r_id or r_id not in doc.part.related_parts:
        raise RuntimeError(f"Geçersiz görsel ilişki kimliği (rId): {r_id}")

    part = doc.part.related_parts[r_id]
    with Image.open(io.BytesIO(part.blob)) as im:
        w, h = im.size
    ratio = w / float(h) if h else 0.0
    if ratio < 3.0:
        raise RuntimeError(
            f"P026 görselinin en-boy oranı mimari diyagram için beklenmeyen ({w}x{h}, oran={ratio:.2f})"
        )

    new_bytes = new_img_path.read_bytes()
    with Image.open(io.BytesIO(new_bytes)) as im_new:
        nw, nh = im_new.size
    part._blob = new_bytes
    print(f"[+] Gömülü Şekil 1 görseli (rId={r_id}) güncellendi: ({w}x{h}, oran={ratio:.2f}) -> ({nw}x{nh})")


def update_docx_inplace() -> None:
    """Kullanıcının manuel düzenlediği DOCX'i yedekleyip yalnızca hedeflenen yerleri günceller."""
    if not BACKUP_PATH.exists():
        shutil.copy2(DOCX_PATH, BACKUP_PATH)
        print(f"[+] Manuel kitapçık yedeği alındı: {BACKUP_PATH}")
    else:
        print(f"[*] Mevcut yedek korunuyor: {BACKUP_PATH}")

    doc = Document(str(DOCX_PATH))

    # --- 1) P025 ve P027 (Giriş son cümlesi & Şekil 1 altyazısı) ---
    p25 = doc.paragraphs[25]
    assert "9 haftalık planla yürütülmüştür." in p25.text, f"P025 beklenen ifade yok: {p25.text}"
    replace_paragraph_text(
        p25,
        p25.text.replace(
            "9 haftalık planla yürütülmüştür.",
            "aşamalı bir mühendislik yaklaşımıyla adım adım yürütülmüştür.",
        ),
    )

    p27 = doc.paragraphs[27]
    assert "5 iş paketli" in p27.text, f"P027 beklenen ifade yok: {p27.text}"
    replace_paragraph_text(
        p27,
        "Şekil 1. Projenin genel yapısı ve adım adım uçtan uca sistem mimarisi",
    )

    # --- 2) Gömülü proje_genel_mimarisi.png güncelle ---
    replace_arch_image_in_docx(doc, ARCH_PNG_PATH)

    # --- 3) İçindekiler Tablosu (T1) ---
    t1 = doc.tables[1]
    toc_new_titles = {
        2: "Adım 1: Ham Veri Envanteri, Kalite Denetimi ve Temizleme Süreci",
        3: "Adım 2: Görüntü Ön İşleme, Grup-Duyarlı Ayrım ve Veri Çoğaltma",
        4: "Adım 3: Derin Öğrenme Modelleri: ResNet-50 ve EfficientNet-B0",
        5: "Adım 4: Hiperparametre Optimizasyonu ve 5-Katlı Çapraz Doğrulama",
        6: "Adım 5: ROC Eğrisi, t-Testi ve Grad-CAM Analizleri",
        7: "Adım 6: Hekim Karar Destek Demo Arayüzü Uygulaması",
    }
    for row_idx, title in toc_new_titles.items():
        replace_cell_text(t1.rows[row_idx].cells[0], title)

    # --- 4) Bölüm başlıkları, gövde paragrafları ve şekil/tablo başlıkları (P046–P098) ---
    exact_replacements = {
        46: "Adım 1: Ham Veri Envanteri, Kalite Denetimi ve Temizleme Süreci",
        49: "Tablo 1. Aşamalı veri temizleme hunisi ve nihai etiket tablosu özeti",
        52: "Şekil 2. Ham veri bileşimi, kalite bulguları ve maske/çakışma örnekleri",
        54: "Şekil 3. Veri temizleme hunisi ve nihai 2 sınıflı etiket dağılımı",
        56: "Adım 2: Görüntü Ön İşleme, Grup-Duyarlı Ayrım ve Veri Çoğaltma",
        58: "Tablo 2. 4 aşamalı ön işleme öncesi ve sonrası nicel görüntü kalitesi metrikleri",
        68: "Adım 3: Derin Öğrenme Modelleri: ResNet-50 ve EfficientNet-B0 Eğitimi",
        70: "Tablo 3. ResNet-50 ve EfficientNet-B0 kilitli test seti (n=267) karşılaştırması",
        75: "Adım 4: Hiperparametre Optimizasyonu ve 5-Katlı Çapraz Doğrulama",
        77: "Tablo 4. 5-katlı grup-duyarlı çapraz doğrulama sonuçları (Ortalama ± Standart Sapma)",
        82: "Adım 5: ROC Eğrisi, t-Testi ve Grad-CAM Analizleri",
        84: "Tablo 5. ROC-AUC (%95 Bootstrap GA) ve istatistiksel t-testi özet sonuçları",
        94: "Adım 6: Hekim Karar Destek Demo Arayüzü Uygulaması",
    }
    for idx, new_txt in exact_replacements.items():
        replace_paragraph_text(doc.paragraphs[idx], new_txt)

    prefix_replacements = [
        (47, "1. haftada (h1.py) ", "İlk aşamada, "),
        (48, "2. haftada (h2.py) ", "Temizleme aşamasında, "),
        (57, "3. haftada (h3.py) ", "Ön işleme aşamasında, "),
        (62, "4. haftada (h4.py) ", "Veri ayrımı ve dengeleme adımında, "),
        (69, "5. ve 6. haftalarda (h5.py ve h6.py) iki mimari ", "Model eğitimi aşamasında, iki derin öğrenme mimarisi "),
        (76, "7. haftada (h7.py) ", "Doğrulama ve optimizasyon adımında, "),
        (83, "8. haftada (h8.py) ", "İstatistiksel değerlendirme ve açıklanabilirlik aşamasında, "),
        (95, "9. haftada ", "Son aşamada, "),
        (96, "h9_dogrulama.py ile yapılan uçtan uca GPU doğrulamasında", "Otomatik uçtan uca GPU doğrulamasında"),
    ]
    for idx, old_prefix, new_prefix in prefix_replacements:
        cur = doc.paragraphs[idx].text
        assert cur.startswith(old_prefix), f"P{idx:03d} beklenen başlangıç yok: {cur[:80]!r}"
        replace_paragraph_text(doc.paragraphs[idx], new_prefix + cur[len(old_prefix):])

    # --- 5) Tablo 4 (eski T4 -> yeni Tablo 3) sütun başlıkları ---
    t4 = doc.tables[4]
    assert "5. Hafta" in t4.rows[0].cells[1].text, f"T4[0,1] beklenmeyen: {t4.rows[0].cells[1].text}"
    assert "6. Hafta" in t4.rows[0].cells[2].text, f"T4[0,2] beklenmeyen: {t4.rows[0].cells[2].text}"
    replace_cell_text(t4.rows[0].cells[1], "ResNet-50")
    replace_cell_text(t4.rows[0].cells[2], "EfficientNet-B0")

    doc.save(str(DOCX_PATH))
    print(f"[+] DOCX yerinde güncellendi: {DOCX_PATH}")


def verify_texts() -> None:
    """Yasaklı İP/hafta/betik ifadelerinin olmadığını ve kullanıcı düzenlemelerinin korunduğunu doğrular."""
    doc = Document(str(DOCX_PATH))

    # 1) Kullanıcı düzenlemeleri koruma kontrolü
    all_docx_texts = [p.text for p in doc.paragraphs]
    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                all_docx_texts.append(cell.text)
    joined_docx = "\n".join(all_docx_texts)

    required_user_edits = [
        "Barış Baykant ALAGÖZ",
        "Bilgisayar Mühendisliği",
        "yüksek performanslı bilgisayar",
        "Streamlit 1.57.0 tabanlı web arayüzü",
        "Literatür taraması, veri setinin edinimi ve kapsamın belirlenmesi",
        "Ham ultrason verilerinin denetlenmesi, temizlenmesi ve tekilleştirilmesi",
        "Görüntü ön işleme, eğitim/test ayrımı ve veri çoğaltma çalışmalarının yapılması",
        "CNN modellerinin (ResNet-50 ve EfficientNet-B0) eğitilmesi ve karşılaştırılması",
        "Model doğrulaması, istatistiksel analiz ve Grad-CAM ile açıklanabilirlik testleri",
        "Karar destek demo arayüzünün geliştirilmesi, raporlama ve sunum hazırlığı",
    ]
    for req in required_user_edits:
        assert req in joined_docx, f"KORUMA HATASI: Kullanıcı düzenlemesi eksik -> {req!r}"

    # 2) DOCX yasaklı ifade kontrolü
    docx_hits = []
    for i, p in enumerate(doc.paragraphs):
        for m in FORBIDDEN_RE.finditer(p.text):
            docx_hits.append((f"P{i:03d}", m.group(0), p.text[:120]))
    for ti, t in enumerate(doc.tables):
        for ri, row in enumerate(t.rows):
            for ci, cell in enumerate(row.cells):
                for m in FORBIDDEN_RE.finditer(cell.text):
                    docx_hits.append((f"T{ti}[{ri},{ci}]", m.group(0), cell.text[:120]))

    # 3) PPTX yasaklı ifade kontrolü
    prs = Presentation(str(PPTX_PATH))
    pptx_hits = []
    for si, slide in enumerate(prs.slides, start=1):
        for shp in slide.shapes:
            if shp.has_text_frame:
                txt = shp.text_frame.text
                for m in FORBIDDEN_RE.finditer(txt):
                    pptx_hits.append((f"Slayt {si}", m.group(0), txt[:120]))
            if shp.has_table:
                for row in shp.table.rows:
                    for cell in row.cells:
                        for m in FORBIDDEN_RE.finditer(cell.text):
                            pptx_hits.append((f"Slayt {si} Tablo", m.group(0), cell.text[:120]))

    if docx_hits:
        raise AssertionError(f"DOCX içinde yasaklı ifade bulundu: {docx_hits}")
    if pptx_hits:
        raise AssertionError(f"PPTX içinde yasaklı ifade bulundu: {pptx_hits}")

    print("[+] Metin doğrulaması BAŞARILI: DOCX ve PPTX içinde 0 yasaklı (İP/hafta/h*.py) ifade.")
    print("[+] Kullanıcı düzenlemelerinin tamamı (%100) doğrulandı.")


def _run_ps_com_script(ps_script: str) -> None:
    """Windows PowerShell 5.1 üzerinden MS Office COM betiği çalıştırır."""
    import subprocess
    res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"PowerShell COM hatası:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}")


def export_word_pdf_via_com() -> None:
    """PowerShell Word.Application COM ile DOCX -> PDF dışa aktarır."""
    docx_abs = str(DOCX_PATH.resolve())
    pdf_abs = str(DOCX_PDF.resolve())
    ps = (
        "$word = New-Object -ComObject Word.Application; "
        "$word.Visible = $false; "
        "try { "
        f"$doc = $word.Documents.Open('{docx_abs}', $false, $true); "
        f"$doc.ExportAsFixedFormat('{pdf_abs}', 17); "
        "$doc.Close($false); "
        "} finally { $word.Quit() }"
    )
    _run_ps_com_script(ps)
    print(f"[+] Word PDF önizleme üretildi: {DOCX_PDF}")


def export_pdf_via_com() -> None:
    """MS Word ve PowerPoint COM ile PDF önizlemelerini üretir."""
    export_word_pdf_via_com()

    pptx_abs = str(PPTX_PATH.resolve())
    pdf_abs = str(PPTX_PDF.resolve())
    ps = (
        "$ppt = New-Object -ComObject PowerPoint.Application; "
        "try { "
        f"$pres = $ppt.Presentations.Open('{pptx_abs}', $true, $false, $false); "
        f"$pres.SaveAs('{pdf_abs}', 32); "
        "$pres.Close(); "
        "} finally { $ppt.Quit() }"
    )
    _run_ps_com_script(ps)
    print(f"[+] PowerPoint PDF önizleme üretildi: {PPTX_PDF}")


def sync_toc_pages_from_pdf() -> bool:
    """PDF'ten gerçek başlık sayfa numaralarını okur; T1 farklıysa günceller."""
    from pypdf import PdfReader

    reader = PdfReader(str(DOCX_PDF))
    num_pages = len(reader.pages)
    page_texts = [p.extract_text() or "" for p in reader.pages]

    def find_page(needle: str, start_idx: int = 3) -> int:
        for idx in range(start_idx, num_pages):
            if needle in page_texts[idx]:
                return idx + 1
        return -1

    probes = [
        (0, "GİRİŞ"),
        (1, "Proje için İhtiyaç Duyulan Donanım"),
        (2, "Adım 1: Ham Veri Envanteri"),
        (3, "Adım 2: Görüntü Ön İşleme"),
        (4, "Adım 3: Derin Öğrenme Modelleri"),
        (5, "Adım 4: Hiperparametre Optimizasyonu"),
        (6, "Adım 5: ROC Eğrisi"),
        (7, "Adım 6: Hekim Karar Destek Demo"),
        (8, "Projenin Olası Uygulama Alanları"),
        (9, "Kaynakça"),
    ]

    doc = Document(str(DOCX_PATH))
    t1 = doc.tables[1]
    changed = False
    print(f"[*] Toplam DOCX PDF sayfası: {num_pages}")
    for row_idx, needle in probes:
        actual = find_page(needle, start_idx=3)
        current = t1.rows[row_idx].cells[1].text.strip()
        print(f"    TOC[{row_idx}] '{needle[:32]}': mevcut={current}, gerçek={actual}")
        if actual > 0 and current != str(actual):
            replace_cell_text(t1.rows[row_idx].cells[1], str(actual))
            changed = True

    if changed:
        doc.save(str(DOCX_PATH))
        print("[+] İÇİNDEKİLER sayfa numaraları gerçek PDF sayfalarıyla eşitlendi.")
    else:
        print("[+] İÇİNDEKİLER sayfa numaraları zaten birebir eşleşiyor.")
    return changed


def main():
    print("[*] Adım 1: Yeni 'Adım 1–5' mimari diyagramı üretiliyor...")
    tbo.generate_architecture_diagram()
    print("[*] Adım 2: Bitirme_Projesi_Kitapcigi_Proje19.docx yerinde güncelleniyor...")
    update_docx_inplace()
    print("[*] Adım 3: Bitirme_Projesi_Sunumu_Proje19.pptx yeniden üretiliyor...")
    tbo.build_pptx()
    print("[*] Adım 4: Metin ve kullanıcı düzenlemesi koruma kontrolleri çalışıyor...")
    verify_texts()
    print("[*] Adım 5: MS Office COM PDF dışa aktarımı...")
    export_pdf_via_com()
    if sync_toc_pages_from_pdf():
        print("[*] Güncellenen TOC ile Word PDF tekrar dışa aktarılıyor...")
        export_word_pdf_via_com()
        print(f"[+] Güncel Word PDF hazır: {DOCX_PDF}")


if __name__ == "__main__":
    main()
