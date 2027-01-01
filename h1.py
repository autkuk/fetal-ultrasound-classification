import argparse
import hashlib
import os
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

# Varsayılan olarak pencere açmadan arka planda PNG üret; --show verilirse ekranda göster
parser = argparse.ArgumentParser(description="1. Hafta (İP 1.1) - Ham Veri Envanteri ve Kalite Denetimi")
parser.add_argument("--show", action="store_true", help="Grafikleri ekranda etkileşimli olarak göster")
args, _ = parser.parse_known_args()
if not args.show:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Türkçe karakter desteği için font ayarı
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Tahoma"]
plt.rcParams["axes.unicode_minus"] = False

# 1. Dizin Yolları ve Sabitler
BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT = BASE_DIR / "Ultrasound Fetus Dataset" / "Ultrasound Fetus Dataset" / "Data" / "Data"
DATASETS_DIR = DATA_ROOT / "Datasets"
OUTPUT_DIR = BASE_DIR / "outputs" / "hafta1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_CLASSES = ("malignant", "benign", "normal")
VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DARK_THRESHOLD = 10.0  # Ortalama piksel yoğunluğu 10 altındaysa boş/karanlık say


def read_image_safe(filepath: str):
    """Türkçe karakter veya boşluk içeren Windows yollarında orijinal kanal sayısıyla güvenli okuma."""
    try:
        data = np.fromfile(filepath, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    except Exception:
        return None


def compute_md5(filepath: str) -> str:
    """Dosya bütünlüğü ve birebir kopya/çakışma tespiti için MD5 özeti hesaplar."""
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def classify_file_type(filename: str) -> str:
    """Dosya adına göre görüntünün gerçek US, HC18 anotasyon veya ikili maske olduğunu belirler."""
    low = filename.lower()
    if "_annotation" in low:
        return "anotasyon_hc18"
    if "mask" in low:
        return "maske_ikili"
    return "gercek_us"


def scan_split_folder(folder: Path) -> dict:
    """Alt klasörlerdeki (train/validation/test/OverlayedImages) gerçek US, maske/anotasyon ve görüntü dışı dosya sayılarını sayar."""
    summary = {
        "siniflar": {},
        "dosya_hashes": {},  # (sinif, dosya_adi) -> md5
        "goruntu_disi": [],
    }
    if not folder.exists():
        return summary

    for root, _, files in os.walk(folder):
        cls = os.path.basename(root).strip().lower()
        if cls not in TARGET_CLASSES:
            continue
        cls_stats = summary["siniflar"].setdefault(
            cls, {"toplam_goruntu": 0, "gercek_us": 0, "anotasyon_hc18": 0, "maske_ikili": 0}
        )
        for fname in sorted(files):
            fpath = os.path.join(root, fname)
            ext = os.path.splitext(fname)[1].lower()
            if ext not in VALID_EXTS:
                summary["goruntu_disi"].append((cls, fname, fpath))
                continue
            ftype = classify_file_type(fname)
            cls_stats["toplam_goruntu"] += 1
            cls_stats[ftype] += 1
            if ftype == "gercek_us":
                summary["dosya_hashes"][(cls, fname)] = compute_md5(fpath)
    return summary


def to_display_rgb(img: np.ndarray) -> np.ndarray:
    """Gri, BGR veya BGRA görüntüyü Matplotlib gösterimi için RGB dizisine çevirir."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def main():
    if not DATASETS_DIR.exists():
        print(f"[!] HATA: '{DATASETS_DIR}' bulunamadı. Klasör yolunu kontrol edin.")
        raise SystemExit(1)

    print("=" * 72)
    print(" 1. HAFTA (İP 1.1) - HAM VERİ ENVANTERİ VE KALİTE DENETİMİ")
    print("=" * 72)

    # 2. Alternatif Klasörler ve CSV Yapısı Teşhisi (Salt Okunur)
    print("[*] Veri Seti Klasör Yapısı Karşılaştırması:")
    split_summaries = {}
    for sub in ["Datasets", "train", "validation", "test", "OverlayedImages"]:
        info = scan_split_folder(DATA_ROOT / sub)
        split_summaries[sub] = info
        if info["siniflar"]:
            toplam = sum(v["toplam_goruntu"] for v in info["siniflar"].values())
            gercek = sum(v["gercek_us"] for v in info["siniflar"].values())
            mask_annot = toplam - gercek
            detay = ", ".join(
                f"{k}: {v['gercek_us']} gerçek / {v['anotasyon_hc18'] + v['maske_ikili']} maske-anot"
                for k, v in sorted(info["siniflar"].items())
            )
            print(f"    - {sub:<16}: {toplam:>4} görüntü ({gercek:>4} gerçek US, {mask_annot:>4} maske/anot) | {detay}")

    # Hazır train/test arası çapraz sınıf ve birebir sızıntı kontrolü
    train_hashes = split_summaries["train"]["dosya_hashes"]
    test_hashes = split_summaries["test"]["dosya_hashes"]
    if train_hashes and test_hashes:
        train_by_cls = {c: {h for (cls, _), h in train_hashes.items() if cls == c} for c in TARGET_CLASSES}
        test_by_cls = {c: {h for (cls, _), h in test_hashes.items() if cls == c} for c in TARGET_CLASSES}
        leak_b_n = len(train_by_cls["benign"] & test_by_cls["normal"])
        leak_n_b = len(train_by_cls["normal"] & test_by_cls["benign"])
        leak_same = sum(len(train_by_cls[c] & test_by_cls[c]) for c in TARGET_CLASSES)
        print(
            f"[!] Hazır Split Sızıntı Teşhisi (Gerçek US MD5): "
            f"train/benign ∩ test/normal = {leak_b_n}, "
            f"train/normal ∩ test/benign = {leak_n_b}, "
            f"aynı sınıf içi = {leak_same}"
        )

    for csv_candidate in [BASE_DIR / "ultrasound_fetus.csv", DATA_ROOT / "FetusDataset.csv"]:
        if csv_candidate.exists():
            try:
                tmp_df = pd.read_csv(csv_candidate)
                cols_preview = ", ".join(list(tmp_df.columns[:5])) + f" ... (+{max(0, len(tmp_df.columns) - 5)} sütun)"
                print(f"[*] CSV Teşhisi -> {csv_candidate.name}: {len(tmp_df)} satır, {len(tmp_df.columns)} sütun | {cols_preview}")
                if "fetal_health" in tmp_df.columns:
                    print("    [!] UYARI: FetusDataset.csv görüntü etiket tablosu değil, tablosal CTG (fetal_health) verisidir.")
            except Exception as exc:
                print(f"[!] {csv_candidate.name} okunamadı: {exc}")

    # 3. Ana 'Datasets' Klasörünü Detaylı Tarama (Hiçbir dosya değiştirilmez/silinmez)
    records = []
    corrupted_files = []
    non_image_files = []
    sayac = 0

    for root, _, files in os.walk(DATASETS_DIR):
        if "overlayedimages" in root.lower():
            continue

        sinif = os.path.basename(root).strip().lower()
        if sinif not in TARGET_CLASSES:
            continue

        for fname in sorted(files):
            file_path = os.path.join(root, fname)
            ext = os.path.splitext(fname)[1].lower()
            if ext not in VALID_EXTS:
                non_image_files.append({"sinif": sinif, "dosya_adi": fname, "dosya_yolu": file_path})
                continue

            img = read_image_safe(file_path)
            if img is None:
                corrupted_files.append(file_path)
                continue

            sayac += 1
            if img.ndim == 2:
                h, w = img.shape
                c = 1
            else:
                h, w, c = img.shape

            # Parlaklık hesabında alfa kanalı varsa hariç tut
            pixel_view = img[:, :, :3] if (img.ndim == 3 and c == 4) else img
            mean_intensity = float(np.mean(pixel_view))
            std_intensity = float(np.std(pixel_view))
            is_dark = mean_intensity < DARK_THRESHOLD
            md5_val = compute_md5(file_path)
            dosya_turu = classify_file_type(fname)

            records.append(
                {
                    "goruntu_id": f"US_{sayac:04d}",
                    "dosya_adi": fname,
                    "dosya_yolu": file_path,
                    "sinif": sinif,
                    "dosya_turu": dosya_turu,
                    "genislik_px": int(w),
                    "yukseklik_px": int(h),
                    "en_boy_orani": round(w / h, 4) if h > 0 else 0.0,
                    "cozunurluk": f"{w}x{h}",
                    "orijinal_kanal_sayisi": int(c),
                    "veri_tipi": str(img.dtype),
                    "ortalama_parlaklik": round(mean_intensity, 2),
                    "parlaklik_std": round(std_intensity, 2),
                    "bos_karanlik_mi": bool(is_dark),
                    "md5_hash": md5_val,
                }
            )

    df = pd.DataFrame(records)
    if df.empty:
        print("[!] Taranacak görüntü bulunamadı.")
        raise SystemExit(1)

    # 4. Kopya ve Sınıflar Arası Çakışma Analizi (Dosya silmeden etiketleme)
    hash_class_counts = df.groupby("md5_hash")["sinif"].nunique()
    cross_class_hashes = set(hash_class_counts[hash_class_counts > 1].index)
    df["siniflar_arasi_cakisma"] = df["md5_hash"].isin(cross_class_hashes)
    df["sinif_ici_kopya"] = df.duplicated(subset=["sinif", "md5_hash"], keep="first")

    df_real = df[df["dosya_turu"] == "gercek_us"].copy()
    df_mask_annot = df[df["dosya_turu"] != "gercek_us"].copy()

    real_cross_hashes = set(
        df_real.groupby("md5_hash")["sinif"].nunique().loc[lambda s: s > 1].index
    )
    cakisma_ozeti = (
        df_real[df_real["md5_hash"].isin(real_cross_hashes)]
        .groupby("md5_hash")["sinif"]
        .apply(lambda s: " <-> ".join(sorted(s.unique())))
        .value_counts()
    )

    tekil_gercek_sayisi = df_real["md5_hash"].nunique()
    cakismasiz_gercek_df = df_real[
        (~df_real["bos_karanlik_mi"])
        & (~df_real["sinif_ici_kopya"])
        & (~df_real["siniflar_arasi_cakisma"])
    ]

    # 5. Terminal Raporu
    print("\n" + "-" * 72)
    print(" HAM VERİ ENVANTERİ VE KALİTE BULGULARI (Datasets Klasörü)")
    print("-" * 72)
    print(f"Toplam Ham Görüntü (PNG)                  : {len(df)}")
    print(f"  - Gerçek Fetal Ultrason (*HC.png)       : {len(df_real)} (Tekil MD5: {tekil_gercek_sayisi})")
    print(f"  - HC18 Elips Anotasyonu (*_Annotation)  : {int((df['dosya_turu'] == 'anotasyon_hc18').sum())}")
    print(f"  - İkili Segmentasyon Maskesi (*mask*)   : {int((df['dosya_turu'] == 'maske_ikili').sum())}")
    print(f"Görüntü Dışı Sistem Dosyası (Thumbs.db)   : {len(non_image_files)}")
    print(f"Bozuk / Okunamayan Görüntü                : {len(corrupted_files)}")
    print(f"İP 1.1 Min. Hedefi (>= 500 gerçek US)     : {'BAŞARILI' if tekil_gercek_sayisi >= 500 else 'YETERSİZ'} ({tekil_gercek_sayisi} tekil gerçek US)")
    print(f"Gerçek US Boş / Karanlık (<10)            : {int(df_real['bos_karanlik_mi'].sum())}")
    print(f"Maske/Anotasyon Boş / Karanlık (<10)      : {int(df_mask_annot['bos_karanlik_mi'].sum())}")
    print(f"Sınıf İçi Mükerrer Kopya (Tümü / Gerçek)  : {int(df['sinif_ici_kopya'].sum())} / {int(df_real['sinif_ici_kopya'].sum())}")
    print(f"Sınıflar Arası Çakışan Tekil Hash         : {len(cross_class_hashes)} (Toplam {int(df['siniflar_arasi_cakisma'].sum())} dosya)")

    print("\n--- Sınıf x Dosya Türü Dağılımı ---")
    print(pd.crosstab(df["sinif"], df["dosya_turu"], margins=True, margins_name="Toplam"))

    print("\n--- Gerçek US Sınıflar Arası Çakışma Detayı ---")
    if cakisma_ozeti.empty:
        print("Çakışma yok.")
    else:
        print(cakisma_ozeti)

    print("\n--- Çakışmasız/Temiz Gerçek US Adayı (2. Hafta Ön İnceleme) ---")
    print(cakismasiz_gercek_df["sinif"].value_counts().reindex(TARGET_CLASSES, fill_value=0))

    print("\n--- Gerçek US Çözünürlük ve Parlaklık Heterojenliği ---")
    print(f"Benzersiz çözünürlük sayısı : {df_real['cozunurluk'].nunique()}")
    print(
        f"Genişlik aralığı            : {df_real['genislik_px'].min()} - {df_real['genislik_px'].max()} px | "
        f"Yükseklik: {df_real['yukseklik_px'].min()} - {df_real['yukseklik_px'].max()} px"
    )
    print(
        f"Parlaklık aralığı           : {df_real['ortalama_parlaklik'].min():.2f} - "
        f"{df_real['ortalama_parlaklik'].max():.2f} (Ort: {df_real['ortalama_parlaklik'].mean():.2f})"
    )
    print("Kanal sayısı dağılımı       :", df_real["orijinal_kanal_sayisi"].value_counts().to_dict())
    print("En sık ilk 5 çözünürlük     :")
    print(df_real["cozunurluk"].value_counts().head(5))
    print("=" * 72)

    # 6. CSV Çıktısı
    csv_out = OUTPUT_DIR / "hafta1_veri_envanteri.csv"
    df.to_csv(csv_out, index=False, encoding="utf-8-sig")
    print(f"\n[+] 1. Hafta envanter CSV kaydedildi: {csv_out}")

    # 7. Grafik 1: Kalite ve Çakışma Raporu (GridSpec 12 sütun ile çakışmasız yerleşim)
    fig1 = plt.figure(figsize=(16.5, 9.8), dpi=300)
    gs = GridSpec(2, 12, figure=fig1, height_ratios=[1.15, 1.0], hspace=0.45, wspace=0.45)

    # Üst Sol: Sınıf Bazlı Ham Dosya Bileşimi (Yığılmış Çubuk)
    ax1 = fig1.add_subplot(gs[0, 0:5])
    sinif_sirasi = list(TARGET_CLASSES)
    x = np.arange(len(sinif_sirasi))

    gercek_tekil = [
        int(((df_real["sinif"] == s) & (~df_real["siniflar_arasi_cakisma"])).sum())
        for s in sinif_sirasi
    ]
    gercek_cakisan = [
        int(((df_real["sinif"] == s) & (df_real["siniflar_arasi_cakisma"])).sum())
        for s in sinif_sirasi
    ]
    annot_say = [int(((df["sinif"] == s) & (df["dosya_turu"] == "anotasyon_hc18")).sum()) for s in sinif_sirasi]
    maske_say = [int(((df["sinif"] == s) & (df["dosya_turu"] == "maske_ikili")).sum()) for s in sinif_sirasi]

    w_bar = 0.52
    b_gt = ax1.bar(x, gercek_tekil, w_bar, label="Gerçek US (Çakışmasız)", color="#1b7837")
    b_gc = ax1.bar(x, gercek_cakisan, w_bar, bottom=gercek_tekil, label="Gerçek US (Benign-Normal Çakışan)", color="#d95f02")
    bot2 = np.array(gercek_tekil) + np.array(gercek_cakisan)
    b_an = ax1.bar(x, annot_say, w_bar, bottom=bot2, label="HC18 Anotasyon (*_Annotation)", color="#542788")
    bot3 = bot2 + np.array(annot_say)
    b_mk = ax1.bar(x, maske_say, w_bar, bottom=bot3, label="İkili Maske (*mask*)", color="#7f8c8d")

    toplamlar = bot3 + np.array(maske_say)
    for idx in range(len(sinif_sirasi)):
        ax1.text(x[idx], toplamlar[idx] + 35, f"Toplam: {toplamlar[idx]}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        # Görünür büyüklükteki dilimlerin içine adet yaz
        dilimler = [
            (0, gercek_tekil[idx], "#ffffff"),
            (gercek_tekil[idx], gercek_cakisan[idx], "#ffffff"),
            (bot2[idx], annot_say[idx], "#ffffff"),
            (bot3[idx], maske_say[idx], "#ffffff"),
        ]
        for alt_y, h_val, col in dilimler:
            if h_val >= 140:
                ax1.text(x[idx], alt_y + h_val / 2, str(h_val), ha="center", va="center", fontsize=8.5, fontweight="bold", color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{s.capitalize()}" for s in sinif_sirasi], fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Dosya Sayısı", fontsize=10)
    ax1.set_title("Sınıf Bazlı Ham Dosya Bileşimi (Datasets/)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_ylim(0, max(toplamlar) * 1.18)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.2, frameon=True)

    # Üst Sağ: Kalite ve Bütünlük Bulguları (Yatay Çubuk)
    ax2 = fig1.add_subplot(gs[0, 7:12])
    bulgu_etiketleri = [
        "Karışan Maske /\nAnotasyon",
        "Çakışan Gerçek US\n(335x2 Dosya)",
        "Sınıf İçi Kopya\n(Anotasyon)",
        "Görüntü Dışı\n(Thumbs.db)",
        "Bozuk / Karanlık\nGerçek US",
    ]
    bulgu_degerleri = [
        len(df_mask_annot),
        int(df_real["siniflar_arasi_cakisma"].sum()),
        int(df["sinif_ici_kopya"].sum()),
        len(non_image_files),
        int(df_real["bos_karanlik_mi"].sum()) + len(corrupted_files),
    ]
    renkler = ["#7f8c8d", "#c0392b", "#e67e22", "#34495e", "#27ae60"]
    y_pos = np.arange(len(bulgu_etiketleri))
    bars_h = ax2.barh(y_pos, bulgu_degerleri, color=renkler, height=0.55)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(bulgu_etiketleri, fontsize=9.5, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Tespit Edilen Dosya Sayısı", fontsize=10)
    ax2.set_title("1. Hafta Veri Kalitesi ve Bütünlük Denetimi", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xlim(0, max(bulgu_degerleri) * 1.18)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    for bar in bars_h:
        val = int(bar.get_width())
        ax2.text(val + 18, bar.get_y() + bar.get_height() / 2, str(val), va="center", ha="left", fontsize=9.5, fontweight="bold")

    # Alt Kısım: Üç Temsili Görsel (Gerçek Malignant, Çakışan Benign/Normal, Karışan Maske)
    ornekler = []
    mal_row = df_real[df_real["sinif"] == "malignant"].iloc[0]
    ornekler.append(
        (
            mal_row,
            f"Gerçek US: Malignant\n{mal_row['dosya_adi']} ({mal_row['cozunurluk']} | C={mal_row['orijinal_kanal_sayisi']} | Parlaklık: {mal_row['ortalama_parlaklik']})",
        )
    )
    cak_row = df_real[(df_real["sinif"] == "benign") & (df_real["siniflar_arasi_cakisma"])].iloc[0]
    ornekler.append(
        (
            cak_row,
            f"Benign & Normal (%100 Çakışan Gerçek US)\n{cak_row['dosya_adi']} ({cak_row['cozunurluk']} | MD5: {cak_row['md5_hash'][:8]}...)",
        )
    )
    mask_candidates = df[(df["sinif"] == "benign") & (df["dosya_turu"] == "maske_ikili") & (~df["bos_karanlik_mi"])]
    mask_row = mask_candidates.iloc[0] if not mask_candidates.empty else df_mask_annot.iloc[0]
    ornekler.append(
        (
            mask_row,
            f"Hatalı Karışan İkili Maske Örneği\n{mask_row['sinif']}/{mask_row['dosya_adi']} ({mask_row['cozunurluk']} | Parlaklık: {mask_row['ortalama_parlaklik']})",
        )
    )

    for idx, (row, baslik) in enumerate(ornekler):
        ax_img = fig1.add_subplot(gs[1, idx * 4 : (idx + 1) * 4])
        img = read_image_safe(row["dosya_yolu"])
        ax_img.imshow(to_display_rgb(img))
        ax_img.set_title(baslik, fontsize=9.5, fontweight="bold", pad=8)
        ax_img.axis("off")

    fig1.suptitle("Fetal Ultrason Veri Seti - 1. Hafta Kalite, Kopya ve Çakışma Raporu", fontsize=13.5, fontweight="bold", y=0.98)
    fig1_out = OUTPUT_DIR / "hafta1_kalite_raporu.png"
    fig1.savefig(fig1_out, dpi=300, bbox_inches="tight")
    print(f"[+] 1. Hafta kalite ve örnek görseli kaydedildi: {fig1_out}")

    # 8. Grafik 2: Gerçek US Heterojenlik Raporu (Çözünürlük + Parlaklık)
    fig2, (ax_res, ax_int) = plt.subplots(1, 2, figsize=(15, 5.8), dpi=300)

    top_res = df_real["cozunurluk"].value_counts().head(10)
    y_res = np.arange(len(top_res))
    ax_res.barh(y_res, top_res.values, color="#2980b9", height=0.6)
    ax_res.set_yticks(y_res)
    ax_res.set_yticklabels(top_res.index, fontsize=9.5)
    ax_res.invert_yaxis()
    ax_res.set_xlabel("Gerçek US Görüntü Sayısı", fontsize=10)
    ax_res.set_title(
        f"Çözünürlük Heterojenliği (İlk 10 / Toplam {df_real['cozunurluk'].nunique()} Farklı Boyut)",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax_res.set_xlim(0, max(top_res.values) * 1.18)
    ax_res.grid(axis="x", linestyle="--", alpha=0.35)
    for idx_r, val in enumerate(top_res.values):
        ax_res.text(val + 20, idx_r, str(val), va="center", ha="left", fontsize=9, fontweight="bold")
    ax_res.text(
        0.97,
        0.12,
        f"Genişlik: {df_real['genislik_px'].min()}–{df_real['genislik_px'].max()} px\n"
        f"Yükseklik: {df_real['yukseklik_px'].min()}–{df_real['yukseklik_px'].max()} px\n"
        f"800x540 Dışı: {int((df_real['cozunurluk'] != '800x540').sum())} görüntü",
        transform=ax_res.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8f9fa", edgecolor="#bdc3c7"),
    )

    # Sağ Panel: Tekil Gerçek US Ortalama Parlaklık Dağılımı (Malignant vs Benign/Normal Havuzu)
    mal_bright = df_real[df_real["sinif"] == "malignant"]["ortalama_parlaklik"]
    bn_bright = df_real[df_real["sinif"] == "benign"]["ortalama_parlaklik"]  # benign ve normal MD5 olarak %100 aynı
    bins = np.linspace(0, 100, 26)
    ax_int.hist(mal_bright, bins=bins, alpha=0.65, label=f"Malignant (n={len(mal_bright)}, ort={mal_bright.mean():.1f})", color="#8e44ad", edgecolor="white")
    ax_int.hist(bn_bright, bins=bins, alpha=0.65, label=f"Benign / Normal Tekil Havuz (n={len(bn_bright)}, ort={bn_bright.mean():.1f})", color="#e67e22", edgecolor="white")
    genel_ort = df_real["ortalama_parlaklik"].mean()
    ax_int.axvline(genel_ort, color="#c0392b", linestyle="--", linewidth=1.8, label=f"Genel Ortalama ({genel_ort:.1f})")
    ax_int.set_xlabel("Ortalama Piksel Parlaklığı (0–255)", fontsize=10)
    ax_int.set_ylabel("Görüntü Sayısı", fontsize=10)
    ax_int.set_title("Gerçek US Parlaklık (Kontrast) Heterojenliği", fontsize=11, fontweight="bold", pad=10)
    ax_int.grid(axis="y", linestyle="--", alpha=0.35)
    ax_int.legend(fontsize=8.5, frameon=True)

    fig2.suptitle("1. Hafta: Gerçek Fetal Ultrason Görüntülerinde Boyut ve Parlaklık Heterojenliği (n=1.669)", fontsize=12.5, fontweight="bold", y=1.01)
    fig2.tight_layout()
    fig2_out = OUTPUT_DIR / "hafta1_heterojenlik_raporu.png"
    fig2.savefig(fig2_out, dpi=300, bbox_inches="tight")
    print(f"[+] 1. Hafta heterojenlik grafiği kaydedildi: {fig2_out}")

    if args.show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
