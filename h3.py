import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

# Varsayılan olarak pencere açmadan arka planda PNG üret; --show verilirse ekranda göster
parser = argparse.ArgumentParser(description="3. Hafta (İP 2.1) - Fetal Ultrason Ön İşleme Hattı")
parser.add_argument("--show", action="store_true", help="Grafikleri ekranda etkileşimli olarak göster")
args, _ = parser.parse_known_args()
if not args.show:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

# Türkçe karakter desteği için font ayarı
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Tahoma"]
plt.rcParams["axes.unicode_minus"] = False

# 1. Dizin Yolları ve Ön İşleme Sabitleri
BASE_DIR = Path(__file__).resolve().parent
CLEAN_LABELS_CSV = BASE_DIR / "outputs" / "hafta2" / "hafta2_nihai_etiket_tablosu.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "hafta3"
PROCESSED_DIR = OUTPUT_DIR / "on_islenmis_goruntuler"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SIZE = 224
BILATERAL_D = 5
BILATERAL_SIGMA_COLOR = 30
BILATERAL_SIGMA_SPACE = 30
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)
UNSHARP_SIGMA = 1.0
UNSHARP_ALPHA = 1.35
UNSHARP_BETA = -0.35


def read_gray_safe(filepath: Path | str):
    """Türkçe karakter veya boşluk içeren Windows yollarında güvenli gri tonlamalı görüntü okuma."""
    try:
        data = np.fromfile(str(filepath), dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    except Exception:
        return None


def save_png_safe(filepath: Path, img: np.ndarray) -> None:
    """Boşluk/Türkçe karakter içeren Windows yollarında güvenli PNG yazımı."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"PNG kodlanamadı: {filepath}")
    buf.tofile(str(filepath))


def resize_keep_aspect(gray_img: np.ndarray, target_size: int = TARGET_SIZE) -> np.ndarray:
    """En-boy oranını koruyarak uzun kenarı hedef boyuta (224 px) ölçekler."""
    h, w = gray_img.shape[:2]
    scale = target_size / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(gray_img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def letterbox_pad(img: np.ndarray, target_size: int = TARGET_SIZE) -> np.ndarray:
    """Aktif ultrason görüntüsünü simetrik siyah (0) dolgu ile tam 224x224 boyutuna tamamlar."""
    h, w = img.shape[:2]
    pad_top = (target_size - h) // 2
    pad_bottom = target_size - h - pad_top
    pad_left = (target_size - w) // 2
    pad_right = target_size - w - pad_left
    return cv2.copyMakeBorder(
        img,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=0,
    )


def preprocess_pipeline(gray_img: np.ndarray) -> dict[str, np.ndarray]:
    """
    4 aşamalı biyomedikal ultrason ön işleme hattı:
    1) En-boy korumalı ölçekleme (uzun kenar 224 px)
    2) Kenar korumalı Bilateral gürültü azaltma
    3) CLAHE yerel kontrast artırma
    4) Kontrollü Unsharp Masking kenar belirginleştirme + son adımda 224x224 simetrik siyah dolgu
    """
    scaled_active = resize_keep_aspect(gray_img, TARGET_SIZE)
    scaled_padded = letterbox_pad(scaled_active, TARGET_SIZE)

    denoised_active = cv2.bilateralFilter(
        scaled_active,
        d=BILATERAL_D,
        sigmaColor=BILATERAL_SIGMA_COLOR,
        sigmaSpace=BILATERAL_SIGMA_SPACE,
    )

    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    clahe_active = clahe.apply(denoised_active)

    blurred = cv2.GaussianBlur(clahe_active, (0, 0), sigmaX=UNSHARP_SIGMA)
    sharpened_active = cv2.addWeighted(clahe_active, UNSHARP_ALPHA, blurred, UNSHARP_BETA, 0)
    sharpened_active = np.clip(sharpened_active, 0, 255).astype(np.uint8)

    final_padded = letterbox_pad(sharpened_active, TARGET_SIZE)

    return {
        "ham": gray_img,
        "olcekli_aktif": scaled_active,
        "olcekli_dolgulu": scaled_padded,
        "gurultu_azaltilmis": letterbox_pad(denoised_active, TARGET_SIZE),
        "clahe": letterbox_pad(clahe_active, TARGET_SIZE),
        "nihai_aktif": sharpened_active,
        "nihai": final_padded,
    }


def compute_quality_metrics(active_img: np.ndarray) -> dict[str, float]:
    """Aktif (dolgusuz) görüntü bölgesi üzerinde parlaklık, kontrast, kenar gradyanı ve entropi hesaplar."""
    mean_val = float(np.mean(active_img))
    std_val = float(np.std(active_img))

    dx = cv2.Sobel(active_img, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(active_img, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = float(np.mean(np.hypot(dx, dy)))

    hist = np.bincount(active_img.ravel(), minlength=256).astype(np.float64)
    probs = hist / hist.sum()
    probs = probs[probs > 0]
    entropy = float(-np.sum(probs * np.log2(probs)))

    return {
        "parlaklik": mean_val,
        "kontrast": std_val,
        "gradyan": grad_mag,
        "entropi": entropy,
    }


def main():
    if not CLEAN_LABELS_CSV.exists():
        print(f"[!] HATA: 2. Hafta nihai etiket tablosu bulunamadı: {CLEAN_LABELS_CSV}")
        raise SystemExit(1)

    print("=" * 74)
    print(" 3. HAFTA (İP 2.1) - ÖN İŞLEME: ÖLÇEKLEME, GÜRÜLTÜ AZALTMA, CLAHE, KENAR")
    print("=" * 74)

    df_clean = pd.read_csv(CLEAN_LABELS_CSV)
    for cls in ("malignant", "normal_benign"):
        (PROCESSED_DIR / cls).mkdir(parents=True, exist_ok=True)

    processed_records = []
    for _, row in df_clean.iterrows():
        src_path = Path(row["dosya_yolu"])
        gray = read_gray_safe(src_path)
        if gray is None:
            raise RuntimeError(f"Görüntü okunamadı: {src_path}")

        stages = preprocess_pipeline(gray)
        final_img = stages["nihai"]

        out_path = PROCESSED_DIR / row["sinif"] / f"{row['temiz_id']}.png"
        save_png_safe(out_path, final_img)

        m_raw = compute_quality_metrics(stages["olcekli_aktif"])
        m_proc = compute_quality_metrics(stages["nihai_aktif"])

        rel_out = out_path.resolve().relative_to(BASE_DIR.resolve()).as_posix()
        processed_records.append(
            {
                "temiz_id": row["temiz_id"],
                "dosya_adi": row["dosya_adi"],
                "sinif": row["sinif"],
                "sinif_kodu": int(row["sinif_kodu"]),
                "ikili_etiket": row["ikili_etiket"],
                "md5_hash": row["md5_hash"],
                "ham_dosya_yolu": str(src_path),
                "on_islenmis_yol": str(out_path),
                "on_islenmis_goreli_yol": rel_out,
                "hedef_cozunurluk": f"{TARGET_SIZE}x{TARGET_SIZE}",
                "ham_parlaklik_ort": round(m_raw["parlaklik"], 2),
                "islenmis_parlaklik_ort": round(m_proc["parlaklik"], 2),
                "ham_kontrast_std": round(m_raw["kontrast"], 2),
                "islenmis_kontrast_std": round(m_proc["kontrast"], 2),
                "ham_kenar_gradyan": round(m_raw["gradyan"], 2),
                "islenmis_kenar_gradyan": round(m_proc["gradyan"], 2),
                "ham_entropi": round(m_raw["entropi"], 3),
                "islenmis_entropi": round(m_proc["entropi"], 3),
            }
        )

    df_proc = pd.DataFrame(processed_records)

    # Disk üzerinden %100 bütünlük ve boyut doğrulaması
    for out_p in df_proc["on_islenmis_yol"]:
        check_img = read_gray_safe(out_p)
        assert check_img is not None, f"Kaydedilen görüntü diskten okunamadı: {out_p}"
        assert check_img.shape == (TARGET_SIZE, TARGET_SIZE), f"Beklenmeyen boyut: {check_img.shape} -> {out_p}"
        assert check_img.dtype == np.uint8, f"Beklenmeyen veri tipi: {check_img.dtype} -> {out_p}"
        assert float(check_img.mean()) > 0.0, f"Boş görüntü tespit edildi: {out_p}"

    assert len(df_proc) == 1334, f"Beklenen 1334 görüntü, işlenen: {len(df_proc)}"
    assert int((df_proc["sinif"] == "malignant").sum()) == 999, "malignant sayısı 999 olmalı!"
    assert int((df_proc["sinif"] == "normal_benign").sum()) == 335, "normal_benign sayısı 335 olmalı!"

    csv_out = OUTPUT_DIR / "hafta3_on_isleme_tablosu.csv"
    df_proc.to_csv(csv_out, index=False, encoding="utf-8-sig")

    # Özet İstatistikler
    def pct_change(before: pd.Series, after: pd.Series) -> float:
        b_mean = float(before.mean())
        a_mean = float(after.mean())
        return ((a_mean - b_mean) / b_mean) * 100.0 if b_mean > 0 else 0.0

    print(f"[*] İşlenen ve diskten doğrulanan görüntü : {len(df_proc)} / 1334 (224x224 uint8)")
    print(f"    - malignant                          : {int((df_proc['sinif'] == 'malignant').sum())}")
    print(f"    - normal_benign                      : {int((df_proc['sinif'] == 'normal_benign').sum())}")
    print("\n--- Aktif Bölge Nicel Kalite Metrikleri (Ham vs. Ön İşlenmiş Ortalama) ---")
    print(
        f"  - Ortalama Parlaklık   : {df_proc['ham_parlaklik_ort'].mean():.2f} -> "
        f"{df_proc['islenmis_parlaklik_ort'].mean():.2f} "
        f"({pct_change(df_proc['ham_parlaklik_ort'], df_proc['islenmis_parlaklik_ort']):+.1f}%)"
    )
    print(
        f"  - Kontrast (RMS Std)   : {df_proc['ham_kontrast_std'].mean():.2f} -> "
        f"{df_proc['islenmis_kontrast_std'].mean():.2f} "
        f"({pct_change(df_proc['ham_kontrast_std'], df_proc['islenmis_kontrast_std']):+.1f}%)"
    )
    print(
        f"  - Kenar Gradyanı       : {df_proc['ham_kenar_gradyan'].mean():.2f} -> "
        f"{df_proc['islenmis_kenar_gradyan'].mean():.2f} "
        f"({pct_change(df_proc['ham_kenar_gradyan'], df_proc['islenmis_kenar_gradyan']):+.1f}%)"
    )
    print(
        f"  - Shannon Entropisi    : {df_proc['ham_entropi'].mean():.3f} -> "
        f"{df_proc['islenmis_entropi'].mean():.3f} bit "
        f"({pct_change(df_proc['ham_entropi'], df_proc['islenmis_entropi']):+.1f}%)"
    )
    print(f"[+] Ön işleme tablosu kaydedildi         : {csv_out}")

    # 2. Grafik 1: 4 Aşamalı Ön İşleme Görsel Akışı (2x5)
    mal_sample = df_proc[df_proc["temiz_id"] == "US_CLN_0001"].iloc[0]
    nb_candidates = df_proc[
        (df_proc["sinif"] == "normal_benign")
        & (df_proc["ham_parlaklik_ort"] >= 18.0)
        & (df_proc["ham_parlaklik_ort"] <= 30.0)
    ]
    nb_sample = nb_candidates.iloc[0] if not nb_candidates.empty else df_proc[df_proc["sinif"] == "normal_benign"].iloc[0]

    fig1, axes = plt.subplots(2, 5, figsize=(18, 7.6), dpi=300)
    sutun_basliklari = [
        "1. Ham Görüntü\n(Orijinal Boyut)",
        "2. Standart Ölçekleme\n(224x224 Letterbox)",
        "3. Gürültü Azaltma\n(Bilateral Filtre)",
        "4. Kontrast Artırma\n(CLAHE)",
        "5. Kenar Belirginleştirme\n(Unsharp - Nihai)",
    ]
    asama_anahtarlari = ["ham", "olcekli_dolgulu", "gurultu_azaltilmis", "clahe", "nihai"]

    for r_idx, sample in enumerate([mal_sample, nb_sample]):
        gray_raw = read_gray_safe(sample["ham_dosya_yolu"])
        sample_stages = preprocess_pipeline(gray_raw)
        h_orig, w_orig = gray_raw.shape[:2]

        for c_idx, key in enumerate(asama_anahtarlari):
            ax = axes[r_idx, c_idx]
            ax.imshow(sample_stages[key], cmap="gray", vmin=0, vmax=255)
            if r_idx == 0:
                ax.set_title(sutun_basliklari[c_idx], fontsize=10.5, fontweight="bold", pad=10)
            if c_idx == 0:
                sinif_label = "Malignant\n(Anomali_Var)" if sample["sinif"] == "malignant" else "Normal / Benign\n(Düşük Kontrast)"
                ax.set_ylabel(
                    f"{sinif_label}\n{sample['temiz_id']} ({w_orig}x{h_orig})",
                    fontsize=9.5,
                    fontweight="bold",
                    labelpad=8,
                )
            ax.set_xticks([])
            ax.set_yticks([])

    fig1.suptitle(
        "3. Hafta (İP 2.1): Fetal Ultrason 4 Aşamalı Görüntü Ön İşleme Akışı",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig1.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.05, hspace=0.20, wspace=0.08)
    fig1_out = OUTPUT_DIR / "hafta3_on_isleme_adimlari.png"
    fig1.savefig(fig1_out, dpi=300, bbox_inches="tight")
    print(f"[+] Ön işleme adımları görseli kaydedildi : {fig1_out}")

    # 3. Grafik 2: Nicel Kalite Metrikleri Karşılaştırması (1x3)
    fig2, (ax_b, ax_c, ax_m) = plt.subplots(1, 3, figsize=(17.5, 5.5), dpi=300)

    # Panel 1: Parlaklık Dağılımı
    bins_b = np.linspace(0, 140, 29)
    ax_b.hist(df_proc["ham_parlaklik_ort"], bins=bins_b, alpha=0.60, color="#7f8c8d", edgecolor="white", label=f"Ham (Ort: {df_proc['ham_parlaklik_ort'].mean():.1f})")
    ax_b.hist(df_proc["islenmis_parlaklik_ort"], bins=bins_b, alpha=0.65, color="#2980b9", edgecolor="white", label=f"Ön İşlenmiş (Ort: {df_proc['islenmis_parlaklik_ort'].mean():.1f})")
    ax_b.axvline(df_proc["ham_parlaklik_ort"].mean(), color="#34495e", linestyle="--", linewidth=1.6)
    ax_b.axvline(df_proc["islenmis_parlaklik_ort"].mean(), color="#1b4f72", linestyle="--", linewidth=1.6)
    ax_b.set_xlabel("Ortalama Piksel Parlaklığı (Aktif Bölge)", fontsize=9.5)
    ax_b.set_ylabel("Görüntü Sayısı", fontsize=9.5)
    ax_b.set_title("Parlaklık Dağılımı (Ham vs. Ön İşlenmiş)", fontsize=11, fontweight="bold", pad=10)
    ax_b.grid(axis="y", linestyle="--", alpha=0.35)
    ax_b.legend(fontsize=8.8)

    # Panel 2: Kontrast (RMS Std) Dağılımı
    bins_c = np.linspace(15, 90, 26)
    ax_c.hist(df_proc["ham_kontrast_std"], bins=bins_c, alpha=0.60, color="#95a5a6", edgecolor="white", label=f"Ham (Ort: {df_proc['ham_kontrast_std'].mean():.1f})")
    ax_c.hist(df_proc["islenmis_kontrast_std"], bins=bins_c, alpha=0.65, color="#16a085", edgecolor="white", label=f"Ön İşlenmiş (Ort: {df_proc['islenmis_kontrast_std'].mean():.1f})")
    ax_c.axvline(df_proc["ham_kontrast_std"].mean(), color="#34495e", linestyle="--", linewidth=1.6)
    ax_c.axvline(df_proc["islenmis_kontrast_std"].mean(), color="#0e6251", linestyle="--", linewidth=1.6)
    ax_c.set_xlabel("RMS Kontrast / Standart Sapma (Aktif Bölge)", fontsize=9.5)
    ax_c.set_ylabel("Görüntü Sayısı", fontsize=9.5)
    ax_c.set_title("Kontrast Dağılımı (Ham vs. Ön İşlenmiş)", fontsize=11, fontweight="bold", pad=10)
    ax_c.grid(axis="y", linestyle="--", alpha=0.35)
    ax_c.legend(fontsize=8.8)

    # Panel 3: Ortalama Kalite Metrikleri Çubuk Grafiği + Entropi Kutusu
    metrik_adlari = ["Ortalama\nParlaklık", "Kontrast\n(RMS Std)", "Kenar Gradyanı\n(Sobel)"]
    ham_ortlar = [
        float(df_proc["ham_parlaklik_ort"].mean()),
        float(df_proc["ham_kontrast_std"].mean()),
        float(df_proc["ham_kenar_gradyan"].mean()),
    ]
    isl_ortlar = [
        float(df_proc["islenmis_parlaklik_ort"].mean()),
        float(df_proc["islenmis_kontrast_std"].mean()),
        float(df_proc["islenmis_kenar_gradyan"].mean()),
    ]
    x_m = np.arange(len(metrik_adlari))
    w_m = 0.35
    b_ham = ax_m.bar(x_m - w_m / 2, ham_ortlar, w_m, label="Ham (Ölçekli)", color="#7f8c8d")
    b_isl = ax_m.bar(x_m + w_m / 2, isl_ortlar, w_m, label="Ön İşlenmiş", color="#8e44ad")

    for idx_m in range(len(metrik_adlari)):
        h_v = ham_ortlar[idx_m]
        i_v = isl_ortlar[idx_m]
        fark_yuzde = ((i_v - h_v) / h_v) * 100.0
        ax_m.text(x_m[idx_m] - w_m / 2, h_v + 1.5, f"{h_v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax_m.text(
            x_m[idx_m] + w_m / 2,
            i_v + 1.5,
            f"{i_v:.1f}\n({fark_yuzde:+.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#4a235a",
        )

    ax_m.set_xticks(x_m)
    ax_m.set_xticklabels(metrik_adlari, fontsize=9.2, fontweight="bold")
    ax_m.set_ylabel("Ortalama Metrik Değeri", fontsize=9.5)
    ax_m.set_title("Nicel Kalite İyileşmesi (n=1.334)", fontsize=11, fontweight="bold", pad=10)
    ax_m.set_ylim(0, max(isl_ortlar) * 1.45)
    ax_m.grid(axis="y", linestyle="--", alpha=0.35)
    ax_m.legend(loc="upper left", fontsize=8.5)

    ent_ham = float(df_proc["ham_entropi"].mean())
    ent_isl = float(df_proc["islenmis_entropi"].mean())
    ent_pct = ((ent_isl - ent_ham) / ent_ham) * 100.0
    ax_m.text(
        0.97,
        0.95,
        f"Shannon Entropisi:\nHam: {ent_ham:.2f} bit\nİşlenmiş: {ent_isl:.2f} bit ({ent_pct:+.1f}%)",
        transform=ax_m.transAxes,
        ha="right",
        va="top",
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#bdc3c7"),
    )

    fig2.suptitle(
        "3. Hafta (İP 2.1): Ön İşleme Öncesi ve Sonrası Nicel Kalite Metrikleri (n=1.334)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig2.subplots_adjust(wspace=0.28)
    fig2_out = OUTPUT_DIR / "hafta3_kalite_metrikleri.png"
    fig2.savefig(fig2_out, dpi=300, bbox_inches="tight")
    print(f"[+] Kalite metrikleri grafiği kaydedildi : {fig2_out}")
    print("=" * 74)

    if args.show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
