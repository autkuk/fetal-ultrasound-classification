import argparse
import os
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

# Varsayılan olarak pencere açmadan arka planda PNG üret; --show verilirse ekranda göster
parser = argparse.ArgumentParser(description="2. Hafta (İP 1.2) - Veri Temizleme ve Nihai Etiket Tablosu")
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
INVENTORY_CSV = BASE_DIR / "outputs" / "hafta1" / "hafta1_veri_envanteri.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "hafta2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_CLASSES = ("malignant", "benign", "normal")
VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def read_gray_safe(filepath: str):
    """Türkçe karakter veya boşluk içeren Windows yollarında güvenli gri tonlamalı görüntü okuma."""
    try:
        data = np.fromfile(filepath, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    except Exception:
        return None


def compute_dhash_256(gray_img: np.ndarray) -> tuple[np.ndarray, str]:
    """16x16 (256-bit) yatay fark algısal özeti (dHash) hesaplar."""
    resized = cv2.resize(gray_img, (17, 16), interpolation=cv2.INTER_AREA)
    diff_bits = (resized[:, 1:] > resized[:, :-1]).astype(np.uint8).flatten()
    packed = np.packbits(diff_bits)
    return packed, packed.tobytes().hex()


def collect_non_image_files(datasets_dir: Path) -> list[dict]:
    """Tam dosya muhasebesi için ham klasördeki görüntü dışı dosyaları (ör. Thumbs.db) salt okunur tarar."""
    records = []
    for root, _, files in os.walk(datasets_dir):
        if "overlayedimages" in root.lower():
            continue
        sinif = os.path.basename(root).strip().lower()
        if sinif not in TARGET_CLASSES:
            continue
        for fname in sorted(files):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in VALID_EXTS:
                fpath = os.path.join(root, fname)
                records.append(
                    {
                        "goruntu_id": "YOK",
                        "dosya_adi": fname,
                        "dosya_yolu": fpath,
                        "ham_sinif": sinif,
                        "dosya_turu": "goruntu_disi",
                        "md5_hash": "",
                        "dislanma_nedeni": "goruntu_disi_sistem_dosyasi",
                        "aciklama": "Geçerli görüntü uzantısı olmayan sistem/meta dosyası",
                    }
                )
    return records


def run_near_duplicate_check(df_clean: pd.DataFrame) -> dict:
    """Tüm temiz görüntüler üzerinde 256-bit dHash Hamming mesafesi ve korelasyon doğrulaması yapar."""
    packed_list = []
    hex_list = []
    for fpath in df_clean["dosya_yolu"]:
        gray = read_gray_safe(fpath)
        if gray is None:
            raise RuntimeError(f"Temiz görüntü okunamadı: {fpath}")
        packed, hex_val = compute_dhash_256(gray)
        packed_list.append(packed)
        hex_list.append(hex_val)

    df_clean["dhash_hex"] = hex_list
    packed_mat = np.vstack(packed_list)  # (N, 32) uint8

    # Tüm üst üçgen çiftler arasında XOR + popcount ile 256-bit Hamming mesafesi
    n = len(packed_mat)
    exact_dhash_same_cls = 0
    exact_dhash_cross_cls = 0
    near_pairs = []

    classes = df_clean["sinif"].to_numpy()
    paths = df_clean["dosya_yolu"].to_numpy()
    ids = df_clean["temiz_id"].to_numpy()

    for i in range(n - 1):
        xor_res = np.bitwise_xor(packed_mat[i + 1 :], packed_mat[i])
        dists = POPCOUNT_LUT[xor_res].sum(axis=1)
        hit_offsets = np.where(dists <= 4)[0]
        for off in hit_offsets:
            j = i + 1 + int(off)
            d = int(dists[off])
            same_cls = classes[i] == classes[j]
            if d == 0:
                if same_cls:
                    exact_dhash_same_cls += 1
                else:
                    exact_dhash_cross_cls += 1
            near_pairs.append((i, j, d, same_cls))

    # Hamming <= 4 çıkan aday çiftlerde piksel bazlı Pearson korelasyonu (r >= 0.995) kontrolü
    high_corr_same_cls = 0
    high_corr_cross_cls = 0
    for i, j, d, same_cls in near_pairs:
        g1 = read_gray_safe(paths[i])
        g2 = read_gray_safe(paths[j])
        if g1.shape != g2.shape:
            g2 = cv2.resize(g2, (g1.shape[1], g1.shape[0]), interpolation=cv2.INTER_AREA)
        v1 = g1.astype(np.float32).ravel()
        v2 = g2.astype(np.float32).ravel()
        std1, std2 = v1.std(), v2.std()
        corr = float(np.corrcoef(v1, v2)[0, 1]) if (std1 > 0 and std2 > 0) else 0.0
        if corr >= 0.995:
            if same_cls:
                high_corr_same_cls += 1
            else:
                high_corr_cross_cls += 1
            print(
                f"    [!] Yüksek piksel benzerliği (dHash={d}, r={corr:.4f}): "
                f"{ids[i]} ({classes[i]}) <-> {ids[j]} ({classes[j]})"
            )

    return {
        "hamming_0_ayni_sinif": exact_dhash_same_cls,
        "hamming_0_farkli_sinif": exact_dhash_cross_cls,
        "hamming_le4_toplam": len(near_pairs),
        "pearson_ge_0995_ayni_sinif": high_corr_same_cls,
        "pearson_ge_0995_farkli_sinif": high_corr_cross_cls,
    }


def main():
    if not INVENTORY_CSV.exists():
        print(f"[!] HATA: 1. Hafta envanteri bulunamadı: {INVENTORY_CSV}")
        raise SystemExit(1)

    print("=" * 72)
    print(" 2. HAFTA (İP 1.2) - VERİ TEMİZLEME VE NİHAİ ETİKET TABLOSU")
    print("=" * 72)

    df_inv = pd.read_csv(INVENTORY_CSV)
    non_img_records = collect_non_image_files(DATASETS_DIR)

    excluded_records = list(non_img_records)
    clean_candidates = []

    # Adım adım salt okunur filtreleme: hiçbir ham dosya değiştirilmez/silinmez
    benign_real_hashes = set(
        df_inv[(df_inv["dosya_turu"] == "gercek_us") & (df_inv["sinif"] == "benign")]["md5_hash"]
    )
    seen_clean_md5_by_class = {"malignant": set(), "normal_benign": set()}

    for _, row in df_inv.iterrows():
        ftype = row["dosya_turu"]
        sinif_ham = row["sinif"]
        md5_val = row["md5_hash"]

        # 1. HC18 anotasyonları ve ikili maskeleri dışla
        if ftype == "anotasyon_hc18":
            excluded_records.append(
                {
                    "goruntu_id": row["goruntu_id"],
                    "dosya_adi": row["dosya_adi"],
                    "dosya_yolu": row["dosya_yolu"],
                    "ham_sinif": sinif_ham,
                    "dosya_turu": ftype,
                    "md5_hash": md5_val,
                    "dislanma_nedeni": "hc18_anotasyon_maskesi",
                    "aciklama": "Sınıflandırma dışı elips anotasyon görüntüsü",
                }
            )
            continue

        if ftype == "maske_ikili":
            excluded_records.append(
                {
                    "goruntu_id": row["goruntu_id"],
                    "dosya_adi": row["dosya_adi"],
                    "dosya_yolu": row["dosya_yolu"],
                    "ham_sinif": sinif_ham,
                    "dosya_turu": ftype,
                    "md5_hash": md5_val,
                    "dislanma_nedeni": "ikili_segmentasyon_maskesi",
                    "aciklama": "Sınıflandırma dışı ikili segmentasyon maskesi",
                }
            )
            continue

        # 2. Bozuk / boş / karanlık gerçek US dışla
        if bool(row["bos_karanlik_mi"]):
            excluded_records.append(
                {
                    "goruntu_id": row["goruntu_id"],
                    "dosya_adi": row["dosya_adi"],
                    "dosya_yolu": row["dosya_yolu"],
                    "ham_sinif": sinif_ham,
                    "dosya_turu": ftype,
                    "md5_hash": md5_val,
                    "dislanma_nedeni": "bozuk_veya_karanlik_goruntu",
                    "aciklama": "Ortalama parlaklığı eşik değerin (<10) altında",
                }
            )
            continue

        # 3. %100 çakışan benign-normal havuzunu tekilleştir (normal klasöründeki birebir kopyaları dışla)
        if sinif_ham == "normal" and md5_val in benign_real_hashes:
            excluded_records.append(
                {
                    "goruntu_id": row["goruntu_id"],
                    "dosya_adi": row["dosya_adi"],
                    "dosya_yolu": row["dosya_yolu"],
                    "ham_sinif": sinif_ham,
                    "dosya_turu": ftype,
                    "md5_hash": md5_val,
                    "dislanma_nedeni": "benign_normal_birebir_cakisma_tekillestirme",
                    "aciklama": "benign klasöründeki görüntü ile %100 MD5 eşleşmesi (kanonik olarak benign tutuldu)",
                }
            )
            continue

        # Nihai 2 sınıflı etiket eşlemesi
        if sinif_ham == "malignant":
            yeni_sinif = "malignant"
            sinif_kodu = 1
            ikili_etiket = "Anomali_Var"
            ham_kaynak = "malignant"
        else:
            yeni_sinif = "normal_benign"
            sinif_kodu = 0
            ikili_etiket = "Normal_Benign"
            ham_kaynak = "benign+normal (100% ortak)"

        # 4. Sınıf içi mükerrer MD5 koruması
        if md5_val in seen_clean_md5_by_class[yeni_sinif]:
            excluded_records.append(
                {
                    "goruntu_id": row["goruntu_id"],
                    "dosya_adi": row["dosya_adi"],
                    "dosya_yolu": row["dosya_yolu"],
                    "ham_sinif": sinif_ham,
                    "dosya_turu": ftype,
                    "md5_hash": md5_val,
                    "dislanma_nedeni": "sinif_ici_mukerrer_md5",
                    "aciklama": "Aynı sınıf içinde mükerrer MD5 özeti",
                }
            )
            continue

        seen_clean_md5_by_class[yeni_sinif].add(md5_val)

        rel_path = Path(row["dosya_yolu"]).resolve().relative_to(BASE_DIR.resolve()).as_posix()
        clean_candidates.append(
            {
                "ham_goruntu_id": row["goruntu_id"],
                "dosya_adi": row["dosya_adi"],
                "dosya_yolu": row["dosya_yolu"],
                "goreli_yol": rel_path,
                "sinif": yeni_sinif,
                "sinif_kodu": sinif_kodu,
                "ikili_etiket": ikili_etiket,
                "ham_sinif_kaynagi": ham_kaynak,
                "genislik_px": int(row["genislik_px"]),
                "yukseklik_px": int(row["yukseklik_px"]),
                "cozunurluk": row["cozunurluk"],
                "orijinal_kanal_sayisi": int(row["orijinal_kanal_sayisi"]),
                "ortalama_parlaklik": float(row["ortalama_parlaklik"]),
                "parlaklik_std": float(row["parlaklik_std"]),
                "md5_hash": md5_val,
            }
        )

    df_clean = pd.DataFrame(clean_candidates)
    df_clean = df_clean.sort_values(by=["sinif", "dosya_adi"], ascending=[True, True]).reset_index(drop=True)
    df_clean.insert(0, "temiz_id", [f"US_CLN_{idx:04d}" for idx in range(1, len(df_clean) + 1)])

    df_excluded = pd.DataFrame(excluded_records)

    # 256-bit dHash yakın-kopya doğrulaması
    print("[*] 1.334 temiz görüntü üzerinde 256-bit dHash yakın-kopya doğrulaması yapılıyor...")
    dhash_stats = run_near_duplicate_check(df_clean)

    # Sıkı Bütünlük Doğrulamaları
    assert len(df_clean) == 1334, f"Beklenen 1334 temiz kayıt, bulunan: {len(df_clean)}"
    assert df_clean["md5_hash"].nunique() == len(df_clean), "Temiz tabloda mükerrer MD5 tespit edildi!"
    assert set(df_clean["sinif"].unique()) == {"malignant", "normal_benign"}, "Beklenmeyen sınıf kümesi!"
    assert int((df_clean["sinif"] == "malignant").sum()) == 999, "malignant sayısı 999 olmalı!"
    assert int((df_clean["sinif"] == "normal_benign").sum()) == 335, "normal_benign sayısı 335 olmalı!"
    assert len(df_clean) + len(df_excluded) == 2966, (
        f"Dosya muhasebesi tutmuyor: {len(df_clean)} + {len(df_excluded)} != 2966"
    )

    # CSV Çıktıları
    clean_csv_out = OUTPUT_DIR / "hafta2_nihai_etiket_tablosu.csv"
    excl_csv_out = OUTPUT_DIR / "hafta2_dislanan_kayitlar.csv"
    df_clean.to_csv(clean_csv_out, index=False, encoding="utf-8-sig")
    df_excluded.to_csv(excl_csv_out, index=False, encoding="utf-8-sig")

    # Terminal Raporu
    mal_n = int((df_clean["sinif"] == "malignant").sum())
    nb_n = int((df_clean["sinif"] == "normal_benign").sum())
    imbalance_ratio = mal_n / nb_n
    excl_counts = df_excluded["dislanma_nedeni"].value_counts()

    print("\n" + "-" * 72)
    print(" TEMİZLEME HUNİSİ VE NİHAİ ETİKET TABLOSU ÖZETİ")
    print("-" * 72)
    print(f"1. Ham Dosya Havuzu (Datasets/)          : {len(df_inv) + len(non_img_records)}")
    print(f"2. Sistem Dosyaları Hariç (PNG)          : {len(df_inv)}")
    print(f"3. Maske & Anotasyon Hariç (Gerçek US)   : {int((df_inv['dosya_turu'] == 'gercek_us').sum())}")
    print(f"4. Çakışma Tekilleştirme (Nihai Temiz)   : {len(df_clean)}")
    print(f"Toplam Dışlanan Kayıt (İzlenebilir)      : {len(df_excluded)}")
    print("\n--- Dışlama Nedenleri Dökümü ---")
    for neden, adet in excl_counts.items():
        print(f"  - {neden:<44}: {adet}")

    print("\n--- Nihai Etiket Tablosu Sınıf Dağılımı ---")
    print(f"  - malignant (sinif_kodu=1 | Anomali_Var)   : {mal_n} (%{100 * mal_n / len(df_clean):.1f})")
    print(f"  - normal_benign (sinif_kodu=0 | Normal_Benign): {nb_n} (%{100 * nb_n / len(df_clean):.1f})")
    print(f"  - Dengesizlik Oranı (4. Hafta için)        : {imbalance_ratio:.2f} : 1")

    print("\n--- Bütünlük ve Algısal Yakın-Kopya (256-bit dHash) Doğrulaması ---")
    print(f"  - Tekil MD5 doğrulaması                    : BAŞARILI ({df_clean['md5_hash'].nunique()} / {len(df_clean)})")
    print(f"  - dHash Hamming == 0 (Aynı / Farklı sınıf) : {dhash_stats['hamming_0_ayni_sinif']} / {dhash_stats['hamming_0_farkli_sinif']}")
    print(f"  - dHash Hamming <= 4 aday çift sayısı      : {dhash_stats['hamming_le4_toplam']}")
    print(
        f"  - Piksel Korelasyonu >= 0.995 (Aynı/Farklı): "
        f"{dhash_stats['pearson_ge_0995_ayni_sinif']} / {dhash_stats['pearson_ge_0995_farkli_sinif']}"
    )
    print(f"[+] Nihai etiket tablosu kaydedildi: {clean_csv_out}")
    print(f"[+] Dışlanan kayıtlar günlüğü kaydedildi: {excl_csv_out}")
    print("=" * 72)

    # Sunum Grafiği (GridSpec 2x12 ile çakışmasız yerleşim)
    fig = plt.figure(figsize=(16.5, 9.8), dpi=300)
    gs = GridSpec(2, 12, figure=fig, height_ratios=[1.1, 1.0], hspace=0.48, wspace=0.55)

    # Üst Sol: Aşamalı Veri Temizleme Hunisi
    ax1 = fig.add_subplot(gs[0, 0:6])
    huni_etiketleri = [
        "1. Ham Dosya\nHavuzu",
        "2. Sistem Dosyaları\nHariç (PNG)",
        "3. Maske & Anot.\nHariç (Gerçek US)",
        "4. Tekilleştirme\n(Nihai Temiz)",
    ]
    huni_degerleri = [
        len(df_inv) + len(non_img_records),
        len(df_inv),
        int((df_inv["dosya_turu"] == "gercek_us").sum()),
        len(df_clean),
    ]
    y_h = np.arange(len(huni_etiketleri))
    h_bars = ax1.barh(y_h, huni_degerleri, color=["#34495e", "#5d6d7e", "#2980b9", "#1b7837"], height=0.55)
    ax1.set_yticks(y_h)
    ax1.set_yticklabels(huni_etiketleri, fontsize=9.5, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlabel("Dosya / Görüntü Sayısı", fontsize=10)
    ax1.set_title("Aşamalı Veri Temizleme Hunisi (2.966 → 1.334)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xlim(0, max(huni_degerleri) * 1.18)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    for bar in h_bars:
        val = int(bar.get_width())
        ax1.text(val + 35, bar.get_y() + bar.get_height() / 2, str(val), va="center", ha="left", fontsize=9.5, fontweight="bold")

    # Üst Sağ: Nihai Etiket Tablosu Sınıf Dağılımı
    ax2 = fig.add_subplot(gs[0, 7:12])
    sinif_etiket = ["Malignant\n(Anomali_Var | Kod=1)", "Normal / Benign\n(Normal_Benign | Kod=0)"]
    sinif_sayilar = [mal_n, nb_n]
    x_s = np.arange(len(sinif_etiket))
    v_bars = ax2.bar(x_s, sinif_sayilar, color=["#8e44ad", "#16a085"], width=0.48)
    ax2.set_xticks(x_s)
    ax2.set_xticklabels(sinif_etiket, fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Tekil Gerçek US Sayısı", fontsize=10)
    ax2.set_title("Nihai Etiket Tablosu Sınıf Dağılımı (n=1.334)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_ylim(0, max(sinif_sayilar) * 1.24)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for bar in v_bars:
        val = int(bar.get_height())
        yuzde = 100.0 * val / len(df_clean)
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 22,
            f"{val} (%{yuzde:.1f})",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax2.text(
        0.97,
        0.93,
        f"Toplam: {len(df_clean)} tekil US\nDengesizlik: {imbalance_ratio:.2f} : 1",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#bdc3c7"),
    )

    # Alt Sol: Dışlanan Kayıtların Nedenlere Göre Dağılımı
    ax3 = fig.add_subplot(gs[1, 0:4])
    neden_map = [
        ("HC18 Anotasyon\nMaskesi", int(excl_counts.get("hc18_anotasyon_maskesi", 0)), "#542788"),
        ("Benign-Normal\nÇakışan Kopya", int(excl_counts.get("benign_normal_birebir_cakisma_tekillestirme", 0)), "#d95f02"),
        ("İkili Segment.\nMaskesi", int(excl_counts.get("ikili_segmentasyon_maskesi", 0)), "#7f8c8d"),
        ("Sistem Dosyası\n(Thumbs.db)", int(excl_counts.get("goruntu_disi_sistem_dosyasi", 0)), "#34495e"),
    ]
    y_n = np.arange(len(neden_map))
    n_bars = ax3.barh(y_n, [x[1] for x in neden_map], color=[x[2] for x in neden_map], height=0.55)
    ax3.set_yticks(y_n)
    ax3.set_yticklabels([x[0] for x in neden_map], fontsize=8.8, fontweight="bold")
    ax3.invert_yaxis()
    ax3.set_xlabel("Dışlanan Dosya Sayısı", fontsize=9.5)
    ax3.set_title(f"Dışlanan Kayıtların Dökümü (Toplam: {len(df_excluded)})", fontsize=11, fontweight="bold", pad=8)
    ax3.set_xlim(0, max(x[1] for x in neden_map) * 1.22)
    ax3.grid(axis="x", linestyle="--", alpha=0.35)
    for bar in n_bars:
        val = int(bar.get_width())
        ax3.text(val + 18, bar.get_y() + bar.get_height() / 2, str(val), va="center", ha="left", fontsize=9, fontweight="bold")

    # Alt Orta ve Alt Sağ: Nihai Temiz Sınıflardan Temsili Örnekler
    ornek_mal = df_clean[df_clean["sinif"] == "malignant"].iloc[0]
    ornek_nb = df_clean[df_clean["sinif"] == "normal_benign"].iloc[0]
    ornek_paneller = [
        (
            gs[1, 4:8],
            ornek_mal,
            f"Temiz Örnek: Malignant (Anomali_Var)\n{ornek_mal['temiz_id']} | {ornek_mal['dosya_adi']} ({ornek_mal['cozunurluk']} | Parlaklık: {ornek_mal['ortalama_parlaklik']})",
        ),
        (
            gs[1, 8:12],
            ornek_nb,
            f"Temiz Örnek: Normal / Benign (Normal_Benign)\n{ornek_nb['temiz_id']} | {ornek_nb['dosya_adi']} ({ornek_nb['cozunurluk']} | Parlaklık: {ornek_nb['ortalama_parlaklik']})",
        ),
    ]
    for slot, row_img, baslik in ornek_paneller:
        ax_im = fig.add_subplot(slot)
        gray = read_gray_safe(row_img["dosya_yolu"])
        ax_im.imshow(gray, cmap="gray")
        ax_im.set_title(baslik, fontsize=9.2, fontweight="bold", pad=8)
        ax_im.axis("off")

    fig.suptitle("Fetal Ultrason Veri Seti - 2. Hafta Veri Temizleme ve Nihai Etiket Tablosu Raporu", fontsize=13.5, fontweight="bold", y=0.98)
    fig_out = OUTPUT_DIR / "hafta2_temizlik_raporu.png"
    fig.savefig(fig_out, dpi=300, bbox_inches="tight")
    print(f"[+] 2. Hafta temizlik raporu görseli kaydedildi: {fig_out}")

    if args.show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
