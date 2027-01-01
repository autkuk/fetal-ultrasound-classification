import argparse
import hashlib
import shutil
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

# Varsayılan olarak pencere açmadan arka planda PNG üret; --show verilirse ekranda göster
parser = argparse.ArgumentParser(description="4. Hafta (İP 2.2) - %80/%20 Ayrım ve Eğitim Seti Veri Çoğaltma")
parser.add_argument("--show", action="store_true", help="Grafikleri ekranda etkileşimli olarak göster")
args, _ = parser.parse_known_args()
if not args.show:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

# Türkçe karakter desteği için font ayarı
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Tahoma"]
plt.rcParams["axes.unicode_minus"] = False

# 1. Dizin Yolları ve Sabitler
BASE_DIR = Path(__file__).resolve().parent
WEEK2_CSV = BASE_DIR / "outputs" / "hafta2" / "hafta2_nihai_etiket_tablosu.csv"
WEEK3_CSV = BASE_DIR / "outputs" / "hafta3" / "hafta3_on_isleme_tablosu.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "hafta4"
DATASET_DIR = OUTPUT_DIR / "veri_seti"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
TARGET_SIZE = 224
TEST_TARGETS = {"malignant": 200, "normal_benign": 67}
POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def read_gray_safe(filepath: Path | str):
    """Türkçe karakter veya boşluk içeren Windows yollarında güvenli gri tonlamalı okuma."""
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


def compute_md5(filepath: Path | str) -> str:
    """Dosya düzeyinde MD5 özeti hesaplar."""
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def assign_near_duplicate_groups(df: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, str, str, int, float]]]:
    """
    256-bit dHash (Hamming <= 4) ve ham görüntü Pearson korelasyonu (r >= 0.995) ile
    aynı sınıf içindeki yüksek benzerlikli ardışık kare çiftlerini ortak grup_id altında toplar.
    """
    df = df.copy()
    packed_mat = np.vstack([np.frombuffer(bytes.fromhex(h), dtype=np.uint8) for h in df["dhash_hex"]])
    n = len(df)
    classes = df["sinif"].to_numpy()
    raw_paths = df["ham_dosya_yolu"].to_numpy()
    ids = df["temiz_id"].to_numpy()

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    detected_pairs = []
    for i in range(n - 1):
        xor_res = np.bitwise_xor(packed_mat[i + 1 :], packed_mat[i])
        dists = POPCOUNT_LUT[xor_res].sum(axis=1)
        cand_offsets = np.where(dists <= 4)[0]
        for off in cand_offsets:
            j = i + 1 + int(off)
            if classes[i] != classes[j]:
                continue
            d = int(dists[off])
            g1 = read_gray_safe(raw_paths[i])
            g2 = read_gray_safe(raw_paths[j])
            if g1.shape != g2.shape:
                g2 = cv2.resize(g2, (g1.shape[1], g1.shape[0]), interpolation=cv2.INTER_AREA)
            v1 = g1.astype(np.float32).ravel()
            v2 = g2.astype(np.float32).ravel()
            corr = float(np.corrcoef(v1, v2)[0, 1]) if (v1.std() > 0 and v2.std() > 0) else 0.0
            if corr >= 0.995:
                union(i, j)
                detected_pairs.append((ids[i], ids[j], classes[i], d, corr))

    # Bağlı bileşenlere göre grup_id ata
    comp_members: dict[int, list[int]] = {}
    for idx in range(n):
        comp_members.setdefault(find(idx), []).append(idx)

    grup_ids = [""] * n
    pair_counter = 0
    for root_idx in sorted(comp_members.keys()):
        members = comp_members[root_idx]
        if len(members) > 1:
            pair_counter += 1
            gid = f"GRP_PAIR_{pair_counter:02d}"
            for m_idx in members:
                grup_ids[m_idx] = gid
        else:
            grup_ids[members[0]] = ids[members[0]]

    df["grup_id"] = grup_ids
    return df, detected_pairs


def group_stratified_split(df: pd.DataFrame, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Sınıf içi grup bütünlüğünü koruyarak tam %80/%20 (train/test) ayrımı yapar.
    Aynı grup_id'ye sahip yakın-kopya çiftler kesinlikle aynı bölünmede kalır.
    """
    rng = np.random.default_rng(seed)
    df = df.copy()
    split_map = {}

    for cls, target_test_n in TEST_TARGETS.items():
        sub = df[df["sinif"] == cls]
        groups = list(sub.groupby("grup_id", sort=True))
        order = rng.permutation(len(groups))

        selected_test_groups = set()
        current_test_n = 0
        for idx in order:
            gid, grp_df = groups[idx]
            grp_size = len(grp_df)
            if current_test_n + grp_size <= target_test_n:
                selected_test_groups.add(gid)
                current_test_n += grp_size
            if current_test_n == target_test_n:
                break

        if current_test_n != target_test_n:
            raise RuntimeError(f"{cls} için tam {target_test_n} test örneğine ulaşılamadı: {current_test_n}")

        for gid, grp_df in groups:
            bolum = "test" if gid in selected_test_groups else "train"
            for tid in grp_df["temiz_id"]:
                split_map[tid] = bolum

    df["bolum"] = df["temiz_id"].map(split_map)
    return df


def apply_ultrasound_augmentation(img: np.ndarray, rng: np.random.Generator, variant_idx: int) -> tuple[np.ndarray, str]:
    """
    Fetal ultrason fiziğine uygun kontrollü veri çoğaltma uygular:
    - Yalnızca yatay çevirme (dikey çevirme prob yönünü bozduğu için yasak)
    - Küçük açılı döndürme (±12°), hafif ölçekleme (0.93-1.07) ve öteleme (±%5)
    - Sadece aktif (sıfır olmayan) piksel maskesi üzerinde parlaklık/kontrast kazanç ayarı
    """
    out = img.copy()
    ops = []

    if variant_idx == 1:
        out = cv2.flip(out, 1)
        ops.append("YatayÇevir")
        angle = float(rng.uniform(-12.0, 12.0))
    else:
        sign = -1.0 if rng.random() < 0.5 else 1.0
        angle = sign * float(rng.uniform(4.0, 12.0))

    scale = float(rng.uniform(0.93, 1.07))
    tx = float(rng.uniform(-0.05, 0.05) * TARGET_SIZE)
    ty = float(rng.uniform(-0.05, 0.05) * TARGET_SIZE)

    center = (TARGET_SIZE / 2.0, TARGET_SIZE / 2.0)
    mat = cv2.getRotationMatrix2D(center, angle, scale)
    mat[0, 2] += tx
    mat[1, 2] += ty

    warped = cv2.warpAffine(
        out,
        mat,
        (TARGET_SIZE, TARGET_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    alpha = float(rng.uniform(0.90, 1.10))
    beta = float(rng.uniform(-10.0, 10.0))
    active_mask = warped > 0
    adjusted = warped.astype(np.float32)
    adjusted[active_mask] = np.clip(adjusted[active_mask] * alpha + beta, 1.0, 255.0)
    result = adjusted.astype(np.uint8)

    ops.append(f"Açı={angle:+.1f}°")
    ops.append(f"Ölçek={scale:.2f}")
    ops.append(f"Kaydır=({tx:+.0f},{ty:+.0f})")
    ops.append(f"Kazanç={alpha:.2f}/{beta:+.0f}")
    return result, ", ".join(ops)


def main():
    if not WEEK2_CSV.exists() or not WEEK3_CSV.exists():
        print("[!] HATA: 2. veya 3. hafta çıktı CSV dosyaları bulunamadı.")
        raise SystemExit(1)

    print("=" * 74)
    print(" 4. HAFTA (İP 2.2) - SIZINTISIZ %80/%20 AYRIM VE VERİ ÇOĞALTMA")
    print("=" * 74)

    df_w2 = pd.read_csv(WEEK2_CSV)[["temiz_id", "dhash_hex"]]
    df_w3 = pd.read_csv(WEEK3_CSV)
    df = df_w3.merge(df_w2, on="temiz_id", how="inner")
    assert len(df) == 1334, f"Birleşik tablo 1334 olmalı, bulunan: {len(df)}"

    # 1. Yakın-kopya çift tespiti ve grup_id ataması
    df, detected_pairs = assign_near_duplicate_groups(df)
    print(f"[*] Tespit edilen sınıf içi yakın-kopya çifti (r>=0.995): {len(detected_pairs)}")
    for id1, id2, cls, dist, corr in detected_pairs:
        print(f"    - {cls:<13}: {id1} <-> {id2} (dHash={dist}, r={corr:.4f})")

    # 2. Grup-duyarlı katmanlı %80/%20 ayrım
    df = group_stratified_split(df, seed=RANDOM_SEED)

    # Çıktı veri seti klasörünü sıfırdan hazırla (tekrar çalıştırmada kalıntı bırakmaz)
    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    for split in ("train", "test"):
        for cls in ("malignant", "normal_benign"):
            (DATASET_DIR / split / cls).mkdir(parents=True, exist_ok=True)

    train_records = []
    test_records = []
    split_summary_records = []

    # 3. Orijinal ön işlenmiş görüntüleri train ve test klasörlerine yerleştir
    for _, row in df.iterrows():
        src_proc = Path(row["on_islenmis_yol"])
        img = read_gray_safe(src_proc)
        if img is None:
            raise RuntimeError(f"Ön işlenmiş görüntü okunamadı: {src_proc}")

        bolum = row["bolum"]
        dst_path = DATASET_DIR / bolum / row["sinif"] / f"{row['temiz_id']}.png"
        save_png_safe(dst_path, img)

        rel_dst = dst_path.resolve().relative_to(BASE_DIR.resolve()).as_posix()
        proc_md5 = compute_md5(dst_path)

        base_rec = {
            "kayit_id": row["temiz_id"],
            "temiz_id": row["temiz_id"],
            "grup_id": row["grup_id"],
            "dosya_adi": row["dosya_adi"],
            "sinif": row["sinif"],
            "sinif_kodu": int(row["sinif_kodu"]),
            "ikili_etiket": row["ikili_etiket"],
            "bolum": bolum,
            "kaynak_turu": "orijinal",
            "uygulanan_donusum": "yok",
            "goruntu_yolu": str(dst_path),
            "goreli_yol": rel_dst,
            "ham_md5_hash": row["md5_hash"],
            "islenmis_md5_hash": proc_md5,
        }
        if bolum == "train":
            train_records.append(base_rec)
        else:
            test_records.append(base_rec)

        split_summary_records.append(
            {
                "temiz_id": row["temiz_id"],
                "grup_id": row["grup_id"],
                "dosya_adi": row["dosya_adi"],
                "sinif": row["sinif"],
                "sinif_kodu": int(row["sinif_kodu"]),
                "bolum": bolum,
                "on_islenmis_yol": str(src_proc),
                "bolunmus_yol": str(dst_path),
                "ham_md5_hash": row["md5_hash"],
            }
        )

    # 4. Yalnızca Eğitim Seti Azınlık Sınıfına (normal_benign: 268 -> 799) Veri Çoğaltma
    train_mal_count = sum(1 for r in train_records if r["sinif"] == "malignant")
    train_nb_rows = [r for r in train_records if r["sinif"] == "normal_benign"]
    needed_aug = train_mal_count - len(train_nb_rows)  # 799 - 268 = 531
    assert needed_aug == 531, f"Beklenen 531 çoğaltma, hesaplanan: {needed_aug}"

    rng_aug = np.random.default_rng(RANDOM_SEED + 100)
    # 263 görüntüye 2'şer varyant (526) + 5 görüntüye 1'er varyant (5) = 531
    aug_counter = 0
    aug_examples = []  # Grafik 2 için örnek çiftler
    for idx_nb, nb_rec in enumerate(train_nb_rows):
        variants_for_item = 2 if idx_nb < (needed_aug - len(train_nb_rows)) else 1
        orig_img = read_gray_safe(nb_rec["goruntu_yolu"])
        pair_variants = []

        for v_idx in range(1, variants_for_item + 1):
            aug_img, desc = apply_ultrasound_augmentation(orig_img, rng_aug, v_idx)
            aug_id = f"{nb_rec['temiz_id']}_aug{v_idx}"
            aug_path = DATASET_DIR / "train" / "normal_benign" / f"{aug_id}.png"
            save_png_safe(aug_path, aug_img)

            aug_counter += 1
            train_records.append(
                {
                    "kayit_id": aug_id,
                    "temiz_id": nb_rec["temiz_id"],
                    "grup_id": nb_rec["grup_id"],
                    "dosya_adi": nb_rec["dosya_adi"],
                    "sinif": "normal_benign",
                    "sinif_kodu": 0,
                    "ikili_etiket": "Normal_Benign",
                    "bolum": "train",
                    "kaynak_turu": "cogaltilmis",
                    "uygulanan_donusum": desc,
                    "goruntu_yolu": str(aug_path),
                    "goreli_yol": aug_path.resolve().relative_to(BASE_DIR.resolve()).as_posix(),
                    "ham_md5_hash": nb_rec["ham_md5_hash"],
                    "islenmis_md5_hash": compute_md5(aug_path),
                }
            )
            pair_variants.append((aug_id, aug_path, desc))

        if len(pair_variants) == 2 and len(aug_examples) < 2 and idx_nb in (0, 25):
            aug_examples.append((nb_rec, pair_variants))

    df_train = pd.DataFrame(train_records)
    df_test = pd.DataFrame(test_records)
    df_split = pd.DataFrame(split_summary_records)

    # 5. Sıkı Bütünlük ve Sıfır Sızıntı Doğrulamaları
    df_train_orig = df_train[df_train["kaynak_turu"] == "orijinal"]
    assert len(df_train_orig) == 1067, f"Orijinal eğitim 1067 olmalı, bulunan: {len(df_train_orig)}"
    assert len(df_test) == 267, f"Test 267 olmalı, bulunan: {len(df_test)}"
    assert len(df_train) == 1598, f"Dengeli eğitim 1598 olmalı, bulunan: {len(df_train)}"
    assert int((df_train["sinif"] == "malignant").sum()) == 799
    assert int((df_train["sinif"] == "normal_benign").sum()) == 799
    assert int((df_test["sinif"] == "malignant").sum()) == 200
    assert int((df_test["sinif"] == "normal_benign").sum()) == 67
    assert (df_test["kaynak_turu"] == "orijinal").all(), "Test setinde çoğaltılmış veri olamaz!"

    tid_leak = set(df_train["temiz_id"]) & set(df_test["temiz_id"])
    gid_leak = set(df_train["grup_id"]) & set(df_test["grup_id"])
    md5_leak = set(df_train["ham_md5_hash"]) & set(df_test["ham_md5_hash"])
    proc_md5_leak = set(df_train["islenmis_md5_hash"]) & set(df_test["islenmis_md5_hash"])
    assert len(tid_leak) == 0, f"temiz_id sızıntısı: {len(tid_leak)}"
    assert len(gid_leak) == 0, f"grup_id sızıntısı: {len(gid_leak)}"
    assert len(md5_leak) == 0, f"ham MD5 sızıntısı: {len(md5_leak)}"
    assert len(proc_md5_leak) == 0, f"işlenmiş MD5 sızıntısı: {len(proc_md5_leak)}"

    # Diskten 1.865 dosyanın tamamını okuyup boyut ve tip doğrula
    for p_str in list(df_train["goruntu_yolu"]) + list(df_test["goruntu_yolu"]):
        chk = read_gray_safe(p_str)
        assert chk is not None, f"Diskten okunamadı: {p_str}"
        assert chk.shape == (TARGET_SIZE, TARGET_SIZE), f"Yanlış boyut: {chk.shape} -> {p_str}"
        assert chk.dtype == np.uint8, f"Yanlış tip: {chk.dtype} -> {p_str}"
        assert float(chk.mean()) > 0.0, f"Boş görüntü: {p_str}"

    # 6. CSV Çıktıları
    train_csv = OUTPUT_DIR / "hafta4_egitim_tablosu.csv"
    test_csv = OUTPUT_DIR / "hafta4_test_tablosu.csv"
    split_csv = OUTPUT_DIR / "hafta4_bolunme_ozeti.csv"
    df_train.to_csv(train_csv, index=False, encoding="utf-8-sig")
    df_test.to_csv(test_csv, index=False, encoding="utf-8-sig")
    df_split.to_csv(split_csv, index=False, encoding="utf-8-sig")

    # Terminal Raporu
    print("\n" + "-" * 74)
    print(" %80 / %20 AYRIM VE EĞİTİM SETİ DENGELEME ÖZETİ")
    print("-" * 74)
    print(f"Orijinal Bölünme (1.334)     : Eğitim = {len(df_train_orig)} (%80.0) | Test = {len(df_test)} (%20.0)")
    print(f"  - malignant                : Eğitim = 799 | Test = 200")
    print(f"  - normal_benign (orijinal) : Eğitim = 268 | Test = 67")
    print(f"Eğitim Seti Veri Çoğaltma    : +{aug_counter} sentetik normal_benign (yalnızca eğitim)")
    print(f"Nihai Dengeli Eğitim Seti    : {len(df_train)} (799 malignant vs. 799 normal_benign | 1.00 : 1)")
    print(f"Kilitli Orijinal Test Seti   : {len(df_test)} (200 malignant vs. 67 normal_benign | Çoğaltma = 0)")
    print(f"Sızıntı Kontrolleri          : temiz_id={len(tid_leak)}, grup_id={len(gid_leak)}, MD5={len(md5_leak)}")
    print(f"Disk Doğrulaması             : {len(df_train) + len(df_test)} / 1865 PNG (224x224 uint8) OK")
    print(f"[+] Eğitim tablosu           : {train_csv}")
    print(f"[+] Test tablosu             : {test_csv}")
    print(f"[+] Bölünme özeti            : {split_csv}")

    # 7. Grafik 1: Bölünme ve Dengeleme Raporu (1x3)
    fig1, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5.8), dpi=300)

    # Panel 1: Grup-Duyarlı %80/%20 Ayrım (Çoğaltma Öncesi)
    x1 = np.arange(2)
    mal_vals = [799, 200]
    nb_vals = [268, 67]
    ax1.bar(x1, mal_vals, width=0.48, label="Malignant (Anomali_Var)", color="#8e44ad")
    ax1.bar(x1, nb_vals, width=0.48, bottom=mal_vals, label="Normal / Benign", color="#16a085")
    totals1 = [1067, 267]
    pcts1 = ["%80.0", "%20.0"]
    for i in range(2):
        ax1.text(x1[i], mal_vals[i] / 2, str(mal_vals[i]), ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
        ax1.text(x1[i], mal_vals[i] + nb_vals[i] / 2, str(nb_vals[i]), ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
        ax1.text(x1[i], totals1[i] + 28, f"Toplam: {totals1[i]}\n({pcts1[i]})", ha="center", va="bottom", fontweight="bold", fontsize=9.2)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(["Eğitim Seti\n(Train)", "Test Seti\n(Kilitli)"], fontsize=10, fontweight="bold")
    ax1.set_ylabel("Orijinal Görüntü Sayısı", fontsize=10)
    ax1.set_title("Grup-Duyarlı %80 / %20 Ayrım\n(Çoğaltma Öncesi, n=1.334)", fontsize=11, fontweight="bold", pad=10)
    ax1.set_ylim(0, 1420)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel 2: Eğitim Seti Dengeleme (Öncesi vs Sonrası)
    x2 = np.arange(2)
    w2 = 0.34
    before_tr = [799, 268]
    after_orig = [799, 268]
    after_aug = [0, 531]
    ax2.bar(x2 - w2 / 2, before_tr, w2, label="Çoğaltma Öncesi (2.98:1)", color="#7f8c8d")
    ax2.bar(x2 + w2 / 2, after_orig, w2, label="Sonrası - Orijinal", color="#2980b9")
    ax2.bar(x2 + w2 / 2, after_aug, w2, bottom=after_orig, label="Sonrası - Çoğaltılmış (+531)", color="#e67e22")
    for i in range(2):
        ax2.text(x2[i] - w2 / 2, before_tr[i] + 18, str(before_tr[i]), ha="center", va="bottom", fontweight="bold", fontsize=9.2)
        tot_after = after_orig[i] + after_aug[i]
        ax2.text(x2[i] + w2 / 2, tot_after + 18, str(tot_after), ha="center", va="bottom", fontweight="bold", fontsize=9.2, color="#1b4f72")
        if after_aug[i] > 0:
            ax2.text(x2[i] + w2 / 2, after_orig[i] + after_aug[i] / 2, "+531", ha="center", va="center", color="white", fontweight="bold", fontsize=8.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Malignant", "Normal / Benign"], fontsize=10, fontweight="bold")
    ax2.set_ylabel("Eğitim Görüntü Sayısı", fontsize=10)
    ax2.set_title("Eğitim Seti Dengeleme\n(1.067 → 1.598 | Oran 1.00 : 1)", fontsize=11, fontweight="bold", pad=10)
    ax2.set_ylim(0, 1080)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.2)

    # Panel 3: Test Seti Koruması ve Sızıntı Kontrolü
    x3 = np.arange(2)
    test_vals = [200, 67]
    b_t = ax3.bar(x3, test_vals, width=0.45, color=["#8e44ad", "#16a085"])
    for i, bar in enumerate(b_t):
        yuzde = 100.0 * test_vals[i] / 267.0
        ax3.text(bar.get_x() + bar.get_width() / 2, test_vals[i] + 6, f"{test_vals[i]}\n(%{yuzde:.1f})", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    ax3.set_xticks(x3)
    ax3.set_xticklabels(["Malignant\n(Test)", "Normal / Benign\n(Test)"], fontsize=10, fontweight="bold")
    ax3.set_ylabel("Kilitli Test Görüntüsü", fontsize=10)
    ax3.set_title("Test Seti Koruması ve Sızıntı Denetimi\n(n=267 | Tamamı Orijinal)", fontsize=11, fontweight="bold", pad=10)
    ax3.set_ylim(0, 290)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    ax3.text(
        0.96,
        0.94,
        "Sıfır Sızıntı Doğrulaması:\n"
        "• Train ∩ Test MD5: 0\n"
        f"• Bölünen Yakın Çift: 0 / {len(detected_pairs)}\n"
        "• Test Çoğaltma: 0",
        transform=ax3.transAxes,
        ha="right",
        va="top",
        fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#eafaf1", edgecolor="#27ae60"),
    )

    fig1.suptitle("4. Hafta (İP 2.2): Sızıntısız %80/%20 Veri Ayrımı ve Eğitim Seti Dengeleme Raporu", fontsize=13, fontweight="bold", y=1.02)
    fig1.subplots_adjust(wspace=0.30)
    fig1_out = OUTPUT_DIR / "hafta4_bolunme_ve_dengeleme.png"
    fig1.savefig(fig1_out, dpi=300, bbox_inches="tight")
    print(f"[+] Bölünme ve dengeleme grafiği  : {fig1_out}")

    # 8. Grafik 2: Biyomedikal Veri Çoğaltma Örnekleri (2x3)
    fig2, axes2 = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=300)
    for r_idx, (orig_rec, variants) in enumerate(aug_examples):
        orig_im = read_gray_safe(orig_rec["goruntu_yolu"])
        axes2[r_idx, 0].imshow(orig_im, cmap="gray", vmin=0, vmax=255)
        axes2[r_idx, 0].set_title(
            f"Orijinal (Eğitim): {orig_rec['temiz_id']}\n({orig_rec['dosya_adi']})",
            fontsize=9.5,
            fontweight="bold",
            pad=8,
        )
        axes2[r_idx, 0].axis("off")

        for v_col, (aug_id, aug_path, desc) in enumerate(variants, start=1):
            aug_im = read_gray_safe(aug_path)
            parts = [p.strip() for p in desc.split(",")]
            if len(parts) >= 4:
                line1 = " | ".join(parts[:-2])
                line2 = " | ".join(parts[-2:])
                desc_wrapped = f"{line1}\n{line2}"
            else:
                desc_wrapped = desc
            axes2[r_idx, v_col].imshow(aug_im, cmap="gray", vmin=0, vmax=255)
            axes2[r_idx, v_col].set_title(
                f"Varyant {v_col}: {aug_id}\n{desc_wrapped}",
                fontsize=8.3,
                fontweight="bold",
                pad=8,
            )
            axes2[r_idx, v_col].axis("off")

    fig2.suptitle(
        "4. Hafta (İP 2.2): Azınlık Sınıfına (Normal / Benign) Uygulanan Biyomedikal Veri Çoğaltma Örnekleri",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig2.subplots_adjust(hspace=0.38, wspace=0.16, top=0.88)
    fig2_out = OUTPUT_DIR / "hafta4_cogaltma_ornekleri.png"
    fig2.savefig(fig2_out, dpi=300, bbox_inches="tight")
    print(f"[+] Çoğaltma örnekleri grafiği   : {fig2_out}")
    print("=" * 74)

    if args.show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
