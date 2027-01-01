import argparse
import json
import random
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import EfficientNet_B0_Weights

# Varsayılan olarak pencere açmadan arka planda PNG üret; --show verilirse ekranda göster
parser = argparse.ArgumentParser(description="6. Hafta (İP 3.2) - EfficientNet-B0 Eğitimi ve ResNet-50 Karşılaştırması")
parser.add_argument("--show", action="store_true", help="Grafikleri ekranda etkileşimli olarak göster")
args, _ = parser.parse_known_args()
if not args.show:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Türkçe karakter desteği için font ayarı
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Tahoma"]
plt.rcParams["axes.unicode_minus"] = False

# 1. Dizin Yolları ve Sabitler (h5.py ile adil karşılaştırma için birebir aynı protokol)
BASE_DIR = Path(__file__).resolve().parent
TRAIN_CSV = BASE_DIR / "outputs" / "hafta4" / "hafta4_egitim_tablosu.csv"
TEST_CSV = BASE_DIR / "outputs" / "hafta4" / "hafta4_test_tablosu.csv"
WEEK5_JSON = BASE_DIR / "outputs" / "hafta5" / "hafta5_resnet50_metrikler.json"
WEEK5_PREDS_CSV = BASE_DIR / "outputs" / "hafta5" / "hafta5_test_tahminleri.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "hafta6"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
VAL_RATIO = 0.15
BATCH_SIZE = 32
WARMUP_EPOCHS = 5
FINETUNE_EPOCHS = 25
EARLY_STOP_PATIENCE = 7
LABEL_SMOOTHING = 0.05
WEIGHT_DECAY = 1e-4

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLASS_NAMES = ["normal_benign", "malignant"]  # 0: normal_benign, 1: malignant


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Tekrarlanabilir eğitim için tüm rastgelelik tohumlarını sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def read_gray_safe(filepath: str | Path) -> np.ndarray:
    """Türkçe karakter veya boşluk içeren Windows yollarında güvenli gri tonlamalı okuma."""
    data = np.fromfile(str(filepath), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Görüntü okunamadı: {filepath}")
    return img


def split_internal_validation(df_train_full: pd.DataFrame, val_ratio: float = VAL_RATIO, seed: int = RANDOM_SEED):
    """
    h5.py ile birebir aynı sıfır sızıntılı iç doğrulama (validation) ayrımı.
    Doğrulama grubuna düşen görüntülerin çoğaltılmış kopyaları eğitimden tamamen dışlanır.
    """
    rng = np.random.default_rng(seed)
    df_orig = df_train_full[df_train_full["kaynak_turu"] == "orijinal"].copy()

    val_groups = set()
    for cls in CLASS_NAMES:
        sub = df_orig[df_orig["sinif"] == cls]
        target_val = int(round(len(sub) * val_ratio))
        groups = list(sub.groupby("grup_id", sort=True))
        order = rng.permutation(len(groups))

        picked = 0
        for idx in order:
            gid, grp_df = groups[idx]
            g_size = len(grp_df)
            if picked + g_size <= target_val:
                val_groups.add(gid)
                picked += g_size
            if picked == target_val:
                break

    df_val = df_orig[df_orig["grup_id"].isin(val_groups)].copy().reset_index(drop=True)
    df_train = df_train_full[~df_train_full["grup_id"].isin(val_groups)].copy().reset_index(drop=True)
    return df_train, df_val


class PreloadedUltrasoundDataset(Dataset):
    """224x224 ön işlenmiş görüntüleri RAM'den 3 kanallı RGB olarak sunan PyTorch Dataset."""

    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.labels = self.df["sinif_kodu"].astype(int).to_numpy()
        self.images = [read_gray_safe(p) for p in self.df["goruntu_yolu"]]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        gray = self.images[idx]
        rgb = np.stack([gray, gray, gray], axis=-1)
        pil_img = Image.fromarray(rgb, mode="RGB")
        if self.transform is not None:
            tensor_img = self.transform(pil_img)
        else:
            tensor_img = transforms.ToTensor()(pil_img)
        return tensor_img, torch.tensor(self.labels[idx], dtype=torch.long)


def build_efficientnet_b0(device: torch.device) -> nn.Module:
    """ImageNet1K-V1 ön eğitimli EfficientNet-B0 modelini 2 sınıflı başlıkla oluşturur."""
    model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    in_features = model.classifier[1].in_features  # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, 2),
    )
    return model.to(device)


def count_parameters(model: nn.Module) -> int:
    """Modelin toplam parametre sayısını döndürür."""
    return sum(p.numel() for p in model.parameters())


def count_resnet50_params() -> int:
    """Ağırlık indirmeden 2 sınıflı ResNet-50 parametre sayısını kesin olarak hesaplar."""
    tmp = models.resnet50(weights=None)
    tmp.fc = nn.Sequential(nn.Dropout(p=0.4), nn.Linear(tmp.fc.in_features, 2))
    return count_parameters(tmp)


def compute_metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Sınıflandırma metriklerini ve karışıklık matrisi değerlerini hesaplar."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    acc = float(accuracy_score(y_true, y_pred))
    sens = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    prec = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1_mal = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return {
        "accuracy": acc,
        "sensitivity": sens,
        "specificity": spec,
        "precision": prec,
        "f1_malignant": f1_mal,
        "macro_f1": macro_f1,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def evaluate_model(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    """Doğrulama veya kilitli test kümesi üzerinde kayıp, olasılık ve tahminleri hesaplar."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, targets)
            probs = torch.softmax(logits.float(), dim=1)

            bs = targets.size(0)
            total_loss += float(loss.item()) * bs
            total_samples += bs
            all_targets.append(targets.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets)
    probs_arr = np.concatenate(all_probs)
    y_pred = np.argmax(probs_arr, axis=1)
    avg_loss = total_loss / max(1, total_samples)
    metrics = compute_metrics_dict(y_true, y_pred)
    return avg_loss, metrics, y_true, y_pred, probs_arr


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
):
    """Tek epoch FP16 karma hassasiyetli GPU eğitimi çalıştırır."""
    model.train()
    total_loss = 0.0
    correct = 0
    total_samples = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = targets.size(0)
        total_loss += float(loss.item()) * bs
        preds = torch.argmax(logits, dim=1)
        correct += int((preds == targets).sum().item())
        total_samples += bs

    return total_loss / max(1, total_samples), correct / max(1, total_samples)


def plot_training_curves(df_hist: pd.DataFrame, best_epoch: int, out_path: Path) -> None:
    """EfficientNet-B0 eğitim/doğrulama kayıp ve başarım eğrilerini 1x2 figür olarak kaydeder."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.6), dpi=300)
    epochs = df_hist["epoch"]

    ax1.plot(epochs, df_hist["train_loss"], label="Eğitim Kaybı (Train Loss)", color="#16a085", linewidth=2.0, marker="o", markersize=3.5)
    ax1.plot(epochs, df_hist["val_loss"], label="Doğrulama Kaybı (Val Loss)", color="#c0392b", linewidth=2.0, marker="s", markersize=3.5)
    ax1.axvline(WARMUP_EPOCHS + 0.5, color="#7f8c8d", linestyle=":", linewidth=1.6, label="Aşama 1 → Aşama 2 Geçişi")
    ax1.axvline(best_epoch, color="#27ae60", linestyle="--", linewidth=1.8, label=f"En İyi Epoch ({best_epoch})")
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel("Kayıp (Cross-Entropy)", fontsize=10)
    ax1.set_title("EfficientNet-B0 Eğitim ve Doğrulama Kayıp Eğrisi", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.5)

    ax2.plot(epochs, df_hist["train_acc"] * 100.0, label="Eğitim Doğruluğu (%)", color="#16a085", linewidth=2.0, marker="o", markersize=3.5)
    ax2.plot(epochs, df_hist["val_acc"] * 100.0, label="Doğrulama Doğruluğu (%)", color="#8e44ad", linewidth=2.0, marker="s", markersize=3.5)
    ax2.plot(epochs, df_hist["val_macro_f1"] * 100.0, label="Doğrulama Macro-F1 (%)", color="#e67e22", linewidth=2.0, marker="^", markersize=3.8)
    ax2.axvline(WARMUP_EPOCHS + 0.5, color="#7f8c8d", linestyle=":", linewidth=1.6)
    ax2.axvline(best_epoch, color="#27ae60", linestyle="--", linewidth=1.8, label=f"En İyi Epoch ({best_epoch})")
    ax2.set_xlabel("Epoch", fontsize=10)
    ax2.set_ylabel("Başarım (%)", fontsize=10)
    ax2.set_ylim(0, 108)
    ax2.set_title("EfficientNet-B0 Doğruluk ve Macro-F1 Gelişimi", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("6. Hafta (İP 3.2): EfficientNet-B0 Yerel RTX 4050 GPU Eğitim Süreci", fontsize=13.2, fontweight="bold", y=1.02)
    fig.subplots_adjust(wspace=0.25)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_test_results(test_metrics: dict, out_path: Path) -> None:
    """EfficientNet-B0 kilitli test karışıklık matrisi ve metrik çubuk grafiğini 1x2 figür olarak kaydeder."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=300)

    cm = np.array([[test_metrics["tn"], test_metrics["fp"]], [test_metrics["fn"], test_metrics["tp"]]], dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm * 100.0, row_sums, out=np.zeros_like(cm, dtype=float), where=(row_sums > 0))

    im = ax1.imshow(cm, interpolation="nearest", cmap="Greens")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    tick_labels = ["Normal / Benign\n(Kod=0)", "Malignant\n(Kod=1)"]
    ax1.set_xticks([0, 1])
    ax1.set_yticks([0, 1])
    ax1.set_xticklabels(tick_labels, fontsize=9.8, fontweight="bold")
    ax1.set_yticklabels(tick_labels, fontsize=9.8, fontweight="bold")
    ax1.set_xlabel("Model Tahmini", fontsize=10.2, fontweight="bold", labelpad=8)
    ax1.set_ylabel("Gerçek Etiket", fontsize=10.2, fontweight="bold", labelpad=8)
    ax1.set_title("Kilitli Test Seti Karışıklık Matrisi (n=267)", fontsize=11.5, fontweight="bold", pad=10)

    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh else "#1c2833"
            ax1.text(
                j,
                i,
                f"{int(cm[i, j])}\n(%{cm_pct[i, j]:.1f})",
                ha="center",
                va="center",
                color=color,
                fontsize=12,
                fontweight="bold",
            )

    labels = ["Doğruluk\n(Acc)", "Duyarlılık\n(Sens)", "Özgüllük\n(Spec)", "Kesinlik\n(Prec)", "F1-Skor\n(Malig.)", "Macro\nF1"]
    vals = [
        test_metrics["accuracy"] * 100.0,
        test_metrics["sensitivity"] * 100.0,
        test_metrics["specificity"] * 100.0,
        test_metrics["precision"] * 100.0,
        test_metrics["f1_malignant"] * 100.0,
        test_metrics["macro_f1"] * 100.0,
    ]
    colors = ["#2980b9", "#8e44ad", "#16a085", "#2c3e50", "#d35400", "#27ae60"]
    x = np.arange(len(labels))
    bars = ax2.bar(x, vals, width=0.56, color=colors)
    ax2.axhline(85.0, color="#c0392b", linestyle="--", linewidth=1.8, label="Proje Hedefi (%85)")
    for bar, v in zip(bars, vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 2.0,
            f"%{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.0, fontweight="bold")
    ax2.set_ylabel("Skor (%)", fontsize=10)
    ax2.set_ylim(0, 118)
    ax2.set_title("EfficientNet-B0 Kilitli Test Performans Metrikleri", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=9.0)

    fig.suptitle("6. Hafta (İP 3.2): EfficientNet-B0 Kilitli Test Seti Değerlendirme Sonuçları (n=267)", fontsize=13.2, fontweight="bold", y=1.02)
    fig.subplots_adjust(wspace=0.28)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(df_comp: pd.DataFrame, out_path: Path) -> None:
    """ResNet-50 vs. EfficientNet-B0 performans ve donanım verimliliği karşılaştırma grafiğini kaydeder."""
    r_row = df_comp[df_comp["model_kodu"] == "resnet50"].iloc[0]
    e_row = df_comp[df_comp["model_kodu"] == "efficientnet_b0"].iloc[0]

    fig = plt.figure(figsize=(16.5, 9.6), dpi=300)
    gs = GridSpec(2, 6, figure=fig, height_ratios=[1.15, 0.95], hspace=0.48, wspace=0.48)

    # Üst Panel: Test Performans Metrikleri
    ax_top = fig.add_subplot(gs[0, 0:6])
    metric_labels = ["Doğruluk\n(Accuracy)", "Duyarlılık\n(Sensitivity)", "Özgüllük\n(Specificity)", "Kesinlik\n(Precision)", "F1-Skoru\n(Malignant)", "Macro-F1"]
    metric_cols = ["accuracy", "sensitivity", "specificity", "precision", "f1_malignant", "macro_f1"]

    r_vals = [float(r_row[c]) * 100.0 for c in metric_cols]
    e_vals = [float(e_row[c]) * 100.0 for c in metric_cols]
    x = np.arange(len(metric_labels))
    w = 0.34

    b_r = ax_top.bar(x - w / 2, r_vals, w, label="ResNet-50 (5. Hafta)", color="#2c3e50")
    b_e = ax_top.bar(x + w / 2, e_vals, w, label="EfficientNet-B0 (6. Hafta)", color="#16a085")
    ax_top.axhline(85.0, color="#c0392b", linestyle="--", linewidth=1.8, label="Proje Hedefi (%85)")

    for bar, v in zip(b_r, r_vals):
        ax_top.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"%{v:.1f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#2c3e50")
    for bar, v in zip(b_e, e_vals):
        ax_top.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"%{v:.1f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#0e6251")

    ax_top.set_xticks(x)
    ax_top.set_xticklabels(metric_labels, fontsize=9.8, fontweight="bold")
    ax_top.set_ylabel("Skor (%)", fontsize=10.2)
    ax_top.set_ylim(0, 118)
    ax_top.set_title("Kilitli Test Seti Performans Karşılaştırması (n=267 | Birebir Aynı Bölünme ve Protokol)", fontsize=11.8, fontweight="bold", pad=10)
    ax_top.grid(axis="y", linestyle="--", alpha=0.35)
    ax_top.legend(loc="upper right", fontsize=9.2, frameon=True)

    # Alt Paneller: Parametre, Eğitim Süresi, Maks. VRAM
    eff_specs = [
        (gs[1, 0:2], "parametre_milyon", "Parametre Sayısı\n(Milyon)", "M", "{:.2f}"),
        (gs[1, 2:4], "egitim_suresi_sn", "Toplam Eğitim Süresi\n(Saniye)", " sn", "{:.1f}"),
        (gs[1, 4:6], "maks_vram_mb", "Maksimum GPU VRAM\n(MB)", " MB", "{:.1f}"),
    ]
    model_names = ["ResNet-50", "EfficientNet-B0"]
    bar_colors = ["#2c3e50", "#16a085"]

    for slot, col, title, unit, fmt in eff_specs:
        ax = fig.add_subplot(slot)
        vals = [float(r_row[col]), float(e_row[col])]
        bars = ax.bar([0, 1], vals, width=0.50, color=bar_colors)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(model_names, fontsize=9.8, fontweight="bold")
        ax.set_title(title, fontsize=11.0, fontweight="bold", pad=10)
        ax.set_ylim(0, max(vals) * 1.28)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + max(vals) * 0.03,
                fmt.format(v) + unit,
                ha="center",
                va="bottom",
                fontsize=9.3,
                fontweight="bold",
            )

    fig.suptitle("6. Hafta (İP 3.2): ResNet-50 vs. EfficientNet-B0 Performans ve Verimlilik Karşılaştırması", fontsize=13.5, fontweight="bold", y=0.98)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    for req_path in (TRAIN_CSV, TEST_CSV, WEEK5_JSON, WEEK5_PREDS_CSV):
        if not req_path.exists():
            print(f"[!] HATA: Gerekli dosya bulunamadı: {req_path}")
            raise SystemExit(1)

    if not torch.cuda.is_available():
        print("[!] HATA: CUDA GPU kullanılamıyor. Yerel RTX GPU ortamını kontrol edin.")
        raise SystemExit(1)

    set_seed(RANDOM_SEED)
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    torch.cuda.reset_peak_memory_stats(device)

    print("=" * 74)
    print(" 6. HAFTA (İP 3.2) - EFFICIENTNET-B0 EĞİTİMİ VE RESNET-50 KARŞILAŞTIRMASI")
    print("=" * 74)
    print(f"[*] Donanım           : {gpu_name} (CUDA {torch.version.cuda} | PyTorch {torch.__version__})")

    df_train_full = pd.read_csv(TRAIN_CSV)
    df_test = pd.read_csv(TEST_CSV)

    # 1. h5.py ile birebir aynı sıfır sızıntılı iç doğrulama ayrımı
    df_train, df_val = split_internal_validation(df_train_full, val_ratio=VAL_RATIO, seed=RANDOM_SEED)

    assert len(df_train) == 1361, f"Beklenen 1361 iç eğitim, bulunan: {len(df_train)}"
    assert len(df_val) == 160, f"Beklenen 160 iç doğrulama, bulunan: {len(df_val)}"
    assert len(df_test) == 267, f"Beklenen 267 kilitli test, bulunan: {len(df_test)}"
    assert set(df_train["grup_id"]) & set(df_val["grup_id"]) == set(), "Train-Val grup_id sızıntısı!"
    assert set(df_train["temiz_id"]) & set(df_val["temiz_id"]) == set(), "Train-Val temiz_id sızıntısı!"
    assert set(df_train["grup_id"]) & set(df_test["grup_id"]) == set(), "Train-Test grup_id sızıntısı!"
    assert set(df_val["grup_id"]) & set(df_test["grup_id"]) == set(), "Val-Test grup_id sızıntısı!"
    assert (df_val["kaynak_turu"] == "orijinal").all()
    assert (df_test["kaynak_turu"] == "orijinal").all()

    print(
        f"[*] İç Eğitim Seti    : {len(df_train)} görüntü "
        f"(malignant={int((df_train['sinif']=='malignant').sum())}, "
        f"normal_benign={int((df_train['sinif']=='normal_benign').sum())})"
    )
    print(
        f"[*] İç Doğrulama Seti : {len(df_val)} orijinal görüntü "
        f"(malignant={int((df_val['sinif']=='malignant').sum())}, "
        f"normal_benign={int((df_val['sinif']=='normal_benign').sum())})"
    )
    print(
        f"[*] Kilitli Test Seti : {len(df_test)} orijinal görüntü "
        f"(malignant={int((df_test['sinif']=='malignant').sum())}, "
        f"normal_benign={int((df_test['sinif']=='normal_benign').sum())})"
    )
    print("[*] Sızıntı Kontrolü  : Train∩Val=0, Train∩Test=0, Val∩Test=0 (grup_id & temiz_id OK)")

    # 2. Dönüşümler ve RAM ön-yüklemeli DataLoader'lar
    train_tf = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=8, fill=0),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    train_ds = PreloadedUltrasoundDataset(df_train, transform=train_tf)
    val_ds = PreloadedUltrasoundDataset(df_val, transform=eval_tf)
    test_ds = PreloadedUltrasoundDataset(df_test, transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    # 3. Model ve 2 Aşamalı Eğitim
    model = build_efficientnet_b0(device)
    eff_params = count_parameters(model)
    res_params = count_resnet50_params()
    print(f"[*] Parametre Sayısı  : EfficientNet-B0 = {eff_params/1e6:.2f}M | ResNet-50 = {res_params/1e6:.2f}M")

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    scaler = torch.amp.GradScaler("cuda")

    best_macro_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    history_rows = []
    start_total = time.perf_counter()

    # --- AŞAMA 1: ISINMA (features dondurulur, sadece classifier eğitilir) ---
    print(f"\n[*] Aşama 1 (Isınma / Warmup - {WARMUP_EPOCHS} Epoch): Sadece sınıflandırma başlığı eğitiliyor...")
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("classifier.")

    opt_stage1 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3, weight_decay=WEIGHT_DECAY)

    for ep in range(1, WARMUP_EPOCHS + 1):
        t0 = time.perf_counter()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, opt_stage1, scaler, device)
        val_loss, val_m, _, _, _ = evaluate_model(model, val_loader, criterion, device)
        elapsed = time.perf_counter() - t0

        improved = (val_m["macro_f1"] > best_macro_f1 + 1e-6) or (
            abs(val_m["macro_f1"] - best_macro_f1) <= 1e-6 and val_loss < best_val_loss
        )
        if improved:
            best_macro_f1 = val_m["macro_f1"]
            best_val_loss = val_loss
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        history_rows.append(
            {
                "epoch": ep,
                "asama": "Asama1_Isinma",
                "lr_head": opt_stage1.param_groups[0]["lr"],
                "train_loss": round(tr_loss, 5),
                "train_acc": round(tr_acc, 5),
                "val_loss": round(val_loss, 5),
                "val_acc": round(val_m["accuracy"], 5),
                "val_macro_f1": round(val_m["macro_f1"], 5),
                "val_sensitivity": round(val_m["sensitivity"], 5),
                "val_specificity": round(val_m["specificity"], 5),
                "sure_sn": round(elapsed, 2),
            }
        )
        print(
            f"  Epoch {ep:02d}/{WARMUP_EPOCHS + FINETUNE_EPOCHS} [Isınma] | "
            f"TrLoss={tr_loss:.4f} TrAcc=%{tr_acc*100:.1f} | "
            f"ValLoss={val_loss:.4f} ValAcc=%{val_m['accuracy']*100:.1f} "
            f"ValF1=%{val_m['macro_f1']*100:.1f} ({elapsed:.1f}s)"
        )

    # --- AŞAMA 2: İNCE AYAR (Diferansiyel öğrenme oranı + CosineAnnealing + Early Stopping) ---
    print(f"\n[*] Aşama 2 (İnce Ayar / Fine-Tuning - Maks. {FINETUNE_EPOCHS} Epoch, Patience={EARLY_STOP_PATIENCE})...")
    for param in model.parameters():
        param.requires_grad = True

    early_params, late_params, head_params = [], [], []
    for name, param in model.named_parameters():
        if name.startswith("classifier."):
            head_params.append(param)
        elif any(name.startswith(f"features.{i}.") for i in (5, 6, 7, 8)):
            late_params.append(param)
        else:
            early_params.append(param)

    opt_stage2 = torch.optim.AdamW(
        [
            {"params": early_params, "lr": 1e-5},
            {"params": late_params, "lr": 1e-4},
            {"params": head_params, "lr": 3e-4},
        ],
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt_stage2, T_max=FINETUNE_EPOCHS, eta_min=1e-6)

    no_improve_count = 0
    for ft_ep in range(1, FINETUNE_EPOCHS + 1):
        ep = WARMUP_EPOCHS + ft_ep
        t0 = time.perf_counter()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, opt_stage2, scaler, device)
        val_loss, val_m, _, _, _ = evaluate_model(model, val_loader, criterion, device)
        elapsed = time.perf_counter() - t0
        cur_lr_head = opt_stage2.param_groups[2]["lr"]
        scheduler.step()

        improved = (val_m["macro_f1"] > best_macro_f1 + 1e-6) or (
            abs(val_m["macro_f1"] - best_macro_f1) <= 1e-6 and val_loss < best_val_loss
        )
        if improved:
            best_macro_f1 = val_m["macro_f1"]
            best_val_loss = val_loss
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve_count = 0
            mark = " *EN İYİ*"
        else:
            no_improve_count += 1
            mark = ""

        history_rows.append(
            {
                "epoch": ep,
                "asama": "Asama2_InceAyar",
                "lr_head": cur_lr_head,
                "train_loss": round(tr_loss, 5),
                "train_acc": round(tr_acc, 5),
                "val_loss": round(val_loss, 5),
                "val_acc": round(val_m["accuracy"], 5),
                "val_macro_f1": round(val_m["macro_f1"], 5),
                "val_sensitivity": round(val_m["sensitivity"], 5),
                "val_specificity": round(val_m["specificity"], 5),
                "sure_sn": round(elapsed, 2),
            }
        )
        print(
            f"  Epoch {ep:02d}/{WARMUP_EPOCHS + FINETUNE_EPOCHS} [İnceAyar] | "
            f"TrLoss={tr_loss:.4f} TrAcc=%{tr_acc*100:.1f} | "
            f"ValLoss={val_loss:.4f} ValAcc=%{val_m['accuracy']*100:.1f} "
            f"ValF1=%{val_m['macro_f1']*100:.1f} (Sens=%{val_m['sensitivity']*100:.1f}, Spec=%{val_m['specificity']*100:.1f}) "
            f"({elapsed:.1f}s){mark}"
        )

        if no_improve_count >= EARLY_STOP_PATIENCE:
            print(f"[*] Erken durdurma (Early Stopping) tetiklendi -> {EARLY_STOP_PATIENCE} epoch iyileşme olmadı.")
            break

    total_train_sec = time.perf_counter() - start_total
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)

    # 4. Kilitli test setinde TEK SEFERLİK tarafsız değerlendirme
    assert best_state is not None, "En iyi model durumu kaydedilemedi!"
    model.load_state_dict(best_state)
    test_loss, test_m, y_true, y_pred, probs_arr = evaluate_model(model, test_loader, criterion, device)

    # 5. EfficientNet-B0 çıktılarını kaydet
    model_path = OUTPUT_DIR / "efficientnet_b0_en_iyi_model.pth"
    torch.save(
        {
            "model_name": "efficientnet_b0",
            "weights_init": "EfficientNet_B0_Weights.IMAGENET1K_V1",
            "class_to_idx": {"normal_benign": 0, "malignant": 1},
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_macro_f1,
            "best_val_loss": best_val_loss,
            "test_metrics": test_m,
            "state_dict": best_state,
        },
        model_path,
    )

    df_hist = pd.DataFrame(history_rows)
    hist_csv = OUTPUT_DIR / "hafta6_egitim_gecmisi.csv"
    df_hist.to_csv(hist_csv, index=False, encoding="utf-8-sig")

    df_eff_preds = pd.DataFrame(
        {
            "temiz_id": df_test["temiz_id"],
            "dosya_adi": df_test["dosya_adi"],
            "gercek_sinif": [CLASS_NAMES[int(i)] for i in y_true],
            "gercek_kod": y_true.astype(int),
            "tahmin_sinif": [CLASS_NAMES[int(i)] for i in y_pred],
            "tahmin_kod": y_pred.astype(int),
            "olasilik_normal_benign": np.round(probs_arr[:, 0], 6),
            "olasilik_malignant": np.round(probs_arr[:, 1], 6),
            "dogru_mu": (y_true == y_pred),
        }
    )
    preds_csv = OUTPUT_DIR / "hafta6_test_tahminleri.csv"
    df_eff_preds.to_csv(preds_csv, index=False, encoding="utf-8-sig")

    eff_json = {
        "model": "EfficientNet-B0 (ImageNet1K_V1)",
        "parametre_sayisi": eff_params,
        "parametre_milyon": round(eff_params / 1e6, 3),
        "gpu": gpu_name,
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "toplam_egitim_suresi_sn": round(total_train_sec, 2),
        "maks_vram_mb": round(peak_vram_mb, 1),
        "tamamlanan_epoch": len(df_hist),
        "en_iyi_epoch": best_epoch,
        "en_iyi_val_macro_f1": round(best_macro_f1, 5),
        "en_iyi_val_loss": round(best_val_loss, 5),
        "ic_egitim_sayisi": len(df_train),
        "ic_dogrulama_sayisi": len(df_val),
        "kilitli_test_sayisi": len(df_test),
        "test_loss": round(test_loss, 5),
        "test_metrics": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in test_m.items()},
    }
    json_out = OUTPUT_DIR / "hafta6_efficientnet_metrikler.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(eff_json, f, ensure_ascii=False, indent=2)

    # 6. 5. Hafta ResNet-50 ile Doğrudan Karşılaştırma Tablosu
    with open(WEEK5_JSON, "r", encoding="utf-8") as f:
        res_json = json.load(f)
    res_m = res_json["test_metrics"]

    comp_rows = [
        {
            "model_kodu": "resnet50",
            "model_adi": "ResNet-50 (5. Hafta)",
            "parametre_sayisi": res_params,
            "parametre_milyon": round(res_params / 1e6, 3),
            "tamamlanan_epoch": res_json["tamamlanan_epoch"],
            "en_iyi_epoch": res_json["en_iyi_epoch"],
            "egitim_suresi_sn": res_json["toplam_egitim_suresi_sn"],
            "maks_vram_mb": res_json["maks_vram_mb"],
            "en_iyi_val_macro_f1": res_json["en_iyi_val_macro_f1"],
            "test_loss": res_json["test_loss"],
            "accuracy": res_m["accuracy"],
            "sensitivity": res_m["sensitivity"],
            "specificity": res_m["specificity"],
            "precision": res_m["precision"],
            "f1_malignant": res_m["f1_malignant"],
            "macro_f1": res_m["macro_f1"],
            "tn": res_m["tn"],
            "fp": res_m["fp"],
            "fn": res_m["fn"],
            "tp": res_m["tp"],
        },
        {
            "model_kodu": "efficientnet_b0",
            "model_adi": "EfficientNet-B0 (6. Hafta)",
            "parametre_sayisi": eff_params,
            "parametre_milyon": round(eff_params / 1e6, 3),
            "tamamlanan_epoch": len(df_hist),
            "en_iyi_epoch": best_epoch,
            "egitim_suresi_sn": round(total_train_sec, 2),
            "maks_vram_mb": round(peak_vram_mb, 1),
            "en_iyi_val_macro_f1": round(best_macro_f1, 5),
            "test_loss": round(test_loss, 5),
            "accuracy": round(test_m["accuracy"], 5),
            "sensitivity": round(test_m["sensitivity"], 5),
            "specificity": round(test_m["specificity"], 5),
            "precision": round(test_m["precision"], 5),
            "f1_malignant": round(test_m["f1_malignant"], 5),
            "macro_f1": round(test_m["macro_f1"], 5),
            "tn": test_m["tn"],
            "fp": test_m["fp"],
            "fn": test_m["fn"],
            "tp": test_m["tp"],
        },
    ]
    df_comp = pd.DataFrame(comp_rows)
    comp_csv = OUTPUT_DIR / "hafta6_model_karsilastirma.csv"
    df_comp.to_csv(comp_csv, index=False, encoding="utf-8-sig")

    # Test seti tahmin uyuşma dökümü (istatistiksel t-testi 8. haftaya bırakılmıştır)
    df_res_preds = pd.read_csv(WEEK5_PREDS_CSV)[["temiz_id", "dogru_mu"]].rename(columns={"dogru_mu": "resnet_dogru"})
    merged_preds = df_eff_preds[["temiz_id", "dogru_mu"]].rename(columns={"dogru_mu": "eff_dogru"}).merge(df_res_preds, on="temiz_id", how="inner")
    assert len(merged_preds) == 267, f"Tahmin birleştirme 267 olmalı: {len(merged_preds)}"

    both_correct = int((merged_preds["resnet_dogru"] & merged_preds["eff_dogru"]).sum())
    only_resnet = int((merged_preds["resnet_dogru"] & ~merged_preds["eff_dogru"]).sum())
    only_eff = int((~merged_preds["resnet_dogru"] & merged_preds["eff_dogru"]).sum())
    both_wrong = int((~merged_preds["resnet_dogru"] & ~merged_preds["eff_dogru"]).sum())

    # 7. Grafikler
    curves_png = OUTPUT_DIR / "hafta6_efficientnet_egitim_egrileri.png"
    results_png = OUTPUT_DIR / "hafta6_efficientnet_test_sonuclari.png"
    comp_png = OUTPUT_DIR / "hafta6_resnet_vs_efficientnet_karsilastirma.png"
    plot_training_curves(df_hist, best_epoch, curves_png)
    plot_test_results(test_m, results_png)
    plot_model_comparison(df_comp, comp_png)

    # 8. Terminal Özeti
    print("\n" + "-" * 74)
    print(" EFFICIENTNET-B0 KİLİTLİ TEST SETİ SONUÇLARI (n = 267)")
    print("-" * 74)
    print(f"Toplam Eğitim Süresi : {total_train_sec:.1f} sn | Maks. VRAM: {peak_vram_mb:.1f} MB | En İyi Epoch: {best_epoch}")
    print(f"Doğruluk (Accuracy)  : %{test_m['accuracy']*100:.2f} (Hedef: >= %85.00)")
    print(f"Duyarlılık (Sens.)   : %{test_m['sensitivity']*100:.2f} (Malignant)")
    print(f"Özgüllük (Spec.)     : %{test_m['specificity']*100:.2f} (Normal/Benign)")
    print(f"Kesinlik (Precision) : %{test_m['precision']*100:.2f}")
    print(f"F1-Skoru (Malignant) : %{test_m['f1_malignant']*100:.2f} | Macro-F1: %{test_m['macro_f1']*100:.2f}")
    print(f"Karışıklık Matrisi   : TN={test_m['tn']}, FP={test_m['fp']}, FN={test_m['fn']}, TP={test_m['tp']}")

    print("\n--- ResNet-50 vs. EfficientNet-B0 Karşılaştırması (Kilitli Test, n=267) ---")
    print(
        f"Parametre (M)        : ResNet-50 = {res_params/1e6:.2f}M | EfficientNet-B0 = {eff_params/1e6:.2f}M "
        f"({res_params/eff_params:.2f}x daha hafif)"
    )
    print(f"Eğitim Süresi (sn)   : ResNet-50 = {res_json['toplam_egitim_suresi_sn']:.1f} sn | EfficientNet-B0 = {total_train_sec:.1f} sn")
    print(f"Maks. VRAM (MB)      : ResNet-50 = {res_json['maks_vram_mb']:.1f} MB | EfficientNet-B0 = {peak_vram_mb:.1f} MB")
    print(f"Doğruluk             : ResNet-50 = %{res_m['accuracy']*100:.2f} | EfficientNet-B0 = %{test_m['accuracy']*100:.2f}")
    print(f"Duyarlılık           : ResNet-50 = %{res_m['sensitivity']*100:.2f} | EfficientNet-B0 = %{test_m['sensitivity']*100:.2f}")
    print(f"Özgüllük             : ResNet-50 = %{res_m['specificity']*100:.2f} | EfficientNet-B0 = %{test_m['specificity']*100:.2f}")
    print(f"Macro-F1             : ResNet-50 = %{res_m['macro_f1']*100:.2f} | EfficientNet-B0 = %{test_m['macro_f1']*100:.2f}")
    print(
        f"Tahmin Uyuşma Dökümü : İkisi doğru={both_correct}, Sadece ResNet={only_resnet}, "
        f"Sadece EfficientNet={only_eff}, İkisi hatalı={both_wrong}"
    )
    print(f"[+] Model ağırlığı   : {model_path}")
    print(f"[+] Eğitim geçmişi   : {hist_csv}")
    print(f"[+] Test tahminleri  : {preds_csv}")
    print(f"[+] Metrik JSON      : {json_out}")
    print(f"[+] Karşılaştırma CSV: {comp_csv}")
    print(f"[+] Grafikler        : {curves_png.name}, {results_png.name}, {comp_png.name}")
    print("=" * 74)

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
