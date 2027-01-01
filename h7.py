import argparse
import json
import math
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
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import EfficientNet_B0_Weights, ResNet50_Weights

# Varsayılan olarak pencere açmadan arka planda PNG üret; --show verilirse ekranda göster
parser = argparse.ArgumentParser(description="7. Hafta (İP 4.1) - Hiperparametre Optimizasyonu ve 5-Katlı Çapraz Doğrulama")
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
SPLIT_CSV = BASE_DIR / "outputs" / "hafta4" / "hafta4_bolunme_ozeti.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "hafta7"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
N_FOLDS = 5
BATCH_SIZE = 32
WARMUP_EPOCHS = 3
FINETUNE_EPOCHS = 12
EARLY_STOP_PATIENCE = 4

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLASS_NAMES = ["normal_benign", "malignant"]  # 0: normal_benign, 1: malignant

# Hiperparametre Arama Uzayı (Kat-1 üzerinde EfficientNet-B0 ile)
HP_CANDIDATES = [
    {
        "hp_adi": "HP1_Temel_Agirliksiz",
        "weight_mode": "none",
        "dropout": 0.4,
        "weight_decay": 1e-4,
        "lr_late": 1e-4,
        "lr_head": 3e-4,
        "label_smoothing": 0.05,
        "unfreeze": "all",
    },
    {
        "hp_adi": "HP2_Dengeli_Agirlikli",
        "weight_mode": "inverse",
        "dropout": 0.5,
        "weight_decay": 1e-3,
        "lr_late": 5e-5,
        "lr_head": 2e-4,
        "label_smoothing": 0.05,
        "unfreeze": "partial",
    },
    {
        "hp_adi": "HP3_Yumusak_YuksekReg",
        "weight_mode": "sqrt_inverse",
        "dropout": 0.5,
        "weight_decay": 5e-3,
        "lr_late": 3e-5,
        "lr_head": 1e-4,
        "label_smoothing": 0.08,
        "unfreeze": "partial",
    },
]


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


class IndexedUltrasoundDataset(Dataset):
    """Önceden RAM'e alınmış görüntülerden indeks bazlı 3 kanallı RGB Dataset."""

    def __init__(self, images: list[np.ndarray], labels: np.ndarray, indices: np.ndarray, transform=None):
        self.images = images
        self.labels = labels
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        idx = int(self.indices[i])
        gray = self.images[idx]
        rgb = np.stack([gray, gray, gray], axis=-1)
        pil_img = Image.fromarray(rgb, mode="RGB")
        tensor_img = self.transform(pil_img) if self.transform is not None else transforms.ToTensor()(pil_img)
        return tensor_img, torch.tensor(int(self.labels[idx]), dtype=torch.long)


def build_model(arch: str, dropout: float, device: torch.device) -> nn.Module:
    """Belirtilen mimariyi ImageNet ön eğitimli ağırlık ve özelleştirilmiş dropout başlığıyla kurar."""
    if arch == "resnet50":
        model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        in_f = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_f, 2))
    elif arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_f, 2))
    else:
        raise ValueError(f"Desteklenmeyen mimari: {arch}")
    return model.to(device)


def compute_class_weights(train_labels: np.ndarray, mode: str, device: torch.device):
    """Sınıf ağırlıklarını yalnızca o katın eğitim etiketleri üzerinden hesaplar."""
    if mode == "none":
        return None
    counts = np.bincount(train_labels, minlength=2).astype(np.float64)
    total = counts.sum()
    inv = total / (2.0 * np.maximum(counts, 1.0))
    if mode == "inverse":
        w = inv
    elif mode == "sqrt_inverse":
        w = np.sqrt(inv)
    else:
        raise ValueError(f"Bilinmeyen ağırlık modu: {mode}")
    return torch.tensor(w, dtype=torch.float32, device=device)


def compute_metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Sınıflandırma metriklerini ve seçim skorunu hesaplar."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    acc = float(accuracy_score(y_true, y_pred))
    sens = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    prec = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1_mal = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    secim_skoru = 0.5 * bal_acc + 0.5 * macro_f1
    return {
        "accuracy": acc,
        "sensitivity": sens,
        "specificity": spec,
        "precision": prec,
        "f1_malignant": f1_mal,
        "macro_f1": macro_f1,
        "balanced_accuracy": bal_acc,
        "secim_skoru": secim_skoru,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def evaluate_model(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    """Doğrulama katında kayıp, olasılık, tahmin ve metrikleri hesaplar."""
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


def get_param_groups(model: nn.Module, arch: str, hp: dict) -> list[dict]:
    """Mimari ve çözme stratejisine (all/partial) göre diferansiyel öğrenme oranı gruplarını oluşturur."""
    for p in model.parameters():
        p.requires_grad = False

    head_prefix = "fc." if arch == "resnet50" else "classifier."
    if hp["unfreeze"] == "partial":
        late_prefixes = ("layer4.",) if arch == "resnet50" else ("features.6.", "features.7.", "features.8.")
        late_params, head_params = [], []
        for name, param in model.named_parameters():
            if name.startswith(head_prefix):
                param.requires_grad = True
                head_params.append(param)
            elif name.startswith(late_prefixes):
                param.requires_grad = True
                late_params.append(param)
        return [
            {"params": late_params, "lr": hp["lr_late"]},
            {"params": head_params, "lr": hp["lr_head"]},
        ]

    # unfreeze == "all"
    late_prefixes = ("layer3.", "layer4.") if arch == "resnet50" else ("features.5.", "features.6.", "features.7.", "features.8.")
    early_params, late_params, head_params = [], [], []
    for name, param in model.named_parameters():
        param.requires_grad = True
        if name.startswith(head_prefix):
            head_params.append(param)
        elif name.startswith(late_prefixes):
            late_params.append(param)
        else:
            early_params.append(param)
    return [
        {"params": early_params, "lr": 1e-5},
        {"params": late_params, "lr": hp["lr_late"]},
        {"params": head_params, "lr": hp["lr_head"]},
    ]


def train_single_fold(
    arch: str,
    hp: dict,
    images: list[np.ndarray],
    labels: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    device: torch.device,
    seed: int,
    verbose_prefix: str = "",
):
    """Tek bir kat üzerinde ısınma + ince ayar + early stopping eğitimi çalıştırır."""
    set_seed(seed)

    train_tf = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=10, translate=(0.04, 0.04), scale=(0.94, 1.06), fill=0),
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

    tr_ds = IndexedUltrasoundDataset(images, labels, tr_idx, transform=train_tf)
    va_ds = IndexedUltrasoundDataset(images, labels, va_idx, transform=eval_tf)
    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    model = build_model(arch, dropout=hp["dropout"], device=device)
    class_weights = compute_class_weights(labels[tr_idx], hp["weight_mode"], device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=hp["label_smoothing"])
    scaler = torch.amp.GradScaler("cuda")

    best_score = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_train_acc = 0.0
    best_metrics = None
    best_probs = None
    best_state = None
    t_start = time.perf_counter()

    # Aşama 1: Isınma (yalnızca başlık)
    head_prefix = "fc." if arch == "resnet50" else "classifier."
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith(head_prefix)
    opt_s1 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3, weight_decay=hp["weight_decay"])

    for ep in range(1, WARMUP_EPOCHS + 1):
        tr_loss, tr_acc = train_one_epoch(model, tr_loader, criterion, opt_s1, scaler, device)
        val_loss, val_m, _, _, probs_arr = evaluate_model(model, va_loader, criterion, device)
        if not math.isfinite(tr_loss) or not math.isfinite(val_loss):
            raise RuntimeError(f"Sonlu olmayan kayıp (NaN/Inf) tespit edildi: {verbose_prefix} ep={ep}")
        improved = (val_m["secim_skoru"] > best_score + 1e-6) or (
            abs(val_m["secim_skoru"] - best_score) <= 1e-6 and val_loss < best_val_loss
        )
        if improved:
            best_score = val_m["secim_skoru"]
            best_val_loss = val_loss
            best_epoch = ep
            best_train_acc = tr_acc
            best_metrics = val_m
            best_probs = probs_arr
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Aşama 2: İnce Ayar
    param_groups = get_param_groups(model, arch, hp)
    opt_s2 = torch.optim.AdamW(param_groups, weight_decay=hp["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s2, T_max=FINETUNE_EPOCHS, eta_min=1e-6)

    no_imp = 0
    for ft_ep in range(1, FINETUNE_EPOCHS + 1):
        ep = WARMUP_EPOCHS + ft_ep
        tr_loss, tr_acc = train_one_epoch(model, tr_loader, criterion, opt_s2, scaler, device)
        val_loss, val_m, _, _, probs_arr = evaluate_model(model, va_loader, criterion, device)
        scheduler.step()
        if not math.isfinite(tr_loss) or not math.isfinite(val_loss):
            raise RuntimeError(f"Sonlu olmayan kayıp (NaN/Inf) tespit edildi: {verbose_prefix} ep={ep}")

        improved = (val_m["secim_skoru"] > best_score + 1e-6) or (
            abs(val_m["secim_skoru"] - best_score) <= 1e-6 and val_loss < best_val_loss
        )
        if improved:
            best_score = val_m["secim_skoru"]
            best_val_loss = val_loss
            best_epoch = ep
            best_train_acc = tr_acc
            best_metrics = val_m
            best_probs = probs_arr
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= EARLY_STOP_PATIENCE:
                break

    elapsed = time.perf_counter() - t_start
    print(
        f"  {verbose_prefix} | EnİyiEp={best_epoch:02d} | ValLoss={best_val_loss:.4f} | "
        f"Acc=%{best_metrics['accuracy']*100:.1f} Sens=%{best_metrics['sensitivity']*100:.1f} "
        f"Spec=%{best_metrics['specificity']*100:.1f} BalAcc=%{best_metrics['balanced_accuracy']*100:.1f} "
        f"MacroF1=%{best_metrics['macro_f1']*100:.1f} Skor={best_score:.4f} ({elapsed:.1f}s)"
    )

    # Bellek temizliği
    del model, opt_s1, opt_s2, scheduler, scaler
    torch.cuda.empty_cache()

    return {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_train_acc": best_train_acc,
        "metrics": best_metrics,
        "probs": best_probs,
        "state_dict": best_state,
        "sure_sn": elapsed,
    }


def plot_hp_search(df_hp: pd.DataFrame, best_hp_name: str, out_path: Path) -> None:
    """Hiperparametre optimizasyonu karşılaştırmasını 1x2 temiz figür olarak kaydeder."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.8), dpi=300)

    short_labels = ["HP1\nTemel", "HP2\nDengeli", "HP3\nYumuşak"]
    x = np.arange(len(df_hp))
    metrics_spec = [
        ("accuracy", "Doğruluk", "#2980b9"),
        ("sensitivity", "Duyarlılık", "#8e44ad"),
        ("specificity", "Özgüllük", "#16a085"),
        ("macro_f1", "Macro-F1", "#e67e22"),
        ("balanced_accuracy", "Dengeli Doğ.", "#c0392b"),
    ]
    w = 0.155
    for idx_m, (col, lbl, color) in enumerate(metrics_spec):
        vals = df_hp[col].to_numpy() * 100.0
        offset = (idx_m - 2) * w
        bars = ax1.bar(x + offset, vals, w, label=lbl, color=color)
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(
        [f"{sl}\n{'★ SEÇİLDİ' if n == best_hp_name else ''}" for sl, n in zip(short_labels, df_hp["hp_adi"])],
        fontsize=9.2,
        fontweight="bold",
    )
    ax1.set_ylabel("Skor (%)", fontsize=10)
    ax1.set_ylim(0, 118)
    ax1.set_title("Hiperparametre Konfigürasyonları (Kat-1 Doğrulama)", fontsize=11.3, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.0, ncol=2)

    # Sağ Panel: Aşırı öğrenme kontrolü (Eğitim Doğruluğu vs Doğrulama Doğruluğu) + Val Loss notu
    w2 = 0.32
    tr_vals = df_hp["en_iyi_train_acc"].to_numpy() * 100.0
    va_vals = df_hp["accuracy"].to_numpy() * 100.0
    b_tr = ax2.bar(x - w2 / 2, tr_vals, w2, label="Eğitim Doğruluğu (%)", color="#34495e")
    b_va = ax2.bar(x + w2 / 2, va_vals, w2, label="Doğrulama Doğruluğu (%)", color="#27ae60")
    for i in range(len(df_hp)):
        ax2.text(x[i] - w2 / 2, tr_vals[i] + 1.8, f"%{tr_vals[i]:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax2.text(x[i] + w2 / 2, va_vals[i] + 1.8, f"%{va_vals[i]:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        gap = tr_vals[i] - va_vals[i]
        vloss = df_hp.iloc[i]["val_loss"]
        ax2.text(
            x[i],
            max(tr_vals[i], va_vals[i]) + 11.5,
            f"Fark: {gap:+.1f}p | ValLoss: {vloss:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#f8f9fa", edgecolor="#bdc3c7"),
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Doğruluk (%)", fontsize=10)
    ax2.set_ylim(0, 118)
    ax2.set_title("Aşırı Öğrenme (Genelleme Farkı) Kontrolü", fontsize=11.3, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("7. Hafta (İP 4.1): Sistematik Hiperparametre Optimizasyonu (EfficientNet-B0)", fontsize=13.2, fontweight="bold", y=1.02)
    fig.subplots_adjust(wspace=0.25)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_kfold_summary(df_folds: pd.DataFrame, oof_cm: np.ndarray, best_arch_label: str, best_hp_name: str, out_path: Path) -> None:
    """5-katlı çapraz doğrulama Ortalama ± Std, kat kararlılığı ve OOF karışıklık matrisini kaydeder."""
    fig = plt.figure(figsize=(16.5, 9.8), dpi=300)
    gs = GridSpec(2, 6, figure=fig, height_ratios=[1.12, 1.0], hspace=0.48, wspace=0.42)

    # Üst Panel: Ortalama ± Std
    ax_top = fig.add_subplot(gs[0, 0:6])
    metric_cols = ["accuracy", "sensitivity", "specificity", "precision", "macro_f1", "balanced_accuracy"]
    metric_labels = ["Doğruluk\n(Accuracy)", "Duyarlılık\n(Sensitivity)", "Özgüllük\n(Specificity)", "Kesinlik\n(Precision)", "Macro-F1", "Dengeli\nDoğruluk"]

    df_res = df_folds[df_folds["model"] == "resnet50"]
    df_eff = df_folds[df_folds["model"] == "efficientnet_b0"]

    r_mean = [df_res[c].mean() * 100.0 for c in metric_cols]
    r_std = [df_res[c].std(ddof=1) * 100.0 for c in metric_cols]
    e_mean = [df_eff[c].mean() * 100.0 for c in metric_cols]
    e_std = [df_eff[c].std(ddof=1) * 100.0 for c in metric_cols]

    x = np.arange(len(metric_labels))
    w = 0.34
    ax_top.bar(x - w / 2, r_mean, w, yerr=r_std, capsize=4, label="ResNet-50 (Optimize, 5-Kat)", color="#2c3e50", error_kw={"elinewidth": 1.3})
    ax_top.bar(x + w / 2, e_mean, w, yerr=e_std, capsize=4, label="EfficientNet-B0 (Optimize, 5-Kat)", color="#16a085", error_kw={"elinewidth": 1.3})
    ax_top.axhline(85.0, color="#c0392b", linestyle="--", linewidth=1.8, label="Proje Hedefi (%85)")

    for i in range(len(metric_labels)):
        ax_top.text(x[i] - w / 2, r_mean[i] + r_std[i] + 2.0, f"{r_mean[i]:.1f}±{r_std[i]:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#2c3e50")
        ax_top.text(x[i] + w / 2, e_mean[i] + e_std[i] + 2.0, f"{e_mean[i]:.1f}±{e_std[i]:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0e6251")

    ax_top.set_xticks(x)
    ax_top.set_xticklabels(metric_labels, fontsize=9.6, fontweight="bold")
    ax_top.set_ylabel("Skor (%)", fontsize=10)
    ax_top.set_ylim(0, 118)
    ax_top.set_title(f"5-Katlı Grup-Duyarlı Çapraz Doğrulama (Ortalama ± Std | Seçilen HP: {best_hp_name})", fontsize=11.5, fontweight="bold", pad=10)
    ax_top.grid(axis="y", linestyle="--", alpha=0.35)
    ax_top.legend(loc="upper right", fontsize=8.8)

    # Alt Sol: Kat Bazlı Doğruluk ve Dengeli Doğruluk
    ax_fl = fig.add_subplot(gs[1, 0:3])
    folds = df_res["kat"].to_numpy()
    ax_fl.plot(folds, df_res["accuracy"] * 100.0, marker="o", linewidth=2.0, color="#2c3e50", label="ResNet-50 Doğruluk (%)")
    ax_fl.plot(folds, df_res["balanced_accuracy"] * 100.0, marker="o", linestyle="--", linewidth=1.8, color="#5d6d7e", label="ResNet-50 Dengeli Doğ. (%)")
    ax_fl.plot(folds, df_eff["accuracy"] * 100.0, marker="s", linewidth=2.0, color="#16a085", label="EfficientNet-B0 Doğruluk (%)")
    ax_fl.plot(folds, df_eff["balanced_accuracy"] * 100.0, marker="s", linestyle="--", linewidth=1.8, color="#48c9b0", label="EfficientNet-B0 Dengeli Doğ. (%)")
    ax_fl.axhline(85.0, color="#c0392b", linestyle=":", linewidth=1.4, label="Hedef (%85)")
    ax_fl.set_xticks(folds)
    ax_fl.set_xticklabels([f"Kat {k}" for k in folds], fontsize=9.5, fontweight="bold")
    ax_fl.set_ylabel("Başarım (%)", fontsize=10)
    ax_fl.set_ylim(25, 100)
    ax_fl.set_title("Katlar Arası Kararlılık (Kat 1–5)", fontsize=11.2, fontweight="bold", pad=10)
    ax_fl.grid(True, linestyle="--", alpha=0.35)
    ax_fl.legend(loc="lower right", fontsize=8.0)

    # Alt Sağ: OOF Toplam Karışıklık Matrisi (n = 1.334)
    ax_cm = fig.add_subplot(gs[1, 3:6])
    cm = oof_cm.astype(float)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm * 100.0, row_sums, out=np.zeros_like(cm, dtype=float), where=(row_sums > 0))
    im = ax_cm.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
    tlabels = ["Normal / Benign\n(Kod=0)", "Malignant\n(Kod=1)"]
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(tlabels, fontsize=9.5, fontweight="bold")
    ax_cm.set_yticklabels(tlabels, fontsize=9.5, fontweight="bold")
    ax_cm.set_xlabel("OOF Tahmin", fontsize=10, fontweight="bold", labelpad=6)
    ax_cm.set_ylabel("Gerçek Etiket", fontsize=10, fontweight="bold", labelpad=6)
    ax_cm.set_title(f"OOF Toplam Karışıklık Matrisi (n=1.334)\nEn İyi Ortalama Model: {best_arch_label}", fontsize=10.8, fontweight="bold", pad=8)

    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh else "#1c2833"
            ax_cm.text(j, i, f"{int(cm[i, j])}\n(%{cm_pct[i, j]:.1f})", ha="center", va="center", color=color, fontsize=11.5, fontweight="bold")

    fig.suptitle("7. Hafta (İP 4.1): 5-Katlı Grup-Duyarlı Çapraz Doğrulama Sonuç Raporu", fontsize=13.5, fontweight="bold", y=0.98)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    if not SPLIT_CSV.exists():
        print(f"[!] HATA: {SPLIT_CSV} bulunamadı.")
        raise SystemExit(1)
    if not torch.cuda.is_available():
        print("[!] HATA: CUDA GPU kullanılamıyor.")
        raise SystemExit(1)

    set_seed(RANDOM_SEED)
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    total_start = time.perf_counter()

    print("=" * 76)
    print(" 7. HAFTA (İP 4.1) - HİPERPARAMETRE OPTİMİZASYONU VE 5-KATLI DOĞRULAMA")
    print("=" * 76)
    print(f"[*] Donanım : {gpu_name} (CUDA {torch.version.cuda} | PyTorch {torch.__version__})")

    df = pd.read_csv(SPLIT_CSV).reset_index(drop=True)
    assert len(df) == 1334, f"Beklenen 1334 temiz görüntü, bulunan: {len(df)}"
    print(f"[*] {len(df)} adet 224x224 ön işlenmiş görüntü RAM'e yükleniyor...")
    images = [read_gray_safe(p) for p in df["on_islenmis_yol"]]
    labels = df["sinif_kodu"].astype(int).to_numpy()
    groups = df["grup_id"].to_numpy()
    md5s = df["ham_md5_hash"].to_numpy()

    # Grup-duyarlı 5-katlı bölünme ve sızıntı doğrulaması
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    splits = list(sgkf.split(np.zeros(len(df)), labels, groups))
    for k, (tr_idx, va_idx) in enumerate(splits, start=1):
        assert len(set(groups[tr_idx]) & set(groups[va_idx])) == 0, f"Kat {k} grup_id sızıntısı!"
        assert len(set(md5s[tr_idx]) & set(md5s[va_idx])) == 0, f"Kat {k} MD5 sızıntısı!"
    print("[*] 5-katlı StratifiedGroupKFold doğrulandı -> Tüm katlarda grup_id ve MD5 sızıntısı = 0")

    # ------------------------------------------------------------------
    # BÖLÜM 1: Hiperparametre Optimizasyonu (Kat-1, EfficientNet-B0)
    # ------------------------------------------------------------------
    print("\n--- BÖLÜM 1: Hiperparametre Optimizasyonu (Kat-1 | EfficientNet-B0) ---")
    tr_f1, va_f1 = splits[0]
    hp_rows = []
    best_hp = None
    best_hp_score = -1.0
    best_hp_loss = float("inf")

    for idx_hp, hp in enumerate(HP_CANDIDATES, start=1):
        res = train_single_fold(
            arch="efficientnet_b0",
            hp=hp,
            images=images,
            labels=labels,
            tr_idx=tr_f1,
            va_idx=va_f1,
            device=device,
            seed=RANDOM_SEED + idx_hp,
            verbose_prefix=f"[{hp['hp_adi']:<22}]",
        )
        m = res["metrics"]
        row = {
            "hp_adi": hp["hp_adi"],
            "weight_mode": hp["weight_mode"],
            "dropout": hp["dropout"],
            "weight_decay": hp["weight_decay"],
            "lr_late": hp["lr_late"],
            "lr_head": hp["lr_head"],
            "label_smoothing": hp["label_smoothing"],
            "unfreeze": hp["unfreeze"],
            "en_iyi_epoch": res["best_epoch"],
            "en_iyi_train_acc": round(res["best_train_acc"], 5),
            "val_loss": round(res["best_val_loss"], 5),
            "accuracy": round(m["accuracy"], 5),
            "sensitivity": round(m["sensitivity"], 5),
            "specificity": round(m["specificity"], 5),
            "precision": round(m["precision"], 5),
            "f1_malignant": round(m["f1_malignant"], 5),
            "macro_f1": round(m["macro_f1"], 5),
            "balanced_accuracy": round(m["balanced_accuracy"], 5),
            "secim_skoru": round(m["secim_skoru"], 5),
            "sure_sn": round(res["sure_sn"], 2),
        }
        hp_rows.append(row)

        if (m["secim_skoru"] > best_hp_score + 1e-6) or (
            abs(m["secim_skoru"] - best_hp_score) <= 1e-6 and res["best_val_loss"] < best_hp_loss
        ):
            best_hp_score = m["secim_skoru"]
            best_hp_loss = res["best_val_loss"]
            best_hp = hp

    df_hp = pd.DataFrame(hp_rows)
    hp_csv = OUTPUT_DIR / "hafta7_hiperparametre_arama.csv"
    df_hp.to_csv(hp_csv, index=False, encoding="utf-8-sig")
    print(f"[*] Seçilen en iyi konfigürasyon: {best_hp['hp_adi']} (Seçim Skoru={best_hp_score:.4f})")

    # ------------------------------------------------------------------
    # BÖLÜM 2: 5-Katlı Grup-Duyarlı Çapraz Doğrulama (ResNet-50 & EfficientNet-B0)
    # ------------------------------------------------------------------
    print(f"\n--- BÖLÜM 2: 5-Katlı Çapraz Doğrulama (HP: {best_hp['hp_adi']}) ---")
    fold_rows = []
    oof_probs = {
        "resnet50": np.zeros((len(df), 2), dtype=np.float64),
        "efficientnet_b0": np.zeros((len(df), 2), dtype=np.float64),
    }
    oof_folds = np.zeros(len(df), dtype=int)
    best_fold_ckpt = {"resnet50": (-1.0, None, 0), "efficientnet_b0": (-1.0, None, 0)}

    for arch, arch_label in [("resnet50", "ResNet-50"), ("efficientnet_b0", "EfficientNet-B0")]:
        print(f"\n[*] Mimari: {arch_label}")
        for fold_num, (tr_idx, va_idx) in enumerate(splits, start=1):
            res = train_single_fold(
                arch=arch,
                hp=best_hp,
                images=images,
                labels=labels,
                tr_idx=tr_idx,
                va_idx=va_idx,
                device=device,
                seed=RANDOM_SEED + fold_num * 10 + (0 if arch == "resnet50" else 5),
                verbose_prefix=f"[{arch_label:<15} | Kat {fold_num}/5]",
            )
            m = res["metrics"]
            oof_probs[arch][va_idx] = res["probs"]
            oof_folds[va_idx] = fold_num

            fold_rows.append(
                {
                    "model": arch,
                    "model_adi": arch_label,
                    "kat": fold_num,
                    "egitim_sayisi": len(tr_idx),
                    "dogrulama_sayisi": len(va_idx),
                    "en_iyi_epoch": res["best_epoch"],
                    "val_loss": round(res["best_val_loss"], 5),
                    "accuracy": round(m["accuracy"], 5),
                    "sensitivity": round(m["sensitivity"], 5),
                    "specificity": round(m["specificity"], 5),
                    "precision": round(m["precision"], 5),
                    "f1_malignant": round(m["f1_malignant"], 5),
                    "macro_f1": round(m["macro_f1"], 5),
                    "balanced_accuracy": round(m["balanced_accuracy"], 5),
                    "secim_skoru": round(m["secim_skoru"], 5),
                    "tn": m["tn"],
                    "fp": m["fp"],
                    "fn": m["fn"],
                    "tp": m["tp"],
                    "sure_sn": round(res["sure_sn"], 2),
                }
            )

            if m["secim_skoru"] > best_fold_ckpt[arch][0]:
                best_fold_ckpt[arch] = (m["secim_skoru"], res["state_dict"], fold_num)

        ckpt_path = OUTPUT_DIR / f"en_iyi_{arch}_kfold.pth"
        torch.save(
            {
                "model_name": arch,
                "hyperparams": best_hp,
                "best_fold": best_fold_ckpt[arch][2],
                "best_fold_secim_skoru": best_fold_ckpt[arch][0],
                "class_to_idx": {"normal_benign": 0, "malignant": 1},
                "state_dict": best_fold_ckpt[arch][1],
            },
            ckpt_path,
        )

    df_folds = pd.DataFrame(fold_rows)
    folds_csv = OUTPUT_DIR / "hafta7_kfold_detay.csv"
    df_folds.to_csv(folds_csv, index=False, encoding="utf-8-sig")

    # OOF Tahminleri CSV (8. hafta ROC ve t-testi için temiz veri kaynağı)
    res_oof_pred = np.argmax(oof_probs["resnet50"], axis=1)
    eff_oof_pred = np.argmax(oof_probs["efficientnet_b0"], axis=1)
    df_oof = pd.DataFrame(
        {
            "temiz_id": df["temiz_id"],
            "grup_id": df["grup_id"],
            "dosya_adi": df["dosya_adi"],
            "kat": oof_folds,
            "gercek_sinif": df["sinif"],
            "gercek_kod": labels,
            "resnet50_olasilik_malignant": np.round(oof_probs["resnet50"][:, 1], 6),
            "resnet50_tahmin_kod": res_oof_pred,
            "efficientnet_b0_olasilik_malignant": np.round(oof_probs["efficientnet_b0"][:, 1], 6),
            "efficientnet_b0_tahmin_kod": eff_oof_pred,
        }
    )
    oof_csv = OUTPUT_DIR / "hafta7_oof_tahminleri.csv"
    df_oof.to_csv(oof_csv, index=False, encoding="utf-8-sig")

    # Özet İstatistikler (Ortalama ± Std + OOF toplam metrikler)
    summary_models = {}
    for arch, arch_label in [("resnet50", "ResNet-50"), ("efficientnet_b0", "EfficientNet-B0")]:
        sub = df_folds[df_folds["model"] == arch]
        oof_pred = np.argmax(oof_probs[arch], axis=1)
        oof_m = compute_metrics_dict(labels, oof_pred)
        summary_models[arch] = {
            "model_adi": arch_label,
            "en_iyi_kat": int(best_fold_ckpt[arch][2]),
            "ort_std": {
                col: {
                    "ort": round(float(sub[col].mean()), 5),
                    "std": round(float(sub[col].std(ddof=1)), 5),
                }
                for col in ["accuracy", "sensitivity", "specificity", "precision", "f1_malignant", "macro_f1", "balanced_accuracy", "secim_skoru", "val_loss"]
            },
            "oof_toplam_metrikler": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in oof_m.items()},
        }

    best_arch = max(
        ["resnet50", "efficientnet_b0"],
        key=lambda a: summary_models[a]["ort_std"]["secim_skoru"]["ort"],
    )
    best_arch_label = summary_models[best_arch]["model_adi"]
    best_oof_m = summary_models[best_arch]["oof_toplam_metrikler"]
    best_oof_cm = np.array([[best_oof_m["tn"], best_oof_m["fp"]], [best_oof_m["fn"], best_oof_m["tp"]]])

    total_sec = time.perf_counter() - total_start
    ozet_json = {
        "gpu": gpu_name,
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "toplam_sure_sn": round(total_sec, 2),
        "n_folds": N_FOLDS,
        "toplam_goruntu": len(df),
        "secilen_hiperparametre": best_hp,
        "en_iyi_ortalama_model": best_arch,
        "modeller": summary_models,
    }
    json_out = OUTPUT_DIR / "hafta7_kfold_ozet.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(ozet_json, f, ensure_ascii=False, indent=2)

    # Grafikler
    hp_png = OUTPUT_DIR / "hafta7_hiperparametre_optimizasyonu.png"
    kfold_png = OUTPUT_DIR / "hafta7_kfold_sonuclari.png"
    plot_hp_search(df_hp, best_hp["hp_adi"], hp_png)
    plot_kfold_summary(df_folds, best_oof_cm, best_arch_label, best_hp["hp_adi"], kfold_png)

    # Terminal Özeti
    print("\n" + "=" * 76)
    print(" 7. HAFTA 5-KATLI ÇAPRAZ DOĞRULAMA ÖZETİ (Ortalama ± Std)")
    print("=" * 76)
    for arch in ("resnet50", "efficientnet_b0"):
        s = summary_models[arch]["ort_std"]
        om = summary_models[arch]["oof_toplam_metrikler"]
        print(f"[*] {summary_models[arch]['model_adi']}:")
        print(f"    Doğruluk (Acc)       : %{s['accuracy']['ort']*100:.2f} ± {s['accuracy']['std']*100:.2f}")
        print(f"    Duyarlılık (Sens)    : %{s['sensitivity']['ort']*100:.2f} ± {s['sensitivity']['std']*100:.2f}")
        print(f"    Özgüllük (Spec)      : %{s['specificity']['ort']*100:.2f} ± {s['specificity']['std']*100:.2f}")
        print(f"    Dengeli Doğruluk     : %{s['balanced_accuracy']['ort']*100:.2f} ± {s['balanced_accuracy']['std']*100:.2f}")
        print(f"    Macro-F1             : %{s['macro_f1']['ort']*100:.2f} ± {s['macro_f1']['std']*100:.2f}")
        print(f"    OOF Karışıklık       : TN={om['tn']}, FP={om['fp']}, FN={om['fn']}, TP={om['tp']}")
    print(f"[*] En iyi ortalama model: {best_arch_label} | Toplam Süre: {total_sec:.1f} sn")
    print(f"[+] Çıktılar             : {hp_csv.name}, {folds_csv.name}, {oof_csv.name}, {json_out.name}")
    print(f"[+] Grafikler            : {hp_png.name}, {kfold_png.name}")
    print("=" * 76)

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
