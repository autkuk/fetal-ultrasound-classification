import argparse
import json
import random
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

# Varsayılan olarak pencere açmadan arka planda PNG üret; --show verilirse ekranda göster
parser = argparse.ArgumentParser(description="8. Hafta (İP 4.2) - ROC Eğrisi, t-Testi ve Grad-CAM Analizleri")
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
WEEK3_CSV = BASE_DIR / "outputs" / "hafta3" / "hafta3_on_isleme_tablosu.csv"
WEEK5_PREDS_CSV = BASE_DIR / "outputs" / "hafta5" / "hafta5_test_tahminleri.csv"
WEEK6_PREDS_CSV = BASE_DIR / "outputs" / "hafta6" / "hafta6_test_tahminleri.csv"
WEEK7_OOF_CSV = BASE_DIR / "outputs" / "hafta7" / "hafta7_oof_tahminleri.csv"
WEEK7_FOLDS_CSV = BASE_DIR / "outputs" / "hafta7" / "hafta7_kfold_detay.csv"
RESNET_CKPT = BASE_DIR / "outputs" / "hafta7" / "en_iyi_resnet50_kfold.pth"
EFF_CKPT = BASE_DIR / "outputs" / "hafta7" / "en_iyi_efficientnet_b0_kfold.pth"
OUTPUT_DIR = BASE_DIR / "outputs" / "hafta8"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
N_BOOTSTRAP = 1000
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_gray_safe(filepath: str | Path) -> np.ndarray:
    """Türkçe karakter veya boşluk içeren Windows yollarında güvenli gri tonlamalı okuma."""
    data = np.fromfile(str(filepath), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Görüntü okunamadı: {filepath}")
    return img


def compute_roc_with_bootstrap(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = N_BOOTSTRAP, seed: int = RANDOM_SEED) -> dict:
    """ROC eğrisi, AUC, katmanlı bootstrap %95 güven aralığı ve Youden-J optimal eşiğini hesaplar."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    auc = float(roc_auc_score(y_true, y_prob))

    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    opt_th = float(thresholds[best_idx])
    opt_tpr = float(tpr[best_idx])
    opt_fpr = float(fpr[best_idx])
    opt_spec = 1.0 - opt_fpr
    opt_bal_acc = 0.5 * (opt_tpr + opt_spec)

    # Katmanlı Bootstrap %95 GA
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    boot_aucs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        s_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([s_pos, s_neg])
        boot_aucs[b] = roc_auc_score(y_true[idx], y_prob[idx])
    ci_low, ci_high = [float(x) for x in np.percentile(boot_aucs, [2.5, 97.5])]

    return {
        "fpr": fpr,
        "tpr": tpr,
        "auc": auc,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "youden_j": float(j_scores[best_idx]),
        "opt_threshold": opt_th,
        "opt_sensitivity": opt_tpr,
        "opt_specificity": opt_spec,
        "opt_fpr": opt_fpr,
        "opt_balanced_accuracy": opt_bal_acc,
    }


def load_model_from_ckpt(ckpt_path: Path, device: torch.device) -> tuple[nn.Module, str, dict]:
    """7. haftada kaydedilen en iyi kat ağırlığını güvenli biçimde yükler."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_name = ckpt["model_name"]
    hp = ckpt.get("hyperparams", {})
    dropout = float(hp.get("dropout", 0.4))

    if model_name == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(model.fc.in_features, 2))
    elif model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(model.classifier[1].in_features, 2))
    else:
        raise ValueError(f"Desteklenmeyen model adı: {model_name}")

    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, model_name, ckpt


class GradCAM:
    """Saf PyTorch forward/backward hook tabanlı Grad-CAM ısı haritası üreticisi."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        self._fh = target_layer.register_forward_hook(self._save_activation)
        self._bh = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor: torch.Tensor, target_class: int) -> tuple[np.ndarray, np.ndarray]:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        probs = torch.softmax(logits.detach().float(), dim=1).cpu().numpy()[0]

        score = logits[0, target_class]
        score.backward()

        # Global average pooling of gradients -> kanal ağırlıkları
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()

        c_min, c_max = float(cam_np.min()), float(cam_np.max())
        if c_max > c_min:
            cam_norm = (cam_np - c_min) / (c_max - c_min)
        else:
            cam_norm = np.zeros_like(cam_np, dtype=np.float32)
        return cam_norm.astype(np.float32), probs

    def remove(self):
        self._fh.remove()
        self._bh.remove()


def make_gradcam_overlay(gray_img: np.ndarray, cam_norm: np.ndarray) -> np.ndarray:
    """Gri tonlamalı görüntünün üzerine COLORMAP_JET ısı haritasını dengeli biçimde bindirir (RGB)."""
    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_norm), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    base_rgb = np.stack([gray_img, gray_img, gray_img], axis=-1).astype(np.float32)
    overlay = np.clip(0.55 * base_rgb + 0.45 * heatmap_rgb, 0, 255).astype(np.uint8)
    return overlay


def compute_active_focus_pct(gray_img: np.ndarray, cam_norm: np.ndarray) -> float:
    """Grad-CAM enerjisinin aktif ultrason bölgesine (piksel > 0) düşen yüzdesini döndürür."""
    total = float(cam_norm.sum())
    if total <= 0.0:
        return 0.0
    active_mask = (gray_img > 0).astype(np.float32)
    return float(100.0 * (cam_norm * active_mask).sum() / total)


def plot_roc_analysis(oof_res: dict, oof_eff: dict, test_res: dict, test_eff: dict, out_path: Path) -> None:
    """5-katlı OOF ve kilitli test ROC eğrilerini Youden-J noktalarıyla 1x2 figür olarak kaydeder."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 6.1), dpi=300)

    panels = [
        (
            ax1,
            "5-Katlı OOF ROC Eğrisi (n=1.334 | 7. Hafta)",
            [
                ("ResNet-50", oof_res, "#2c3e50"),
                ("EfficientNet-B0", oof_eff, "#16a085"),
            ],
        ),
        (
            ax2,
            "Kilitli Test ROC Eğrisi (n=267 | 5–6. Hafta)",
            [
                ("ResNet-50", test_res, "#2c3e50"),
                ("EfficientNet-B0", test_eff, "#16a085"),
            ],
        ),
    ]

    for ax, title, specs in panels:
        ax.plot([0, 1], [0, 1], color="#95a5a6", linestyle="--", linewidth=1.6, label="Rastgele Sınıflandırıcı (AUC=0.500)")
        for lbl, info, color in specs:
            ax.plot(
                info["fpr"],
                info["tpr"],
                color=color,
                linewidth=2.3,
                label=f"{lbl}: AUC={info['auc']:.3f} (%95 GA: {info['ci_low']:.3f}–{info['ci_high']:.3f})",
            )
            ax.scatter(
                [info["opt_fpr"]],
                [info["opt_sensitivity"]],
                color=color,
                s=70,
                zorder=5,
                edgecolors="white",
                linewidths=1.2,
                label=f"  Youden-J ({lbl[:6]}): eşik={info['opt_threshold']:.2f}, J={info['youden_j']:.3f}",
            )
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("Yanlış Pozitif Oranı (1 − Özgüllük / FPR)", fontsize=10)
        ax.set_ylabel("Doğru Pozitif Oranı (Duyarlılık / TPR)", fontsize=10)
        ax.set_title(title, fontsize=11.4, fontweight="bold", pad=10)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=7.9, frameon=True)

    fig.suptitle("8. Hafta (İP 4.2): ROC Eğrisi, AUC (%95 Bootstrap GA) ve Youden-J Eşik Analizi", fontsize=13.2, fontweight="bold", y=1.02)
    fig.subplots_adjust(wspace=0.22)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ttest_analysis(df_paired: pd.DataFrame, df_oof: pd.DataFrame, welch_res_info: dict, welch_eff_info: dict, out_path: Path) -> None:
    """Eşleştirilmiş model t-testi farklarını ve Normal vs. Anomali_Var olasılık dağılımlarını kaydeder."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.9), dpi=300)

    # Sol: 5-katlı Eşleştirilmiş Model Farkları (ResNet-50 - EfficientNet-B0, yüzde puan)
    metric_label_map = {
        "accuracy": "Doğruluk",
        "sensitivity": "Duyarlılık",
        "specificity": "Özgüllük",
        "macro_f1": "Macro-F1",
        "balanced_accuracy": "Dengeli Doğ.",
        "fold_auc": "Kat ROC-AUC",
    }
    labels = [metric_label_map[m] for m in df_paired["metrik"]]
    diffs_pp = df_paired["fark_ort"].to_numpy() * 100.0
    p_vals = df_paired["p_degeri"].to_numpy()
    colors = ["#c0392b" if p < 0.05 else "#5d6d7e" for p in p_vals]
    y = np.arange(len(labels))

    bars = ax1.barh(y, diffs_pp, height=0.55, color=colors)
    ax1.axvline(0.0, color="#1c2833", linewidth=1.2)
    max_abs = max(float(np.max(np.abs(diffs_pp))), 2.5)
    ax1.set_xlim(-max_abs * 1.9, max_abs * 2.1)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlabel("Ortalama Fark: ResNet-50 − EfficientNet-B0 (yüzde puan)", fontsize=9.6)
    ax1.set_title("Eşleştirilmiş t-Testi (5 Kat, df=4)\nKırmızı: p < 0.05 (Anlamlı) | Gri: p ≥ 0.05", fontsize=11.0, fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, d_val, p_val in zip(bars, diffs_pp, p_vals):
        offset = max_abs * 0.08 if d_val >= 0 else -max_abs * 0.08
        ha = "left" if d_val >= 0 else "right"
        ax1.text(d_val + offset, bar.get_y() + bar.get_height() / 2, f"{d_val:+.2f}p (p={p_val:.3f})", va="center", ha=ha, fontsize=8.4, fontweight="bold")

    # Sağ: Normal_Benign vs. Anomali_Var OOF Malignant Olasılığı (Welch t-testi)
    y_true = df_oof["gercek_kod"].to_numpy()
    res_nb = df_oof.loc[y_true == 0, "resnet50_olasilik_malignant"].to_numpy()
    res_mal = df_oof.loc[y_true == 1, "resnet50_olasilik_malignant"].to_numpy()
    eff_nb = df_oof.loc[y_true == 0, "efficientnet_b0_olasilik_malignant"].to_numpy()
    eff_mal = df_oof.loc[y_true == 1, "efficientnet_b0_olasilik_malignant"].to_numpy()

    box_data = [res_nb, res_mal, eff_nb, eff_mal]
    box_labels = ["ResNet-50\nNormal_Benign\n(n=335)", "ResNet-50\nAnomali_Var\n(n=999)", "EfficientNet-B0\nNormal_Benign\n(n=335)", "EfficientNet-B0\nAnomali_Var\n(n=999)"]
    box_colors = ["#16a085", "#2c3e50", "#48c9b0", "#5d6d7e"]

    bp = ax2.boxplot(box_data, tick_labels=box_labels, patch_artist=True, widths=0.52, medianprops=dict(color="#f1c40f", linewidth=2.0))
    for patch, col in zip(bp["boxes"], box_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.82)

    ax2.axhline(0.50, color="#c0392b", linestyle="--", linewidth=1.4, label="Varsayılan Eşik (0.50)")
    ax2.set_ylabel("OOF Tahmin Olasılığı: P(Malignant)", fontsize=10)
    ax2.set_ylim(0.05, 1.16)
    ax2.set_title("İki Gruplu Welch t-Testi: OOF Olasılık Dağılımları", fontsize=11.0, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.4)
    ax2.text(
        0.50,
        0.96,
        f"ResNet-50: t={welch_res_info['t_istatistigi']:.2f}, p={welch_res_info['p_degeri']:.4f} | "
        f"EfficientNet-B0: t={welch_eff_info['t_istatistigi']:.2f}, p={welch_eff_info['p_degeri']:.4f}",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f9fa", edgecolor="#bdc3c7"),
    )

    fig.suptitle("8. Hafta (İP 4.2): İstatistiksel t-Testi Analizleri (Model ve Sınıf Grupları)", fontsize=13.2, fontweight="bold", y=1.02)
    fig.subplots_adjust(wspace=0.25)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_gradcam_grid(grid_items: list[dict], out_path: Path) -> None:
    """TP, TN, FP, FN için 4x3 Grad-CAM karşılaştırma tablosunu kaydeder."""
    fig, axes = plt.subplots(4, 3, figsize=(13.5, 15.8), dpi=300)

    col_titles = [
        "Ön İşlenmiş Ultrason (224×224)",
        "ResNet-50 Grad-CAM (layer4[-1])",
        "EfficientNet-B0 Grad-CAM (features[-1])",
    ]

    for r_idx, item in enumerate(grid_items):
        # Sütun 1: Orijinal ön işlenmiş
        axes[r_idx, 0].imshow(item["gray"], cmap="gray", vmin=0, vmax=255)
        axes[r_idx, 0].set_title(
            f"[{item['kategori']}] {item['temiz_id']} | Gerçek: {item['gercek_sinif']}\n({item['dosya_adi']})",
            fontsize=8.8,
            fontweight="bold",
            pad=7,
        )
        axes[r_idx, 0].axis("off")

        # Sütun 2: ResNet-50 Grad-CAM
        axes[r_idx, 1].imshow(item["res_overlay"])
        axes[r_idx, 1].set_title(
            f"Tahmin: {item['res_pred_label']} | P(Mal)=%{item['res_prob']*100:.1f}\nAktif Alan Odak: %{item['res_focus']:.1f}",
            fontsize=8.8,
            fontweight="bold",
            pad=7,
        )
        axes[r_idx, 1].axis("off")

        # Sütun 3: EfficientNet-B0 Grad-CAM
        axes[r_idx, 2].imshow(item["eff_overlay"])
        axes[r_idx, 2].set_title(
            f"Tahmin: {item['eff_pred_label']} | P(Mal)=%{item['eff_prob']*100:.1f}\nAktif Alan Odak: %{item['eff_focus']:.1f}",
            fontsize=8.8,
            fontweight="bold",
            pad=7,
        )
        axes[r_idx, 2].axis("off")

        if r_idx == 0:
            for c_idx in range(3):
                axes[0, c_idx].text(
                    0.5,
                    1.22,
                    col_titles[c_idx],
                    transform=axes[0, c_idx].transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=10.5,
                    fontweight="bold",
                )

    fig.suptitle(
        "8. Hafta (İP 4.2): ResNet-50 ve EfficientNet-B0 Grad-CAM Açıklanabilirlik Karşılaştırması (TP / TN / FP / FN)",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(hspace=0.34, wspace=0.12, top=0.915)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    required = [WEEK3_CSV, WEEK5_PREDS_CSV, WEEK6_PREDS_CSV, WEEK7_OOF_CSV, WEEK7_FOLDS_CSV, RESNET_CKPT, EFF_CKPT]
    for p in required:
        if not p.exists():
            print(f"[!] HATA: Gerekli dosya bulunamadı: {p}")
            raise SystemExit(1)

    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 76)
    print(" 8. HAFTA (İP 4.2) - ROC EĞRİSİ, t-TESTİ VE GRAD-CAM ANALİZLERİ")
    print("=" * 76)
    print(f"[*] Cihaz: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    df_w3 = pd.read_csv(WEEK3_CSV)
    df_h5 = pd.read_csv(WEEK5_PREDS_CSV)
    df_h6 = pd.read_csv(WEEK6_PREDS_CSV)
    df_oof = pd.read_csv(WEEK7_OOF_CSV)
    df_folds = pd.read_csv(WEEK7_FOLDS_CSV)

    # ------------------------------------------------------------------
    # BÖLÜM 1: ROC Eğrisi, AUC (%95 Bootstrap GA) ve Youden-J Eşik Analizi
    # ------------------------------------------------------------------
    y_oof = df_oof["gercek_kod"].to_numpy(dtype=int)
    oof_res_roc = compute_roc_with_bootstrap(y_oof, df_oof["resnet50_olasilik_malignant"].to_numpy())
    oof_eff_roc = compute_roc_with_bootstrap(y_oof, df_oof["efficientnet_b0_olasilik_malignant"].to_numpy())

    test_res_roc = compute_roc_with_bootstrap(df_h5["gercek_kod"].to_numpy(dtype=int), df_h5["olasilik_malignant"].to_numpy())
    test_eff_roc = compute_roc_with_bootstrap(df_h6["gercek_kod"].to_numpy(dtype=int), df_h6["olasilik_malignant"].to_numpy())

    # Kat bazlı AUC değerleri (eşleştirilmiş t-testi için)
    res_fold_aucs, eff_fold_aucs = [], []
    for k in range(1, 6):
        sub = df_oof[df_oof["kat"] == k]
        res_fold_aucs.append(float(roc_auc_score(sub["gercek_kod"], sub["resnet50_olasilik_malignant"])))
        eff_fold_aucs.append(float(roc_auc_score(sub["gercek_kod"], sub["efficientnet_b0_olasilik_malignant"])))

    print("\n--- BÖLÜM 1: ROC-AUC (%95 Bootstrap GA) ve Youden-J Optimal Eşik ---")
    for lbl, r in [
        ("ResNet-50 (OOF, n=1334)", oof_res_roc),
        ("EfficientNet-B0 (OOF, n=1334)", oof_eff_roc),
        ("ResNet-50 (Test H5, n=267)", test_res_roc),
        ("EfficientNet-B0 (Test H6, n=267)", test_eff_roc),
    ]:
        print(
            f"  {lbl:<34}: AUC={r['auc']:.4f} (%95 GA: {r['ci_low']:.4f}–{r['ci_high']:.4f}) | "
            f"Youden-J={r['youden_j']:.4f} (eşik={r['opt_threshold']:.3f}, Sens=%{r['opt_sensitivity']*100:.1f}, "
            f"Spec=%{r['opt_specificity']*100:.1f}, BalAcc=%{r['opt_balanced_accuracy']*100:.1f})"
        )

    # ------------------------------------------------------------------
    # BÖLÜM 2: İstatistiksel t-Testleri (Eşleştirilmiş & Welch)
    # ------------------------------------------------------------------
    ttest_rows = []
    paired_rows = []

    res_f = df_folds[df_folds["model"] == "resnet50"].sort_values("kat").reset_index(drop=True)
    eff_f = df_folds[df_folds["model"] == "efficientnet_b0"].sort_values("kat").reset_index(drop=True)

    for metric_col in ["accuracy", "sensitivity", "specificity", "macro_f1", "balanced_accuracy"]:
        v_r = res_f[metric_col].to_numpy(dtype=np.float64)
        v_e = eff_f[metric_col].to_numpy(dtype=np.float64)
        diff = v_r - v_e
        t_stat, p_val = stats.ttest_rel(v_r, v_e)
        d_std = diff.std(ddof=1)
        cohen_d = float(diff.mean() / d_std) if d_std > 0 else 0.0
        row = {
            "test_turu": "Eslestirilmis_t_testi_5kat",
            "metrik": metric_col,
            "grup_1_ort": round(float(v_r.mean()), 5),
            "grup_2_ort": round(float(v_e.mean()), 5),
            "fark_ort": round(float(diff.mean()), 5),
            "t_istatistigi": round(float(t_stat), 4) if np.isfinite(t_stat) else 0.0,
            "p_degeri": round(float(p_val), 5) if np.isfinite(p_val) else 1.0,
            "cohen_d": round(cohen_d, 4),
            "anlamli_mi": bool(p_val < 0.05) if np.isfinite(p_val) else False,
        }
        ttest_rows.append(row)
        paired_rows.append(row)

    # Kat bazlı ROC-AUC eşleştirilmiş t-testi
    v_ra = np.array(res_fold_aucs, dtype=np.float64)
    v_ea = np.array(eff_fold_aucs, dtype=np.float64)
    diff_a = v_ra - v_ea
    t_a, p_a = stats.ttest_rel(v_ra, v_ea)
    d_a = float(diff_a.mean() / diff_a.std(ddof=1)) if diff_a.std(ddof=1) > 0 else 0.0
    row_auc = {
        "test_turu": "Eslestirilmis_t_testi_5kat",
        "metrik": "fold_auc",
        "grup_1_ort": round(float(v_ra.mean()), 5),
        "grup_2_ort": round(float(v_ea.mean()), 5),
        "fark_ort": round(float(diff_a.mean()), 5),
        "t_istatistigi": round(float(t_a), 4) if np.isfinite(t_a) else 0.0,
        "p_degeri": round(float(p_a), 5) if np.isfinite(p_a) else 1.0,
        "cohen_d": round(d_a, 4),
        "anlamli_mi": bool(p_a < 0.05) if np.isfinite(p_a) else False,
    }
    ttest_rows.append(row_auc)
    paired_rows.append(row_auc)

    # Bağımsız İki Örneklem Welch t-Testi: Normal_Benign (n=335) vs. Anomali_Var / Malignant (n=999)
    df_merged = df_oof.merge(
        df_w3[["temiz_id", "on_islenmis_yol", "islenmis_parlaklik_ort", "islenmis_kontrast_std", "islenmis_kenar_gradyan", "islenmis_entropi"]],
        on="temiz_id",
        how="inner",
    )
    assert len(df_merged) == 1334

    welch_specs = [
        ("resnet50_olasilik_malignant", "OOF P(Mal) ResNet-50"),
        ("efficientnet_b0_olasilik_malignant", "OOF P(Mal) EfficientNet-B0"),
        ("islenmis_parlaklik_ort", "İşlenmiş Parlaklık"),
        ("islenmis_kontrast_std", "İşlenmiş Kontrast (Std)"),
        ("islenmis_kenar_gradyan", "İşlenmiş Kenar Gradyanı"),
        ("islenmis_entropi", "İşlenmiş Shannon Entropisi"),
    ]
    welch_map = {}
    for col, _ in welch_specs:
        g_norm = df_merged.loc[df_merged["gercek_kod"] == 0, col].to_numpy(dtype=np.float64)
        g_anom = df_merged.loc[df_merged["gercek_kod"] == 1, col].to_numpy(dtype=np.float64)
        t_stat, p_val = stats.ttest_ind(g_anom, g_norm, equal_var=False)
        pooled_std = float(np.sqrt(0.5 * (g_anom.var(ddof=1) + g_norm.var(ddof=1))))
        cohen_d = float((g_anom.mean() - g_norm.mean()) / pooled_std) if pooled_std > 0 else 0.0
        w_row = {
            "test_turu": "Welch_t_testi_Normal_vs_Anomali",
            "metrik": col,
            "grup_1_ort": round(float(g_anom.mean()), 5),  # Anomali_Var (Malignant)
            "grup_2_ort": round(float(g_norm.mean()), 5),  # Normal_Benign
            "fark_ort": round(float(g_anom.mean() - g_norm.mean()), 5),
            "t_istatistigi": round(float(t_stat), 4),
            "p_degeri": round(float(p_val), 5),
            "cohen_d": round(cohen_d, 4),
            "anlamli_mi": bool(p_val < 0.05),
        }
        ttest_rows.append(w_row)
        welch_map[col] = w_row

    df_ttest = pd.DataFrame(ttest_rows)
    df_paired = pd.DataFrame(paired_rows)
    ttest_csv = OUTPUT_DIR / "hafta8_ttesti_sonuclari.csv"
    df_ttest.to_csv(ttest_csv, index=False, encoding="utf-8-sig")

    print("\n--- BÖLÜM 2: İstatistiksel t-Testi Sonuçları ---")
    for r in ttest_rows:
        durum = "ANLAMLI (p<0.05)" if r["anlamli_mi"] else "Anlamlı değil"
        print(
            f"  [{r['test_turu'][:14]}] {r['metrik']:<34}: "
            f"t={r['t_istatistigi']:+7.3f}, p={r['p_degeri']:.5f}, d={r['cohen_d']:+.3f} -> {durum}"
        )

    # ------------------------------------------------------------------
    # BÖLÜM 3: Grad-CAM Açıklanabilirlik Analizi
    # ------------------------------------------------------------------
    print("\n--- BÖLÜM 3: Grad-CAM Isı Haritası ve Aktif Alan Odak Analizi ---")
    res_model, _, _ = load_model_from_ckpt(RESNET_CKPT, device)
    eff_model, _, _ = load_model_from_ckpt(EFF_CKPT, device)

    res_cam = GradCAM(res_model, res_model.layer4[-1])
    eff_cam = GradCAM(eff_model, eff_model.features[-1])

    eval_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    def run_cam_on_row(row_obj):
        gray = read_gray_safe(row_obj["on_islenmis_yol"])
        rgb = np.stack([gray, gray, gray], axis=-1)
        inp = eval_tf(Image.fromarray(rgb, mode="RGB")).unsqueeze(0).to(device)

        r_pred = int(row_obj["resnet50_tahmin_kod"])
        e_pred = int(row_obj["efficientnet_b0_tahmin_kod"])
        r_map, r_probs = res_cam.generate(inp, target_class=r_pred)
        e_map, e_probs = eff_cam.generate(inp, target_class=e_pred)

        return {
            "gray": gray,
            "res_overlay": make_gradcam_overlay(gray, r_map),
            "eff_overlay": make_gradcam_overlay(gray, e_map),
            "res_focus": compute_active_focus_pct(gray, r_map),
            "eff_focus": compute_active_focus_pct(gray, e_map),
            "res_prob_mal": float(r_probs[1]),
            "eff_prob_mal": float(e_probs[1]),
            "res_map_max": float(r_map.max()),
            "eff_map_max": float(e_map.max()),
        }

    # TP, TN, FP, FN için en belirgin temsili örnekleri seç (ResNet-50 OOF kararlarına göre)
    y_t = df_merged["gercek_kod"]
    y_p = df_merged["resnet50_tahmin_kod"]
    p_m = df_merged["resnet50_olasilik_malignant"]

    selections = [
        ("TP", df_merged[(y_t == 1) & (y_p == 1)].sort_values("resnet50_olasilik_malignant", ascending=False).iloc[0]),
        ("TN", df_merged[(y_t == 0) & (y_p == 0)].sort_values("resnet50_olasilik_malignant", ascending=True).iloc[0]),
        ("FP", df_merged[(y_t == 0) & (y_p == 1)].sort_values("resnet50_olasilik_malignant", ascending=False).iloc[0]),
        ("FN", df_merged[(y_t == 1) & (y_p == 0)].sort_values("resnet50_olasilik_malignant", ascending=True).iloc[0]),
    ]

    grid_items = []
    for kat, row_obj in selections:
        c_out = run_cam_on_row(row_obj)
        assert c_out["res_map_max"] > 0.0, f"ResNet-50 Grad-CAM boş döndü: {row_obj['temiz_id']}"
        assert c_out["eff_map_max"] > 0.0, f"EfficientNet-B0 Grad-CAM boş döndü: {row_obj['temiz_id']}"
        item = {
            "kategori": kat,
            "temiz_id": row_obj["temiz_id"],
            "dosya_adi": row_obj["dosya_adi"],
            "gercek_sinif": row_obj["gercek_sinif"],
            "res_pred_label": "Malignant" if int(row_obj["resnet50_tahmin_kod"]) == 1 else "Normal/B.",
            "eff_pred_label": "Malignant" if int(row_obj["efficientnet_b0_tahmin_kod"]) == 1 else "Normal/B.",
            "res_prob": float(row_obj["resnet50_olasilik_malignant"]),
            "eff_prob": float(row_obj["efficientnet_b0_olasilik_malignant"]),
            "res_focus": c_out["res_focus"],
            "eff_focus": c_out["eff_focus"],
            "gray": c_out["gray"],
            "res_overlay": c_out["res_overlay"],
            "eff_overlay": c_out["eff_overlay"],
        }
        grid_items.append(item)
        print(
            f"  [{kat}] {item['temiz_id']} ({item['dosya_adi']}) | "
            f"ResNet Odak=%{item['res_focus']:.1f}, EfficientNet Odak=%{item['eff_focus']:.1f}"
        )

    # 50 rastgele dengeli görüntü üzerinde nicel ortalama aktif alan odak oranı
    rng_s = np.random.default_rng(RANDOM_SEED)
    idx_mal_50 = rng_s.choice(df_merged[df_merged["gercek_kod"] == 1].index.to_numpy(), size=25, replace=False)
    idx_nb_50 = rng_s.choice(df_merged[df_merged["gercek_kod"] == 0].index.to_numpy(), size=25, replace=False)
    sample_50 = df_merged.loc[np.concatenate([idx_mal_50, idx_nb_50])]

    res_focus_50, eff_focus_50 = [], []
    for _, row_obj in sample_50.iterrows():
        c_out = run_cam_on_row(row_obj)
        res_focus_50.append(c_out["res_focus"])
        eff_focus_50.append(c_out["eff_focus"])

    res_focus_mean, res_focus_std = float(np.mean(res_focus_50)), float(np.std(res_focus_50, ddof=1))
    eff_focus_mean, eff_focus_std = float(np.mean(eff_focus_50)), float(np.std(eff_focus_50, ddof=1))
    print(
        f"  [*] 50 Görüntü Ortalama Aktif Alan Odak Oranı -> "
        f"ResNet-50: %{res_focus_mean:.1f} ± {res_focus_std:.1f} | "
        f"EfficientNet-B0: %{eff_focus_mean:.1f} ± {eff_focus_std:.1f}"
    )

    res_cam.remove()
    eff_cam.remove()

    # Grafikleri üret
    roc_png = OUTPUT_DIR / "hafta8_roc_egri_analizi.png"
    tt_png = OUTPUT_DIR / "hafta8_ttesti_analizi.png"
    gc_png = OUTPUT_DIR / "hafta8_gradcam_karsilastirma.png"
    plot_roc_analysis(oof_res_roc, oof_eff_roc, test_res_roc, test_eff_roc, roc_png)
    plot_ttest_analysis(df_paired, df_merged, welch_map["resnet50_olasilik_malignant"], welch_map["efficientnet_b0_olasilik_malignant"], tt_png)
    plot_gradcam_grid(grid_items, gc_png)

    # Özet JSON (numpy dizileri hariç)
    def clean_roc(d: dict) -> dict:
        return {k: round(v, 5) for k, v in d.items() if k not in ("fpr", "tpr")}

    summary_json = {
        "roc_analizi": {
            "oof_resnet50_n1334": clean_roc(oof_res_roc),
            "oof_efficientnet_b0_n1334": clean_roc(oof_eff_roc),
            "test_h5_resnet50_n267": clean_roc(test_res_roc),
            "test_h6_efficientnet_b0_n267": clean_roc(test_eff_roc),
            "kat_bazli_auc_resnet50": [round(x, 5) for x in res_fold_aucs],
            "kat_bazli_auc_efficientnet_b0": [round(x, 5) for x in eff_fold_aucs],
        },
        "ttesti_ozeti": ttest_rows,
        "gradcam_ozeti": {
            "ornek_50_resnet50_aktif_odak_ort_pct": round(res_focus_mean, 2),
            "ornek_50_resnet50_aktif_odak_std_pct": round(res_focus_std, 2),
            "ornek_50_efficientnet_b0_aktif_odak_ort_pct": round(eff_focus_mean, 2),
            "ornek_50_efficientnet_b0_aktif_odak_std_pct": round(eff_focus_std, 2),
            "temsili_ornekler": [
                {
                    "kategori": it["kategori"],
                    "temiz_id": it["temiz_id"],
                    "dosya_adi": it["dosya_adi"],
                    "gercek_sinif": it["gercek_sinif"],
                    "resnet_odak_pct": round(it["res_focus"], 2),
                    "efficientnet_odak_pct": round(it["eff_focus"], 2),
                }
                for it in grid_items
            ],
        },
    }
    json_out = OUTPUT_DIR / "hafta8_analiz_ozeti.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(summary_json, f, ensure_ascii=False, indent=2)

    print(f"\n[+] t-Testi CSV : {ttest_csv}")
    print(f"[+] Özet JSON   : {json_out}")
    print(f"[+] Grafikler   : {roc_png.name}, {tt_png.name}, {gc_png.name}")
    print("=" * 76)

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
