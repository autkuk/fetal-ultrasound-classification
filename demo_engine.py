import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

# 1. Dizin Yolları ve Sabitler
BASE_DIR = Path(__file__).resolve().parent
WEEK3_CSV = BASE_DIR / "outputs" / "hafta3" / "hafta3_on_isleme_tablosu.csv"
WEEK4_TEST_CSV = BASE_DIR / "outputs" / "hafta4" / "hafta4_test_tablosu.csv"
WEEK6_COMP_CSV = BASE_DIR / "outputs" / "hafta6" / "hafta6_model_karsilastirma.csv"
WEEK7_OZET_JSON = BASE_DIR / "outputs" / "hafta7" / "hafta7_kfold_ozet.json"
WEEK8_OZET_JSON = BASE_DIR / "outputs" / "hafta8" / "hafta8_analiz_ozeti.json"
WEEK8_TTEST_CSV = BASE_DIR / "outputs" / "hafta8" / "hafta8_ttesti_sonuclari.csv"

MODEL_CKPTS = {
    "resnet50": BASE_DIR / "outputs" / "hafta7" / "en_iyi_resnet50_kfold.pth",
    "efficientnet_b0": BASE_DIR / "outputs" / "hafta7" / "en_iyi_efficientnet_b0_kfold.pth",
}
MODEL_LABELS = {
    "resnet50": "ResNet-50",
    "efficientnet_b0": "EfficientNet-B0",
}
# 8. hafta ROC Youden-J analizi ile bulunan optimal karar eşikleri
YOUDEN_THRESHOLDS = {
    "resnet50": 0.721,
    "efficientnet_b0": 0.703,
}

TARGET_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

_EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)


def get_device() -> torch.device:
    """CUDA GPU varsa GPU'yu, yoksa CPU'yu döndürür."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_device_label(device: torch.device) -> str:
    """Arayüz ve raporlarda gösterilecek sade donanım etiketi."""
    if device.type == "cuda":
        return "GPU"
    return "CPU"


def read_gray_safe(filepath: str | Path) -> np.ndarray:
    """Türkçe karakter veya boşluk içeren Windows yollarında güvenli gri tonlamalı okuma."""
    data = np.fromfile(str(filepath), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Görüntü okunamadı: {filepath}")
    return img


def decode_uploaded_gray(file_bytes: bytes) -> np.ndarray:
    """Yüklenen ham dosya baytlarını gri tonlamalı uint8 NumPy dizisine çevirir."""
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Yüklenen dosya geçerli bir görüntü olarak çözümlenemedi.")
    return img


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
    return cv2.copyMakeBorder(img, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=0)


def preprocess_ultrasound(gray_img: np.ndarray) -> dict[str, np.ndarray]:
    """
    3. haftadaki (h3.py) 4 aşamalı ön işleme hattını birebir uygular:
    1) En-boy korumalı ölçekleme (uzun kenar 224 px)
    2) Kenar korumalı Bilateral filtre (d=5, sigmaColor=30, sigmaSpace=30)
    3) CLAHE kontrast artırma (clipLimit=2.0, tileGridSize=(8, 8))
    4) Unsharp Masking (sigma=1.0, 1.35 / -0.35) + son adımda simetrik 224x224 letterbox
    """
    scaled_active = resize_keep_aspect(gray_img, TARGET_SIZE)
    scaled_padded = letterbox_pad(scaled_active, TARGET_SIZE)

    denoised_active = cv2.bilateralFilter(scaled_active, d=5, sigmaColor=30, sigmaSpace=30)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_active = clahe.apply(denoised_active)

    blurred = cv2.GaussianBlur(clahe_active, (0, 0), sigmaX=1.0)
    sharpened_active = cv2.addWeighted(clahe_active, 1.35, blurred, -0.35, 0)
    sharpened_active = np.clip(sharpened_active, 0, 255).astype(np.uint8)
    final_padded = letterbox_pad(sharpened_active, TARGET_SIZE)

    return {
        "ham": gray_img,
        "olcekli": scaled_padded,
        "bilateral": letterbox_pad(denoised_active, TARGET_SIZE),
        "clahe": letterbox_pad(clahe_active, TARGET_SIZE),
        "nihai": final_padded,
    }


def prepare_already_224(gray_img: np.ndarray) -> dict[str, np.ndarray]:
    """Halihazırda ön işlenmiş görüntülerde çift CLAHE uygulamadan 224x224 giriş hazırlar."""
    if gray_img.shape[:2] == (TARGET_SIZE, TARGET_SIZE):
        ready = gray_img.astype(np.uint8)
    else:
        ready = letterbox_pad(resize_keep_aspect(gray_img, TARGET_SIZE), TARGET_SIZE)
    return {
        "ham": gray_img,
        "olcekli": ready,
        "bilateral": ready,
        "clahe": ready,
        "nihai": ready,
    }


def load_trained_model(model_key: str, device: torch.device | None = None) -> tuple[nn.Module, dict]:
    """7. haftada eğitilip kaydedilen en iyi kat ağırlığını yükler."""
    if model_key not in MODEL_CKPTS:
        raise ValueError(f"Bilinmeyen model anahtarı: {model_key}")
    ckpt_path = MODEL_CKPTS[model_key]
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Model ağırlığı bulunamadı: {ckpt_path}")

    if device is None:
        device = get_device()

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    hp = ckpt.get("hyperparams", {})
    dropout = float(hp.get("dropout", 0.4))

    if model_key == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(model.fc.in_features, 2))
    else:
        model = models.efficientnet_b0(weights=None)
        model.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(model.classifier[1].in_features, 2))

    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    meta = {
        "model_key": model_key,
        "model_label": MODEL_LABELS[model_key],
        "best_fold": int(ckpt.get("best_fold", 0)),
        "hyperparams": hp,
        "checkpoint_path": str(ckpt_path),
    }
    return model, meta


class _GradCAM:
    """Saf PyTorch forward/backward hook tabanlı Grad-CAM sınıfı."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        self._fh = target_layer.register_forward_hook(self._on_forward)
        self._bh = target_layer.register_full_backward_hook(self._on_backward)

    def _on_forward(self, module, inputs, output):
        self.activations = output.detach()

    def _on_backward(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def compute(self, inp_tensor: torch.Tensor, target_class: int) -> tuple[np.ndarray, np.ndarray]:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(inp_tensor)
        probs = torch.softmax(logits.detach().float(), dim=1).cpu().numpy()[0]

        score = logits[0, target_class]
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(TARGET_SIZE, TARGET_SIZE), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()

        c_min, c_max = float(cam_np.min()), float(cam_np.max())
        if c_max > c_min:
            cam_norm = (cam_np - c_min) / (c_max - c_min)
        else:
            cam_norm = np.zeros_like(cam_np, dtype=np.float32)
        return cam_norm.astype(np.float32), probs

    def remove(self) -> None:
        self._fh.remove()
        self._bh.remove()


def _overlay_heatmap(gray_img: np.ndarray, cam_norm: np.ndarray) -> np.ndarray:
    """Gri tonlamalı görüntünün üzerine COLORMAP_JET ısı haritasını bindirir (RGB uint8)."""
    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_norm), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    base_rgb = np.stack([gray_img, gray_img, gray_img], axis=-1).astype(np.float32)
    return np.clip(0.55 * base_rgb + 0.45 * heatmap_rgb, 0, 255).astype(np.uint8)


def predict_with_gradcam(
    model: nn.Module,
    model_key: str,
    img_224: np.ndarray,
    device: torch.device,
    threshold: float = 0.5,
) -> dict:
    """
    224x224 gri görüntü üzerinde çıkarım ve Grad-CAM ısı haritası üretir.
    Karar eşiği kullanıcı veya Youden-J değerine göre belirlenir.
    """
    if img_224.shape[:2] != (TARGET_SIZE, TARGET_SIZE):
        raise ValueError(f"Giriş boyutu (224, 224) olmalı, gelen: {img_224.shape[:2]}")

    rgb = np.stack([img_224, img_224, img_224], axis=-1)
    inp_tensor = _EVAL_TRANSFORM(Image.fromarray(rgb, mode="RGB")).unsqueeze(0).to(device)
    target_layer = model.layer4[-1] if model_key == "resnet50" else model.features[-1]

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    # İlk geçişle olasılık ve tahmin edilen sınıfı belirle, aynı geçişte Grad-CAM üret
    cam_engine = _GradCAM(model, target_layer)
    try:
        with torch.no_grad():
            probs_preview = torch.softmax(model(inp_tensor).float(), dim=1).cpu().numpy()[0]
        pred_idx = 1 if float(probs_preview[1]) >= float(threshold) else 0
        cam_norm, probs = cam_engine.compute(inp_tensor, target_class=pred_idx)
    finally:
        cam_engine.remove()

    if device.type == "cuda":
        torch.cuda.synchronize()
    inference_ms = (time.perf_counter() - t0) * 1000.0

    prob_nb = float(probs[0])
    prob_mal = float(probs[1])
    pred_label = "Malignant (Anomali Var)" if pred_idx == 1 else "Normal / Benign"

    cam_total = float(cam_norm.sum())
    if cam_total > 0.0:
        active_mask = (img_224 > 0).astype(np.float32)
        focus_pct = float(100.0 * (cam_norm * active_mask).sum() / cam_total)
    else:
        focus_pct = 0.0

    overlay = _overlay_heatmap(img_224, cam_norm)

    return {
        "model_key": model_key,
        "model_label": MODEL_LABELS[model_key],
        "threshold": float(threshold),
        "predicted_idx": int(pred_idx),
        "predicted_label": pred_label,
        "prob_normal_benign": prob_nb,
        "prob_malignant": prob_mal,
        "cam_norm": cam_norm,
        "gradcam_overlay": overlay,
        "active_focus_pct": focus_pct,
        "inference_ms": inference_ms,
    }


def get_demo_samples(max_per_class: int = 2) -> list[dict]:
    """Kilitli test setinden (4. hafta) ham ve ön işlenmiş yollarıyla demo örnekleri döndürür."""
    if not WEEK4_TEST_CSV.exists() or not WEEK3_CSV.exists():
        return []
    df_test = pd.read_csv(WEEK4_TEST_CSV)
    df_w3 = pd.read_csv(WEEK3_CSV)[["temiz_id", "ham_dosya_yolu", "on_islenmis_yol"]]
    merged = df_test.merge(df_w3, on="temiz_id", how="inner")

    samples = []
    for cls, cls_label in [("malignant", "Malignant"), ("normal_benign", "Normal / Benign")]:
        sub = merged[merged["sinif"] == cls].head(max_per_class)
        for _, row in sub.iterrows():
            raw_p = Path(row["ham_dosya_yolu"])
            proc_p = Path(row["on_islenmis_yol"])
            if raw_p.exists() and proc_p.exists():
                samples.append(
                    {
                        "etiket": f"{cls_label} | {row['temiz_id']} ({row['dosya_adi']})",
                        "temiz_id": row["temiz_id"],
                        "dosya_adi": row["dosya_adi"],
                        "gercek_sinif": row["sinif"],
                        "ham_yol": str(raw_p),
                        "on_islenmis_yol": str(proc_p),
                    }
                )
    return samples


def load_project_metrics() -> dict:
    """6, 7 ve 8. haftalarda üretilen doğrulanmış özet tabloları ve JSON dosyalarını yükler."""
    data = {}
    if WEEK6_COMP_CSV.exists():
        data["hafta6_karsilastirma"] = pd.read_csv(WEEK6_COMP_CSV)
    if WEEK7_OZET_JSON.exists():
        with open(WEEK7_OZET_JSON, "r", encoding="utf-8") as f:
            data["hafta7_ozet"] = json.load(f)
    if WEEK8_OZET_JSON.exists():
        with open(WEEK8_OZET_JSON, "r", encoding="utf-8") as f:
            data["hafta8_ozet"] = json.load(f)
    if WEEK8_TTEST_CSV.exists():
        data["hafta8_ttest"] = pd.read_csv(WEEK8_TTEST_CSV)
    return data
