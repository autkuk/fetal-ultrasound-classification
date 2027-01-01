import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from demo_engine import (
    BASE_DIR,
    YOUDEN_THRESHOLDS,
    get_demo_samples,
    get_device,
    get_device_label,
    load_trained_model,
    predict_with_gradcam,
    prepare_already_224,
    preprocess_ultrasound,
    read_gray_safe,
)

# Türkçe karakter desteği
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Tahoma"]
plt.rcParams["axes.unicode_minus"] = False

OUTPUT_DIR = BASE_DIR / "outputs" / "hafta9"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    device = get_device()
    print("=" * 74)
    print(" 9. HAFTA (İP 5) - DEMO MOTORU UÇTAN UCA DOĞRULAMA TESTİ")
    print("=" * 74)
    print(f"[*] Cihaz: {get_device_label(device)}")

    res_model, res_meta = load_trained_model("resnet50", device=device)
    eff_model, eff_meta = load_trained_model("efficientnet_b0", device=device)

    samples = get_demo_samples(max_per_class=2)
    mal_sample = next(s for s in samples if s["gercek_sinif"] == "malignant")
    nb_sample = next(s for s in samples if s["gercek_sinif"] == "normal_benign")

    test_cases = [
        ("ham_malignant", mal_sample, True),
        ("ham_normal_benign", nb_sample, True),
        ("on_islenmis_224_malignant", mal_sample, False),
    ]

    summary_results = []
    fig_rows = []

    for case_name, sample, use_prep in test_cases:
        img_path = sample["ham_yol"] if use_prep else sample["on_islenmis_yol"]
        gray = read_gray_safe(img_path)
        stages = preprocess_ultrasound(gray) if use_prep else prepare_already_224(gray)
        img_224 = stages["nihai"]

        res_out = predict_with_gradcam(res_model, "resnet50", img_224, device=device, threshold=YOUDEN_THRESHOLDS["resnet50"])
        eff_out = predict_with_gradcam(eff_model, "efficientnet_b0", img_224, device=device, threshold=YOUDEN_THRESHOLDS["efficientnet_b0"])

        for out in (res_out, eff_out):
            assert abs((out["prob_malignant"] + out["prob_normal_benign"]) - 1.0) < 1e-4, "Olasılık toplamı 1 değil!"
            assert out["gradcam_overlay"].shape == (224, 224, 3), f"Hatalı overlay boyutu: {out['gradcam_overlay'].shape}"
            assert out["gradcam_overlay"].dtype == np.uint8, f"Hatalı overlay tipi: {out['gradcam_overlay'].dtype}"
            assert float(out["cam_norm"].max()) > 0.0, "Grad-CAM boş döndü!"
            assert 0.0 < out["active_focus_pct"] <= 100.0, f"Geçersiz odak oranı: {out['active_focus_pct']}"

        rec = {
            "senaryo": case_name,
            "temiz_id": sample["temiz_id"],
            "dosya_adi": sample["dosya_adi"],
            "gercek_sinif": sample["gercek_sinif"],
            "on_isleme_uygulandi": use_prep,
            "giris_boyutu": f"{gray.shape[1]}x{gray.shape[0]}",
            "resnet50": {
                "tahmin": res_out["predicted_label"],
                "esik": res_out["threshold"],
                "prob_malignant": round(res_out["prob_malignant"], 5),
                "aktif_odak_pct": round(res_out["active_focus_pct"], 2),
                "cikarim_ms": round(res_out["inference_ms"], 2),
            },
            "efficientnet_b0": {
                "tahmin": eff_out["predicted_label"],
                "esik": eff_out["threshold"],
                "prob_malignant": round(eff_out["prob_malignant"], 5),
                "aktif_odak_pct": round(eff_out["active_focus_pct"], 2),
                "cikarim_ms": round(eff_out["inference_ms"], 2),
            },
        }
        summary_results.append(rec)

        print(
            f"  [{case_name:<26}] {sample['temiz_id']} | "
            f"ResNet: P={res_out['prob_malignant']:.3f}, Odak=%{res_out['active_focus_pct']:.1f}, {res_out['inference_ms']:.1f}ms | "
            f"EffNet: P={eff_out['prob_malignant']:.3f}, Odak=%{eff_out['active_focus_pct']:.1f}, {eff_out['inference_ms']:.1f}ms"
        )

        if use_prep:
            fig_rows.append((sample, gray, img_224, res_out, eff_out))

    # JSON Çıktısı
    json_out = OUTPUT_DIR / "hafta9_demo_dogrulama.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "cihaz": get_device_label(device),
                "modeller": {"resnet50": res_meta, "efficientnet_b0": eff_meta},
                "youden_esikleri": YOUDEN_THRESHOLDS,
                "dogrulama_senaryolari": summary_results,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # 2x4 Demo Çıktı Örnekleri Grafiği
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.8), dpi=300)
    col_headers = [
        "1. Ham Ultrason",
        "2. 4 Aşamalı Ön İşleme\n(224×224 Letterbox)",
        "3. ResNet-50 Grad-CAM\n(Youden-J Eşiği: 0.721)",
        "4. EfficientNet-B0 Grad-CAM\n(Youden-J Eşiği: 0.703)",
    ]

    for r_idx, (sample, raw_g, proc_g, r_out, e_out) in enumerate(fig_rows):
        gt_lbl = "Malignant" if sample["gercek_sinif"] == "malignant" else "Normal/Benign"

        axes[r_idx, 0].imshow(raw_g, cmap="gray", vmin=0, vmax=255)
        axes[r_idx, 0].set_title(f"{sample['temiz_id']} ({sample['dosya_adi']})\nGerçek: {gt_lbl} ({raw_g.shape[1]}×{raw_g.shape[0]})", fontsize=9.0, fontweight="bold", pad=8)
        axes[r_idx, 0].axis("off")

        axes[r_idx, 1].imshow(proc_g, cmap="gray", vmin=0, vmax=255)
        axes[r_idx, 1].set_title("Model Girişi\n(Bilateral + CLAHE + Unsharp)", fontsize=9.0, fontweight="bold", pad=8)
        axes[r_idx, 1].axis("off")

        r_short = "Malignant" if r_out["predicted_idx"] == 1 else "Normal/B."
        axes[r_idx, 2].imshow(r_out["gradcam_overlay"])
        axes[r_idx, 2].set_title(f"Tahmin: {r_short} | P=%{r_out['prob_malignant']*100:.1f}\nOdak: %{r_out['active_focus_pct']:.1f} | {r_out['inference_ms']:.1f} ms", fontsize=8.8, fontweight="bold", pad=8)
        axes[r_idx, 2].axis("off")

        e_short = "Malignant" if e_out["predicted_idx"] == 1 else "Normal/B."
        axes[r_idx, 3].imshow(e_out["gradcam_overlay"])
        axes[r_idx, 3].set_title(f"Tahmin: {e_short} | P=%{e_out['prob_malignant']*100:.1f}\nOdak: %{e_out['active_focus_pct']:.1f} | {e_out['inference_ms']:.1f} ms", fontsize=8.8, fontweight="bold", pad=8)
        axes[r_idx, 3].axis("off")

        if r_idx == 0:
            for c_idx in range(4):
                axes[0, c_idx].text(0.5, 1.24, col_headers[c_idx], transform=axes[0, c_idx].transAxes, ha="center", va="bottom", fontsize=10.2, fontweight="bold")

    fig.suptitle("9. Hafta (İP 5): Hekim Karar Destek Demo Motoru Çıktı Örnekleri", fontsize=13.2, fontweight="bold", y=0.99)
    fig.subplots_adjust(hspace=0.34, wspace=0.12, top=0.84)
    png_out = OUTPUT_DIR / "hafta9_demo_cikti_ornekleri.png"
    fig.savefig(png_out, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\n[+] Tüm assert doğrulamaları GEÇTİ!")
    print(f"[+] Doğrulama JSON : {json_out}")
    print(f"[+] Demo grafiği   : {png_out}")
    print("=" * 74)


if __name__ == "__main__":
    main()
