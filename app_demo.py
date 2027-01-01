import json
from datetime import datetime

import pandas as pd
import streamlit as st

from demo_engine import (
    BASE_DIR,
    YOUDEN_THRESHOLDS,
    decode_uploaded_gray,
    get_demo_samples,
    get_device,
    get_device_label,
    load_project_metrics,
    load_trained_model,
    predict_with_gradcam,
    prepare_already_224,
    preprocess_ultrasound,
    read_gray_safe,
)

st.set_page_config(
    page_title="Fetal Ultrason Karar Destek Sistemi",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
/* Genel sayfa ve boşluk düzeni */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
[data-testid="stDeployButton"],
[data-testid="stAppDeployButton"],
.stAppDeployButton,
[data-testid="stToolbarActions"] {display: none !important;}

.block-container {
    padding-top: 1.35rem !important;
    padding-bottom: 2.2rem !important;
    max-width: 1380px;
}

header[data-testid="stHeader"] {
    background: transparent !important;
}

/* Sidebar modern medikal panel */
section[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid #DDE5EE !important;
}

section[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.4rem;
}

.sb-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0 0 14px 0;
    margin-bottom: 14px;
    border-bottom: 1px solid #E6ECF2;
}

.sb-icon {
    width: 38px;
    height: 38px;
    border-radius: 11px;
    background: linear-gradient(135deg, #004E60 0%, #0E8A8A 100%);
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 18px;
    font-weight: 700;
    flex-shrink: 0;
}

.sb-title {
    font-size: 15.5px;
    font-weight: 700;
    color: #102A43;
    line-height: 1.2;
}

.sb-sub {
    font-size: 11.5px;
    color: #627D98;
    margin-top: 2px;
}

.sb-label {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #627D98;
    margin: 14px 0 8px 0;
}

.th-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin-bottom: 14px;
}

.th-card {
    background: #F4F8FB;
    border: 1px solid #DCE6F0;
    border-radius: 12px;
    padding: 9px 10px;
    text-align: center;
}

.th-card-name {
    font-size: 11px;
    font-weight: 600;
    color: #486581;
}

.th-card-val {
    font-size: 16px;
    font-weight: 800;
    color: #006278;
    margin-top: 2px;
}

.device-pill {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #EDF7F6;
    border: 1px solid #B7E1DC;
    border-radius: 11px;
    padding: 8px 12px;
    margin-top: 12px;
    font-size: 12.5px;
    font-weight: 600;
    color: #0C5E5A;
}

.device-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #12A594;
    margin-right: 7px;
}

/* Üst Hero Banner */
.hero-card {
    background: linear-gradient(135deg, #003B4A 0%, #006278 58%, #0E8A8A 100%);
    border-radius: 18px;
    padding: 24px 28px;
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
    box-shadow: 0 10px 28px rgba(0, 59, 74, 0.16);
    margin-bottom: 18px;
    flex-wrap: wrap;
}

.hero-eyebrow {
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: rgba(255, 255, 255, 0.78);
    margin-bottom: 6px;
}

.hero-title {
    font-size: 27px;
    font-weight: 800;
    line-height: 1.18;
    margin: 0;
    color: #FFFFFF;
}

.hero-sub {
    font-size: 14px;
    color: rgba(255, 255, 255, 0.88);
    margin-top: 7px;
}

.hero-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 9px;
    justify-content: flex-end;
}

.hero-badge {
    background: rgba(255, 255, 255, 0.15);
    border: 1px solid rgba(255, 255, 255, 0.28);
    backdrop-filter: blur(4px);
    padding: 7px 14px;
    border-radius: 999px;
    font-size: 12.5px;
    font-weight: 600;
    color: #FFFFFF;
    white-space: nowrap;
}

/* Modern pill sekmeler */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: #FFFFFF;
    padding: 6px;
    border-radius: 14px;
    border: 1px solid #DDE5EE;
    box-shadow: 0 2px 8px rgba(16, 42, 67, 0.04);
    margin-bottom: 14px;
}

.stTabs [data-baseweb="tab"] {
    height: 38px;
    padding: 0 14px;
    border-radius: 10px;
    font-size: 13px;
    font-weight: 600;
    color: #486581;
    border: none !important;
    background: transparent;
    transition: all 0.18s ease;
    white-space: nowrap;
}

.stTabs [data-baseweb="tab"]:hover {
    background: #EEF4F8;
    color: #006278;
}

.stTabs [aria-selected="true"] {
    background: #006278 !important;
    color: #FFFFFF !important;
    box-shadow: 0 3px 10px rgba(0, 98, 120, 0.24);
}

.stTabs [data-baseweb="tab-highlight"] {
    display: none !important;
}

.stTabs [data-baseweb="tab-border"] {
    display: none !important;
}

/* Beyaz içerik kartları (st.container(border=True)) */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF;
    border: 1px solid #DDE5EE !important;
    border-radius: 16px !important;
    padding: 16px 18px !important;
    box-shadow: 0 4px 14px rgba(16, 42, 67, 0.045);
}

/* Vaka başlık çubuğu */
.case-bar {
    background: #FFFFFF;
    border: 1px solid #DDE5EE;
    border-left: 5px solid #006278;
    border-radius: 12px;
    padding: 12px 18px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin: 6px 0 14px 0;
    flex-wrap: wrap;
}

.case-title {
    font-size: 15.5px;
    font-weight: 700;
    color: #102A43;
}

.gt-pill {
    font-size: 12.5px;
    font-weight: 700;
    padding: 5px 12px;
    border-radius: 999px;
    background: #EBF4F6;
    color: #005466;
    border: 1px solid #C6DEE3;
}

/* Model Sonuç Kartı */
.result-card {
    background: #FFFFFF;
    border: 1px solid #DDE5EE;
    border-radius: 16px;
    padding: 15px 14px;
    box-shadow: 0 6px 18px rgba(16, 42, 67, 0.05);
    margin-top: 8px;
    margin-bottom: 12px;
    box-sizing: border-box;
    overflow: hidden;
}

.result-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 14px;
    flex-wrap: wrap;
}

.result-model {
    font-size: 17px;
    font-weight: 800;
    color: #102A43;
}

.pred-badge-mal {
    background: #FEECEC;
    color: #B42318;
    border: 1px solid #F9C6C6;
    padding: 5px 13px;
    border-radius: 999px;
    font-size: 12.5px;
    font-weight: 700;
}

.pred-badge-nb {
    background: #E7F6F2;
    color: #0C6B58;
    border: 1px solid #B6E3D7;
    padding: 5px 13px;
    border-radius: 999px;
    font-size: 12.5px;
    font-weight: 700;
}

.mini-metrics {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 6px;
    margin-bottom: 13px;
    width: 100%;
    box-sizing: border-box;
}

.mini-box {
    background: #F5F8FB;
    border: 1px solid #E2E9F0;
    border-radius: 10px;
    padding: 8px 4px;
    min-width: 0;
    box-sizing: border-box;
    text-align: center;
}

.mini-lbl {
    font-size: 10px;
    font-weight: 700;
    color: #627D98;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    white-space: nowrap;
}

.mini-val {
    font-size: 14.5px;
    font-weight: 800;
    color: #102A43;
    margin-top: 2px;
    white-space: nowrap;
}

.prob-wrap {
    margin-top: 4px;
}

.prob-meta {
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    font-weight: 600;
    color: #486581;
    margin-bottom: 5px;
}

.prob-track {
    width: 100%;
    height: 10px;
    background: #E8EEF4;
    border-radius: 999px;
    overflow: hidden;
}

.prob-fill-mal {
    height: 100%;
    background: linear-gradient(90deg, #E56B6F 0%, #C92A2A 100%);
    border-radius: 999px;
}

.prob-fill-nb {
    height: 100%;
    background: linear-gradient(90deg, #2EC4B6 0%, #0C7C6B 100%);
    border-radius: 999px;
}

.result-foot {
    margin-top: 10px;
    font-size: 12px;
    color: #627D98;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
}

/* KPI kartları (Sekme 2) */
.kpi-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin-bottom: 18px;
}

.kpi-card {
    background: #FFFFFF;
    border: 1px solid #DDE5EE;
    border-top: 4px solid #006278;
    border-radius: 14px;
    padding: 15px 17px;
    box-shadow: 0 4px 12px rgba(16, 42, 67, 0.04);
}

.kpi-title {
    font-size: 11.5px;
    font-weight: 700;
    color: #627D98;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.kpi-num {
    font-size: 24px;
    font-weight: 800;
    color: #006278;
    margin: 5px 0 3px 0;
}

.kpi-desc {
    font-size: 12px;
    color: #486581;
}

/* Görsel çerçeve */
div[data-testid="stImage"] img {
    border-radius: 12px;
    border: 1px solid #DCE5EE;
}

/* Birincil buton */
div[data-testid="stDownloadButton"] button {
    border-radius: 11px !important;
    font-weight: 600 !important;
    padding: 0.55rem 1.25rem !important;
}

/* Alt bilgi notu */
.app-footer-note {
    margin-top: 22px;
    text-align: center;
    font-size: 12px;
    color: #829AB1;
    border-top: 1px solid #E2E8F0;
    padding-top: 12px;
}

@media (max-width: 900px) {
    .kpi-row {
        grid-template-columns: repeat(2, 1fr);
    }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def get_cached_models():
    """ResNet-50 ve EfficientNet-B0 modellerini tek seferde yükleyip bellekte tutar."""
    device = get_device()
    models_dict = {}
    metas_dict = {}
    for key in ("resnet50", "efficientnet_b0"):
        mdl, meta = load_trained_model(key, device=device)
        models_dict[key] = mdl
        metas_dict[key] = meta
    return models_dict, metas_dict, device


def render_model_card(r: dict) -> None:
    """Modern HTML/CSS model sonuç kartı çizer."""
    is_mal = r["predicted_idx"] == 1
    badge_cls = "pred-badge-mal" if is_mal else "pred-badge-nb"
    fill_cls = "prob-fill-mal" if is_mal else "prob-fill-nb"
    prob_pct = min(max(r["prob_malignant"] * 100.0, 0.0), 100.0)
    nb_pct = min(max(r["prob_normal_benign"] * 100.0, 0.0), 100.0)

    card_html = f"""
    <div class="result-card">
        <div class="result-head">
            <div class="result-model">{r['model_label']}</div>
            <div class="{badge_cls}">{r['predicted_label']}</div>
        </div>
        <div class="mini-metrics">
            <div class="mini-box">
                <div class="mini-lbl">Olasılık</div>
                <div class="mini-val">%{prob_pct:.1f}</div>
            </div>
            <div class="mini-box">
                <div class="mini-lbl">Eşik</div>
                <div class="mini-val">{r['threshold']:.3f}</div>
            </div>
            <div class="mini-box">
                <div class="mini-lbl">Süre</div>
                <div class="mini-val">{r['inference_ms']:.0f} ms</div>
            </div>
        </div>
        <div class="prob-wrap">
            <div class="prob-meta">
                <span>Malignant Olasılığı</span>
                <span>%{prob_pct:.1f}</span>
            </div>
            <div class="prob-track">
                <div class="{fill_cls}" style="width:{prob_pct:.1f}%;"></div>
            </div>
        </div>
        <div class="result-foot">
            <span>Normal / Benign: <b>%{nb_pct:.1f}</b></span>
            <span>Aktif Ultrason Odağı: <b>%{r['active_focus_pct']:.1f}</b></span>
        </div>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)


def main():
    models_dict, metas_dict, device = get_cached_models()
    device_label = get_device_label(device)

    # Kenar Çubuğu (Sidebar)
    with st.sidebar:
        st.markdown(
            """
            <div class="sb-brand">
                <div class="sb-icon">US</div>
                <div>
                    <div class="sb-title">Analiz Paneli</div>
                    <div class="sb-sub">Karar Destek Ayarları</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sb-label">Model Seçimi</div>', unsafe_allow_html=True)
        model_choice = st.selectbox(
            "Model Seçimi",
            [
                "İkili Karşılaştırma (ResNet-50 + EfficientNet-B0)",
                "ResNet-50",
                "EfficientNet-B0",
            ],
            index=0,
            label_visibility="collapsed",
        )

        st.markdown('<div class="sb-label">Karar Eşiği Stratejisi</div>', unsafe_allow_html=True)
        threshold_mode = st.radio(
            "Karar Eşiği Stratejisi",
            ["Youden-J Optimal", "Varsayılan (0.50)", "Özel Eşik"],
            index=0,
            label_visibility="collapsed",
        )
        custom_threshold = 0.50
        if threshold_mode == "Özel Eşik":
            custom_threshold = st.slider("Malignant Karar Eşiği", 0.10, 0.95, 0.70, 0.01)

        st.markdown('<div class="sb-label">Optimal Eşikler (Youden-J)</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="th-grid">
                <div class="th-card">
                    <div class="th-card-name">ResNet-50</div>
                    <div class="th-card-val">{YOUDEN_THRESHOLDS['resnet50']:.3f}</div>
                </div>
                <div class="th-card">
                    <div class="th-card-name">EfficientNet-B0</div>
                    <div class="th-card-val">{YOUDEN_THRESHOLDS['efficientnet_b0']:.3f}</div>
                </div>
            </div>
            <div class="device-pill">
                <span><span class="device-dot"></span>Aktif Cihaz</span>
                <span>{device_label}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    def resolve_threshold(model_key: str) -> float:
        if threshold_mode == "Youden-J Optimal":
            return YOUDEN_THRESHOLDS[model_key]
        if threshold_mode == "Varsayılan (0.50)":
            return 0.50
        return float(custom_threshold)

    if model_choice == "ResNet-50":
        selected_keys = ["resnet50"]
    elif model_choice == "EfficientNet-B0":
        selected_keys = ["efficientnet_b0"]
    else:
        selected_keys = ["resnet50", "efficientnet_b0"]

    # Üst Hero Banner (sarı uyarı yok)
    st.markdown(
        f"""
        <div class="hero-card">
            <div>
                <div class="hero-eyebrow">İnönü Üniversitesi • Bilgisayar Mühendisliği • Proje No: 19</div>
                <h1 class="hero-title">Fetal Ultrason Karar Destek Sistemi</h1>
                <div class="hero-sub">
                    Derin Öğrenme Tabanlı Otomatik Sınıflandırma ve Grad-CAM Açıklanabilirlik Arayüzü — Ahmet Utku Karaca
                </div>
            </div>
            <div class="hero-badges">
                <span class="hero-badge">Çıkarım: {device_label}</span>
                <span class="hero-badge">{len(selected_keys)} Model Aktif</span>
                <span class="hero-badge">224×224 Hat</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Görüntü Analizi ve Grad-CAM",
            "Performans ve İstatistik Özeti",
            "Proje Künyesi ve Aşamalar",
        ]
    )

    # ------------------------------------------------------------------
    # SEKME 1: GÖRÜNTÜ ANALİZİ VE GRAD-CAM
    # ------------------------------------------------------------------
    with tab1:
        with st.container(border=True):
            col_src1, col_src2 = st.columns([1.15, 1.85], gap="large")
            with col_src1:
                input_mode = st.radio(
                    "Görüntü Kaynağı",
                    ["Kilitli Test Setinden Örnek Seç", "Kendi Ultrason Görüntünü Yükle"],
                    index=0,
                )

            gray_input = None
            source_name = ""
            ground_truth = "Bilinmiyor"
            apply_prep_default = True

            with col_src2:
                if input_mode == "Kilitli Test Setinden Örnek Seç":
                    samples = get_demo_samples(max_per_class=2)
                    if not samples:
                        st.error("Kilitli test örnekleri bulunamadı.")
                    else:
                        chosen_label = st.selectbox("Hazır Test Örneği", [s["etiket"] for s in samples])
                        chosen = next(s for s in samples if s["etiket"] == chosen_label)
                        sample_type = st.radio(
                            "Örnek Sürümü",
                            ["Ham Görüntü (4 Aşamalı Ön İşleme Uygula)", "Ön İşlenmiş 224×224 (Doğrudan Analiz)"],
                            horizontal=True,
                        )
                        if sample_type.startswith("Ham"):
                            gray_input = read_gray_safe(chosen["ham_yol"])
                            apply_prep_default = True
                        else:
                            gray_input = read_gray_safe(chosen["on_islenmis_yol"])
                            apply_prep_default = False
                        source_name = f"{chosen['temiz_id']} ({chosen['dosya_adi']})"
                        ground_truth = "Malignant" if chosen["gercek_sinif"] == "malignant" else "Normal / Benign"
                else:
                    uploaded = st.file_uploader(
                        "Fetal Ultrason Görüntüsü Yükleyin",
                        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
                    )
                    if uploaded is not None:
                        gray_input = decode_uploaded_gray(uploaded.read())
                        source_name = uploaded.name
                        apply_prep_default = True

            apply_prep = st.toggle(
                "4 Aşamalı Ön İşleme Uygula (224×224 Letterbox + Bilateral + CLAHE + Unsharp)",
                value=apply_prep_default,
            )

        if gray_input is None:
            st.info("Analiz başlatmak için bir görüntü yükleyin veya hazır test örneği seçin.")
        else:
            stages = preprocess_ultrasound(gray_input) if apply_prep else prepare_already_224(gray_input)
            img_224 = stages["nihai"]

            results = []
            for m_key in selected_keys:
                th = resolve_threshold(m_key)
                res = predict_with_gradcam(models_dict[m_key], m_key, img_224, device=device, threshold=th)
                results.append(res)

            st.markdown(
                f"""
                <div class="case-bar">
                    <div class="case-title">Analiz Sonucu: {source_name}</div>
                    <div class="gt-pill">Gerçek Etiket: {ground_truth}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Görüntü + Grad-CAM Panelleri
            with st.container(border=True):
                cols = st.columns(1 + len(results), gap="medium")
                with cols[0]:
                    st.image(img_224, caption="Model Girişi (224×224)", clamp=True, width="stretch")

                for idx, r in enumerate(results, start=1):
                    with cols[idx]:
                        st.image(
                            r["gradcam_overlay"],
                            caption=f"{r['model_label']} Grad-CAM • Aktif Alan Odağı: %{r['active_focus_pct']:.1f}",
                            width="stretch",
                        )

            # Modern Model Sonuç Kartları
            m_cols = st.columns(len(results), gap="medium")
            for idx, r in enumerate(results):
                with m_cols[idx]:
                    render_model_card(r)

            # Alt aksiyon satırı: Ön işleme önizlemesi ve JSON indirme
            with st.expander("4 Aşamalı Görüntü Ön İşleme Adımlarını İncele"):
                p_cols = st.columns(5, gap="small")
                p_specs = [
                    ("1. Ham Görüntü", stages["ham"]),
                    ("2. Ölçekli (224×224)", stages["olcekli"]),
                    ("3. Bilateral Filtre", stages["bilateral"]),
                    ("4. CLAHE Kontrast", stages["clahe"]),
                    ("5. Nihai (Unsharp)", stages["nihai"]),
                ]
                for col_p, (cap, im_p) in zip(p_cols, p_specs):
                    col_p.image(im_p, caption=cap, clamp=True, width="stretch")

            report_payload = {
                "tarih": datetime.now().isoformat(timespec="seconds"),
                "proje": "Proje No: 19 - Fetal Ultrason Otomatik Sınıflandırma",
                "goruntu": source_name,
                "gercek_etiket": ground_truth,
                "on_isleme_uygulandi": bool(apply_prep),
                "cihaz": device_label,
                "tahminler": [
                    {
                        "model": r["model_label"],
                        "tahmin": r["predicted_label"],
                        "esik": round(r["threshold"], 4),
                        "olasilik_malignant": round(r["prob_malignant"], 5),
                        "olasilik_normal_benign": round(r["prob_normal_benign"], 5),
                        "aktif_alan_odak_pct": round(r["active_focus_pct"], 2),
                        "cikarim_suresi_ms": round(r["inference_ms"], 2),
                    }
                    for r in results
                ],
                "not": "Akademik karar destek prototipidir.",
            }
            st.download_button(
                label="Vaka Analiz Raporunu İndir (JSON)",
                data=json.dumps(report_payload, ensure_ascii=False, indent=2).encode("utf-8"),
                file_name=f"vaka_raporu_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
                type="primary",
            )

    # ------------------------------------------------------------------
    # SEKME 2: PERFORMANS VE İSTATİSTİK ÖZETİ
    # ------------------------------------------------------------------
    with tab2:
        st.markdown(
            """
            <div class="kpi-row">
                <div class="kpi-card">
                    <div class="kpi-title">Tekil Ultrason Havuzu</div>
                    <div class="kpi-num">1.334</div>
                    <div class="kpi-desc">999 Malignant • 335 Normal/Benign</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-title">ResNet-50 OOF AUC</div>
                    <div class="kpi-num">0.555</div>
                    <div class="kpi-desc">Youden-J Eşik: 0.721 (Spec %66.3)</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-title">EfficientNet-B0 Boyut</div>
                    <div class="kpi-num">4.01M</div>
                    <div class="kpi-desc">ResNet-50'den 5.86× daha hafif</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-title">Grad-CAM Aktif Odak</div>
                    <div class="kpi-num">~%90</div>
                    <div class="kpi-desc">n=50 dengeli doğrulama görüntüsü</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        metrics_data = load_project_metrics()
        with st.container(border=True):
            st.subheader("Model Karşılaştırması (Kilitli Test, n=267)")
            if "hafta6_karsilastirma" in metrics_data:
                df6 = metrics_data["hafta6_karsilastirma"].copy()
                for col_name in ("model_adi", "Model"):
                    if col_name in df6.columns:
                        df6[col_name] = (
                            df6[col_name]
                            .astype(str)
                            .str.replace(r"\s*\(\d+\.\s*Hafta\)", "", regex=True)
                            .str.strip()
                        )
                st.dataframe(df6, width="stretch", hide_index=True)

            st.subheader("5-Katlı Grup-Duyarlı Çapraz Doğrulama (n=1.334)")
            if "hafta7_ozet" in metrics_data:
                oz7 = metrics_data["hafta7_ozet"]
                rows7 = []
                for mk in ("resnet50", "efficientnet_b0"):
                    m_info = oz7["modeller"][mk]
                    os_d = m_info["ort_std"]
                    rows7.append(
                        {
                            "Model": m_info["model_adi"],
                            "Doğruluk (%)": f"{os_d['accuracy']['ort']*100:.2f} ± {os_d['accuracy']['std']*100:.2f}",
                            "Duyarlılık (%)": f"{os_d['sensitivity']['ort']*100:.2f} ± {os_d['sensitivity']['std']*100:.2f}",
                            "Özgüllük (%)": f"{os_d['specificity']['ort']*100:.2f} ± {os_d['specificity']['std']*100:.2f}",
                            "Dengeli Doğ. (%)": f"{os_d['balanced_accuracy']['ort']*100:.2f} ± {os_d['balanced_accuracy']['std']*100:.2f}",
                            "Macro-F1 (%)": f"{os_d['macro_f1']['ort']*100:.2f} ± {os_d['macro_f1']['std']*100:.2f}",
                            "Val Loss": f"{os_d['val_loss']['ort']:.4f} ± {os_d['val_loss']['std']:.4f}",
                        }
                    )
                st.dataframe(pd.DataFrame(rows7), width="stretch", hide_index=True)

            st.subheader("İstatistiksel t-Testi Sonuçları")
            if "hafta8_ttest" in metrics_data:
                st.dataframe(metrics_data["hafta8_ttest"], width="stretch", hide_index=True)

        st.markdown("#### Doğrulama ve Açıklanabilirlik Grafikleri")
        chart_files = [
            ("5-Katlı Çapraz Doğrulama Özeti", BASE_DIR / "outputs" / "hafta7" / "hafta7_kfold_sonuclari.png"),
            ("ROC Eğrisi, AUC (%95 GA) ve Youden-J", BASE_DIR / "outputs" / "hafta8" / "hafta8_roc_egri_analizi.png"),
            ("İstatistiksel t-Testi Analizi", BASE_DIR / "outputs" / "hafta8" / "hafta8_ttesti_analizi.png"),
            ("Grad-CAM Karşılaştırma (TP / TN / FP / FN)", BASE_DIR / "outputs" / "hafta8" / "hafta8_gradcam_karsilastirma.png"),
        ]
        g1, g2 = st.columns(2, gap="medium")
        for idx_g, (title_g, path_g) in enumerate(chart_files):
            if path_g.exists():
                target_col = g1 if idx_g % 2 == 0 else g2
                with target_col:
                    with st.container(border=True):
                        st.image(str(path_g), caption=title_g, width="stretch")

    # ------------------------------------------------------------------
    # SEKME 3: PROJE KÜNYESİ VE AŞAMALAR
    # ------------------------------------------------------------------
    with tab3:
        with st.container(border=True):
            st.subheader("Proje Künyesi")
            c_info1, c_info2 = st.columns(2, gap="large")
            with c_info1:
                st.markdown(
                    """
                    - **Proje Adı:** Fetal Ultrason Görüntülerinin Derin Öğrenme ile Otomatik Sınıflandırılması
                    - **Proje No:** 19
                    - **Öğrenci:** Ahmet Utku Karaca (02235076092)
                    """
                )
            with c_info2:
                st.markdown(
                    f"""
                    - **Kurum:** İnönü Üniversitesi — Bilgisayar Mühendisliği
                    - **Danışman:** Barış Baykant ALAGÖZ
                    - **Çıkarım Cihazı:** {device_label}
                    - **Veri Seti:** `malignant` (`999`) vs. `normal_benign` (`335`) — toplam **`1.334` tekil görüntü**
                    """
                )

        with st.container(border=True):
            st.subheader("Projenin Aşamaları")
            roadmap = pd.DataFrame(
                [
                    ("Adım 1", "Ham veri envanteri (2.966 dosya), kalite denetimi, maske/çakışma temizliği (→ 1.334 tekil US)"),
                    ("Adım 2", "4 aşamalı ön işleme (224×224 Letterbox, Bilateral, CLAHE, Unsharp), %80/%20 ayrım ve veri çoğaltma"),
                    ("Adım 3", "ResNet-50 ve EfficientNet-B0 modellerinin GPU üzerinde eğitimi ve karşılaştırılması"),
                    ("Adım 4", "Hiperparametre optimizasyonu ve 5-katlı grup-duyarlı çapraz doğrulama"),
                    ("Adım 5", "ROC-AUC (%95 GA), eşleştirilmiş/Welch t-testleri ve Grad-CAM açıklanabilirlik analizleri"),
                    ("Adım 6", "Streamlit tabanlı karar destek demo arayüzü ve sistem dokümantasyonu"),
                ],
                columns=["Aşama", "Yapılan Çalışma"],
            )
            st.dataframe(roadmap, width="stretch", hide_index=True)

        with st.container(border=True):
            st.subheader("Önemli Bilimsel Bulgular ve Sınırlılıklar")
            st.markdown(
                """
                1. Ham veri setinde `benign` ve `normal` klasörlerindeki `335` gerçek ultrason görüntüsü MD5 bazında **%100 birebir aynı** olduğu için bilimsel doğruluk adına **`normal_benign`** olarak tekilleştirilmiştir.
                2. 5-katlı OOF değerlendirmesinde ResNet-50 `AUC = 0.5551` (`%95 GA: 0.5196–0.5908`), EfficientNet-B0 `AUC = 0.5309` (`%95 GA: 0.4955–0.5638`) elde edilmiştir.
                3. Temel piksel istatistikleri (`parlaklık`, `kontrast`, `kenar gradyanı`, `entropi`) açısından iki sınıf arasında anlamlı fark yoktur (`p ≥ 0.146`); buna karşın modellerin **Grad-CAM enerjisinin ~%90'ı** gerçek ultrason alanına odaklanmaktadır.
                4. Gelecekte klinik onaylı, çok merkezli ve gerçek `normal` / `benign` / `malignant` ayrımına sahip harici veri setiyle yeniden eğitim yapılması önerilmektedir.
                """
            )

    st.markdown(
        '<div class="app-footer-note">Akademik karar destek prototipidir • Klinik tanı ve tedavi kararlarında tek başına kullanılmamalıdır • İnönü Üniversitesi Bilgisayar Mühendisliği</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
