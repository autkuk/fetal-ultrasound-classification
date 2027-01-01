# Fetal Ultrason Görüntülerinin Derin Öğrenme ile Otomatik Sınıflandırılması

**İnönü Üniversitesi — Mühendislik Fakültesi — Bilgisayar Mühendisliği Bölümü Bitirme Projesi (Proje No: 19)**

- **Öğrenci:** Ahmet Utku Karaca (02235076092)
- **Danışman:** Barış Baykant ALAGÖZ
- **Modeller:** ResNet-50 & EfficientNet-B0 (Transfer Öğrenme, GPU)
- **Açıklanabilirlik & Arayüz:** Grad-CAM ısı haritaları & Streamlit tabanlı karar destek demo arayüzü

> **Not:** Bu proje akademik amaçlı bir karar destek prototipidir; kesin tıbbi tanı yerine geçmez.

---

## Sistem Mimarisi

![Sistem Mimarisi](outputs/teslim/proje_genel_mimarisi.png)

---

## Proje Aşamaları

1. **Adım 1 — Ham Veri Envanteri, Kalite Denetimi ve Temizleme:**
   2.966 ham dosya salt okunur incelendi; 1.295 maske/anotasyon ve 2 sistem dosyası dışlandı. `benign` ve `normal` klasörlerindeki 335 gerçek ultrason görüntüsünün MD5 bazında %100 birebir aynı olduğu tespit edilerek `normal_benign` sınıfında tekilleştirildi. Sonuçta **1.334 tekil gerçek fetal ultrason görüntüsü** (`999` `malignant`, `335` `normal_benign`) elde edildi.
2. **Adım 2 — Görüntü Ön İşleme, Grup-Duyarlı Ayrım ve Veri Çoğaltma:**
   Tüm görüntülere 4 aşamalı ön işleme hattı uygulandı: en-boy oranı korunarak `224×224` Letterbox ölçekleme, Bilateral filtre, CLAHE kontrast artırma ve Unsharp Masking. 256-bit dHash ile tespit edilen yakın-kopya ardışık kare çiftleri aynı grupta tutularak sızıntısız **%80 eğitim (`1.067`) / %20 kilitli test (`267`)** ayrımı yapıldı; yalnızca eğitim azınlık sınıfına `+531` varyant eklenerek `1:1` denge sağlandı.
3. **Adım 3 — Derin Öğrenme Modellerinin Eğitimi:**
   `ResNet-50` (`23.51M` parametre) ve `EfficientNet-B0` (`4.01M` parametre) modelleri aynı sıfır sızıntılı bölünmede GPU üzerinde iki aşamalı transfer öğrenme ile eğitilip karşılaştırıldı.
4. **Adım 4 — Hiperparametre Optimizasyonu ve 5-Katlı Çapraz Doğrulama:**
   Simetrik çevrimiçi veri çoğaltma altında 3 hiperparametre konfigürasyonu denenmiş ve tüm `1.334` görüntü üzerinde 5-katlı `StratifiedGroupKFold` çapraz doğrulama yürütülmüştür.
5. **Adım 5 — İstatistiksel Analiz ve Grad-CAM Açıklanabilirlik:**
   1.000 tekrarlı katmanlı Bootstrap ile ROC-AUC `%95` güven aralıkları, Youden-J optimal karar eşikleri, eşleştirilmiş ve Welch t-testleri ile `50` dengeli görüntü üzerinde Grad-CAM aktif ultrason alanı odak oranı hesaplandı.
6. **Adım 6 — Karar Destek Demo Arayüzü:**
   Modüler çıkarım motoru (`demo_engine.py`) ve modern temalı 3 sekmeli Streamlit web arayüzü (`app_demo.py`) geliştirilerek GPU üzerinde anlık sınıflandırma, Grad-CAM görselleştirme ve JSON vaka raporu indirme özellikleri eklendi.

---

## Doğrulanmış Sonuç Özeti

### 4 Aşamalı Ön İşleme Kalite Etkisi (`n=1.334`)

| Aktif Bölge Metriği | Ham (Ölçekli) | Ön İşlenmiş | Değişim |
|---|---:|---:|---:|
| Ortalama Parlaklık (0–255) | 39.79 | 60.26 | +%51.5 |
| Kontrast (RMS Std) | 41.37 | 55.86 | +%35.0 |
| Kenar Gradyanı (Sobel) | 60.22 | 84.48 | +%40.3 |
| Shannon Entropisi (bit) | 6.087 | 6.706 | +%10.2 |

### Model Karşılaştırması

| Değerlendirme | Metrik | ResNet-50 | EfficientNet-B0 |
|---|---|---:|---:|
| **Kilitli Test (`n=267`)** | Parametre Sayısı | 23.51M | 4.01M |
| | Doğruluk (Accuracy) | %62.55 | %66.67 |
| | Duyarlılık (Sensitivity) | %79.00 | %82.00 |
| | Özgüllük (Specificity) | %13.43 | %20.90 |
| | Macro-F1 | %45.61 | %51.29 |
| **5-Katlı OOF (`n=1.334`)** | Doğruluk (Ort. ± Std) | %74.81 ± 0.83 | %75.34 ± 0.49 |
| | Dengeli Doğruluk | %52.23 ± 2.26 | %51.79 ± 2.00 |
| | ROC-AUC (%95 GA) | 0.5551 (0.520–0.591) | 0.5309 (0.496–0.564) |
| | Youden-J Optimal Eşik | 0.721 (Spec %66.3) | 0.703 (Spec %60.0) |
| **Grad-CAM (`n=50`)** | Aktif Alan Odak Oranı | %89.8 ± 6.4 | %89.6 ± 7.5 |

- **Eşleştirilmiş t-testi (5 kat):** İki model arasında tüm metriklerde istatistiksel olarak anlamlı fark yoktur (`p ≥ 0.131`).
- **Welch t-testi (Sınıf grupları):** Temel piksel istatistikleri (`parlaklık`, `kontrast`, `gradyan`, `entropi`) iki sınıf arasında anlamlı ayrışmamaktadır (`p ≥ 0.146`). Bu bulgu, ayrım gücünün (`AUC 0.53–0.56`) model mimarisinden değil açık veri setindeki yüksek görsel örtüşmeden kaynaklandığını göstermektedir.

---

## Örnek Çıktı Görselleri

| ROC Eğrisi ve Youden-J | Grad-CAM Karşılaştırması | Demo Motoru Çıktıları |
|---|---|---|
| ![ROC](outputs/hafta8/hafta8_roc_egri_analizi.png) | ![Grad-CAM](outputs/hafta8/hafta8_gradcam_karsilastirma.png) | ![Demo](outputs/hafta9/hafta9_demo_cikti_ornekleri.png) |

---

## Kurulum ve Demo Arayüzünü Çalıştırma

```bash
pip install -r requirements.txt
python -m streamlit run app_demo.py
```

Tarayıcıda otomatik olarak `http://localhost:8501` adresi açılacaktır.

> **Büyük Dosyalar Hakkında:** GitHub dosya boyutu sınırları nedeniyle ham veri seti (`Ultrasound Fetus Dataset/`), ara görüntü klasörleri (`outputs/hafta3/on_islenmis_goruntuler/`, `outputs/hafta4/veri_seti/`) ve eğitilmiş model ağırlıkları (`*.pth`) `.gitignore` ile depo dışında tutulmuştur. Veri seti sağlandığında tüm eğitim ve analiz betikleri (`h1.py` – `h8.py`) yeniden çalıştırılarak ağırlıklar yerel olarak üretilebilir.

---

## Teslim Belgeleri

- **Bitirme Projesi Kitapçığı:** [`Bitirme_Projesi_Kitapcigi_Proje19.docx`](Bitirme_Projesi_Kitapcigi_Proje19.docx)
- **Sunum Dosyası:** [`Bitirme_Projesi_Sunumu_Proje19.pptx`](Bitirme_Projesi_Sunumu_Proje19.pptx)
- **Sistem Dokümantasyonu:** [`SISTEM_DOKUMANTASYONU.md`](SISTEM_DOKUMANTASYONU.md)
