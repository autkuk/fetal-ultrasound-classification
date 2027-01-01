# Fetal Ultrason Görüntülerinin Derin Öğrenme ile Otomatik Sınıflandırılması — Sistem Dokümantasyonu

- **Proje No:** 19
- **Öğrenci:** Ahmet Utku Karaca (02235076092)
- **Ortam:** Windows 11 | Python 3.13.14 | PyTorch `2.14.1+cu126` | Torchvision `0.29.1+cu126` | Streamlit `1.57.0`
- **Donanım:** `GPU` (CUDA 12.6)
- **Son Güncelleme:** 9. Hafta (İP 5 — Final)

> **Klinik Sorumluluk Reddi:** Bu sistem yalnızca akademik amaçlı bir **hekim karar destek prototipidir**. Kesin tıbbi tanı yerine geçmez; model çıktıları mutlaka Grad-CAM ısı haritaları ve uzman hekim değerlendirmesiyle birlikte yorumlanmalıdır.

---

## 1. Sistem Mimarisi

```mermaid
flowchart LR
    A["Ham Veri Havuzu\n(2.966 dosya)"] --> B["1–2. Hafta: Denetim ve Temizlik\n(1.334 tekil gerçek US)"]
    B --> C["3. Hafta: 4 Aşamalı Ön İşleme\n(224x224 Letterbox + Bilateral\n+ CLAHE + Unsharp)"]
    C --> D["4. Hafta: Grup-Duyarlı %80/%20 Ayrım\n(1.067 Eğitim / 267 Kilitli Test\n+531 Eğitim Çoğaltma)"]
    D --> E["5–6. Hafta: Transfer Öğrenme\n(ResNet-50 vs. EfficientNet-B0)"]
    C --> F["7. Hafta: Hiperparametre ve\n5-Katlı StratifiedGroupKFold"]
    F --> G["8. Hafta: ROC-AUC, t-Testi\nve Grad-CAM Analizi"]
    G --> H["9. Hafta: Streamlit Demo Arayüzü\n(demo_engine.py + app_demo.py)"]
```

---

## 2. Proje Dizin ve Dosya Yapısı

```text
D:\Dersler\bitirme projesi\
├── h1.py                         # 1. Hafta: Ham veri envanteri, kalite, çakışma ve heterojenlik denetimi
├── h2.py                         # 2. Hafta: Veri temizleme, MD5 + 256-bit dHash tekilleştirme ve nihai etiket tablosu
├── h3.py                         # 3. Hafta: 4 aşamalı ön işleme (224x224 Letterbox, Bilateral, CLAHE, Unsharp)
├── h4.py                         # 4. Hafta: Grup-duyarlı %80/%20 ayrım ve eğitim azınlık sınıfına veri çoğaltma
├── h5.py                         # 5. Hafta: ResNet-50 GPU eğitimi (FP16 AMP)
├── h6.py                         # 6. Hafta: EfficientNet-B0 eğitimi ve ResNet-50 karşılaştırması
├── h7.py                         # 7. Hafta: Hiperparametre optimizasyonu ve 5-katlı StratifiedGroupKFold
├── h8.py                         # 8. Hafta: ROC-AUC (%95 GA, Youden-J), eşleştirilmiş/Welch t-testleri ve Grad-CAM
├── demo_engine.py                # 9. Hafta: Modüler ön işleme, model yükleme ve Grad-CAM çıkarım motoru
├── app_demo.py                   # 9. Hafta: Streamlit Hekim Karar Destek Demo Arayüzü
├── h9_dogrulama.py               # 9. Hafta: Demo motoru uçtan uca doğrulama ve örnek görsel üretici
├── SISTEM_DOKUMANTASYONU.md      # Proje genel sistem dokümantasyonu (bu dosya)
└── outputs/
    ├── hafta1/                   # Envanter CSV, kalite & heterojenlik grafikleri, hafta1 özeti
    ├── hafta2/                   # Nihai etiket tablosu, dışlanan kayıtlar günlüğü, temizlik grafiği
    ├── hafta3/                   # 1.334 ön işlenmiş PNG, kalite metrikleri CSV & grafikleri
    ├── hafta4/                   # veri_seti/{train,test}/{malignant,normal_benign}/, ayrım tabloları & grafikleri
    ├── hafta5/                   # resnet50_en_iyi_model.pth, eğitim geçmişi, test tahminleri & grafikleri
    ├── hafta6/                   # efficientnet_b0_en_iyi_model.pth, karşılaştırma CSV & grafikleri
    ├── hafta7/                   # en_iyi_{resnet50,efficientnet_b0}_kfold.pth, HP arama, OOF tahminleri & grafikleri
    ├── hafta8/                   # t-testi CSV, analiz özeti JSON, ROC / t-testi / Grad-CAM grafikleri
    └── hafta9/                   # hafta9_demo_dogrulama.json, hafta9_demo_cikti_ornekleri.png, hafta9 özeti
```

---

## 3. Kurulum ve Çalıştırma Talimatları

### 3.1 Gereksinimler
- Python 3.13 (Windows 11)
- PyTorch CUDA (`torch 2.14.1+cu126`, `torchvision 0.29.1+cu126`)
- `opencv-python`, `numpy`, `pandas`, `matplotlib`, `scipy`, `scikit-learn`, `pillow`, `streamlit`

### 3.2 Demo Arayüzünü Başlatma
> **Not:** Bu ortamda `streamlit` komutu doğrudan `PATH`'te bulunmadığından modül olarak (`python -m streamlit`) çalıştırılmalıdır.

```powershell
cd "D:\Dersler\bitirme projesi"
python -m streamlit run app_demo.py
```

### 3.3 Haftalık Betikleri Yeniden Çalıştırma
```powershell
python h1.py          # 1. Hafta envanter ve kalite denetimi
python h2.py          # 2. Hafta temizlik ve nihai etiket tablosu
python h3.py          # 3. Hafta 4 aşamalı ön işleme
python h4.py          # 4. Hafta grup-duyarlı %80/%20 ayrım ve çoğaltma
python h5.py          # 5. Hafta ResNet-50 GPU eğitimi
python h6.py          # 6. Hafta EfficientNet-B0 eğitimi ve karşılaştırma
python h7.py          # 7. Hafta hiperparametre arama ve 5-katlı CV
python h8.py          # 8. Hafta ROC, t-testi ve Grad-CAM analizleri
python h9_dogrulama.py # 9. Hafta demo motoru uçtan uca doğrulama
```

---

## 4. 1–9. Haftalar Doğrulanmış Sayısal Özet

| Hafta / İP | Aşama | Temel Doğrulanmış Çıktı |
|---|---|---|
| **1. Hafta (İP 1.1)** | Ham Veri Denetimi | `2.966` ham dosya (`2.964` PNG + `2` `Thumbs.db`), `1.295` maske/anotasyon, `benign`–`normal` %100 MD5 çakışması (`335/335`). |
| **2. Hafta (İP 1.2)** | Temizleme ve Etiketleme | **`1.334` tekil gerçek US** (`999` `malignant`, `335` `normal_benign`), `1.632` izlenebilir dışlama, `0` sınıflar arası yakın-kopya. |
| **3. Hafta (İP 2.1)** | Ön İşleme | `1.334/1.334` `224×224 uint8`; Parlaklık `+%51.5`, Kontrast `+%35.0`, Kenar Gradyanı `+%40.3`, Entropi `+%10.2`. |
| **4. Hafta (İP 2.2)** | Ayrım ve Dengeleme | `1.067` orijinal eğitim / `267` kilitli test (`0/6` bölünen yakın çift); yalnızca eğitime `+531` → `1.598` (`1:1` denge). |
| **5. Hafta (İP 3.1)** | ResNet-50 (GPU) | `128.0 sn`, `1722.4 MB` VRAM; Test: Doğruluk `%62.55`, Duyarlılık `%79.00`, Özgüllük `%13.43`, Macro-F1 `%45.61`. |
| **6. Hafta (İP 3.2)** | EfficientNet-B0 vs. ResNet-50 | `4.01M` param (`5.86x` hafif), `126.9 sn`, `1494.5 MB` VRAM; Test: Doğruluk `%66.67`, Duyarlılık `%82.00`, Özgüllük `%20.90`, Macro-F1 `%51.29`. |
| **7. Hafta (İP 4.1)** | HP Optimizasyonu + 5-Kat CV | `HP1` seçildi (`808.7 sn`). ResNet-50: `%74.81 ± 0.83` (Dengeli `%52.23`); EfficientNet-B0: `%75.34 ± 0.49` (Dengeli `%51.79`). |
| **8. Hafta (İP 4.2)** | ROC, t-Testi ve Grad-CAM | OOF AUC: ResNet `0.5551` (`0.520–0.591`), EffNet `0.5309` (`0.496–0.564`); Model farkı `p >= 0.13` (anlamsız); Welch P(Mal) anlamlı (`p=0.00027` / `0.04553`); Grad-CAM aktif alan odağı `~%89.8` / `%89.6`. |
| **9. Hafta (İP 5)** | Demo ve Dokümantasyon | Streamlit sağlık testi `200 OK`; GPU ısınma sonrası çıkarım+Grad-CAM: ResNet `~19.6–20.5 ms`, EffNet `~26.5–29.9 ms`. |

---

## 5. Bilimsel Sınırlılıklar ve Gelecek Çalışmalar

1. **Veri Seti Kaynaklı Sınıf Ayrım Sınırı:** Ham veride `benign` ve `normal` görüntülerinin %100 birebir aynı olması nedeniyle 2 sınıflı (`malignant` vs. `normal_benign`) yapıya geçilmiştir. Welch t-testinde temel görüntü istatistikleri (`parlaklık`, `kontrast`, `gradyan`, `entropi`) arasında anlamlı fark bulunmamış (`p >= 0.146`), 5-katlı ROC-AUC değerleri `0.53–0.56` bandında kalmıştır.
2. **Çoğunluk Sınıfı Eğilimi ve Eşik Seçimi:** `0.50` varsayılan eşiği `malignant` lehine yüksek yanlış pozitif üretmektedir; Youden-J eşikleri (`0.721` / `0.703`) özgüllüğü `%60–66` bandına taşımaktadır.
3. **Gelecek Çalışma Önerileri:**
   - Çok merkezli, uzman radyolog onaylı ve gerçek `normal` / `benign` / `malignant` ayrımına sahip harici veri seti ile eğitim ve dış doğrulama.
   - Görüntü bazlı sınıflandırma yanında klinik meta verilerin (gebelik haftası, biyometrik ölçümler) çok kipli (*multimodal*) modellerde birleştirilmesi.
   - Ön işlenmiş görüntülerde `Grad-CAM++` / `Integrated Gradients` gibi daha ince çözünürlüklü açıklanabilirlik yöntemlerinin karşılaştırılması.
