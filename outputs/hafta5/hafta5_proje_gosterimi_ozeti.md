# 5. Hafta (İP 3.1) Proje Gösterimi Raporu

**Proje:** Fetal Ultrason Görüntülerinin Derin Öğrenme ile Otomatik Sınıflandırılması (Proje No: 19)  
**Öğrenci:** Ahmet Utku Karaca (02235076092)  
**İş Paketi:** İP 3.1 — ResNet-50 Modelinin Yerel GPU Üzerinde Eğitimi

---

## a) Gelişme Özeti

1. **Yerel NVIDIA RTX GPU Ortamının Kurulumu:**
   - `NVIDIA GeForce RTX 4050 Laptop GPU` (6 GB VRAM) için CUDA 12.6 destekli **PyTorch `2.14.1+cu126`** ve **Torchvision `0.29.1+cu126`** kuruldu ve `torch.cuda.is_available() == True` olarak doğrulandı.

2. **Sıfır Sızıntılı İç Doğrulama Ayrımı ve İki Aşamalı ResNet-50 Eğitimi (`h5.py`):**
   - 4. haftadaki `1.598` eğitim kaydı içindeki orijinal görüntülerden `grup_id` bazlı `%15` iç doğrulama ayrımı yapıldı; doğrulama grubuna düşen görüntülerin çoğaltılmış kopyaları eğitimden tamamen çıkarıldı (`1.361` iç eğitim, `160` orijinal iç doğrulama, `267` kilitli test; ortak `grup_id`/`temiz_id` = `0`).
   - ImageNet1K-V2 ön eğitimli **ResNet-50** (`Dropout(0.4) + Linear(2048, 2)`) modeli FP16 karma hassasiyet (`torch.amp`) ile iki aşamada eğitildi: **5 epoch ısınma** (sadece son katman) + **ince ayar** (`AdamW` diferansiyel öğrenme oranı + `CosineAnnealingLR` + `Early Stopping`).
   - Toplam **21 epoch** sonunda (`14. epoch` en iyi ağırlık) eğitim **`128.0 saniyede`** tamamlandı ve tepe VRAM kullanımı **`1722.4 MB`** olarak ölçüldü.

3. **Kilitli Test Seti Doğrulama Sonuçları (`n = 267`):**
   - **Doğruluk (Accuracy):** **`%62.55`** (`Hedef: >= %85.00`)
   - **Duyarlılık (Sensitivity - Malignant):** **`%79.00`** (`158 / 200`)
   - **Özgüllük (Specificity - Normal/Benign):** **`%13.43`** (`9 / 67`)
   - **Kesinlik (Precision):** **`%73.15`**
   - **F1-Skoru (Malignant) / Macro-F1:** **`%75.96`** / **`%45.61`**
   - **Karışıklık Matrisi:** `TN = 9`, `FP = 58`, `FN = 42`, `TP = 158`

4. **Üretilen 5. Hafta Çıktıları:**
   - Eğitim betiği: `h5.py`
   - En iyi model ağırlığı: `outputs/hafta5/resnet50_en_iyi_model.pth`
   - Eğitim geçmişi ve test tahminleri: `outputs/hafta5/hafta5_egitim_gecmisi.csv`, `outputs/hafta5/hafta5_test_tahminleri.csv`
   - Metrik özeti: `outputs/hafta5/hafta5_resnet50_metrikler.json`
   - Grafikler: `outputs/hafta5/hafta5_resnet50_egitim_egrileri.png`, `outputs/hafta5/hafta5_resnet50_test_sonuclari.png`

---

## b) Sorunlar ve Çözümler

| # | Karşılaşılan Sorun | Uygulanan Çözüm ve Sonraki Hafta Planı |
|---|---|---|
| 1 | **Ortamda PyTorch CUDA eksikliği ve yavaş indirme:** Python 3.13 ortamında `torch` kurulu değildi. | `cu126` indeksinden CUDA destekli `torch 2.14.1+cu126` kurularak RTX 4050 GPU donanım hızlandırması aktif edildi (`128 sn` toplam eğitim süresi). |
| 2 | **Aşırı öğrenme (Overfitting) ve düşük özgüllük (`%13.43`):** Eğitim doğruluğu `%98.6`'ya çıkarken doğrulama kaybı 8. epoch sonrası `0.62`'den `0.83–0.94` bandına yükseldi; model testte `normal_benign` örneklerinin çoğunu (`58/67`) `malignant` olarak tahmin etti. | **5. haftada** erken durdurma (`patience=7`) ve `14. epoch` en iyi ağırlık seçimiyle en kötü sapma sınırlandı. **6. ve 7. haftalarda** daha hafif/düzenlileştirilmiş **EfficientNet** mimarisiyle karşılaştırma yapılacak; ayrıca eğitim kümesindeki sentetik çoğaltma bağımlılığını azaltan sınıf ağırlıklı kayıp / eşik kalibrasyonu ve hiperparametre optimizasyonu (`İP 4.1`) test edilecektir. |
| 3 | **Çoğaltılmış kopyaların doğrulamaya sızma riski:** 4. haftadaki çoğaltılmış görüntüler doğrulama setine sızabilirdi. | `grup_id` bazlı ayrım yapılarak doğrulamaya düşen `160` orijinal görüntünün tüm çoğaltılmış kopyaları iç eğitim setinden dışlandı (`0` sızıntı). |
| 4 | **6 GB VRAM ve Windows çoklu işlem kısıtları:** Büyük batch veya `DataLoader` alt süreçleri Windows'ta bellek/kilit hatası verebiliyordu. | `224x224` görüntüler RAM'e ön-yüklenip `num_workers=0` ve FP16 karma hassasiyet (`AMP`) kullanıldı; VRAM `1.72 GB` ile sınırlı kaldı. |
