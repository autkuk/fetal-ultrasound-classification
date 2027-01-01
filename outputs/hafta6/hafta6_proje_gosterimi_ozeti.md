# 6. Hafta (İP 3.2) Proje Gösterimi Raporu

**Proje:** Fetal Ultrason Görüntülerinin Derin Öğrenme ile Otomatik Sınıflandırılması (Proje No: 19)  
**Öğrenci:** Ahmet Utku Karaca (02235076092)  
**İş Paketi:** İP 3.2 — EfficientNet-B0 Eğitimi ve ResNet-50 ile Karşılaştırma

---

## a) Gelişme Özeti

1. **Adil Karşılaştırma Protokolü (`h6.py`):**
   - 5. haftadaki ResNet-50 deneyine birebir eşit koşullar kuruldu: aynı grup-duyarlı bölünme (`1.361` iç eğitim, `160` orijinal iç doğrulama, `267` kilitli test; `0` sızıntı), aynı `CrossEntropyLoss(label_smoothing=0.05)`, aynı FP16 karma hassasiyet (`AMP`), aynı 2 aşamalı eğitim (5 epoch ısınma + `Early Stopping patience=7` ile ince ayar) ve aynı model seçim kriteri (`val_macro_f1`).
   - ImageNet1K-V1 ön eğitimli **EfficientNet-B0** (`4.01M` parametre, `Dropout(0.4) + Linear(1280, 2)`) yerel `NVIDIA GeForce RTX 4050 Laptop GPU` üzerinde **18 epoch** sonunda (`11. epoch` en iyi ağırlık) **`126.9 saniyede`** eğitildi (`1494.5 MB` tepe VRAM).

2. **ResNet-50 vs. EfficientNet-B0 Doğrudan Karşılaştırma (`n = 267` Kilitli Test):**

| Metrik / Kaynak | ResNet-50 (5. Hafta) | EfficientNet-B0 (6. Hafta) | Fark |
|---|---:|---:|---:|
| Parametre Sayısı | `23.51M` | **`4.01M`** | `5.86x` daha hafif |
| Eğitim Süresi (sn) | `128.0 sn` | **`126.9 sn`** | `-1.1 sn` |
| Maks. GPU VRAM (MB) | `1722.4 MB` | **`1494.5 MB`** | `-227.9 MB` (`-%13.2`) |
| Test Kaybı (Loss) | `0.8603` | **`0.6970`** | `-0.1633` |
| Doğruluk (Accuracy) | `%62.55` | **`%66.67`** | `+4.12 puan` |
| Duyarlılık (Sensitivity) | `%79.00` | **`%82.00`** | `+3.00 puan` |
| Özgüllük (Specificity) | `%13.43` | **`%20.90`** | `+7.47 puan` |
| Kesinlik (Precision) | `%73.15` | **`%75.58`** | `+2.43 puan` |
| F1-Skoru (Malignant) | `%75.96` | **`%78.66`** | `+2.70 puan` |
| Macro-F1 | `%45.61` | **`%51.29`** | `+5.68 puan` |
| Karışıklık (`TN / FP / FN / TP`) | `9 / 58 / 42 / 158` | **`14 / 53 / 36 / 164`** | Daha az hata (`89` vs `100`) |

   - **Tahmin Uyuşma Dökümü:** İkisi de doğru `141`, yalnızca ResNet-50 doğru `26`, yalnızca EfficientNet-B0 doğru `37`, ikisi de hatalı `63`.

3. **Üretilen 6. Hafta Çıktıları:**
   - Eğitim ve karşılaştırma betiği: `h6.py`
   - En iyi EfficientNet-B0 ağırlığı: `outputs/hafta6/efficientnet_b0_en_iyi_model.pth`
   - Tablolar ve metrikler: `outputs/hafta6/hafta6_egitim_gecmisi.csv`, `outputs/hafta6/hafta6_test_tahminleri.csv`, `outputs/hafta6/hafta6_efficientnet_metrikler.json`, `outputs/hafta6/hafta6_model_karsilastirma.csv`
   - Grafikler: `outputs/hafta6/hafta6_efficientnet_egitim_egrileri.png`, `outputs/hafta6/hafta6_efficientnet_test_sonuclari.png`, `outputs/hafta6/hafta6_resnet_vs_efficientnet_karsilastirma.png`

---

## b) Sorunlar ve Çözümler

| # | Tespit Edilen Sorun / Bulgu | Çözüm ve Sonraki Hafta (İP 4.1) Planı |
|---|---|---|
| 1 | **Her iki modelde `%85` hedefinin altında kalma ve düşük özgüllük (`%13.4` / `%20.9`):** EfficientNet-B0 tüm metriklerde ResNet-50'yi geçmesine rağmen iki model de `normal_benign` sınıfını `malignant` lehine yüksek oranda yanlış sınıflandırmaktadır (`58/67` ve `53/67`). | Bu durum veri setinde sınıflar arası görsel ayrımın zor olduğunu ve tek bölünmeli ilk eğitimlerde aşırı öğrenme (`val_loss` artışı) oluştuğunu göstermektedir. **7. haftada (İP 4.1)** k-katlı çapraz doğrulama, daha güçlü düzenlileştirme, sınıf ağırlığı / kayıp ayarı ve karar eşiği/hiperparametre optimizasyonu sistematik olarak uygulanacaktır. |
| 2 | **EfficientNet-B0 ilk epoch derleme ısınması:** Aşama 1 ilk epoch (`15.2s`) ve Aşama 2 ilk epoch (`29.5s`) cuDNN/AMP derleme süresi nedeniyle uzun görünmüştür; sonraki epoch'lar `~5.6s/epoch` hızıyla ResNet-50'den (`~7.0s/epoch`) daha hızlı tamamlanmıştır. | Performans kıyaslamasında toplam sürenin yanında parametre sayısı (`5.86x` daha hafif) ve tepe VRAM (`-%13.2`) metrikleri de raporlanarak verimlilik adil biçimde sunulmuştur. |
| 3 | **Tek model tahmin sınırları:** `26` görüntüde yalnızca ResNet-50, `37` görüntüde yalnızca EfficientNet-B0 doğru tahmin yapmıştır. | İki mimarinin tamamlayıcı özellikler öğrendiği görülmüştür; 7. ve 8. haftalarda hiperparametre optimizasyonu ve istatistiksel karşılaştırma (t-testi, ROC, Grad-CAM) yapılacaktır. |
