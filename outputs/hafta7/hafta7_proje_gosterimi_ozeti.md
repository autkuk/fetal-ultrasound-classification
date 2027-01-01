# 7. Hafta (İP 4.1) Proje Gösterimi Raporu

**Proje:** Fetal Ultrason Görüntülerinin Derin Öğrenme ile Otomatik Sınıflandırılması (Proje No: 19)  
**Öğrenci:** Ahmet Utku Karaca (02235076092)  
**İş Paketi:** İP 4.1 — Hiperparametre Optimizasyonu ve 5-Katlı Grup-Duyarlı Çapraz Doğrulama

---

## a) Gelişme Özeti

1. **Sistematik Hiperparametre Optimizasyonu (Kat-1 | EfficientNet-B0):**
   - 5. ve 6. haftadaki asimetrik çevrimdışı çoğaltma kaynaklı aşırı öğrenmeyi gidermek için tüm sınıflara **simetrik çevrimiçi veri çoğaltma** uygulandı ve 3 farklı konfigürasyon (`HP1_Temel_Agirliksiz`, `HP2_Dengeli_Agirlikli`, `HP3_Yumusak_YuksekReg`) karşılaştırıldı:

| Konfigürasyon | Sınıf Ağırlığı | Dropout / WD | Doğruluk | Duyarlılık | Özgüllük | Dengeli Doğ. | Macro-F1 | Seçim Skoru | Val Loss |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`HP1_Temel_Agirliksiz` ★** | Yok | `0.4 / 1e-4` | `%73.03` | `%93.50` | `%11.94` | `%52.72` | `%51.02` | **`0.5187`** | **`0.6259`** |
| `HP2_Dengeli_Agirlikli` | Ters Frekans | `0.5 / 1e-3` | `%65.92` | `%80.50` | **`%22.39`** | `%51.44` | **`%51.38`** | `0.5141` | `0.6876` |
| `HP3_Yumusak_YuksekReg` | Kök Ters | `0.5 / 5e-3` | `%71.54` | `%91.00` | `%13.43` | `%52.22` | `%50.94` | `0.5158` | `0.6504` |

   - Seçim ölçütü (`0.5 * Dengeli Doğruluk + 0.5 * Macro-F1`) ile **`HP1_Temel_Agirliksiz`** seçildi.

2. **Grup-Duyarlı 5-Katlı Çapraz Doğrulama (`StratifiedGroupKFold`, `n = 1.334`):**
   - Tüm 5 katta `grup_id` ve `MD5` sızıntısının **`0`** olduğu `assert` ile doğrulandı; toplam GPU süresi **`808.7 saniye`**.

| Metrik (Ortalama ± Std) | ResNet-50 (5-Kat) | EfficientNet-B0 (5-Kat) |
|---|---:|---:|
| **Doğruluk (Accuracy)** | `%74.81 ± 0.83` | **`%75.34 ± 0.49`** |
| **Duyarlılık (Malignant)** | `%97.60 ± 2.22` | **`%99.10 ± 1.08`** |
| **Özgüllük (Normal/Benign)** | **`%6.87 ± 6.30`** | `%4.48 ± 5.06` |
| **Kesinlik (Precision)** | **`%75.78 ± 0.93`** | `%75.59 ± 0.80` |
| **F1-Skoru (Malignant)** | `%85.30 ± 0.57` | **`%85.75 ± 0.13`** |
| **Macro-F1** | **`%48.27 ± 4.71`** | `%46.79 ± 4.30` |
| **Dengeli Doğruluk** | **`%52.23 ± 2.26`** | `%51.79 ± 2.00` |
| **Val Loss** | **`0.5902 ± 0.0115`** | `0.5934 ± 0.0081` |
| **OOF Karışıklık (`TN/FP/FN/TP`)** | `23 / 312 / 24 / 975` | `15 / 320 / 9 / 990` |

   - Tüm `1.334` görüntü için her iki modelin **Out-of-Fold (OOF)** olasılık ve tahminleri 8. hafta analizleri için `hafta7_oof_tahminleri.csv` dosyasına kaydedildi.

3. **Üretilen 7. Hafta Çıktıları:**
   - Eğitim ve doğrulama betiği: `h7.py`
   - En iyi kat model ağırlıkları: `outputs/hafta7/en_iyi_resnet50_kfold.pth`, `outputs/hafta7/en_iyi_efficientnet_b0_kfold.pth`
   - Tablolar ve JSON: `outputs/hafta7/hafta7_hiperparametre_arama.csv`, `outputs/hafta7/hafta7_kfold_detay.csv`, `outputs/hafta7/hafta7_oof_tahminleri.csv`, `outputs/hafta7/hafta7_kfold_ozet.json`
   - Grafikler: `outputs/hafta7/hafta7_hiperparametre_optimizasyonu.png`, `outputs/hafta7/hafta7_kfold_sonuclari.png`

---

## b) Sorunlar ve Çözümler

| # | Tespit Edilen Sorun / Bilimsel Bulgu | Yapılan Müdahale ve Akademik Değerlendirme |
|---|---|---|
| 1 | **`%74.8–75.3` doğruluğun yanıltıcı olması (çoğunluk sınıfı eğilimi):** Veri setinde `malignant` oranı zaten `999 / 1.334 = %74.89` olduğundan, `HP1` ile eğitilen iki model neredeyse tüm görüntüleri `malignant` tahmin etmiş (`%97.6–99.1` duyarlılık, `%4.5–6.9` özgüllük) ve **Dengeli Doğruluk `%51.8–52.2`** düzeyinde kalmıştır. | Doğruluk tek başına raporlanmayıp **Dengeli Doğruluk, Özgüllük ve Macro-F1** birlikte sunuldu. 5. ve 6. haftalara kıyasla `val_loss` belirgin düşmüş (`0.86`/`0.70` → `0.59`), katlar arası standart sapma çok daralmıştır (`±0.49`–`±0.83`), ancak `%85+` gerçek sınıflandırma hedefine ulaşılamamıştır. |
| 2 | **Veri seti kökenli görsel örtüşme:** Sınıf ağırlıklı `HP2` özgüllüğü `%22.4`'e yükseltmesine rağmen Dengeli Doğruluk yine `%51.4`'te kalmıştır. Aynı şekilde 7. hafta ön teşhisinde dondurulmuş ResNet-50 özellikleri üzerinde `LinearProbe` taraması da `AUC ~0.46–0.48` vermiştir. | Bu sonuç, performans sınırının model kapasitesinden ziyade mevcut veri setindeki `malignant` ve `normal_benign` sınıflarının yüksek görsel örtüşmesinden (ve 1. haftada saptanan etiket kalitesi sorunlarından) kaynaklandığını nesnel olarak göstermektedir. |
| 3 | **Sonraki adım ihtiyacı:** İki modelin istatistiksel olarak birbirinden veya rastgele tahminden farklı olup olmadığının ve görüntüde hangi bölgelere odaklandığının görsel/istatistiksel kanıtı gerekmektedir. | **8. haftada (İP 4.2)** kaydedilen `hafta7_oof_tahminleri.csv` ve en iyi kat ağırlıkları üzerinden **ROC eğrileri (AUC), eşleştirilmiş t-testi ve Grad-CAM** ısı haritaları üretilerek bulgular akademik olarak tamamlanacaktır. |
