# 8. Hafta (İP 4.2) Proje Gösterimi Raporu

**Proje:** Fetal Ultrason Görüntülerinin Derin Öğrenme ile Otomatik Sınıflandırılması (Proje No: 19)  
**Öğrenci:** Ahmet Utku Karaca (02235076092)  
**İş Paketi:** İP 4.2 — ROC Eğrisi, İstatistiksel t-Testi ve Grad-CAM Analizleri

---

## a) Gelişme Özeti

1. **ROC Eğrisi, AUC (%95 Bootstrap GA) ve Youden-J Eşik Analizi (`h8.py`):**

| Model / Değerlendirme Kümesi | ROC-AUC (%95 GA) | Youden-J | Optimal Eşik | Sens. / Spec. | Dengeli Doğ. |
|---|---:|---:|---:|---:|---:|
| **ResNet-50 (5-Kat OOF, `n=1.334`)** | **`0.5551`** (`0.5196–0.5908`) | `0.1061` | `0.721` | `%44.3 / %66.3` | `%55.3` |
| **EfficientNet-B0 (5-Kat OOF, `n=1.334`)** | `0.5309` (`0.4955–0.5638`) | `0.0825` | `0.703` | `%48.2 / %60.0` | `%54.1` |
| **ResNet-50 (Kilitli Test H5, `n=267`)** | `0.5064` (`0.4310–0.5820`) | `0.1104` | `0.975` | `%18.5 / %92.5` | `%55.5` |
| **EfficientNet-B0 (Kilitli Test H6, `n=267`)** | `0.4959` (`0.4135–0.5790`) | `0.0792` | `0.399` | `%91.5 / %16.4` | `%54.0` |

   - 5-katlı OOF değerlendirmesinde ResNet-50'nin %95 güven aralığı alt sınırı `0.50` üstündedir (`0.5196–0.5908`); bu, zayıf fakat rastgeleden istatistiksel olarak yüksek bir ayrım gücünü işaret etmektedir.

2. **İstatistiksel t-Testi Analizleri:**
   - **Eşleştirilmiş t-Testi (ResNet-50 vs. EfficientNet-B0, 5 Kat, `df=4`):** Doğruluk (`p=0.281`), Duyarlılık (`p=0.131`), Özgüllük (`p=0.347`), Macro-F1 (`p=0.438`), Dengeli Doğruluk (`p=0.637`) ve Kat ROC-AUC (`p=0.458`) metriklerinin hiçbirinde **istatistiksel olarak anlamlı fark yoktur (`p > 0.05`)**.
   - **İki Gruplu Welch t-Testi (`Anomali_Var / Malignant`, `n=999` vs. `Normal_Benign`, `n=335`):**
     - `ResNet-50 OOF P(Malignant)`: **`t = +3.669, p = 0.00027, d = +0.234`** (**Anlamlı, `p < 0.05`**)
     - `EfficientNet-B0 OOF P(Malignant)`: **`t = +2.004, p = 0.04553, d = +0.129`** (**Anlamlı, `p < 0.05`**)
     - Ön işlenmiş temel görüntü özellikleri (`parlaklık: p=0.933`, `kontrast: p=0.146`, `kenar gradyanı: p=0.242`, `entropi: p=0.708`): **Anlamlı fark yoktur**.

3. **Grad-CAM Açıklanabilirlik ve Aktif Alan Odak Analizi:**
   - `50` dengeli görüntü (`25 malignant`, `25 normal_benign`) üzerinde ortalama ısı haritası enerjisinin aktif ultrason bölgesine (`piksel > 0`) düşme oranı:
     - **ResNet-50 (`layer4[-1]`):** **`%89.8 ± 6.4`**
     - **EfficientNet-B0 (`features[-1]`):** **`%89.6 ± 7.5`**
   - Temsili `TP`, `TN`, `FP`, `FN` örnekleri yan yana görselleştirilerek her iki modelin siyah letterbox dolgusu yerine ağırlıklı olarak gerçek ultrason alanına ve özellikle ResNet-50'nin `TP`/`FP`'de fetal baş merkezine odaklandığı doğrulandı.

4. **Üretilen 8. Hafta Çıktıları:**
   - Analiz betiği: `h8.py`
   - Tablolar ve JSON: `outputs/hafta8/hafta8_ttesti_sonuclari.csv`, `outputs/hafta8/hafta8_analiz_ozeti.json`
   - Grafikler: `outputs/hafta8/hafta8_roc_egri_analizi.png`, `outputs/hafta8/hafta8_ttesti_analizi.png`, `outputs/hafta8/hafta8_gradcam_karsilastirma.png`

---

## b) Sorunlar ve Çözümler

| # | Tespit Edilen Bulgu / Sorun | Bilimsel Yorum ve Çözüm |
|---|---|---|
| 1 | **Sınıflar arası düşük ROC-AUC (`0.53–0.56`) ve temel görüntü özelliklerinde fark olmaması (`p >= 0.146`):** Welch t-testinde parlaklık, kontrast, gradyan ve entropi açısından iki sınıf arasında anlamlı fark çıkmadı. | Bu bulgu, 7. haftada gözlemlenen düşük dengeli doğruluğun nedenini nicel olarak kanıtladı: sorun model yetersizliği değil, mevcut veri setindeki `malignant` ve `normal_benign` sınıflarının yüksek görsel örtüşmesidir. |
| 2 | **Varsayılan `0.50` karar eşiğinin çoğunluk sınıfı yanlılığı yaratması:** OOF olasılıkları `0.69–0.71` bandında toplandığı için `0.50` eşiğinde özgüllük `%4–7` düzeyinde kaldı. | Youden-J eşik analizi ile (`0.721` / `0.703`) özgüllük `%60.0–66.3` bandına taşınabilir; **9. haftada** hekim karar destek demo arayüzünde kullanıcıya eşik ayarı ve Grad-CAM ısı haritası şeffafça sunulacaktır. |
| 3 | **Hatalı tahminlerde (`FP`/`FN`) görsel odak sapması:** Grad-CAM incelemesinde `EfficientNet-B0`'ın `TN`/`FP`/`FN` örneklerinde ısı haritasını zaman zaman görüntü kenarlarına dağıttığı görüldü. | Hekim karar destek arayüzünde (9. hafta) yalnızca olasılık yüzdesi değil, **Grad-CAM ısı haritası** ve **klinik sınırlılık uyarısı** birlikte gösterilerek yorumlanabilirlik artırılacaktır. |
