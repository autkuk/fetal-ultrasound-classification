# 3. Hafta (İP 2.1) Proje Gösterimi Raporu

**Proje:** Fetal Ultrason Görüntülerinin Derin Öğrenme ile Otomatik Sınıflandırılması (Proje No: 19)  
**Öğrenci:** Ahmet Utku Karaca (02235076092)  
**İş Paketi:** İP 2.1 — Standart Çözünürlüğe Ölçekleme, Gürültü Azaltma, CLAHE Kontrast Artırma ve Kenar Belirginleştirme

---

## a) Gelişme Özeti

1. **4 Aşamalı Biyomedikal Ön İşleme Hattı (`h3.py`):**
   - 2. haftada kesinleştirilen **`1.334` temiz gerçek fetal ultrason görüntüsü** (`999` `malignant`, `335` `normal_benign`) kayıpsız biçimde ön işleme hattından geçirildi:
     1. **En-Boy Oranı Korumalı Standart Ölçekleme:** Uzun kenar `224 px` olacak şekilde `cv2.INTER_AREA` ile ölçeklenerek anatomik oran korundu.
     2. **Gürültü Azaltma (Bilateral Filtre):** Kenarları koruyarak ultrason benek gürültüsünü (*speckle noise*) azaltmak için `d=5`, `sigmaColor=30`, `sigmaSpace=30` uygulandı.
     3. **Kontrast Artırma (CLAHE):** Geniş parlaklık heterojenliğini dengelemek ve iç beyin/kafatası dokularını belirginleştirmek için `clipLimit=2.0`, `tileGridSize=(8, 8)` yerel histogram eşitleme uygulandı.
     4. **Kenar Belirginleştirme (Unsharp Masking) ve Simetrik Dolgu:** `GaussianBlur (sigma=1.0)` üzerinden kontrollü keskinleştirme (`1.35 * goruntu - 0.35 * bulanik`) yapıldı; en sonda siyah (`0`) simetrik dolgu (letterbox padding) ile tüm görüntüler **`224x224 uint8`** PNG formatında standartlaştırıldı.

2. **Doğrulama ve Nicel Kalite Kazanımları (Aktif Bölge, n = 1.334):**
   - **Bütünlük:** `1.334 / 1.334` görüntü diske yazıldıktan sonra geri okunarak `(224, 224)`, `uint8` ve boş olmama kontrollerinden `%100` geçti.
   - **Ortalama Parlaklık:** `39.79` → `60.26` (**`+%51.5`**)
   - **Kontrast (RMS Standart Sapma):** `41.37` → `55.86` (**`+%35.0`**)
   - **Kenar Gradyanı (Sobel):** `60.22` → `84.48` (**`+%40.3`**)
   - **Shannon Entropisi (Bilgi Zenginliği):** `6.087` → `6.706 bit` (**`+%10.2`**)

3. **Üretilen 3. Hafta Çıktıları:**
   - Ön işleme betiği: `h3.py`
   - Ön işlenmiş görüntüler: `outputs/hafta3/on_islenmis_goruntuler/{malignant,normal_benign}/` (`1.334` PNG)
   - Nicel kalite ve dosya eşleme tablosu: `outputs/hafta3/hafta3_on_isleme_tablosu.csv`
   - 4 aşamalı görsel akış raporu: `outputs/hafta3/hafta3_on_isleme_adimlari.png`
   - Kalite metrikleri grafiği: `outputs/hafta3/hafta3_kalite_metrikleri.png`

---

## b) Sorunlar ve Çözümler

| # | Karşılaşılan Teknik Sorun | Uygulanan Çözüm |
|---|---|---|
| 1 | **Doğrudan `224x224` ölçeklemede anatomik bozulma:** Ham görüntülerin çoğunluğu `800x540` (~1.48 en-boy oranı) olduğu için doğrudan kareye sıkıştırmak fetal baş şeklini bozacaktı. | En-boy oranı korunarak uzun kenar `224 px` ölçeklendi ve eksikler simetrik siyah dolgu (letterbox) ile tamamlandı. |
| 2 | **Dolgu sınırında yapay kenar halesi riski:** Keskinleştirme/CLAHE dolgulu görüntüye uygulanırsa siyah çerçeve ile ultrason alanı birleşiminde yapay parlak çizgi oluşabilirdi. | Tüm filtreler (Bilateral, CLAHE, Unsharp) yalnızca aktif ultrason bölgesine uygulandı; siyah dolgu en son adıma alındı. |
| 3 | **Kontrast artırmada gürültü kabarması riski:** CLAHE ve keskinleştirme ham ultrasondaki benek gürültüsünü büyütebilirdi. | CLAHE öncesinde kenar korumalı Bilateral filtre uygulandı; `clipLimit=2.0` ve kontrollü Unsharp katsayılarıyla (`1.35 / -0.35`) gürültüsüz netlik sağlandı. |
| 4 | **Windows boşluklu dosya yolu sorunu:** OpenCV `cv2.imwrite` fonksiyonu boşluk/Türkçe karakter içeren yollarda sessizce hata verebiliyordu. | Okuma (`np.fromfile + cv2.imdecode`) ve yazma (`cv2.imencode + buf.tofile`) adımları güvenli bellek tamponu üzerinden gerçekleştirildi. |
