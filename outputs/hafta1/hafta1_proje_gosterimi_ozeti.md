# 1. Hafta (İP 1.1) Proje Gösterimi Raporu

**Proje:** Fetal Ultrason Görüntülerinin Derin Öğrenme ile Otomatik Sınıflandırılması (Proje No: 19)  
**Öğrenci:** Ahmet Utku Karaca (02235076092)  
**İş Paketi:** İP 1.1 — Veri Toplama, Ham Veri Envanteri ve Kalite/Kopya/Çakışma/Heterojenlik Denetimi

---

## a) Gelişme Özeti

1. **Ham Veri Envanteri (`Datasets/`):**
   - Toplam **2.964 geçerli PNG görüntü** ve **2 görüntü dışı sistem dosyası** (`Thumbs.db`) tespit edildi.
   - Görüntülerin **1.669** adedi gerçek fetal ultrason (`*HC.png`), **999** adedi HC18 elips anotasyonu (`*_Annotation.png`), **296** adedi ise ikili segmentasyon maskesidir (`*mask*.png`).
   - Sınıf dağılımı:
     - `malignant`: 999 gerçek US + 999 HC18 anotasyon + 211 ikili maske = **2.209 PNG**
     - `benign`: 335 gerçek US + 55 ikili maske = **390 PNG** (+1 `Thumbs.db`)
     - `normal`: 335 gerçek US + 30 ikili maske = **365 PNG** (+1 `Thumbs.db`)
   - MD5 hash tekilleştirmesi sonucunda **1.334 tekil gerçek fetal ultrason görüntüsü** doğrulandı (`>= 500` görüntü hedefi sayıca karşılandı).

2. **Diğer Klasörler ve CSV Yapısı Teşhisi:**
   - Hazır bölünmüş `train` (1.926), `validation` (341) ve `test` (401) klasörlerinde de aynı anotasyon/maske karışmasının sürdüğü görüldü (`malignant` içinde toplam 999 maske/anotasyon).
   - `OverlayedImages` (401 görüntü) klasörünün içerik sayısı bakımından `test` klasörü ile birebir aynı olduğu saptandı.
   - `FetusDataset.csv` dosyasının (2.126 satır, 22 sütun) görüntü etiket tablosu değil, tablosal kardiyotokografi (CTG / `fetal_health`) verisi olduğu doğrulandı.

3. **Kalite, Kopya ve Heterojenlik Denetimi (Gerçek US, n = 1.669):**
   - Bozuk/okunamayan dosya: **0** | Boş/karanlık (`<10` ortalama parlaklık) gerçek US: **0** | Gerçek US içinde sınıf içi mükerrer kopya: **0**.
   - **29 farklı çözünürlük** tespit edildi: 1.629 görüntü `800x540`, 40 görüntü ise `738–800 x 539–563` aralığında diğer 28 boyutta yer alıyor.
   - Tüm gerçek US görüntüleri **1 kanallı gri tonlamalı (`uint8`)** yapıdadır; ortalama parlaklık **10.10 – 86.17** (genel ortalama **39.79**) aralığında geniş bir kontrast dağılımı göstermektedir.

4. **Üretilen 1. Hafta Çıktıları:**
   - Envanter betiği: `h1.py`
   - Detaylı ham veri envanteri: `outputs/hafta1/hafta1_veri_envanteri.csv`
   - Kalite, kopya ve çakışma raporu görseli: `outputs/hafta1/hafta1_kalite_raporu.png`
   - Çözünürlük ve parlaklık heterojenliği görseli: `outputs/hafta1/hafta1_heterojenlik_raporu.png`

---

## b) Sorunlar ve Çözümler

| # | Tespit Edilen Sorun | Etki / Risk | Planlanan Çözüm (2. ve 3. Hafta) |
|---|---|---|---|
| 1 | **`benign` ve `normal` %100 çakışması:** Her iki klasördeki 335 gerçek US görüntüsünün **335/335'i MD5 bazında birebir aynıdır** (334'ü aynı dosya adlı, `1_HC.png` <-> `1_2HC.png` farklı adlı). | Mevcut veride `benign` ve `normal` sınıfları arasında ayrıştırıcı sinyal yoktur; 3 sınıflı eğitimde model bu iki sınıfı ayırt edemez. | **2. haftaya geçmeden önce karar alınmalıdır:** Gerçek `benign`/`normal` ayrımına sahip ek/orijinal veri kaynağı temin edilmeli veya kapsam (ör. mevcut verinin kaynağı olan HC18 / tümör ayrımı) netleştirilmelidir. |
| 2 | **Maske/Anotasyon ve `Thumbs.db` kirliliği:** 999 HC18 anotasyonu, 296 ikili maske ve 2 `Thumbs.db` dosyası ham sınıf klasörlerine karışmıştır (önceki `h1.py` maskeleri gerçek görüntü sanıyordu). | Eğitim sırasında model gerçek ultrason yerine siyah-beyaz segmentasyon maskelerini öğrenerek geçersiz sonuçlar üretir. | 1. hafta envanteri `dosya_turu` sütunu ile ayrıştırıldı. 2. haftada yalnızca `gercek_us` kayıtları korunarak maskeler, anotasyonlar ve `Thumbs.db` dışlanacaktır. |
| 3 | **Hazır `train/validation/test` veri sızıntısı:** `train/benign` ile `test/normal` arasında **35**, `train/normal` ile `test/benign` arasında **36** aynı MD5'li görüntü çakışmaktadır. | Hazır bölünmeler kullanılırsa test başarımı yapay olarak şişer (data leakage) ve bilimsel geçerlilik bozulur. | Hazır `train/validation/test` klasörleri kullanılmayacak; 2. haftada tekil MD5 bazında temizlenen tablo üzerinden 4. haftada sıfırdan katmanlı `%80/%20` ayrım yapılacaktır. |
| 4 | **`FetusDataset.csv` uyumsuzluğu:** Kökteki veri klasöründe bulunan CSV dosyası görüntü yolları veya sınıf etiketleri yerine CTG sinyallerini içermektedir. | Görüntü sınıflandırma hattında etiket kaynağı olarak kullanılamaz. | CSV yok sayılacak; 2. haftada temizlenmiş görüntülerden proje için sıfırdan nihai etiket tablosu oluşturulacaktır. |
| 5 | **Boyut ve parlaklık heterojenliği:** Gerçek US görüntülerinde 29 farklı çözünürlük ve 10.10–86.17 arası değişen ortalama parlaklık mevcuttur. | Sabit giriş boyutu bekleyen CNN mimarilerinde (ResNet/EfficientNet) uyumsuzluk ve düşük kontrastlı görüntülerde özellik kaybı yaşanır. | 3. haftada (İP 2.1) standart çözünürlüğe ölçekleme, gürültü azaltma, CLAHE kontrast artırma ve kenar belirginleştirme uygulanacaktır. |
