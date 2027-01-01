# 4. Hafta (İP 2.2) Proje Gösterimi Raporu

**Proje:** Fetal Ultrason Görüntülerinin Derin Öğrenme ile Otomatik Sınıflandırılması (Proje No: 19)  
**Öğrenci:** Ahmet Utku Karaca (02235076092)  
**İş Paketi:** İP 2.2 — %80 / %20 Eğitim-Test Ayrımı ve Azınlık Sınıfına Veri Çoğaltma (Augmentation)

---

## a) Gelişme Özeti

1. **Grup-Duyarlı Katmanlı `%80 / %20` Eğitim–Test Ayrımı:**
   - 3. haftada ön işlenen **`1.334` görüntü** (`999` `malignant`, `335` `normal_benign`) rastgele değil, **sınıf içi yakın-kopya çiftleri** (`6` ardışık kare çifti: `5` `malignant`, `1` `normal_benign`) aynı bölünmede kalacak şekilde sabit tohumla (`seed=42`) ayrıldı:
     - **Eğitim Seti (Çoğaltma Öncesi):** `799 malignant` + `268 normal_benign` = **`1.067` görüntü (`%80.0`)**
     - **Test Seti (Kilitli Orijinal):** `200 malignant` + `67 normal_benign` = **`267` görüntü (`%20.0`)**

2. **Yalnızca Eğitim Seti Azınlık Sınıfına (`normal_benign`) Biyomedikal Veri Çoğaltma:**
   - Eğitim setindeki `2.98 : 1` dengesizliği (`799` vs. `268`) gidermek amacıyla yalnızca `normal_benign` eğitim görüntülerinden fetal ultrason fiziğine uygun dönüşümlerle (yatay çevirme, `±12°` döndürme, `0.93–1.07` ölçekleme, `±%5` kaydırma ve aktif piksel maskeli kontrast/parlaklık kazanç ayarı) **`+531` yeni eğitim görüntüsü** üretildi (`263` görüntüden 2'şer, `5` görüntüden 1'er varyant).
   - **Nihai Dengeli Eğitim Seti:** `799 malignant` + `799 normal_benign` = **`1.598` görüntü (`1.00 : 1` denge)**.
   - **Test Seti Koruması:** `267` test görüntüsüne **hiçbir veri çoğaltma uygulanmadı** (`%100` orijinal).

3. **Sıfır Veri Sızıntısı ve Disk Bütünlüğü Doğrulaması:**
   - Eğitim ve test arasında ortak `temiz_id = 0`, ortak `grup_id = 0` (`0/6` bölünen yakın-kopya çifti), ortak ham/işlenmiş `MD5 = 0`.
   - Diske kaydedilen **`1.865 / 1.865` PNG** (`1.598` eğitim + `267` test) geri okunarak `224x224 uint8` formatında doğrulandı.

4. **Üretilen 4. Hafta Çıktıları:**
   - Ayrım ve çoğaltma betiği: `h4.py`
   - Modele hazır klasör yapısı: `outputs/hafta4/veri_seti/{train,test}/{malignant,normal_benign}/`
   - Tablolar: `outputs/hafta4/hafta4_egitim_tablosu.csv`, `outputs/hafta4/hafta4_test_tablosu.csv`, `outputs/hafta4/hafta4_bolunme_ozeti.csv`
   - Grafikler: `outputs/hafta4/hafta4_bolunme_ve_dengeleme.png`, `outputs/hafta4/hafta4_cogaltma_ornekleri.png`

---

## b) Sorunlar ve Çözümler

| # | Karşılaşılan Risk / Sorun | Uygulanan Çözüm |
|---|---|---|
| 1 | **Çoğaltma kaynaklı veri sızıntısı riski:** Veri çoğaltma `%80/%20` ayrımından önce yapılsaydı aynı görüntünün varyantları hem eğitimde hem testte yer alırdı. | Önce `%80/%20` ayrım yapılıp `267` test görüntüsü kilitlendi; veri çoğaltma yalnızca eğitim kümesindeki `268` `normal_benign` görüntüsüne uygulandı. |
| 2 | **Benzer ardışık karelerin eğitim/teste bölünmesi riski:** 2. haftada bulunan `6` yüksek benzerlikli çift (`r >= 0.995`) ayrımı bozabilirdi. | 256-bit dHash ve korelasyon kontrolüyle bu `6` çift ortak `grup_id` altında birleştirildi ve `0/6` bölünme garantisiyle ayrım yapıldı. |
| 3 | **Ultrason fiziğine aykırı dönüşüm ve siyah dolgu grileşmesi riski:** Dikey çevirme prob açısını bozar; genel parlaklık artışı siyah letterbox çerçeveyi grileştirebilirdi. | Dikey çevirme yasaklandı (yalnızca yatay çevirme); parlaklık/kontrast kazancı sadece aktif (`> 0`) piksel maskesi üzerinde uygulandı. |
| 4 | **Aşırı çoğaltma / ezberleme riski:** Sınırlı sayıdaki azınlık örneklerinden çok sayıda sentetik kopya üretmek ezberlemeye yol açabilirdi. | Her azınlık örneğinden en fazla `1–2` farklı kombinasyonlu varyant üretilerek eğitim seti `1.00 : 1` oranında dengelendi. |
