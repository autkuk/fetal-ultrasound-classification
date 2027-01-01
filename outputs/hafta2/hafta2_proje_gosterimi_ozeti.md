# 2. Hafta (İP 1.2) Proje Gösterimi Raporu

**Proje:** Fetal Ultrason Görüntülerinin Derin Öğrenme ile Otomatik Sınıflandırılması (Proje No: 19)  
**Öğrenci:** Ahmet Utku Karaca (02235076092)  
**İş Paketi:** İP 1.2 — Hatalı/Çakışan Verilerin Temizlenmesi ve Nihai Etiket Tablosunun Kesinleştirilmesi

---

## a) Gelişme Özeti

1. **Aşamalı ve İzlenebilir Veri Temizleme Hunisi (Salt Okunur):**
   - Ham `Datasets/` klasörüne hiçbir yıkıcı müdahale (dosya silme/taşıma) yapılmadan, tüm kayıtlar 1. hafta envanteri üzerinden filtrelendi ve tam dosya muhasebesi (`2.966 = 1.334 temiz + 1.632 dışlanan`) doğrulandı:
     - **Ham Dosya Havuzu:** `2.966`
     - **Sistem Dosyaları (`Thumbs.db`) Hariç:** `2.964` (`-2`)
     - **Maske & Anotasyon Hariç (Gerçek US):** `1.669` (`-999` HC18 anotasyonu, `-296` ikili maske)
     - **Sınıflar Arası Çakışma Tekilleştirmesi (Nihai Temiz Havuz):** **`1.334` tekil gerçek fetal ultrason** (`-335` birebir çakışan kopya)

2. **Nihai Etiket Tablosunun Kesinleştirilmesi (`hafta2_nihai_etiket_tablosu.csv`):**
   - **`malignant`** (`sinif_kodu = 1` | `ikili_etiket = Anomali_Var`): **`999`** görüntü (`%74.9`)
   - **`normal_benign`** (`sinif_kodu = 0` | `ikili_etiket = Normal_Benign`): **`335`** görüntü (`%25.1`, `benign` ve `normal` %100 ortak havuzundan kanonik olarak tekilleştirildi)
   - **Sınıf Dengesizlik Oranı:** `2.98 : 1`
   - Dışlanan `1.632` kaydın tamamı nedenleriyle birlikte `hafta2_dislanan_kayitlar.csv` dosyasında kayıt altına alındı.

3. **MD5 ve 256-bit dHash Bütünlük Doğrulaması:**
   - **MD5 Tekilliği:** `1.334 / 1.334` benzersiz MD5 özeti (`0` birebir dosya kopyası).
   - **256-bit dHash + Piksel Korelasyonu (`r >= 0.995`):** Sınıflar arasında (`malignant` <-> `normal_benign`) **`0`** yakın-kopya çift tespit edildi (sınıflar arası sızıntı sıfır). Sınıf içinde ise aynı çekimden gelen `6` yüksek benzerlikli ardışık kare çifti (`5` `malignant`, `1` `normal_benign`; ör. `482_2HC.png` <-> `483_3HC.png`) belirlendi.

4. **Üretilen 2. Hafta Çıktıları:**
   - Temizleme ve doğrulama betiği: `h2.py`
   - Nihai temiz etiket tablosu: `outputs/hafta2/hafta2_nihai_etiket_tablosu.csv`
   - Dışlanan kayıtlar günlüğü: `outputs/hafta2/hafta2_dislanan_kayitlar.csv`
   - Temizlik hunisi ve sınıf dağılımı görseli: `outputs/hafta2/hafta2_temizlik_raporu.png`

---

## b) Sorunlar ve Çözümler

| # | Tespit Edilen Sorun | Alınan Karar / Uygulanan Çözüm | Sonraki Haftalara Etkisi |
|---|---|---|---|
| 1 | **`benign` ve `normal` %100 çakışması (tek veri seti kısıtı):** Eldeki tek veri setinde `benign` (335) ve `normal` (335) gerçek görüntüleri MD5 bazında birebir aynıydı. | Yapay etiket uydurmak veya iki sınıf arasında veri sızıntısı yaratmak yerine, ortak 335 görüntü **`normal_benign`** (`Normal_Benign`, kod `0`) olarak tekilleştirildi ve **`malignant`** (`Anomali_Var`, kod `1`, 999 görüntü) ile **bilimsel olarak temiz 2 sınıflı** etiket tablosu kesinleştirildi. | Model eğitimi sızıntısız ve savunulabilir etiketlerle yürütülecek; proje kapsamındaki `Normal` vs. `Anomali_Var` ayrımı doğrudan sağlanmış oldu. |
| 2 | **`1.295` maske/anotasyon ve `2` `Thumbs.db` kirliliği:** Ham sınıf klasörlerinde gerçek olmayan görseller bulunuyordu. | Orijinal klasöre dokunulmadan tüm maskeler (`999` HC18 + `296` ikili) ve sistem dosyaları (`2`) `hafta2_dislanan_kayitlar.csv` dosyasına taşınarak izlenebilir biçimde dışlandı. | 3. haftadan itibaren yalnızca `1.334` gerçek ultrason görüntüsü işlenecek. |
| 3 | **Sınıf içi `6` yüksek benzerlikli ardışık kare çifti:** MD5'leri farklı olsa da `256-bit dHash` taramasında aynı sınıf içinde piksel korelasyonu `r >= 0.995` olan `6` çift (`5` `malignant`, `1` `normal_benign`) bulundu. | Sınıflar arası sızıntı `0` olduğu için veri kaybı yaratmadan kayıtlar korundu ve çift ID'leri raporlandı. | 4. haftada `%80/%20` ayrımı yapılırken bu `6` çiftin aynı bölünmede (train veya test) kalması sağlanarak test sızıntısı önlenecektir. |
| 4 | **`2.98 : 1` sınıf dengesizliği (`999` vs `335`):** Azınlık sınıfı (`normal_benign`) verinin `%25.1`'ini oluşturmaktadır. | Etiket tablosunda sınıf oranları netleştirildi; test setini kirletmemek için bu aşamada çoğaltma yapılmadı. | 4. haftada (İP 2.2) ayrım sonrasında yalnızca **eğitim setine** veri çoğaltma (augmentation) ve gerekirse sınıf ağırlıklı kayıp uygulanacaktır. |
