# 9. Hafta (İP 5 — Final) Proje Gösterimi Raporu

**Proje:** Fetal Ultrason Görüntülerinin Derin Öğrenme ile Otomatik Sınıflandırılması (Proje No: 19)  
**Öğrenci:** Ahmet Utku Karaca (02235076092)  
**İş Paketi:** İP 5 — Hekim Karar Destek Demo Arayüzü ve Sistem Dokümantasyonu

---

## a) Gelişme Özeti

1. **Modüler Çıkarım ve Grad-CAM Motoru (`demo_engine.py`):**
   - 3. haftadaki 4 aşamalı ön işleme hattı (`224×224` Letterbox + Bilateral + CLAHE + Unsharp) ve 7. haftada eğitilen en iyi `ResNet-50` (`Kat 1`) ve `EfficientNet-B0` (`Kat 4`) ağırlıkları tek modülde birleştirildi.
   - 8. haftada bulunan **Youden-J optimal eşikleri** (`ResNet-50: 0.721`, `EfficientNet-B0: 0.703`) varsayılan karar eşiği olarak tanımlandı; ayrıca `0.50` ve özel eşik seçimi desteklendi.

2. **Streamlit Hekim Karar Destek Demo Arayüzü (`app_demo.py`):**
   - 3 sekmeli, tamamen Türkçe web arayüzü geliştirildi:
     - **Sekme 1 — Görüntü Analizi ve Grad-CAM:** Kendi görüntünü yükleme veya kilitli test setinden hazır örnek seçme, tekli/ikili model karşılaştırması, Grad-CAM ısı haritası, olasılık çubukları, aktif alan odak yüzdesi, çıkarım süresi (`ms`), 4 aşamalı ön işleme önizlemesi ve JSON vaka raporu indirme.
     - **Sekme 2 — Proje Performans ve İstatistik Özeti:** 6–8. haftalardaki doğrulanmış tablolar ve kayıtlı sunum grafikleri.
     - **Sekme 3 — Proje Künyesi ve Metodoloji:** 9 haftalık iş paketi özeti, veri temizleme hunisi ve klinik/bilimsel sınırlılıklar.

3. **Uçtan Uca Doğrulama (`h9_dogrulama.py`) ve Sunucu Sağlık Testi:**
   - RTX 4050 GPU üzerinde 3 senaryo (`ham_malignant`, `ham_normal_benign`, `on_islenmis_224_malignant`) başarıyla doğrulandı:
     - **Ham ve ön işlenmiş giriş tutarlılığı:** `US_CLN_0002` için birebir aynı olasılıklar (`ResNet-50: P=0.878`, `EfficientNet-B0: P=0.904`).
     - **Aktif alan odak oranları:** `US_CLN_0002` için `%94.4` / `%95.1`; `US_CLN_1006` (`normal_benign`) için `%82.0` / `%62.0`.
     - **Isınma sonrası GPU çıkarım + Grad-CAM süresi:** ResNet-50 **`19.6–20.5 ms`**, EfficientNet-B0 **`26.5–29.9 ms`**.
   - **Streamlit Sağlık Doğrulaması:** `python -m streamlit run app_demo.py --server.headless true --server.port 8519` ile `http://127.0.0.1:8519/_stcore/health` adresinden **`200 ok`** yanıtı alındı.

4. **Sistem Dokümantasyonu:**
   - Mimari akış diyagramı, klasör yapısı, kurulum/çalıştırma komutları, 1–9. hafta doğrulanmış sonuç tablosu ve bilimsel sınırlılıklar kök dizindeki `SISTEM_DOKUMANTASYONU.md` dosyasına yazıldı.

---

## b) Sorunlar ve Çözümler

| # | Tespit Edilen Sorun | Uygulanan Çözüm |
|---|---|---|
| 1 | **Çift ön işleme (çift CLAHE) riski:** Kullanıcı 3. haftada zaten ön işlenmiş `224×224` görüntü seçerse tekrar CLAHE/Unsharp uygulanması dağılımı bozacaktı. | `demo_engine.py` içine `prepare_already_224` eklendi ve arayüzde ön işlenmiş örnek seçildiğinde onay kutusu otomatik kapatıldı; tutarlılık `h9_dogrulama.py` ile birebir doğrulandı. |
| 2 | **`streamlit` komutunun PATH'te bulunmaması:** Windows Store Python kurulumunda `streamlit` yürütülebilir dosyası doğrudan çağrılamıyordu. | Çalıştırma ve sağlık testi `python -m streamlit run app_demo.py` şeklinde standartlaştırılarak dokümantasyona işlendi. |
| 3 | **Klinik yanlış yorumlama riski:** Veri setindeki yüksek görsel örtüşme nedeniyle olasılıkların kesin tanı gibi algılanmaması gerekiyordu. | Arayüz üstüne belirgin **klinik sorumluluk reddi** eklendi; her tahmin mutlaka **Youden-J eşiği**, **Grad-CAM ısı haritası** ve **aktif alan odak yüzdesi** ile birlikte sunuldu. |
