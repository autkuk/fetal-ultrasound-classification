<div align="center">

<img src="outputs/teslim/inonu_logo_beyaz_petrol.png" alt="İnönü Üniversitesi Amblemi" width="88" />

# Fetal Ultrason Görüntülerinin Derin Öğrenme ile Otomatik Sınıflandırılması

**İnönü Üniversitesi • Mühendislik Fakültesi • Bilgisayar Mühendisliği Bölümü**  
Bitirme Projesi (Proje No: 19)

<p>
  <img src="https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.13" />
  <img src="https://img.shields.io/badge/PyTorch-CUDA%20(GPU)-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch CUDA GPU" />
  <img src="https://img.shields.io/badge/OpenCV-Görüntü%20İşleme-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV" />
  <img src="https://img.shields.io/badge/Streamlit-Karar%20Destek%20UI-006278?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
</p>
<p>
  <img src="https://img.shields.io/badge/Modeller-ResNet--50%20%26%20EfficientNet--B0-0E8A8A?style=flat-square" alt="Modeller" />
  <img src="https://img.shields.io/badge/Açıklanabilirlik-Grad--CAM-148F77?style=flat-square" alt="Grad-CAM" />
  <img src="https://img.shields.io/badge/Doğrulama-5--Kat%20StratifiedGroupKFold-2C3E50?style=flat-square" alt="5-Kat CV" />
  <img src="https://img.shields.io/badge/Tekil%20Veri-1.334%20US%20Görüntüsü-8B3A3A?style=flat-square" alt="1334 Görüntü" />
</p>

<p>
  <a href="#-canlı-karar-destek-demo-arayüzü">Canlı Demo</a> •
  <a href="#-sistem-mimarisi">Sistem Mimarisi</a> •
  <a href="#-veri-temizleme-ve-ön-işleme">Veri &amp; Ön İşleme</a> •
  <a href="#-model-sonuçları">Model Sonuçları</a> •
  <a href="#-roc-t-testi-ve-grad-cam">İstatistik &amp; Grad-CAM</a> •
  <a href="#-kurulum-ve-çalıştırma">Kurulum</a>
</p>

</div>

---

> [!IMPORTANT]
> Bu proje akademik amaçlı bir **hekim karar destek prototipidir**. Kesin tıbbi tanı yerine geçmez; model olasılıkları mutlaka **Grad-CAM** ısı haritaları ve uzman hekim değerlendirmesiyle birlikte yorumlanmalıdır.

---

## Canlı Karar Destek Demo Arayüzü

Geliştirilen **Streamlit** tabanlı modern arayüz, ham veya ön işlenmiş fetal ultrason görüntüleri üzerinde **ResNet-50** ve **EfficientNet-B0** modellerini **GPU** hızlandırmasıyla yan yana çalıştırır ve kararları **Grad-CAM** ısı haritalarıyla açıklar.

<p align="center">
  <img src="outputs/teslim/demo_arayuz_onizleme.png" alt="Fetal Ultrason Karar Destek Demo Arayüzü" width="100%" />
</p>

- **İkili Model Karşılaştırması:** Tek görüntüde `ResNet-50` ve `EfficientNet-B0` tahminleri, olasılık çubukları ve çıkarım süreleri aynı anda görüntülenir.
- **Youden-J Optimal Eşik Kontrolü:** Varsayılan `0.50` yerine ROC analizinden elde edilen `0.721` / `0.703` eşikleri hazırdır; kullanıcı isterse kaydırıcı ile eşiği anlık değiştirebilir.
- **Çift Ön İşleme Koruması:** Ham görüntü yüklendiğinde 4 aşamalı ön işleme otomatik uygulanır; kilitli test setinden ön işlenmiş `224×224` örnek seçildiğinde çift CLAHE uygulanması önlenir.
- **Dışa Aktarılabilir Vaka Raporu:** Her analiz sonucu tarih, model olasılıkları, eşik ve aktif ultrason odak oranıyla tek tıkla `JSON` olarak indirilebilir.

---

## Sistem Mimarisi

<p align="center">
  <img src="outputs/teslim/proje_genel_mimarisi.png" alt="Uçtan Uca Sistem Mimarisi" width="100%" />
</p>

| Aşama | Başlık | Kısa Özet |
| :--- | :--- | :--- |
| **Adım 1** | Veri Denetimi &amp; Temizleme | `2.966` ham dosya denetlendi; maske/anotasyon ve çakışmalar temizlenerek **`1.334` tekil gerçek ultrason** elde edildi. |
| **Adım 2** | Ön İşleme, Ayrım &amp; Çoğaltma | 4 aşamalı `224×224` ön işleme, sızıntısız grup-duyarlı `%80/%20` ayrım ve eğitim azınlık sınıfına `+531` varyant çoğaltma. |
| **Adım 3** | CNN Model Eğitimi (GPU) | `ResNet-50` (`23.51M`) ve `EfficientNet-B0` (`4.01M`) modellerinin aynı bölünmede 2 aşamalı transfer öğrenme ile eğitimi. |
| **Adım 4** | Optimizasyon &amp; 5-Katlı CV | Hiperparametre araması ve tüm `1.334` veri üzerinde 5-katlı `StratifiedGroupKFold` çapraz doğrulama. |
| **Adım 5** | İstatistik &amp; Grad-CAM | 1.000 tekrarlı Bootstrap `ROC-AUC`, Youden-J eşikleri, eşleştirilmiş/Welch t-testleri ve Grad-CAM odak ölçümü. |
| **Adım 6** | Karar Destek Arayüzü | Modüler çıkarım motoru (`demo_engine.py`), 3 sekmeli Streamlit web arayüzü (`app_demo.py`) ve uçtan uca doğrulama. |

---

## Veri Temizleme ve Ön İşleme

Ham veri havuzundaki `2.966` dosya salt okunur denetlenmiş; sınıf klasörlerine karışan `999` HC18 elips anotasyonu, `296` ikili maske ve `2` sistem dosyası (`Thumbs.db`) dışlanmıştır. `benign` ve `normal` klasörlerindeki **`335` gerçek ultrason görüntüsünün MD5 özeti bazında %100 birebir aynı** olduğu tespit edilerek yapay etiket üretmeden **`normal_benign`** (`kod=0`) sınıfında tekilleştirilmiştir.

<table>
  <tr>
    <td width="50%" align="center">
      <img src="outputs/hafta2/hafta2_temizlik_raporu.png" alt="Veri Temizleme Hunisi" width="100%" /><br/>
      <sub><b>Veri Temizleme Hunisi ve Nihai 2 Sınıflı Dağılım</b><br/>2.966 ham dosya → 1.334 tekil US (999 Malignant / 335 Normal-Benign)</sub>
    </td>
    <td width="50%" align="center">
      <img src="outputs/hafta3/hafta3_on_isleme_adimlari.png" alt="4 Aşamalı Ön İşleme" width="100%" /><br/>
      <sub><b>4 Aşamalı Biyomedikal Ön İşleme Hattı</b><br/>224×224 Letterbox • Bilateral Filtre • CLAHE • Unsharp Masking</sub>
    </td>
  </tr>
</table>

### 4 Aşamalı Ön İşleme Nicel Etkisi (`n=1.334`)

| Aktif Bölge Kalite Metriği | Ham (Ölçekli) | Ön İşlenmiş | Değişim |
| :--- | :---: | :---: | :---: |
| **Ortalama Parlaklık (0–255)** | `39.79` | `60.26` | **+%51.5** |
| **Kontrast (RMS Std)** | `41.37` | `55.86` | **+%35.0** |
| **Kenar Gradyanı (Sobel)** | `60.22` | `84.48` | **+%40.3** |
| **Shannon Entropisi (bit)** | `6.087` | `6.706` | **+%10.2** |

<details>
<summary><b>Grup-Duyarlı %80/%20 Ayrım ve Biyomedikal Veri Çoğaltma Görsellerini Göster</b></summary>
<br/>
<table>
  <tr>
    <td width="50%" align="center">
      <img src="outputs/hafta4/hafta4_bolunme_ve_dengeleme.png" alt="Bölünme ve Dengeleme" width="100%" /><br/>
      <sub>Sızıntısız ayrım (1.067 orijinal eğitim / 267 kilitli test) ve +531 eğitim dengelemesi</sub>
    </td>
    <td width="50%" align="center">
      <img src="outputs/hafta4/hafta4_cogaltma_ornekleri.png" alt="Veri Çoğaltma Örnekleri" width="100%" /><br/>
      <sub>Ultrason fiziğine uygun yatay çevirme, ±12° döndürme, ölçek/kaydırma ve kazanç ayarı</sub>
    </td>
  </tr>
</table>
</details>

---

## Model Sonuçları

İki mimari aynı sıfır sızıntılı bölünmede ve aynı 2 aşamalı transfer öğrenme protokolüyle (**GPU**, FP16 karma hassasiyet) eğitilmiş; ardından tüm `1.334` veri üzerinde **5-katlı grup-duyarlı çapraz doğrulama** yürütülmüştür.

| Değerlendirme | Metrik | ResNet-50 | EfficientNet-B0 |
| :--- | :--- | :---: | :---: |
| **Kilitli Test (`n=267`)** | Parametre Sayısı | `23.51M` | **`4.01M` (5.86× hafif)** |
| | Doğruluk (Accuracy) | `%62.55` | **`%66.67`** |
| | Duyarlılık (Sensitivity) | `%79.00` | **`%82.00`** |
| | Özgüllük (Specificity) | `%13.43` | **`%20.90`** |
| | Macro-F1 | `%45.61` | **`%51.29`** |
| **5-Katlı OOF (`n=1.334`)** | Doğruluk (Ort. ± Std) | `%74.81 ± 0.83` | `%75.34 ± 0.49` |
| | Duyarlılık (Malignant) | `%97.60 ± 2.22` | `%99.10 ± 1.08` |
| | Özgüllük (Normal/Benign) | `%6.87 ± 6.30` | `%4.48 ± 5.06` |
| | Dengeli Doğruluk | **`%52.23 ± 2.26`** | `%51.79 ± 2.00` |
| | **ROC-AUC (%95 GA)** | **`0.5551` (0.520–0.591)** | `0.5309` (0.496–0.564) |
| | **Youden-J Optimal Eşik** | `0.721` *(Spec %66.3)* | `0.703` *(Spec %60.0)* |
| **Grad-CAM (`n=50`)** | Aktif Ultrason Alanı Odağı | **`%89.8 ± 6.4`** | `%89.6 ± 7.5` |

<table>
  <tr>
    <td width="50%" align="center">
      <img src="outputs/hafta6/hafta6_resnet_vs_efficientnet_karsilastirma.png" alt="Model Karşılaştırması" width="100%" /><br/>
      <sub><b>ResNet-50 vs. EfficientNet-B0</b> — Performans ve Verimlilik Karşılaştırması</sub>
    </td>
    <td width="50%" align="center">
      <img src="outputs/hafta7/hafta7_kfold_sonuclari.png" alt="5-Katlı Çapraz Doğrulama" width="100%" /><br/>
      <sub><b>5-Katlı Grup-Duyarlı Çapraz Doğrulama</b> ve OOF Karışıklık Matrisi</sub>
    </td>
  </tr>
</table>

---

## ROC, t-Testi ve Grad-CAM

<table>
  <tr>
    <td width="50%" align="center">
      <img src="outputs/hafta8/hafta8_roc_egri_analizi.png" alt="ROC Analizi" width="100%" /><br/>
      <sub><b>ROC Eğrileri (%95 Bootstrap GA) ve Youden-J Optimal Eşik Noktaları</b></sub>
    </td>
    <td width="50%" align="center">
      <img src="outputs/hafta8/hafta8_ttesti_analizi.png" alt="t-Testi Analizi" width="100%" /><br/>
      <sub><b>Eşleştirilmiş Model Farkları ve Welch t-Testi Dağılımları</b></sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="outputs/hafta8/hafta8_gradcam_karsilastirma.png" alt="Grad-CAM Karşılaştırma" width="84%" /><br/>
  <sub><b>TP / TN / FP / FN Temsili Örneklerinde ResNet-50 ve EfficientNet-B0 Grad-CAM Isı Haritaları</b></sub>
</p>

<details>
<summary><b>Demo Çıkarım Motoru Doğrulama Çıktılarını Göster</b></summary>
<br/>
<p align="center">
  <img src="outputs/hafta9/hafta9_demo_cikti_ornekleri.png" alt="Demo Doğrulama Çıktıları" width="94%" /><br/>
  <sub>Ham ve ön işlenmiş test görüntülerinde birebir tutarlı olasılıklar ve GPU üzerinde ~20–30 ms çıkarım + Grad-CAM</sub>
</p>
</details>

> [!NOTE]
> **Bilimsel Şeffaflık Notu:** Mevcut açık veri setinde `benign` ve `normal` görüntülerinin %100 birebir aynı olduğu tespit edilmiştir. Eşleştirilmiş t-testinde iki model arasında anlamlı fark yoktur (`p ≥ 0.131`), Welch t-testinde ise temel piksel özellikleri sınıflar arasında ayrışmamaktadır (`p ≥ 0.146`). Bu nedenle ham doğruluk (`~%75`) yerine **dengeli doğruluk (`~%52`)** ve **`ROC-AUC` (`0.53–0.56`)** esas alınarak gerçek başarım sınırı şeffafça raporlanmıştır. Buna rağmen modellerin **Grad-CAM enerjisinin ~%90'ı** siyah çerçeve yerine doğrudan aktif ultrason alanına odaklanmaktadır.

---

## Kurulum ve Çalıştırma

```bash
# 1) Depoyu klonla
git clone https://github.com/autkuk/fetal-ultrasound-classification.git
cd fetal-ultrasound-classification

# 2) Gerekli paketleri yükle
pip install -r requirements.txt

# 3) Karar destek demo arayüzünü başlat
python -m streamlit run app_demo.py
```

Tarayıcıda otomatik olarak `http://localhost:8501` açılır.

> GitHub dosya boyutu sınırı nedeniyle ham veri seti (`Ultrasound Fetus Dataset/`), ara görüntü klasörleri ve eğitilmiş model ağırlıkları (`*.pth`) `.gitignore` ile depo dışında tutulmuştur. Veri seti sağlandığında `h1.py` – `h8.py` betikleri sırayla çalıştırılarak tüm ağırlıklar ve çıktılar yeniden üretilebilir.

---

## Proje Yapısı

```text
fetal-ultrasound-classification/
├── app_demo.py                         # Modern 3 sekmeli Streamlit karar destek arayüzü
├── demo_engine.py                      # Modüler ön işleme, model yükleme ve Grad-CAM motoru
├── h1.py ... h8.py                     # Denetim, temizlik, ön işleme, eğitim ve analiz betikleri
├── h9_dogrulama.py                     # Demo motoru uçtan uca GPU doğrulama betiği
├── teslim_belgeleri_olustur.py         # Mimari diyagram ve sunum üretim betiği
├── .streamlit/config.toml              # Kurumsal medikal tema ayarları
├── requirements.txt                    # Python bağımlılıkları
├── Bitirme_Projesi_Kitapcigi_Proje19.docx
├── Bitirme_Projesi_Sunumu_Proje19.pptx
├── SISTEM_DOKUMANTASYONU.md
└── outputs/
    ├── hafta1/ ... hafta9/             # Doğrulanmış grafikler, özet CSV/JSON ve MD raporları
    └── teslim/                         # Mimari diyagram, logo ve demo arayüz ekran görüntüsü
```

---

## Teslim Belgeleri ve Künye

| Belge | Dosya |
| :--- | :--- |
| **Bitirme Projesi Kitapçığı** | [`Bitirme_Projesi_Kitapcigi_Proje19.docx`](Bitirme_Projesi_Kitapcigi_Proje19.docx) |
| **Sunum Dosyası** | [`Bitirme_Projesi_Sunumu_Proje19.pptx`](Bitirme_Projesi_Sunumu_Proje19.pptx) |
| **Sistem Dokümantasyonu** | [`SISTEM_DOKUMANTASYONU.md`](SISTEM_DOKUMANTASYONU.md) |

<div align="center">

**Ahmet Utku Karaca** (`02235076092`) • Danışman: **Barış Baykant ALAGÖZ**  
İnönü Üniversitesi — Mühendislik Fakültesi — Bilgisayar Mühendisliği Bölümü

</div>
