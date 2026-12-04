# Klasik Görüntü İşleme Yöntemleriyle Mikroskobik Görüntülerde Hücre Segmentasyonu, Sayımı ve Zamansal Analizi

- **Ad Soyad:** Halil İbrahim Korkmaz
- **Öğrenci No:** `264327009`
- **Üniversite / Ders:** Üsküdar Üniversitesi — Bilgisayar Mühendisliği Yüksek Lisans Programı — `YZM507 Sayısal Görüntü İşleme` (Ara Sınav Projesi)
- **GitHub Deposu:** `https://github.com/halilibrahimkorkmaz/YZM507`
- **Deterministik Rastgelelik Tohumu (Seed):** `27009 + 2026 = 29035`
- **Seçim Dosyası (`selected_frames.csv`) SHA-256 Özeti:** `d37063a5257989f0c09a2e6d3e4914df98b042ab75868d727fa75e28a358a107`
  Not: Bu özet dosyanın Windows satır sonlu (CRLF) sürümüne aittir. Linux/Colab'de aynı içerik LF ile üretildiğinde özet `7e058a8a6a4ec772ff1f9d3b6cc2cf9f42656a7206a7227ecf33ce55ba5b63b6` görünür; seçilen kareler aynıdır.

---

## 1. Proje Özeti

Bu çalışmada, *Cell Tracking Challenge* kapsamındaki **Fluo-N2DH-GOWT1** floresan mikroskopi eğitim veri seti üzerinde **yalnızca klasik sayısal görüntü işleme yöntemleri** kullanılarak hücre çekirdeklerinin segmentasyonu, otomatik sayımı ve ardışık zaman bloklarındaki zamansal değişim analizi gerçekleştirilmiştir. Çalışmada hiçbir derin öğrenme modeli, önceden eğitilmiş ağ veya nesne dedektörü (`Cellpose`, `StarDist`, `U-Net` vb.) kullanılmamıştır.

Veri sızıntısını (*data leakage*) önlemek amacıyla:
1. Görüntü seçimi algoritma geliştirilmeden önce `Seed = 29035` ile bir kez yapılmış ve `selected_frames.csv` dosyasının SHA-256 özeti sonraki tüm aşamalarda `assert` ile doğrulanmıştır.
2. Tüm yöntem keşfi ve parametre taramaları yalnızca **10 geliştirme (`dev`, Sequence 01)** görüntüsü üzerinde yürütülmüştür.
3. Dört tam aday pipeline yalnızca **5 doğrulama (`val`, Sequence 01)** görüntüsünde karşılaştırılarak nihai yöntem (`Pipeline_D`) seçilmiştir.
4. Nihai yöntem parametreleri (`final_pipeline.json`) ve **15 bağımsız test görüntüsünün (`test`, Sequence 02)** tahminleri (`test_predictions_locked.csv`), test referans etiketleri (`02_GT/TRA`) okunmadan önce diske yazılarak kilitlenmiştir. Test referans okuyucu modül (`src/test_gt_guarded.py`), kilit dosyaları mevcut değilse çalışma zamanı hatası (`RuntimeError`) fırlatacak biçimde korunmuştur.

---

## 2. Veri Seti ve İndirme Talimatı

- **Veri Seti:** Cell Tracking Challenge — `Fluo-N2DH-GOWT1` (**Yalnızca Eğitim Arşivi** kullanılmıştır; resmî yarışma test arşivi kesinlikle kullanılmamıştır.)
- **Resmî İndirme Bağlantısı:** `https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip`
- **Lisans ve Depo Kuralı:** Veri seti kullanım koşulları gereği ham mikroskopi görüntüleri (`.tif`), referans maskeler (`01_GT`, `02_GT`) ve mikroskopi pikseli içeren ara görseller (`.gitignore` ile dışlanan `data/` ve `output_figures/`) GitHub deposuna yüklenmemiştir. İlk yüklemede `output_figures/` klasörü yanlışlıkla repoya eklenmiş, sonrasında kaldırılmıştır. Ham `.tif` görüntüler ve referans maskeler hiçbir zaman yüklenmemiştir. Teknik rapor (PDF) dersin teslim ortamında ayrıca sunulmuştur.
- **Otomatik Kurulum:** `main.ipynb` veya `python src/stage_a_c_data.py` çalıştırıldığında kod, yerel `data/Fluo-N2DH-GOWT1/` (veya üst dizindeki `../data/Fluo-N2DH-GOWT1/`) klasörünü kontrol eder; veri seti mevcut değilse resmî adresten otomatik indirip açar.

---

## 3. Ortam Kurulumu ve Çalıştırma Sırası

### 3.1. Yazılım Gereksinimleri

Python `3.12+` (Google Colab veya yerel Jupyter ortamı ile tam uyumlu):

```bash
pip install -r requirements.txt
```

`requirements.txt` yerel ortam sürümlerini içerir. Colab çalıştırması Python 3.13, NumPy 2.4.6, OpenCV 4.14.0, SciPy 1.16.3 ve scikit-image 0.25.2 ile yapılmış; aynı pipeline (Pipeline_D) seçilmiş ve doğrulama MAE'si 0.80 çıkmıştır.

### 3.2. Google Colab / Jupyter Notebook ile Çalıştırma (Önerilen)

1. `main.ipynb` dosyasını Google Colab veya Jupyter Notebook/Lab üzerinde açın.
2. Menüden **`Runtime -> Restart and run all`** (*Çalışma Zamanı -> Yeniden Başlat ve Tümünü Çalıştır*) seçeneğini tıklayın.
3. Notebook hiçbir manuel müdahale gerektirmeden veri setini doğrular/indirir, `Seed = 29035` ile 30 görüntüyü seçer, tüm kontrollü deneyleri, doğrulama seçimini, kilitleme adımlarını ve bağımsız test + zamansal analiz grafiklerini baştan sona üretir.

### 3.3. Modüler Komut Satırı Betikleri ile Adım Adım Çalıştırma

```bash
# 1. Aşama A–C: Veri inceleme, Seed=29035 ile kare seçimi ve yalnızca dev/val referans sayımı
python src/stage_a_c_data.py

# 2. Aşama D–J(1/2): Baseline sabitleme, 61 kontrollü deney ve 5 val karesinde aday seçimi
python src/stage_d_j1_experiments.py

# 3. Aşama J(2/2): Nihai pipeline ve 15 test tahmininin kilitlenmesi (02_GT okunmadan ÖNCE)
python src/stage_j2_lock.py

# 4. Aşama K: Korumalı test GT okuma, test metrikleri ve 3 bloklu zamansal analiz
python src/stage_k_test_eval.py

# 5. Aşama L: Tüm sayıları CSV/JSON çıktılarından dinamik okuyan PDF teknik rapor üretimi
python src/stage_l_report.py

# 6. Kalite Kontrol Kapıları (2x temiz yeniden çalıştırma deterministiklik testi dahil)
python src/verify_quality_gates.py
```

---

## 4. Seçilen Nihai Pipeline ve Deneysel Sonuç Özeti

- **Baseline Yöntemi (Sabitlenmiş):** Gri görüntü (`uint8`) -> Küresel Otsu Eşikleme -> 8-komşuluklu Bağlı Bileşen Analizi (`min_area = 40 px`, yalnızca 10 `dev` karesi üzerinde ızgara taramasıyla belirlenip sabitlenmiştir).
- **Seçilen Nihai Pipeline (`Pipeline_D`):**
  1. `uint8` (`1024×1024`) gri seviye okuma
  2. Uzamsal ön filtreleme: `Gaussian 5×5` ($\sigma = 1.2$) ile foton gürültüsü bastırma
  3. Yoğunluk dönüşümü: Yüzdelik (`p99.9`) ölçekli `Logaritmik Dönüşüm` $s = c \cdot \ln(1 + r)$
  4. Segmentasyon: Log-yoğunluk uzayında `Küresel Otsu Eşikleme`
  5. Morfolojik iyileştirme: Eliptik `Opening (3×3)` -> `Closing (5×5)` -> `İkili Delik Doldurma (Hole Fill)`
  6. Temas eden hücre ayırma ve sayım: Öklid Uzaklık Dönüşümü ($\sigma = 3.0$) + İşaretçi Kontrollü `Watershed` ($d_{\min} = 14\text{ px}$, $h = 4.0$, $\text{min\_area} = 250\text{ px}$)

| Değerlendirme Kümesi | Yöntem | Kare Sayısı | MAE | RMSE | Bias | Tam Doğru Sayım (%) | Ortalama Süre (sn) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Geliştirme (`dev`, Seq 01)** | Baseline (`Otsu + CCL, A>=40`) | 10 | `2.3000` | `3.0822` | `+0.9000` | `%20.00` | `0.0258` |
| **Geliştirme (`dev`, Seq 01)** | Nihai (`Pipeline_D`) | 10 | `1.3000` | `1.7607` | `-0.7000` | `%30.00` | `0.5756` |
| **Doğrulama (`val`, Seq 01)** | Nihai (`Pipeline_D`) | 5 | `0.8000` | `1.2649` | `-0.8000` | `%60.00` | `0.6773` |
| **Bağımsız Test (`test`, Seq 02)** | Baseline (`Otsu + CCL, A>=40`) | 15 | `10.1333` | `13.2966` | `+4.2667` | `%0.00` | `0.0454` |
| **Bağımsız Test (`test`, Seq 02)** | **Nihai (`Pipeline_D`)** | **15** | **`1.3333`** | **`1.6733`** | **`-1.2000`** | **`%26.67`** | **`0.3048`** |

---

## 5. Proje Klasör ve Dosya Yapısı

```text
.
├── main.ipynb                         # Çıktıları temizlenmiş, Colab "Restart & Run All" uyumlu ana Notebook
├── README.md                          # Proje kurulum, çalıştırma, yöntem ve sonuç kılavuzu
├── requirements.txt                   # Tam sürüm numaralarıyla Python kütüphane bağımlılıkları
├── .gitignore                         # data/, output_figures/ ve geçici dosyaları dışlayan kurallar
├── LICENSE                            # Depo lisans dosyası
├── selected_frames.csv                # Seed=29035 ile seçilen 30 karenin grup, sekans ve blok tablosu
├── dev_val_references.csv             # Yalnızca dev (10) ve val (5) karelerinin TRA referans sayıları
├── experiments.csv                    # Geliştirme kümesindeki 61 kontrollü deney ve ızgara taraması sonuçları
├── validation_results.csv             # Dört aday pipeline'ın 5 doğrulama karesindeki karşılaştırması
├── final_pipeline.json                # Kilitlenen nihai pipeline parametreleri, sürümler ve SHA-256 özeti
├── test_predictions_locked.csv        # Test referansları okunmadan ÖNCE kilitlenen 15 test tahmini
├── test_results.csv                   # Kilit sonrası hesaplanan kare bazlı bağımsız test sonuçları
├── test_metrics_summary.csv           # Baseline ve nihai yöntemin bağımsız test özet metrikleri
├── figures/
│   └── sekil5_zamansal_analiz.png     # Veri pikseli içermeyen 3 bloklu zamansal analiz grafiği
└── src/
    ├── stage_a_c_data.py              # Aşama A, B ve C (veri analizi, seçim ve dev/val referans okuma)
    ├── operators.py                   # Aşama D–H klasik görüntü işleme operatörleri ve süre ölçümü
    ├── stage_d_j1_experiments.py      # Aşama D–J(1/2) kontrollü deneyler, görseller ve val seçimi
    ├── stage_j2_lock.py               # Aşama J(2/2) nihai pipeline ve test tahminlerini kilitleme
    ├── test_gt_guarded.py             # Kilit dosyaları olmadan çalışmayı reddeden korumalı 02_GT okuyucu
    ├── stage_k_test_eval.py           # Aşama K bağımsız test değerlendirmesi ve zamansal analiz
    ├── stage_l_report.py              # Aşama L dinamik PDF teknik rapor üreticisi
    └── verify_quality_gates.py        # Bölüm 4 kalite kontrol ve 2x yeniden çalıştırma doğrulaması
```

---

## 6. Açıkça Kayıt Altına Alınan Tasarım Kararları ve Varsayımlar

1. **Seed Hesabı:** Öğrenci numarasının (`264327009`) son 5 hanesi (`27009`) ile `2026` toplanarak `Seed = 29035` elde edilmiştir.
2. **En Az 5 Kare Boşluk Koşulu:** İki indeks arasında en az 5 tam ara kare bulunması koşulu matematiksel olarak $|i - j| \ge 6$ (test blokları arasında `sonraki_baslangic - onceki_bitis >= 6`) biçiminde uygulanmış ve `assert` ile doğrulanmıştır.
3. **Bit Derinliği Kuralı:** `Fluo-N2DH-GOWT1` eğitim arşivindeki `01` ve `02` sekanslarındaki tüm görüntülerin doğrudan 8-bit (`uint8`, `1024×1024`) olduğu veriden doğrulanmıştır; 16-bit görüntülerle karşılaşılması durumu için deterministik doğrusal ölçekleme fonksiyonu (`to_uint8_deterministic`) ayrıca tanımlanmıştır.
4. **Histogram Matching Referans Seçimi:** Yalnızca 10 `dev` görüntüsünün `%99` yüzdelik parlaklıklarının medyanına en yakın kare olan `01/t069.tif` deterministik biçimde referans seçilmiştir.
5. **Git Kaydı Hakkında Not:** Çalışma yerel ortamda geliştirilmiş, dosyalar GitHub'a ayrı bir LOCK commit'i atılmadan toplu olarak yüklenmiştir. Bu nedenle GitHub commit geçmişi tek başına test sızıntısı olmadığını kanıtlamaz. Kilitleme şu mekanizmalarla sağlanmıştır: (i) `src/test_gt_guarded.py` kilit dosyaları olmadan test referanslarını okumayı reddeder; (ii) `test_predictions_locked.csv` referans/gerçek sayı sütunu içermez; (iii) `final_pipeline.json` içinde `locked_before_reading_test_references: true` kaydı ve `selected_frames.csv` SHA-256 özeti bulunur.
