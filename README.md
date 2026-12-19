# Banka Kredi Başvuruları Süreç Madenciliği (BPI Challenge 2012)

[![CI](https://github.com/Emiryorukks1/surec-madenciligi-kredi/actions/workflows/ci.yml/badge.svg)](https://github.com/Emiryorukks1/surec-madenciligi-kredi/actions/workflows/ci.yml)

Hollanda'daki bir finans kuruluşunun gerçek kredi başvuru olay kayıtları (**BPI Challenge 2012** — 13.087 başvuru, 164.506 tamamlanan olay) üzerinde süreç madenciliği ve erken aşama tahmin analizi.

Bu çalışmada amaç yalnızca süreç haritası çizmek değil; başvuruların nerede tıkandığını nicel olarak ölçmek, iş kurallarına aykırı vakaları tespit etmek ve karar henüz verilmeden (ilk 5 olaydan) kredi onayını ve gecikme riskini tahmin edebilmektir.

## Kullanılan Yöntemler

- **XES Ayrıştırma (`src/data_loader.py`):** Ham `BPI_Challenge_2012.xes.gz` XML dosyası harici bir kütüphaneye bağlı kalmadan `xml.etree.ElementTree.iterparse` ile akış halinde okunup `COMPLETE` olayları CSV'ye dönüştürülür.
- **Süreç Keşfi ve Performans (`src/process_mining.py`):** Directly-Follows Graph (DFG) geçiş frekansları, medyan / P90 / toplam bekleme süreleri, varyant Pareto dağılımı, yeniden işleme (rework) analizi (Mann–Whitney U testi) ve 5 iş kuralı üzerinden uygunluk (conformance) kontrolü.
- **Vaka Kümeleme (`src/clustering.py`):** Aktivite frekans dağılımı, süre, rework ve kredi tutarı özelliklerinden PCA + K-Means ve GMM karşılaştırması.
- **Erken Tahmin (`src/modeling.py`):** Nihai karar aktiviteleri (`A_APPROVED`, `A_DECLINED`, `A_CANCELLED` vb.) özniteliklerden tamamen dışlanarak yalnızca ilk 5 olaydan kredi onayı ve >14 gün SLA aşımı tahmini. Doğrulama kronolojik `TimeSeriesSplit` (5 kat) ve son %20 gelecek zaman test seti ile yapılır.
- **Arayüz (`app/streamlit_app.py`):** Süreç ağı, tekil başvuru zaman çizelgesi, darboğaz iyileştirme hesabı, onay tahmin simülatörü ve özel CSV olay kaydı yükleme ekranı.

## Öne Çıkan Bulgular

### 1. Süreç Akışı ve Varyant Dağılımı
- **Dönem:** 2011-09-30 – 2012-03-14 (13.087 başvuru, 164.506 olay, 23 aktivite)
- **Karar dağılımı:** 7.635 Reddedildi (%58.3), 2.807 İptal Edildi (%21.4), 2.246 Onaylandı (%17.2), 399 Tamamlanmadı (%3.0)
- **Süre:** Medyan 0.81 gün, ortalama 8.61 gün, P90 30.46 gün. Başvuruların %25.5'i 14 günlük SLA sınırını aşıyor.
- Toplam **4.336 farklı süreç yolu** mevcut. En sık tek yol (hızlı otomatik ret) tüm vakaların %26.2'sini oluşturuyor; kalan vakalar yüksek çeşitlilik gösteriyor.

![DFG En Sık Süreç Geçişleri](reports/figures/01_surec_akisi_dfg.png)
![Varyant Pareto Analizi](reports/figures/02_varyant_pareto.png)

### 2. Darboğazlar ve Döngü (Rework) Etkisi
Toplam kaybedilen süre (geçiş sayısı × bekleme) bazında en büyük üç darboğaz:
1. `Başvuru Tamamlama → Teklif Takip Araması`: **11.034 gün** toplam bekleme (P90: 189.5 saat)
2. `Teklif Takip Araması → İmzalı Teklif Döndü`: **9.684 gün** toplam bekleme (medyan: 71.2 saat)
3. `Teklif Takip Araması → Başvuru Doğrulama`: **5.287 gün** toplam bekleme (medyan: 51.8 saat)

Başvuruların **%53.6'sında** en az bir aktivite tekrarlanıyor. Döngüye giren başvuruların medyan süresi **13.59 gün** iken döngüsüz başvurular **0.0 gün** sürüyor (Mann–Whitney U, $p < 10^{-300}$). Beklemenin büyük bölümü telefonla takip ve imzalı evrakın geri dönmesi adımlarında biriktiği için dijital imza ve otomatik hatırlatma akışı SLA ihlallerini doğrudan azaltabilir.

![Darboğaz Analizi](reports/figures/03_darbogaz_bekleme.png)
![Rework Etkisi](reports/figures/04_rework_etkisi.png)

### 3. Uygunluk Kontrolü (Conformance) ve Vaka Kümeleme

| Kural | İhlal | İhlal (%) | Uyum (%) |
| :--- | :---: | :---: | :---: |
| SLA Aşımı (>14 gün) | 3.331 | 25.45 | 74.55 |
| Onaysız / Sıra Dışı Aktivasyon | 659 | 5.04 | 94.96 |
| Aşırı Teklif Revizyonu (>2) | 411 | 3.14 | 96.86 |
| Gönderilmeden Teklif Kabulü | 0 | 0.00 | 100.00 |
| Çelişkili Nihai Karar | 0 | 0.00 | 100.00 |

Kümeleme karşılaştırmasında **K-Means (`k=6`)**, **Silhouette = 0.511** skoruyla GMM modellerini geride bırakarak 6 farklı başvuru profili ayırdı.

![Vaka Kümeleme](reports/figures/05_vaka_kumeleme.png)
![Uygunluk ve SLA](reports/figures/08_uygunluk_ve_sla.png)

### 4. İlk 5 Olaydan Kredi Onayı ve SLA Tahmini

Karar aktiviteleri dışlanarak yalnızca ilk 5 olaydan eğitilen modellerin kronolojik son %20 test setindeki sonuçları:

| Model (Kredi Onayı) | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 0.870 | 0.496 | **0.867** | 0.427 | 0.463 | **0.165** |
| HistGradientBoosting | 0.866 | 0.480 | 0.866 | **0.429** | **0.471** | 0.166 |
| Extra Trees | 0.866 | 0.485 | 0.863 | 0.422 | 0.451 | 0.173 |
| Logistic Regression | 0.871 | 0.491 | 0.860 | 0.402 | 0.469 | 0.170 |
| Taban (Dummy) | 0.500 | 0.173 | 0.500 | 0.143 | 0.000 | 0.124 |

>14 gün SLA gecikme tahmininde en yüksek skoru **Logistic Regression** aldı (Test ROC-AUC: **0.835**, PR-AUC: **0.494**).

![Tahminsel ML Kredi Onayı](reports/figures/06_ml_onay_tahmini.png)

## Dizin Yapısı

```text
surec-madenciligi-kredi/
├── .github/workflows/ci.yml
├── app/streamlit_app.py
├── data/processed/
├── models/approval_predictor.joblib
├── reports/figures/
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── process_mining.py
│   ├── clustering.py
│   ├── modeling.py
│   ├── pipeline.py
│   └── generate_figures.py
├── tests/
├── Dockerfile
├── pyproject.toml
└── requirements.txt
```

## Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt

# Veriyi indir ve CSV'ye ayrıştır
python -m src.data_loader

# Analiz, kümeleme ve ML hattını çalıştır
python -m src.pipeline

# Rapor grafiklerini üret
python -m src.generate_figures

# Testleri çalıştır
pytest -v

# Arayüzü başlat
streamlit run app/streamlit_app.py
```

Docker ile çalıştırmak için:

```bash
docker build -t surec-madenciligi-kredi .
docker run -p 8501:8501 surec-madenciligi-kredi
```

## Veri Kaynağı

van Dongen, B.F. (2012), *BPI Challenge 2012*, 4TU.ResearchData (`DOI: 10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f`).
