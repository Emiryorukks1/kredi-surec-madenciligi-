# ⚙️ Banka Kredi Başvuruları — Süreç Madenciliği (Process Mining)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![BPI 2012](https://img.shields.io/badge/Dataset-BPI_Challenge_2012-0f766e)

> **Proje Hakkında:** Bu proje, **Veri Madenciliği** dersi kapsamında kurumsal iş süreçlerini uçtan uca analiz etmek amacıyla geliştirilmiştir. Hollanda'daki gerçek bir finans kuruluşunun **BPI Challenge 2012** kredi başvuru olay kaydı (**13.087 başvuru, 164.506 olay**) üzerinde; **Directly-Follows Graph (DFG)** süreç keşfi, **Varyant Pareto** analizi, **Darboğaz & Rework (Döngü)** tespiti, **Uygunluk (Conformance) & SLA** kontrolü, **Vaka Kümeleme (K-Means vs. GMM)** ve **Tahminsel Süreç İzleme (Predictive Process Monitoring — Random Forest / HistGradientBoosting / Extra Trees / Logistic Regression)** uygulanmıştır. Proje, kullanıcının kendi CSV olay kaydını da yükleyip analiz edebildiği **Celonis-tarzı 7 sekmeli Streamlit uygulaması**, **Docker** ve **pytest + GitHub Actions CI** ile paketlenmiştir.

---

## 🎯 Yöntemler ve Doğrulama Çerçevesi

| Aşama | Yöntem / Algoritma | Doğrulama / Çıktı |
| :--- | :--- | :--- |
| **XES Ayrıştırma** | Akış tabanlı `xml.etree.ElementTree.iterparse` (`gzip`) | 164.506 `COMPLETE` olayı, 23 aktivite, 3 alt süreç (`A_`, `O_`, `W_`) |
| **Süreç Keşfi (DFG)** | Directly-Follows Graph (frekans + medyan/P90/toplam bekleme) | 125 geçiş, interaktif Sankey akış diyagramı |
| **Varyant & Darboğaz** | Pareto analizi + Etki skoru ($\text{frekans} \times \text{bekleme}$) | 4.336 benzersiz yol; toplam kayıp gün bazlı darboğaz sıralaması |
| **Döngü (Rework)** | Tekrar sıklığı + **Mann–Whitney U** hipotez testi | Döngülü vs. döngüsüz başvuruların süre farkı ($p < 10^{-300}$) |
| **Uygunluk & SLA** | 5 kurumsal iş kuralı denetimi (Conformance Checking) | Sıra ihlali, aşırı teklif revizyonu ve >14 gün SLA aşımı |
| **Vaka Kümeleme** | PCA + **K-Means vs. GMM** ($k=3..6$) | Silhouette (`0.511`), Davies–Bouldin, Calinski–Harabasz + 6 iş profili |
| **Tahminsel ML** | **İlk 5 olaydan** kredi onayı & SLA tahmini (sıfır karar sızıntısı) | 5 katlı kronolojik `TimeSeriesSplit` + son %20 gelecek test + Permütasyon Önemi |
| **Ürün & MLOps** | **Streamlit (7 sekme) + CSV Yükleyici + Docker + CI** | Canlı onay simülatörü, özel CSV analizi ve otomatik `pytest` testleri |

---

## 📊 Temel Bulgular ve İş Yorumu

### 1. Süreç Özeti ve Varyant Karmaşıklığı
- **Dönem:** `2011-09-30` – `2012-03-14` (**13.087** kredi başvurusu, **164.506** tamamlanan olay)
- **Nihai Kararlar:** Reddedildi **7.635** (%58.3) · İptal Edildi **2.807** (%21.4) · **Onaylandı 2.246 (%17.2)** · Tamamlanmadı **399** (%3.0)
- **Süre Dağılımı:** Medyan **0.81 gün**, Ortalama **8.61 gün**, P90 **30.46 gün** (**%25.5 SLA aşımı**, >14 gün)
- **Spaghetti Süreç:** Toplam **4.336 farklı süreç yolu (varyant)** vardır; en sık tek yol (hızlı otomatik ret) başvuruların **%26.2'sini** kapsarken, kalan başvurular yüksek çeşitlilik göstermektedir.

![DFG En Sık Süreç Geçişleri](reports/figures/01_surec_akisi_dfg.png)
![Varyant Pareto Analizi](reports/figures/02_varyant_pareto.png)

### 2. En Büyük Darboğazlar ve Döngü (Rework) Maliyeti
- **1 numaralı darboğaz:** `Başvuru Tamamlama → Teklif Takip Araması` — toplam **11.034 gün** kayıp bekleme (P90 = `189.5 saat`)
- **2 numaralı darboğaz:** `Teklif Takip Araması → İmzalı Teklif Döndü` — toplam **9.684 gün** kayıp bekleme (medyan `71.2 saat`)
- **3 numaralı darboğaz:** `Teklif Takip Araması → Başvuru Doğrulama` — toplam **5.287 gün** kayıp bekleme (medyan `51.8 saat`)
- **Rework Etkisi:** Başvuruların **%53.6'sında** en az bir aktivite tekrarlanmıştır. Döngüye giren başvuruların medyan süresi **13.59 gün** iken döngüsüz başvurular **0.0 gün** sürmektedir (Mann–Whitney U, $p \approx 0$).

> **İş Önerisi:** En büyük bekleme kaybı telefonla teklif takibi ve imzalı evrakın geri dönmesi adımlarındadır. **Dijital imza (e-imza)** ve otomatik SMS/mobil bildirim akışıyla bu iki geçişteki beklemenin azaltılması, SLA aşım oranını (%25.5) doğrudan aşağı çekecektir.

![Darboğaz Analizi](reports/figures/03_darbogaz_bekleme.png)
![Rework Etkisi](reports/figures/04_rework_etkisi.png)

### 3. Uygunluk Kontrolü (Conformance Checking) ve Vaka Kümeleme

| İş Kuralı | İhlal Sayısı | İhlal Oranı (%) | Uyum (%) |
| :--- | :---: | :---: | :---: |
| **SLA Aşımı (>14 gün)** | 3.331 | 25.45 | 74.55 |
| **Onaysız / Sıra Dışı Kredi Aktivasyonu** | 659 | 5.04 | 94.96 |
| **Aşırı Teklif Revizyonu (>2 teklif)** | 411 | 3.14 | 96.86 |
| **Gönderilmeden Teklif Kabulü** | 0 | 0.00 | 100.00 |
| **Çelişkili Nihai Karar** | 0 | 0.00 | 100.00 |

**Vaka Kümeleme:** Aktivite dağılımı + süre + rework + tutar vektörleri üzerinde **K-Means (`k=6`)**, **Silhouette = 0.511** ile GMM modellerini geride bırakarak 6 belirgin başvuru profili ortaya çıkarmıştır.

![Vaka Kümeleme](reports/figures/05_vaka_kumeleme.png)
![Uygunluk ve SLA](reports/figures/08_uygunluk_ve_sla.png)

### 4. Tahminsel Süreç İzleme (Veri Sızıntısız Erken Tahmin)
**Problem:** Herhangi bir nihai karar aktivitesi (`A_APPROVED`, `A_DECLINED`, `A_CANCELLED` vb.) gerçekleşmeden önce, başvurunun yalnızca **ilk 5 olayına** bakarak kredi onayını ve >14 gün SLA aşımını tahmin etmek.

| Model (Kredi Onayı Tahmini) | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | Brier (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.870** | **0.496** | **0.867** | 0.427 | 0.463 | **0.165** |
| HistGradientBoosting | 0.866 | 0.480 | 0.866 | **0.429** | **0.471** | 0.166 |
| Extra Trees | 0.866 | 0.485 | 0.863 | 0.422 | 0.451 | 0.173 |
| Logistic Regression | 0.871 | 0.491 | 0.860 | 0.402 | 0.469 | 0.170 |
| Taban (Dummy) | 0.500 | 0.173 | 0.500 | 0.143 | 0.000 | 0.124 |

*SLA Gecikme (>14 gün) Tahmini:* En iyi model **Logistic Regression** (**Test ROC-AUC = 0.835**, **PR-AUC = 0.494**).

![Tahminsel ML Kredi Onayı](reports/figures/06_ml_onay_tahmini.png)

---

## 📁 Proje Yapısı

```text
surec-madenciligi-kredi/
├── .github/workflows/ci.yml        # GitHub Actions otomatik pytest hattı
├── .streamlit/config.toml          # Özel kurumsal tema
├── app/
│   └── streamlit_app.py            # 7 sekmeli Celonis-tarzı panel + özel CSV yükleyici
├── data/
│   ├── raw/                        # Ham BPI Challenge 2012 XES.GZ (gitignore)
│   └── processed/                  # Olay kaydı, vakalar, DFG, varyant, darboğaz, ML çıktıları
├── models/
│   └── approval_predictor.joblib   # Eğitilmiş erken onay tahmin modeli
├── reports/figures/                # 8 adet yüksek çözünürlüklü PNG grafik
├── src/
│   ├── config.py                   # Sabitler, yollar ve Türkçe aktivite sözlüğü
│   ├── data_loader.py              # BPI 2012 indirici ve düşük bellekli XES ayrıştırıcı
│   ├── process_mining.py           # DFG, varyant, darboğaz, rework, uygunluk, kaynak motoru
│   ├── clustering.py               # PCA + K-Means vs. GMM vaka kümeleme ve profilleme
│   ├── modeling.py                 # Veri sızıntısız prefix ML (Onay & SLA) + canlı tahmin
│   ├── pipeline.py                 # Uçtan uca analiz hattı
│   └── generate_figures.py         # 8 rapor grafiğini üreten betik
├── tests/                          # pytest süreç madenciliği ve veri sızıntısı testleri
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## 🚀 Kurulum, Çalıştırma ve Testler

```bash
# 1. Bağımlılıkları kur
pip install -r requirements.txt

# 2. BPI Challenge 2012 verisini indir ve ayrıştır
python -m src.data_loader

# 3. Süreç madenciliği, kümeleme ve tahminsel ML hattını çalıştır
python -m src.pipeline

# 4. 8 rapor grafiğini üret
python -m src.generate_figures

# 5. Birim ve veri sızıntısı testlerini çalıştır
pytest -v

# 6. Celonis-tarzı Streamlit panelini başlat
streamlit run app/streamlit_app.py

# Alternatif: Docker ile çalıştır
docker build -t surec-madenciligi-kredi .
docker run -p 8501:8501 surec-madenciligi-kredi
```

---

## 📚 Veri Kaynağı
- **BPI Challenge 2012:** van Dongen, B.F. (2012), *BPI Challenge 2012*, 4TU.ResearchData (`DOI: 10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f`).
