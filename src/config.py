"""Proje ayarları: dosya yolları, veri kaynağı ve süreç sabitleri."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = ROOT / "models"

RAW_XES_GZ = RAW_DIR / "BPI_Challenge_2012.xes.gz"
EVENTS_CSV = PROCESSED_DIR / "olay_kaydi.csv"
CASES_CSV = PROCESSED_DIR / "vakalar.csv"
DFG_CSV = PROCESSED_DIR / "surec_akisi_dfg.csv"
VARIANTS_CSV = PROCESSED_DIR / "varyantlar.csv"
BOTTLENECKS_CSV = PROCESSED_DIR / "darbogazlar.csv"
REWORK_CSV = PROCESSED_DIR / "rework_analizi.csv"
CONFORMANCE_CSV = PROCESSED_DIR / "uygunluk_ihlalleri.csv"
CLUSTER_BENCH_CSV = PROCESSED_DIR / "kumeleme_karsilastirma.csv"
CLUSTER_PROFILE_CSV = PROCESSED_DIR / "kume_profilleri.csv"
ML_RESULTS_CSV = PROCESSED_DIR / "ml_model_karsilastirma.csv"
ML_IMPORTANCE_CSV = PROCESSED_DIR / "ml_oznitelik_onemi.csv"
ML_CURVES_JSON = PROCESSED_DIR / "ml_egriler.json"
SUMMARY_JSON = PROCESSED_DIR / "ozet_metrikler.json"
APPROVAL_MODEL_FILE = MODELS_DIR / "approval_predictor.joblib"

for _d in (RAW_DIR, PROCESSED_DIR, FIGURES_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# BPI Challenge 2012 (Hollanda finans kurumu kredi başvuruları, DOI: 10.4121/uuid:3926db30-f712-4394-aebc-75976070e91f)
BPI_2012_URLS = [
    "https://github.com/gianmarchioni/MSc_Projects-BPM_LSTM/raw/main/BPI_Challenge_2012.xes.gz",
]

# SLA eşiği (gün): 14 günden uzun süren başvurular gecikmiş kabul edilir
SLA_DAYS = 14.0
PREFIX_LEN = 5  # Tahminsel modelde yalnızca ilk 5 olay kullanılır

# BPI 2012 aktivite kodlarının Türkçe açıklamaları
ACTIVITY_TR = {
    "A_SUBMITTED": "Başvuru Alındı",
    "A_PARTLYSUBMITTED": "Kısmi Kayıt",
    "A_PREACCEPTED": "Ön Kabul",
    "A_ACCEPTED": "Başvuru Kabul",
    "A_FINALIZED": "Teklif Hazırlandı",
    "A_APPROVED": "Kredi Onaylandı",
    "A_REGISTERED": "Sözleşme Kaydedildi",
    "A_ACTIVATED": "Kredi Aktifleştirildi",
    "A_DECLINED": "Reddedildi",
    "A_CANCELLED": "İptal Edildi",
    "O_SELECTED": "Teklif Seçildi",
    "O_CREATED": "Teklif Oluşturuldu",
    "O_SENT": "Teklif Gönderildi",
    "O_SENT_BACK": "İmzalı Teklif Döndü",
    "O_ACCEPTED": "Teklif Kabul Edildi",
    "O_DECLINED": "Teklif Reddedildi",
    "O_CANCELLED": "Teklif İptal Edildi",
    "W_Afhandelen leads": "Ön İnceleme (Lead)",
    "W_Completeren aanvraag": "Başvuru Tamamlama",
    "W_Nabellen offertes": "Teklif Takip Araması",
    "W_Valideren aanvraag": "Başvuru Doğrulama",
    "W_Nabellen incomplete dossiers": "Eksik Evrak Araması",
    "W_Beoordelen fraude": "Dolandırıcılık İncelemesi",
    "W_Wijzigen contractgegevens": "Sözleşme Güncelleme",
}
