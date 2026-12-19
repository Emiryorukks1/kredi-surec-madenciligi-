"""Tahminsel süreç izleme: veri sızıntısı, kronolojik ayrım ve model döngüsü testleri."""
import pandas as pd

from src import config as C
from src import modeling as M


def test_prefix_features_exclude_decision_leakage():
    """Karar aktiviteleri öznitelik listesinde kesinlikle yer almamalı."""
    for leaky in M.LEAKY_ACTIVITIES:
        assert f"cnt_{leaky}" not in M.FEATURE_COLS


def test_ml_results_outperform_dummy():
    res = pd.read_csv(C.ML_RESULTS_CSV)
    dummy_roc = res.loc[res["model"] == "Taban (Dummy)", "test_roc_auc"].iloc[0]
    best_roc = res.loc[res["model"] != "Taban (Dummy)", "test_roc_auc"].max()
    assert best_roc > dummy_roc + 0.10


def test_model_save_load_roundtrip(tmp_path):
    """Sürüm bağımsız kaydet-yükle-tahmin döngüsü."""
    ev = pd.read_csv(C.EVENTS_CSV)
    ev["timestamp"] = pd.to_datetime(ev["timestamp"], format="ISO8601", utc=True)
    cs = pd.read_csv(C.CASES_CSV)
    cs["start_time"] = pd.to_datetime(cs["start_time"], format="ISO8601", utc=True)
    # Hızlı doğrulama için kronolojik ilk 2000 vaka
    cs_sub = cs.head(2000)
    ev_sub = ev[ev["case_id"].isin(cs_sub["case_id"])]
    ds = M.build_prefix_dataset(ev_sub, cs_sub, prefix_len=C.PREFIX_LEN)
    assert ds["start_time"].is_monotonic_increasing

    out = M.train_and_evaluate(ds, target_col="is_approved")
    p = tmp_path / "model.joblib"
    M.save_model_bundle(out, p)
    bundle = M.load_model_bundle(p)
    pred = M.predict_approval(bundle, bundle["medians"])
    assert 0.0 <= pred["probability"] <= 1.0
    assert len(pred["contributions"]) == len(M.FEATURE_COLS)
