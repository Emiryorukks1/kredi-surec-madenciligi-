"""Süreç madenciliği motoru ve veri bütünlüğü testleri."""
import json

import pandas as pd

from src import config as C
from src import process_mining as PM


def test_synthetic_dfg_and_rework_detection():
    ev = pd.DataFrame({
        "case_id": ["c1", "c1", "c1", "c1", "c2", "c2"],
        "activity": ["A_SUBMITTED", "W_Check", "W_Check", "A_APPROVED", "A_SUBMITTED", "A_DECLINED"],
        "timestamp": pd.to_datetime([
            "2026-01-01 09:00", "2026-01-01 10:00", "2026-01-02 10:00", "2026-01-02 12:00",
            "2026-01-01 09:00", "2026-01-01 09:30",
        ], utc=True),
        "amount_req": [10000, 10000, 10000, 10000, 5000, 5000],
    })
    cases = PM.build_case_table(ev, sla_days=1.0)
    assert len(cases) == 2
    assert cases.loc[cases["case_id"] == "c1", "has_rework"].iloc[0]
    assert not cases.loc[cases["case_id"] == "c2", "has_rework"].iloc[0]
    assert cases.loc[cases["case_id"] == "c1", "is_approved"].iloc[0] == 1
    assert cases.loc[cases["case_id"] == "c2", "outcome"].iloc[0] == "Reddedildi"

    dfg = PM.discover_dfg(ev, use_tr=False, min_freq=1)
    assert len(dfg) >= 3
    rw, stats = PM.analyze_rework(ev, cases)
    assert rw.iloc[0]["activity"] == "W_Check"
    assert stats["rework_case_pct"] == 50.0


def test_processed_outputs_integrity():
    assert C.CASES_CSV.exists()
    assert C.SUMMARY_JSON.exists()
    cases = pd.read_csv(C.CASES_CSV)
    summary = json.loads(C.SUMMARY_JSON.read_text(encoding="utf-8"))
    assert len(cases) > 10000
    assert cases["case_id"].is_unique
    assert (cases["duration_hours"] >= 0).all()
    assert summary["n_cases"] == len(cases)
    assert summary["n_variants"] >= 100
