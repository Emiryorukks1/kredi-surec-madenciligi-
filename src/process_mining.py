"""Saf Python Süreç Madenciliği (Process Mining) motoru.

Harici Graphviz / C bağımlılığı olmadan hem BPI Challenge 2012 hem de
kullanıcının yükleyeceği herhangi bir (case_id, activity, timestamp) CSV
olay kaydı üzerinde çalışır:
- Vaka tablosu ve performans metrikleri
- Directly-Follows Graph (DFG) keşfi (frekans + bekleme süreleri)
- Varyant (Pareto) analizi
- Darboğaz (Bottleneck) tespiti
- Yeniden işleme / döngü (Rework) analizi + Mann-Whitney U testi
- İş kuralı uygunluk kontrolü (Conformance Checking) ve SLA
- Kaynak (çalışan) iş yükü ve iş devri (Handover) analizi
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from . import config as C


def build_case_table(events: pd.DataFrame, sla_days: float = C.SLA_DAYS) -> pd.DataFrame:
    """Olay kaydından vaka (case) bazlı özet tablo üretir."""
    ev = events.sort_values(["case_id", "timestamp"])
    act_col = "activity_tr" if "activity_tr" in ev.columns else "activity"

    g = ev.groupby("case_id", sort=False)
    cases = pd.DataFrame({
        "start_time": g["timestamp"].first(),
        "end_time": g["timestamp"].last(),
        "n_events": g.size(),
        "n_unique_activities": g["activity"].nunique(),
        "variant": g[act_col].agg(lambda s: " → ".join(s.tolist())),
        "variant_raw": g["activity"].agg(lambda s: " → ".join(s.tolist())),
    })
    if "amount_req" in ev.columns:
        cases["amount_req"] = g["amount_req"].first()
    else:
        cases["amount_req"] = np.nan

    cases = cases.reset_index()
    cases["duration_hours"] = (cases["end_time"] - cases["start_time"]).dt.total_seconds() / 3600.0
    cases["duration_days"] = cases["duration_hours"] / 24.0
    cases["rework_count"] = cases["n_events"] - cases["n_unique_activities"]
    cases["has_rework"] = cases["rework_count"] > 0
    cases["sla_breach"] = cases["duration_days"] > sla_days

    # BPI 2012 nihai karar tespiti (varsa)
    act_sets = ev.groupby("case_id")["activity"].agg(set)
    cases["is_approved"] = cases["case_id"].map(lambda c: "A_APPROVED" in act_sets[c]).astype(int)
    cases["is_declined"] = cases["case_id"].map(lambda c: "A_DECLINED" in act_sets[c]).astype(int)
    cases["is_cancelled"] = cases["case_id"].map(lambda c: "A_CANCELLED" in act_sets[c]).astype(int)
    cases["outcome"] = np.select(
        [cases["is_approved"] == 1, cases["is_declined"] == 1, cases["is_cancelled"] == 1],
        ["Onaylandı", "Reddedildi", "İptal Edildi"],
        default="Tamamlanmadı/Diğer",
    )
    return cases.sort_values("start_time").reset_index(drop=True)


def discover_dfg(events: pd.DataFrame, use_tr: bool = True, min_freq: int = 10) -> pd.DataFrame:
    """Directly-Follows Graph (DFG): ardışık aktivite geçişleri ve bekleme süreleri."""
    ev = events.sort_values(["case_id", "timestamp"]).copy()
    col = "activity_tr" if (use_tr and "activity_tr" in ev.columns) else "activity"
    ev["next_case"] = ev["case_id"].shift(-1)
    ev["target"] = ev[col].shift(-1)
    ev["next_time"] = ev["timestamp"].shift(-1)

    edges = ev[ev["case_id"] == ev["next_case"]].copy()
    edges["wait_hours"] = (edges["next_time"] - edges["timestamp"]).dt.total_seconds().clip(lower=0) / 3600.0
    edges = edges.rename(columns={col: "source"})

    dfg = (
        edges.groupby(["source", "target"], as_index=False)
        .agg(
            count=("wait_hours", "size"),
            case_count=("case_id", "nunique"),
            mean_hours=("wait_hours", "mean"),
            median_hours=("wait_hours", "median"),
            p90_hours=("wait_hours", lambda s: float(np.percentile(s, 90))),
            total_wait_days=("wait_hours", lambda s: float(s.sum() / 24.0)),
        )
        .sort_values("count", ascending=False)
        .reset_index(drop=True)
    )
    return dfg[dfg["count"] >= min_freq].reset_index(drop=True)


def analyze_variants(cases: pd.DataFrame) -> pd.DataFrame:
    """Süreç varyantlarını (izlenen yolları) sıklık, süre ve onay oranına göre sıralar."""
    v = (
        cases.groupby("variant", as_index=False)
        .agg(
            case_count=("case_id", "size"),
            median_days=("duration_days", "median"),
            mean_days=("duration_days", "mean"),
            approval_rate=("is_approved", "mean"),
            rework_rate=("has_rework", "mean"),
        )
        .sort_values("case_count", ascending=False)
        .reset_index(drop=True)
    )
    v["pct"] = 100.0 * v["case_count"] / len(cases)
    v["cum_pct"] = v["pct"].cumsum()
    v["rank"] = np.arange(1, len(v) + 1)
    return v


def analyze_bottlenecks(dfg: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Toplam kaybedilen gün (etki = frekans × bekleme) bazında en büyük darboğazlar."""
    b = dfg[dfg["source"] != dfg["target"]].copy()
    b["transition"] = b["source"] + " → " + b["target"]
    return b.sort_values("total_wait_days", ascending=False).head(top_n).reset_index(drop=True)


def analyze_rework(events: pd.DataFrame, cases: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Aktivite bazında yeniden işleme (rework) sıklığı + Mann-Whitney U süre testi."""
    col = "activity_tr" if "activity_tr" in events.columns else "activity"
    counts = events.groupby(["case_id", col]).size().reset_index(name="n")
    rework_only = counts[counts["n"] > 1]

    n_cases = len(cases)
    rw = (
        rework_only.groupby(col, as_index=False)
        .agg(
            cases_with_rework=("case_id", "nunique"),
            extra_events=("n", lambda s: int((s - 1).sum())),
            max_repeats=("n", "max"),
        )
        .rename(columns={col: "activity"})
        .sort_values("cases_with_rework", ascending=False)
        .reset_index(drop=True)
    )
    rw["rework_case_pct"] = 100.0 * rw["cases_with_rework"] / max(n_cases, 1)

    d_rw = cases.loc[cases["has_rework"], "duration_days"]
    d_no = cases.loc[~cases["has_rework"], "duration_days"]
    pval = float(mannwhitneyu(d_rw, d_no, alternative="greater").pvalue) if len(d_rw) and len(d_no) else np.nan
    stats = dict(
        rework_case_pct=round(float(100.0 * cases["has_rework"].mean()), 1),
        median_days_rework=round(float(d_rw.median()), 2) if len(d_rw) else 0.0,
        median_days_no_rework=round(float(d_no.median()), 2) if len(d_no) else 0.0,
        approval_rate_rework=round(float(100.0 * cases.loc[cases["has_rework"], "is_approved"].mean()), 1) if len(d_rw) else 0.0,
        approval_rate_no_rework=round(float(100.0 * cases.loc[~cases["has_rework"], "is_approved"].mean()), 1) if len(d_no) else 0.0,
        mannwhitney_p=pval,
    )
    return rw, stats


def check_conformance(events: pd.DataFrame, cases: pd.DataFrame, sla_days: float = C.SLA_DAYS) -> pd.DataFrame:
    """İş kurallarına uygunluk kontrolü (Conformance Checking)."""
    ev = events.sort_values(["case_id", "timestamp"])
    first_pos = ev.groupby(["case_id", "activity"]).cumcount()
    # Her vaka için aktivite ilk sıra indeksi
    ev_idx = ev.assign(pos=ev.groupby("case_id").cumcount())
    first_idx = ev_idx[first_pos == 0].pivot(index="case_id", columns="activity", values="pos")
    offer_counts = ev[ev["activity"] == "O_CREATED"].groupby("case_id").size()

    def _has(col):
        return first_idx[col].notna() if col in first_idx.columns else pd.Series(False, index=first_idx.index)

    rules = []
    # 1) Onaysız aktivasyon
    if "A_ACTIVATED" in first_idx.columns and "A_APPROVED" in first_idx.columns:
        v1 = _has("A_ACTIVATED") & (~_has("A_APPROVED") | (first_idx["A_ACTIVATED"] < first_idx["A_APPROVED"]))
    else:
        v1 = pd.Series(False, index=first_idx.index)
    rules.append(("Onaysız Kredi Aktivasyonu", "A_ACTIVATED öncesinde A_APPROVED olmalı", int(v1.sum())))

    # 2) Gönderilmeden kabul edilen teklif
    if "O_ACCEPTED" in first_idx.columns and "O_SENT" in first_idx.columns:
        v2 = _has("O_ACCEPTED") & (~_has("O_SENT") | (first_idx["O_ACCEPTED"] < first_idx["O_SENT"]))
    else:
        v2 = pd.Series(False, index=first_idx.index)
    rules.append(("Gönderilmeden Teklif Kabulü", "O_ACCEPTED öncesinde O_SENT olmalı", int(v2.sum())))

    # 3) Çelişkili karar
    v3 = _has("A_APPROVED") & _has("A_DECLINED")
    rules.append(("Çelişkili Nihai Karar", "Aynı vakada hem A_APPROVED hem A_DECLINED olmamalı", int(v3.sum())))

    # 4) Aşırı teklif revizyonu (>2 teklif)
    v4 = int((offer_counts > 2).sum())
    rules.append(("Aşırı Teklif Revizyonu (>2)", "Tek başvuruda 2'den fazla teklif oluşturulması", v4))

    # 5) SLA aşımı (>14 gün)
    v5 = int((cases["duration_days"] > sla_days).sum())
    rules.append((f"SLA Aşımı (>{sla_days:.0f} gün)", f"Başvuru süresi {sla_days:.0f} günü aşmamalı", v5))

    n_cases = max(len(cases), 1)
    out = pd.DataFrame(rules, columns=["rule", "description", "violations"])
    out["violation_pct"] = (100.0 * out["violations"] / n_cases).round(2)
    out["compliance_pct"] = (100.0 - out["violation_pct"]).round(2)
    return out


def resource_workload(events: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Kaynak/çalışan bazlı işlem hacmi (SYSTEM/boş kayıtlar hariç)."""
    if "resource" not in events.columns:
        return pd.DataFrame()
    d = events[events["resource"].notna() & (~events["resource"].isin(["SYSTEM", "NONE", ""]))]
    if d.empty:
        return pd.DataFrame()
    return (
        d.groupby("resource", as_index=False)
        .agg(n_events=("case_id", "size"), n_cases=("case_id", "nunique"))
        .sort_values("n_events", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
