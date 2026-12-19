"""Uçtan uca Banka Kredi Süreç Madenciliği analiz hattı.

    python -m src.pipeline
"""
from __future__ import annotations

import json
import time

import pandas as pd

from . import clustering as CL
from . import config as C
from . import modeling as M
from . import process_mining as PM


def run() -> dict:
    t0 = time.time()
    print("1) Olay kaydı yükleniyor...")
    events = pd.read_csv(C.EVENTS_CSV)
    events["timestamp"] = pd.to_datetime(events["timestamp"], format="ISO8601", utc=True)

    print("2) Vaka tablosu ve performans metrikleri...")
    cases = PM.build_case_table(events, sla_days=C.SLA_DAYS)
    print(f"    {len(cases):,} kredi başvurusu | Onay: %{100 * cases['is_approved'].mean():.1f} | "
          f"Medyan süre: {cases['duration_days'].median():.2f} gün")

    print("3) Süreç keşfi (DFG), varyantlar, darboğazlar ve rework...")
    dfg = PM.discover_dfg(events, use_tr=True, min_freq=10)
    variants = PM.analyze_variants(cases)
    bottlenecks = PM.analyze_bottlenecks(dfg, top_n=15)
    rework_df, rework_stats = PM.analyze_rework(events, cases)
    conformance = PM.check_conformance(events, cases, sla_days=C.SLA_DAYS)
    resources = PM.resource_workload(events, top_n=15)

    n_var_80 = int((variants["cum_pct"] <= 80.0).sum()) + 1
    print(f"    {len(dfg)} DFG geçişi | {len(variants):,} varyant (ilk {n_var_80} varyant %80'i kapsar)")
    print(f"    Rework oranı: %{rework_stats['rework_case_pct']} "
          f"(medyan {rework_stats['median_days_rework']} gün vs {rework_stats['median_days_no_rework']} gün)")

    print("4) Vaka kümeleme (K-Means vs GMM)...")
    cl_bench, cl_labels, best_k = CL.benchmark_trace_clustering(events, cases)
    cases, cl_profiles = CL.profile_clusters(cases, cl_labels)
    print(f"    En iyi kümeleme: k={best_k} (Silhouette={cl_bench.iloc[0]['silhouette']:.3f})")

    print("5) Tahminsel Süreç İzleme (ilk 5 olaydan kredi onayı & SLA tahmini)...")
    prefix_ds = M.build_prefix_dataset(events, cases, prefix_len=C.PREFIX_LEN)
    ml_approval = M.train_and_evaluate(prefix_ds, target_col="is_approved")
    ml_sla = M.train_and_evaluate(prefix_ds, target_col="sla_breach")
    print(f"    Onay tahmini ({ml_approval['best_model']}): "
          f"Test ROC-AUC={ml_approval['results'].iloc[0]['test_roc_auc']:.3f}, "
          f"PR-AUC={ml_approval['results'].iloc[0]['test_pr_auc']:.3f}")
    print(f"    SLA gecikme ({ml_sla['best_model']}): "
          f"Test ROC-AUC={ml_sla['results'].iloc[0]['test_roc_auc']:.3f}, "
          f"PR-AUC={ml_sla['results'].iloc[0]['test_pr_auc']:.3f}")

    print("6) Çıktılar kaydediliyor...")
    cases.to_csv(C.CASES_CSV, index=False)
    dfg.to_csv(C.DFG_CSV, index=False)
    variants.to_csv(C.VARIANTS_CSV, index=False)
    bottlenecks.to_csv(C.BOTTLENECKS_CSV, index=False)
    rework_df.to_csv(C.REWORK_CSV, index=False)
    conformance.to_csv(C.CONFORMANCE_CSV, index=False)
    resources.to_csv(C.PROCESSED_DIR / "kaynak_isyuku.csv", index=False)
    cl_bench.to_csv(C.CLUSTER_BENCH_CSV, index=False)
    cl_profiles.to_csv(C.CLUSTER_PROFILE_CSV, index=False)
    ml_approval["results"].to_csv(C.ML_RESULTS_CSV, index=False)
    ml_approval["importance"].to_csv(C.ML_IMPORTANCE_CSV, index=False)
    C.ML_CURVES_JSON.write_text(json.dumps(ml_approval["curves"], indent=2), encoding="utf-8")
    ml_sla["results"].to_csv(C.PROCESSED_DIR / "ml_sla_karsilastirma.csv", index=False)
    M.save_model_bundle(ml_approval, C.APPROVAL_MODEL_FILE)

    summary = dict(
        n_events=int(len(events)),
        n_cases=int(len(cases)),
        n_activities=int(events["activity"].nunique()),
        period=f"{events['timestamp'].min():%Y-%m-%d} – {events['timestamp'].max():%Y-%m-%d}",
        outcomes=cases["outcome"].value_counts().to_dict(),
        approval_rate_pct=round(float(100.0 * cases["is_approved"].mean()), 1),
        median_duration_days=round(float(cases["duration_days"].median()), 2),
        mean_duration_days=round(float(cases["duration_days"].mean()), 2),
        p90_duration_days=round(float(cases["duration_days"].quantile(0.90)), 2),
        sla_days=C.SLA_DAYS,
        sla_breach_pct=round(float(100.0 * cases["sla_breach"].mean()), 1),
        n_variants=int(len(variants)),
        variants_for_80pct=n_var_80,
        top_variant_pct=round(float(variants.iloc[0]["pct"]), 1),
        top_bottleneck=bottlenecks.iloc[0]["transition"] if len(bottlenecks) else None,
        top_bottleneck_wait_days=round(float(bottlenecks.iloc[0]["total_wait_days"]), 1) if len(bottlenecks) else None,
        rework=rework_stats,
        clustering=dict(
            best_k=best_k,
            best_algorithm=cl_bench.iloc[0]["algorithm"],
            best_silhouette=float(cl_bench.iloc[0]["silhouette"]),
        ),
        ml_approval=dict(
            prefix_len=C.PREFIX_LEN,
            n_total=ml_approval["n_total"],
            test_period=ml_approval["test_period"],
            positive_rate=ml_approval["positive_rate"],
            best_model=ml_approval["best_model"],
            best_test_roc_auc=float(ml_approval["results"].iloc[0]["test_roc_auc"]),
            best_test_pr_auc=float(ml_approval["results"].iloc[0]["test_pr_auc"]),
        ),
        ml_sla=dict(
            best_model=ml_sla["best_model"],
            best_test_roc_auc=float(ml_sla["results"].iloc[0]["test_roc_auc"]),
            best_test_pr_auc=float(ml_sla["results"].iloc[0]["test_pr_auc"]),
        ),
        runtime_sec=round(time.time() - t0, 1),
    )
    C.SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Tamamlandı ({summary['runtime_sec']} sn).")
    return summary


if __name__ == "__main__":
    run()
