"""README ve rapor için 8 adet yüksek çözünürlüklü PNG grafik üretir.

Kullanım:
    python -m src.generate_figures
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import config as C

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
                     "axes.titleweight": "bold"})


def _save(fig, name: str) -> str:
    path = C.FIGURES_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def generate_all() -> list[str]:
    cases = pd.read_csv(C.CASES_CSV)
    dfg = pd.read_csv(C.DFG_CSV)
    variants = pd.read_csv(C.VARIANTS_CSV)
    bottlenecks = pd.read_csv(C.BOTTLENECKS_CSV)
    rework = pd.read_csv(C.REWORK_CSV)
    conformance = pd.read_csv(C.CONFORMANCE_CSV)
    cl_bench = pd.read_csv(C.CLUSTER_BENCH_CSV)
    cl_prof = pd.read_csv(C.CLUSTER_PROFILE_CSV)
    ml_imp = pd.read_csv(C.ML_IMPORTANCE_CSV)
    ml_curves = json.loads(C.ML_CURVES_JSON.read_text(encoding="utf-8"))
    summary = json.loads(C.SUMMARY_JSON.read_text(encoding="utf-8"))

    saved = []

    # 1) Süreç akışı (En sık 15 geçiş + medyan bekleme)
    print("1/8 En sık süreç geçişleri (DFG)...")
    top_dfg = dfg[dfg["source"] != dfg["target"]].head(15).copy()
    top_dfg["edge"] = top_dfg["source"] + " → " + top_dfg["target"]
    fig, ax = plt.subplots(figsize=(12, 6.5))
    bars = ax.barh(top_dfg["edge"], top_dfg["count"], color="#2c3e50")
    ax.invert_yaxis()
    for bar, (_, r) in zip(bars, top_dfg.iterrows()):
        ax.text(bar.get_width() + 120, bar.get_y() + bar.get_height() / 2,
                f"{int(r['count']):,} ({r['median_hours']:.1f} sa)", va="center", fontsize=8.5)
    ax.set_xlabel("Geçiş Sayısı (etiket: medyan bekleme süresi)")
    ax.set_title("Directly-Follows Graph (DFG): En Sık 15 Süreç Geçişi")
    ax.set_xlim(0, top_dfg["count"].max() * 1.24)
    saved.append(_save(fig, "01_surec_akisi_dfg"))

    # 2) Varyant Pareto analizi
    print("2/8 Varyant Pareto analizi...")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    v_top = variants.head(50)
    axes[0].bar(v_top["rank"], v_top["pct"], color="#3498db", alpha=0.85, label="Varyant payı (%)")
    ax2 = axes[0].twinx()
    ax2.plot(v_top["rank"], v_top["cum_pct"], color="#c0392b", lw=2.2, label="Kümülatif (%)")
    ax2.axhline(80, ls="--", color="gray", lw=1)
    axes[0].set_xlabel("Varyant Sırası (İlk 50)")
    axes[0].set_ylabel("Vaka Payı (%)")
    ax2.set_ylabel("Kümülatif Kapsama (%)", color="#c0392b")
    axes[0].set_title(f"Varyant Pareto Eğrisi (Toplam {len(variants):,} benzersiz yol)")

    v10 = variants.head(10).copy()
    v10["short"] = v10["variant"].apply(lambda s: s if len(s) <= 45 else s[:42] + "...")
    axes[1].barh(v10["short"], v10["case_count"], color="#16a085")
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Başvuru Sayısı")
    axes[1].set_title("En Sık 10 Süreç Yolu (Varyant)")
    fig.tight_layout()
    saved.append(_save(fig, "02_varyant_pareto"))

    # 3) Darboğaz (Bottleneck) analizi
    print("3/8 Darboğaz bekleme süreleri...")
    b12 = bottlenecks.head(12)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    axes[0].barh(b12["transition"], b12["total_wait_days"], color="#c0392b")
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Toplam Kaybedilen Süre (Gün = Frekans × Bekleme)")
    axes[0].set_title("En Büyük 12 Süreç Darboğazı (Toplam Etki)")

    y = np.arange(len(b12))
    axes[1].barh(y - 0.18, b12["median_hours"], height=0.35, color="#34495e", label="Medyan (saat)")
    axes[1].barh(y + 0.18, b12["p90_hours"], height=0.35, color="#e67e22", label="P90 (saat)")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(b12["transition"])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Bekleme Süresi (Saat)")
    axes[1].set_title("Medyan vs. P90 Geçiş Bekleme Süresi")
    axes[1].legend()
    fig.tight_layout()
    saved.append(_save(fig, "03_darbogaz_bekleme"))

    # 4) Rework (Döngü) analizi
    print("4/8 Rework (döngü) etkisi...")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    rw10 = rework.head(10)
    axes[0].barh(rw10["activity"], rw10["rework_case_pct"], color="#8e44ad")
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Döngü Yaşanan Başvuru Oranı (%)")
    axes[0].set_title("En Çok Tekrarlanan (Rework) Aktiviteler")

    rw_cmp = cases.assign(grup=np.where(cases["has_rework"], "Döngülü (Rework Var)", "Döngüsüz"))
    sns.boxplot(data=rw_cmp, x="grup", y="duration_days", showfliers=False,
                palette=["#16a085", "#c0392b"], hue="grup", legend=False, ax=axes[1])
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Başvuru Süresi (Gün, uç değerler hariç)")
    axes[1].set_title(
        f"Döngünün Süreye Etkisi (Medyan: {summary['rework']['median_days_rework']} vs "
        f"{summary['rework']['median_days_no_rework']} gün)"
    )
    fig.tight_layout()
    saved.append(_save(fig, "04_rework_etkisi"))

    # 5) Vaka kümeleme (Trace Clustering)
    print("5/8 Vaka kümeleme karşılaştırması ve profiller...")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    axes[0].barh(cl_bench["algorithm"], cl_bench["silhouette"],
                 color=["#16a085" if i == 0 else "#7f8c8d" for i in range(len(cl_bench))])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Silhouette Skoru (yüksek = daha iyi)")
    axes[0].set_title("Vaka Kümeleme Algoritmaları Karşılaştırması")

    axes[1].barh(cl_prof["profile_name"], cl_prof["n_cases"], color="#2980b9")
    axes[1].invert_yaxis()
    for i, r in cl_prof.iterrows():
        axes[1].text(r["n_cases"] + 80, i,
                     f"%{r['share_pct']:.1f} | Onay:%{r['approval_pct']:.0f} | {r['median_days']:.1f}g",
                     va="center", fontsize=8.5)
    axes[1].set_xlim(0, cl_prof["n_cases"].max() * 1.45)
    axes[1].set_xlabel("Başvuru Sayısı")
    axes[1].set_title(f"Keşfedilen Süreç Profilleri (k={summary['clustering']['best_k']})")
    fig.tight_layout()
    saved.append(_save(fig, "05_vaka_kumeleme"))

    # 6) Tahminsel ML: ROC, PR ve Permütasyon Önemi
    print("6/8 Tahminsel ML (Kredi Onayı) grafikleri...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    best_m = summary["ml_approval"]["best_model"]
    for name, c in ml_curves.items():
        ls = "--" if "Dummy" in name else "-"
        lw = 2.5 if name == best_m else 1.5
        axes[0].plot(c["fpr"], c["tpr"], ls=ls, lw=lw, label=f"{name} ({c['roc_auc']:.3f})")
        axes[1].plot(c["recall"], c["precision"], ls=ls, lw=lw, label=f"{name} ({c['pr_auc']:.3f})")
    axes[0].set_title("ROC Eğrisi (İlk 5 Olay → Onay)")
    axes[0].set_xlabel("Yanlış Pozitif Oranı")
    axes[0].set_ylabel("Doğru Pozitif Oranı")
    axes[0].legend(fontsize=8)
    axes[1].set_title("Precision–Recall Eğrisi")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8)
    top_imp = ml_imp.head(10)
    axes[2].barh(top_imp["feature"], top_imp["importance_mean"], xerr=top_imp["importance_std"], color="#2980b9")
    axes[2].invert_yaxis()
    axes[2].set_xlabel("ROC-AUC Düşüşü (Permütasyon Önemi)")
    axes[2].set_title(f"Öznitelik Önemi ({best_m})")
    fig.tight_layout()
    saved.append(_save(fig, "06_ml_onay_tahmini"))

    # 7) Kredi tutarı ve nihai karar analizi
    print("7/8 Kredi tutarı ve karar dağılımı...")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    out_cnt = cases["outcome"].value_counts()
    axes[0].bar(out_cnt.index, out_cnt.values, color=["#e74c3c", "#95a5a6", "#27ae60", "#34495e"][:len(out_cnt)])
    axes[0].set_ylabel("Başvuru Sayısı")
    axes[0].set_title("Nihai Başvuru Karar Dağılımı")

    amt = cases.dropna(subset=["amount_req"]).copy()
    amt["tutar_grubu"] = pd.cut(amt["amount_req"], [0, 5000, 10000, 20000, 40000, 1e9],
                                labels=["≤5k€", "5–10k€", "10–20k€", "20–40k€", ">40k€"])
    grp = amt.groupby("tutar_grubu", observed=False)["is_approved"].mean() * 100
    axes[1].bar(grp.index.astype(str), grp.values, color="#16a085")
    axes[1].set_ylabel("Onay Oranı (%)")
    axes[1].set_xlabel("Talep Edilen Kredi Tutarı")
    axes[1].set_title("Kredi Tutarına Göre Onay Oranı")
    fig.tight_layout()
    saved.append(_save(fig, "07_tutar_ve_karar"))

    # 8) Uygunluk (Conformance) ve SLA
    print("8/8 Uygunluk ve SLA grafiği...")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    axes[0].barh(conformance["rule"], conformance["violation_pct"], color="#c0392b")
    axes[0].invert_yaxis()
    axes[0].set_xlabel("İhlal Oranı (%)")
    axes[0].set_title("İş Kuralı Uygunluk Kontrolü (Conformance)")

    d_clip = cases["duration_days"].clip(upper=45)
    axes[1].hist(d_clip, bins=45, color="#34495e", edgecolor="white")
    axes[1].axvline(C.SLA_DAYS, ls="--", color="#c0392b", lw=2, label=f"SLA Eşiği ({C.SLA_DAYS:.0f} gün)")
    axes[1].set_xlabel("İşlem Süresi (Gün, 45 günde kesilmiş)")
    axes[1].set_ylabel("Başvuru Sayısı")
    axes[1].set_title(f"Başvuru Süresi Dağılımı (SLA Aşımı: %{summary['sla_breach_pct']})")
    axes[1].legend()
    fig.tight_layout()
    saved.append(_save(fig, "08_uygunluk_ve_sla"))

    print(f"Toplam {len(saved)} grafik kaydedildi → {C.FIGURES_DIR}")
    return saved


if __name__ == "__main__":
    generate_all()
