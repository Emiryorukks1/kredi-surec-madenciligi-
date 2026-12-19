"""ProcessPulse — Banka Kredi Süreç Madenciliği (Kenar Çubuksuz Bento-Grid SaaS Arayüzü).

Çalıştırma:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src import modeling as M  # noqa: E402
from src import process_mining as PM  # noqa: E402

st.set_page_config(
    page_title="ProcessPulse | Kredi Süreç Zekâsı",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Kenar çubuğunu gizleyip tam ekran modern Bento-Grid + üst navigasyon tasarımı
st.markdown("""
<style>
    [data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none; }
    .block-container { max-width: 1440px; padding: 1.2rem 2rem 2rem 2rem; }

    .topbar {
        display: flex; align-items: center; justify-content: space-between;
        background: radial-gradient(circle at 10% 20%, rgba(245,158,11,0.16), rgba(15,23,42,0.95) 60%);
        border: 1px solid rgba(148,163,184,0.18);
        border-radius: 16px; padding: 18px 24px; margin-bottom: 14px;
        backdrop-filter: blur(10px);
    }
    .brand { font-size: 1.45rem; font-weight: 800; color: #f8fafc; letter-spacing: -0.02em; }
    .brand span { color: #f59e0b; }
    .pill-meta {
        display: inline-block; background: rgba(16,185,129,0.14); color: #34d399;
        border: 1px solid rgba(16,185,129,0.35); border-radius: 999px;
        padding: 4px 12px; font-size: 0.78rem; font-weight: 600; margin-left: 8px;
    }
    .bento {
        background: rgba(17,24,39,0.85);
        border: 1px solid rgba(148,163,184,0.14);
        border-radius: 14px; padding: 16px 18px; height: 100%;
    }
    .bento-title { color: #94a3b8; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em; }
    .bento-num { color: #f8fafc; font-size: 1.9rem; font-weight: 800; line-height: 1.2; margin: 4px 0; }
    .bento-foot { color: #64748b; font-size: 0.8rem; }
    .bento-amber { border-top: 3px solid #f59e0b; }
    .bento-emerald { border-top: 3px solid #10b981; }
    .bento-rose { border-top: 3px solid #f43f5e; }
    .bento-sky { border-top: 3px solid #38bdf8; }

    .step-row {
        display: flex; align-items: center; gap: 12px;
        background: #111827; border: 1px solid #1f2937; border-radius: 10px;
        padding: 10px 14px; margin-bottom: 8px;
    }
    .step-badge {
        min-width: 28px; height: 28px; border-radius: 50%;
        background: #f59e0b; color: #0b1120; font-weight: 800; font-size: 0.82rem;
        display: flex; align-items: center; justify-content: center;
    }
    .wait-pill {
        margin-left: auto; padding: 3px 10px; border-radius: 999px; font-size: 0.76rem; font-weight: 600;
        background: rgba(56,189,248,0.15); color: #38bdf8;
    }
    .wait-pill.slow { background: rgba(244,63,94,0.2); color: #fb7185; }
</style>
""", unsafe_allow_html=True)

PLOT_BASE = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(17,24,39,0.55)",
    font=dict(color="#e2e8f0"),
)


@st.cache_data(show_spinner="Süreç verileri yükleniyor...")
def load_all():
    if not C.CASES_CSV.exists():
        return None
    cases = pd.read_csv(C.CASES_CSV)
    cases["start_time"] = pd.to_datetime(cases["start_time"], format="ISO8601", utc=True)
    cases["end_time"] = pd.to_datetime(cases["end_time"], format="ISO8601", utc=True)
    events = pd.read_csv(C.EVENTS_CSV)
    events["timestamp"] = pd.to_datetime(events["timestamp"], format="ISO8601", utc=True)
    dfg = pd.read_csv(C.DFG_CSV)
    variants = pd.read_csv(C.VARIANTS_CSV)
    bottlenecks = pd.read_csv(C.BOTTLENECKS_CSV)
    rework = pd.read_csv(C.REWORK_CSV)
    conformance = pd.read_csv(C.CONFORMANCE_CSV)
    cl_bench = pd.read_csv(C.CLUSTER_BENCH_CSV)
    cl_prof = pd.read_csv(C.CLUSTER_PROFILE_CSV)
    ml_res = pd.read_csv(C.ML_RESULTS_CSV)
    ml_imp = pd.read_csv(C.ML_IMPORTANCE_CSV)
    ml_sla = pd.read_csv(C.PROCESSED_DIR / "ml_sla_karsilastirma.csv")
    summary = json.loads(C.SUMMARY_JSON.read_text(encoding="utf-8"))
    return (events, cases, dfg, variants, bottlenecks, rework, conformance,
            cl_bench, cl_prof, ml_res, ml_imp, ml_sla, summary)


@st.cache_resource(show_spinner="Tahmin modeli yükleniyor...")
def load_predictor():
    if C.APPROVAL_MODEL_FILE.exists():
        try:
            return M.load_model_bundle(C.APPROVAL_MODEL_FILE)
        except Exception:
            pass
    if C.EVENTS_CSV.exists() and C.CASES_CSV.exists():
        ev = pd.read_csv(C.EVENTS_CSV)
        ev["timestamp"] = pd.to_datetime(ev["timestamp"], format="ISO8601", utc=True)
        cs = pd.read_csv(C.CASES_CSV)
        cs["start_time"] = pd.to_datetime(cs["start_time"], format="ISO8601", utc=True)
        ds = M.build_prefix_dataset(ev, cs, prefix_len=C.PREFIX_LEN)
        out = M.train_and_evaluate(ds, target_col="is_approved")
        best_row = out["results"].loc[out["results"]["model"] == out["best_model"]].iloc[0]
        return dict(
            model=out["best_model_obj"], model_name=out["best_model"],
            features=list(M.FEATURE_COLS), medians=out["feature_medians"],
            positive_rate=out["positive_rate"],
            test_roc_auc=float(best_row["test_roc_auc"]),
            test_pr_auc=float(best_row["test_pr_auc"]),
        )
    return None


def make_process_graph(dfg_df: pd.DataFrame, max_edges: int = 24) -> go.Figure:
    """Soldan sağa katmanlı düğüm-ok süreç ağı haritası (Network graph)."""
    sub = dfg_df[dfg_df["source"] != dfg_df["target"]].head(max_edges).copy()
    nodes = list(dict.fromkeys(sub["source"].tolist() + sub["target"].tolist()))

    # Katman atama: başlangıç solda, nihai kararlar sağda, ara adımlar ortada
    layer_map = {
        "Başvuru Alındı": 0, "Kısmi Kayıt": 0.6, "Ön İnceleme (Lead)": 1.2,
        "Ön Kabul": 1.8, "Başvuru Tamamlama": 2.4, "Başvuru Kabul": 3.0,
        "Teklif Seçildi": 3.5, "Teklif Hazırlandı": 3.8, "Teklif Oluşturuldu": 4.2,
        "Teklif Gönderildi": 4.7, "Teklif Takip Araması": 5.3,
        "İmzalı Teklif Döndü": 5.9, "Başvuru Doğrulama": 6.4,
        "Eksik Evrak Araması": 6.4, "Dolandırıcılık İncelemesi": 5.5,
        "Teklif Kabul Edildi": 7.1, "Kredi Onaylandı": 7.6,
        "Sözleşme Kaydedildi": 8.0, "Kredi Aktifleştirildi": 8.4,
        "Reddedildi": 7.8, "İptal Edildi": 7.5, "Teklif İptal Edildi": 6.8,
        "Teklif Reddedildi": 7.2,
    }
    # Bilinmeyen düğümler (kullanıcı CSV'si için) otomatik sıraya dizilir
    xs, ys = {}, {}
    buckets: dict[float, list[str]] = {}
    for i, n in enumerate(nodes):
        lx = layer_map.get(n, round(i * 0.8, 1))
        xs[n] = lx
        buckets.setdefault(lx, []).append(n)
    for lx, grp in buckets.items():
        offsets = np.linspace(-(len(grp) - 1) / 2, (len(grp) - 1) / 2, len(grp))
        for n, oy in zip(grp, offsets):
            ys[n] = float(oy) * 1.4

    fig = go.Figure()
    max_cnt = max(sub["count"].max(), 1)
    for _, r in sub.iterrows():
        x0, y0 = xs[r["source"]], ys[r["source"]]
        x1, y1 = xs[r["target"]], ys[r["target"]]
        color = "#f43f5e" if r["median_hours"] >= 24 else ("#f59e0b" if r["median_hours"] >= 4 else "#10b981")
        width = 1.2 + 5.5 * (r["count"] / max_cnt)
        # Hafif kavisli kenar için orta nokta
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2 + (0.18 if y0 == y1 else 0.0)
        fig.add_scatter(
            x=[x0, mx, x1], y=[y0, my, y1], mode="lines",
            line=dict(color=color, width=width, shape="spline"),
            opacity=0.72, hoverinfo="text", showlegend=False,
            text=f"<b>{r['source']} → {r['target']}</b><br>Geçiş: {int(r['count']):,}<br>"
                 f"Medyan: {r['median_hours']:.1f} sa · Toplam kayıp: {r['total_wait_days']:,.0f} gün",
        )

    # Düğüm hacmi
    vol = sub.groupby("source")["count"].sum().add(sub.groupby("target")["count"].sum(), fill_value=0)
    node_sizes = [18 + 26 * (vol.get(n, 0) / max(vol.max(), 1)) for n in nodes]
    node_colors = [
        "#10b981" if "Onay" in n or "Aktif" in n else
        ("#f43f5e" if "Red" in n or "İptal" in n else "#1e3a5f")
        for n in nodes
    ]
    fig.add_scatter(
        x=[xs[n] for n in nodes], y=[ys[n] for n in nodes],
        mode="markers+text",
        marker=dict(size=node_sizes, color=node_colors, line=dict(color="#f8fafc", width=1.5)),
        text=nodes, textposition="top center", textfont=dict(size=10, color="#f1f5f9"),
        hoverinfo="text", showlegend=False,
        hovertext=[f"<b>{n}</b><br>Bağlantılı geçiş hacmi: {int(vol.get(n, 0)):,}" for n in nodes],
    )
    fig.update_layout(
        **PLOT_BASE, height=560, margin=dict(l=20, r=20, t=20, b=20),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    return fig


def make_sankey(dfg_df: pd.DataFrame, max_edges: int = 22) -> go.Figure:
    sub = dfg_df[dfg_df["source"] != dfg_df["target"]].head(max_edges).copy()
    nodes = list(dict.fromkeys(sub["source"].tolist() + sub["target"].tolist()))
    idx = {n: i for i, n in enumerate(nodes)}
    colors = ["rgba(244, 63, 94, 0.52)" if h >= 24 else "rgba(16, 185, 129, 0.40)"
              for h in sub["median_hours"]]
    fig = go.Figure(go.Sankey(
        node=dict(pad=18, thickness=16, line=dict(color="#334155", width=0.8), label=nodes, color="#1e293b"),
        link=dict(source=[idx[s] for s in sub["source"]], target=[idx[t] for t in sub["target"]],
                  value=sub["count"].tolist(), color=colors),
    ))
    fig.update_layout(**PLOT_BASE, height=540, margin=dict(l=10, r=10, t=15, b=10))
    return fig


loaded = load_all()
if loaded is None:
    st.error("İşlenmiş veri bulunamadı. Önce `python -m src.data_loader` ve `python -m src.pipeline` çalıştırın.")
    st.stop()

(events, cases, dfg, variants, bottlenecks, rework, conformance,
 cl_bench, cl_prof, ml_res, ml_imp, ml_sla, summary) = loaded

# --------------------------------------------------------------------------
# ÜST BAR + HAP NAVİGASYON (Kenar çubuğu yok!)
# --------------------------------------------------------------------------
st.markdown(
    f"""<div class="topbar">
        <div>
            <span class="brand">⚡ Process<span>Pulse</span></span>
            <span class="pill-meta">BPI Challenge 2012 · {summary['n_cases']:,} Başvuru</span>
            <span class="pill-meta" style="background:rgba(245,158,11,0.14);color:#fbbf24;border-color:rgba(245,158,11,0.35);">
                ROC-AUC {summary['ml_approval']['best_test_roc_auc']:.3f}
            </span>
        </div>
        <div style="color:#94a3b8;font-size:0.84rem;">{summary['period']} · {summary['n_events']:,} Olay</div>
    </div>""",
    unsafe_allow_html=True,
)

nav_col, filt_col = st.columns([4.2, 1])
view = nav_col.segmented_control(
    "Navigasyon",
    ["🧭 Kokpit & ROI", "🕸️ Süreç Ağı", "🔍 Başvuru Röntgeni", "🤖 ML & Kümeleme", "📂 Kendi CSV'n"],
    default="🧭 Kokpit & ROI",
    label_visibility="collapsed",
)
with filt_col.popover("🎛️ Filtreler & CSV"):
    outcomes = st.multiselect("Nihai Karar", sorted(cases["outcome"].unique()),
                              default=sorted(cases["outcome"].unique()))
    amt_max = float(np.nanpercentile(cases["amount_req"].dropna(), 99))
    amt_range = st.slider("Tutar (€)", 0, int(amt_max), (0, int(amt_max)), 500)
    only_rework = st.checkbox("Yalnızca döngülü vakalar")
    f = cases[cases["outcome"].isin(outcomes) & cases["amount_req"].fillna(0).between(*amt_range)]
    if only_rework:
        f = f[f["has_rework"]]
    st.download_button("📥 Filtreli Vakaları İndir", f.drop(columns=["variant_raw"], errors="ignore").to_csv(index=False).encode("utf-8"),
                       file_name="kredi_surec_vakalar.csv", mime="text/csv", use_container_width=True)

# --------------------------------------------------------------------------
# 1) KOKPİT & ROI SİMÜLATÖRÜ (Bento Grid)
# --------------------------------------------------------------------------
if view == "🧭 Kokpit & ROI":
    k = st.columns(4)
    k[0].markdown(f'<div class="bento bento-amber"><div class="bento-title">Aktif Başvuru</div>'
                  f'<div class="bento-num">{len(f):,}</div><div class="bento-foot">{len(variants):,} benzersiz yol</div></div>',
                  unsafe_allow_html=True)
    k[1].markdown(f'<div class="bento bento-emerald"><div class="bento-title">Kredi Onay Oranı</div>'
                  f'<div class="bento-num">%{100 * f["is_approved"].mean():.1f}</div>'
                  f'<div class="bento-foot">{int(f["is_approved"].sum()):,} onaylı kredi</div></div>',
                  unsafe_allow_html=True)
    k[2].markdown(f'<div class="bento bento-rose"><div class="bento-title">SLA Aşımı (>{C.SLA_DAYS:.0f} Gün)</div>'
                  f'<div class="bento-num">%{100 * f["sla_breach"].mean():.1f}</div>'
                  f'<div class="bento-foot">P90 süre: {f["duration_days"].quantile(0.9):.1f} gün</div></div>',
                  unsafe_allow_html=True)
    k[3].markdown(f'<div class="bento bento-sky"><div class="bento-title">Döngü (Rework) Oranı</div>'
                  f'<div class="bento-num">%{100 * f["has_rework"].mean():.1f}</div>'
                  f'<div class="bento-foot">Döngülü medyan: {summary["rework"]["median_days_rework"]} gün</div></div>',
                  unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([1.25, 1])

    # Sol: Süreç Dönüşüm Hunisi
    stages = [
        ("1. Başvuru Alındı", len(f)),
        ("2. Ön Kabul / İnceleme", int(f["variant_raw"].str.contains("A_PREACCEPTED|A_ACCEPTED", na=False).sum())),
        ("3. Teklif Gönderildi", int(f["variant_raw"].str.contains("O_SENT", na=False).sum())),
        ("4. İmzalı Teklif Döndü", int(f["variant_raw"].str.contains("O_SENT_BACK", na=False).sum())),
        ("5. Kredi Onaylandı", int(f["is_approved"].sum())),
    ]
    funnel = go.Figure(go.Funnel(
        y=[s[0] for s in stages], x=[s[1] for s in stages],
        textinfo="value+percent initial",
        marker=dict(color=["#334155", "#0284c7", "#38bdf8", "#f59e0b", "#10b981"]),
    ))
    funnel.update_layout(**PLOT_BASE, title="Kredi Başvuru Dönüşüm Hunisi", height=360,
                         margin=dict(l=10, r=10, t=42, b=10))
    left.plotly_chart(funnel, width="stretch")

    # Sağ: İş Etkisi / ROI What-If Simülatörü
    with right:
        st.markdown("#### 💰 İş Etkisi & E-İmza ROI Simülatörü")
        st.caption("En büyük 3 darboğaz (Teklif Takibi & İmzalı Evrak) dijitalleşirse banka ne kazanır?")
        rc1, rc2 = st.columns(2)
        improv = rc1.slider("Darboğaz iyileştirme (%)", 10, 70, 40, 5)
        cost_hr = rc2.slider("Operasyon maliyeti (€/saat)", 15, 120, 45, 5)

        top3_days = float(bottlenecks.head(3)["total_wait_days"].sum())
        saved_days = top3_days * (improv / 100.0)
        # Her başvuru başına aktif çalışma + takip eforu tahmini (beklemenin %5'i doğrudan işgücü)
        saved_eur = saved_days * 24.0 * 0.05 * cost_hr
        est_new_sla = max(0.0, float(100 * f["sla_breach"].mean()) * (1 - 0.65 * improv / 100.0))

        m1, m2, m3 = st.columns(3)
        m1.metric("Kurtarılan Bekleme", f"{saved_days:,.0f} gün")
        m2.metric("Tahmini Tasarruf", f"€{saved_eur:,.0f}")
        m3.metric("Yeni SLA Aşımı", f"%{est_new_sla:.1f}", f"-{100 * f['sla_breach'].mean() - est_new_sla:.1f} puan")

        cmp_fig = go.Figure(go.Bar(
            x=["Mevcut SLA Aşımı (%)", "İyileştirme Sonrası (%)"],
            y=[round(100 * f["sla_breach"].mean(), 1), round(est_new_sla, 1)],
            marker_color=["#f43f5e", "#10b981"], text=[f"%{100 * f['sla_breach'].mean():.1f}", f"%{est_new_sla:.1f}"],
            textposition="outside",
        ))
        cmp_fig.update_layout(**PLOT_BASE, height=205, margin=dict(l=10, r=10, t=10, b=10),
                              yaxis=dict(range=[0, 35]))
        st.plotly_chart(cmp_fig, width="stretch")

    # Alt satır: Uygunluk (Conformance) özeti
    st.markdown("#### ✅ Kurumsal Uygunluk Denetimi (Conformance)")
    st.dataframe(conformance, width="stretch", hide_index=True)

# --------------------------------------------------------------------------
# 2) SÜREÇ AĞI (Katmanlı Düğüm-Ok Grafiği + Sankey + Darboğaz)
# --------------------------------------------------------------------------
elif view == "🕸️ Süreç Ağı":
    c1, c2 = st.columns([3.3, 1])
    mode = c2.radio("Harita Tipi", ["🕸️ Düğüm–Ok Ağı", "🌊 Sankey Akışı"])
    max_e = c2.slider("Geçiş sayısı", 10, 40, 22)
    c2.markdown("""
    **Renk Kodu (Medyan Bekleme):**
    - 🟢 `< 4 saat` (Hızlı)
    - 🟡 `4–24 saat` (Orta)
    - 🔴 `≥ 24 saat` (Darboğaz)
    """)
    if mode == "🕸️ Düğüm–Ok Ağı":
        c1.plotly_chart(make_process_graph(dfg, max_edges=max_e), width="stretch")
    else:
        c1.plotly_chart(make_sankey(dfg, max_edges=max_e), width="stretch")

    b1, b2 = st.columns(2)
    bfig = px.bar(bottlenecks.head(10).sort_values("total_wait_days"),
                  x="total_wait_days", y="transition", orientation="h",
                  color="p90_hours", color_continuous_scale="YlOrRd",
                  title="En Büyük 10 Darboğaz (Toplam Kayıp Gün)")
    bfig.update_layout(**PLOT_BASE, height=380)
    b1.plotly_chart(bfig, width="stretch")

    rfig = px.bar(rework.head(10).sort_values("rework_case_pct"),
                  x="rework_case_pct", y="activity", orientation="h",
                  color="extra_events", color_continuous_scale="Plasma",
                  title="En Çok Döngüye (Rework) Giren Aktiviteler")
    rfig.update_layout(**PLOT_BASE, height=380)
    b2.plotly_chart(rfig, width="stretch")

# --------------------------------------------------------------------------
# 3) BAŞVURU RÖNTGENİ (Celonis Case Explorer)
# --------------------------------------------------------------------------
elif view == "🔍 Başvuru Röntgeni":
    st.markdown("#### 🔍 Tekil Başvuru Röntgeni (Case Timeline Replay)")
    st.caption("13.087 başvurudan herhangi birini seçip adım adım gerçek zaman akışını ve bekleme noktalarını inceleyin.")

    p1, p2, p3, p4 = st.columns([1, 1, 1, 1.5])
    longest_id = cases.loc[cases["duration_days"].idxmax(), "case_id"]
    rework_id = cases.loc[cases["rework_count"].idxmax(), "case_id"]
    fast_app = cases[cases["is_approved"] == 1].nsmallest(1, "duration_days")["case_id"].iloc[0]

    if "selected_case" not in st.session_state:
        st.session_state["selected_case"] = int(rework_id)
    if p1.button("⏱️ En Uzun Başvuru", use_container_width=True):
        st.session_state["selected_case"] = int(longest_id)
    if p2.button("🔁 En Çok Döngülü", use_container_width=True):
        st.session_state["selected_case"] = int(rework_id)
    if p3.button("⚡ En Hızlı Onay", use_container_width=True):
        st.session_state["selected_case"] = int(fast_app)

    case_ids = cases["case_id"].head(500).tolist()
    if st.session_state["selected_case"] not in case_ids:
        case_ids = [st.session_state["selected_case"]] + case_ids
    cid = p4.selectbox("Vaka No (Case ID)", case_ids,
                       index=case_ids.index(st.session_state["selected_case"]),
                       label_visibility="collapsed")

    crow = cases[cases["case_id"] == cid].iloc[0]
    cev = events[events["case_id"] == cid].sort_values("timestamp").reset_index(drop=True)
    cev["wait_h"] = cev["timestamp"].diff().dt.total_seconds().fillna(0) / 3600.0

    ck = st.columns(5)
    ck[0].metric("Vaka No", str(cid))
    ck[1].metric("Nihai Karar", crow["outcome"])
    ck[2].metric("Talep Tutarı", f"€{crow['amount_req']:,.0f}" if pd.notna(crow["amount_req"]) else "-")
    ck[3].metric("Toplam Süre", f"{crow['duration_days']:.2f} gün")
    ck[4].metric("Adım / Tekrar", f"{int(crow['n_events'])} / {int(crow['rework_count'])}")

    t1, t2 = st.columns([1.2, 1])
    with t1:
        st.markdown("**Adım Adım İşlem Çizelgesi**")
        for idx_r, r in cev.head(30).iterrows():
            slow_cls = "slow" if r["wait_h"] >= 24 else ""
            wait_txt = "Başlangıç" if idx_r == 0 else f"+{r['wait_h']:.1f} saat bekleme"
            st.markdown(
                f"""<div class="step-row">
                    <div class="step-badge">{idx_r + 1}</div>
                    <div>
                        <div style="font-weight:700;color:#f8fafc;">{r['activity_tr']}
                            <span style="color:#64748b;font-weight:400;font-size:0.8rem;">({r['activity']})</span>
                        </div>
                        <div style="font-size:0.78rem;color:#94a3b8;">
                            {r['timestamp']:%Y-%m-%d %H:%M} UTC · Personel: {r['resource']}
                        </div>
                    </div>
                    <div class="wait-pill {slow_cls}">{wait_txt}</div>
                </div>""",
                unsafe_allow_html=True,
            )
        if len(cev) > 30:
            st.caption(f"İlk 30 adım gösteriliyor (toplam {len(cev)} olay).")

    with t2:
        wfig = px.bar(cev.iloc[1:], x=np.arange(2, len(cev) + 1), y="wait_h", color="activity_tr",
                      title="Adımlar Arası Bekleme Süresi (Saat)",
                      labels={"x": "Adım Sırası", "wait_h": "Bekleme (Saat)", "activity_tr": "Aktivite"})
        wfig.update_layout(**PLOT_BASE, height=440)
        st.plotly_chart(wfig, width="stretch")

# --------------------------------------------------------------------------
# 4) ML & KÜMELEME
# --------------------------------------------------------------------------
elif view == "🤖 ML & Kümeleme":
    st.markdown("#### 🎯 Canlı Kredi Onay Simülatörü (Karar Öncesi İlk 5 Olay)")
    bundle = load_predictor()
    if bundle:
        med = bundle["medians"]
        s1, s2, s3 = st.columns(3)
        amt = s1.slider("Talep edilen tutar (€)", 1000, 60000, 12000, 500)
        elapsed = s1.slider("İlk 5 adımda geçen süre (saat)", 0.0, 200.0, 12.0, 1.0)
        rework_p = s2.slider("İlk 5 adımda tekrar (rework)", 0, 4, 0)
        n_res = s2.slider("Farklı personel sayısı", 1, 5, 2)
        sent_cnt = s3.selectbox("Teklif gönderildi mi? (O_SENT)", [0, 1], index=1)
        fraud_cnt = s3.selectbox("Dolandırıcılık incelemesi?", [0, 1], index=0)

        inp = dict(med)
        inp.update(amount_req=float(amt), log_amount=float(np.log1p(amt)),
                   prefix_elapsed_hours=float(elapsed), prefix_rework=float(rework_p),
                   n_resources_prefix=float(n_res), cnt_O_SENT=float(sent_cnt))
        inp["cnt_W_Beoordelen fraude"] = float(fraud_cnt)
        pred = M.predict_approval(bundle, inp)

        g1, g2 = st.columns([1.1, 1.9])
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=round(100 * pred["probability"], 1), number={"suffix": "%"},
            title={"text": f"Onay Olasılığı ({pred['tier']})"},
            gauge={"axis": {"range": [0, 100]},
                   "bar": {"color": "#10b981" if pred["probability"] >= 0.6 else ("#f59e0b" if pred["probability"] >= 0.3 else "#f43f5e")},
                   "bgcolor": "#1e293b"},
        ))
        gauge.update_layout(**PLOT_BASE, height=270, margin=dict(l=20, r=20, t=45, b=10))
        g1.plotly_chart(gauge, width="stretch")

        cdf = pred["contributions"].head(8).sort_values("delta_prob")
        cdf["yön"] = np.where(cdf["delta_prob"] >= 0, "Onayı artırır", "Onayı azaltır")
        bfig = px.bar(cdf, x="delta_prob", y="feature", color="yön", orientation="h",
                      color_discrete_map={"Onayı artırır": "#10b981", "Onayı azaltır": "#f43f5e"},
                      title="Öznitelik Katkıları (Medyana Göre Δ Olasılık)")
        bfig.update_layout(**PLOT_BASE, height=290)
        g2.plotly_chart(bfig, width="stretch")

    st.markdown("---")
    c1, c2 = st.columns(2)
    c1.markdown("**Kredi Onayı Tahmini (Kronolojik Test)**")
    c1.dataframe(ml_res, width="stretch", hide_index=True)
    c1.markdown("**SLA Gecikme (>14 Gün) Tahmini**")
    c1.dataframe(ml_sla, width="stretch", hide_index=True)
    c2.markdown(f"**Vaka Kümeleme Profilleri (K-Means, k={summary['clustering']['best_k']})**")
    pfig = px.bar(cl_prof, x="profile_name", y="n_cases", color="approval_pct",
                  color_continuous_scale="Viridis",
                  labels={"profile_name": "Profil", "n_cases": "Vaka", "approval_pct": "Onay (%)"})
    pfig.update_layout(**PLOT_BASE, height=340)
    c2.plotly_chart(pfig, width="stretch")

# --------------------------------------------------------------------------
# 5) KENDİ CSV OLAY KAYDINI YÜKLE
# --------------------------------------------------------------------------
else:
    st.markdown("#### 📂 Kendi CSV Olay Kaydını Analiz Et")
    st.caption("Herhangi bir kurumsal sürece ait `case_id`, `activity`, `timestamp` kolonlarını içeren CSV yükleyin.")
    up = st.file_uploader("CSV Dosyası Seç", type=["csv"])
    if up is not None:
        udf = pd.read_csv(up)
        cols = list(udf.columns)
        m1, m2, m3 = st.columns(3)
        c_col = m1.selectbox("Case ID", cols, index=0)
        a_col = m2.selectbox("Activity", cols, index=min(1, len(cols) - 1))
        t_col = m3.selectbox("Timestamp", cols, index=min(2, len(cols) - 1))
        if st.button("⚡ Süreci Keşfet", type="primary"):
            ev_u = udf[[c_col, a_col, t_col]].rename(
                columns={c_col: "case_id", a_col: "activity", t_col: "timestamp"}
            ).dropna()
            ev_u["timestamp"] = pd.to_datetime(ev_u["timestamp"], format="ISO8601", utc=True, errors="coerce")
            ev_u = ev_u.dropna(subset=["timestamp"])
            cs_u = PM.build_case_table(ev_u)
            dfg_u = PM.discover_dfg(ev_u, use_tr=False, min_freq=1)
            bn_u = PM.analyze_bottlenecks(dfg_u, top_n=10)
            st.plotly_chart(make_process_graph(dfg_u, max_edges=25), width="stretch")
            st.dataframe(bn_u[["transition", "count", "median_hours", "p90_hours", "total_wait_days"]].round(2),
                         width="stretch", hide_index=True)
