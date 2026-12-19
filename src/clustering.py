"""Vaka Kümeleme (Trace Clustering) ve algoritma karşılaştırması.

Her kredi başvurusunu:
- Aktivite sıklığı vektörü (bag-of-activities)
- Log işlem süresi, olay sayısı, rework sayısı, talep tutarı (log)
ile temsil edip K-Means ve GMM algoritmalarını Silhouette, Davies-Bouldin ve
Calinski-Harabasz metrikleriyle kıyaslar; kümeleri iş profillerine ayırır.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


def build_trace_matrix(events: pd.DataFrame, cases: pd.DataFrame) -> np.ndarray:
    """Her vaka için standartlaştırılmış aktivite + performans öznitelik matrisi."""
    act_freq = pd.crosstab(events["case_id"], events["activity"]).reindex(cases["case_id"], fill_value=0)
    # Aktivite oranları (vaka uzunluğuna normalize)
    act_norm = act_freq.div(act_freq.sum(axis=1).clip(lower=1), axis=0)

    perf = pd.DataFrame({
        "log_duration": np.log1p(cases["duration_hours"].clip(lower=0).to_numpy()),
        "log_events": np.log1p(cases["n_events"].to_numpy()),
        "log_rework": np.log1p(cases["rework_count"].clip(lower=0).to_numpy()),
        "log_amount": np.log1p(cases["amount_req"].fillna(cases["amount_req"].median()).clip(lower=0).to_numpy()),
    }, index=cases["case_id"])

    X = pd.concat([act_norm, perf], axis=1)
    X_scaled = StandardScaler().fit_transform(X)
    # PCA ile gürültüyü azalt (%85 varyans veya en fazla 10 bileşen)
    n_comp = min(10, X_scaled.shape[1])
    return PCA(n_components=n_comp, random_state=42).fit_transform(X_scaled)


def benchmark_trace_clustering(events: pd.DataFrame, cases: pd.DataFrame,
                               k_range=(3, 4, 5, 6), seed: int = 42) -> tuple[pd.DataFrame, np.ndarray, int]:
    """K-Means ve GMM karşılaştırması; en iyi Silhouette'li K-Means etiketlerini döndürür."""
    X = build_trace_matrix(events, cases)
    # Silhouette hesabı büyük veri setinde hızlı olsun diye 4000 örneklem kullanılır
    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(len(X), size=min(4000, len(X)), replace=False)

    rows = []
    best_sil = -1.0
    best_labels = None
    best_k = 4

    for k in k_range:
        km = KMeans(n_clusters=k, n_init=15, random_state=seed).fit(X)
        sil = float(silhouette_score(X[sample_idx], km.labels_[sample_idx]))
        db = float(davies_bouldin_score(X, km.labels_))
        ch = float(calinski_harabasz_score(X, km.labels_))
        rows.append(dict(algorithm=f"K-Means (k={k})", k=k, silhouette=round(sil, 3),
                         davies_bouldin=round(db, 3), calinski_harabasz=round(ch, 1)))
        if sil > best_sil:
            best_sil = sil
            best_labels = km.labels_
            best_k = k

        gmm = GaussianMixture(n_components=k, covariance_type="diag", random_state=seed).fit(X)
        g_lbl = gmm.predict(X)
        g_sil = float(silhouette_score(X[sample_idx], g_lbl[sample_idx]))
        g_db = float(davies_bouldin_score(X, g_lbl))
        g_ch = float(calinski_harabasz_score(X, g_lbl))
        rows.append(dict(algorithm=f"GMM (k={k})", k=k, silhouette=round(g_sil, 3),
                         davies_bouldin=round(g_db, 3), calinski_harabasz=round(g_ch, 1)))

    bench = pd.DataFrame(rows).sort_values("silhouette", ascending=False).reset_index(drop=True)
    return bench, best_labels, best_k


def profile_clusters(cases: pd.DataFrame, labels: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kümelere anlaşılır iş profilleri atar."""
    c = cases.copy()
    c["cluster"] = labels
    prof = (
        c.groupby("cluster", as_index=False)
        .agg(
            n_cases=("case_id", "size"),
            median_days=("duration_days", "median"),
            mean_events=("n_events", "mean"),
            rework_pct=("has_rework", lambda s: 100.0 * s.mean()),
            approval_pct=("is_approved", lambda s: 100.0 * s.mean()),
            decline_pct=("is_declined", lambda s: 100.0 * s.mean()),
            cancel_pct=("is_cancelled", lambda s: 100.0 * s.mean()),
            median_amount=("amount_req", "median"),
        )
        .sort_values("n_cases", ascending=False)
        .reset_index(drop=True)
    )
    prof["share_pct"] = (100.0 * prof["n_cases"] / len(c)).round(1)

    # Otomatik okunabilir profil isimlendirmesi
    names = []
    for _, r in prof.iterrows():
        if r["decline_pct"] >= 60 and r["median_days"] < 1.0:
            names.append("Hızlı Otomatik Ret")
        elif r["approval_pct"] >= 50:
            names.append("Yüksek Onaylı Süreç")
        elif r["median_days"] >= 10.0 and r["rework_pct"] >= 70:
            names.append("Uzun Döngülü / Takip Süreci")
        elif r["cancel_pct"] >= 40:
            names.append("İptal Eğilimli Başvurular")
        else:
            names.append(f"Karma Süreç (Küme {int(r['cluster'])})")
    # Tekrarlanan isimleri benzersizleştir
    seen: dict[str, int] = {}
    uniq = []
    for nm in names:
        seen[nm] = seen.get(nm, 0) + 1
        uniq.append(nm if seen[nm] == 1 else f"{nm} #{seen[nm]}")
    prof["profile_name"] = uniq
    c["cluster_name"] = c["cluster"].map(dict(zip(prof["cluster"], prof["profile_name"])))
    return c, prof
