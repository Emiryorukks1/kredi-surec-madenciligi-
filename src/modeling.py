"""Tahminsel Süreç İzleme (Predictive Process Monitoring).

Problem (Veri Sızıntısız Erken Tahmin):
Bir kredi başvurusunun yalnızca **ilk `k` olayına (varsayılan k=5)** bakarak
— yani karar (A_APPROVED / A_DECLINED / A_CANCELLED) henüz verilmeden —
başvurunun:
  1. **Kredi Onayı (`is_approved`)** alıp almayacağını,
  2. **SLA Gecikmesi (`sla_breach`, >14 gün)** yaşayıp yaşamayacağını
önceden tahmin etmek.

Doğrulama:
- Kronolojik `TimeSeriesSplit` (5 kat) + son %20 gelecek zaman test seti
- 5 model: Dummy (taban), Logistic Regression, Random Forest, Extra Trees, HistGradientBoosting
- Metrikler: ROC-AUC, PR-AUC, F1, Brier Skoru + Test Permütasyon Önemi
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C

# Karar aktiviteleri özniteliklerden kesinlikle dışlanır (veri sızıntısı önleme!)
LEAKY_ACTIVITIES = {
    "A_APPROVED", "A_DECLINED", "A_CANCELLED", "A_REGISTERED", "A_ACTIVATED",
    "O_ACCEPTED", "O_DECLINED", "O_CANCELLED",
}

PREFIX_ACTIVITIES = [
    "A_PREACCEPTED",
    "A_ACCEPTED",
    "A_FINALIZED",
    "O_SELECTED",
    "O_CREATED",
    "O_SENT",
    "W_Afhandelen leads",
    "W_Completeren aanvraag",
    "W_Nabellen offertes",
    "W_Beoordelen fraude",
]

FEATURE_COLS = [
    "amount_req",
    "log_amount",
    "submit_hour",
    "submit_dayofweek",
    "prefix_events",
    "prefix_elapsed_hours",
    "prefix_unique_acts",
    "prefix_rework",
    "n_resources_prefix",
] + [f"cnt_{a}" for a in PREFIX_ACTIVITIES]


def build_prefix_dataset(events: pd.DataFrame, cases: pd.DataFrame,
                         prefix_len: int = C.PREFIX_LEN) -> pd.DataFrame:
    """Her vaka için yalnızca karar öncesi ilk `prefix_len` olaydan öznitelik üretir."""
    ev = events.sort_values(["case_id", "timestamp"]).copy()
    # İlk karar olayının sırasını bul; karar olayından önceki olayları tut (sıfır sızıntı!)
    ev["is_decision"] = ev["activity"].isin(LEAKY_ACTIVITIES)
    ev["seen_decision"] = ev.groupby("case_id")["is_decision"].cumsum()
    pre = ev[ev["seen_decision"] == 0].copy()
    pre["ev_rank"] = pre.groupby("case_id").cumcount()
    pref = pre[pre["ev_rank"] < prefix_len].copy()

    g = pref.groupby("case_id", sort=False)
    feat = pd.DataFrame({
        "prefix_events": g.size(),
        "prefix_unique_acts": g["activity"].nunique(),
        "prefix_start": g["timestamp"].first(),
        "prefix_end": g["timestamp"].last(),
        "n_resources_prefix": g["resource"].nunique() if "resource" in pref.columns else 1,
    })
    feat["prefix_elapsed_hours"] = (feat["prefix_end"] - feat["prefix_start"]).dt.total_seconds() / 3600.0
    feat["prefix_rework"] = feat["prefix_events"] - feat["prefix_unique_acts"]

    # Seçili erken aktivitelerin ilk k adımdaki sayısı
    act_ct = pd.crosstab(pref["case_id"], pref["activity"]).reindex(feat.index, fill_value=0)
    for a in PREFIX_ACTIVITIES:
        feat[f"cnt_{a}"] = act_ct[a] if a in act_ct.columns else 0

    ds = cases[["case_id", "start_time", "amount_req", "is_approved", "sla_breach"]].merge(
        feat.drop(columns=["prefix_start", "prefix_end"]),
        left_on="case_id", right_index=True, how="inner",
    )
    ds["log_amount"] = np.log1p(ds["amount_req"].fillna(ds["amount_req"].median()).clip(lower=0))
    ds["submit_hour"] = ds["start_time"].dt.hour
    ds["submit_dayofweek"] = ds["start_time"].dt.dayofweek
    return ds.sort_values("start_time").reset_index(drop=True)


def _make_models(seed: int = 42) -> dict:
    return {
        "Taban (Dummy)": DummyClassifier(strategy="prior"),
        "Logistic Regression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=seed),
        ),
        "Random Forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=250, max_depth=8, min_samples_leaf=10,
                class_weight="balanced_subsample", random_state=seed, n_jobs=-1,
            ),
        ),
        "Extra Trees": make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(
                n_estimators=250, max_depth=10, min_samples_leaf=8,
                class_weight="balanced", random_state=seed, n_jobs=-1,
            ),
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150, max_depth=5, learning_rate=0.05,
            min_samples_leaf=20, l2_regularization=1.0,
            class_weight="balanced", random_state=seed,
        ),
    }


def train_and_evaluate(ds: pd.DataFrame, target_col: str = "is_approved", seed: int = 42) -> dict:
    """Kronolojik TimeSeriesSplit (5 kat) + son %20 gelecek test seti."""
    ds = ds.sort_values("start_time").reset_index(drop=True)
    split = int(len(ds) * 0.8)
    train_df, test_df = ds.iloc[:split], ds.iloc[split:]

    X_tr, y_tr = train_df[FEATURE_COLS], train_df[target_col].to_numpy().astype(int)
    X_te, y_te = test_df[FEATURE_COLS], test_df[target_col].to_numpy().astype(int)

    tscv = TimeSeriesSplit(n_splits=5)
    models = _make_models(seed)
    results, curves, fitted = [], {}, {}

    for name, model in models.items():
        cv_roc, cv_pr = [], []
        for tr_i, va_i in tscv.split(X_tr):
            if len(np.unique(y_tr[va_i])) < 2:
                continue
            model.fit(X_tr.iloc[tr_i], y_tr[tr_i])
            p_va = model.predict_proba(X_tr.iloc[va_i])[:, 1]
            cv_roc.append(roc_auc_score(y_tr[va_i], p_va))
            cv_pr.append(average_precision_score(y_tr[va_i], p_va))

        model.fit(X_tr, y_tr)
        p_te = model.predict_proba(X_te)[:, 1]
        y_pred = (p_te >= 0.5).astype(int)
        roc = float(roc_auc_score(y_te, p_te))
        pr = float(average_precision_score(y_te, p_te))
        f1 = float(f1_score(y_te, y_pred, zero_division=0))
        brier = float(brier_score_loss(y_te, p_te))

        results.append(dict(
            model=name,
            cv_roc_auc=round(float(np.mean(cv_roc)), 3),
            cv_pr_auc=round(float(np.mean(cv_pr)), 3),
            test_roc_auc=round(roc, 3),
            test_pr_auc=round(pr, 3),
            test_f1=round(f1, 3),
            test_brier=round(brier, 3),
        ))
        fpr, tpr, _ = roc_curve(y_te, p_te)
        prec, rec, _ = precision_recall_curve(y_te, p_te)
        curves[name] = dict(
            fpr=fpr.tolist(), tpr=tpr.tolist(),
            precision=prec.tolist(), recall=rec.tolist(),
            roc_auc=roc, pr_auc=pr,
        )
        fitted[name] = model

    res_df = pd.DataFrame(results).sort_values("test_roc_auc", ascending=False).reset_index(drop=True)
    best_name = res_df.loc[res_df["model"] != "Taban (Dummy)", "model"].iloc[0]
    best_model = fitted[best_name]

    perm = permutation_importance(
        best_model, X_te, y_te, scoring="roc_auc", n_repeats=15, random_state=seed, n_jobs=-1,
    )
    imp_df = pd.DataFrame(dict(
        feature=FEATURE_COLS,
        importance_mean=perm.importances_mean,
        importance_std=perm.importances_std,
    )).sort_values("importance_mean", ascending=False).reset_index(drop=True)

    return dict(
        target=target_col,
        n_total=int(len(ds)), n_train=int(len(train_df)), n_test=int(len(test_df)),
        positive_rate=round(float(ds[target_col].mean()), 3),
        test_period=f"{test_df['start_time'].min():%Y-%m-%d} – {test_df['start_time'].max():%Y-%m-%d}",
        best_model=best_name,
        best_model_obj=best_model,
        feature_medians=X_tr.median().to_dict(),
        results=res_df,
        importance=imp_df,
        curves=curves,
    )


def save_model_bundle(ml_out: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    best_row = ml_out["results"].loc[ml_out["results"]["model"] == ml_out["best_model"]].iloc[0]
    bundle = dict(
        model=ml_out["best_model_obj"],
        model_name=ml_out["best_model"],
        features=list(FEATURE_COLS),
        medians=ml_out["feature_medians"],
        positive_rate=ml_out["positive_rate"],
        test_roc_auc=float(best_row["test_roc_auc"]),
        test_pr_auc=float(best_row["test_pr_auc"]),
    )
    joblib.dump(bundle, path)
    return path


def load_model_bundle(path: Path) -> dict:
    return joblib.load(path)


def predict_approval(bundle: dict, inputs: dict) -> dict:
    """Tek bir kredi başvuru senaryosu için erken onay olasılığı ve özellik katkıları."""
    feats = bundle["features"]
    medians = bundle["medians"]
    model = bundle["model"]

    row = {f: float(inputs.get(f, medians[f])) for f in feats}
    X = pd.DataFrame([row], columns=feats)
    prob = float(model.predict_proba(X)[0, 1])

    contribs = []
    for f in feats:
        X_alt = X.copy()
        X_alt[f] = medians[f]
        p_alt = float(model.predict_proba(X_alt)[0, 1])
        contribs.append(dict(feature=f, value=row[f], median=medians[f], delta_prob=prob - p_alt))
    cdf = pd.DataFrame(contribs).sort_values("delta_prob", key=np.abs, ascending=False).reset_index(drop=True)
    tier = "Yüksek Onay" if prob >= 0.60 else ("Orta" if prob >= 0.30 else "Düşük Onay")
    return dict(probability=prob, tier=tier, contributions=cdf)
