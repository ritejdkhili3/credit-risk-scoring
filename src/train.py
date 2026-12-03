"""Entraîne, calibre et audite le modèle de risque de crédit, puis choisit le seuil d'acceptation.

Découpage : 70 % entraînement, 15 % validation (arrêt anticipé, calibration, choix du seuil), 15 % test (rapport).
Usage : python -m src.train
"""
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from fairlearn.metrics import MetricFrame, selection_rate, true_positive_rate
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import CIBLE, charger
from src.features import construire
from src.scoring import HYPOTHESES, profit, score_points

ROOT = Path(__file__).resolve().parent.parent
REPORTS, MODELS = ROOT / "reports", ROOT / "models"


def ks(y, p) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def metriques(y, p) -> dict:
    auc = roc_auc_score(y, p)
    return {"AUC": round(auc, 4), "Gini": round(2 * auc - 1, 4), "KS": round(ks(y, p), 4),
            "Brier": round(brier_score_loss(y, p), 4), "LogLoss": round(log_loss(y, p), 4)}


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    df = charger()
    X, y = construire(df), df[CIBLE]
    idx_tr, idx_tmp = train_test_split(df.index, test_size=0.30, stratify=y, random_state=42)
    idx_va, idx_te = train_test_split(idx_tmp, test_size=0.50, stratify=y[idx_tmp], random_state=42)

    # 1. Référence : régression logistique (la « grille de score » historique des banques).
    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
    lr.fit(X.loc[idx_tr], y[idx_tr])
    p_lr = lr.predict_proba(X.loc[idx_te])[:, 1]

    # 2. LightGBM avec arrêt anticipé sur la validation.
    gbm = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.02, num_leaves=15, min_child_samples=80,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0,
                             random_state=42, verbose=-1)
    gbm.fit(X.loc[idx_tr], y[idx_tr], eval_set=[(X.loc[idx_va], y[idx_va])], eval_metric="auc",
            callbacks=[lgb.early_stopping(100, verbose=False)])
    brut_va, brut_te = gbm.predict_proba(X.loc[idx_va])[:, 1], gbm.predict_proba(X.loc[idx_te])[:, 1]

    # 3. Calibration isotonique : « 20 % de risque » doit vouloir dire 20 % de défauts observés.
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(brut_va, y[idx_va])
    p_va, p_te = iso.predict(brut_va), iso.predict(brut_te)

    # 4. Seuil d'acceptation : celui qui maximise le profit attendu sur la validation (pas 0,5 par défaut).
    seuils = np.round(np.arange(0.05, 0.80, 0.01), 2)
    profits_va = [profit(df.loc[idx_va], y[idx_va].values, p_va, s) for s in seuils]
    seuil = float(seuils[int(np.argmax(profits_va))])

    te = df.loc[idx_te]
    decision = p_te < seuil  # True = crédit accordé
    profit_test = {"modèle (seuil optimisé)": profit(te, y[idx_te].values, p_te, seuil),
                   "modèle (seuil 0,5)": profit(te, y[idx_te].values, p_te, 0.5),
                   "tout accepter": profit(te, y[idx_te].values, np.zeros(len(te)), 0.5)}

    # 5. Audit d'équité : les variables protégées ne sont pas dans le modèle, mais on vérifie l'effet des décisions.
    groupes = {"sexe": te["sexe"], "tranche_age": pd.cut(te["age"], [0, 29, 45, 120], labels=["<30", "30-45", ">45"])}
    equite = {}
    for nom, g in groupes.items():
        mf = MetricFrame(metrics={"taux_acceptation": selection_rate, "taux_bons_clients_acceptes": true_positive_rate},
                         y_true=(1 - y[idx_te]).values, y_pred=decision.astype(int), sensitive_features=g.values)
        par = mf.by_group.round(3)
        equite[nom] = {"par_groupe": {str(k): v for k, v in par.to_dict(orient="index").items()},
                       "ratio_acceptation_min_max": round(float(par["taux_acceptation"].min() / par["taux_acceptation"].max()), 3)}

    # 6. Explicabilité globale (SHAP).
    sv = shap.TreeExplainer(gbm).shap_values(X.loc[idx_te])
    sv = sv[1] if isinstance(sv, list) else sv
    imp = pd.Series(np.abs(sv).mean(axis=0), index=X.columns).sort_values(ascending=False)

    rapport = {
        "donnees": {"clients": len(df), "taux_defaut": round(float(y.mean()), 4),
                    "entrainement": len(idx_tr), "validation": len(idx_va), "test": len(idx_te)},
        "test": {"régression logistique": metriques(y[idx_te], p_lr), "LightGBM brut": metriques(y[idx_te], brut_te),
                 "LightGBM calibré": metriques(y[idx_te], p_te)},
        "arbres": int(gbm.best_iteration_ or gbm.n_estimators),
        "seuil_risque_max": seuil,
        "taux_acceptation_test": round(float(decision.mean()), 3),
        "taux_defaut_parmi_acceptes": round(float(y[idx_te][decision].mean()), 4),
        "profit_test": {k: round(v) for k, v in profit_test.items()},
        "hypotheses_profit": HYPOTHESES,
        "equite": equite,
        "importance_shap": imp.round(4).head(10).to_dict(),
        "exemple_scores": {f"risque {r:.0%}": score_points(r) for r in (0.02, 0.10, 0.22, 0.50)},
    }
    (REPORTS / "metrics.json").write_text(json.dumps(rapport, ensure_ascii=False, indent=2), encoding="utf-8")
    joblib.dump({"modele": gbm, "calibrateur": iso, "seuil": seuil, "variables": list(X.columns)},
                MODELS / "modele_credit.joblib")
    print(json.dumps(rapport, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
