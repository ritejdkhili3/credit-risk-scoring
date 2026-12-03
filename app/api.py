"""API de scoring : uvicorn app.api:app --reload

POST /score  → probabilité de défaut, score en points, décision et motifs (en cas de refus).
Le modèle est produit par `python -m src.train`.
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
import shap
from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.features import construire  # noqa: E402
from src.scoring import motifs, score_points  # noqa: E402

art = joblib.load(ROOT / "models" / "modele_credit.joblib")
explainer = shap.TreeExplainer(art["modele"])
app = FastAPI(title="Scoring de risque de crédit")


class Client(BaseModel):
    plafond: float = Field(gt=0)
    education: int = 2
    retards: list[int] = Field(min_length=6, max_length=6, description="statut de paiement des 6 derniers mois, du plus récent au plus ancien (-1 = payé, 1 = 1 mois de retard...)")
    factures: list[float] = Field(min_length=6, max_length=6)
    paiements: list[float] = Field(min_length=6, max_length=6)


def vers_ligne(c: Client) -> pd.DataFrame:
    d = {"plafond": c.plafond, "education": c.education}
    for i in range(6):
        d[f"retard_m{i + 1}"], d[f"facture_m{i + 1}"], d[f"paiement_m{i + 1}"] = c.retards[i], c.factures[i], c.paiements[i]
    return pd.DataFrame([d])


def evaluer(c: Client) -> dict:
    X = construire(vers_ligne(c))[art["variables"]]
    brut = art["modele"].predict_proba(X)[:, 1]
    risque = float(art["calibrateur"].predict(brut)[0])
    accepte = risque < art["seuil"]
    res = {"probabilite_defaut": round(risque, 4), "score": score_points(risque),
           "decision": "accordé" if accepte else "refusé", "seuil": art["seuil"]}
    if not accepte:
        sv = explainer.shap_values(X)
        sv = sv[1] if isinstance(sv, list) else sv
        res["motifs"] = motifs(pd.Series(sv[0], index=X.columns))
    return res


@app.post("/score")
def score(c: Client) -> dict:
    return evaluer(c)
