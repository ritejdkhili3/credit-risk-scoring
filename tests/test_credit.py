import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features import construire
from src.scoring import motifs, profit, score_points

ROOT = Path(__file__).resolve().parent.parent


def client(retard=-1, utilisation=0.2, paiement=1.0):
    d = {"plafond": [100_000], "education": [2]}
    for i in range(1, 7):
        d[f"retard_m{i}"] = [retard]
        d[f"facture_m{i}"] = [100_000 * utilisation]
        d[f"paiement_m{i}"] = [100_000 * utilisation * paiement]
    return pd.DataFrame(d)


def test_variables_metier():
    X = construire(client(retard=2, utilisation=0.9, paiement=0.0))
    assert X.loc[0, "nb_mois_en_retard"] == 6 and X.loc[0, "retard_max_6m"] == 2
    assert X.loc[0, "utilisation_m1"] == pytest.approx(0.9)
    assert X.loc[0, "taux_remboursement_m1"] == 0 and X.loc[0, "nb_mois_sans_paiement"] == 6


def test_score_monotone():
    scores = [score_points(r) for r in (0.01, 0.05, 0.2, 0.5, 0.9)]
    assert scores == sorted(scores, reverse=True)
    assert score_points(1 / 51) == 600  # 50 bons pour 1 mauvais = 600 points


def test_profit():
    df = pd.DataFrame({"facture_m1": [1000.0, 1000.0], "plafond": [0.0, 0.0]})
    y = np.array([0, 1])
    assert profit(df, y, np.array([0.1, 0.1]), 0.5) == pytest.approx(150 - 500)  # tout accepté
    assert profit(df, y, np.array([0.1, 0.9]), 0.5) == pytest.approx(150)  # le mauvais client est refusé


def test_motifs_uniquement_hausses_de_risque():
    contrib = pd.Series({"retard_dernier_mois": 0.8, "plafond": -0.3, "utilisation_m1": 0.2})
    assert motifs(contrib) == ["retard de paiement le mois dernier", "plafond presque entièrement utilisé"]


@pytest.mark.skipif(not (ROOT / "models" / "modele_credit.joblib").exists(), reason="modèle non entraîné")
def test_api_bon_et_mauvais_client():
    from fastapi.testclient import TestClient
    from app.api import app
    c = TestClient(app)
    bon = c.post("/score", json={"plafond": 200000, "retards": [-1] * 6, "factures": [20000] * 6,
                                 "paiements": [20000] * 6}).json()
    mauvais = c.post("/score", json={"plafond": 20000, "retards": [3, 2, 2, 2, 1, 1], "factures": [19500] * 6,
                                     "paiements": [0] * 6}).json()
    assert bon["decision"] == "accordé" and mauvais["decision"] == "refusé"
    assert bon["score"] > mauvais["score"] and len(mauvais["motifs"]) >= 1
    print(json.dumps(mauvais, ensure_ascii=False))


def test_rapport_coherent():
    m = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
    t = m["test"]
    assert t["LightGBM calibré"]["AUC"] > t["régression logistique"]["AUC"]
    assert m["profit_test"]["modèle (seuil optimisé)"] > m["profit_test"]["tout accepter"]
