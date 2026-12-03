"""Chargement du jeu « Default of Credit Card Clients » (UCI, Taïwan 2005, licence CC BY 4.0).

30 000 clients de carte de crédit, 22 % de défauts de paiement le mois suivant.
"""
import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
FICHIER = ROOT / "data" / "default of credit card clients.xls"
CIBLE = "defaut"
PROTEGEES = ["sexe", "age", "situation_familiale"]  # utilisées pour l'audit d'équité, jamais par le modèle


def telecharger() -> None:
    if FICHIER.exists():
        return
    FICHIER.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(requests.get(URL, timeout=120).content)) as z:
        z.extractall(FICHIER.parent)


def charger() -> pd.DataFrame:
    telecharger()
    df = pd.read_excel(FICHIER, header=1).drop(columns="ID")
    df = df.rename(columns={"LIMIT_BAL": "plafond", "SEX": "sexe", "EDUCATION": "education", "MARRIAGE": "situation_familiale",
                            "AGE": "age", "PAY_0": "retard_m1", "default payment next month": CIBLE})
    df = df.rename(columns={f"PAY_{i}": f"retard_m{i}" for i in range(2, 7)})
    df = df.rename(columns={f"BILL_AMT{i}": f"facture_m{i}" for i in range(1, 7)})
    df = df.rename(columns={f"PAY_AMT{i}": f"paiement_m{i}" for i in range(1, 7)})
    df["sexe"] = df["sexe"].map({1: "homme", 2: "femme"})
    df["education"] = df["education"].where(df["education"].isin([1, 2, 3]), 4)  # 0, 5, 6 : catégories non documentées
    return df
