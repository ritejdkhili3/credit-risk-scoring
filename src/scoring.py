"""Règles métier : profit attendu, score en points et motifs de refus.

Hypothèses de profit (à remplacer par les vrais chiffres de la banque) :
- client accepté qui rembourse : marge de 15 % de son encours (intérêts et commissions) sur l'année ;
- client accepté qui fait défaut : perte de 50 % de son encours (taux de perte en cas de défaut) ;
- client refusé : ni gain ni perte.
L'encours retenu est la dernière facture, plus 20 % du plafond pour les tirages futurs.
"""
import math

import numpy as np
import pandas as pd

MARGE, PERTE_SI_DEFAUT, TIRAGE_FUTUR = 0.15, 0.50, 0.20
HYPOTHESES = {"marge_annuelle_bon_client": MARGE, "perte_si_defaut": PERTE_SI_DEFAUT,
              "tirage_futur_du_plafond": TIRAGE_FUTUR}

# Libellés des motifs de refus : une banque doit pouvoir expliquer un refus en langage clair.
MOTIFS = {
    "retard_dernier_mois": "retard de paiement le mois dernier",
    "retard_max_6m": "retard important au cours des 6 derniers mois",
    "nb_mois_en_retard": "retards répétés sur les 6 derniers mois",
    "retard_moyen_3m": "retards récents",
    "aggravation_retard": "retards en augmentation",
    "utilisation_m1": "plafond presque entièrement utilisé",
    "utilisation_moy_6m": "utilisation élevée du plafond",
    "utilisation_max_6m": "pic d'utilisation du plafond",
    "taux_remboursement_m1": "faible part de la facture remboursée",
    "taux_remboursement_moy": "remboursements partiels",
    "nb_mois_sans_paiement": "mois sans aucun paiement",
    "plafond": "plafond de crédit faible",
    "tendance_facture": "facture en forte hausse",
    "paiement_moyen_log": "paiements de faible montant",
    "education": "niveau d'études",
}


def encours(df: pd.DataFrame) -> np.ndarray:
    return (df["facture_m1"].clip(lower=0) + TIRAGE_FUTUR * df["plafond"]).values


def profit(df: pd.DataFrame, y: np.ndarray, p: np.ndarray, seuil: float) -> float:
    accepte = p < seuil
    e = encours(df)
    return float(np.sum(np.where(accepte & (y == 0), MARGE * e, 0) - np.where(accepte & (y == 1), PERTE_SI_DEFAUT * e, 0)))


def score_points(risque: float) -> int:
    """Échelle classique : 600 points pour 50 bons clients contre 1 mauvais, +20 points quand ce rapport double."""
    risque = min(max(risque, 1e-4), 1 - 1e-4)
    facteur = 20 / math.log(2)
    return int(round(600 - facteur * math.log(50) + facteur * math.log((1 - risque) / risque)))


def motifs(contributions: pd.Series, n: int = 3) -> list[str]:
    """Les n variables qui ont le plus AUGMENTÉ le risque pour ce client (valeurs SHAP positives)."""
    hausses = contributions[contributions > 0].sort_values(ascending=False).head(n)
    return [MOTIFS.get(v, v) for v in hausses.index]
