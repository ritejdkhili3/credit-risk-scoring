"""Variables métier construites à partir de 6 mois d'historique de facturation et de paiement."""
import numpy as np
import pandas as pd

M = range(1, 7)


def construire(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["plafond"] = df["plafond"]
    X["education"] = df["education"]
    retards = df[[f"retard_m{i}" for i in M]]
    X["retard_dernier_mois"] = df["retard_m1"]
    X["retard_max_6m"] = retards.max(axis=1)
    X["nb_mois_en_retard"] = (retards > 0).sum(axis=1)
    X["retard_moyen_3m"] = retards.iloc[:, :3].mean(axis=1)
    X["aggravation_retard"] = df["retard_m1"] - df["retard_m3"]
    factures = df[[f"facture_m{i}" for i in M]]
    paiements = df[[f"paiement_m{i}" for i in M]]
    X["utilisation_m1"] = df["facture_m1"] / df["plafond"]
    X["utilisation_moy_6m"] = (factures.mean(axis=1) / df["plafond"]).clip(-1, 5)
    X["utilisation_max_6m"] = (factures.max(axis=1) / df["plafond"]).clip(-1, 5)
    # Part de la facture du mois précédent effectivement payée (paiement du mois m vs facture du mois m+1).
    taux = [df[f"paiement_m{i}"] / df[f"facture_m{i + 1}"].where(df[f"facture_m{i + 1}"] > 0) for i in range(1, 6)]
    taux = pd.concat(taux, axis=1).clip(0, 2)
    X["taux_remboursement_m1"] = taux.iloc[:, 0]
    X["taux_remboursement_moy"] = taux.mean(axis=1)
    X["nb_mois_sans_paiement"] = (paiements == 0).sum(axis=1)
    X["tendance_facture"] = (df["facture_m1"] - df["facture_m6"]) / df["plafond"]
    X["paiement_moyen_log"] = np.log1p(paiements.mean(axis=1))
    return X
