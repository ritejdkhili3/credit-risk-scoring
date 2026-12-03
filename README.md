# 💳 Scoring de risque de crédit : précis, calibré, rentable et équitable

Prédire si un client de carte de crédit fera défaut le mois suivant, puis transformer cette prédiction en **décision d'octroi** : accorder ou refuser, avec un **score en points** et des **motifs de refus en langage clair**.

Le projet couvre ce qu'une banque attend d'un modèle de crédit : performance, calibration des probabilités, seuil fixé par le profit (pas à 0,5), audit d'équité et explication de chaque refus.

**Stack :** Python · scikit-learn · LightGBM · SHAP · Fairlearn · FastAPI · pytest · GitHub Actions

## Données

[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (UCI, licence CC BY 4.0) : 30 000 clients d'une banque taïwanaise, 6 mois d'historique de factures, de paiements et de retards, avec **22 % de défauts**.

15 variables métier construites à partir de l'historique :
- retards : maximum, nombre de mois en retard, aggravation ;
- utilisation du plafond ;
- part de la facture effectivement remboursée ;
- mois sans paiement ;
- tendance de la facture.

**Le sexe, l'âge et la situation familiale sont exclus du modèle.** Ils servent uniquement à l'audit d'équité.

## Résultats (échantillon de test : 4 500 clients jamais vus)

| Modèle | AUC | Gini | KS | Brier |
|---|---|---|---|---|
| Régression logistique (grille de score classique) | 0,743 | 0,487 | 0,392 | 0,145 |
| LightGBM | **0,782** | **0,564** | **0,429** | **0,135** |
| LightGBM + calibration isotonique | 0,781 | 0,561 | 0,426 | 0,135 |

Le modèle LightGBM sortait déjà bien calibré : l'étape isotonique, gardée dans la chaîne pour garantir que « 20 % de risque » veut dire 20 % de défauts observés, ne change presque rien ici.

### De la probabilité à la décision

Le seuil d'acceptation est celui qui **maximise le profit attendu** sur l'échantillon de validation. Les hypothèses sont modifiables dans `src/scoring.py` : marge de 15 % de l'encours pour un bon client, perte de 50 % pour un défaut.

| Stratégie | Profit sur le test |
|---|---|
| Tout accepter | 4,7 M |
| Modèle, seuil standard 0,5 | 17,7 M |
| **Modèle, seuil optimisé (risque max 34 %)** | **21,5 M** |

Avec le seuil optimisé, **76 % des demandes sont acceptées**, avec 12,5 % de défauts parmi les clients acceptés, contre 22 % sans modèle. Les montants sont en dollars taïwanais, l'unité du jeu de données.

### Audit d'équité (Fairlearn)

| Groupe | Taux d'acceptation | Bons clients acceptés |
|---|---|---|
| Femmes / hommes | 77,4 % / 73,6 % | 86,5 % / 83,3 % |
| < 30 ans / 30-45 / > 45 ans | 72,7 % / 78,0 % / 75,1 % | 83,0 % / 86,5 % / 85,7 % |

Le rapport entre le taux d'acceptation le plus bas et le plus haut est de **0,95 pour le sexe** et **0,93 pour l'âge**, au-dessus du seuil usuel de 0,8 (règle des « 4/5 »).

### Explication des refus

Chaque refus est accompagné des 3 facteurs qui ont le plus augmenté le risque du client (valeurs SHAP), traduits en phrases :

```json
POST /score  →  {"probabilite_defaut": 0.686, "score": 465, "decision": "refusé",
                 "motifs": ["retards récents", "retard important au cours des 6 derniers mois",
                            "retard de paiement le mois dernier"]}
```

Score en points, sur l'échelle classique : 600 points pour 50 bons clients contre 1 mauvais, et +20 points chaque fois que ce rapport double. Par exemple, un risque de 2 % donne 599 points et un risque de 50 % donne 487 points.

## Utilisation

```bash
pip install -r requirements.txt
python -m src.train            # télécharge les données, entraîne, calibre, audite → reports/metrics.json
uvicorn app.api:app --reload   # API de scoring sur http://localhost:8000/docs
pytest -q                      # variables, score, profit, motifs, API
```

## Structure

```
src/data.py       # téléchargement et renommage des colonnes
src/features.py   # 15 variables métier
src/scoring.py    # hypothèses de profit, score en points, motifs de refus
src/train.py      # entraînement, calibration, seuil, équité, SHAP
app/api.py        # API FastAPI
```

## Limites

- Les données datent de 2005 et viennent d'un seul pays : le modèle illustre la méthode, il ne s'applique pas tel quel.
- Les hypothèses de profit sont simplifiées. Une vraie banque utiliserait ses propres marges et taux de perte, ainsi qu'un suivi de la dérive du modèle dans le temps.
