# Prédiction explicable du risque cardiaque - mini-projet MLOps

**Réalisé par : Ilyas Fardaoui et Anas Amchaar.**

Projet du module MLOps et Cloud computing (ENSAM Rabat). Il entraîne un modèle XGBoost sur le jeu **UCI Heart Disease / Cleveland** et accompagne chaque prédiction de ses trois principaux facteurs SHAP. C'est un **prototype pédagogique**, sans validation pour un usage clinique.

## Démarrer en 3 commandes

Installer [uv](https://docs.astral.sh/uv/), puis lancer ces commandes depuis la racine du projet (PowerShell ou terminal Linux) :

```bash
uv sync --extra dev --python 3.11
uv run python train.py
uv run uvicorn app:app --reload
```

Ouvrir ensuite **http://127.0.0.1:8000/docs** pour tester `POST /predict`. La première commande installe les dépendances, la deuxième entraîne le modèle et enregistre les artefacts MLflow, la troisième démarre l'API.

## Livrables du sujet

| Demandé | Réalisé |
| --- | --- |
| Dépôt structuré | `src/`, `tests/`, `monitoring/`, `.github/workflows/` |
| `train.py` | XGBoost, métriques de test, modèle et explainer TreeSHAP enregistrés dans MLflow, résumé et graphique SHAP globaux |
| `app.py` | FastAPI : `/predict` renvoie probabilité, classe et trois facteurs SHAP locaux ; `/health` vérifie les artefacts |
| `tests/test_shap_consistency.py` | Recharge l'explainer MLflow et compare ses SHAP et son classement à ceux sauvegardés à l'entraînement |
| `.github/workflows/ci.yml` | Exécute le contrôle SHAP, les tests API, monitoring et simulation sur push et pull request |
| `monitoring/drift_report.py` | PSI et KS sur chaque distribution SHAP, top 3 global, métriques si étiquettes disponibles, rapport HTML Evidently |
| Rapport | `docs/rapport.md` explique méthode, limites, confidentialité, réglementation et traçabilité |

Le jeu fourni contient 303 lignes et 13 variables. La cible est `num > 0`. La séparation entraînement/test est stratifiée (75/25, graine 42). Le manifeste `artifacts/latest_run.json` associe le modèle et l'explainer d'un même run MLflow ; l'API et le monitoring chargent ce couple. Les artefacts et la base SQLite MLflow sont créés localement et exclus de Git.

## Exemple de prédiction

Dans `/docs`, utiliser par exemple :

```json
{"age":63,"sex":1,"cp":1,"trestbps":145,"chol":233,"fbs":1,"restecg":2,"thalach":150,"exang":0,"oldpeak":2.3,"slope":3,"ca":0,"thal":6}
```

La réponse contient `risk_probability`, `risk_class`, `top_factors` et `model_run_id`. Les valeurs SHAP sont en **log-odds** : une valeur positive augmente le score brut de la classe 1, une valeur négative le diminue. Elles ne sont ni des pourcentages ni des preuves de causalité. Le code vérifie que la somme des 13 SHAP, ajoutée à la valeur de base et convertie en probabilité, correspond à la prédiction du modèle.

## Vérifier et surveiller

```bash
uv run pytest -q
uv run python monitoring/drift_report.py --current artifacts/holdout_samples.csv --label-column target
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Le monitoring écrit `reports/drift_report.json` et `reports/evidently_shap_drift.html`. Pour une nouvelle fenêtre, fournir avec `--current` un CSV d'au moins 20 lignes contenant exactement les 13 colonnes de l'exemple (sans `target`, sauf si `--label-column target` est utilisé). `--fail-on-drift` renvoie le code 2 lorsqu'un PSI atteint 0,2. Les seuils PSI/KS sont illustratifs et demandent une calibration sur des données réelles.

## Simulation de dérive progressive

```bash
uv run python monitoring/shift_experiment.py
```

Cet ajout augmente `oldpeak` de 0,2 à chaque étape sur les mêmes 76 exemples de test, pendant 20 étapes. Il compare la première alerte SHAP (PSI ≥ 0,2), le premier changement de classe et le passage à au moins 10 % de classes modifiées. La référence est ici le test inchangé, pour isoler l'effet du décalage. Le modèle reste fixe.

Les fichiers `reports/shift_experiment.json` et `reports/shift_windows.csv` contiennent les paramètres, le run MLflow et les résultats. Une avance positive signifie que l'alerte précède l'événement ; une valeur négative indique un retard, et `null` un événement non observé. Les seuils sont réglables avec `--psi-threshold` et `--flip-threshold`. Ce scénario synthétique ne prouve pas une anticipation clinique ; les résultats et leur interprétation figurent dans [le rapport](docs/rapport.md#51-simulation-progressive).

## Données, sécurité et limites

Source : Janosi, A., Steinbrunn, W., Pfisterer, M. et Detrano, R. (1989), *Heart Disease*, [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/45/heart+disease), DOI [10.24432/C52P4X](https://doi.org/10.24432/C52P4X), licence CC BY 4.0. Le fichier original est conservé dans `data/` avec son empreinte SHA-256 et son attribution. Ce petit jeu historique ne représente pas une validation clinique ou prospective. Il ne permet pas de prouver que la dérive SHAP avertit **avant** une dégradation clinique ; le pipeline rend seulement cette hypothèse mesurable.

Pour de vraies données de patients, il faudrait notamment un cadre légal applicable, des accès contrôlés, le chiffrement, une politique de conservation, un audit des accès et une validation externe par des professionnels. Les artefacts SHAP peuvent révéler des informations sensibles. L'explainer MLflow utilise une sérialisation de type pickle : charger uniquement des artefacts de confiance. Les considérations détaillées et les liens vers les textes officiels figurent dans [le rapport](docs/rapport.md).
