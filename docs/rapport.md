# Rapport du mini-projet : pipeline MLOps explicable pour le risque cardiaque

**Réalisé par : Ilyas Fardaoui et Anas Amchaar.**

## 1. Objectif et périmètre

Le projet répond à la question de l'énoncé : la dérive de la distribution des explications peut-elle avertir avant que les décisions du modèle ne changent ? Le pipeline rend cette hypothèse **testable** en versionnant l'explainer et en mesurant la dérive SHAP par fenêtre. Le jeu Cleveland ne contient pas de flux temporel prospectif ; il ne permet donc pas de conclure qu'une alerte SHAP précède une dégradation clinique réelle. Il s'agit d'une démonstration de l'instrumentation, pas d'une preuve d'anticipation.

## 2. Données et méthode

- Source : jeu *Heart Disease* UCI, sous-ensemble `processed.cleveland.data` (303 dossiers, 13 variables, 1 cible), licence CC BY 4.0 ; attribution complète dans le README.
- Cible binaire : `num=0` signifie absence de maladie dans le codage de la source, `num=1..4` signifie présence. La sémantique clinique ne doit pas être élargie à « risque futur d'infarctus ».
- Nettoyage : `?` devient `NaN`, valeurs manquantes autorisées seulement pour `ca` et `thal`. XGBoost gère leur routage ; aucune imputation calculée sur le jeu de test.
- Séparation stratifiée : 75 % entraînement, 25 % test ; graine 42. Petit test unique, donc forte incertitude statistique et aucune mesure de généralisation externe.
- Modèle : XGBoost (120 arbres, profondeur 3, taux d'apprentissage 0,05), seuil illustratif 0,5. AUC, exactitude, sensibilité et Brier sont consignés dans MLflow.
- Explications : TreeSHAP pour la marge brute (log-odds), avec vérification de l'additivité après sigmoïde. Importance globale = moyenne de `|SHAP|` sur le jeu d'entraînement. Les trois facteurs de l'API sont locaux, classés par contribution absolue.

## 3. Versionnement et contrôle qualité

Un run MLflow conserve paramètres, métriques, empreinte SHA-256 des données, modèle XGBoost, explainer SHAP, valeurs de validation, référence de monitoring, résumé global et figure. Le manifeste local pointe exactement vers le modèle et l'explainer du même run. Le test `tests/test_shap_consistency.py` recharge l'explainer, recalcule les valeurs sur les exemples sauvegardés et vérifie leur égalité numérique, le classement global et la concordance entre somme SHAP et probabilité du modèle. La CI exécute explicitement ce test sur chaque push ou pull request.

## 4. Surveillance de dérive

Pour chaque variable, le rapport compare les distributions SHAP de l'entraînement et de la fenêtre courante :

\[
PSI = \sum_i (p_i^{courant}-p_i^{reference})\log\frac{p_i^{courant}}{p_i^{reference}}.
\]

Les bornes proviennent des déciles de référence, avec regroupement des quantiles identiques, bornes extrêmes infinies et pseudo-comptes 0,5 pour éviter `log(0)`. Le test KS à deux échantillons ajoute une mesure de différence de distribution et une valeur p. Le rapport signale séparément `PSI >= 0,2` et `p_KS < 0,05`; ces seuils sont indicatifs. Treize tests KS augmentent le risque de fausse alerte ; une exploitation réelle doit calibrer les seuils et traiter les comparaisons multiples. Un rapport Evidently HTML fournit une autre vue des dérives. Lorsque les étiquettes arrivent, exactitude, sensibilité et AUC sont calculées sur la fenêtre.

Le classement des facteurs peut changer alors que les prédictions restent stables, et inversement. Pour répondre empiriquement à la question « à l'avance », il faudrait un flux chronologique représentatif, des fenêtres non chevauchantes, une définition **préalable** du changement de décision, les délais d'obtention des étiquettes, un horizon d'alerte et une évaluation prospective avec taux de fausses alertes. Aucune de ces conditions n'est fournie par Cleveland. Le rapport mesure donc une dérive et prépare un protocole, sans présenter une anticipation clinique comme démontrée.

## 5. Résultats reproductibles

Avec `uv.lock`, la graine 42 et les 76 lignes du test, l'exécution locale a donné :

| Mesure | Valeur |
| --- | ---: |
| AUC ROC | 0,9052 |
| Exactitude | 0,8421 |
| Sensibilité | 0,8571 |
| Score de Brier | 0,1244 |

Le top 3 SHAP global d'entraînement est `ca`, `thal`, `cp`. Le rapport sur le test (`76` lignes) conserve ces trois variables dans son top 3, dans un ordre légèrement différent. La comparaison test/entraînement signale `chol`, `exang` et `oldpeak` par PSI ≥ 0,2 ; seul `chol` est aussi signalé par KS (`p ≈ 0,0187`). **Ces alertes proviennent de deux parties d'un même petit dataset séparé aléatoirement** : elles peuvent refléter le bruit d'échantillonnage et ne démontrent aucune dérive temporelle. Elles illustrent la nécessité de calibrer les fenêtres et seuils sur une population d'utilisation réelle.

Les résultats exacts et le run sont écrits par `train.py` dans `artifacts/global_shap_summary.json` et dans MLflow. Le rapport HTML et le JSON de monitoring se génèrent avec la commande du README. Les tests vérifient les calculs et la reproductibilité de la sauvegarde/du chargement, sans imposer d'AUC cible (ce n'est pas l'objectif de l'énoncé).

### 5.1 Simulation progressive

La commande `uv run python monitoring/shift_experiment.py` réalise le complément expérimental suivant, avec des seuils fixés avant l'exécution :

- Référence : les 76 exemples du test, sans modification. Chaque fenêtre reprend les mêmes exemples afin d'isoler le décalage et d'éviter un changement dû au seul échantillonnage.
- Perturbation : ajout de `0,2 × étape` à `oldpeak`, de l'étape 0 à l'étape 20 (décalage final +4). Le modèle, l'explainer et les autres variables restent fixes. Ce scénario n'est pas un modèle de l'évolution médicale des patients.
- Alerte : au moins une distribution SHAP atteint PSI ≥ 0,2 par rapport au test inchangé. Les statistiques KS sont également enregistrées, mais ne déclenchent pas cette alerte.
- Changement de décision : changement de classe à seuil 0,5 pour un même exemple. Deux événements sont suivis séparément : la première classe modifiée, puis au moins 10 % de classes modifiées.
- À chaque étape, vérification de l'additivité SHAP ; enregistrement des probabilités moyennes, variations de probabilités, changements de classe et statistiques par variable. Les étiquettes originales ne servent pas à calculer une performance sur les exemples artificiellement modifiés.

Résultats avec les paramètres par défaut et le modèle décrit ci-dessus :

| Événement | Étape | Décalage `oldpeak` | Observation |
| --- | ---: | ---: | --- |
| Référence inchangée | 0 | 0 | PSI nul, aucune décision modifiée |
| Première alerte SHAP | 2 | +0,4 | PSI de `oldpeak` = 0,2884 ; aucune classe modifiée |
| Premières classes modifiées | 4 | +0,8 | 2 exemples sur 76, soit 2,63 % |
| Seuil de 10 % de classes modifiées | Non atteint | Jusqu'à +4 | Maximum observé : 2,63 % |

L'alerte précède donc de **deux étapes le premier changement de classe dans ce scénario**. Une probabilité peut cependant changer avant que sa classe ne change. Aucune avance n'est calculable par rapport au seuil de 10 %, puisqu'il n'est pas atteint : le résultat correspondant vaut `null`. Les étapes ne sont pas une durée réelle. Les fenêtres réutilisent les mêmes individus, le décalage est artificiel et les seuils restent illustratifs ; ce résultat ne démontre pas une anticipation clinique, une dégradation de performance ou une causalité.

Le JSON `reports/shift_experiment.json` conserve le run MLflow, l'empreinte du fichier de test, les paramètres, les premières étapes détectées et toutes les statistiques. Le CSV `reports/shift_windows.csv` permet de lire les résultats par étape. Les tests automatisés vérifient la référence sans dérive, les décisions directement contre le modèle rechargé, l'intégrité des données sources, les fichiers produits et l'absence d'avance annoncée lorsqu'un seuil n'est pas atteint. Ils sont inclus dans la CI GitHub.

## 6. Conformité médicale et risques

**Confidentialité.** Des données de santé individuelles peuvent relever d'un régime de protection renforcé. Au Maroc, la [loi 09-08 publiée par la CNDP](https://www.cndp.ma/wp-content/uploads/2023/11/Loi-09-08-Fr.pdf) couvre les données relatives à la santé et prévoit des obligations de sécurité ; le traitement envisagé doit être examiné avec le responsable de protection des données et la CNDP. Si un déploiement concerne l'UE, le [RGPD, article 9](https://eur-lex.europa.eu/eli/reg/2016/679/oj) et, selon la finalité et le statut du produit, le [règlement européen sur l'IA](https://eur-lex.europa.eu/eli/reg/2024/1689/oj) peuvent aussi être pertinents. La qualification juridique exacte dépend de l'usage et de la juridiction. Ce prototype n'implémente pas les contrôles nécessaires à une mise en production clinique.

**Contrôles requis avant tout usage clinique :** minimiser les variables, établir la base légale et l'information des personnes, restreindre les accès, chiffrer en transit et au repos, gérer les secrets et la rétention, tenir un registre d'accès/audit résistant à l'altération, valider la provenance et l'intégrité des artefacts MLflow, superviser les performances sur des sous-groupes et populations externes, documenter calibration et bénéfice/risque, soumettre les changements à une revue humaine et prévoir le retrait du modèle. Les SHAP ne démontrent ni causalité, ni validité médicale. Les contributions individuelles peuvent elles-mêmes révéler des informations sensibles ; le rapport de dérive et les artefacts doivent être protégés.

**Traçabilité.** Le SHA-256 du dataset, la graine, les hyperparamètres, le run MLflow, les deux URI d'artefacts, le seuil, les métriques et le classement SHAP sont conservés. Pour une application réelle, compléter par horodatage, code source/version de déploiement, validation clinique signée, identité des opérateurs autorisés et journal d'incidents. Ne jamais stocker de données patient identifiantes dans Git ou dans des journaux d'API sans cadre approuvé.

## Sources techniques

- [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease), description du dataset et licence.
- [SHAP TreeExplainer](https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html), unité log-odds et propriété d'additivité.
- [MLflow SHAP](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.shap.html), journalisation et rechargement de l'explainer.
- [MLflow : explainers sérialisés par pickle](https://mlflow.org/docs/latest/ml/tracking/pickle-free-models/), précaution de sécurité.
- [Evidently sur PyPI](https://pypi.org/project/evidently/0.7.23/), API de rapport et preset de dérive.
