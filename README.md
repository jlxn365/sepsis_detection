# Prédiction précoce du sepsis avec Apache Spark

Projet individuel de Machine Learning — traitement distribué de données cliniques, architecture Bronze / Silver / Gold, XGBoost et suivi des expérimentations avec MLflow.

## 1. Objectif

Le projet vise à estimer, à chaque heure du séjour d'un patient en unité de soins intensifs (ICU), un score de risque de sepsis à partir des informations disponibles à cet instant et de son historique. Il s'inscrit dans le cadre du challenge **PhysioNet / Computing in Cardiology 2019**, dont la tâche est d'anticiper l'apparition du sepsis six heures avant sa manifestation clinique.

L'objectif pédagogique est de mettre en œuvre les principales étapes d'un projet ML avec Spark : ingestion, nettoyage, intégration, feature engineering temporel, apprentissage, évaluation et traçabilité des expériences. Il s'agit d'une étude rétrospective, non d'un dispositif clinique validé.

## 2. Jeu de données

Le notebook `download.ipynb` télécharge le fichier `Dataset.csv` du dataset [Prediction of Sepsis (Kaggle)](https://www.kaggle.com/datasets/salikhussaini49/prediction-of-sepsis) à l'aide de `kagglehub`. La documentation et le protocole de référence proviennent du [challenge PhysioNet 2019](https://physionet.org/content/challenge-2019/1.0.0/).

Chaque ligne représente une observation horaire d'un patient. Les 40 variables du format clinique original se répartissent ainsi :

| Famille | Nombre | Exemples |
|---|---:|---|
| Signes vitaux | 8 | HR, O2Sat, Temp, SBP, MAP, DBP, Resp, EtCO2 |
| Analyses biologiques | 26 | Lactate, Creatinine, WBC, Platelets, pH, Glucose |
| Données démographiques et administratives | 6 | Age, Gender, Unit1, Unit2, HospAdmTime, ICULOS |

Le CSV Kaggle contient aussi des colonnes techniques, notamment `Patient_ID`, `Hour` et `_c0`. `Patient_ID` identifie le patient, `ICULOS` indique le temps écoulé depuis son admission en ICU. La cible binaire est `SepsisLabel`. Dans les données originales du challenge, elle est avancée de six heures chez les patients septiques ; il ne faut donc pas appliquer un second décalage. Le projet utilise la cible du CSV telle quelle.

Les principaux défis sont la présence de valeurs manquantes, l'irrégularité des mesures, la dépendance temporelle des observations d'un même patient et le déséquilibre des classes. Dans l'exécution Gold V1 conservée dans le notebook, le rapport négatifs/positifs du train est de 54,81, soit environ 1,79 % de lignes positives. Le nombre exact de patients du CSV complet et sa correspondance exhaustive avec les données originales ne sont pas vérifiés ici.

## 3. Architecture des données

```mermaid
flowchart TD
    A[Dataset.csv - Kaggle] --> B[Bronze : download.ipynb]
    B --> C[Silver : process.ipynb]
    C --> D[Silver partitionné : splitting.ipynb]
    D --> E[Gold : engineering.ipynb]
    E --> F[VectorAssembler + SparkXGBClassifier]
    F --> G[Validation : optimisation du seuil]
    G --> H[Test final : seuil figé]
    F -.-> I[MLflow : paramètres et modèle]
    G -.-> I
    H -.-> I
```

| Notebook | Entrée | Sortie |
|---|---|---|
| `download.ipynb` | `Dataset.csv` | `data/bronze/sepsis` |
| `process.ipynb` | Bronze | `data/silver/sepsis` |
| `splitting.ipynb` | Silver | `data/silver/sepsis_split` |
| `engineering.ipynb` | Silver partitionné | `data/gold/sepsis_features_v2` |
| `xgboost_mlflow.ipynb` (proposé) | Gold V2 | Runs MLflow, pipeline Spark et seuil |
| `xgboost_gold_v1.ipynb` (historique) | Gold V1 | `models/xgboost_cpu_final_v1` |

Toutes les couches sont enregistrées au format Parquet avec compression Snappy. Silver partitionné et Gold sont partitionnés par `split`.

### Bronze — ingestion

Spark lit le CSV avec en-tête et inférence de schéma, puis convertit les données brutes en Parquet. Cette couche conserve les données avant les transformations métier.

### Silver — nettoyage et préparation

`process.ipynb` réalise les transformations suivantes :

- Conversion des `NaN` en valeurs nulles et suppression de `_c0` (redondante avec `Hour` selon le commentaire du notebook).
- Mise à null des valeurs hors des bornes de filtrage définies pour huit variables (`FiO2`, `Temp`, `Potassium`, `Hgb`, `Calcium`, `Resp`, `BaseExcess`, `DBP`). Ces bornes sont des heuristiques du projet et non des normes cliniques validées.
- Séparation du calcium en trois plages : `< 2`, `[2, 5[` et `>= 5`. Cette transformation répond à une distribution atypique observée ; l'hypothèse de types de mesures différents n'a pas été confirmée.
- Regroupement de `Unit1` et `Unit2` dans `ICU_Type` (1, 2 ou 0 si aucun indicateur ne vaut 1).
- Création d'un indicateur `*_measured` pour chaque variable dynamique, avant imputation.
- Forward fill par patient et par ordre chronologique de `ICULOS`, à l'aide d'une fenêtre Spark limitée au présent et au passé.
- Calcul de `*_time_since_measurement`, exprimant le nombre d'heures depuis la dernière mesure réelle. Une variable jamais mesurée reste manquante.

Les valeurs manquantes restantes sont conservées ; le modèle XGBoost peut les traiter. Le forward fill n'utilise pas les observations futures.

### Silver — découpage par patient

Le découpage est réalisé à l'échelle de `Patient_ID`, et non de la ligne horaire, pour que chaque patient appartienne à un unique ensemble. Les strates combinent la classe d'âge, `Gender`, `ICU_Type` et `Ever_Sepsis` (maximum de `SepsisLabel` sur le séjour).

Les patients sont ordonnés par hachage déterministe (`xxhash64`, graine 42) au sein de chaque strate. Les proportions cibles sont 70 % entraînement, 15 % validation et 15 % test ; les arrondis par strate peuvent les faire varier légèrement. Une jointure broadcast rattache les affectations aux observations horaires.

### Gold — construction des variables explicatives

`engineering.ipynb` enrichit Silver en utilisant des fenêtres Spark partitionnées par patient et ordonnées par `ICULOS`. Les variables exploitent les observations passées et courantes, sans utiliser la cible dans les calculs.

| Famille | Nombre | Description |
|---|---:|---|
| Variables cliniques dynamiques | 36 | 8 signes vitaux et 28 variables biologiques après séparation du calcium |
| Variables statiques et temporelles | 5 | Age, Gender, ICU_Type, HospAdmTime, ICULOS |
| Fraîcheur des mesures | 36 | Temps depuis la dernière mesure réelle |
| Dynamiques temporelles | 15 | 5 deltas vitaux à 6 lignes de distance, 5 agrégats sur 6 h, 5 deltas biologiques observés sur 24 h |
| Interactions physiologiques | 7 | Shock Index, Modified Shock Index, Pulse Pressure, SF Ratio, BUN/Creatinine, Lactate/MAP, qSOFA partiel |
| Comportements de surveillance | 6 | Taux, volumes, accélération et diversité des mesures |
| **Total** | **105** | Hors identifiant, split et cible |

Les deltas vitaux exigent des mesures suffisamment récentes aux deux extrémités. Le lag de six lignes correspond à six heures si la chronologie est continue. Les statistiques glissantes et les deltas biologiques utilisent uniquement les mesures réellement observées et nécessitent au moins deux observations. Les ratios physiologiques sont calculés avec des contrôles de fraîcheur et de dénominateur. Le qSOFA partiel n'utilise que la pression systolique et la fréquence respiratoire : il ne constitue pas un qSOFA complet.

Les variables comportementales représentent l'intensité de la surveillance médicale. Elles peuvent apporter du signal, mais peuvent aussi refléter les pratiques des établissements ; leur transférabilité reste à évaluer.

Les indicateurs binaires `*_measured` sont utilisés lors de la construction du Gold V2, puis exclus de sa sortie finale.

## 4. Modèle et protocole expérimental

Le modèle repose sur un `Pipeline` PySpark contenant un `VectorAssembler(handleInvalid="keep")` et un `SparkXGBClassifier`. Ce dernier est l'intégration Spark de XGBoost, et non un classifieur natif de MLlib. Le pipeline et les évaluateurs utilisent l'API `pyspark.ml`.

XGBoost apprend un ensemble d'arbres de décision par boosting. Il est ici entraîné sur CPU avec deux workers Spark. L'identifiant patient, la cible et le split sont exclus des features. La configuration de référence est :

| Hyperparamètre | Valeur |
|---|---|
| `n_estimators` | 300 maximum |
| `max_depth` | 5 |
| `learning_rate` | 0.05 |
| `subsample` / `colsample_bytree` | 0.8 / 0.8 |
| `tree_method` / `max_bin` | hist / 64 |
| `eval_metric` | aucpr |
| `early_stopping_rounds` | 50 |
| `random_state` | 42 |
| `scale_pos_weight` | (négatifs train / positifs train)^0.25 |

Le poids positif vaut environ 2,72 dans le run historique. L'early stopping utilise exclusivement l'ensemble de validation, indiqué à XGBoost avec `validation_indicator_col`.

Cinq configurations de variables sont disponibles pour des études d'ablation :

| `FEATURE_SET` | Composition | Nombre |
|---|---|---:|
| `silver` | Base clinique + fraîcheur | 77 |
| `temporal` | Base + temporelles | 92 |
| `physiological` | Base + physiologiques | 84 |
| `behavioral` | Base + comportementales | 83 |
| `gold` | Toutes les familles | 105 |

### Évaluation et règle de décision

Le modèle produit un score positif à chaque heure. Les métriques de classement (AUROC et AUPRC) évaluent les scores indépendamment d'un seuil de décision. Le F2 privilégie le rappel ; il est conservé comme diagnostic secondaire.

La métrique principale proposée est le **Utility Score normalisé** du challenge. La fonction récompense les alertes pertinentes dans le temps et pénalise notamment les fausses alertes et les détections manquées ou tardives. Un score de 0 correspond à l'inaction, et 1 à la stratégie de référence optimale ; un score peut être négatif.

Le seuil de décision est choisi sur la validation en maximisant l'utilité parmi 1 001 seuils de 0 à 1. Le script `evaluate_sepsis_score.py` permet de vérifier le calcul. Les observations sont triées par patient et par `ICULOS` et leur continuité horaire est contrôlée. Dans le notebook, l'inférence utilise Spark, puis quatre colonnes sont collectées sur le driver via `toPandas()` pour le calcul de l'utilité. Cette étape limite la capacité de mise à l'échelle de l'évaluation.

Le test final est évalué avec le seuil de validation figé. Le nouveau notebook désactive le test par défaut pour éviter de s'en servir comme critère de sélection.

## 5. Résultats historiques — Gold V1

Les chiffres ci-dessous proviennent des sorties enregistrées dans `xgboost_gold_v1.ipynb`. Ils ne résultent pas d'une réexécution de Gold V2 ni d'un run MLflow.

| Métrique | Validation | Test |
|---|---:|---:|
| Patients | 6 055 | 6 072 |
| Observations | 235 388 | 232 966 |
| Seuil (utilité) | 0.065 | 0.065 |
| AUROC | 0.8635 | 0.8429 |
| AUPRC (script PhysioNet) | 0.1527 | 0.1262 |
| Accuracy | 0.8440 | 0.8451 |
| F1 | 0.1368 | 0.1337 |
| **Utility Score** | **0.4561** | **0.4226** |

À titre de comparaison, le seuil qui maximise le F2 sur la validation est 0,169, avec une précision de 0,145, un rappel de 0,435 et un F2 de 0,311. Il ne faut pas le confondre avec le seuil d'utilité de 0,065. L'AUPRC Spark rapportée sur validation (0,148843) diffère de celle du script PhysioNet ; les deux méthodes de calcul sont distinguées dans MLflow.

L'AUROC et l'utilité positives ne suffisent pas à établir une aptitude à un usage clinique ; les faibles F1 et AUPRC témoignent des difficultés de la tâche.

## 6. Reproduire le projet

### Prérequis

Python, Java compatible avec la version de Spark installée, un environnement Jupyter et suffisamment de mémoire pour le traitement local. Depuis la racine du projet, dans le même environnement Python que le noyau Jupyter :

```bash
python -m pip install pyspark xgboost kagglehub numpy 'pandas<3' pyarrow matplotlib jupyter mlflow
```

Les versions exactes ne sont pas épinglées faute de fichier d'environnement fourni. Le notebook historique rapporte XGBoost 3.4.1 et un avertissement de compatibilité PySpark/pandas 3.0. Vérifier les dépendances avant de reproduire les mesures, puis conserver les versions installées (`python -m pip freeze`).

Exécuter les notebooks dans cet ordre, idéalement avec un noyau Spark neuf à chaque étape :

1. `download.ipynb`
2. `process.ipynb`
3. `splitting.ipynb`
4. `engineering.ipynb`
5. `xgboost_mlflow.ipynb`

Les sorties Parquet des quatre premiers notebooks sont écrites en mode `errorifexists` : en cas de réexécution, déplacer ou supprimer volontairement les anciennes sorties concernées, sans écraser un jeu de données utile.

Le notebook d'origine `xgboost_gold_v1.ipynb` nécessite Gold V1, qui n'est pas produit par le `engineering.ipynb` fourni. Le nouveau notebook utilise Gold V2 par défaut. Ne pas présenter les résultats V1 comme résultats V2 avant réexécution.

## 7. MLflow — suivi des expérimentations

L'intégration proposée se trouve dans `xgboost_mlflow.ipynb`. Elle utilise une base SQLite locale `mlflow.db`, sans serveur distant, et l'expérience `sepsis-physionet-xgboost`. Un run correspond à un entraînement et son évaluation.

```bash
# Depuis la racine du projet, dans un autre terminal :
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Ouvrir ensuite [http://127.0.0.1:5000](http://127.0.0.1:5000).

Chaque run conserve les hyperparamètres, la famille de variables, leur ordre, les effectifs par classe, la version du Gold, les versions logicielles, les métriques de validation et éventuellement de test, la courbe d'utilité et le pipeline Spark natif. Aucun fichier de prédictions individuelles n'est journalisé. Le fichier `model/decision.json` contient le seuil d'utilité et la règle `score >= threshold`. Le pipeline est enregistré dans `model/pipeline/` si `SAVE_MODEL=True`.

Pour comparer les configurations, changer `FEATURE_SET` puis relancer le notebook avec `RUN_TEST=False`. Sélectionner la configuration selon `validation_utility_score`, et examiner également AUROC, AUPRC et F2. Une fois la configuration figée, activer `RUN_TEST=True` pour l'évaluation finale ; le notebook réentraîne alors le modèle avec la configuration retenue et fixe le seuil sur la validation avant le test. Ne pas utiliser les résultats du test pour choisir les hyperparamètres.

Le modèle se recharge avec `PipelineModel.load()` après téléchargement des artefacts du run via `mlflow.artifacts.download_artifacts()`. Le notebook contient un exemple d'inférence et d'application du seuil sauvegardé. Il conserve le format natif Spark plutôt que le flavor MLflow ou le Model Registry ; les fonctionnalités de tracking suffisent à la consigne.

## 8. Limites et pistes d'amélioration

- Comparer les cinq familles de variables et les hyperparamètres via MLflow ; aucune mesure d'ablation n'est encore fournie.
- Ajouter un modèle de référence natif Spark MLlib (par exemple `LogisticRegression` avec une imputation adaptée ou `GBTClassifier`) pour couvrir explicitement la consigne sur les algorithmes MLlib.
- Contrôler l'unicité patient/heure et la continuité chronologique en amont du Gold, ainsi que l'absence de patients communs entre les splits.
- Étudier la calibration des scores, les seuils de fraîcheur et le risque de dépendance aux pratiques de surveillance médicale.
- Distribuer le calcul d'utilité par patient avec Spark pour éviter de collecter l'ensemble des observations sur le driver.

## Références

- [PhysioNet / CinC Challenge 2019 : données et protocole](https://physionet.org/content/challenge-2019/1.0.0/)
- [Dataset Kaggle utilisé](https://www.kaggle.com/datasets/salikhussaini49/prediction-of-sepsis)
- [Apache Spark ML](https://spark.apache.org/docs/latest/ml-guide.html)
- [XGBoost avec PySpark](https://xgboost.readthedocs.io/en/stable/tutorials/spark_estimator.html)
- [MLflow Tracking](https://mlflow.org/docs/latest/tracking/)

**Statut de l'intégration proposée :** notebook vérifié syntaxiquement et calcul d'utilité testé sur des données synthétiques ; entraînement Spark, journalisation MLflow et rechargement du pipeline à valider dans l'environnement local avec le Gold réel. Les notebooks originaux sont conservés sans modification.
