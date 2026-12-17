"""Construction du pipeline Spark XGBoost, sans modèle natif additionnel."""
from pyspark.ml import Pipeline
from pyspark.ml.feature import SQLTransformer, VectorAssembler
from pyspark.sql import functions as F
from xgboost.spark import SparkXGBClassifier


def build_model(gold, features, validation_split, positive_weight, workers, overrides=None):
    """Retourne le pipeline non entraîné, les données de fit et les paramètres."""
    params = dict(device='cpu', tree_method='hist', num_workers=workers,
                  max_bin=64, force_repartition=True, repartition_random_shuffle=True,
                  eval_metric='aucpr', scale_pos_weight=positive_weight,
                  n_estimators=300, max_depth=5, learning_rate=0.05,
                  subsample=0.8, colsample_bytree=0.8, random_state=42,
                  validation_indicator_col='_is_validation', early_stopping_rounds=None)
    params.update(overrides or {})
    # Même cast en entraînement et en inférence, sauvegardé avec le pipeline.
    clauses = [f'CAST(`{c}` AS FLOAT) AS `_x{i}`' for i, c in enumerate(features)]
    inputs = [f'_x{i}' for i in range(len(features))]
    prep = SQLTransformer(statement='SELECT *, ' + ', '.join(clauses) + ' FROM __THIS__')
    assembler = VectorAssembler(inputCols=inputs, outputCol='_features', handleInvalid='keep')
    estimator = SparkXGBClassifier(features_col='_features', label_col='_target', **params)
    data = (gold.filter(F.col('split').isin('train', validation_split))
            .select(*features, F.col('SepsisLabel').cast('double').alias('_target'),
                    (F.col('split') == validation_split).alias('_is_validation')))
    return Pipeline(stages=[prep, assembler, estimator]), data, params
