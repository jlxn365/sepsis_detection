"""Synthetic tests; no clinical dataset needed.
python test_sepsis_spark.py            # Spark vs official PhysioNet
python test_sepsis_spark.py --smoke    # also train/reload XGBoost via MLflow
"""
import argparse
import tempfile
from pathlib import Path
import numpy as np
from evaluate_sepsis_score import compute_auc, compute_accuracy_f_measure, compute_prediction_utility


def reference(patients, threshold):
    all_y, all_s, all_p = [], [], []
    observed = optimal = inaction = 0.
    for y, s in patients:
        y, s = np.asarray(y), np.asarray(s)
        pred = (s >= threshold).astype(int)
        best = np.zeros_like(y)
        if y.any():
            onset = int(np.argmax(y)) + 6
            best[max(0, onset-12):min(len(y), onset+4)] = 1
        observed += compute_prediction_utility(y, pred)
        optimal += compute_prediction_utility(y, best)
        inaction += compute_prediction_utility(y, np.zeros_like(y))
        all_y.extend(y); all_s.extend(s); all_p.extend(pred)
    roc, pr = compute_auc(np.array(all_y), np.array(all_s))
    acc, f1 = compute_accuracy_f_measure(np.array(all_y), np.array(all_p))
    return dict(auroc=roc, auprc=pr, accuracy=acc, f1_score=f1,
                utility_score=(observed-inaction)/(optimal-inaction))


def cases():
    rng = np.random.default_rng(42)
    return [(np.r_[np.zeros(13), np.ones(17)].astype(int), rng.choice([0., .065, .4, .9, 1.], 30)),
            (np.zeros(20, dtype=int), rng.random(20)),
            (np.r_[1, 1, 1, 1], np.array([0., .3, .3, 1.])),
            (np.r_[np.zeros(7), np.ones(10)].astype(int), rng.random(17)),
            (np.zeros(6, dtype=int), np.array([0., np.nextafter(.065,0.), .065, np.nextafter(.065,1.), 1., .4]))]


def algebra_test():
    # Dependency-free check of the formulas transcribed to Spark SQL.
    # Includes onset near start, false alarms, zero/one and ties.
    patients = cases()
    all_y, all_s, all_g = [], [], []
    for y, scores in patients:
        d = np.arange(len(y)) - (np.argmax(y) + 6)
        g = np.where(d <= -6, np.maximum((d+12)/6, -.05), np.where(d <= 3, (d+15)/9, 0.)) if y.any() else np.full(len(y), -.05)
        all_y.extend(y); all_s.extend(scores); all_g.extend(g)
    y,s,g = map(np.array, (all_y, all_s, all_g))
    denom = np.maximum(g,0).sum()
    for k in range(1001):
        th=k/1000
        np.testing.assert_allclose(g[s>=th].sum()/denom, reference(patients,th)['utility_score'], atol=1e-12)
    P,N=y.sum(), len(y)-y.sum()
    tp=fp=roc=pr=0.
    for score in sorted(set(s[s>0]), reverse=True):
        p=y[s==score].sum(); n=(s==score).sum()-p
        tp+=p; fp+=n
        if score < 1:
            roc+=(p/P)*(1-(fp-n/2)/N)
            pr+=(p/P)*tp/(tp+fp)
    ref=reference(patients,.065)
    np.testing.assert_allclose([roc,pr],[ref['auroc'],ref['auprc']],atol=1e-12)
    print('PASS — formules NumPy vs script PhysioNet, 1001 seuils et AUC exactes')


def spark_test(spark):
    from sepsis_spark import prepare_predictions, optimize_threshold, evaluate
    patients = cases()
    # ICU clock offset deliberately varies by patient.
    records = [(f'p{i}', int(t+i+1), float(y), float(s)) for i,(ys,ss) in enumerate(patients)
               for t,(y,s) in enumerate(zip(ys,ss))]
    scored = spark.createDataFrame(records, 'Patient_ID string, ICULOS int, y double, score double').repartition(3)
    df, stats = prepare_predictions(scored)
    try:
        best, f2, rows = optimize_threshold(df, stats)
        expected = np.array([reference(patients,k/1000)['utility_score'] for k in range(1001)])
        np.testing.assert_allclose([r['utility'] for r in rows], expected, atol=1e-10)
        np.testing.assert_allclose(best['utility'], expected.max(), atol=1e-10)
        for th in [0., .065, 1., best['threshold']]:
            result = evaluate(df, stats, th)
            for k,v in reference(patients,th).items():
                np.testing.assert_allclose(result[k], v, atol=1e-10, err_msg=k)
    finally: df.unpersist()
    for bad in [scored.union(scored.limit(1)), scored.filter(~((scored.Patient_ID=='p0') & (scored.ICULOS==3)))]:
        try: prepare_predictions(bad)
        except ValueError: pass
        else: raise AssertionError('Chronologie invalide acceptée')
    print('PASS — Spark vs PhysioNet : 1001 seuils, métriques, doublons et trous')


def smoke(spark):
    import mlflow
    import mlflow.artifacts
    import json
    from pyspark.ml import PipelineModel
    from sepsis_models import build_model
    from sepsis_spark import score_split, prepare_predictions, optimize_threshold, evaluate
    rows=[]
    for i in range(24):
        split='train' if i<16 else 'validation' if i<20 else 'test'
        for t in range(1,17):
            y=int(i%2==0 and t>=7)
            rows.append((f'p{i}',t,y,split,float(t+y),None if t%3==0 else float(i%2)))
    gold=spark.createDataFrame(rows,'Patient_ID string, ICULOS int, SepsisLabel int, split string, f1 double, f2 double')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        mlflow.set_tracking_uri(f"sqlite:///{root/'test.db'}")
        mlflow.create_experiment('smoke', artifact_location=(root/'artifacts').as_uri())
        mlflow.set_experiment('smoke')
        for family, options in [('xgboost',{'n_estimators':5,'early_stopping_rounds':2,'max_depth':2})]:
            pipe, fit, params=build_model(gold,['f1','f2'],'validation',1.5,1,options)
            with mlflow.start_run(run_name=family) as run:
                model=pipe.fit(fit)
                pred, stats=prepare_predictions(score_split(model,gold,'validation'))
                try:
                    best,_,_=optimize_threshold(pred,stats)
                    before=evaluate(pred,stats,best['threshold'])
                finally: pred.unpersist()
                mlflow.log_params(params)
                mlflow.log_metrics(before)
                mlflow.log_dict({'threshold':best['threshold']},'model/decision.json')
                target=root/f'pipeline-{family}'
                model.write().save(str(target))
                mlflow.log_artifacts(str(target),'model/pipeline')
                run_id=run.info.run_id
            d=Path(mlflow.artifacts.download_artifacts(run_id=run_id,artifact_path='model'))
            restored=PipelineModel.load(str(d/'pipeline'))
            th=json.loads((d/'decision.json').read_text())['threshold']
            # Compare probabilities directly on the same tiny validation cohort.
            a=score_split(model,gold,'validation').orderBy('Patient_ID','ICULOS').collect()
            b=score_split(restored,gold,'validation').orderBy('Patient_ID','ICULOS').collect()
            np.testing.assert_allclose([r.score for r in a],[r.score for r in b],atol=1e-7)
            pred,stats=prepare_predictions(score_split(restored,gold,'test'))
            try: result=evaluate(pred,stats,th)
            finally: pred.unpersist()
            with mlflow.start_run(run_name=f'final-{family}'):
                mlflow.set_tag('source_run_id',run_id); mlflow.log_metrics(result)
            print('PASS — entraînement, MLflow, rechargement et test :',family)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--algebra-only',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    algebra_test()
    if not args.algebra_only:
        from pyspark.sql import SparkSession
        spark=(SparkSession.builder.master('local[2]').appName('SepsisSyntheticTests')
               .config('spark.sql.shuffle.partitions','4').config('spark.ui.enabled','false').getOrCreate())
        spark.sparkContext.setLogLevel('ERROR')
        try:
            spark_test(spark)
            if args.smoke: smoke(spark)
        finally: spark.stop()
