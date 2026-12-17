"""Distributed PhysioNet 2019 evaluation. Only bounded summaries reach Python."""
from pyspark import StorageLevel
from pyspark.sql import Window, functions as F
from pyspark.ml.functions import vector_to_array

GRID = 1000


def score_split(model, gold, split):
    return (model.transform(gold.filter(F.col('split') == split))
            .select('Patient_ID', 'ICULOS', F.col('SepsisLabel').cast('double').alias('y'),
                    vector_to_array('probability')[1].alias('score')))


def prepare_predictions(scored):
    """Validate complete hourly histories; compute the utility gain over inaction.

    Input columns: Patient_ID, ICULOS, y, score. No future information is used
    by the model: onset is computed here only to evaluate predictions.
    Caller must unpersist the returned DataFrame.
    """
    t, y, s = map(F.col, ['ICULOS', 'y', 'score'])
    invalid = (F.col('Patient_ID').isNull() | t.isNull() | F.isnan(t.cast('double')) |
               (F.abs(t.cast('double')) == float('inf')) | (t != F.floor(t)) |
               y.isNull() | ~y.isin(0., 1.) | s.isNull() | F.isnan(s) | ~s.between(0., 1.))
    patient = Window.partitionBy('Patient_ID')
    ordered = patient.orderBy('ICULOS')
    df = (scored.withColumn('_prev', F.lag('ICULOS').over(ordered))
          .withColumn('_onset', F.min(F.when(y == 1, t)).over(patient) + 6)
          .withColumn('_bad', F.when(invalid | (F.col('_prev').isNotNull() &
                                                (t - F.col('_prev') != 1)), 1).otherwise(0)))
    d = t - F.col('_onset')
    gain = (F.when(F.col('_onset').isNull(), -0.05)
            .when(d <= -6, F.greatest((d + 12) / 6, F.lit(-0.05)))
            .when(d <= 3, (d + 15) / 9).otherwise(0.0))
    df = df.select('Patient_ID', 'ICULOS', 'y', 'score', '_bad', gain.alias('gain'))
    # Exact grid membership for the decision score >= k / GRID, including ties.
    k = F.floor(s * GRID).cast('int')
    bucket = (F.when(s < k.cast('double') / GRID, k - 1)
              .when((k < GRID) & (s >= (k + 1).cast('double') / GRID), k + 1)
              .otherwise(k))
    df = df.withColumn('bucket', bucket).persist(StorageLevel.MEMORY_AND_DISK)
    try:
        stats = df.agg(F.count('*').alias('n'), F.sum('y').alias('p'),
                       F.sum('_bad').alias('bad'),
                       F.countDistinct('Patient_ID').alias('patients'),
                       F.sum(F.greatest('gain', F.lit(0.0))).alias('denom')).first().asDict()
        if not stats['n'] or stats['bad'] or not 0 < stats['p'] < stats['n']:
            raise ValueError(f'Invalid predictions, non-contiguous/duplicate hours, or missing class: {stats}')
        if not stats['denom'] > 0:
            raise ValueError('Undefined normalized utility (zero denominator)')
        return df, stats
    except Exception:
        df.unpersist()
        raise


def threshold_curve(df, stats):
    """Aggregate 1001 buckets, then cumulative totals on the tiny grid only."""
    grouped = df.groupBy('bucket').agg(F.count('*').alias('n_bin'),
                                      F.sum('y').alias('p_bin'), F.sum('gain').alias('g_bin'))
    grid = df.sparkSession.range(GRID + 1).select(F.col('id').cast('int').alias('bucket'))
    w = Window.orderBy(F.desc('bucket')).rowsBetween(Window.unboundedPreceding, 0)
    curve = (grid.join(grouped, 'bucket', 'left').fillna(0, ['n_bin', 'p_bin', 'g_bin'])
             .withColumn('tp', F.sum('p_bin').over(w))
             .withColumn('predicted', F.sum('n_bin').over(w))
             .withColumn('utility', F.sum('g_bin').over(w) / stats['denom'])
             .withColumn('threshold', F.col('bucket').cast('double') / GRID)
             .withColumn('precision', F.when(F.col('predicted') > 0, F.col('tp') / F.col('predicted')).otherwise(0.))
             .withColumn('recall', F.col('tp') / stats['p'])
             .withColumn('f2', 5 * F.col('tp') / (4 * stats['p'] + F.col('predicted'))))
    return curve


def optimize_threshold(df, stats):
    # All rows returned here are aggregate grid points, never individual scores.
    rows = [r.asDict() for r in threshold_curve(df, stats).orderBy('bucket').collect()]
    # Smallest threshold among numerically tied utilities (tolerance 1e-12).
    max_u = max(r['utility'] for r in rows)
    best = next(r for r in rows if max_u - r['utility'] <= 1e-12)
    f2 = max((r for r in rows if r['n_bin'] > 0),
             key=lambda r: (r['f2'], r['precision'], r['bucket']))
    return best, f2, rows


def exact_physionet_auc(df, stats):
    """Exact score ties, official stepwise PR, official boundary behavior at scores 0 and 1.

    Prefixes within score buckets are distributed; only the 1001 bucket totals
    use a global window. All observations still count in the class denominators.
    """
    scores = (df.filter(F.col('score') > 0).groupBy('bucket', 'score')
              .agg(F.sum('y').alias('p'), F.sum(1 - F.col('y')).alias('n'))
              .persist(StorageLevel.MEMORY_AND_DISK))
    try:
        totals = scores.groupBy('bucket').agg(F.sum('p').alias('bp'), F.sum('n').alias('bn'))
        before = Window.orderBy(F.desc('bucket')).rowsBetween(Window.unboundedPreceding, -1)
        offsets = totals.select('bucket', F.coalesce(F.sum('bp').over(before), F.lit(0.)).alias('op'),
                                F.coalesce(F.sum('bn').over(before), F.lit(0.)).alias('on'))
        within = Window.partitionBy('bucket').orderBy(F.desc('score')).rowsBetween(Window.unboundedPreceding, 0)
        ranks = (scores.join(F.broadcast(offsets), 'bucket')
                 .withColumn('tp', F.col('op') + F.sum('p').over(within))
                 .withColumn('fp', F.col('on') + F.sum('n').over(within)))
        P, N = stats['p'], stats['n'] - stats['p']
        # The reference integrates between listed thresholds only: score 1 is
        # included in cumulative counts but not in an initial area contribution.
        sums = ranks.filter(F.col('score') < 1).agg(
            F.sum((F.col('p') / P) * (1 - (F.col('fp') - F.col('n') / 2) / N)).alias('auroc'),
            F.sum((F.col('p') / P) * F.col('tp') / (F.col('tp') + F.col('fp'))).alias('auprc')).first()
        return float(sums['auroc'] or 0.), float(sums['auprc'] or 0.)
    finally:
        scores.unpersist()


def evaluate(df, stats, threshold):
    if not 0 <= threshold <= 1:
        raise ValueError('Threshold outside [0,1]')
    pred = (F.col('score') >= float(threshold)).cast('int')
    s = df.agg(F.sum(pred * F.col('y')).alias('tp'), F.sum(pred).alias('pred'),
               F.sum(pred * F.col('gain')).alias('gain')).first()
    tp, predicted, p, n = s['tp'], s['pred'], stats['p'], stats['n']
    roc, pr = exact_physionet_auc(df, stats)
    return dict(patients=stats['patients'], observations=n, threshold=threshold,
                auroc=roc, auprc=pr, accuracy=(n-p-predicted+2*tp)/n,
                f1_score=2*tp/(p+predicted), f2_score=5*tp/(4*p+predicted),
                precision=tp/predicted if predicted else 0., recall=tp/p,
                utility_score=s['gain']/stats['denom'])
