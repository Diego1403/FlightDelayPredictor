from collections import defaultdict

import pandas as pd
from pyspark.sql import functions as F
from pyspark.ml.functions import vector_to_array


def find_best_threshold_pandas(y_true, y_probs, beta=0.3):
    preds_df = pd.DataFrame({'label': y_true, 'prob': y_probs})
    preds_df['prob_bin'] = preds_df['prob'].round(3)
    bin_stats = preds_df.groupby(['prob_bin', 'label']).size().reset_index(name='count')

    data_map = defaultdict(lambda: {0: 0, 1: 0})
    total_positives = preds_df['label'].sum()

    for _, row in bin_stats.iterrows():
        p = row['prob_bin']
        l = int(row['label'])
        c = row['count']
        data_map[p][l] = c

    return _sweep_thresholds(data_map, total_positives, beta)


def find_best_threshold_spark(preds_df, label_col, prob_col="probability", beta=0.3):
    preds_with_prob = preds_df.withColumn("prob_1", vector_to_array(F.col(prob_col))[1])
    preds_binned = preds_with_prob.withColumn("prob_bin", F.round(F.col("prob_1"), 3))
    bin_stats = preds_binned.groupBy("prob_bin", label_col).count().collect()

    data_map = defaultdict(lambda: {0: 0, 1: 0})
    total_positives = 0
    for row in bin_stats:
        p = row['prob_bin']
        l = row[label_col]
        c = row['count']
        data_map[p][l] = c
        if l == 1:
            total_positives += c

    best_thr, best_fbeta = _sweep_thresholds(data_map, total_positives, beta)
    return best_thr, best_fbeta, preds_with_prob


def _sweep_thresholds(data_map, total_positives, beta):
    sorted_bins = sorted(data_map.keys(), reverse=True)

    best_thr = 0.5
    best_fbeta = 0.0
    current_tp = 0
    current_fp = 0

    for p_bin in sorted_bins:
        current_tp += data_map[p_bin][1]
        current_fp += data_map[p_bin][0]
        current_fn = total_positives - current_tp

        if (current_tp + current_fp) == 0:
            continue

        prec = current_tp / (current_tp + current_fp)
        rec = current_tp / (current_tp + current_fn + 1e-9)

        numerator = (1 + beta**2) * (prec * rec)
        denominator = (beta**2 * prec) + rec + 1e-9
        f_beta = numerator / denominator

        if f_beta > best_fbeta:
            best_fbeta = f_beta
            best_thr = p_bin

    return best_thr, best_fbeta
