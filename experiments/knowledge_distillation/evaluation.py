"""Métricas compartilhadas e intervalos sobre pares de previsões fixas."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from defaulter_gauge.train import evaluate

from .config import BOOTSTRAP, SEED


def cohort_metrics(y, p, no_delay):
    return {
        name: {'n': len(labels), 'defaults': int(labels.sum()),
               'prevalence': float(labels.mean()), **evaluate(labels, scores)}
        for name, labels, scores in [('geral', y, p), ('sem_atrasos', y[no_delay], p[no_delay])]
    }


def paired(y, predictions, comparisons):
    """Reutiliza as mesmas reamostragens para todos os contrastes do cenário."""
    rng = np.random.default_rng(SEED)
    values = np.asarray(y)
    names = list(dict.fromkeys(name for pair in comparisons for name in pair))
    scores = np.column_stack([predictions[name] for name in names])
    metrics = ('average_precision', 'roc_auc', 'brier', 'recall', 'f1')

    def measure(labels, prob):
        flags = prob >= .5
        tp = labels @ flags
        return np.array([
            average_precision_score(labels, prob), roc_auc_score(labels, prob),
            np.mean((prob - labels) ** 2), tp / labels.sum(),
            2 * tp / (labels.sum() + flags.sum()),
        ])

    observed = np.stack([measure(values, p) for p in scores.T])
    draws = []
    while len(draws) < BOOTSTRAP:
        idx = rng.integers(len(values), size=len(values))
        labels = values[idx]
        if 0 < labels.sum() < len(labels):
            draws.append([measure(labels, p) for p in scores[idx].T])
    draws = np.array(draws)
    for candidate, control in comparisons:
        a, b = names.index(candidate), names.index(control)
        low, high = np.quantile(draws[:, a] - draws[:, b], [.025, .975], axis=0)
        for k, metric in enumerate(metrics):
            delta = observed[a, k] - observed[b, k]
            yield {
                'candidate': candidate, 'control': control, 'metric': metric,
                'delta': delta, 'relative': delta / observed[b, k] if observed[b, k] else None,
                'low': low[k], 'high': high[k],
            }


def fold_summary(rows):
    frame = pd.DataFrame(rows)
    numeric = frame.select_dtypes(include='number').columns.drop(['fold', 'n', 'defaults', 'prevalence'])
    return frame.groupby(['model', 'scenario'])[numeric.tolist()].agg(['mean', 'std'])
