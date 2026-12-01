"""Execute com python -m experiments.knowledge_distillation.run."""
import hashlib
import json
import platform
from importlib.metadata import version
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from defaulter_gauge.data import DATA
from defaulter_gauge.features import GROUPS
from defaulter_gauge.model import ARTIFACT, METRICS

from . import config
from .data import disjoint, histories, load, split
from .evaluation import cohort_metrics, fold_summary, paired
from .features import MONEY
from .student import calibrate, fit_nb, positive, preprocess
from .teacher import oof, partitions


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_partition(x3, x6, y, pool, validation, candidates=None):
    fit, calibration = split(y.loc[pool], config.CALIBRATION_FRACTION, config.SEED)
    disjoint(fit, calibration, validation)
    target = y.loc[fit]
    models, metadata = {}, {}

    def train(name, x, family, prep, prep_time, soft=None, lam=0, teacher_time=0):
        start = perf_counter()
        estimator = fit_nb(prep, x.loc[fit], target, family, soft, lam)
        models[name] = calibrate(estimator, x.loc[calibration], y.loc[calibration])
        model_time = perf_counter() - start
        metadata[name] = {
            'family': family, 'lambda': lam if soft is not None else None,
            'features': prep.named_steps['select'].selected_,
            'preprocess_seconds': prep_time, 'oof_seconds': teacher_time,
            'classifier_calibration_seconds': model_time,
            'fit_seconds': prep_time + teacher_time + model_time,
        }

    columns = [col for group in config.REFERENCE_GROUPS for col in GROUPS[group]]
    start = perf_counter()
    prep = preprocess(x3.loc[fit], target, 'categorical', columns)
    train('A_reproduction', x3, 'categorical', prep, perf_counter() - start)
    for family in config.FAMILIES:
        names = {role: f'{family}_{role}' for role in ['B', 'C', 'D', 'E']}
        if candidates is None:
            grid = {role: config.LAMBDAS for role in ['D', 'E']}
        else:
            grid = {role: [candidates[names[role]]] for role in ['D', 'E']}
        start = perf_counter()
        student = preprocess(x3.loc[fit], target, family)
        student_time = perf_counter() - start
        start = perf_counter()
        teacher = preprocess(x6.loc[fit], target, family)
        teacher_time = perf_counter() - start
        train(names['B'], x3, family, student, student_time)
        train(names['C'], x6, family, teacher, teacher_time)
        for role, history in [('D', x6), ('E', x3)]:
            start = perf_counter()
            q = oof(history.loc[fit], target, family, calibration.append(validation))
            oof_time = perf_counter() - start
            for lam in grid[role]:
                name = f'{names[role]}_{lam:.2f}'
                train(name, x3, family, student, student_time, q, lam, oof_time)
                if lam == 0:
                    np.testing.assert_allclose(
                        positive(models[name], x3.loc[validation]),
                        positive(models[names['B']], x3.loc[validation]), atol=1e-10, rtol=1e-10,
                    )
    return models, metadata, fit, calibration


def predict_all(models, x3, x6, ids):
    return {name: positive(model, (x6 if name.endswith('_C') else x3).loc[ids])
            for name, model in models.items()}


def invariance(frame, x3, x6, models, test, expected):
    maximum = {'X3': 0., 'X6': 0., 'probability': 0.}
    for factor in (.01, .1, .5, 2, 6, 10, 100):
        scaled = frame.astype({column: float for column in MONEY})
        scaled[list(MONEY)] *= factor
        scaled3, scaled6, _ = histories(scaled.reset_index())
        for key, left, right in [('X3', x3, scaled3), ('X6', x6, scaled6)]:
            np.testing.assert_allclose(left, right, atol=1e-12, rtol=1e-12)
            maximum[key] = max(maximum[key], float(np.max(np.abs(left.to_numpy() - right.to_numpy()))))
        for name, scores in predict_all(models, scaled3, scaled6, test).items():
            np.testing.assert_allclose(scores, expected[name], atol=1e-12, rtol=1e-12)
            np.testing.assert_array_equal(scores >= .5, expected[name] >= .5)
            maximum['probability'] = max(maximum['probability'], float(np.max(np.abs(scores - expected[name]))))
    return maximum


def main():
    from .report import charts, write_report, table

    start = perf_counter()
    frame, x3, x6, y, development, test = load()
    no_delay = x3['meses_com_atraso'].eq(0)
    results = config.ROOT / 'results'
    artifacts = config.ROOT / 'artifacts'
    results.mkdir(exist_ok=True)
    artifacts.mkdir(exist_ok=True)
    folds, fold_metadata, predictions = [], [], []
    for k, (pool, validation) in enumerate(partitions(y.loc[development]), 1):
        disjoint(pool, validation, test)
        models, info, fit, calibration = fit_partition(x3, x6, y, pool, validation)
        probabilities = predict_all(models, x3, x6, validation)
        for name, p in probabilities.items():
            for scenario, scores in cohort_metrics(y.loc[validation], p, no_delay.loc[validation]).items():
                folds.append({'fold': k, 'model': name, 'scenario': scenario,
                              'fit_seconds': info[name]['fit_seconds'], **scores})
        fold_metadata.append({'fold': k, 'fit_rows': len(fit), 'calibration_rows': len(calibration),
                              'models': info})
        predictions.append(pd.DataFrame(probabilities, index=validation).assign(
            partition='development', fold=k, target=y.loc[validation], no_delay=no_delay.loc[validation],
        ))
        print(f'Fold de desenvolvimento {k}/5 concluído', flush=True)

    summary = fold_summary(folds)
    choice = {}
    for family in config.FAMILIES:
        for role in ['D', 'E']:
            prefix = f'{family}_{role}'
            choice[prefix] = max(config.LAMBDAS, key=lambda lam: (
                summary.loc[(f'{prefix}_{lam:.2f}', 'geral'), ('average_precision', 'mean')], -lam,
            ))
    print(f'Grade selecionada no desenvolvimento: {choice}', flush=True)
    models, metadata, fit, calibration = fit_partition(x3, x6, y, development, test, choice)
    models['A_current'] = joblib.load(ARTIFACT)
    probabilities = predict_all(models, x3, x6, test)
    historical = json.loads(METRICS.read_text())
    scores = {name: cohort_metrics(y.loc[test], p, no_delay.loc[test])
              for name, p in probabilities.items()}
    for scenario, expected in [('geral', historical['models']['naive_bayes']),
                               ('sem_atrasos', historical['no_delay']['models']['naive_bayes'])]:
        np.testing.assert_allclose(scores['A_current'][scenario]['average_precision'],
                                   expected['average_precision'], atol=1e-12)
    evidence = invariance(frame, x3, x6, models, test, probabilities)

    comparisons = []
    for family in config.FAMILIES:
        b = f'{family}_B'
        d = f'{family}_D_{choice[f"{family}_D"]:.2f}'
        e = f'{family}_E_{choice[f"{family}_E"]:.2f}'
        comparisons.extend([(f'{family}_C', b), (d, b), (e, b), (d, e),
                            (b, 'A_current'), (d, 'A_current'), (e, 'A_current')])
    comparisons.append(('A_reproduction', 'A_current'))
    intervals = []
    for scenario, ids in [('geral', test), ('sem_atrasos', test[no_delay.loc[test]])]:
        positions = test.get_indexer(ids)
        subset = {name: p[positions] for name, p in probabilities.items()}
        intervals.extend({'scenario': scenario, **row} for row in paired(y.loc[ids], subset, comparisons))
        print(f'Bootstrap concluído para {scenario}', flush=True)

    names = {'B': 'student_baseline', 'C': 'teacher_6m',
             'D': 'distilled_student_6m', 'E': 'distilled_student_3m'}
    for name, model in models.items():
        if name.startswith('A_'):
            continue
        family, role, *_ = name.split('_')
        suffix = '' if family == 'categorical' else '_gaussian'
        joblib.dump(model, artifacts / f'{names[role]}{suffix}.joblib')
    predictions.append(pd.DataFrame(probabilities, index=test).assign(
        partition='historical_test', fold=0, target=y.loc[test], no_delay=no_delay.loc[test],
    ))
    pd.concat(predictions).rename_axis('ID').to_csv(results / 'predictions.csv')
    pd.DataFrame(folds).to_csv(results / 'folds.csv', index=False)
    pd.DataFrame(intervals).to_csv(results / 'comparisons.csv', index=False)
    summary.to_csv(results / 'development_summary.csv')
    charts(results / 'charts', scores, summary, y.loc[test], probabilities, no_delay.loc[test])
    training_no_delay = y.loc[development][no_delay.loc[development]]
    fit_no_delay = y.loc[fit][no_delay.loc[fit]]
    output = {
        'dataset_sha256': fingerprint(DATA),
        'reference_sha256': {path.name: fingerprint(path) for path in (ARTIFACT, METRICS)},
        'environment': {'python': platform.python_version(), **{
            pkg: version(pkg) for pkg in ('numpy', 'pandas', 'scikit-learn', 'scipy', 'plotly', 'joblib')
        }},
        'config': {name: getattr(config, name) for name in (
            'SEED', 'N_FOLDS', 'CALIBRATION_FRACTION', 'LAMBDAS', 'FAMILIES',
            'AP_GAIN', 'BOOTSTRAP', 'N_BINS', 'ALPHA', 'VAR_SMOOTHING', 'REFERENCE_GROUPS',
        )},
        'selection': choice, 'final_models': metadata, 'fold_models': fold_metadata,
        'fit_rows': len(fit), 'calibration_rows': len(calibration),
        'training_no_delay': {'n': len(training_no_delay), 'defaults': int(training_no_delay.sum()),
                              'prevalence': float(training_no_delay.mean()),
                              'fit_n': len(fit_no_delay), 'fit_defaults': int(fit_no_delay.sum()),
                              'fit_prevalence': float(fit_no_delay.mean())},
        'historical_reference': {'selection': historical['selected']['naive_bayes'],
                                 'general': historical['models']['naive_bayes'],
                                 'no_delay': historical['no_delay']['models']['naive_bayes']},
        'test': scores, 'comparisons': intervals, 'currency_max_absolute_difference': evidence,
        'elapsed_seconds': perf_counter() - start,
    }
    (results / 'metrics.json').write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    write_report(results / 'report.md', output, summary)
    print(table(scores))
    print(f"Tempo total {output['elapsed_seconds']:.1f} s | {results}")


if __name__ == '__main__':
    main()
