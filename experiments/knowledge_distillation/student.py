"""A ponderação afeta somente o ajuste do Naive Bayes."""
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from defaulter_gauge.estimators import IndicatorBins, SelectIndicators

from .config import ALPHA, N_BINS, VAR_SMOOTHING


class HistoryBins(IndicatorBins):
    def fit(self, X, y=None):
        super().fit(X, y)
        for index, name in enumerate(X):
            if name in {'atraso_4', 'atraso_5', 'atraso_6'}:
                self.edges_[index] = np.arange(9) + .5
        return self


def positive(model, x):
    classes = np.flatnonzero(model.classes_ == 1)
    if len(classes) != 1:
        raise ValueError('Classe positiva ausente ou ambígua.')
    p = model.predict_proba(x)[:, classes[0]]
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Probabilidades inválidas.')
    return p


def weights(y, q, lam):
    if not y.index.equals(q.index) or not 0 <= lam <= 1:
        raise ValueError('Alvos desalinhados ou intensidade inválida.')
    if not np.isin(y, [0, 1]).all() or not np.isfinite(q).all() or not q.between(0, 1).all():
        raise ValueError('Rótulos ou probabilidades inválidos.')
    t = (1 - lam) * y.to_numpy() + lam * q.to_numpy()
    result = np.stack((1 - t, t))
    np.testing.assert_allclose(result.sum(axis=0), 1)
    return result


def preprocess(x, y, family, columns=None):
    transform = HistoryBins(N_BINS) if family == 'categorical' else StandardScaler()
    return Pipeline([
        ('select', SelectIndicators(list(x.columns) if columns is None else columns)),
        ('transform', transform),
    ]).fit(x, y)


def fit_nb(preprocessor, x, y, family, q=None, lam=0):
    classifier = (CategoricalNB(alpha=ALPHA, min_categories=10)
                  if family == 'categorical' else GaussianNB(var_smoothing=VAR_SMOOTHING))
    z = preprocessor.transform(x)
    if q is None:
        classifier.fit(z, y)
    else:
        contribution = weights(y, q, lam)
        classifier.fit(np.concatenate((z, z)), np.repeat([0, 1], len(y)),
                       sample_weight=contribution.ravel())
    return Pipeline([*preprocessor.steps, ('nb', classifier)])


def calibrate(model, x, y):
    return CalibratedClassifierCV(
        FrozenEstimator(model), method='sigmoid', ensemble=False,
    ).fit(x, y)
