import joblib
import numpy as np
import pandas as pd
import pytest

from defaulter_gauge.data import DATA, INPUTS
from defaulter_gauge.model import features

from experiments.knowledge_distillation import teacher
from experiments.knowledge_distillation.data import disjoint, histories, split
from experiments.knowledge_distillation.features import BILLS, MONEY, PAYMENTS, STATUS, indicators6
from experiments.knowledge_distillation.student import calibrate, fit_nb, positive, preprocess, weights


@pytest.fixture(scope='module')
def records():
    return pd.read_csv(DATA, nrows=500)


def test_mapping_and_alignment(records):
    frame = records.iloc[:1].copy()
    frame['LIMIT_BAL'] = 1000
    frame[list(BILLS)] = [[100, 200, -300, 400, 500, 600]]
    frame[list(PAYMENTS)] = [[10, 20, 30, 40, 50, 60]]
    frame[list(STATUS)] = [[1, 2, 0, 3, 4, 5]]
    x3, x6, y = histories(frame)
    assert x3.index.equals(x6.index) and x6.index.equals(y.index)
    assert list(y.index) == frame.ID.tolist()
    assert 'ID' not in x3 and 'ID' not in x6
    np.testing.assert_allclose(x6[[f'utilizacao_{i}' for i in range(1, 7)]].iloc[0],
                               [.1, .2, -.3, .4, .5, .6])
    np.testing.assert_allclose(x6[[f'pagamento_limite_{i}' for i in range(1, 7)]].iloc[0],
                               [.01, .02, .03, .04, .05, .06])
    np.testing.assert_array_equal(x6[[f'atraso_{i}' for i in range(1, 7)]].iloc[0],
                                  [1, 2, 0, 3, 4, 5])
    assert x6['cobertura_fatura_1'].iloc[0] == .2
    assert x6['cobertura_fatura_3'].iloc[0] == -1
    assert x6['maior_sequencia_atraso'].iloc[0] == 3


def test_overlap_and_oof(records, monkeypatch):
    _, x6, y = histories(records)
    fit, excluded = split(y, .2, 42)
    with pytest.raises(ValueError, match='sobrepostos'):
        disjoint(fit, fit[:1])
    calibrate_model = teacher.calibrate
    fit_proc = teacher.preprocess
    predict = teacher.positive
    observed = {}

    def train(x, *args):
        observed['fit'] = x.index
        return fit_proc(x, *args)

    def calibrate_spy(model, x, labels):
        observed['calibration'] = x.index
        return calibrate_model(model, x, labels)

    def pred(model, x):
        disjoint(observed['fit'], observed['calibration'], x.index, excluded)
        return predict(model, x)

    monkeypatch.setattr(teacher, 'preprocess', train)
    monkeypatch.setattr(teacher, 'calibrate', calibrate_spy)
    monkeypatch.setattr(teacher, 'positive', pred)
    q = teacher.oof(x6.loc[fit], y.loc[fit], 'categorical', excluded)
    assert q.index.equals(fit) and q.between(0, 1).all()
    with pytest.raises(ValueError, match='sobrepostos'):
        teacher.oof(x6.loc[fit], y.loc[fit], 'categorical', fit[:1])


def test_soft_targets_and_class_order():
    y = pd.Series([1, 0], index=[10, 11])
    q = pd.Series([.7, .4], index=y.index)
    contribution = weights(y, q, .5)
    np.testing.assert_allclose(contribution, [[.15, .8], [.85, .2]])
    np.testing.assert_allclose(contribution.sum(axis=0), 1)
    with pytest.raises(ValueError):
        weights(y, q.iloc[::-1], .5)

    class ReverseClasses:
        classes_ = np.array([1, 0])

        def predict_proba(self, x):
            return np.array([[.7, .3]])

    np.testing.assert_array_equal(positive(ReverseClasses(), None), [.7])


@pytest.mark.parametrize('family', ['categorical', 'gaussian'])
def test_zero_weight_and_independent_persistence(records, family, tmp_path):
    x3, x6, y = histories(records)
    fit, cal = split(y, .2, 42)
    q = teacher.oof(x6.loc[fit], y.loc[fit], family, cal)
    prep = preprocess(x3.loc[fit], y.loc[fit], family)
    hard = fit_nb(prep, x3.loc[fit], y.loc[fit], family)
    zero = fit_nb(prep, x3.loc[fit], y.loc[fit], family, q, 0)
    np.testing.assert_allclose(positive(hard, x3.loc[cal]), positive(zero, x3.loc[cal]), atol=1e-10)
    model = fit_nb(prep, x3.loc[fit], y.loc[fit], family, q, .5)
    model = calibrate(model, x3.loc[cal], y.loc[cal])
    path = tmp_path / 'student.joblib'
    joblib.dump(model, path)
    del model, q, x6
    student = joblib.load(path)
    raw = records.set_index('ID').loc[cal, INPUTS]
    p = positive(student, features(raw))
    np.testing.assert_array_equal(p, positive(student, x3.loc[cal]))
    assert np.isfinite(p).all()
    scaled = raw.astype({col: float for col in raw.columns if col in MONEY})
    cols = list(set(MONEY).intersection(raw.columns))
    scaled[cols] *= .01
    np.testing.assert_allclose(p, positive(student, features(scaled)), atol=1e-12)


@pytest.mark.parametrize('factor', [.01, .1, 2, 100])
def test_x6_scale(records, factor):
    scaled = records.astype({col: float for col in MONEY})
    scaled[list(MONEY)] *= factor
    np.testing.assert_allclose(indicators6(records), indicators6(scaled), atol=1e-12)
