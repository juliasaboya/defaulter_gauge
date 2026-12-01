"""Cross-fitting estratificado com sigmoide ajustada dentro do treino interno."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .config import CALIBRATION_FRACTION, N_FOLDS, SEED
from .data import disjoint, split
from .student import calibrate, fit_nb, positive, preprocess


def partitions(y, seed=SEED):
    splitter = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
    for fit, val in splitter.split(y, y):
        fit_ids, val_ids = y.index[fit], y.index[val]
        disjoint(fit_ids, val_ids)
        yield fit_ids, val_ids


def oof(x, y, family, excluded):
    if not x.index.equals(y.index):
        raise ValueError('Histórico e alvo do professor desalinhados.')
    disjoint(y.index, excluded)
    predictions = pd.Series(np.nan, index=y.index)
    for fold, (internal, target) in enumerate(partitions(y)):
        fit, calibration = split(y.loc[internal], CALIBRATION_FRACTION, SEED + fold)
        disjoint(fit, calibration, target, excluded)
        prep = preprocess(x.loc[fit], y.loc[fit], family)
        model = fit_nb(prep, x.loc[fit], y.loc[fit], family)
        model = calibrate(model, x.loc[calibration], y.loc[calibration])
        if predictions.loc[target].notna().any():
            raise ValueError('Cliente recebeu mais de uma previsão OOF.')
        predictions.loc[target] = positive(model, x.loc[target])
    if predictions.isna().any():
        raise ValueError('Cliente sem previsão OOF.')
    return predictions
