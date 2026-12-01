"""IDs servem de chave para auditoria, sem entrada no estimador."""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

from defaulter_gauge.data import DATA, TARGET, validate
from defaulter_gauge.model import features

from .config import SEED
from .features import indicators6


def histories(frame):
    keyed = frame.set_index('ID')
    if not keyed.index.is_unique:
        raise ValueError('IDs duplicados no histórico.')
    x3, x6, y = features(keyed), indicators6(keyed), keyed[TARGET]
    if not x3.index.equals(y.index) or not x6.index.equals(y.index):
        raise ValueError('Históricos e rótulos desalinhados.')
    return x3, x6, y


def load():
    frame = validate(pd.read_csv(DATA))
    if (not np.isfinite(frame).all().all()
            or not np.array_equal(np.sort(frame.ID), np.arange(1, 30_001))):
        raise ValueError('Valores não finitos ou sequência de IDs inesperada.')
    x3, x6, y = histories(frame)
    development, test = split(y, .20, SEED)
    return frame.set_index('ID'), x3, x6, y, development, test


def disjoint(*partitions):
    for i, ids in enumerate(partitions):
        if not ids.is_unique or any(not ids.intersection(other).empty for other in partitions[:i]):
            raise ValueError('IDs duplicados ou sobrepostos nas partições.')


def split(y, fraction, seed):
    fit, holdout = train_test_split(y.index, stratify=y, test_size=fraction, random_state=seed)
    disjoint(fit, holdout)
    return fit, holdout
