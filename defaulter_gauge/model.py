"""Inferência sobre os indicadores comuns ao treinamento e ao formulário."""
import pandas as pd

from .data import BILLS, INPUTS, PAYMENTS, ROOT, STATUS, uci_history
from .features import indicators

ARTIFACT = ROOT / 'artifacts' / 'currency_model.joblib'
METRICS = ARTIFACT.with_name('currency_metrics.json')
LEGACY = ARTIFACT.parent / 'legacy'
THRESHOLD = 0.5


def features(frame: pd.DataFrame) -> pd.DataFrame:
    """
    1. `uci_history` ordenada e renomeia os últimos 3 meses
        2. em cima disso, indicators calcula os 4 grupos de indicadores financeiros
    
        retorna: 'DataFrame' de indicadores com uma linha por pessoa
    """
    return indicators(uci_history(frame))


def predict_history(model, history: pd.DataFrame) -> float:
    """"
    1. calcula indicadores
    2. chama model.predict_proba
    3. extrai [0,1] -> L=0 é o 1º cliente e C=1 é a classe do artefato vigente

    retorna: Uma probabilidade de inadimplência (float 0..<1)
"""
    return float(model.predict_proba(indicators(history))[0, 1])


def predict(model, values: dict) -> float:
    """"
    recebe: modelo treinado, dicionário com valores do cliente

    1. pega um cliente (uma linha do dataFrame)
    2. chama predict_history

    retorna: probabilidade de inadimplência DESSE cliente
"""
    return predict_history(model, uci_history(pd.DataFrame([values])))


def classify(probability):
    return probability >= THRESHOLD
