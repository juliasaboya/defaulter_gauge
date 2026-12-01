"""Indicadores de abril a setembro com as mesmas regras monetárias do X3."""
import numpy as np
import pandas as pd

from defaulter_gauge.features import RATIO_CAP, _change, _ratio

MONTHS = range(1, 7)
BILLS = tuple(f'BILL_AMT{i}' for i in range(6, 0, -1))
PAYMENTS = tuple(f'PAY_AMT{i}' for i in range(6, 0, -1))
STATUS = ('PAY_6', 'PAY_5', 'PAY_4', 'PAY_3', 'PAY_2', 'PAY_0')
MONEY = ('LIMIT_BAL', *BILLS, *PAYMENTS)


def indicators6(frame):
    raw = frame.loc[:, [*MONEY, *STATUS]].astype(float)
    limit = raw[['LIMIT_BAL']].to_numpy()
    bills = raw.loc[:, BILLS].to_numpy()
    payments = raw.loc[:, PAYMENTS].to_numpy()
    status = raw.loc[:, STATUS].to_numpy()
    if (not np.isfinite(raw).all().all() or (limit <= 0).any()
            or (payments < 0).any() or not np.isin(status, np.arange(-2, 10)).all()):
        raise ValueError('Histórico de seis meses inválido.')

    usage = _ratio(bills, limit)
    paid = _ratio(payments, limit)
    coverage = _ratio(payments[:, 1:], bills[:, :-1])
    debt = bills[:, :-1] > 0
    count = debt.sum(axis=1)
    mean = _ratio(coverage.sum(axis=1), count)
    residuals = np.where(debt, (coverage - mean[:, None]) ** 2, 0)
    std = np.sqrt(_ratio(residuals.sum(axis=1), count, cap=RATIO_CAP ** 2))
    pressure = usage[:, :-1] - paid[:, 1:]
    overdue = status > 0
    longest = streak = np.zeros(len(raw), dtype=int)
    for month in overdue.T:
        streak = np.where(month, streak + 1, 0)
        longest = np.maximum(longest, streak)

    groups = {
        'utilizacao': {
            **{f'utilizacao_{m}': usage[:, m - 1] for m in MONTHS},
            'utilizacao_media': usage.mean(axis=1),
            'utilizacao_maxima': usage.max(axis=1),
            'utilizacao_desvio': usage.std(axis=1),
            'utilizacao_tendencia': (usage[:, -1] - usage[:, 0]) / 5,
        },
        'pagamento': {
            **{f'pagamento_limite_{m}': paid[:, m - 1] for m in MONTHS},
            **{f'cobertura_fatura_{m}': np.where(debt[:, m - 1], coverage[:, m - 1], -1)
               for m in range(1, 6)},
            'cobertura_media': np.where(count > 0, mean, -1),
            'cobertura_desvio': std,
            'pagamento_limite_media': paid.mean(axis=1),
            'pagamento_limite_desvio': paid.std(axis=1),
            'pagamento_limite_tendencia': (paid[:, -1] - paid[:, 0]) / 5,
        },
        'evolucao': {
            **{f'variacao_{name}_{m}{m + 1}': change[:, m - 1]
               for name, change in [('fatura', _change(bills)), ('pagamento', _change(payments))]
               for m in range(1, 6)},
            'pressao_financeira_tendencia': (pressure[:, -1] - pressure[:, 0]) / 4,
        },
        'atrasos': {
            **{f'atraso_{m}': status[:, m - 1].clip(min=0) for m in MONTHS},
            'meses_com_atraso': overdue.sum(axis=1),
            'frequencia_atraso': overdue.mean(axis=1),
            'maior_sequencia_atraso': longest,
            'atraso_recente': overdue[:, -1].astype(int),
        },
    }
    return pd.DataFrame(
        {key: value for group in groups.values() for key, value in group.items()},
        index=raw.index,
    ).round(12)
