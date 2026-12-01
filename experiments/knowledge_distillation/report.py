"""Relatório e gráficos calculados a partir das previsões da execução."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

from .config import FAMILIES, LAMBDAS, AP_GAIN


def table(scores):
    keys = ('n', 'defaults', 'prevalence', 'average_precision', 'roc_auc', 'brier',
            'accuracy', 'balanced_accuracy', 'precision', 'recall', 'f1')
    lines = [
        '| Modelo | Cenário | N | Inad. | Prev. | AP | ROC-AUC | Brier | Acurácia | Acc. bal. | Precisão | Recall | F1 |',
        '|---|---|' + '---:|' * len(keys),
    ]
    for name, scenarios in scores.items():
        for scenario, metrics in scenarios.items():
            values = ' | '.join(str(metrics[k]) if k in keys[:2] else f'{metrics[k]:.4f}' for k in keys)
            lines.append(f'| {name} | {scenario} | {values} |')
    return '\n'.join(lines)


def charts(path, scores, summary, y, probabilities, no_delay):
    path.mkdir(exist_ok=True)

    def save(name, fig, title, **layout):
        fig.update_layout(title=title, template='plotly_white', **layout)
        fig.write_html(path / f'{name}.html', include_plotlyjs='directory')

    for metric, label in [('average_precision', 'Average Precision'), ('roc_auc', 'ROC-AUC'),
                          ('brier', 'Brier Score')]:
        fig = go.Figure()
        for subset in ('geral', 'sem_atrasos'):
            fig.add_bar(x=list(scores), y=[s[subset][metric] for s in scores.values()], name=subset)
        save(metric, fig, f'{label} no teste histórico', barmode='group', yaxis_title=label)

    fig = go.Figure()
    for subset in ('geral', 'sem_atrasos'):
        for family in FAMILIES:
            for role in ('D', 'E'):
                rows = [summary.loc[(f'{family}_{role}_{lam:.2f}', subset), 'average_precision']
                        for lam in LAMBDAS]
                fig.add_scatter(x=LAMBDAS, y=[row['mean'] for row in rows], mode='lines+markers',
                                error_y={'array': [row['std'] for row in rows]},
                                name=f'{family} {role} {subset}',
                                visible=True if subset == 'geral' else 'legendonly')
    save('lambda', fig, 'Average Precision por λ no desenvolvimento',
         xaxis_title='λ', yaxis_title='Average Precision')

    for subset, mask in [('geral', np.ones(len(y), dtype=bool)), ('sem_atrasos', no_delay.to_numpy())]:
        labels = y[mask]
        pr, calibration = go.Figure(), go.Figure()
        pr.add_hline(y=labels.mean(), line_dash='dash')
        calibration.add_scatter(x=[0, 1], y=[0, 1], mode='lines', name='Calibração ideal')
        for name, p in probabilities.items():
            precision, recall, _ = precision_recall_curve(labels, p[mask])
            observed, predicted = calibration_curve(labels, p[mask], n_bins=10, strategy='quantile')
            pr.add_scatter(x=recall, y=precision, mode='lines', name=name)
            calibration.add_scatter(x=predicted, y=observed, mode='lines+markers', name=name)
        save(f'precision_recall_{subset}', pr, f'Precisão e recall · {subset}',
             xaxis_title='Recall', yaxis_title='Precisão')
        save(f'calibration_{subset}', calibration, f'Calibração por quantis · {subset}',
             xaxis_title='Probabilidade média', yaxis_title='Fração observada')
        names = list(scores)
        nrows = (len(names) + 2) // 3
        fig = make_subplots(rows=nrows, cols=3, subplot_titles=names)
        for i, name in enumerate(names):
            counts = scores[name][subset]['confusion_matrix']
            fig.add_trace(go.Heatmap(z=counts, text=counts, texttemplate='%{text}', showscale=False,
                                     x=['Prev. 0', 'Prev. 1'], y=['Real 0', 'Real 1']),
                          row=i // 3 + 1, col=i % 3 + 1)
        save(f'confusion_{subset}', fig, f'Matrizes de confusão · {subset} · limiar 0,5',
             height=290 * nrows)


def write_report(path, output, summary):
    scores, picks = output['test'], output['selection']
    cohort = output['training_no_delay']
    models = output['final_models']

    def best(keys):
        return max(keys, key=lambda k: summary.loc[(k, 'geral'), ('average_precision', 'mean')])

    def contrast(candidate, control, scenario='geral'):
        return next(r for r in output['comparisons'] if
                    (r['candidate'], r['control'], r['scenario'], r['metric'])
                    == (candidate, control, scenario, 'average_precision'))

    def delta(r):
        return f"ΔAP {r['delta']:+.4f} (IC 95% [{r['low']:+.4f}, {r['high']:+.4f}])"

    def direction(r):
        if r['low'] > 0:
            return 'O intervalo favorece o candidato.'
        if r['high'] < 0:
            return 'O intervalo favorece o controle.'
        return 'O intervalo inclui zero.'

    b, c = 'categorical_B', 'categorical_C'
    d, e = (f'categorical_{role}_{picks[f"categorical_{role}"]:.2f}' for role in ('D', 'E'))
    gain, privileged, extra = contrast(d, b), contrast(d, e), contrast(c, b)
    if gain['delta'] >= AP_GAIN and gain['low'] > 0:
        status = 'sustentada para melhora preditiva no protocolo primário, com incerteza na magnitude'
    elif gain['high'] < AP_GAIN:
        status = 'não sustentada para o ganho prático predefinido'
    else:
        status = 'inconclusiva para o ganho prático predefinido'

    folds = pd.read_csv(path.parent / 'folds.csv')
    general = folds[folds.scenario == 'geral'].pivot(
        index='fold', columns='model', values='average_precision',
    )
    fold_table = [
        '| Fold | C − B | D − B | D − E | D − E com λ de D |',
        '|---:|---:|---:|---:|---:|',
    ]
    same_lambda_e = d.replace('_D_', '_E_')
    for fold, row in general.iterrows():
        fold_table.append(f'| {fold} | {row[c] - row[b]:+.4f} | {row[d] - row[b]:+.4f} | '
                          f'{row[d] - row[e]:+.4f} | {row[d] - row[same_lambda_e]:+.4f} |')
    positive_rows = [
        '| Família | Origem do professor | Melhor λ positivo | AP geral média | ΔAP sobre B | Folds com ganho | ΔAP sem atrasos |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    delayed = folds[folds.scenario == 'sem_atrasos'].pivot(
        index='fold', columns='model', values='average_precision',
    )
    for family in FAMILIES:
        control = f'{family}_B'
        for role, source in [('D', '6 meses'), ('E', '3 meses')]:
            chosen = best(f'{family}_{role}_{lam:.2f}' for lam in LAMBDAS if lam > 0)
            diff = general[chosen] - general[control]
            preventive = delayed[chosen] - delayed[control]
            positive_rows.append(
                f"| {family} | {source} | {chosen.rsplit('_', 1)[1]} | "
                f"{general[chosen].mean():.4f} | {diff.mean():+.4f} | "
                f"{int((diff > 0).sum())}/5 | {preventive.mean():+.4f} |"
            )
    zero_note = (
        'A seleção escolheu λ = 0 em todos os alunos D e E. Nessa condição, o professor '
        'tem peso zero e os alunos finalistas reproduzem B. Os contrastes do teste entre '
        'B, D e E refletem essa equivalência. A grade com λ positivo no desenvolvimento '
        'é a evidência sobre a transferência efetiva. Os arquivos dos alunos D/E '
        'correspondem aos finalistas selecionados.'
        if all(lam == 0 for lam in picks.values()) else
        'A tabela abaixo também apresenta a melhor intensidade positiva por família e professor.'
    )
    md = [
        '# POC de destilação com Naive Bayes',
        f'O resultado primário foi {delta(gain)}. A hipótese foi **{status}**.',
        '## Contexto, hipótese e arquitetura',
        'A POC prevê inadimplência no mês seguinte para clientes de cartão de Taiwan em 2005. '
        'H0 propõe ausência de melhora no aluno com três meses ao destilar um professor com seis meses. '
        'H1 propõe melhora. Definimos +0,01 de Average Precision como referência inicial de relevância prática.',
        'X3 usa julho a setembro e preserva a transformação vigente. X6 usa abril a setembro e estende '
        'os grupos de utilização, pagamento, evolução e atrasos. Valores monetários são tratados como '
        'razões limitadas, com cobertura da fatura anterior pelo pagamento seguinte. Exposição sem '
        'saldo devedor tem cobertura marcada como −1. Os atrasos positivos determinam frequência, '
        'gravidade e maior sequência. A chave ID verifica alinhamento e partições. O CSV local passou '
        'pela validação de esquema, IDs 1–30.000, valores finitos e contagens por classe. '
        'O SHA-256 identifica a cópia utilizada. [UCI Default of Credit Card Clients](https://doi.org/10.24432/C55S3H)',
        'O professor produz a probabilidade positiva qᵢ fora do fold do cliente. O aluno combina '
        'o rótulo real yᵢ e qᵢ com tᵢ = (1 − λ)yᵢ + λqᵢ. Após a transformação, '
        'cada cliente contribui no ajuste do classificador com uma cópia por classe, '
        'ponderadas por 1 − tᵢ e tᵢ via sample_weight. Os pesos somam 1. '
        'Na inferência, o aluno exige somente indicadores X3 e aplica seu próprio pipeline e sigmoide.',
        '## Protocolo',
        'Divisão original estratificada 80/20 com seed 42. Cada um dos cinco folds externos do '
        'desenvolvimento reserva a validação e subdivide o treino em ajuste (80%) e calibração (20%). '
        'Os professores OOF usam cinco folds dentro do ajuste, com sigmoide calibrada em uma '
        'reserva de 20% dos quatro folds internos de treino. Os conjuntos de ajuste do professor, '
        'calibração interna, alvo OOF, calibração externa e validação externa têm IDs disjuntos. '
        'As sigmoides finais usam os mesmos clientes e seus rótulos reais. '
        'A seleção de configuração usa AP média geral no desenvolvimento, com desempate pelo menor λ. '
        'Os finalistas e os controles compartilham o teste histórico de 6.000 clientes, já utilizado pelo projeto.',
        'O CategoricalNB é a análise primária e usa α=0,5, 10 categorias mínimas e até 10 bins por '
        'quantis, com níveis fixos para gravidade de atraso, cortes entre níveis para outras variáveis '
        'de baixa cardinalidade e tratamento de empates. O GaussianNB é complementar e usa StandardScaler '
        'e var_smoothing=1e−9. A seleção por teste F usa rótulos reais e elimina redundâncias com Spearman '
        'absoluto ≥0,85 dentro de qualquer classe. Ambos testam λ ∈ {0, 0,25, 0,50, 0,75, 1}. '
        'O limiar de classificação é 0,5.',
        'A vigente usa CategoricalNB com utilização e atrasos. Seu treinamento selecionou entre 90 '
        'configurações por AP, ROC-AUC e Brier. A sigmoide histórica usa previsões OOF de cinco folds '
        'e o classificador é reajustado sobre todo o desenvolvimento. A reprodução usa os mesmos '
        'grupos e hiperparâmetros e a calibração reservada da POC. B é o aluno convencional, C é '
        'o professor de seis meses, D destila C e E destila um professor com três meses.',
        'Indicadores vigentes — ' + ', '.join(output['historical_reference']['selection']['features']) + '.',
        '## Teste histórico',
        table(scores),
        f"A coorte sem atrasos usa ausência de status positivo nos três meses recentes. No desenvolvimento, "
        f"foram {cohort['defaults']}/{cohort['n']} inadimplentes ({cohort['prevalence']:.2%}). "
        f"No ajuste final, foram {cohort['fit_defaults']}/{cohort['fit_n']} ({cohort['fit_prevalence']:.2%}).",
        '## Configurações selecionadas e estabilidade',
        '| Modelo | λ | AP geral no desenvolvimento (média ± DP) | AP sem atrasos (média ± DP) | Tempo final (s) |\n'
        '|---|---:|---:|---:|---:|\n' + '\n'.join(
            f"| {name} | {meta['lambda'] if meta['lambda'] is not None else '—'} | "
            + ' | '.join(
                f"{summary.loc[(name, subset), ('average_precision', 'mean')]:.4f} ± "
                f"{summary.loc[(name, subset), ('average_precision', 'std')]:.4f}"
                for subset in ('geral', 'sem_atrasos'))
            + f" | {meta['fit_seconds']:.2f} |" for name, meta in models.items()
        ),
        'Os tempos incluem pré-processamento, ajuste e calibração. Para D/E incluem também '
        'a geração OOF, reaproveitada entre valores de λ. '
        '[Resultados por fold](folds.csv) · [Médias e desvios da grade](development_summary.csv) · '
        '[Previsões por ID](predictions.csv)',
        '### Destilação com λ positivo no desenvolvimento',
        zero_note,
        '\n'.join(positive_rows),
        '### Diferenças pareadas de AP geral por fold em CategoricalNB',
        '\n'.join(fold_table),
        '### Indicadores no ajuste final',
        '\n'.join(f"- **{name}** — " + ', '.join(meta['features']) for name, meta in models.items()),
        '## Comparações pareadas',
        'As diferenças são candidato menos controle. O IC percentil de 95% usa 2.000 reamostragens '
        'pareadas de clientes com seed 42. Os intervalos sobre previsões fixas representam '
        'incerteza amostral da avaliação e capturam apenas parte da variabilidade do processo. '
        'Os cinco folds compartilham exemplos de treinamento. Os intervalos individuais dos '
        'contrastes exploratórios não corrigem multiplicidade.',
        '| Cenário | Candidato | Controle | ΔAP | ΔAP relativa | IC 95% |\n'
        '|---|---|---|---:|---:|---|\n' + '\n'.join(
            f"| {r['scenario']} | {r['candidate']} | {r['control']} | {r['delta']:+.4f} | "
            f"{r['relative']:+.1%} | [{r['low']:+.4f}, {r['high']:+.4f}] |"
            for r in output['comparisons'] if r['metric'] == 'average_precision'),
        'Os [contrastes completos](comparisons.csv) incluem ROC-AUC, Brier, Recall e F1.',
        '## Gráficos',
        ' · '.join(f'[{p.stem}](charts/{p.name})' for p in sorted((path.parent / 'charts').glob('*.html'))),
        '## Conclusões',
        f'1. O valor preditivo adicional em CategoricalNB é medido por C − B, {delta(extra)}. {direction(extra)}\n'
        f'2. A transferência ponderada foi executada, com D − B de {delta(gain)}. A diferença de '
        f'Brier foi {scores[d]["geral"]["brier"] - scores[b]["geral"]["brier"]:+.4f}.\n'
        f'3. O contraste D − E deu {delta(privileged)}. '
        + ('Ambos selecionaram λ = 0. O teste não estima o efeito específico de meses adicionais '
           'na transferência positiva. ' if picks['categorical_D'] == picks['categorical_E'] == 0
           else direction(privileged) + ' ')
        + f'Os λ foram escolhidos separadamente. A grade também permite comparações com λ igual.\n'
        f'4. A hipótese foi **{status}**. Na coorte sem atrasos, D − B teve '
        f'{delta(contrast(d, b, "sem_atrasos"))}.\n'
        f'5. A recomendação é manter a POC isolada. D contra o vigente teve '
        f'{delta(contrast(d, "A_current"))}. A decisão de integrar exige evidência de utilidade operacional '
        'e revalidação em uma população mais recente.',
        f'O melhor professor por AP média no desenvolvimento foi **{best(f"{f}_C" for f in FAMILIES)}**. '
        f'O melhor candidato D foi **{best(k for k in models if "_D_" in k)}**. '
        'Quando λ = 0, o candidato corresponde ao ajuste supervisionado convencional.',
        f'A reprodução de A teve {delta(contrast("A_reproduction", "A_current"))} contra A vigente. '
        'A configuração nominal é a mesma, com protocolos de ajuste e calibração distintos. '
        'Essa diferença contextualiza o efeito do protocolo e não mede destilação.',
        '## Limitações e reprodução',
        'A base cobre clientes de um único país em 2005. O teste histórico teve uso prévio e a grade '
        'é pequena. Uma eventual diferença em C − B descreve o valor do histórico sob os indicadores '
        'e estimadores avaliados. A máscara sem atraso conserva a mesma definição para todos os modelos.',
        f"Sete fatores monetários foram testados sobre 30.000 históricos, com previsões finais "
        f"verificadas no teste. Diferenças máximas {output['currency_max_absolute_difference']}. "
        f"As classificações foram preservadas. Tempo total {output['elapsed_seconds']:.1f} s.",
        '[Métricas, configuração e seleção por fold](metrics.json) · [Reprodução](../README.md)',
    ]
    path.write_text('\n\n'.join(md) + '\n', encoding='utf-8')
