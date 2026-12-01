# POC de destilação com Naive Bayes

O resultado primário foi ΔAP +0.0000 (IC 95% [+0.0000, +0.0000]). A hipótese foi **não sustentada para o ganho prático predefinido**.

## Contexto, hipótese e arquitetura

A POC prevê inadimplência no mês seguinte para clientes de cartão de Taiwan em 2005. H0 propõe ausência de melhora no aluno com três meses ao destilar um professor com seis meses. H1 propõe melhora. Definimos +0,01 de Average Precision como referência inicial de relevância prática.

X3 usa julho a setembro e preserva a transformação vigente. X6 usa abril a setembro e estende os grupos de utilização, pagamento, evolução e atrasos. Valores monetários são tratados como razões limitadas, com cobertura da fatura anterior pelo pagamento seguinte. Exposição sem saldo devedor tem cobertura marcada como −1. Os atrasos positivos determinam frequência, gravidade e maior sequência. A chave ID verifica alinhamento e partições. O CSV local passou pela validação de esquema, IDs 1–30.000, valores finitos e contagens por classe. O SHA-256 identifica a cópia utilizada. [UCI Default of Credit Card Clients](https://doi.org/10.24432/C55S3H)

O professor produz a probabilidade positiva qᵢ fora do fold do cliente. O aluno combina o rótulo real yᵢ e qᵢ com tᵢ = (1 − λ)yᵢ + λqᵢ. Após a transformação, cada cliente contribui no ajuste do classificador com uma cópia por classe, ponderadas por 1 − tᵢ e tᵢ via sample_weight. Os pesos somam 1. Na inferência, o aluno exige somente indicadores X3 e aplica seu próprio pipeline e sigmoide.

## Protocolo

Divisão original estratificada 80/20 com seed 42. Cada um dos cinco folds externos do desenvolvimento reserva a validação e subdivide o treino em ajuste (80%) e calibração (20%). Os professores OOF usam cinco folds dentro do ajuste, com sigmoide calibrada em uma reserva de 20% dos quatro folds internos de treino. Os conjuntos de ajuste do professor, calibração interna, alvo OOF, calibração externa e validação externa têm IDs disjuntos. As sigmoides finais usam os mesmos clientes e seus rótulos reais. A seleção de configuração usa AP média geral no desenvolvimento, com desempate pelo menor λ. Os finalistas e os controles compartilham o teste histórico de 6.000 clientes, já utilizado pelo projeto.

O CategoricalNB é a análise primária e usa α=0,5, 10 categorias mínimas e até 10 bins por quantis, com níveis fixos para gravidade de atraso, cortes entre níveis para outras variáveis de baixa cardinalidade e tratamento de empates. O GaussianNB é complementar e usa StandardScaler e var_smoothing=1e−9. A seleção por teste F usa rótulos reais e elimina redundâncias com Spearman absoluto ≥0,85 dentro de qualquer classe. Ambos testam λ ∈ {0, 0,25, 0,50, 0,75, 1}. O limiar de classificação é 0,5.

A vigente usa CategoricalNB com utilização e atrasos. Seu treinamento selecionou entre 90 configurações por AP, ROC-AUC e Brier. A sigmoide histórica usa previsões OOF de cinco folds e o classificador é reajustado sobre todo o desenvolvimento. A reprodução usa os mesmos grupos e hiperparâmetros e a calibração reservada da POC. B é o aluno convencional, C é o professor de seis meses, D destila C e E destila um professor com três meses.

Indicadores vigentes — maior_sequencia_atraso, atraso_1, utilizacao_1, utilizacao_desvio, utilizacao_tendencia.

## Teste histórico

| Modelo | Cenário | N | Inad. | Prev. | AP | ROC-AUC | Brier | Acurácia | Acc. bal. | Precisão | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_reproduction | geral | 6000 | 1327 | 0.2212 | 0.4985 | 0.7418 | 0.1439 | 0.8040 | 0.6351 | 0.6033 | 0.3323 | 0.4286 |
| A_reproduction | sem_atrasos | 4361 | 564 | 0.1293 | 0.1635 | 0.5814 | 0.1121 | 0.8707 | 0.5000 | 0.0000 | 0.0000 | 0.0000 |
| categorical_B | geral | 6000 | 1327 | 0.2212 | 0.4661 | 0.7291 | 0.1503 | 0.7960 | 0.6095 | 0.5821 | 0.2751 | 0.3736 |
| categorical_B | sem_atrasos | 4361 | 564 | 0.1293 | 0.1870 | 0.5902 | 0.1130 | 0.8707 | 0.5000 | 0.0000 | 0.0000 | 0.0000 |
| categorical_C | geral | 6000 | 1327 | 0.2212 | 0.4902 | 0.7368 | 0.1495 | 0.8027 | 0.6332 | 0.5978 | 0.3293 | 0.4247 |
| categorical_C | sem_atrasos | 4361 | 564 | 0.1293 | 0.1954 | 0.5959 | 0.1146 | 0.8688 | 0.5065 | 0.3571 | 0.0177 | 0.0338 |
| categorical_D_0.00 | geral | 6000 | 1327 | 0.2212 | 0.4661 | 0.7291 | 0.1503 | 0.7960 | 0.6095 | 0.5821 | 0.2751 | 0.3736 |
| categorical_D_0.00 | sem_atrasos | 4361 | 564 | 0.1293 | 0.1870 | 0.5902 | 0.1130 | 0.8707 | 0.5000 | 0.0000 | 0.0000 | 0.0000 |
| categorical_E_0.00 | geral | 6000 | 1327 | 0.2212 | 0.4661 | 0.7291 | 0.1503 | 0.7960 | 0.6095 | 0.5821 | 0.2751 | 0.3736 |
| categorical_E_0.00 | sem_atrasos | 4361 | 564 | 0.1293 | 0.1870 | 0.5902 | 0.1130 | 0.8707 | 0.5000 | 0.0000 | 0.0000 | 0.0000 |
| gaussian_B | geral | 6000 | 1327 | 0.2212 | 0.4742 | 0.7080 | 0.1457 | 0.7968 | 0.6707 | 0.5504 | 0.4446 | 0.4919 |
| gaussian_B | sem_atrasos | 4361 | 564 | 0.1293 | 0.1413 | 0.5058 | 0.1128 | 0.8707 | 0.5000 | 0.0000 | 0.0000 | 0.0000 |
| gaussian_C | geral | 6000 | 1327 | 0.2212 | 0.4878 | 0.7146 | 0.1491 | 0.7965 | 0.6573 | 0.5543 | 0.4077 | 0.4698 |
| gaussian_C | sem_atrasos | 4361 | 564 | 0.1293 | 0.1661 | 0.5315 | 0.1154 | 0.8631 | 0.5168 | 0.3146 | 0.0496 | 0.0858 |
| gaussian_D_0.00 | geral | 6000 | 1327 | 0.2212 | 0.4742 | 0.7080 | 0.1457 | 0.7968 | 0.6707 | 0.5504 | 0.4446 | 0.4919 |
| gaussian_D_0.00 | sem_atrasos | 4361 | 564 | 0.1293 | 0.1413 | 0.5058 | 0.1128 | 0.8707 | 0.5000 | 0.0000 | 0.0000 | 0.0000 |
| gaussian_E_0.00 | geral | 6000 | 1327 | 0.2212 | 0.4742 | 0.7080 | 0.1457 | 0.7968 | 0.6707 | 0.5504 | 0.4446 | 0.4919 |
| gaussian_E_0.00 | sem_atrasos | 4361 | 564 | 0.1293 | 0.1413 | 0.5058 | 0.1128 | 0.8707 | 0.5000 | 0.0000 | 0.0000 | 0.0000 |
| A_current | geral | 6000 | 1327 | 0.2212 | 0.4599 | 0.7320 | 0.1501 | 0.7918 | 0.6155 | 0.5545 | 0.2992 | 0.3886 |
| A_current | sem_atrasos | 4361 | 564 | 0.1293 | 0.1629 | 0.5790 | 0.1121 | 0.8707 | 0.5000 | 0.0000 | 0.0000 | 0.0000 |

A coorte sem atrasos usa ausência de status positivo nos três meses recentes. No desenvolvimento, foram 2136/17199 inadimplentes (12.42%). No ajuste final, foram 1689/13746 (12.29%).

## Configurações selecionadas e estabilidade

| Modelo | λ | AP geral no desenvolvimento (média ± DP) | AP sem atrasos (média ± DP) | Tempo final (s) |
|---|---:|---:|---:|---:|
| A_reproduction | — | 0.4695 ± 0.0220 | 0.1565 ± 0.0082 | 0.04 |
| categorical_B | — | 0.4343 ± 0.0182 | 0.1690 ± 0.0178 | 0.10 |
| categorical_C | — | 0.4949 ± 0.0143 | 0.1874 ± 0.0121 | 0.17 |
| categorical_D_0.00 | 0.0 | 0.4343 ± 0.0182 | 0.1690 ± 0.0178 | 0.75 |
| categorical_E_0.00 | 0.0 | 0.4343 ± 0.0182 | 0.1690 ± 0.0178 | 0.50 |
| gaussian_B | — | 0.4456 ± 0.0190 | 0.1415 ± 0.0058 | 0.08 |
| gaussian_C | — | 0.4858 ± 0.0161 | 0.1666 ± 0.0155 | 0.13 |
| gaussian_D_0.00 | 0.0 | 0.4456 ± 0.0190 | 0.1415 ± 0.0058 | 0.54 |
| gaussian_E_0.00 | 0.0 | 0.4456 ± 0.0190 | 0.1415 ± 0.0058 | 0.37 |

Os tempos incluem pré-processamento, ajuste e calibração. Para D/E incluem também a geração OOF, reaproveitada entre valores de λ. [Resultados por fold](folds.csv) · [Médias e desvios da grade](development_summary.csv) · [Previsões por ID](predictions.csv)

### Destilação com λ positivo no desenvolvimento

A seleção escolheu λ = 0 em todos os alunos D e E. Nessa condição, o professor tem peso zero e os alunos finalistas reproduzem B. Os contrastes do teste entre B, D e E refletem essa equivalência. A grade com λ positivo no desenvolvimento é a evidência sobre a transferência efetiva. Os arquivos dos alunos D/E correspondem aos finalistas selecionados.

| Família | Origem do professor | Melhor λ positivo | AP geral média | ΔAP sobre B | Folds com ganho | ΔAP sem atrasos |
|---|---|---:|---:|---:|---:|---:|
| categorical | 6 meses | 0.25 | 0.4258 | -0.0085 | 0/5 | -0.0005 |
| categorical | 3 meses | 0.25 | 0.4214 | -0.0129 | 0/5 | -0.0009 |
| gaussian | 6 meses | 0.25 | 0.4431 | -0.0025 | 1/5 | -0.0002 |
| gaussian | 3 meses | 0.25 | 0.4409 | -0.0047 | 0/5 | -0.0026 |

### Diferenças pareadas de AP geral por fold em CategoricalNB

| Fold | C − B | D − B | D − E | D − E com λ de D |
|---:|---:|---:|---:|---:|
| 1 | +0.0624 | +0.0000 | +0.0000 | +0.0000 |
| 2 | +0.0608 | +0.0000 | +0.0000 | +0.0000 |
| 3 | +0.0517 | +0.0000 | +0.0000 | +0.0000 |
| 4 | +0.0571 | +0.0000 | +0.0000 | +0.0000 |
| 5 | +0.0709 | +0.0000 | +0.0000 | +0.0000 |

### Indicadores no ajuste final

- **A_reproduction** — atraso_3, atraso_2, atraso_1, utilizacao_1, utilizacao_desvio, utilizacao_tendencia
- **categorical_B** — atraso_3, atraso_2, atraso_1, utilizacao_1, cobertura_media, cobertura_fatura_2, cobertura_fatura_1, utilizacao_desvio, pagamento_limite_2, pagamento_limite_media, utilizacao_tendencia, variacao_fatura_23, pagamento_limite_3, pressao_financeira_tendencia, variacao_pagamento_23, variacao_pagamento_12, pagamento_limite_desvio, pagamento_limite_1, pagamento_limite_tendencia, cobertura_desvio, variacao_fatura_12
- **categorical_C** — atraso_6, frequencia_atraso, atraso_5, atraso_4, atraso_3, atraso_2, atraso_1, utilizacao_1, cobertura_media, utilizacao_4, cobertura_fatura_5, cobertura_fatura_4, cobertura_fatura_2, cobertura_fatura_3, cobertura_fatura_1, pagamento_limite_5, pagamento_limite_media, cobertura_desvio, variacao_fatura_56, utilizacao_tendencia, variacao_fatura_12, pagamento_limite_6, utilizacao_desvio, pagamento_limite_desvio, pagamento_limite_3, variacao_pagamento_34, variacao_pagamento_56, variacao_pagamento_23, variacao_pagamento_45, pagamento_limite_2, pagamento_limite_4, pagamento_limite_1, pagamento_limite_tendencia, variacao_pagamento_12, variacao_fatura_45, variacao_fatura_23, variacao_fatura_34
- **categorical_D_0.00** — atraso_3, atraso_2, atraso_1, utilizacao_1, cobertura_media, cobertura_fatura_2, cobertura_fatura_1, utilizacao_desvio, pagamento_limite_2, pagamento_limite_media, utilizacao_tendencia, variacao_fatura_23, pagamento_limite_3, pressao_financeira_tendencia, variacao_pagamento_23, variacao_pagamento_12, pagamento_limite_desvio, pagamento_limite_1, pagamento_limite_tendencia, cobertura_desvio, variacao_fatura_12
- **categorical_E_0.00** — atraso_3, atraso_2, atraso_1, utilizacao_1, cobertura_media, cobertura_fatura_2, cobertura_fatura_1, utilizacao_desvio, pagamento_limite_2, pagamento_limite_media, utilizacao_tendencia, variacao_fatura_23, pagamento_limite_3, pressao_financeira_tendencia, variacao_pagamento_23, variacao_pagamento_12, pagamento_limite_desvio, pagamento_limite_1, pagamento_limite_tendencia, cobertura_desvio, variacao_fatura_12
- **gaussian_B** — atraso_3, atraso_2, atraso_1, utilizacao_1, cobertura_media, cobertura_fatura_2, cobertura_fatura_1, utilizacao_desvio, pagamento_limite_2, pagamento_limite_media, utilizacao_tendencia, variacao_fatura_23, pagamento_limite_3, pressao_financeira_tendencia, variacao_pagamento_23, variacao_pagamento_12, pagamento_limite_desvio, pagamento_limite_1, pagamento_limite_tendencia, cobertura_desvio, variacao_fatura_12
- **gaussian_C** — atraso_6, frequencia_atraso, atraso_5, atraso_4, atraso_3, atraso_2, atraso_1, utilizacao_1, cobertura_media, utilizacao_4, cobertura_fatura_5, cobertura_fatura_4, cobertura_fatura_2, cobertura_fatura_3, cobertura_fatura_1, pagamento_limite_5, pagamento_limite_media, cobertura_desvio, variacao_fatura_56, utilizacao_tendencia, variacao_fatura_12, pagamento_limite_6, utilizacao_desvio, pagamento_limite_desvio, pagamento_limite_3, variacao_pagamento_34, variacao_pagamento_56, variacao_pagamento_23, variacao_pagamento_45, pagamento_limite_2, pagamento_limite_4, pagamento_limite_1, pagamento_limite_tendencia, variacao_pagamento_12, variacao_fatura_45, variacao_fatura_23, variacao_fatura_34
- **gaussian_D_0.00** — atraso_3, atraso_2, atraso_1, utilizacao_1, cobertura_media, cobertura_fatura_2, cobertura_fatura_1, utilizacao_desvio, pagamento_limite_2, pagamento_limite_media, utilizacao_tendencia, variacao_fatura_23, pagamento_limite_3, pressao_financeira_tendencia, variacao_pagamento_23, variacao_pagamento_12, pagamento_limite_desvio, pagamento_limite_1, pagamento_limite_tendencia, cobertura_desvio, variacao_fatura_12
- **gaussian_E_0.00** — atraso_3, atraso_2, atraso_1, utilizacao_1, cobertura_media, cobertura_fatura_2, cobertura_fatura_1, utilizacao_desvio, pagamento_limite_2, pagamento_limite_media, utilizacao_tendencia, variacao_fatura_23, pagamento_limite_3, pressao_financeira_tendencia, variacao_pagamento_23, variacao_pagamento_12, pagamento_limite_desvio, pagamento_limite_1, pagamento_limite_tendencia, cobertura_desvio, variacao_fatura_12

## Comparações pareadas

As diferenças são candidato menos controle. O IC percentil de 95% usa 2.000 reamostragens pareadas de clientes com seed 42. Os intervalos sobre previsões fixas representam incerteza amostral da avaliação e capturam apenas parte da variabilidade do processo. Os cinco folds compartilham exemplos de treinamento. Os intervalos individuais dos contrastes exploratórios não corrigem multiplicidade.

| Cenário | Candidato | Controle | ΔAP | ΔAP relativa | IC 95% |
|---|---|---|---:|---:|---|
| geral | categorical_C | categorical_B | +0.0241 | +5.2% | [+0.0112, +0.0377] |
| geral | categorical_D_0.00 | categorical_B | +0.0000 | +0.0% | [+0.0000, +0.0000] |
| geral | categorical_E_0.00 | categorical_B | +0.0000 | +0.0% | [+0.0000, +0.0000] |
| geral | categorical_D_0.00 | categorical_E_0.00 | +0.0000 | +0.0% | [+0.0000, +0.0000] |
| geral | categorical_B | A_current | +0.0062 | +1.3% | [-0.0095, +0.0224] |
| geral | categorical_D_0.00 | A_current | +0.0062 | +1.3% | [-0.0095, +0.0224] |
| geral | categorical_E_0.00 | A_current | +0.0062 | +1.3% | [-0.0095, +0.0224] |
| geral | gaussian_C | gaussian_B | +0.0135 | +2.9% | [-0.0011, +0.0273] |
| geral | gaussian_D_0.00 | gaussian_B | +0.0000 | +0.0% | [+0.0000, +0.0000] |
| geral | gaussian_E_0.00 | gaussian_B | +0.0000 | +0.0% | [+0.0000, +0.0000] |
| geral | gaussian_D_0.00 | gaussian_E_0.00 | +0.0000 | +0.0% | [+0.0000, +0.0000] |
| geral | gaussian_B | A_current | +0.0143 | +3.1% | [-0.0011, +0.0302] |
| geral | gaussian_D_0.00 | A_current | +0.0143 | +3.1% | [-0.0011, +0.0302] |
| geral | gaussian_E_0.00 | A_current | +0.0143 | +3.1% | [-0.0011, +0.0302] |
| geral | A_reproduction | A_current | +0.0385 | +8.4% | [+0.0276, +0.0505] |
| sem_atrasos | categorical_C | categorical_B | +0.0084 | +4.5% | [-0.0094, +0.0274] |
| sem_atrasos | categorical_D_0.00 | categorical_B | +0.0000 | +0.0% | [+0.0000, +0.0000] |
| sem_atrasos | categorical_E_0.00 | categorical_B | +0.0000 | +0.0% | [+0.0000, +0.0000] |
| sem_atrasos | categorical_D_0.00 | categorical_E_0.00 | +0.0000 | +0.0% | [+0.0000, +0.0000] |
| sem_atrasos | categorical_B | A_current | +0.0241 | +14.8% | [+0.0050, +0.0440] |
| sem_atrasos | categorical_D_0.00 | A_current | +0.0241 | +14.8% | [+0.0050, +0.0440] |
| sem_atrasos | categorical_E_0.00 | A_current | +0.0241 | +14.8% | [+0.0050, +0.0440] |
| sem_atrasos | gaussian_C | gaussian_B | +0.0248 | +17.6% | [+0.0051, +0.0456] |
| sem_atrasos | gaussian_D_0.00 | gaussian_B | +0.0000 | +0.0% | [+0.0000, +0.0000] |
| sem_atrasos | gaussian_E_0.00 | gaussian_B | +0.0000 | +0.0% | [+0.0000, +0.0000] |
| sem_atrasos | gaussian_D_0.00 | gaussian_E_0.00 | +0.0000 | +0.0% | [+0.0000, +0.0000] |
| sem_atrasos | gaussian_B | A_current | -0.0216 | -13.3% | [-0.0348, -0.0069] |
| sem_atrasos | gaussian_D_0.00 | A_current | -0.0216 | -13.3% | [-0.0348, -0.0069] |
| sem_atrasos | gaussian_E_0.00 | A_current | -0.0216 | -13.3% | [-0.0348, -0.0069] |
| sem_atrasos | A_reproduction | A_current | +0.0005 | +0.3% | [-0.0014, +0.0025] |

Os [contrastes completos](comparisons.csv) incluem ROC-AUC, Brier, Recall e F1.

## Gráficos

[average_precision](charts/average_precision.html) · [brier](charts/brier.html) · [calibration_geral](charts/calibration_geral.html) · [calibration_sem_atrasos](charts/calibration_sem_atrasos.html) · [confusion_geral](charts/confusion_geral.html) · [confusion_sem_atrasos](charts/confusion_sem_atrasos.html) · [lambda](charts/lambda.html) · [precision_recall_geral](charts/precision_recall_geral.html) · [precision_recall_sem_atrasos](charts/precision_recall_sem_atrasos.html) · [roc_auc](charts/roc_auc.html)

## Conclusões

1. O valor preditivo adicional em CategoricalNB é medido por C − B, ΔAP +0.0241 (IC 95% [+0.0112, +0.0377]). O intervalo favorece o candidato.
2. A transferência ponderada foi executada, com D − B de ΔAP +0.0000 (IC 95% [+0.0000, +0.0000]). A diferença de Brier foi +0.0000.
3. O contraste D − E deu ΔAP +0.0000 (IC 95% [+0.0000, +0.0000]). Ambos selecionaram λ = 0. O teste não estima o efeito específico de meses adicionais na transferência positiva. Os λ foram escolhidos separadamente. A grade também permite comparações com λ igual.
4. A hipótese foi **não sustentada para o ganho prático predefinido**. Na coorte sem atrasos, D − B teve ΔAP +0.0000 (IC 95% [+0.0000, +0.0000]).
5. A recomendação é manter a POC isolada. D contra o vigente teve ΔAP +0.0062 (IC 95% [-0.0095, +0.0224]). A decisão de integrar exige evidência de utilidade operacional e revalidação em uma população mais recente.

O melhor professor por AP média no desenvolvimento foi **categorical_C**. O melhor candidato D foi **gaussian_D_0.00**. Quando λ = 0, o candidato corresponde ao ajuste supervisionado convencional.

A reprodução de A teve ΔAP +0.0385 (IC 95% [+0.0276, +0.0505]) contra A vigente. A configuração nominal é a mesma, com protocolos de ajuste e calibração distintos. Essa diferença contextualiza o efeito do protocolo e não mede destilação.

## Limitações e reprodução

A base cobre clientes de um único país em 2005. O teste histórico teve uso prévio e a grade é pequena. Uma eventual diferença em C − B descreve o valor do histórico sob os indicadores e estimadores avaliados. A máscara sem atraso conserva a mesma definição para todos os modelos.

Sete fatores monetários foram testados sobre 30.000 históricos, com previsões finais verificadas no teste. Diferenças máximas {'X3': 1.0000056338554941e-12, 'X6': 1.000088900582341e-12, 'probability': 4.105049633551516e-14}. As classificações foram preservadas. Tempo total 102.4 s.

[Métricas, configuração e seleção por fold](metrics.json) · [Reprodução](../README.md)
