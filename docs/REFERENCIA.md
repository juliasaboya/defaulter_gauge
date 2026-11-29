# Referência do Defaulter Gauge

O projeto estima a probabilidade de inadimplência no mês seguinte usando três meses de histórico do cartão. Esta referência acompanha o código Python. No VS Code, abra o painel **Outline** (Estrutura) no Explorer para navegar pelos módulos e pelos símbolos abaixo. Cada assinatura liga ao código-fonte.

## Fluxo do projeto

| Etapa | Caminho no código |
|---|---|
| Preparar os dados | `data.download()` → `data.validate()` → CSV local |
| Treinar | `train.train()` → `model.features()` → seleção de indicadores → Naive Bayes calibrado |
| Prever | Formulário → `model.predict()` → `features.indicators()` → pipeline salvo |
| Avaliar | `train.evaluate()` → métricas no teste inteiro e entre clientes sem atraso |

## data.py

Lê a base UCI 350, valida seu esquema e organiza as colunas que entram no modelo.

### download

[`download() -> None`](../defaulter_gauge/data.py#L65)

Baixa o ZIP oficial da UCI, extrai e valida a planilha e grava `data/credit_card_clients.csv`. Em caso de falha na leitura da fonte principal, tenta obter a mesma base pelo pacote `ucimlrepo`.

### read_zip

[`read_zip(content: bytes) -> pd.DataFrame`](../defaulter_gauge/data.py#L49)

Espera os bytes do ZIP com um único arquivo XLS. Procura o cabeçalho da base nas primeiras dez linhas da primeira aba e devolve os registros como DataFrame.

### validate

[`validate(frame: pd.DataFrame) -> pd.DataFrame`](../defaulter_gauge/data.py#L39)

Padroniza o nome do alvo para `default_next_month`, converte as colunas em números e verifica a integridade da base completa. Exige 30 mil IDs únicos, dados completos e a contagem esperada de cada classe.

### uci_history

[`uci_history(frame: pd.DataFrame) -> pd.DataFrame`](../defaulter_gauge/data.py#L34)

Seleciona limite e os três meses mais recentes de faturas, pagamentos e atrasos. Mapeia julho, agosto e setembro para os meses 1, 2 e 3, em ordem cronológica.

## features.py

Define a estrutura do histórico e calcula 29 indicadores.

### indicators

[`indicators(history: pd.DataFrame) -> pd.DataFrame`](../defaulter_gauge/features.py#L53)

Recebe a saída de `uci_history()` ou um DataFrame com o mesmo esquema. Valida valores finitos, limite positivo, pagamentos não negativos e status de atraso entre −2 e 9. Devolve um DataFrame com o mesmo índice.

| Grupo em `GROUPS` | Indicadores |
|---|---|
| `utilizacao` | Razão fatura/limite por mês, média, máximo, desvio e tendência |
| `pagamento` | Razão pagamento/limite por mês, cobertura da fatura anterior e agregações |
| `evolucao` | Variações simétricas de fatura e pagamento e tendência da pressão financeira |
| `atrasos` | Severidade por mês, número e frequência de meses em atraso, maior sequência e atraso recente |

O pagamento do mês 2 cobre a fatura do mês 1, e o do mês 3 cobre a fatura do mês 2. Por exemplo, pagar R$ 300 no mês 2 após uma fatura de R$ 500 no mês 1 gera `cobertura_fatura_1 = 0.6`. Uma fatura sem saldo devedor recebe cobertura `-1`.

### Funções internas

- [`_ratio(numerator, denominator, *, cap=RATIO_CAP)`](../defaulter_gauge/features.py#L34) divide onde o denominador é positivo, preenche as demais posições com zero e limita a magnitude do resultado.
- [`_change(values)`](../defaulter_gauge/features.py#L43) calcula a variação simétrica entre meses consecutivos. A mudança de 500 para 750 vale `(750 - 500) / (750 + 500) = 0.2`.

## estimators.py

Contém os transformadores do scikit-learn usados pelo pipeline. `fit()` aprende o estado com dados de treino e `transform()` aplica o estado aprendido.

### SelectIndicators

[`SelectIndicators(columns, max_correlation=0.85)`](../defaulter_gauge/estimators.py#L11)

Seleciona entre as colunas candidatas fornecidas na construção.

- [`fit(X, y)`](../defaulter_gauge/estimators.py#L18) remove colunas constantes e ordena as demais pelo teste F. Descarta um candidato quando sua correlação de Spearman absoluta com uma coluna já escolhida atinge o limiar em alguma classe. Registra `selected_`, `relevance_` e `redundant_`.
- [`transform(X)`](../defaulter_gauge/estimators.py#L50) retorna as colunas de `selected_` na ordem aprendida.

### IndicatorBins

[`IndicatorBins(n_bins=8)`](../defaulter_gauge/estimators.py#L54)

Converte indicadores numéricos em categorias para o `CategoricalNB`.

- [`fit(X, y=None)`](../defaulter_gauge/estimators.py#L60) grava os cortes em `edges_`. Usa pontos médios para poucos níveis distintos, quantis para muitos níveis e cortes fixos para os três indicadores mensais de atraso.
- [`transform(X)`](../defaulter_gauge/estimators.py#L80) devolve uma matriz de categorias inteiras. Um valor igual ao corte entra na faixa superior.

## train.py

Concentra a busca de configurações, a avaliação e a gravação dos artefatos.

### train

[`train() -> dict`](../defaulter_gauge/train.py#L149)

Lê o CSV validado e separa 80% para desenvolvimento e 20% para teste com estratificação e seed 42. Seleciona os finalistas com os resultados do desenvolvimento e os reajusta nessa partição. O vencedor é salvo em `artifacts/currency_model.joblib`. O relatório fica em `artifacts/currency_metrics.json` e inclui as avaliações do teste completo e do subconjunto com zero meses de atraso.

### candidate

[`candidate(groups, family, parameters)`](../defaulter_gauge/train.py#L48)

Monta um pipeline que começa com `SelectIndicators`. A família Gaussiana usa `StandardScaler` e `GaussianNB`. A categórica usa `IndicatorBins` e `CategoricalNB`. Ambas usam calibração sigmoide com cinco partições internas.

### explore

[`explore(x, y, no_delay)`](../defaulter_gauge/train.py#L71)

Avalia 90 configurações, combinando 15 subconjuntos de grupos e seis configurações de hiperparâmetros. Cada configuração passa por cinco rodadas de treino e validação no desenvolvimento. Registra métricas médias gerais e Average Precision média no recorte sem atraso.

### rank

[`rank(experiment)`](../defaulter_gauge/train.py#L64)

Gera a chave de ordenação dos experimentos. Dá prioridade à maior Average Precision média, depois à maior ROC AUC média e ao menor Brier médio.

### evaluate

[`evaluate(y, probability) -> dict`](../defaulter_gauge/train.py#L29)

Calcula métricas que usam probabilidades, como ROC AUC, Average Precision e Brier. Aplica `model.classify()` para obter as classes usadas na acurácia, na acurácia balanceada e nas demais métricas de classificação.

### Funções de apoio

- [`folds()`](../defaulter_gauge/train.py#L44) cria a validação cruzada estratificada em cinco partições com embaralhamento e seed fixa.
- [`legacy_features(frame)`](../defaulter_gauge/train.py#L109) reconstrói as variáveis da implementação histórica.
- [`compare_legacy(train_rows, test_rows, y_train)`](../defaulter_gauge/train.py#L121) compara o Naive Bayes histórico e a regressão logística usando as variáveis históricas.
- [`save(path, write)`](../defaulter_gauge/train.py#L139) escreve em um arquivo temporário no diretório de destino e substitui o arquivo final após a escrita.

## model.py

Conecta a preparação dos dados ao treinamento e à inferência.

### features

[`features(frame: pd.DataFrame) -> pd.DataFrame`](../defaulter_gauge/model.py#L13)

Encadeia `uci_history()` e `indicators()` para converter registros com as colunas da UCI em indicadores.

### predict

[`predict(model, values: dict) -> float`](../defaulter_gauge/model.py#L21)

Recebe um cliente como dicionário com as chaves de `data.INPUTS`. Converte os valores para o esquema de histórico e delega a `predict_history()`.

### predict_history

[`predict_history(model, history: pd.DataFrame) -> float`](../defaulter_gauge/model.py#L17)

Calcula os indicadores e devolve a probabilidade da classe positiva da primeira linha. O pipeline salvo aplica as transformações aprendidas durante o treino.

### classify

[`classify(probability)`](../defaulter_gauge/model.py#L25)

Aplica `THRESHOLD = 0.5`. Probabilidades iguais ou acima do limiar correspondem à classe positiva.

## app.py

Monta a interface NiceGUI e faz a ponte entre o formulário e o modelo salvo.

### index

[`index()`](../defaulter_gauge/app.py#L71)

Cria os campos de limite e histórico, o botão de cálculo e a área de resultado. O callback `calculate()` valida o preenchimento, converte os valores monetários e exibe a probabilidade retornada por `model.predict()`. O callback `clear()` limpa os campos e oculta o resultado.

### parse_money

[`parse_money(value: str) -> float`](../defaulter_gauge/app.py#L45)

Converte texto monetário no formato brasileiro em número. Por exemplo, `1.234,56` vira `1234.56`. Formatos inválidos e resultados não finitos geram `ValueError`.

### money_field

[`money_field(label: str) -> ui.input`](../defaulter_gauge/app.py#L55)

Cria um campo monetário com prefixo R$ e formata entradas válidas com duas casas decimais quando o campo perde o foco.

### load_model

[`load_model()`](../defaulter_gauge/app.py#L41)

Carrega o artefato com `joblib`. O cache guarda o modelo durante a execução do aplicativo.

## Roteiro de estudo e portfólio

1. Comece em `app.index()` e acompanhe um preenchimento até `model.predict_history()`. Observe onde as chaves do formulário se tornam meses cronológicos e depois indicadores.
2. Siga `train.candidate()` até `SelectIndicators.fit()` e `IndicatorBins.fit()`. Explique por que esses ajustes acontecem dentro das partições de treinamento.
3. Use os resultados registrados no README e no relatório de métricas para contar a história do projeto. Mostre como o histórico virou indicadores, como o modelo foi escolhido e como se comportou no conjunto de teste, incluindo clientes sem atraso. [Resultados e metodologia](../README.md#método-experimental)
