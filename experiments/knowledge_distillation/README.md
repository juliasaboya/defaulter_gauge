# POC de Knowledge Distillation

Execute a partir da raiz do Defaulter Gauge com o CSV UCI já usado pelo projeto.

```sh
.venv/bin/python -m experiments.knowledge_distillation.run
.venv/bin/python -m pytest -q
```

A grade está fixada em [config.py](config.py). O protocolo, os resultados e os gráficos
estão no [relatório experimental](results/report.md). O teste histórico preserva o split
estratificado original. A seleção de λ usa exclusivamente a média dos cinco folds
externos no desenvolvimento.

- **A** é a referência vigente e sua configuração reproduzida no protocolo comum.
- **B** é o Naive Bayes de três meses com rótulos reais.
- **C** é o professor com seis meses e rótulos reais.
- **D** usa X3 e destila um professor de seis meses.
- **E** usa X3 e destila um professor de três meses.

As saídas são gravadas somente em results/ e artifacts/ desta pasta. A coluna
partition identifica desenvolvimento ou teste histórico em predictions.csv.
Colunas vazias no teste correspondem a configurações que ficaram no desenvolvimento.
Os CSVs permitem reproduzir os contrastes pareados. O JavaScript compartilhado
dos gráficos HTML permite abrir os gráficos localmente sem conexão.

Para inferência, carregue um aluno desta pasta com joblib e passe os indicadores
calculados por defaulter_gauge.model.features a predict_proba. O aluno carrega sua
seleção, transformação, Naive Bayes e sigmoide. A classe positiva é a de valor 1.

A POC usa as dependências já instaladas. A versão de cada biblioteca relevante
e os hashes do CSV, da referência persistida e de suas métricas estão em metrics.json.
