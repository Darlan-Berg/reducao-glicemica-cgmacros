# Guia de desenvolvimento

Este guia reúne o que o grupo precisa para instalar, executar e alterar o projeto. As regras de cálculo estão em [metodologia.md](metodologia.md), e os valores obtidos estão em [resultados.md](resultados.md).

## Antes de começar

O projeto precisa de Python 3.11 ou mais recente. Os testes também precisam do Git e de um clone do repositório, porque um deles consulta os arquivos versionados.

Um clone novo não tem os dados brutos, os arquivos Parquet nem o modelo treinado. Para usar o `demo`, é preciso ter os dados e executar `prepare` e `train-meal` antes. Os JSONs versionados permitem ver as métricas e o exemplo sem executar o pipeline.

## Instalação

Execute os comandos na raiz do repositório. No Linux ou macOS, use estes comandos.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

O comando `pip install -e .` instala as dependências e o pacote. O `requirements.txt` tem as mesmas dependências, mas não instala o pacote. As versões têm apenas um limite mínimo e podem variar de uma instalação para outra. O extra `explain` instala SHAP e Seaborn, mas o código atual não usa essas bibliotecas.

Depois da instalação, confira os comandos disponíveis.

```bash
python -m cgmacros --help
```

A ajuda mostra o nome `cgmacros`, mas o projeto não instala um comando com esse nome. Use sempre `python -m cgmacros`.

## Dados brutos

Os arquivos precisam seguir esta estrutura.

```text
CGMacros/
├── bio.csv
├── CGMacros-001/
│   └── CGMacros-001.csv
├── CGMacros-002/
│   └── CGMacros-002.csv
└── ...
```

O número do participante pode ter zeros à esquerda no nome do arquivo. No projeto, os zeros são removidos, então `CGMacros-012.csv` vira o participante `12`. Use esse formato sem zeros no `demo`.

Os CSVs dos participantes precisam ficar dentro das pastas `CGMacros-*`. Arquivos soltos na raiz dos dados não são encontrados. O código não exige exatamente 45 participantes, mas precisa de pelo menos 5 para criar os folds.

Os nomes das colunas são convertidos para minúsculas, e espaços e símbolos viram `_`. Depois dessa conversão, estas são as colunas usadas.

| Arquivo | Obrigatórias | Opcionais |
|---|---|---|
| CSV do participante | `timestamp`, `dexcom_gl`, `libre_gl`, `meal_type`, `calories`, `carbs`, `protein`, `fat`, `fiber` | `amount_consumed`, `hr`, `calories_activity`, `mets`, `intensity` |
| `bio.csv` | `subject`, `age`, `gender`, `bmi`, `a1c_pdl_lab`, `fasting_glu_pdl_lab`, `insulin` | Nenhuma |

Os dicionários de dados na raiz descrevem os campos originais. Eles não incluem todos os nomes aceitos pelo código. O dicionário de `bio.csv`, por exemplo, não traz a coluna `subject`.

### Conferência dos arquivos

O `SHA256SUMS.txt` tem os hashes do ZIP, dos dicionários, do PDF e da licença. Se o arquivo `CGMacros_dateshifted365.zip` estiver na raiz, é possível conferir todos com este comando.

```bash
sha256sum -c SHA256SUMS.txt
```

Sem o ZIP, o comando termina com erro mesmo que os outros arquivos estejam corretos. Ele também não confere os CSVs extraídos. O campo `data_version` do `qc.json` identifica o conjunto de CSVs usado no preparo, mas o código não compara esse valor com uma referência.

O `.gitignore` inclui as pastas `/CGMacros/` e `/data/` na raiz, mas não arquivos `.zip`. O teste do repositório também não detecta ZIPs. Antes de adicionar arquivos ao Git, confira se o ZIP ou dados extraídos em outra pasta não foram incluídos.

## Configuração

Estas variáveis precisam ser definidas antes de iniciar o Python.

| Variável | Padrão | Uso |
|---|---:|---|
| `CGMACROS_SEED` | `42` | Seed do Python, do NumPy e do XGBoost. Precisa ser zero ou maior. Não muda os folds. |
| `CGMACROS_N_JOBS` | `4` | Número de threads do XGBoost. Precisa ser pelo menos 1. |
| `CGMACROS_LOG_LEVEL` | `INFO` | Nível do log. Um nome desconhecido volta para `INFO`. |

Seeds ou números de threads inválidos causam erro antes de a linha de comando começar. Nesse caso, o Python mostra o traceback.

A CLI também define algumas variáveis usadas pelas bibliotecas numéricas, se elas ainda não existirem. Isso acontece depois que o NumPy já foi importado, então o limite pode não ter efeito em todas as bibliotecas. Se for preciso limitar as threads, defina `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` e `NUMEXPR_NUM_THREADS` antes de iniciar o Python. Faça o mesmo com `PYTHONHASHSEED`, que só vale se for definido antes.

## Comandos

### Preparar os dados

```bash
python -m cgmacros prepare --data-root /caminho/para/CGMacros --out artifacts
```

`--data-root` indica a pasta dos dados, e `--out` indica onde salvar os resultados. Os dois são obrigatórios. Os arquivos preparados são gravados em `processed/`, dentro da pasta de saída. Com `--out artifacts`, por exemplo, eles ficam em `artifacts/processed/`.

### Treinar o modelo

```bash
python -m cgmacros train-meal --artifacts artifacts
```

`--artifacts` é obrigatório e deve indicar a mesma pasta usada como saída do `prepare`. O comando compara o modelo com e sem atividade, calcula as métricas e salva o modelo escolhido.

Com `--artifacts artifacts`, esse comando sobrescreve JSONs versionados. Para testar sem alterar esses arquivos, use outra pasta no `prepare` e no `train-meal`. Essa pasta precisa ficar fora do repositório ou estar ignorada pelo Git. O `.gitignore` já inclui `/runs/`, então é possível usar `runs/teste`.

```bash
python -m cgmacros prepare --data-root /caminho/para/CGMacros --out runs/teste
python -m cgmacros train-meal --artifacts runs/teste
```

Se o treino parar no meio, a pasta pode ficar com arquivos de execuções diferentes. Rode o comando de novo antes de usar os resultados.

### Gerar um plano

```bash
python -m cgmacros demo --subject 12 --artifacts artifacts
python -m cgmacros demo --subject 12 --artifacts artifacts --json
python -m cgmacros demo --subject 12 --artifacts artifacts --html plano_12.html
```

`--subject` e `--artifacts` são obrigatórios. O comando precisa dos quatro Parquets, do `meal.joblib` e do `metrics/meal.json`. O `demo` avalia todos os participantes antes de mostrar o escolhido, o que pode levar mais tempo. Alguns participantes podem não ter uma opção elegível.

Sem flags, a saída mostra as mudanças, a redução prevista, a confiança, as flags e o aviso geral. As notas de segurança e os macronutrientes aparecem apenas no JSON e no HTML. O comando não cria arquivo, exceto com `--html`. O JSON usa a data e a hora atuais em `generated_at`, então esse campo muda a cada execução.

`--html` grava um relatório autocontido, com CSS embutido e sem JavaScript, recursos externos ou dependências novas. O arquivo organiza o plano por dia e por refeição, mostra a tabela de macronutrientes, as mudanças, a comparação do iAUC, a confiança e os itens de segurança. `--json` e `--html` são mutuamente exclusivos. O diretório de destino é criado quando não existe.

### Códigos de saída

| Código | Significado |
|---:|---|
| 0 | O comando terminou corretamente ou mostrou a ajuda. |
| 1 | Ocorreu um erro tratado pela CLI. A mensagem começa com `erro:`. |
| 2 | Falta um argumento ou há um argumento inválido. |

Erros que não são tratados pela CLI mostram o traceback do Python e também podem retornar 1.

### Erros comuns

| Situação | O que conferir |
|---|---|
| `nenhum CSV de participante encontrado` | Veja se os CSVs estão em `CGMacros-*/CGMacros-*.csv`. |
| `colunas ausentes em bio.csv` ou `valores ausentes em bio.csv` | Confira as colunas obrigatórias e os valores usados no preparo. |
| `numero de participantes menor que o numero de folds` | O preparo precisa de pelo menos 5 participantes. |
| Arquivo Parquet não encontrado no `train-meal` ou no `demo` | Execute `prepare` e use a mesma pasta nos comandos. |
| Modelo ausente no `demo` | Execute `train-meal` na pasta usada pelo `demo`. |
| `sem plano para participante X` | Confira o número sem zeros à esquerda. Se estiver correto, pode não haver uma opção elegível. |
| `janela de horário inválida` | Veja a limitação sobre a meia-noite no final deste guia. |

## Como o código está organizado

Os caminhos abaixo ficam em `src/cgmacros/`.

| Caminho | Responsabilidade |
|---|---|
| `cli.py` e `__main__.py` | Comandos e saída no terminal |
| `config.py` | Variáveis, seed, threads e logs |
| `data/load.py` | Busca e leitura dos CSVs |
| `data/static.py` | Dados dos participantes e grupos pela HbA1c |
| `data/cgm.py` | Grade e interpolação da glicose |
| `data/meals.py` | Refeições, alvo, flags e sobreposição |
| `data/activity.py` | Grade e features de atividade |
| `data/splits.py` | Criação, gravação e leitura dos folds |
| `features/meal.py` | Seleção das refeições e montagem das features |
| `models/baselines.py` | Modelos de comparação |
| `models/meal.py` | XGBoost, previsões OOF e escolha da transformação |
| `models/metrics.py` e `models/validation.py` | Métricas e separação dos folds |
| `models/explain.py` | Importância das features |
| `models/artifacts.py` e `models/json_utils.py` | Leitura e gravação do modelo e dos JSONs |
| `recommender/typical.py` | Refeições típicas |
| `recommender/candidates.py` e `recommender/filters.py` | Criação e filtro das opções |
| `recommender/safety.py` | Regras de segurança |
| `recommender/ranking.py` | Simulação, score e plano de 3 dias |
| `recommender/output.py` | Textos e validação do JSON |
| `recommender/html_report.py` | Relatório HTML autocontido do plano |
| `recommender/evaluation.py` | Simulação usada na comparação do recomendador |
| `pipelines/prepare.py` | Preparo completo e relatório de qualidade |
| `pipelines/train_meal.py` e `pipelines/report.py` | Treino, métricas e relatórios |
| `pipelines/recommend.py` | Geração do plano para um participante |

O fluxo principal tem estas etapas.

```text
CSVs -> prepare -> Parquets, splits.json e qc.json
                          |
                          v
                     train-meal -> modelo e métricas
                          |
                          v
                        demo -> plano em texto ou JSON
```

A matriz de features não é salva. `features/meal.py` a monta de novo a partir dos Parquets no treino e no `demo`. O `demo` também lê o modelo e as métricas salvos pelo treino.

Os limites usados no preparo e nas recomendações estão nos próprios módulos, não em `config.py`. Ao mudar uma dessas regras, atualize a metodologia e confira se os resultados precisam ser gerados de novo.

## Arquivos gerados

### Saídas do preparo

Os arquivos ficam em `processed/`, dentro da pasta escolhida.

| Arquivo | Conteúdo |
|---|---|
| `participants.parquet` | Dados e grupo de HbA1c de cada participante |
| `cgm_5min.parquet` | Dexcom e Libre em mg/dL, com a indicação dos valores do Dexcom presentes antes da interpolação |
| `meals.parquet` | Refeições, macronutrientes originais e ajustados, alvos e flags |
| `activity_5min.parquet` | Frequência cardíaca em bpm, calorias da atividade, METs e intensidade |
| `splits.json` | Seed, quantidade de folds e participantes de treino e teste |
| `qc.json` | Contagens, flags, cobertura e identificação dos CSVs |

As colunas de cada Parquet são estas.

- `participants.parquet` tem `subject`, `age`, `sex`, `bmi`, `hba1c`, `fasting_glucose`, `insulin`, `homa_ir` e `diabetes_status`.
- `cgm_5min.parquet` tem `subject`, `timestamp`, `dexcom`, `libre`, `cgm_source` e `cgm_mask`.
- `activity_5min.parquet` tem `subject`, `timestamp`, `hr`, `calories_activity`, `mets`, `intensity` e `activity_mask`.
- `meals.parquet` tem as 26 colunas da tabela abaixo.

| Colunas de `meals.parquet` | Conteúdo |
|---|---|
| `subject`, `timestamp`, `meal_type` | Participante, horário e tipo |
| `calories`, `carbs`, `protein`, `fat`, `fiber` | Valores originais. Macronutrientes em gramas |
| `amount_consumed` | Percentual consumido |
| `amount_consumed_missing_flag`, `amount_consumed_invalid_flag` | Indicação de valor ausente ou inválido |
| `adj_calories`, `adj_carbs`, `adj_protein`, `adj_fat`, `adj_fiber` | Valores ajustados pelo percentual consumido |
| `fiber_missing_flag`, `macro_outlier_flag` | Indicação de fibra ausente ou menor ou igual a zero, e de valor fora das faixas do código |
| `baseline_glucose`, `glucose_2h` | Glicose em mg/dL |
| `iauc_0_2h` | iAUC em mg/dL·min |
| `peak` | Pico menos a glicose de base, em mg/dL |
| `time_to_peak` | Minutos desde t0 até o pico |
| `overlap_flag`, `coverage_flag`, `target_valid_flag` | Sobreposição, cobertura e alvo válido |

`target_valid_flag` não considera a sobreposição. Para encontrar as refeições usadas no modelo, é preciso verificar `target_valid_flag == 1` e `overlap_flag == 0`. Por isso, o campo `meals_with_targets` do `qc.json` não é o total de refeições usadas no treino. O relatório de qualidade não remove linhas nem define limites de aprovação.

### Saídas do treino

| Arquivo | Conteúdo | No Git |
|---|---|---|
| `models/meal.joblib` | Modelo treinado | Não |
| `models/meal_features.json` | Features e configuração do modelo | Sim |
| `metrics/meal.json` | Métricas do modelo e dos modelos de comparação | Sim |
| `metrics/ablation.json` | Comparação com e sem atividade | Sim |
| `metrics/feature_importance.json` | Importância das features por gain | Sim |
| `metrics/error_analysis.json` | Erro por grupo e tipo de refeição | Sim |
| `metrics/meal_predictions.csv` | Previsões OOF | Não |

A última coluna considera a pasta `artifacts/` na raiz do projeto. Os arquivos de `artifacts/processed/` não são versionados. O `meal_features.json` não registra a versão dos dados, o commit nem as versões das bibliotecas. Para comparar execuções, anote essas informações separadamente.

### Avaliação e exemplo

`artifacts/metrics/recommender_evaluation.json` e `examples/subject_12.json` não são atualizados pelos comandos da CLI. Os scripts usados para gerar os dois estão nos passos 5 e 6 do [SERVIDOR.md](../SERVIDOR.md). Eles precisam das saídas do preparo e do treino. Como sobrescrevem arquivos versionados, confira as diferenças antes de fazer um commit.

Se o modelo, os dados ou as regras do recomendador mudarem, avalie se esses dois arquivos também precisam ser refeitos. O treino não atualiza nenhum deles.

## Formato do plano em JSON

O exemplo completo está em [subject_12.json](../examples/subject_12.json).

| Campo | Conteúdo |
|---|---|
| `subject` | Identificador do participante, em texto |
| `generated_at` | Data e hora em formato ISO |
| `model.iauc_mae` | MAE médio por participante, em mg/dL·min |
| `model.n_eval` | Total de refeições usadas na avaliação do modelo |
| `model.n_features` | Número de features do modelo |
| `days` | Três itens, com `day` de 1 a 3 |
| `days[].opportunities` | Uma ou duas sugestões por dia |
| `disclaimer` | Aviso geral |

Cada sugestão tem os campos abaixo.

| Campo | Conteúdo |
|---|---|
| `meal_type` | `breakfast`, `lunch`, `dinner` ou `snack` |
| `time_window` | Intervalo no formato `HH:MM-HH:MM`, com início antes do fim |
| `current` e `recommended` | Calorias em kcal e macronutrientes em gramas, nos campos `calories`, `carbs_g`, `protein_g`, `fat_g` e `fiber_g` |
| `changes` | Lista com a descrição das mudanças |
| `predicted_iauc_current` e `predicted_iauc_recommended` | iAUC previsto antes e depois, em mg/dL·min |
| `predicted_reduction` | Diferença entre as duas previsões, em mg/dL·min |
| `confidence` | `low`, `medium` ou `high` |
| `safety.flags` e `safety.notes` | Indicadores e notas das regras de segurança |

`validate_subject_payload`, em `recommender/output.py`, confere os campos e os valores. Campos extras são aceitos. O plano evita dois itens do mesmo tipo no mesmo dia, mas o validador não verifica essa regra. O JSON não informa se a refeição típica veio do histórico individual ou de outros participantes.

## Testes

Com o ambiente virtual ativado, execute estes comandos na raiz.

```bash
pytest -q
python -m compileall -q src
```

O primeiro executa os testes e o segundo verifica a sintaxe. São 47 funções de teste. O pytest mostra mais casos porque uma parte delas roda com entradas diferentes. Os testes não precisam dos dados brutos nem do modelo salvo.

| Arquivos | O que verificam |
|---|---|
| `test_cli.py` | Saídas, códigos de saída e erros dos comandos, com etapas simuladas |
| `test_data_cgm.py` | Interpolação de lacunas |
| `test_model_artifacts.py` | Tempo desde a última refeição, gravação do modelo e valores ausentes no JSON |
| `test_recommender_*.py` | Refeição típica, opções, filtros, segurança, escolha das sugestões, plano, JSON e resumo da avaliação |
| `test_repo_hygiene.py` | Caminhos no código, features, arquivos versionados e divisão dos participantes |
| `test_smoke.py` | Leitura dos dados, cálculo do alvo e comandos |

No teste dos comandos em `test_smoke.py`, o preparo, o treino, os relatórios e a geração do plano são substituídos por versões simuladas. Ele não testa o pipeline completo com dados reais. Os testes do alvo também não verificam todos os valores do iAUC.

O treino do XGBoost, as métricas, os modelos de comparação, `rank_candidates` e `evaluate_recommender` não têm testes diretos. Alguns testes usam um MAE antigo, de cerca de 2012,4, como dado simulado. Esse número não é o resultado atual.

### Regras para novos arquivos

`test_repo_hygiene.py` também verifica estas regras.

- Arquivos Python em `src/` e `tests/` não podem ter caminhos fixos que correspondam ao padrão do teste, como os que começam com `/home/`, `/tmp/` ou `/opt/`. A regra vale também para comentários e docstrings.
- O Git não pode ter arquivos dentro de `CGMacros/` nem com as extensões `.pkl`, `.pickle`, `.joblib`, `.parquet`, `.db`, `.sqlite` ou `.log`.
- Os nomes proibidos pelo teste não podem aparecer na lista de features.
- Cada participante precisa aparecer uma vez no teste, sem estar no treino do mesmo fold. Essa verificação usa 45 participantes fictícios.

A regra de caminhos não vale para arquivos Markdown. Já a regra de extensões vale para todo o repositório, inclusive `docs/`.

## Limitações conhecidas do código

Os três primeiros itens foram confirmados pela leitura do código. No terceiro, as contas das reduções de 30% e 10% também foram feitas. Não foi possível medir a frequência desses casos nos dados reais.

1. **Mudança apenas na gordura.** O recomendador pode aumentar ou reduzir a gordura em 5 g, mas `describe_changes`, em `recommender/output.py`, não descreve essa mudança. O texto diz "manter macronutrientes atuais", embora o valor de `recommended.fat_g` seja diferente. O participante 12 não tem esse caso no exemplo salvo.
2. **Horário perto da meia-noite.** `build_time_window`, em `recommender/ranking.py`, pode criar uma janela como `23:15-00:15`. A função `_require_time_window`, em `recommender/output.py`, exige que o início seja menor que o fim e rejeita esse horário. Se a opção for escolhida, o plano inteiro do participante falha.
3. **Arredondamento na redução de carboidratos.** `assess_candidate_safety`, em `recommender/safety.py`, recalcula a redução e verifica se ela passa do limite. Com 59,5 g ou 66 g, uma redução de 30% vira `0.30000000000000004` e é bloqueada. Com 80 g, vira `0.3` e não é bloqueada por essa regra. Com 66 g, uma redução de 10% vira `0.10000000000000002` e é bloqueada se a glicose média anterior estiver de 70 até menos de 90 mg/dL. Por isso, uma opção de 30% ou 10% pode não estar disponível mesmo estando no limite.
4. **Dados ausentes na segurança.** Sem a glicose anterior à refeição, `assess_candidate_safety` não aplica as regras de 70 e 90 mg/dL. Sem leituras no histórico, `history_tbr_pct` retorna 0. O resultado não traz uma flag que mostre a falta desses dados.

Antes de corrigir algum desses pontos, crie um teste para o caso. Depois, verifique se a mudança altera as opções, o exemplo ou a avaliação salva.

## Antes de enviar uma alteração

1. Execute os testes e a verificação de sintaxe.
2. Use `git status` e `git diff` para ver se há dados, modelos ou JSONs alterados sem querer.
3. Se os resultados mudarem, compare os novos JSONs com os anteriores e atualize [resultados.md](resultados.md).
4. Se uma regra do preparo, do modelo ou do recomendador mudar, atualize [metodologia.md](metodologia.md).

O [SERVIDOR.md](../SERVIDOR.md) tem o procedimento de execução no servidor. O [PLANO_IMPLEMENTACAO.md](../PLANO_IMPLEMENTACAO.md) registra o planejamento e as decisões do projeto. Alguns trechos do plano não correspondem ao código atual. Para saber como o programa funciona hoje, confira o código e a metodologia.
