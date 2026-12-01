# CGMacros Meal Recommender

Este projeto usa dados de glicose e alimentação do CGMacros para prever a resposta glicêmica após uma refeição. A partir dessa previsão, ele simula pequenas mudanças nos nutrientes ou no horário e monta um plano de 3 dias, com até 2 sugestões por dia.

A pergunta do trabalho é a seguinte.

> Quais mudanças nos nutrientes ou no horário das refeições, com calorias parecidas, estão associadas a uma menor resposta glicêmica prevista para um participante?

A resposta glicêmica é medida pelo iAUC, que considera o quanto a glicose ficou acima do valor anterior à refeição durante as 2 horas seguintes. As reduções apresentadas são estimativas do modelo. Elas não foram testadas com pessoas que seguiram as sugestões.

O projeto não recomenda alimentos, receitas, cardápios, atividade física ou mudanças em medicamentos. Ele também não prevê a glicose ao longo dos próximos dias.

## Documentação

| Documento | Conteúdo |
|---|---|
| [Metodologia](docs/metodologia.md) | Dados, cálculo do iAUC, modelo, validação, sugestões e regras de segurança |
| [Resultados](docs/resultados.md) | Métricas, comparações, simulação e limites de interpretação |
| [Guia de desenvolvimento](docs/guia-desenvolvimento.md) | Instalação, comandos, organização do código, arquivos e testes |
| [Plano de implementação](PLANO_IMPLEMENTACAO.md) | Registro do planejamento e das decisões do projeto |
| [Execução no servidor](SERVIDOR.md) | Procedimento usado no servidor |
| [Exemplo em JSON](examples/subject_12.json) | Plano de 3 dias do participante 12 |

## Como funciona

1. O comando `prepare` organiza os dados de glicose, refeições, atividade e participantes.
2. O comando `train-meal` treina e avalia o modelo que prevê o iAUC.
3. O comando `demo` simula mudanças para um participante e mostra o plano de 3 dias.

A refeição usada como ponto de partida é calculada, sempre que possível, com as refeições elegíveis do próprio participante em uma janela de 6 dias. Se não houver dados suficientes, o projeto usa dados de outros participantes. O treino usa todas as refeições elegíveis, sem o limite de 6 dias.

O modelo final é um XGBoost com 30 features e não usa dados de atividade. Na validação, as refeições de um participante nunca aparecem no treino e no teste do mesmo fold. Os detalhes estão na [metodologia](docs/metodologia.md).

## Instalação

O projeto precisa de Python 3.11 ou mais recente. No Linux ou macOS, execute estes comandos na raiz do repositório.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Estas variáveis de ambiente são opcionais.

| Variável | Padrão | Uso |
|---|---:|---|
| `CGMACROS_SEED` | `42` | Seed do Python, do NumPy e do XGBoost |
| `CGMACROS_N_JOBS` | `4` | Número de threads do XGBoost |
| `CGMACROS_LOG_LEVEL` | `INFO` | Nível do log |

## Uso

Os dados brutos, os arquivos preparados e o modelo treinado não estão no Git. Em um clone novo, o `demo` só funciona depois que os dados forem obtidos e os comandos `prepare` e `train-meal` forem executados. A estrutura das pastas está no [guia de desenvolvimento](docs/guia-desenvolvimento.md#dados-brutos).

```bash
python -m cgmacros prepare --data-root /caminho/para/CGMacros --out artifacts
python -m cgmacros train-meal --artifacts artifacts
python -m cgmacros demo --subject 12 --artifacts artifacts
```

O `train-meal` acima sobrescreve os JSONs versionados em `artifacts/`. O guia mostra como usar outra pasta para testes.

Para ver o plano em JSON, use a opção `--json`. Esse formato também mostra os macronutrientes e as notas de segurança.

```bash
python -m cgmacros demo --subject 12 --artifacts artifacts --json
```

Para gerar um relatório visual, use `--html` com o caminho do arquivo. O HTML é autocontido, abre no navegador sem servidor e não precisa de internet. As opções `--json` e `--html` não podem ser usadas juntas.

```bash
python -m cgmacros demo --subject 12 --artifacts artifacts --html plano_12.html
```

Para executar os testes, use o comando abaixo. Eles não precisam dos dados brutos.

```bash
pytest -q
```

## Resultados

A avaliação do modelo usa 1.211 refeições de 44 participantes. Os valores são médias por participante, calculadas com previsões out-of-fold. MAE e RMSE estão em mg/dL·min.

| Modelo | MAE | RMSE | Spearman |
|---|---:|---:|---:|
| Média das refeições de treino | 2541,8 | 3062,8 | não calculado |
| Regressão com carboidratos | 2489,7 | 3010,0 | 0,3525 |
| Ridge com glicose anterior e carboidratos | 2489,0 | 3008,4 | 0,2122 |
| XGBoost com atividade | 2022,7 | 2577,2 | 0,5837 |
| XGBoost sem atividade, modelo final | 2010,5 | 2576,2 | 0,6010 |

O MAE do modelo final foi 19,2% menor que o da Ridge, mas a Ridge teve MAE menor em 7 dos 44 participantes. A escolha entre os modelos com e sem atividade usou os mesmos folds desses resultados. Por isso, o MAE pode estar abaixo do erro esperado em novos participantes.

Na simulação do recomendador, 107 das 176 combinações de participante e tipo de refeição tiveram pelo menos uma opção que atendeu aos critérios. O mesmo modelo escolhe as mudanças e calcula as reduções, então esses valores não medem um efeito real na glicose. A explicação completa está em [resultados.md](docs/resultados.md).

## Limitações

- O cálculo do iAUC soma 25 pontos de 5 minutos. É preciso considerar isso ao comparar os valores com outros trabalhos.
- As métricas não incluem refeições com outra refeição registrada a até 120 minutos.
- O grupo `t2d` é definido apenas pela HbA1c, sem usar um diagnóstico registrado.
- O erro muda entre participantes, grupos e tipos de refeição.
- O projeto não calcula a incerteza das previsões. O campo `confidence` mostra apenas a quantidade de dados usada na refeição típica.
- O Dexcom é usado nos cálculos. A análise com o Libre não foi feita.
- Não há teste com uma amostra externa nem avaliação do plano de 3 dias.
- Há comportamentos do código que ainda precisam de atenção. Eles estão no [guia de desenvolvimento](docs/guia-desenvolvimento.md#limitações-conhecidas-do-código).

## Segurança

O programa retira algumas opções com base na glicose anterior à refeição, no histórico abaixo de 70 mg/dL e no tamanho da mudança. Para o grupo `t2d`, o JSON também inclui um aviso sobre acompanhamento. As regras usam dados históricos e podem não ser aplicadas quando faltam leituras. Elas não foram avaliadas clinicamente.

**Este projeto não é uma prescrição médica. Não use as sugestões para mudar a alimentação, a medicação ou o tratamento sem orientação de um profissional de saúde.**

## Licença

O arquivo [LICENSE.txt](LICENSE.txt) contém a licença CC BY-NC-SA 4.0. O repositório não informa se ela vale para os dados, para o código ou para os dois.
