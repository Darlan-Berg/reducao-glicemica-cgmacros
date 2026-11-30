# Resultados

Este documento apresenta os resultados salvos no repositório e o que pode ser concluído a partir deles. Os cálculos e termos estão explicados em [metodologia.md](metodologia.md).

## De onde vêm os números

| Resultado | Arquivo | Chave |
|---|---|---|
| Modelo final | [meal.json](../artifacts/metrics/meal.json) | `summary` e `per_subject` |
| Modelos de comparação | [meal.json](../artifacts/metrics/meal.json) | `baselines` |
| Teste com e sem atividade | [ablation.json](../artifacts/metrics/ablation.json) | `with_activity` e `without_activity` |
| Erro por grupo e tipo de refeição | [error_analysis.json](../artifacts/metrics/error_analysis.json) | `overall`, `by_status`, `by_meal_type` e `by_status_meal_type` |
| Importância das features | [feature_importance.json](../artifacts/metrics/feature_importance.json) | `rows` |
| Simulação do recomendador | [recommender_evaluation.json](../artifacts/metrics/recommender_evaluation.json) | `strategies` e `comparison` |

Os valores foram arredondados. As contagens de participantes em que cada modelo teve erro menor foram feitas a partir de `per_subject`. O pipeline não foi executado de novo para escrever este documento, porque os dados brutos não estão no repositório.

MAE, RMSE e iAUC estão em mg/dL·min. Spearman não tem unidade.

## Previsão do iAUC

A avaliação tem 1.211 refeições de 44 participantes. O participante 7 não aparece nas métricas. Sem os dados brutos, não é possível confirmar o motivo.

A tabela mostra a média das métricas calculadas para cada participante, usando previsões out-of-fold.

| Modelo | MAE | RMSE | Spearman |
|---|---:|---:|---:|
| Média das refeições de treino (`subject_mean`) | 2541,8 | 3062,8 | não calculado |
| Regressão com carboidratos | 2489,7 | 3010,0 | 0,3525 |
| Ridge com glicose anterior e carboidratos | 2489,0 | 3008,4 | 0,2122 |
| XGBoost com atividade | 2022,7 | 2577,2 | 0,5837 |
| XGBoost sem atividade, modelo final | 2010,5 | 2576,2 | 0,6010 |

O Spearman de `subject_mean` não foi calculado porque a previsão é igual para todas as refeições de um mesmo participante.

O MAE do modelo final foi 478,5 menor que o da Ridge, uma diferença de 19,2%. O modelo final teve MAE menor que o da Ridge em 37 participantes e maior em 7 (5, 13, 22, 23, 29, 38 e 45). Na comparação com a regressão de carboidratos, o MAE da regressão foi menor em 8 participantes, os sete anteriores e o 42. Na comparação com a média das refeições de treino, o resultado foi o mesmo, com os mesmos 8 participantes.

O erro também variou entre os participantes. O desvio padrão do MAE foi 822,3. O menor MAE foi 809,5, no participante 4, e o maior foi 3983,6, no participante 33. Não foram calculados intervalos de confiança nem testes estatísticos para as diferenças entre os modelos.

### Média por participante e por refeição

O MAE de 2010,5 e o RMSE de 2576,2 são médias por participante. Quando todas as refeições têm o mesmo peso, o MAE é 2033,7 e o RMSE é 2839,1. Os dois cálculos usam as mesmas previsões, mas respondem a perguntas diferentes.

O iAUC médio calculado a partir do CGM foi 3356,3, e o previsto foi 3310,7. No arquivo, `bias` é o valor calculado menos o previsto. O resultado de 45,6 indica que, na média de todas as refeições, o modelo previu um valor um pouco abaixo do calculado.

## Uso dos dados de atividade

O modelo com atividade teve MAE de 2022,7. Sem atividade, o MAE foi de 2010,5, uma diferença de 12,2 ou 0,6%. Pela regra do projeto, a atividade só seria mantida se diminuísse o MAE, então ela ficou fora do modelo final.

O desvio padrão do MAE entre participantes foi menor com atividade, 781,0 contra 822,3. A comparação usou só esse conjunto de features e esses participantes, sem teste estatístico. Ela não permite concluir que dados de atividade não ajudam a prever o iAUC em geral. As escolhas do modelo e o resultado final usam os mesmos folds, como explicado na [metodologia](metodologia.md#separação-entre-treino-e-teste).

## Erro em cada grupo

Os grupos abaixo foram definidos pela HbA1c, sem usar um diagnóstico registrado.

| Grupo | Refeições | Participantes | MAE | Spearman |
|---|---:|---:|---:|---:|
| `t2d` | 382 | 14 | 2545,7 | 0,6855 |
| `prediabetes` | 445 | 15 | 1986,4 | 0,5171 |
| `healthy` | 384 | 15 | 1535,0 | 0,6061 |

| Tipo de refeição | Refeições | Participantes | MAE | Spearman |
|---|---:|---:|---:|---:|
| Café da manhã | 391 | 44 | 2527,9 | 0,5238 |
| Jantar | 272 | 44 | 2021,1 | 0,2680 |
| Almoço | 403 | 44 | 1644,4 | 0,6857 |
| Lanche | 145 | 35 | 1549,5 | 0,3163 |

Ao combinar grupo e tipo de refeição, o maior MAE foi 3540,2, em 123 cafés da manhã de 14 participantes do grupo `t2d`. O segundo maior foi 2756,8, em 97 jantares desse grupo. O menor Spearman foi 0,0812, nos jantares do grupo `healthy`, com 74 refeições de 15 participantes.

Algumas combinações têm poucos dados. Há, por exemplo, 25 lanches de 8 participantes do grupo `t2d`. Um MAE maior também pode estar ligado à faixa de valores do iAUC em cada grupo, então essa medida sozinha não mostra a causa da diferença.

Os modelos de comparação não foram avaliados por grupo ou tipo de refeição. Por isso, não dá para dizer se o XGBoost teve erro menor que o deles em cada subgrupo.

## Importância das features

As cinco features com maior importância pelo `gain` do modelo final estão na tabela. Esse valor mostra quanto cada feature contribuiu para as divisões das árvores no treino.

| Feature | Parte do gain |
|---|---:|
| `diabetes_status_t2d` | 20,7% |
| `meal_type_breakfast` | 19,1% |
| `fasting_glucose` | 5,7% |
| `hba1c` | 4,8% |
| `fiber_carb_ratio` | 4,4% |

Esse resultado não mostra se uma feature aumenta ou diminui o iAUC nem indica relação de causa. O grupo `t2d` é definido pela HbA1c, que também é uma feature, então as duas trazem informações parecidas. O `PLANO_IMPLEMENTACAO.md` tem percentuais um pouco diferentes. Esta tabela segue o JSON atual.

## Simulação do recomendador

A simulação tem 176 combinações de participante e tipo de refeição. Em 107 delas, ou 60,8%, houve pelo menos uma opção que atendeu aos critérios do recomendador.

O `eligible_rate` do modelo aparece como 1,0 no JSON porque esse cálculo já começa pelas 107 combinações com opção elegível. O valor não representa a cobertura das 176 combinações.

Nessas 107 combinações, a redução média prevista foi 1102,0 mg/dL·min e a mediana foi 965,6. A média das reduções relativas foi 32,2%, e as calorias mudaram 3,3% em média. Esses valores vêm da simulação e não foram medidos após mudanças reais na alimentação.

### Comparação com regras simples

A regra simples escolhida para a comparação foi antecipar a refeição em 30 minutos (`time_minus_30`). Ela e o recomendador tinham opções elegíveis em 46 combinações.

| Medida | Recomendador | Antecipar 30 minutos |
|---|---:|---:|
| Redução média prevista | 1400,9 | 916,4 |

A diferença foi de 484,5 mg/dL·min, e a diferença entre as reduções relativas médias foi de 11,8 pontos percentuais.

O mesmo modelo escolheu as opções e calculou os valores da comparação. As mudanças usadas nas regras simples também fazem parte das opções avaliadas pelo recomendador, o que favorece o recomendador. Como a escolha considera outros fatores além da redução prevista, ele não tem necessariamente o maior valor em todos os casos. O resultado não mostra que uma estratégia reduz mais a glicose na prática.

### Segurança na simulação

O campo `safe_rate` é 1,0 para o recomendador porque as opções que não passam pelas regras de segurança são retiradas antes do cálculo. O mesmo filtro é usado nas quatro regras simples com mudança. Esse valor indica que as opções analisadas passaram pelas regras do programa, mas não é uma taxa de segurança clínica.

O 0,0 de `no_change` aparece porque a opção sem mudança não atende à redução mínima de 5% e fica sem registros elegíveis. Ele não quer dizer que manter a refeição seja inseguro.

### Erro calculado na simulação

O campo `observed_iauc_mae` do recomendador é 1810,7. Ele compara o iAUC da última refeição usada como contexto com a previsão para a refeição típica, que pode ter outra composição. Além disso, o modelo já tinha sido treinado com as refeições elegíveis. Esse valor não substitui o MAE OOF de 2010,5 e não mede o resultado das sugestões.

## Exemplo do participante 12

O arquivo [subject_12.json](../examples/subject_12.json) tem 3 dias com 2 sugestões em cada um. As reduções previstas vão de 459,6 a 1402,6 mg/dL·min. O MAE do modelo é 2010,5 no conjunto geral e 1870,4 para esse participante. O JSON do exemplo mostra o valor geral.

As reduções são menores que esses dois erros médios, mas as medidas são diferentes. O MAE mede o erro na previsão de uma refeição, enquanto a redução é a diferença entre duas previsões do mesmo modelo. O erro dessa diferença não foi calculado. Comparar os dois valores não prova que exista um efeito nem que ele seja zero, mas as reduções devem ser interpretadas com cautela.

## O que os resultados não mostram

- As reduções não são efeitos causais. Ninguém seguiu as sugestões em um estudo para comparar o resultado.
- A avaliação do recomendador não usa dados separados do treino do modelo final.
- O plano completo não foi avaliado, nem a soma das mudanças nos 3 dias.
- A segurança clínica e a adesão às sugestões não foram avaliadas.
- Não há teste com uma amostra externa nem estimativa da incerteza de cada previsão.
- As métricas não incluem refeições com outra refeição registrada a até 120 minutos.

Na validação descrita aqui, o XGBoost teve um MAE médio menor que os três modelos de comparação, mas isso não aconteceu para todos os participantes. Esse resultado trata da previsão do iAUC. Ele não mostra que seguir uma sugestão reduziria a glicose.

## Outros números registrados no projeto

Os valores abaixo vieram dos textos do projeto. Os dados brutos e o `qc.json` necessários para conferi-los não estão no repositório.

| Informação | Valor registrado |
|---|---:|
| Participantes | 45 |
| Refeições | 1.706 |
| Refeições com alvo válido, antes de retirar sobreposições | 1.645 |
| Refeições com sobreposição | 25,6% |
| Refeições com fibra zero ou ausente | cerca de 34% |
| Diferença mediana entre sensores, Libre menos Dexcom | -32,2 mg/dL |

Os macronutrientes fazem parte dos registros alimentares e são estimados, segundo a documentação anterior do projeto. Possíveis erros nesses registros também podem afetar o modelo.
