# Metodologia

Este documento explica como os dados são preparados, como o modelo é treinado e como as sugestões são escolhidas. A descrição segue o código atual. Os números obtidos estão em [resultados.md](resultados.md), e as instruções de uso estão no [guia de desenvolvimento](guia-desenvolvimento.md).

## Termos usados

| Termo | Significado |
|---|---|
| CGM | Monitor contínuo de glicose. Os dados têm leituras de dois sensores, Dexcom e Libre. |
| iAUC | Área incremental sob a curva de glicose. Mede o quanto a glicose ficou acima do valor anterior à refeição. |
| HbA1c | Hemoglobina glicada, um exame de sangue usado aqui para separar os participantes em três grupos. |
| TBR | Percentual de leituras de glicose abaixo de 70 mg/dL. |
| MAE | Média dos erros absolutos. Quanto menor, mais perto a previsão ficou do valor calculado a partir do CGM. |
| RMSE | Medida de erro que dá mais peso aos erros grandes. |
| Spearman | Correlação que compara a ordem dos valores previstos com a ordem dos valores calculados. |
| Baseline | Modelo simples usado como comparação. O termo também aparece em "glicose de base", que é a glicose antes da refeição. |
| Fold | Uma das partes em que os participantes são divididos na validação. |
| Out-of-fold (OOF) | Previsão feita para um participante que não estava no treino daquele fold. |

## Dados

O preparo usa o arquivo `bio.csv`, com as informações de cada participante, e um CSV por participante com glicose, refeições e atividade. Os dados de microbioma, saúde intestinal e as fotos das refeições não são usados no modelo.

Os dados brutos não estão no repositório. Segundo a documentação do projeto, são 45 participantes e 1.706 refeições. O `qc.json` com as contagens do preparo também não foi versionado, então não foi possível conferir esses dois totais. As métricas salvas se referem a 1.211 refeições de 44 participantes.

A documentação do projeto também diz que as datas foram deslocadas. Por isso, o modelo não usa dia da semana nem estação do ano. A hora do dia é usada.

### Grupos de participantes

O campo `diabetes_status` é calculado só com a HbA1c.

| Grupo | HbA1c |
|---|---|
| `healthy` | Abaixo de 5,7% |
| `prediabetes` | De 5,7% até menos de 6,5% |
| `t2d` | 6,5% ou mais |

Essa divisão não usa um diagnóstico médico registrado. Quando a documentação fala em T2D (diabetes tipo 2), ela se refere a esse grupo. O dicionário de dados informa a HbA1c em mmol/mol, mas a faixa de valores que ele apresenta, de 4,6 a 8,5, e os cortes do código correspondem a uma escala em porcentagem.

O preparo é interrompido se faltar algum valor usado do `bio.csv`. O HOMA-IR é calculado como insulina × glicose em jejum / 405.

### Glicose

As leituras são colocadas em uma grade de 5 minutos para cada participante. Só entram as leituras com horário igual a um ponto da grade, sem média nem busca pela leitura mais próxima.

Lacunas de até dois pontos seguidos são preenchidas por interpolação linear. Lacunas maiores e valores ausentes no começo ou no fim da série continuam vazios. O campo `cgm_mask` indica se havia um valor do Dexcom naquele ponto antes dessa interpolação. Ele não permite saber se o valor já tinha sido interpolado no arquivo original.

As features e o alvo usam o Dexcom. O Libre passa pela mesma interpolação e é salvo, mas não substitui o Dexcom. A análise de sensibilidade com o Libre não foi feita.

### Refeições

Cada linha com `meal_type` preenchido é tratada como uma refeição. Os tipos aceitos são café da manhã, almoço, jantar e lanche. Linhas próximas não são agrupadas.

Calorias e macronutrientes são multiplicados pelo percentual consumido, quando ele está entre 0 e 100. Se esse valor estiver ausente ou fora da faixa, o código considera 100% e marca a refeição com uma flag. A flag de fibra é usada tanto para valor ausente quanto para valor menor ou igual a zero, sem mudar o dado original.

As flags de fibra, quantidade consumida e valores fora da faixa não retiram refeições do treino.

### Atividade

A atividade usa a mesma grade de 5 minutos, e os valores de MET (equivalente metabólico) do arquivo são divididos por 10. As features usam os 24 pontos de 120 a 5 minutos antes da refeição. Elas foram testadas, mas não fazem parte do modelo final.

## Alvo do modelo

O modelo prevê o campo `iauc_0_2h`, em mg/dL·min. O horário da refeição é arredondado para baixo, para o ponto mais próximo da grade de 5 minutos. Esse ponto é chamado de t0.

1. A glicose de base é a média das leituras de 15, 10 e 5 minutos antes de t0. Pelo menos duas precisam estar presentes antes da interpolação do projeto.
2. A janela depois da refeição vai de 0 a 120 minutos e tem 25 pontos.
3. Em cada ponto, a glicose de base é subtraída da glicose. Diferenças negativas viram zero.
4. Os valores são somados e multiplicados por 5 minutos.

$$
iAUC = \sum_{k=0}^{24} \max(G_k - G_{base}, 0) \times 5
$$

O cálculo soma retângulos e não usa a regra do trapézio. Como são 25 pontos de 5 minutos, os pesos somam 125 minutos, embora a janela tenha 120. Se a glicose ficasse sempre 10 mg/dL acima da base, por exemplo, o resultado seria 1.250 mg/dL·min. É preciso considerar essa diferença ao comparar os valores com os de outros trabalhos.

Para entrar na modelagem, a refeição precisa atender a estes critérios.

- Ter uma glicose de base válida.
- Ter pelo menos 80% dos 25 pontos presentes antes da interpolação do projeto, ou seja, 20 pontos.
- Ter valor nos 25 pontos depois da interpolação.
- Não ter outra refeição do mesmo participante a até 120 minutos, antes ou depois.

O último critério reduz a influência de uma refeição sobre a outra. Ele também depende de refeições futuras, que não seriam conhecidas no momento da previsão. Por isso, as métricas valem para refeições isoladas segundo esse critério.

O preparo também calcula o pico em relação à base, a glicose após 2 horas e o tempo até o pico. Esses valores não são alvos do modelo.

## Features

O projeto monta 37 features. O modelo final usa 30 e deixa de fora as 7 de atividade.

| Grupo | Quantidade | Conteúdo |
|---|---:|---|
| Glicose e refeição anterior | 5 | Média, mínimo e máximo da glicose nos 15 minutos anteriores, inclinação nos 30 minutos anteriores e tempo desde a última refeição |
| Macronutrientes e calorias | 5 | Calorias, carboidratos, proteínas, gorduras e fibras ajustados |
| Proporções | 4 | Carboidrato sobre a soma de carboidrato, proteína e gordura, fibra sobre carboidrato e proporção das calorias vindas de proteína e gordura |
| Tipo de refeição | 4 | Uma coluna para cada tipo |
| Horário | 2 | Seno e cosseno da hora do dia |
| Dados do participante | 10 | Idade, sexo, IMC, HbA1c, glicose em jejum, insulina, HOMA-IR e três colunas de grupo |
| Atividade, fora do modelo final | 7 | MET-min, minutos de atividade moderada e vigorosa, média e máximo da frequência cardíaca, tempo desde a última atividade e indicador de dados ausentes |

As features de glicose usam só pontos com `cgm_mask` igual a 1. Elas terminam 5 minutos antes de t0, assim como as de atividade. O tempo desde a última refeição considera todas as refeições anteriores do participante, inclusive as que não entraram na modelagem. Para as refeições usadas no treino, esse tempo é maior que 120 minutos ou está ausente, por causa do critério de sobreposição.

### Cuidados com vazamento de dados

Vazamento acontece quando o modelo recebe uma informação que não deveria conhecer na hora da previsão. O projeto divide os dados por participante e tem uma lista de colunas que não podem ser features. Entre elas estão o identificador, o horário original, as leituras dos sensores e os resultados após a refeição.

Essa lista confere só o nome das colunas. Ela não identificaria uma feature criada a partir de informação futura com outro nome. Também não é possível saber se a preparação dos arquivos originais usou leituras futuras para preencher lacunas. Nas refeições usadas no treino, `pre_cgm_mean_15` tem o mesmo cálculo da glicose de base. O valor já é conhecido antes da refeição, mas também faz parte do cálculo do alvo.

## Modelo e validação

O modelo é um XGBoost de regressão com 300 árvores, profundidade máxima 4, taxa de aprendizado 0,05 e amostragem de 80% das linhas e das colunas. Não há busca de hiperparâmetros nem parada antecipada. O próprio XGBoost lida com valores ausentes, e previsões negativas viram zero.

O treino compara duas formas de usar o alvo, sem transformação (`identity`) e com `log1p`, e fica com a de menor MAE. O modelo final usa `identity`. Os resultados de `log1p` não são salvos.

### Modelos de comparação

| Nome no código | Como funciona |
|---|---|
| `subject_mean` | Usa a média do participante no treino. Como os participantes de teste não estão no treino, sempre usa a média de todas as refeições do treino. |
| `carbs_linear` | Regressão linear com carboidratos ajustados. |
| `pre_cgm_carbs_ridge` | Ridge com a glicose média nos 15 minutos anteriores e os carboidratos ajustados. |

Os dois modelos com features preenchem valores ausentes com a mediana do treino. Nenhum dos três usa o tipo de refeição ou os dados do participante, que estão disponíveis para o XGBoost. A diferença entre os resultados não mostra quanto vem do algoritmo e quanto vem das informações extras.

### Separação entre treino e teste

A validação usa `GroupKFold` com 5 folds. Em cada fold, as refeições de um participante ficam só no treino ou só no teste. A divisão é feita com todos os participantes carregados, antes da seleção das refeições, e não é balanceada por grupo de HbA1c. A seed é salva em `splits.json`, mas não muda essa divisão. Ela é usada no XGBoost.

As métricas são calculadas para cada participante. O resumo usa a média desses valores, portanto todos os participantes com métrica válida têm o mesmo peso.

A escolha entre `identity` e `log1p` e a decisão de usar ou não atividade foram feitas com as mesmas previsões OOF que geraram o resultado final. Não há validação aninhada nem um conjunto de teste separado. Por isso, o MAE pode estar abaixo do erro esperado em novos participantes. O tamanho dessa diferença não foi medido.

Depois da validação, o modelo escolhido é treinado de novo com todas as refeições elegíveis. Essa versão é usada pelo recomendador.

## Recomendador

O recomendador simula mudanças em uma refeição e usa o modelo para comparar o iAUC previsto antes e depois.

### Refeição típica

O cálculo usa só refeições elegíveis. Para cada participante e tipo de refeição, a refeição típica é a mediana das refeições dos 6 dias até a última refeição elegível desse participante. São necessárias pelo menos 3 refeições e calorias estimadas acima de zero. As calorias são estimadas com 4 kcal por grama de carboidrato ou proteína e 9 kcal por grama de gordura.

Se esses requisitos não forem atendidos, o código usa as refeições do mesmo tipo feitas por participantes do mesmo grupo de HbA1c. Se isso também não for possível, usa as refeições do mesmo tipo feitas por todos os participantes. Nesses dois casos, o cálculo usa todo o período, inclui os dados do próprio participante e não aplica o limite de 6 dias. Assim, a refeição típica pode não representar só o histórico individual.

O limite de 6 dias vale apenas para a refeição típica individual. O treino usa todas as refeições elegíveis.

### Mudanças simuladas

| Item | Opções |
|---|---|
| Carboidratos | Manter ou reduzir 10%, 20% ou 30% |
| Fibras | Manter ou aumentar 5 g ou 10 g |
| Proteínas | Manter ou aumentar 5 g ou 10 g |
| Gorduras | Reduzir 5 g, manter ou aumentar 5 g |
| Horário | Manter ou antecipar 30 ou 60 minutos |

As opções precisam atender a estas regras.

- As calorias podem variar até 10% para mais ou para menos. Não há ajuste para manter exatamente o mesmo valor.
- A refeição deve ter pelo menos 20 g de carboidratos, e nenhum macronutriente pode ser negativo.
- Cada macronutriente deve ficar entre os percentis 5 e 95 das refeições usadas como referência. Essa verificação é feita para cada um separadamente, não para a combinação deles.

O gerador pode combinar até dois grupos de macronutrientes com uma mudança de horário. Na etapa de escolha, porém, só ficam as opções com no máximo uma mudança no total. Por isso, as combinações não aparecem no plano final.

### Comparação e escolha

A simulação usa como contexto a última refeição elegível do mesmo tipo. Se ela não existir, usa a última refeição elegível de qualquer tipo. Os macronutrientes e o tipo de refeição são substituídos pelos valores simulados. Em uma mudança de horário, também mudam a hora, a glicose anterior e o tempo desde a última refeição. Por isso, a diferença prevista não mostra apenas o efeito de antecipar a refeição.

As calorias simuladas vêm da fórmula acima, mas o treino usa as calorias ajustadas do arquivo. Quando uma proporção tem zero no denominador, o treino usa valor ausente e a simulação usa outra regra. O efeito dessas diferenças nas previsões não foi medido.

O score de cada opção é calculado assim.

```text
redução relativa = (iAUC previsto antes - iAUC previsto depois) / iAUC previsto antes
penalidade = 0,50 × |calorias novas / calorias originais - 1|
             + 0,02 × número de mudanças
             + 0,02 × (1 - confiança)
score = redução relativa - penalidade + ajuste de prioridade
```

O ajuste de prioridade só é usado quando as regras de segurança dão preferência a fibras e proteínas. Nesse caso, mudanças em fibra ou proteína ganham 0,03 e mudanças em carboidratos perdem 0,03.

Para entrar no plano, a opção precisa ter redução relativa prevista de pelo menos 5%, score maior que zero e passar pelas regras de segurança. Se nenhuma opção atender a esses critérios, o participante não recebe um plano.

### Confiança

O valor de confiança é `min(n / 3, 1)`, em que `n` é o número de refeições usadas na referência. Quando os dados vêm de outros participantes, o resultado é multiplicado por 0,75. Valores a partir de 0,9 recebem `high`, valores de 0,6 até menos de 0,9 recebem `medium` e os demais recebem `low`.

Essa confiança representa a quantidade de dados na referência. Ela não é um intervalo de confiança nem mede a incerteza da previsão.

### Plano de 3 dias

O plano tem 3 dias e até 2 sugestões por dia, sempre de tipos de refeição diferentes no mesmo dia. Um tipo que já apareceu em um dia anterior perde 0,02 no score usado para montar o plano. As sugestões podem se repetir quando restam menos de duas opções ainda não usadas.

Os dias são numerados de 1 a 3 e não correspondem a datas. O sistema não prevê a glicose nesses dias, não calcula o efeito somado das mudanças e não atualiza o plano com novos dados. O horário sugerido vem da refeição de referência e tem uma margem de 30 minutos para cada lado.

## Regras de segurança

As regras usam a glicose registrada antes do horário histórico da opção simulada. Elas não consultam a glicose atual de quem recebe o plano.

| Condição | O que o código faz |
|---|---|
| Glicose média anterior abaixo de 70 mg/dL | Bloqueia opções que reduzem carboidratos. Outras mudanças ainda são possíveis. |
| Glicose média anterior de 70 até menos de 90 mg/dL | Bloqueia reduções de carboidratos acima de 10% e dá preferência a fibras e proteínas. |
| TBR acima de 4% | Bloqueia reduções de carboidratos acima de 5% e dá preferência a fibras e proteínas. Com as opções atuais, isso bloqueia todas as reduções de carboidratos. |
| Grupo `t2d` | Inclui a flag `t2d_monitoring`, um aviso de acompanhamento e a nota para não prometer perda de peso. Não bloqueia opções por si só. |
| Redução de carboidratos acima de 30% ou calorias abaixo de 80% do valor original | Bloqueia a opção. |

O TBR usa todas as leituras do Dexcom presentes antes da interpolação, do início do histórico até o horário da opção. Ele não usa o limite de 6 dias. Se não houver leituras, o TBR passa a ser zero. Se faltar a glicose anterior à refeição, as regras de 70 e 90 mg/dL não são aplicadas. O sistema não emite um aviso específico nesses dois casos.

O sistema não recebe dados sobre medicamentos e não recomenda mudanças neles. A nota para não alterar medicamentos aparece no JSON do plano. A saída em texto mostra as flags e o aviso geral, mas não mostra as notas.

Essas regras limitam as opções do programa, mas não foram avaliadas clinicamente. Os comportamentos do código que precisam de atenção estão no [guia de desenvolvimento](guia-desenvolvimento.md#limitações-conhecidas-do-código).

## Avaliação do recomendador

A avaliação compara a opção de maior score com regras simples. Essas regras são reduzir 20% dos carboidratos, adicionar 5 g de fibra, adicionar 5 g de proteína ou antecipar a refeição em 30 minutos. Também há uma opção sem mudança. A avaliação considera cada combinação de participante e tipo de refeição, não o plano completo de 3 dias.

As opções do recomendador e as regras simples passam pelos critérios de segurança e de redução mínima de 5%. Só as opções do recomendador também precisam ter score maior que zero.

A comparação em pares usa as combinações em que tanto o recomendador quanto a regra simples têm uma opção elegível. A regra simples apresentada no resultado é a que teve a maior redução média prevista em seu próprio conjunto de pares. Esse conjunto pode mudar de uma regra para outra.

O mesmo modelo escolhe as opções e calcula as reduções usadas na comparação. Ele foi treinado com todas as refeições elegíveis, inclusive as usadas como contexto. Por isso, essa etapa é uma simulação e não mede o efeito real das sugestões. Os limites de interpretação estão em [resultados.md](resultados.md#o-que-os-resultados-não-mostram).
