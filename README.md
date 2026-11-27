# CGMacros Meal Recommender

## Problema

Dado o histórico de **6 dias** de um participante, o projeto recomenda **1–2 oportunidades de mudança alimentar por dia** para os **3 dias seguintes**, no nível de **nutrientes e timing**, com o objetivo de reduzir a exposição glicêmica pós-prandial.

Pergunta orientadora:

> Quais mudanças aproximadamente isocalóricas na composição e no horário das refeições tendem a reduzir o iAUC pós-prandial dos próximos 3 dias, para este participante?

**Escopo:** preparação de dados, modelo de refeição, recomendador de hábitos alimentares, CLI Python, README e teste smoke.

**Fora do escopo:** recomendação de atividade física, previsão de TIR/TBR/TAR, alimentos específicos, receitas, cardápios fechados, índice/carga glicêmica, sódio, grupos alimentares, fotos de refeições, microbioma, ajuste de medicação, alegação causal, deep learning, demo interativa e relatório separado. Atividade é usada apenas como contexto pré-refeição.

## Dados

- 45 participantes e 1.706 refeições.
- IDs 1–49, com ausência de 24, 25, 37 e 40.
- Dexcom é o sensor primário; Libre é usado apenas em análise de sensibilidade.
- Grade temporal comum de 5 min; datas originais foram deslocadas em ±365–720 dias, então dia da semana e estação não são usados.
- Alvo principal: iAUC positivo de 0–2 h acima da glicemia pré-refeição, em mg/dL·min.
- Dados brutos ficam fora do Git, em um diretório próprio no servidor. Artefatos processados, modelos e métricas ficam em `artifacts/`.

## Instalação

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

O pacote exige Python `>=3.11`. As dependências também estão listadas em `requirements.txt`. Não instalar PyTorch ou TensorFlow.

Configurações de execução:

| Variável | Padrão | Descrição |
|---|---:|---|
| `CGMACROS_SEED` | `42` | Semente global para Python e NumPy |
| `CGMACROS_N_JOBS` | `4` | Paralelismo usado pelo modelo |
| `CGMACROS_LOG_LEVEL` | `INFO` | Nível de log da CLI |

## Uso

Neste ponto, instalação, configuração determinística e a preparação em nível de biblioteca (`cgmacros.pipelines.prepare.prepare`) estão disponíveis; as interfaces CLI `prepare`, `train-meal` e `demo` entram em funcionamento com as tarefas seguintes do plano.

```python
from cgmacros.pipelines.prepare import prepare

report = prepare("/caminho/para/CGMacros", "artifacts")
```

Os comandos abaixo descrevem o pipeline previsto via CLI:

```bash
python -m cgmacros prepare \
  --data-root /caminho/para/CGMacros \
  --out artifacts

python -m cgmacros train-meal \
  --artifacts artifacts

python -m cgmacros demo \
  --subject 12 \
  --artifacts artifacts

python -m cgmacros demo \
  --subject 12 \
  --artifacts artifacts \
  --json
```

Testes e verificação de sintaxe:

```bash
pytest -q
python -m compileall src
```

Exemplo de saída:

```json
{
  "subject": "12",
  "generated_at": "2026-11-27T12:00:00",
  "model": {
    "iauc_mae": 18.4,
    "n_train": 1300,
    "n_features": 32
  },
  "days": [
    {
      "day": 1,
      "opportunities": [
        {
          "meal_type": "dinner",
          "time_window": "18:30-19:30",
          "current": {
            "calories": 700,
            "carbs_g": 80,
            "protein_g": 30,
            "fat_g": 25,
            "fiber_g": 4
          },
          "recommended": {
            "calories": 690,
            "carbs_g": 60,
            "protein_g": 38,
            "fat_g": 25,
            "fiber_g": 10
          },
          "changes": [
            "reduzir carboidratos em ~20%",
            "aumentar fibra em 5-10 g",
            "aumentar proteína em 5-8 g"
          ],
          "predicted_iauc_current": 42.0,
          "predicted_iauc_recommended": 31.0,
          "predicted_reduction": 11.0,
          "confidence": "medium",
          "safety": {
            "flags": [],
            "notes": [
              "recomendação condicional à atividade habitual",
              "não alterar medicação"
            ]
          }
        }
      ]
    }
  ],
  "disclaimer": "Estimativa associacional; não é prescrição médica."
}
```

## Modelo

- Regressão do iAUC por refeição com XGBoost e parâmetros fixos.
- Features permitidas: CGM pré-refeição, macros ajustados, razões de macros, tipo de refeição, horário, atividade prévia e dados estáticos.
- Features proibidas: CGM pós-refeição, atividade pós-refeição, refeições futuras, `subject`, caminho de imagem e qualquer informação posterior ao início da refeição.
- Validação com `GroupKFold(n_splits=5)` por participante; os mesmos folds são usados para modelos e recomendador.
- Baselines: média histórica por participante, regressão linear com carboidratos e Ridge com CGM pré-refeição mais carboidratos.
- Ablação: modelo com e sem atividade prévia. Se a atividade não melhorar, ela é removida e a decisão é documentada.

## Resultados

Os resultados serão preenchidos após o treino oficial. As métricas ficarão em `artifacts/metrics/meal.json` e as previsões out-of-fold em `artifacts/metrics/meal_predictions.csv`.

| Modelo | MAE | RMSE | Spearman |
|---|---:|---:|---:|
| Média por participante | — | — | — |
| Carboidratos | — | — | — |
| CGM pré + carboidratos | — | — | — |
| XGBoost sem atividade | — | — | — |
| XGBoost com atividade | — | — | — |

## Limitações

- Refeições são auto-relatadas; macros são estimados.
- O sistema não recomenda alimentos específicos, receitas ou cardápios.
- As estimativas são associacionais e não causais.
- Não há recomendação nem ajuste de medicação.
- Atividade é usada apenas como contexto pré-refeição.
- A amostra tem apenas 45 participantes e 6 dias de histórico por participante.
- Há sobreposição de refeições em 14,7% dos casos e essas refeições são excluídas do conjunto primário.
- Fibra é zero ou ausente em aproximadamente 34% das refeições; o valor ausente não é imputado automaticamente como zero.
- Dexcom e Libre apresentam discrepância mediana de −32,2 mg/dL; isso motivou o uso de Dexcom como sensor primário.

## Ética e segurança

- CGM pré-refeição abaixo de 70 mg/dL bloqueia redução de carboidrato.
- CGM pré-refeição entre 70 e 90 mg/dL evita redução agressiva e prioriza fibra/proteína.
- Histórico de TBR acima de 4% sinaliza risco e reduz a agressividade das mudanças.
- Participantes com T2D recebem aviso de que mudanças alimentares exigem acompanhamento profissional.
- Não são recomendadas dietas extremas, não se promete perda de peso e não se alega causalidade.
- O disclaimer aparece na CLI e neste README.

**Disclaimer:** estimativa associacional; não é prescrição médica. Não altere medicação ou tratamento sem orientação de um profissional de saúde.
