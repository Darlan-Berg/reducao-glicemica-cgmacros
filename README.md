# CGMacros Meal Recommender

## Problema

Dado o histórico de **6 dias** de um participante, o projeto recomenda **1–2 oportunidades de mudança alimentar por dia** para os **3 dias seguintes**, no nível de **nutrientes e timing**, com o objetivo de reduzir a exposição glicêmica pós-prandial.

Pergunta orientadora:

> Quais mudanças aproximadamente isocalóricas na composição e no horário das refeições tendem a reduzir o iAUC pós-prandial dos próximos 3 dias, para este participante?

**Escopo:** preparação de dados, modelo de refeição, recomendador de hábitos alimentares, CLI Python, README e teste smoke.

**Fora do escopo:** recomendação de atividade física, previsão de TIR/TBR/TAR, alimentos específicos, receitas, cardápios fechados, índice/carga glicêmica, sódio, grupos alimentares, fotos de refeições, microbioma, ajuste de medicação, alegação causal, deep learning e demo interativa. Atividade é usada apenas como contexto pré-refeição.

## Dados

- 45 participantes e 1.706 refeições.
- IDs 1–49, com ausência de 24, 25, 37 e 40.
- Dexcom é o sensor primário. Libre é armazenado separadamente para eventual análise de sensibilidade, mas essa análise não foi implementada nesta versão.
- Grade temporal comum de 5 min; datas originais foram deslocadas em ±365–720 dias, então dia da semana e estação não são usados.
- Alvo principal: iAUC positivo de 0–2 h acima da glicemia pré-refeição, em mg/dL·min.
- Dados brutos ficam fora do Git. Os artefatos processados ficam em `artifacts/processed/`, os modelos em `artifacts/models/` e as métricas em `artifacts/metrics/`.

## Instalação

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

Use o Python `>=3.11` disponível (por exemplo, `python3` ou `python3.11`); o projeto foi validado em Python 3.14. O pacote exige Python `>=3.11`. As dependências também estão listadas em `requirements.txt`. Não instalar PyTorch ou TensorFlow.

Configurações de execução:

| Variável | Padrão | Descrição |
|---|---:|---|
| `CGMACROS_SEED` | `42` | Semente global para Python e NumPy |
| `CGMACROS_N_JOBS` | `4` | Paralelismo usado pelo modelo |
| `CGMACROS_LOG_LEVEL` | `INFO` | Nível de log da CLI |

## Uso

O pipeline completo é executado pela CLI:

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

`prepare` salva os Parquets processados, `splits.json` e `qc.json`. `train-meal` executa a ablação, salva o bundle final e gera as métricas e análises de erro. `demo` imprime um resumo textual do plano; `--json` imprime o mesmo plano em JSON válido.

A API de preparação também pode ser chamada diretamente:

```python
from cgmacros.pipelines.prepare import prepare

report = prepare("/caminho/para/CGMacros", "artifacts")
```

Testes e verificação de sintaxe:

```bash
pytest -q
python -m compileall src
```

A suíte não depende de artefatos gerados por `prepare`; os testes de splits usam dados sintéticos.

Trecho de `examples/subject_12.json`:

```json
{
  "subject": "12",
  "generated_at": "2026-11-27T12:00:00Z",
  "model": {
    "iauc_mae": 2010.5,
    "n_eval": 1211,
    "n_features": 30
  },
  "days": [
    {
      "day": 1,
      "opportunities": [
        {
          "meal_type": "lunch",
          "time_window": "13:42-14:42",
          "current": {
            "calories": 563.25,
            "carbs_g": 59.5,
            "protein_g": 38.0,
            "fat_g": 19.25,
            "fiber_g": 8.0
          },
          "recommended": {
            "calories": 563.25,
            "carbs_g": 59.5,
            "protein_g": 38.0,
            "fat_g": 19.25,
            "fiber_g": 8.0
          },
          "changes": [
            "antecipar horário em 30 min"
          ],
          "predicted_iauc_current": 4729.2,
          "predicted_iauc_recommended": 3693.4,
          "predicted_reduction": 1035.8,
          "confidence": "high",
          "safety": {
            "flags": [
              "t2d_monitoring"
            ],
            "notes": [
              "não alterar medicação",
              "mudanças alimentares exigem acompanhamento",
              "não prometer perda de peso"
            ]
          }
        },
        {
          "meal_type": "breakfast",
          "time_window": "08:52-09:52",
          "current": {
            "calories": 446.5,
            "carbs_g": 66.0,
            "protein_g": 22.0,
            "fat_g": 10.5,
            "fiber_g": 0.0
          },
          "recommended": {
            "calories": 446.5,
            "carbs_g": 66.0,
            "protein_g": 22.0,
            "fat_g": 10.5,
            "fiber_g": 5.0
          },
          "changes": [
            "aumentar fibra em ~5 g"
          ],
          "predicted_iauc_current": 7394.9,
          "predicted_iauc_recommended": 6236.6,
          "predicted_reduction": 1158.3,
          "confidence": "high",
          "safety": {
            "flags": [
              "t2d_monitoring"
            ],
            "notes": [
              "não alterar medicação",
              "mudanças alimentares exigem acompanhamento",
              "não prometer perda de peso"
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

- Regressão do iAUC por refeição com XGBoost e parâmetros fixos, transformação `identity` e 30 features no bundle final.
- Features permitidas: CGM pré-refeição, macros ajustados, razões de macros, tipo de refeição, horário, dados estáticos e atividade prévia.
- Features proibidas: CGM pós-refeição, atividade pós-refeição, refeições futuras, `subject`, caminho de imagem e qualquer informação posterior ao início da refeição.
- Validação com `GroupKFold(n_splits=5)` por participante, sem misturar participantes entre treino e teste.
- Baselines: média por participante (para participantes de teste, usa a média global dos participantes de treino, pois o `GroupKFold` mantém o participante inteiro fora do treino), regressão linear com carboidratos e Ridge com CGM pré-refeição mais carboidratos.
- Ablação: a variante sem atividade prévia foi selecionada porque teve MAE menor (2010,5 contra 2022,7 mg/dL·min).
- As maiores importâncias `gain` foram `diabetes_status_t2d`, `meal_type_breakfast` e `fasting_glucose`.

## Resultados

Métricas out-of-fold em 1.211 refeições elegíveis de 44 participantes. A tabela reporta a média das métricas por participante; para referência, o MAE e o RMSE pooled são 2033,7 e 2839,1.

| Modelo | MAE | RMSE | Spearman |
|---|---:|---:|---:|
| Média por participante | 2541,8 | 3062,8 | — |
| Carboidratos | 2489,7 | 3010,0 | 0,3525 |
| CGM pré + carboidratos | 2489,0 | 3008,4 | 0,2122 |
| XGBoost com atividade | 2022,7 | 2577,2 | 0,5837 |
| XGBoost sem atividade | 2010,5 | 2576,2 | 0,6010 |

A avaliação offline do recomendador aplica as mesmas regras de segurança e redução mínima de 5% ao modelo e às heurísticas. O modelo teve 107 grupos elegíveis, redução preditiva média de 1102,0 mg/dL·min e taxa segura de 100%. Em 46 grupos pareados, a redução preditiva média foi 1400,9 mg/dL·min para o modelo contra 916,4 da melhor heurística (`time_minus_30`), ganho de 484,5 mg/dL·min e 11,8 p.p. Os números completos estão em `artifacts/metrics/meal.json`, `artifacts/metrics/ablation.json`, `artifacts/metrics/error_analysis.json` e `artifacts/metrics/recommender_evaluation.json`.

## Limitações

- Refeições são auto-relatadas; macros são estimados.
- O sistema não recomenda alimentos específicos, receitas ou cardápios.
- As estimativas são associacionais e não causais; não há contrafactual intervencionista.
- Não há recomendação nem ajuste de medicação.
- Atividade é usada apenas como contexto pré-refeição e permanece do horário de referência quando o horário da refeição é deslocado.
- A amostra tem apenas 45 participantes e 6 dias de histórico por participante.
- Há sobreposição de refeições em 25,6% dos casos; essas refeições são excluídas do conjunto primário.
- Fibra é zero ou ausente em aproximadamente 34% das refeições; o valor ausente não é imputado automaticamente como zero.
- Dexcom e Libre apresentam discrepância mediana de −32,2 mg/dL; isso motivou o uso de Dexcom como sensor primário.
- Fallbacks populacionais têm suporte menor e confiança reduzida em relação às refeições típicas do participante.
- Modelo único; não há estimativa de incerteza preditiva por ensemble. O campo `confidence` reflete o suporte histórico da refeição típica, não um intervalo de confiança.
- A análise de sensibilidade com Libre não foi implementada nesta versão; o sensor primário é Dexcom.
- O erro é maior em T2D (2545,7) e café da manhã (2527,9).

## Ética e segurança

- CGM pré-refeição abaixo de 70 mg/dL bloqueia redução de carboidrato.
- CGM pré-refeição entre 70 e 90 mg/dL evita redução agressiva e prioriza fibra/proteína.
- Histórico de TBR acima de 4% sinaliza risco e reduz a agressividade das mudanças.
- Participantes com T2D recebem aviso de que mudanças alimentares exigem acompanhamento profissional.
- Não são recomendadas dietas extremas, não se promete perda de peso e não se alega causalidade.
- O disclaimer aparece na CLI e neste README.

**Disclaimer:** estimativa associacional; não é prescrição médica. Não altere medicação ou tratamento sem orientação de um profissional de saúde.
