# Plano de Implementação — Recomendador de Hábitos Alimentares com CGMacros

**Status:** pronto para execução  
**Equipe:** 3 pessoas  
**Disponibilidade:** 4 h por pessoa por dia, durante 4 dias (48 pessoa-horas)  
**Servidor:** Ubuntu com 16 GB de RAM e acesso livre para instalar pacotes  
**Entrega:** código-fonte Python + CLI + README + teste smoke  
**Data:** 2026-11-27

---

## 1. Objetivo

Dado o histórico de **6 dias** de um participante, recomendar **1–2 oportunidades de mudança alimentar por dia** para os **3 dias seguintes**, no nível de **nutrientes e timing**, com o objetivo de reduzir a exposição glicêmica pós-prandial.

A pergunta do projeto é:

> Quais mudanças aproximadamente isocalóricas na composição e no horário das refeições tendem a reduzir o iAUC pós-prandial dos próximos 3 dias, para este participante?

O projeto **não** recomenda atividades físicas. Atividade é usada apenas como **contexto pré-refeição**.

### Métrica principal

- iAUC positivo de 0–2 h acima da glicemia pré-refeição.
- Secundários: pico pós-prandial e glicemia 2 h após a refeição.
- Resumo de 3 dias: soma dos iAUC previstos das refeições recomendadas.

### Fora do escopo

- Recomendação de atividade física.
- Previsão de TIR/TBR/TAR em 3 dias.
- Alimentos específicos, receitas ou cardápios fechados.
- Índice glicêmico, carga glicêmica, sódio ou grupos alimentares.
- Fotos de refeições.
- Microbioma e gut health.
- Ajuste de medicação.
- Alegação causal.
- Deep learning.
- Demo interativa.
- Relatório separado; o README é a documentação do código.

---

## 2. Decisões congeladas

| Tema | Decisão |
|---|---|
| Sensor primário | Dexcom |
| Sensor de sensibilidade | Libre |
| Grade temporal | 5 min |
| Unidade de modelagem | Refeição |
| Alvo principal | iAUC positivo 0–2 h |
| Modelo | XGBoost com parâmetros fixos |
| Validação | GroupKFold por participante |
| Recomendação | Nutrientes + timing, aproximadamente isocalórica |
| Atividade | Apenas features pré-refeição |
| Oportunidades | 1–2 por dia |
| Interface | CLI Python |
| Documentação | README |
| Deep learning | Não |
| Fotos | Não |
| Causalidade | Não alegar |
| Entrega | Código-fonte apresentável |

---

## 3. Fatos relevantes do dataset

### 3.1 Estrutura

- 45 participantes.
- IDs presentes: 1–49, com ausência de 24, 25, 37 e 40.
- 1.706 refeições.
- 9 esquemas de colunas diferentes.
- Arquivos com BOM, coluna de índice e espaços no nome de colunas.
- Datas deslocadas em ±365–720 dias; não usar dia da semana ou estação.

### 3.2 CGM

- Libre nativo a cada 15 min; Dexcom nativo a cada 5 min.
- Ambos interpolados para 1 min no arquivo original.
- Cobertura Dexcom: 91,6%.
- Cobertura Libre: aproximadamente 100%.
- Discrepância mediana Libre − Dexcom: −32,2 mg/dL.
- MAE entre sensores: 34,7 mg/dL.
- Correlação: 0,83.
- Decisão: usar Dexcom como primário e Libre como sensibilidade.

### 3.3 Refeições

- 1.706 refeições.
- 98,8% têm Dexcom antes e 2 h depois.
- 14,7% têm outra refeição anterior em até 2 h; 25,6% têm outra refeição em até 2 h em qualquer direção (métrica adotada na implementação).
- 97,4% têm macros positivos.
- Fibra zero ou ausente em aproximadamente 34%.
- 45 refeições com calorias não positivas.
- 40 refeições com macros incompatíveis com as calorias.
- Valores extremos observados: fibra de 2.830 g, carboidratos de 761 g e calorias de 2.826.
- `Amount Consumed` ausente em 2 arquivos e com espaço final em 1 arquivo.
- `Sugar` existe em apenas 1 arquivo.
- Fotos existem, mas não têm rótulos de alimentos; não serão usadas.

### 3.4 Atividade como contexto

Cobertura de dados de atividade nas 2 h anteriores às refeições:

| Sinal | Cobertura |
|---|---:|
| Calorias de atividade | 98,7% |
| HR | 97,0% |
| METs | 77,4% |
| Intensity | 22,3% |

- `METs` é fornecido multiplicado por 10.
- `Intensity` não é documentado e aparece em poucos arquivos.
- `Steps` existe em apenas 1 arquivo.
- Não há modalidade de exercício.
- Não usar atividade pós-refeição como feature.

### 3.5 Dados estáticos

- `bio.csv` tem 45 linhas.
- Não há coluna explícita de status de diabetes.
- Derivar status por HbA1c:
  - saudável: < 5,7%;
  - pré-diabetes: 5,7–6,4%;
  - T2D: ≥ 6,5%.
- Contagem derivada: 15 saudáveis, 16 pré-diabetes e 14 T2D.
- O dicionário diz mmol/mol, mas os valores estão em %.
- Não usar `subject` como feature.
- Não há dados de medicação.

---

## 4. Entregável e definição de pronto

### 4.1 Entregável

Um pacote Python instalável, com:

- pipeline de preparação dos dados;
- modelo de refeição;
- recomendador de hábitos alimentares;
- CLI;
- README;
- teste smoke;
- exemplo de saída em JSON.

### 4.2 Definição de pronto

- [x] `python -m venv .venv && source .venv/bin/activate && pip install -e .` funciona.
- [x] `python -m cgmacros prepare --data-root ... --out artifacts` processa os 45 participantes.
- [x] `python -m cgmacros train-meal --artifacts artifacts` treina, avalia e salva o modelo.
- [x] `python -m cgmacros demo --subject 12 --artifacts artifacts` imprime um plano de 3 dias.
- [x] `examples/subject_12.json` é gerado.
- [x] `pytest -q` passa.
- [x] README explica instalação, uso, modelo, resultados e limitações.
- [x] Nenhum dado bruto ou artefato pesado está no Git.
- [x] Nenhuma feature usa informação posterior à refeição.
- [x] Nenhum split mistura participantes entre treino e teste.
- [x] A apresentação do código cabe em 5–8 min.

---

## 5. Arquitetura do repositório

```text
cgmacros-recommender/
  README.md
  pyproject.toml
  requirements.txt
  .gitignore
  config/ (opcional; a implementação usa `src/cgmacros/config.py` com variáveis `CGMACROS_*`)
  src/cgmacros/
    __init__.py
    __main__.py
    cli.py
    config.py

    data/
      __init__.py
      load.py
      cgm.py
      meals.py
      activity.py
      static.py
      splits.py

    features/
      __init__.py
      meal.py

    models/
      __init__.py
      meal.py
      metrics.py

    recommender/
      __init__.py
      candidates.py
      evaluation.py
      filters.py
      output.py
      ranking.py
      safety.py
      typical.py

    pipelines/
      __init__.py
      prepare.py
      train_meal.py
      recommend.py

  tests/
    test_smoke.py

  examples/
    subject_12.json
```

### 5.1 Responsabilidades

| Módulo | Responsabilidade |
|---|---|
| `data/load.py` | Ler CSV, normalizar headers, timestamps e tipos |
| `data/cgm.py` | Gerar grade de 5 min e máscaras de CGM |
| `data/meals.py` | Extrair refeições, ajustar macros e calcular iAUC |
| `data/activity.py` | Gerar features de atividade pré-refeição |
| `data/static.py` | Limpar `bio.csv` e derivar status |
| `data/splits.py` | Criar folds por participante |
| `features/meal.py` | Montar a matriz de features por refeição |
| `models/meal.py` | Treinar, avaliar e salvar o modelo |
| `models/metrics.py` | MAE, RMSE, Spearman e métricas por participante |
| `recommender/candidates.py` | Gerar candidatos isocalóricos |
| `recommender/ranking.py` | Ranquear candidatos por redução preditiva e confiança |
| `recommender/output.py` | Validar e formatar o payload final |
| `recommender/evaluation.py` | Avaliar recomendações contra heurísticas |
| `recommender/safety.py` | Regras de segurança e hipoglicemia |
| `pipelines/*` | Orquestrar prepare, treino e recomendação |
| `cli.py` | Interface de linha de comando |

### 5.2 Artefatos gerados

```text
artifacts/
  processed/
    participants.parquet
    cgm_5min.parquet
    meals.parquet
    activity_5min.parquet
    splits.json
    qc.json
  models/
    meal.joblib
    meal_features.json
  metrics/
    meal.json
    meal_predictions.csv
    ablation.json
    feature_importance.json
    error_analysis.json
  examples/
    subject_12.json
```

`artifacts/` e os dados brutos devem estar no `.gitignore`, com exceções versionáveis para os JSONs de métricas, exemplos e features do modelo.

No servidor, o treino oficial grava em `artifacts/<sha>/` e `artifacts/current` aponta para o resultado validado (ver 10.7).

---

## 6. Contrato de dados

### 6.1 `participants.parquet`

| Coluna | Tipo | Descrição |
|---|---|---|
| `subject` | string | ID do participante |
| `age` | float | Idade |
| `sex` | category | F/M |
| `bmi` | float | IMC |
| `hba1c` | float | HbA1c em % |
| `fasting_glucose` | float | Glicemia de jejum |
| `insulin` | float | Insulina de jejum |
| `homa_ir` | float | Insulina × glicemia / 405 |
| `diabetes_status` | category | healthy, prediabetes, t2d |

### 6.2 `cgm_5min.parquet`

| Coluna | Tipo | Descrição |
|---|---|---|
| `subject` | string | ID |
| `timestamp` | datetime | Timestamp |
| `dexcom` | float | Glicose Dexcom |
| `libre` | float | Glicose Libre |
| `cgm_source` | category | dexcom, libre |
| `cgm_mask` | int | 1 observado, 0 ausente/interpolado |

### 6.3 `meals.parquet`

| Coluna | Tipo | Descrição |
|---|---|---|
| `subject` | string | ID |
| `timestamp` | datetime | Início da refeição |
| `meal_type` | category | breakfast, lunch, dinner, snack |
| `calories` | float | Calorias informadas |
| `carbs` | float | Carboidratos informados |
| `protein` | float | Proteína informada |
| `fat` | float | Gordura informada |
| `fiber` | float | Fibra informada |
| `amount_consumed` | float | Percentual consumido |
| `amount_consumed_missing_flag` | int | `amount_consumed` ausente; assumido 100% |
| `amount_consumed_invalid_flag` | int | `amount_consumed` fora de 0–100; assumido 100% |
| `adj_calories` | float | Calorias ajustadas por `amount_consumed` |
| `adj_carbs` | float | Carboidratos ajustados |
| `adj_protein` | float | Proteína ajustada |
| `adj_fat` | float | Gordura ajustada |
| `adj_fiber` | float | Fibra ajustada |
| `baseline_glucose` | float | Média do CGM nos 15 min anteriores |
| `iauc_0_2h` | float | iAUC positivo 0–2 h |
| `peak` | float | Pico acima do baseline |
| `glucose_2h` | float | CGM 2 h após |
| `time_to_peak` | float | Minutos até o pico |
| `overlap_flag` | int | Outra refeição em até 2 h em qualquer direção |
| `coverage_flag` | int | Cobertura mínima de CGM |
| `target_valid_flag` | int | Alvo utilizável após baseline, cobertura e valores finitos |
| `fiber_missing_flag` | int | Fibra zero/ausente |
| `macro_outlier_flag` | int | Macro fora dos ranges do dicionário |

### 6.4 `activity_5min.parquet`

| Coluna | Tipo | Descrição |
|---|---|---|
| `subject` | string | ID |
| `timestamp` | datetime | Timestamp |
| `hr` | float | Frequência cardíaca |
| `calories_activity` | float | Calorias de atividade |
| `mets` | float | METs divididos por 10 |
| `intensity` | float | Intensidade, quando disponível |
| `activity_mask` | int | 1 observado, 0 ausente |

### 6.5 `splits.json`

```json
{
  "seed": 42,
  "n_splits": 5,
  "folds": [
    {"fold": 0, "train": ["1", "2"], "test": ["3"]}
  ]
}
```

### 6.6 Regras de preparação

- [x] Normalizar nomes de colunas: remover BOM, espaços e diferenças de caixa.
- [x] Remover coluna de índice quando existir.
- [x] Padronizar `Meal Type` para breakfast, lunch, dinner, snack.
- [x] Tratar `snack 1` e `Snacks` como snack.
- [x] Converter timestamps para `datetime`.
- [x] Ajustar macros por `amount_consumed / 100`.
- [x] Se `amount_consumed` estiver ausente, assumir 100% e marcar flag.
- [x] Sinalizar macros fora dos ranges do dicionário.
- [x] Sinalizar fibra zero/ausente; não imputar como zero automaticamente.
- [x] Usar Dexcom como primário.
- [x] Interpolar apenas lacunas curtas de CGM; não extrapolar.
- [x] Exigir cobertura mínima de 80% dos bins esperados em 0–2 h.
- [x] Excluir refeições com outra refeição em até 2 h no conjunto primário.
- [x] Excluir refeições sem baseline ou sem 2 h completas.
- [x] Criar folds por participante, sem misturar participantes.
- [x] Salvar versão dos dados e contagens de QC.

---

## 7. Especificações técnicas

### 7.1 Cálculo do iAUC

Para cada refeição:

1. Baseline \(G_0\): média do CGM nos 15 min anteriores à refeição.
2. Série \(G(t)\): CGM em 5 min de 0 a 120 min.
3. iAUC positivo:

\[
\text{iAUC}_{0-2h} = \sum_{k=1}^{n} \max(G(t_k) - G_0, 0) \cdot \Delta t
\]

4. Unidade: mg/dL·min. Dividir por 60 para mg/dL·h, se desejado.
5. Secundários:
   - pico = \(\max G(t) - G_0\);
   - glicemia 2 h = \(G(120)\);
   - tempo até o pico.

Não usar iAUC negativo para “premiar” queda de glicose. Hipoglicemia é tratada como segurança.

### 7.2 Features do modelo de refeição

#### Pré-refeição

- `pre_cgm_mean_15`
- `pre_cgm_min_15`
- `pre_cgm_max_15`
- `pre_cgm_slope_30`
- `time_since_last_meal_min`

#### Refeição

- `adj_calories`
- `adj_carbs`
- `adj_protein`
- `adj_fat`
- `adj_fiber`
- `carb_ratio`
- `fiber_carb_ratio`
- `protein_cal_ratio`
- `fat_cal_ratio`
- `meal_type` one-hot
- `hour_sin`
- `hour_cos`

#### Atividade prévia

- `act_met_min_2h`
- `act_mod_min_2h`
- `act_vig_min_2h`
- `act_hr_mean_2h`
- `act_hr_max_2h`
- `act_minutes_since_bout`
- `act_missing`

#### Estáticas

- `age`
- `sex_m`
- `bmi`
- `hba1c`
- `fasting_glucose`
- `insulin`
- `homa_ir`
- `diabetes_status` one-hot

#### Proibido usar

- CGM pós-refeição.
- Atividade pós-refeição.
- Refeições futuras.
- `subject`.
- Caminho da imagem.
- Qualquer informação posterior ao início da refeição.

### 7.3 Modelo

- XGBoost para regressão.
- Parâmetros iniciais:

```python
XGBRegressor(
    objective="reg:squarederror",
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=4,
)
```

- Testar `log1p(iAUC)` vs iAUC bruto; escolher por MAE na validação agrupada.
- Se usar `log1p`, reverter com `expm1` antes de calcular métricas.
- Salvar modelo com `joblib`.
- Salvar lista de features em `meal_features.json`.
- Não fazer tuning extenso; no máximo uma pequena grade se sobrar tempo.

### 7.4 Baselines

- Média histórica por participante.
- Regressão linear com apenas carboidratos.
- Regressão linear/Ridge com CGM pré-refeição + carboidratos.
- Comparar MAE por participante.

### 7.5 Validação

- `GroupKFold(n_splits=5)` por `subject`.
- Mesmos folds para todos os modelos e para o recomendador.
- Métricas:
  - MAE;
  - RMSE;
  - Spearman;
  - média e desvio por participante.
- Salvar previsões out-of-fold em `meal_predictions.csv`.
- Testar ablação:
  - sem atividade prévia;
  - com atividade prévia.
- Se a atividade não melhorar, manter o modelo sem ela e documentar.

### 7.6 Geração de candidatos isocalóricos

Para cada refeição típica:

1. Obter macros medianos do participante para o mesmo `meal_type` nos últimos 6 dias.
2. Se não houver dados suficientes, usar mediana da população por status e tipo de refeição.
3. Gerar candidatos:
   - redução de carboidratos: 0%, 10%, 20%, 30%;
   - adição de fibra: 0 g, 5 g, 10 g;
   - adição de proteína: 0 g, 5 g, 10 g;
   - ajuste de gordura: −5 g, 0 g, +5 g;
   - deslocamento de horário: −60 min, −30 min, 0 min.
4. Calcular calorias estimadas:

\[
\text{calorias} \approx 4 \cdot (\text{carbs} + \text{protein}) + 9 \cdot \text{fat}
\]

5. Manter candidatos com calorias dentro de ±10% da refeição original, sem relaxamento.
6. Manter macros dentro do intervalo [p05, p95] do participante ou da população.
7. Limitar a no máximo 2 grupos de macros alterados por candidato.
8. Descartar candidatos extremos:
   - carboidratos abaixo de 20 g;
   - calorias abaixo de 90% do original (`MIN_CALORIE_RATIO`), para manter o filtro de ±10% de calorias;
   - qualquer macro negativo.
9. Se nenhum candidato passar, retornar “sem mudança”.

### 7.7 Ranking e seleção

- Prever iAUC para todos os candidatos.
- Calcular redução prevista:

\[
\Delta = \text{iAUC}_{\text{atual}} - \text{iAUC}_{\text{candidato}}
\]

- Ranquear por \(\Delta\), com penalidades por:
  - desvio calórico;
  - número de mudanças;
  - baixa confiança.
- Selecionar as 1–2 maiores oportunidades do dia.
- Critérios:
  - redução prevista ≥ 5% do iAUC atual;
  - no máximo uma modificação por refeição;
  - evitar repetir o mesmo tipo de refeição nos 3 dias se as pontuações forem próximas;
  - se a incerteza for alta, recomendar mudança menor ou nenhuma.
- O plano de 3 dias é rolante: pode ser recalculado diariamente com novos dados.

### 7.8 Segurança

- [x] CGM pré-refeição < 70 mg/dL: não recomendar redução de carboidrato.
- [x] CGM pré-refeição 70–90 mg/dL: evitar redução agressiva; priorizar fibra/proteína.
- [x] Histórico de TBR > 4%: sinalizar risco e reduzir a agressividade.
- [x] T2D: avisar que mudanças alimentares exigem acompanhamento.
- [x] Não ajustar medicação.
- [x] Não recomendar dietas extremas.
- [x] Não prometer perda de peso.
- [x] Não alegar causalidade.
- [x] Incluir disclaimer no CLI e no README.

### 7.9 Incerteza

- Opcional: treinar 5 modelos com seeds diferentes e usar média e desvio.
- Ranquear de forma conservadora: `média - 0.5 * desvio`.
- Se não houver tempo, usar um único modelo e declarar a limitação.

### 7.10 Formato de saída

```json
{
  "subject": "12",
  "generated_at": "2026-11-27T12:00:00",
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

---

## 8. Workstreams e tarefas

### 8.1 Infraestrutura e setup — 3 h

| ID | Tarefa | Owner | Aceite |
|---|---|---|---|
| I1 | Criar repositório Git e `.gitignore` | P3 | Dados e artefatos ignorados |
| I2 | Criar `pyproject.toml`, `requirements.txt` e venv | P1 | `pip install -e .` funciona |
| I3 | Configurar logging, seed e `n_jobs` | P2 | Execução determinística |
| I4 | Criar `README.md` inicial | P3 | Instalação e comandos documentados |

**Progresso**

- [x] **I1** — Repositório Git inicializado na branch `feat/infra`; `.gitignore` criado para ignorar `CGMacros/`, `artifacts/`, ambientes, caches e modelos (2026-11-27).
- [x] **I2** — `pyproject.toml`, `requirements.txt` e `.venv` criados; `pip install -e .`, import do pacote e `pip check` validados. O ambiente local usa Python 3.14.8 porque 3.11 não está instalado; `requires-python = ">=3.11"` preserva a compatibilidade prevista (2026-11-27).
- [x] **I3** — `config.py` centraliza `seed=42`, `n_jobs=4`, `log_level=INFO`, variáveis `CGMACROS_*` e `configure_runtime()`; reprodutibilidade dos RNGs, override por ambiente e threads de BLAS validados (2026-11-27).
- [x] **I4** — `README.md` inicial criado com instalação, comandos, modelo, resultados pendentes, limitações, segurança e disclaimer; I1–I3 reverificadas (2026-11-27).

### 8.2 Camada de dados — 13 h

| ID | Tarefa | Owner | Aceite |
|---|---|---|---|
| D1 | Normalizar headers, BOM, índice e timestamps | P1 | 45 arquivos lidos sem erro |
| D2 | Gerar CGM em grade de 5 min | P1 | Dexcom primário e máscaras |
| D3 | Limpar `bio.csv` e derivar status | P1 | 45 participantes com status |
| D4 | Extrair refeições e normalizar `meal_type` | P2 | 1.706 refeições |
| D5 | Ajustar macros por `amount_consumed` | P2 | Macros ajustados e flags |
| D6 | Calcular baseline, iAUC, pico e 2 h | P2 | Alvos calculados |
| D7 | Gerar features de atividade prévia | P3 | Features por refeição |
| D8 | Criar folds por participante | P1 | `splits.json` sem vazamento |
| D9 | Gerar relatório de QC | P3 | Contagens e flags salvos |
| D10 | Salvar Parquets processados | P1 | `prepare` idempotente |

**Progresso**

- [x] **D1** — `data/load.py` normaliza BOM, headers, coluna de índice (incluindo `recordindex`), timestamps e tipos; 45 participantes e 1.706 linhas de refeição lidos sem erro (2026-11-27).
- [x] **D2** — `data/cgm.py` gera grade de 5 min com Dexcom primário, Libre separada, máscaras e interpolação apenas de lacunas de até 15 min; 141.302 bins em 45 participantes validados, com 89,1% de observações Dexcom (2026-11-27).
- [x] **D3** — `data/static.py` limpa `bio.csv`, converte sexo/HbA1c, calcula HOMA-IR e deriva status; 45 participantes validados com 15 saudáveis, 16 pré-diabetes e 14 T2D (2026-11-27).
- [x] **D4** — `data/meals.py` extrai e normaliza 1.706 refeições para breakfast/lunch/dinner/snack, incluindo `Snacks` e `snack 1`; coluna `amount_consumed` padronizada mesmo nos arquivos ausentes (2026-11-27).
- [x] **D5** — Macros ajustados por `amount_consumed / 100`, com flags de ausência e valor fora de 0–100 (tratado como 100%), `fiber_missing_flag` e `macro_outlier_flag`; 64 ausências, 131 inválidos, 587 fibras ausentes/zero e 45 calorias não positivas detectadas (2026-11-27).
- [x] **D6** — `data/meals.py` calcula baseline, iAUC positivo 0–2 h, pico, glicemia 2 h, tempo até o pico e flags de sobreposição, cobertura e validade do alvo; 1.645 alvos válidos, 25,6% de sobreposição bidirecional e 96,8% de cobertura mínima (2026-11-27).
- [x] **D7** — `data/activity.py` gera grade de 5 min e sete features pré-refeição para 1.706 refeições; METs divididos por 10, sem uso de atividade pós-refeição, com cobertura de 76,9% de METs e 94,4% de HR (2026-11-27).
- [x] **D8** — `data/splits.py` cria 5 folds com `GroupKFold` por participante, seed 42 registrado como metadado e `GroupKFold` determinístico não embaralhado; 9 participantes por teste, sem interseção treino/teste e com cobertura única de todos os sujeitos (2026-11-27).
- [x] **D9** — `pipelines/prepare.py` gera `data_version` por hash dos bytes, contagens e flags de QC em `qc.json`, incluindo `cgm_unobserved_bins`; 45 participantes, 1.706 refeições, 1.645 alvos e coberturas pré-refeição validados e serializados (2026-11-27).
- [x] **D10** — `pipelines/prepare.py` salva quatro Parquets, `splits.json` e `qc.json` em `artifacts/processed`; execução duplicada validada como idempotente com shapes (45,9), (141302,6), (1706,26) e (141302,7) (2026-11-27).

### 8.3 Modelo de refeição — 11 h

| ID | Tarefa | Owner | Aceite |
|---|---|---|---|
| M1 | Montar matriz de features | P2 | Sem colunas proibidas |
| M2 | Implementar baselines | P2 | MAE por participante |
| M3 | Treinar XGBoost com GroupKFold | P2 | Modelo e métricas salvos |
| M4 | Avaliar com e sem atividade prévia | P2 | Ablação registrada |
| M5 | Salvar modelo e lista de features | P2 | `meal.joblib` e JSON |
| M6 | Importância de features | P3 | Figura/tabela opcional |
| M7 | Análise de erros | P1 | Erros por status e tipo de refeição |

**Progresso**

- [x] **M1** — `features/meal.py` monta 37 features para 1.211 refeições elegíveis (alvo válido sem sobreposição) de 44 participantes, sem `subject`, timestamp, alvos, CGM pós-refeição ou atividade pós-refeição na matriz; `time_since_last_meal_min` usa o histórico completo de refeições (2026-11-27).
- [x] **M2** — `models/baselines.py` avalia média por participante, linear de carboidratos e Ridge com CGM pré-refeição + carboidratos nos folds D8; MAE por participante em 44 participantes persistido para os três baselines, com melhor baseline de 2488,96 mg/dL·min (2026-11-27).
- [x] **M3** — `models/meal.py` treina XGBoost com os folds D8, escolhe a transformação por MAE (`identity` nesta execução) e salva modelo, features, métricas e previsões; MAE 2022,7 mg/dL·min com atividade e 2010,5 no artefato final após M4 (2026-11-27).
- [x] **M4** — ablação com/sem atividade prévia registrada em `ablation.json`; MAE 2022,7 com atividade e 2010,5 sem atividade, com variante sem atividade selecionada em caso de piora ou empate e modelo/features atualizados (2026-11-27).
- [x] **M5** — `models/artifacts.py` salva e recarrega `meal.joblib` + `meal_features.json` com validação de features/transformação e `predict_with_bundle()` aplicando a inversão correta; bundle final com 30 features (sem atividade) e round-trip coberto por teste automatizado (2026-11-27).
- [x] **M6** — `models/explain.py` extrai importância `gain` do XGBoost final e `pipelines/report.py` salva `feature_importance.json` ordenado; maiores contribuições: `diabetes_status_t2d` (21,0%), `meal_type_breakfast` (19,4%) e `fasting_glucose` (5,9%) (2026-11-27).
- [x] **M7** — `pipelines/report.py` salva `error_analysis.json` com MAE médio por participante, viés e MAE linha a linha por status, tipo de refeição e combinação; maior erro em T2D (2545,7) e café da manhã (2527,9) (2026-11-27).

### 8.4 Recomendador — 10 h

| ID | Tarefa | Owner | Aceite |
|---|---|---|---|
| R1 | Calcular refeição típica por participante | P1 | Mediana por tipo de refeição |
| R2 | Implementar geração de candidatos | P1 | Candidatos isocalóricos |
| R3 | Implementar filtros de suporte e extremos | P1 | Sem extrapolação |
| R4 | Implementar ranking e seleção 1–2/dia | P1 | Saída por dia |
| R5 | Implementar regras de segurança | P3 | Flags de hipoglicemia |
| R6 | Gerar exemplo de saída JSON | P3 | `examples/subject_12.json` |
| R7 | Avaliação offline do recomendador | P2 | Comparação com heurísticas |

**Progresso**

- [x] **R1** — `recommender/typical.py` calcula refeições típicas pela mediana dos macros ajustados nos últimos 6 dias (mínimo 3 refeições), com fallback para mediana da população por status quando não há dados suficientes ou a mediana é zerada; 176 combinações para 44 participantes (137 por participante e 39 por status) (2026-11-27).
- [x] **R2** — `recommender/candidates.py` gera combinações isocalóricas de carboidratos, fibra, proteína, gordura e horário, com no máximo 2 grupos de macros alterados, limites [p05, p95] e filtros de extremos; `total_changes` também contabiliza deslocamento de horário e candidatos relaxados registram a tolerância correta; 5.866 saídas para 176 refeições típicas (5.802 candidatos e 64 `sem_mudança`), todas dentro de ±10% sem relaxamento (2026-11-27).
- [x] **R3** — `recommender/filters.py` aplica suporte mínimo (`n >= 3`) às refeições típicas do participante e `n >= 1` aos fallbacks populacionais, além de remover extrapolação/extremos sem descartar `sem_mudança`; as 176 refeições típicas e 5.866 saídas permaneceram após a filtragem (2026-11-27).
- [x] **R4** — `recommender/ranking.py` pontua candidatos com delta preditivo, penalidades e confiança reduzida em fallback, limita a uma modificação total por refeição, recomputa as janelas de CGM e o intervalo desde a última refeição no horário deslocado e monta plano rolante de 3 dias com 1–2 oportunidades/dia, evitando repetir tipo de refeição quando as pontuações são próximas; 434 candidatos elegíveis geraram planos completos para 36 participantes (2026-11-27).
- [x] **R5** — `recommender/safety.py` bloqueia redução de carboidratos com CGM pré-refeição <70 mg/dL, limita reduções agressivas em 70–90 mg/dL ou TBR >4%, e registra acompanhamento para T2D; 1.052 candidatos seguros permaneceram, com flags `hypoglycemia_pre_meal`, `low_pre_meal_glucose` e `t2d_monitoring` (2026-11-27).
- [x] **R6** — `recommender/output.py` serializa e valida o schema do JSON por participante, exigindo exatamente os dias 1–3 com 1–2 oportunidades por dia, janelas de horário válidas e redução preditiva consistente; `examples/subject_12.json` foi gerado com 3 dias completos (2 oportunidades por dia), notas de segurança e disclaimer (2026-11-27).
- [x] **R7** — `recommender/evaluation.py` compara o recomendador com heurísticas em `artifacts/metrics/recommender_evaluation.json`, aplicando as mesmas regras de segurança e redução mínima de 5% a modelo e heurísticas e escolhendo a heurística pela maior redução preditiva média em grupos pareados; em 46 grupos pareados, redução preditiva média foi 1400,9 contra 916,4 da melhor heurística (`time_minus_30`), ganho de 484,5 mg/dL·min e 11,8 p.p., com limitação associativa explícita (2026-11-27).

### 8.5 CLI, README e testes — 7 h

| ID | Tarefa | Owner | Aceite |
|---|---|---|---|
| C1 | Implementar `prepare` | P1 | Roda nos 45 participantes |
| C2 | Implementar `train-meal` | P2 | Treina e salva |
| C3 | Implementar `demo` | P3 | Imprime plano de 3 dias |
| C4 | Implementar `--json` | P3 | JSON válido |
| C5 | Criar teste smoke | P3 | `pytest -q` passa |
| C6 | Finalizar README | P3 | Uso, resultados e limitações |
| C7 | Limpeza e revisão de código | P1/P2 | Sem caminhos fixos |

**Progresso**

- [x] **C1** — `cli.py` e `__main__.py` expõem `python -m cgmacros prepare --data-root ... --out ...`, chamando `pipelines.prepare.prepare` com configuração determinística e tratamento de `FileNotFoundError`, `KeyError`, `ValueError` e `OSError`; saída e falhas cobertas por testes (2026-11-27).
- [x] **C2** — `python -m cgmacros train-meal --artifacts ...` executa ablação, salva modelo/métricas e gera relatórios de importância e erro, com saída e falha cobertas por testes (2026-11-27).
- [x] **C3** — `python -m cgmacros demo --subject ... --artifacts ...` monta o plano via `pipelines.recommend.build_subject_plan` e imprime os 3 dias com oportunidades, redução estimada, confiança, segurança e disclaimer; saída e falha cobertas por testes (2026-11-27).
- [x] **C4** — `python -m cgmacros demo --subject ... --artifacts ... --json` serializa o mesmo plano com `to_json_text`, revalida o schema após `from_json_text`, compara o objeto decodificado ao payload original e cobre round-trip, schema inválido e divergência (2026-11-27).
- [x] **C5** — `tests/test_smoke.py` valida o entrypoint `python -m cgmacros --help`, o fluxo `prepare → train-meal → demo → demo --json`, leitura de 2 participantes e iAUC não negativo com payload schema-válido e sem extração frágil de stdout; suíte completa com 50 testes aprovados (2026-11-27).
- [x] **C6** — `README.md` finalizado com comandos da CLI, trecho real do JSON, métricas do modelo e do recomendador, limitações atualizadas e disclaimers (2026-11-27).
- [x] **C7** — revisão de higiene do repositório: `tests/test_repo_hygiene.py` agora protege caminhos fixos em `src`/`tests`, lista completa de features proibidas, presença de dados brutos/binários no Git e disjunção de participantes nos folds; suíte completa com 50 testes aprovados (2026-11-27).
- [x] **Ajuste A1** — janela de CGM/iAUC alinhada a 0–120 min com 25 bins; métricas, example, tabela do README e plano atualizados (MAE final 2010,5 mg/dL·min) (2026-11-27).
- [x] **Ajuste A2** — segurança efetiva em 70–90 mg/dL e TBR >4%, candidatos isocalóricos estritamente dentro de ±10% e testes correspondentes; avaliação offline regenerada com 46 grupos pareados e ganho de 484,5 mg/dL·min sobre `time_minus_30` (2026-11-27).

### 8.6 Apresentação — 2 h

| ID | Tarefa | Owner | Aceite |
|---|---|---|---|
| A1 | Roteiro de 5–8 min | P3 | Estrutura pronta |
| A2 | Ensaio com CLI | Todos | Demo funciona |
| A3 | Perguntas e limitações | Todos | Respostas preparadas |

---

## 9. Cronograma — 4 dias, 3 pessoas, 4 h/dia

### Dia 1 — Dados

| Pessoa | Tarefa |
|---|---|
| P1 | I2, D1, D2, D3, D8 |
| P2 | D4, D5, D6 |
| P3 | I1, I4, D7, D9 |

**Checkpoint:** `prepare` roda em 3 participantes; contrato de dados congelado.

### Dia 2 — Modelo

| Pessoa | Tarefa |
|---|---|
| P1 | D10, M7, R1 |
| P2 | M1, M2, M3, M4, M5 |
| P3 | I3, M6, R5, C5 |

**Checkpoint:** modelo treina e salva; features congeladas.

### Dia 3 — Recomendador e CLI

| Pessoa | Tarefa |
|---|---|
| P1 | R2, R3, R4 |
| P2 | R7 e revisão |
| P3 | R6, C3, C4, C6 |

**Checkpoint:** `demo --subject X` roda ponta a ponta.

### Dia 4 — Fechamento

| Pessoa | Tarefa |
|---|---|
| P1 | Sensibilidade e revisão |
| P2 | Avaliação final e limitações |
| P3 | C7, A1, A2, A3 |

**Checkpoint:** código reproduzível + apresentação ensaiada.

### Rotina diária

- 15 min de alinhamento no início.
- 15 min de integração no fim.
- Congelar interfaces no fim do Dia 1.
- Congelar features no fim do Dia 2.
- Congelar escopo no fim do Dia 3; Dia 4 é correção e documentação.

---

## 10. Trabalho simultâneo e fluxo de colaboração

### 10.1 Princípio

Contrato primeiro, integração diária. A `main` deve permanecer executável. Ninguém espera o outro terminar: cada frente avança com sample, fixture ou stub e integra no fim do dia.

### 10.2 Repositório e branches

- Usar repositório privado no GitHub/GitLab ou bare repo no servidor.
- Cada pessoa tem seu próprio clone; nunca compartilhar o mesmo diretório de trabalho.
- Branches curtas: `feat/data`, `feat/model`, `feat/cli`, `fix/<tema>`.
- Rebase na `main` antes do PR; PR pequeno; um revisor; squash merge.
- Merge pelo menos uma vez por dia; não fazer force-push na `main`.
- Mensagens de commit por área: `data:`, `model:`, `recommend:`, `cli:`, `docs:`.

### 10.3 Donos dos arquivos

| Área | Dono | Arquivos |
|---|---|---|
| Dados/CGM/estáticas/splits + candidatos | P1 | `data/load.py`, `data/cgm.py`, `data/static.py`, `data/splits.py`, `pipelines/prepare.py`, `recommender/candidates.py`, `config.py`, `pyproject.toml`, `requirements.txt` |
| Refeições/features/modelo | P2 | `data/meals.py`, `features/meal.py`, `models/meal.py`, `models/metrics.py`, `pipelines/train_meal.py` |
| Atividade/segurança/CLI/docs/testes | P3 | `data/activity.py`, `recommender/safety.py`, `pipelines/recommend.py`, `cli.py`, `__main__.py`, `README.md`, `tests/test_smoke.py`, `examples/` |

Arquivos compartilhados:

- `README.md`: P3 escreve; P1/P2 enviam seções ou comentários no PR.
- `config.py`: P1 cria cedo; mudanças passam por P1.
- `requirements.txt`: P1 mantém; P2/P3 pedem adições.
- `__init__.py`: P3.

### 10.4 Paralelismo sem bloqueio

- P1 entrega até o meio do Dia 1 um sample de 3 participantes em `artifacts/sample/`.
- P2 começa com refeições, iAUC e features usando CSV bruto ou sample; troca pela saída oficial do P1 depois.
- P3 começa com `fixture_plan.json` ou modelo dummy; monta CLI, recomendador e segurança; troca pelo modelo real no Dia 3.
- Congelar assinaturas de funções e colunas no fim do Dia 1. Mudou algo? Avisar no chat e atualizar o contrato antes do merge.

### 10.5 Revisão e merge

Antes do PR:

- [x] Branch atualizada com a `main`.
- [x] Testes passam.
- [x] Sem caminho absoluto fixo.
- [x] Sem dados brutos, modelos ou artefatos grandes.
- [x] Sem features proibidas: CGM pós-refeição, atividade pós-refeição, `subject`, imagem.
- [x] Interface documentada e estável.
- [x] README atualizado, se necessário.

O revisor verifica:

- [x] O código roda.
- [x] Não há vazamento de dados.
- [x] O contrato de dados foi respeitado.
- [x] A mudança é isolada por área em commits granulares.
- [x] O histórico explica o que mudou e como testar no README.

Fechamento: integração local em `main` por merge fast-forward. Não há PR remoto porque `gh` não está disponível neste ambiente.

Regra dos 30 minutos: travou, pediu ajuda; não conseguiu, usa stub/fixture ou reatribui. Não abrir frente nova para “aproveitar o tempo”.

### 10.6 Servidor e artefatos

- Dados brutos ficam fora do repositório, em um caminho único no servidor.
- Para experimentos, cada pessoa usa seu próprio clone e `artifacts/<usuario>/`.
- Para o treino oficial, usar `runs/<sha>` e `artifacts/<sha>`; ver 10.7.
- Nunca duas pessoas escrevem no mesmo `artifacts/` ao mesmo tempo.
- Para experimentos iniciais: `artifacts/sample/` (P1), `artifacts/models/` (P2), `artifacts/final/` (P3).
- `.gitignore`: `.venv/`, `artifacts/`, dados brutos, `__pycache__/`.
- Desenvolvimento: cada pessoa usa seu próprio venv. Servidor: `/srv/cgmacros/venv`.
- Commitar `examples/*.json` e `metrics/*.json`; não commitar dados brutos nem modelos binários.

### 10.7 Layout de execução por commit

O projeto no servidor é a raiz operacional; o clone do GitHub é uma pasta dentro dela. O treino não roda no clone principal.

```text
/srv/cgmacros/
  repo/                  # clone do GitHub; só fetch/worktree
  data/CGMacros/         # dados brutos, somente leitura
  runs/<sha>/            # código congelado do commit
  artifacts/<sha>/       # resultados daquele commit
  artifacts/current -> <sha>/
  venv/                  # ambiente do treino oficial
  logs/<sha>.log
  train.lock             # evita treinos oficiais concorrentes
```

| Caminho | Contém | Não contém |
|---|---|---|
| `repo/` | Clone Git, código, `.git` | Dados, artefatos de treino |
| `runs/<sha>/` | Código do commit, testes, README, config | Dados, modelos, venv |
| `artifacts/<sha>/` | `processed/`, `models/`, `metrics/`, `run_metadata.json` | Código-fonte |
| `examples/` | Exemplo versionado `subject_12.json` | Dados brutos, artefatos de treino |
| `data/` | Dados brutos e checksums | Código, artefatos |
| `venv/` | Pacotes Python | Código, dados |
| `artifacts/current` | Symlink para o artefato validado | Cópia física |

Fluxo resumido:

```bash
cd /srv/cgmacros/repo
git fetch origin
SHA=$(git rev-parse --short origin/main)

git worktree add --detach /srv/cgmacros/runs/$SHA $SHA
cd /srv/cgmacros/runs/$SHA

flock -n /srv/cgmacros/train.lock bash -c "
  /srv/cgmacros/venv/bin/python -m cgmacros prepare \
    --data-root /srv/cgmacros/data/CGMacros \
    --out /srv/cgmacros/artifacts/$SHA &&
  /srv/cgmacros/venv/bin/python -m cgmacros train-meal \
    --artifacts /srv/cgmacros/artifacts/$SHA
"

# após validar as métricas
ln -sfn /srv/cgmacros/artifacts/$SHA /srv/cgmacros/artifacts/current
```

Regras:

- `runs/<sha>` é o código congelado; `artifacts/<sha>` é o resultado.
- O treino nunca faz `git pull` no diretório em execução.
- O modelo novo só é promovido trocando o symlink `current` após validação.
- Para reproduzir um resultado, usar o mesmo `<sha>` e o mesmo checksum dos dados.

---

## 11. Comandos

### Setup

```bash
sudo apt update
sudo apt install -y python3 python3-venv

# Usar qualquer interpretador >=3.11 disponível (por exemplo, python3 ou python3.11).
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

### Pipeline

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

### Testes

```bash
pytest -q
python -m compileall src
```

---

## 12. Dependências

```text
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
xgboost>=2.0
pyarrow>=14
joblib>=1.3
matplotlib>=3.7
pytest>=7
```

Opcional:

```text
shap>=0.44
seaborn>=0.13
```

Não instalar PyTorch ou TensorFlow.

---

## 13. README — estrutura mínima

```text
# CGMacros Meal Recommender

## Problema
## Dados
## Instalação
## Uso
## Modelo
## Resultados
## Limitações
## Ética e segurança
```

O README deve conter:

- [x] Escopo e não escopo.
- [x] Comandos de instalação.
- [x] Comandos de execução.
- [x] Exemplo de saída.
- [x] Métricas do modelo.
- [x] Comparação com baselines.
- [x] Limitações:
  - refeições auto-relatadas;
  - macros estimados;
  - sem alimentos específicos;
  - sem causalidade;
  - sem medicação;
  - atividade apenas como contexto;
  - 45 participantes.
- [x] Disclaimer médico.

---

## 14. Riscos e cortes

| Risco | Probabilidade | Impacto | Mitigação |
|---|---|---|---|
| Dados demoram | Média | Alto | Processar 3 participantes primeiro; rodar todos no fim |
| Modelo fraco | Média | Médio | Baselines e recomendações baseadas em regras |
| Recomendação fora do suporte | Média | Alto | Filtrar por p05–p95 |
| Hipoglicemia | Baixa | Alto | Regras de segurança e disclaimer |
| Falta de tempo | Alta | Alto | Cortar itens da lista abaixo |
| Integração quebra | Média | Médio | Contrato de dados e CLI simples |
| Vazamento de dados | Baixa | Alto | Teste de features e splits |

### Ordem de corte

1. SHAP.
2. Incerteza por ensemble.
3. Sensibilidade Libre.
4. Análise de erros detalhada.
5. Importância de features.
6. RandomForest/ablação extra.
7. README expandido.

Não cortar:

- validação por participante;
- segurança;
- QC;
- baselines;
- limitações;
- teste smoke.

---

## 15. Teste smoke

O teste deve verificar:

- [x] Leitura de 2 participantes sem erro.
- [x] Presença de `subject` e `timestamp`.
- [x] iAUC não negativo.
- [x] Folds de treino e teste sem interseção.
- [x] Features proibidas ausentes.
- [x] Candidato isocalórico dentro de ±10%.
- [x] `demo` retorna 3 dias.
- [x] Cada dia tem 1–2 oportunidades.
- [x] JSON serializável.
- [x] Nenhum caminho absoluto fixo no código.

---

## 16. Apresentação do código

Roteiro sugerido:

1. **Problema e escopo** (30 s)
   - 6 dias de histórico; 1–2 hábitos alimentares por dia; 3 dias.
   - Atividade apenas como contexto.
2. **Dados** (1 min)
   - 45 participantes; 1.706 refeições; Dexcom primário.
   - Limitações de QC.
3. **Arquitetura** (1 min)
   - `data → features → model → recommender → CLI`.
4. **Modelo** (1 min)
   - iAUC; GroupKFold; baselines; ablação de atividade.
5. **Demo** (1–2 min)
   - `prepare`, `train-meal`, `demo`.
   - Mostrar JSON e plano de 3 dias.
6. **Segurança e limitações** (1 min)
   - isocalórico; sem causalidade; sem medicação; hipoglicemia.
7. **O que faria com mais tempo** (30 s)
   - validação prospectiva; alimentos específicos; atividade como recomendação.

---

## 17. Premissas

- O enunciado permite focar em alimentação.
- O README é parte da entrega.
- Não há relatório separado.
- Não há demo interativa.
- A atividade é apenas contexto pré-refeição.
- O plano de 3 dias é uma sequência de oportunidades de mudança, não um cardápio.
- A carga de 3 dias é a soma dos iAUC previstos, não TIR.
- A recomendação é associacional, não causal.
- O modelo será validado por participante, não por refeição aleatória.
- O time usa Git com branches curtas e integração diária.
- Há um repositório privado no GitHub/GitLab ou um bare repo no servidor.
- Cada pessoa tem seu próprio clone e seu próprio `artifacts/`.
- Há uma janela diária de 15 min para alinhamento e integração.
