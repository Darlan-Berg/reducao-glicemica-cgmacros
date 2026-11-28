# SERVIDOR

Este arquivo é um protocolo executável. No servidor, inicie o `opencode` na raiz do repositório e use este prompt:

```text
Leia SERVIDOR.md e execute exatamente as instruções da seção "Protocolo para o opencode".
Não comite nada, não crie PR e pare se faltar informação obrigatória.
Ao final, reporte o checklist de saída.
```

## Regras para o opencode

1. Trabalhar sempre a partir da raiz do repositório.
2. Não comitar, não fazer `git pull`, não criar branch e não criar PR.
3. Não inventar URL de repositório nem caminho de dados; se faltar, perguntar ao usuário.
4. Não instalar pacotes do sistema com `sudo`; se `git` ou Python `>=3.11` faltarem, parar e informar.
5. Não alterar `pyproject.toml`, `requirements.txt`, código-fonte ou testes.
6. Não adicionar dados brutos, Parquets, `.joblib`, CSVs de previsão ou `.venv` ao Git.
7. Se houver modificações em arquivos versionados antes de começar, parar e perguntar.
8. Não usar `git checkout --`, `git restore` ou `git reset --hard` para descartar alterações.
9. Se `prepare` ou `train-meal` alterarem JSONs versionados de métricas, mostrar o `git diff` e não sobrescrever automaticamente.
10. Ao final, deixar o ambiente pronto e relatado; não encerrar com "pronto" sem executar as verificações.

## Informações obrigatórias do usuário

Antes dos passos 3 em diante, o usuário deve fornecer:

- `DATA_ROOT`: caminho absoluto do diretório que contém `bio.csv` e as pastas `CGMacros-<id>/`.
- Se o repositório ainda não estiver clonado: a URL real do repositório.

Se o repositório já estiver no servidor, `DATA_ROOT` é a única informação obrigatória. O caminho deve ser fornecido no momento da execução; não versionar caminhos locais neste arquivo.

## Protocolo para o opencode

### Passo 0 — Confirmar contexto

Executar:

```bash
pwd
git rev-parse --show-toplevel
git status --short --branch --untracked-files=all
git remote -v
git log -1 --oneline --decorate
python3 --version
command -v python3 || true
command -v git
```

Critérios:

- `git rev-parse --show-toplevel` deve apontar para este repositório.
- `python3 --version` deve ser `>=3.11`. Se `python3` não existir ou for mais antigo, usar outro interpretador `>=3.11`; caso contrário, parar.
- Ignorar `?? SERVIDOR.md` na checagem inicial de sujeira.
- Se houver outros arquivos versionados modificados, parar e perguntar.

### Passo 1 — Criar ou reutilizar o ambiente virtual

```bash
source .venv/bin/activate 2>/dev/null || python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip check
python -m cgmacros --help
python -V
python -m pip list --format=freeze
```

Critérios:

- `python -m pip check` deve terminar sem conflitos.
- `python -m cgmacros --help` deve mostrar os subcomandos `prepare`, `train-meal` e `demo`.
- Não instalar PyTorch nem TensorFlow.
- Não modificar `.venv` manualmente fora dos comandos acima.

### Passo 2 — Validar dados brutos

O diretório informado em `DATA_ROOT` precisa ter esta estrutura mínima:

```text
CGMacros/
  bio.csv
  CGMacros-1/
    CGMacros-1.csv
  CGMacros-2/
    CGMacros-2.csv
  ...
```

Executar, substituindo o caminho pelo valor fornecido pelo usuário:

```bash
export DATA_ROOT=/caminho/absoluto/para/CGMacros

python - <<'PY'
import os
from pathlib import Path

root = Path(os.environ["DATA_ROOT"])
missing = []
if not (root / "bio.csv").is_file():
    missing.append("bio.csv")
matches = sorted(root.glob("CGMacros-*/CGMacros-*.csv"))
if not matches:
    missing.append("CGMacros-*/CGMacros-*.csv")
if missing:
    raise SystemExit(f"dados ausentes em {root}: {missing}")
print(f"dados ok: {root}; participantes CSV: {len(matches)}")
PY
```

Critérios:

- Se `DATA_ROOT` não foi informado, parar e perguntar.
- Se faltar `bio.csv` ou qualquer `CGMacros-*.csv`, parar e informar o caminho conferido.
- Não copiar, mover, renomear ou editar dados brutos.

### Passo 3 — Configurar variáveis de execução

```bash
export CGMACROS_SEED=42
export CGMACROS_N_JOBS=4
export CGMACROS_LOG_LEVEL=INFO
```

Em servidores com pouca memória, usar `CGMACROS_N_JOBS=2` ou `1`. Não alterar `CGMACROS_SEED`.

### Passo 4 — Preparar dados e treinar

```bash
python -m cgmacros prepare \
  --data-root "$DATA_ROOT" \
  --out artifacts

python -m cgmacros train-meal \
  --artifacts artifacts
```

Critérios de sucesso:

- `prepare` deve terminar com contagens equivalentes a `45 participantes`, `1706 refeicoes` e `1645 alvos`.
- `train-meal` deve criar:
  - `artifacts/processed/splits.json`
  - `artifacts/processed/qc.json`
  - `artifacts/models/meal.joblib`
  - `artifacts/models/meal_features.json`
  - `artifacts/metrics/meal.json`
  - `artifacts/metrics/ablation.json`
  - `artifacts/metrics/feature_importance.json`
  - `artifacts/metrics/error_analysis.json`
  - `artifacts/metrics/meal_predictions.csv`
- A variante esperada é `without_activity`, mas se a ablação escolher outra, reportar; não forçar.

Conferência obrigatória:

```bash
python - <<'PY'
import json
from pathlib import Path

root = Path("artifacts")
required = [
    "processed/splits.json",
    "processed/qc.json",
    "models/meal.joblib",
    "models/meal_features.json",
    "metrics/meal.json",
    "metrics/ablation.json",
    "metrics/feature_importance.json",
    "metrics/error_analysis.json",
    "metrics/meal_predictions.csv",
]
missing = [item for item in required if not (root / item).is_file()]
if missing:
    raise SystemExit(f"artefatos ausentes: {missing}")

meal = json.loads((root / "metrics" / "meal.json").read_text(encoding="utf-8"))
ablation = json.loads((root / "metrics" / "ablation.json").read_text(encoding="utf-8"))
print("summary:", meal["summary"])
print("ablation selected:", ablation["selected"])
PY
```

Valores de referência da última execução validada: MAE `2010.5`, RMSE `2576.2`, Spearman `0.6010`, `n=1211`. Pequenas diferenças são aceitáveis se as versões forem diferentes; grandes diferenças devem ser reportadas.

### Passo 5 — Atualizar avaliação offline do recomendador

`train-meal` não recalcula `recommender_evaluation.json`. Executar:

```bash
python - <<'PY'
from pathlib import Path

import pandas as pd

from cgmacros.features.meal import load_meal_dataset
from cgmacros.models.artifacts import load_model_bundle
from cgmacros.models.json_utils import from_json_text
from cgmacros.recommender import (
    evaluate_recommender,
    filter_candidates,
    generate_candidates_table,
    rank_candidates,
    typical_meals,
    write_evaluation,
)

root = Path("artifacts")
processed = root / "processed"
dataset = load_meal_dataset(processed)
static = pd.read_parquet(processed / "participants.parquet")
cgm = pd.read_parquet(processed / "cgm_5min.parquet")
bundle = load_model_bundle(root)
metrics = from_json_text((root / "metrics" / "meal.json").read_text(encoding="utf-8"))

typical = typical_meals(dataset.frame, static)
candidates = filter_candidates(typical, generate_candidates_table(typical))
ranked = rank_candidates(dataset, typical, candidates, bundle, cgm=cgm, static=static)
payload = evaluate_recommender(
    dataset, typical, candidates, ranked, bundle, cgm, static, metrics
)
write_evaluation(payload, root / "metrics" / "recommender_evaluation.json")

print(
    payload["n_typical_groups"],
    payload["n_candidates"],
    payload["n_model_groups"],
)
PY
```

Valores de referência: `176` grupos típicos, `5866` candidatos, `107` grupos modelo, `safe_rate 1.0`, comparação pareada com `46` grupos e ganho de `484.5` mg/dL·min sobre `time_minus_30`.

### Passo 6 — Gerar e validar o exemplo determinístico

```bash
python - <<'PY'
from cgmacros.pipelines.recommend import build_subject_plan
from cgmacros.recommender import validate_subject_payload, write_subject_payload

payload = build_subject_plan(
    "artifacts",
    "12",
    generated_at="2026-11-27T12:00:00Z",
)
validate_subject_payload(payload)
write_subject_payload(payload, "examples/subject_12.json")
print(payload["subject"], payload["generated_at"], len(payload["days"]))
PY
```

Critério: saída `12 2026-11-27T12:00:00Z 3`.

### Passo 7 — Verificação final

```bash
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -q -p no:cacheprovider
python -m compileall -q src
git diff --check
git status --short --branch --untracked-files=all
```

Critérios:

- `pytest` sem falhas.
- `compileall` sem erros.
- `git diff --check` sem saída.
- Nenhum dado bruto, Parquet, `.joblib`, CSV de previsão ou `.venv` no `git status`.
- Se JSONs versionados mudaram, mostrar `git diff -- artifacts/metrics examples` e aguardar decisão do usuário.

### Passo 8 — Relatório final obrigatório

Ao terminar, reportar exatamente:

```text
Branch:
Commit:
Python:
Dados (DATA_ROOT):
Versão do XGBoost:
Resultado do prepare:
Variante selecionada:
Métricas do modelo:
Avaliação do recomendador:
Exemplo validado:
Testes:
compileall:
git diff --check:
git status:
Pendências:
```

Se qualquer passo tiver sido pulado, explicar o motivo no campo `Pendências`.

## Versões de referência

Ambiente validado localmente:

| Pacote | Versão |
|---|---:|
| Python | 3.14.8 |
| numpy | 2.5.5 |
| pandas | 3.1.1 |
| scikit-learn | 1.9.1 |
| xgboost | 3.4.1 |
| pyarrow | 26.0.1 |
| joblib | 1.6.0 |
| pytest | 9.2.0 |

Não são requisitos exatos; o projeto declara limites inferiores em `pyproject.toml` e `requirements.txt`. Para reproducibilidade estrita, fixar as versões do ambiente virtual e reportá-las.

## Problemas comuns

| Sintoma | Ação |
|---|---|
| `python3: command not found` ou versão `<3.11` | usar outro Python `>=3.11`; se não houver, parar e informar |
| `python -m pip check` com conflito | parar e reportar o conflito; não forçar reinstalação |
| `dados ausentes` no Passo 2 | conferir `DATA_ROOT` com o usuário |
| contagens diferentes de `45/1706/1645` | parar e reportar; não continuar o treino |
| processo morto por OOM | reduzir `CGMACROS_N_JOBS` para `2` ou `1` e repetir o Passo 4 |
| `FileNotFoundError` em `meal.joblib` | repetir `python -m cgmacros train-meal` |
| artefatos no `git status` | não adicionar; conferir `.gitignore` e reportar |
| métricas versionadas alteradas | mostrar `git diff`; não descartar nem comitar sem autorização |
