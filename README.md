# Synthetic Chagatai–English dataset

Проект создаёт новые пары **Chagatai (Arabic script) → English** и проверяет их
через независимую локальную NLLB-модель.

```text
Новый English seed
       ↓ Groq + BM25-примеры из train
Synthetic Chagatai + исходный English
       ↓ NLLB: Chagatai → English
Обратный English
       ↓ BLEU / chrF++ / BERTScore + SQLite + MLflow
```

Round-trip score показывает, может ли независимая NLLB восстановить исходный
смысл. Он не заменяет ручную проверку исторического чагатайского языка.

## Что лежит в проекте

| Файл | Назначение |
|---|---|
| `train.jsonl` | Единственный источник BM25-примеров для промпта. |
| `test.jsonl` | Отложенный split; не используется для retrieval. |
| `synthetic_english_seeds.jsonl` | Новые English-затравки для генерации. |
| `synthesize_chagatai.py` | Генерация English → Chagatai через Groq. |
| `run_nllb.py` | Локальный NLLB-перевод Chagatai → English. |
| `evaluate.py` | Метрики, запись в SQLite и логирование в MLflow. |
| `data/experiments.sqlite` | Runs, пары, предсказания и численные метрики. |
| `mlflow.db` и `mlruns/` | Локальные metadata и artifacts MLflow. |
| `artifacts/` | JSONL/JSON промежуточных результатов. |

## Установка

Нужны Python 3.11+ и [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env
```

Заполните `.env`:

```dotenv
GROQ_API_KEY=...      # нужен для генерации Chagatai
HF_TOKEN=...          # нужен для загрузки NLLB с Hugging Face
```

`.env`, `artifacts/`, `data/` и `mlruns/` не должны попадать в Git.

## Быстрый запуск

Ниже — полный запуск на 20 новых предложениях. Это рекомендуемый размер для
первой проверки; `--limit` означает число English seeds, а не число токенов.

### 1. Создать синтетические пары

```bash
uv run python synthesize_chagatai.py \
  --output artifacts/synthetic_chagatai_eng.jsonl \
  --limit 20
```

Что происходит:

1. Для каждого English seed BM25 ищет 5 похожих **English**-переводов в
   `train.jsonl`.
2. В промпт добавляются найденные пары в формате `English → Chagatai`.
3. Groq (`openai/gpt-oss-120b`) создаёт чагатайский текст арабицей.
4. Скрипт отклоняет буквальные дубликаты English и Chagatai из `train.jsonl` и
   `test.jsonl`.

Для печати каждого prompt и ответа модели добавьте:

```bash
--show-prompts --show-responses
```

Если процесс был остановлен, продолжите без повтора уже готовых пар:

```bash
uv run python synthesize_chagatai.py \
  --output artifacts/synthetic_chagatai_eng.jsonl \
  --limit 20 --resume
```

### 2. Проверить пары через NLLB

```bash
uv run python run_nllb.py \
  --input artifacts/synthetic_chagatai_eng.jsonl \
  --output artifacts/nllb_synthetic_eng.jsonl \
  --limit 20 \
  --device cpu
```

Используется `BekaBratan/nllb200-SmartInit-v5` в направлении `chg_Arab →
eng_Latn`. Первый запуск скачает модель. На macOS `cpu` — стабильный режим;
`mps` можно пробовать отдельно после smoke-теста.

### 3. Посчитать метрики и сохранить эксперимент

```bash
uv run python evaluate.py \
  --input artifacts/nllb_synthetic_eng.jsonl \
  --output artifacts/nllb_synthetic_metrics.json
```

Команда:

- считает corpus BLEU, chrF++ и multilingual BERTScore;
- сохраняет исходные пары, NLLB predictions и metrics в
  `data/experiments.sqlite`;
- создаёт MLflow run в `mlruns/`;
- сохраняет в MLflow таблицу `translations.json`:

| `chagatai_synthetic` | `english_seed` | `english_nllb` |
|---|---|---|
| текст Groq | исходная English-затравка | обратный перевод NLLB |

Если файл метрик уже существует, добавьте `--overwrite`.

## Просмотр MLflow

```bash
uv run mlflow ui
```

Откройте URL из терминала. В нужном run перейдите в **Artifacts** →
`translations.json`, чтобы сравнить три текста построчно.

## Как читать метрики

- **BLEU** — строгая n-gram метрика; для коротких или перефразированных
  предложений может быть низкой даже при сохранённом смысле.
- **chrF++** — хорошо отражает близость слов и морфологии.
- **BERTScore F1** — семантическая близость; в проекте считается
  `xlm-roberta-large`.

Для отбора синтетики используйте метрики вместе с ручной проверкой: особое
внимание именам, титулам, пропущенным отношениям и современным формам языка.

## Формат синтетической пары

```json
{
  "src_text": "چاغاتای متن",
  "tgt_text": "English source sentence.",
  "src_lang": "chg_Arab",
  "tgt_lang": "eng_Latn",
  "source_type": "synthetic_generated"
}
```
