# ReRank

Двухстадийная рекомендательная система на датасете RetailRocket:
retrieval (ItemKNN / ALS / Two-Tower) → ranking (CatBoost YetiRank) → online serving (FastAPI)

## Идея

Сравнить прогрессию моделей рекомендаций на одном бенчмарке, выбрать лучшие сочетания
для двух стадий и упаковать пайплайн в low-latency сервис

| Стадия    | Модель                          | Назначение           |
|-----------|---------------------------------|----------------------|
| Baseline  | Popularity                      | sanity check         |
| Retrieval | ItemKNN (`implicit`)            | item-item CF         |
| Retrieval | ALS (`implicit`)                | матричное разложение |
| Retrieval | Two-Tower                       | learned embeddings |
| Ranker    | CatBoost YetiRank на top-200    | финальное ранжирование |

Метрики: Recall@10/100/200, NDCG@10, MAP@10. Сплит - по времени


## Результаты

### Retrieval на test (метрика - Recall@K)

Цель кандидатогенератора - впихнуть правильный айтем в пул. Качество порядка внутри
пула здесь не важно, важна полнота.

| Модель      | R@10   | R@100  | R@200      |
|-------------|--------|--------|------------|
| Popularity  | 0.0037 | 0.0229 | 0.0358     |
| ALS         | 0.0340 | 0.0990 | 0.1258     |
| ItemKNN     | 0.0658 | 0.2058 | **0.2708** |

ItemKNN с большим отрывом - он и используется как генератор кандидатов для ранкера.

### Ranking на test (метрики - NDCG@10, MAP@10)

| Pipeline           | NDCG@10 | MAP@10 |
|--------------------|---------|--------|
| ItemKNN top-10     | 0.0505  | 0.0430 |
| ItemKNN + CatBoost | 0.2144  | 0.1984 |

CatBoost-ранкер даёт ≈4× прирост NDCG@10 на тех же 200 кандидатах от ItemKNN

### Latency сервиса

Замер на 500 запросах, один воркер uvicorn, CPU:

| p50    | p95    | p99     |
|--------|--------|---------|
| 6.1 мс | 8.6 мс | 10.8 мс |


## Как запустить

### Подготовка

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Скачать RetailRocket с https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset
и положить `events.csv` в `data/raw/`.

### Пайплайн

```bash
python -m rerank.data.prepare        # train/val/test split
python -m rerank.models.popularity   # baseline
python -m rerank.models.itemknn      # retrieval-модели
python -m rerank.models.als
python -m rerank.models.two_tower
python -m rerank.data.candidates     # генерация кандидатов от ItemKNN
python -m rerank.data.features       # фичи для ранкера
python -m rerank.models.ranker       # обучение и оценка ранкера
python -m rerank.eval.compare        # честное сравнение retrieval на test
```

### Сервинг

```bash
python -m rerank.build_artifacts
uvicorn rerank.serving.app:app --host 0.0.0.0 --port 8000
python -m rerank.serving.bench
```

Или через Docker:

```bash
python -m rerank.build_artifacts
docker compose up --build
```