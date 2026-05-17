# Production scripts (`prod_files`)

Этот набор скриптов делает прод-инференс по одному тикеру и LLM-решение:

1. Парсит MOEX/ALGOPACK данные по тикеру.
2. Строит фичи в той же логике, что в `eda_moex.ipynb` и `train_model_final.ipynb`.
3. Загружает `model.pkl` и `features.pkl`.
4. Возвращает:
   - полный CSV с сырыми + вычисленными фичами,
   - CSV с последним вектором признаков,
   - CSV/JSON с `proba_up` и классом.
5. (Опционально) запускает LLM-агента, который на входе получает:
   - тикер,
   - текущую цену,
   - `proba_up` от бустинга,
   - доступную сумму (`cash_rub`),
   - количество активных позиций (`open_positions`),
   - новости по тикеру.
   И возвращает:
   - `action`: `long|short|skip`,
   - `summary`,
   - `confidence` от 0 до 10.

## Что нужно заранее

- Переменная окружения `MOEX_KEY` с токеном ALGOPACK.
- Сохранённые из ноутбука:
  - `model.pkl`
  - `features.pkl` (список колонок `feature_cols`)
  - опционально `fill_values.pkl` (медианы train для иммутации)

## Как сохранить pkl в ноутбуке

```python
import pickle

with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('features.pkl', 'wb') as f:
    pickle.dump(feature_cols, f)

# Опционально, если хотите строгую иммутацию как на train:
fill_values = train_f[feature_cols].median(numeric_only=True).to_dict()
with open('fill_values.pkl', 'wb') as f:
    pickle.dump(fill_values, f)
```

## Запуск

Из корня проекта:

```bash
.venv/bin/python prod_files/src/predict_ticker.py \
  --ticker SBER \
  --model-pkl prod_files/artifacts/model.pkl \
  --features-pkl prod_files/artifacts/features.pkl \
  --fill-values-pkl prod_files/artifacts/fill_values.pkl \
  --lookback-days 45 \
  --warmup-days 180 \
  --alerts-cum-start 2023-01-01 \
  --cache-dir prod_files/runtime/cache \
  --cache-overlap-days 5 \
  --output-dir prod_files/runtime/output
```

Запуск LLM-решения:

```bash
.venv/bin/python prod_files/src/decide_trade.py \
  --ticker SBER \
  --current-price 315.42 \
  --proba-up 0.64 \
  --cash-rub 150000 \
  --open-positions 2 \
  --output-dir prod_files/runtime/output
```

Или через launcher:

```bash
chmod +x prod_files/scripts/run_trade_decision.sh
./prod_files/scripts/run_trade_decision.sh SBER 315.42 0.64 150000 2
```

Если хочешь использовать последний `prediction_<TICKER>.json` как источник цены и `proba_up`:

```bash
./prod_files/scripts/run_trade_decision.sh \
  SBER 0 0 150000 2 prod_files/runtime/output/prediction_SBER.json
```

Если `fill_values.pkl` нет, скрипт заполнит пропуски `-1`.
`warmup-days` нужен, чтобы индикаторы (`MA/RSI/MACD/лаги`) совпадали с train логикой.
`cache-dir` и `cache-overlap-days` включают инкрементальный режим:

- первый запуск тянет историю и сохраняет кеш,
- следующие запуски догружают только новые дни + небольшой overlap,
- затем конкатенируют с кешем и пересчитывают признаки.

## Что сохраняется по умолчанию

По умолчанию скрипт перезаписывает только обязательные файлы:

- `prediction_<TICKER>.csv`
- `prediction_<TICKER>.json`

`raw_features` и `vector` не сохраняются (чтобы не плодить файлы).

Для debug можно включить:

```bash
--save-raw-csv --save-vector-csv
```

Если нужен timestamp в именах (история запусков), добавьте:

```bash
--append-timestamp
```

## Выходные файлы

В `--output-dir`:

- `raw_features_<ticker>_<ts>.csv` — весь фрейм после feature engineering.
- `vector_<ticker>_<ts>.csv` — последний вектор признаков для модели.
- `prediction_<ticker>_<ts>.csv` — предсказание вероятности.
- `prediction_<ticker>_<ts>.json` — то же в JSON.
- `decision_<ticker>.json` — решение LLM-агента (`action`, `summary`, `confidence`) + новости/мета.

