# DevOps инструкция (prod_files)

## Что есть

- `prod_files/src/predict_ticker.py` — основной скрипт инференса по 1 тикеру.
- `prod_files/src/decide_trade.py` — LLM-агент принятия решения по сделке.
- `prod_files/scripts/run_predict.sh` — короткий launcher (рекомендуется для эксплуатации).
- `prod_files/scripts/run_trade_decision.sh` — launcher для LLM-решения.
- `prod_files/src/pipeline.py` — вычисление/обновление фичей.

## Обязательные файлы

В `prod_files/artifacts/` должны лежать:

- `model.pkl`
- `features.pkl`
- `fill_values.pkl` (желательно)

## Переменные окружения

- `MOEX_KEY` — токен ALGOPACK.
- `POLZA_API_KEY` (или `POLZA_AI_API_KEY`) — ключ LLM API.

Варианты задания:

1. Через `.env` в корне проекта:
   - `MOEX_KEY=...`
2. Через окружение контейнера/сервиса.

## Рекомендуемый запуск

Из корня проекта:

```bash
chmod +x prod_files/scripts/run_predict.sh
./prod_files/scripts/run_predict.sh SBER
```

Для LLM-решения:

```bash
chmod +x prod_files/scripts/run_trade_decision.sh
./prod_files/scripts/run_trade_decision.sh SBER 315.42 0.64 150000 2
```

Где аргументы:
1. `ticker`
2. `current_price`
3. `proba_up` (вероятность от бустинга)
4. `cash_rub`
5. `open_positions`
6. (опционально) путь к `prediction_<TICKER>.json` для автоподстановки `current_price` и `proba_up`

С фиксированной датой (для ретропроверки):

```bash
./prod_files/scripts/run_predict.sh SBER 2026-05-13
```

## Что делает скрипт

1. Читает/обновляет `runtime/store/features_<TICKER>.csv`.
2. Если store свежий, API fetch пропускается.
3. Формирует последний вектор признаков.
4. Считает `proba_up` и класс.
5. Пишет:
   - `prod_files/runtime/output/prediction_<TICKER>.csv`
   - `prod_files/runtime/output/prediction_<TICKER>.json`
6. LLM-скрипт подтягивает новости по тикеру и пишет:
   - `prod_files/runtime/output/decision_<TICKER>.json`

## Инкрементальная логика данных

- Первый запуск: store seed из `notebooks/moex_full_dataset.csv` (если store пуст).
- Далее: догружается только хвост + overlap, затем merge в store.
- Это снижает latency и нагрузку на API.

## Ожидаемое время

- Если store свежий: ~5 секунд на тикер.
- Если нужна догрузка API: дольше (зависит от объема дельты/сети).

## Health-check

Проверить, что запуск успешен:

1. Exit code = 0
2. Обновился `prod_files/runtime/output/prediction_<TICKER>.json`
3. В JSON есть поля:
   - `ticker`
   - `datetime`
   - `proba_up`
   - `pred_up_05`
4. Для LLM-решения:
   - `decision.action` in (`long`, `short`, `skip`)
   - `decision.summary`
   - `decision.confidence` (0..10)

## Пример cron (каждые 3 часа)

```cron
0 */3 * * * cd /home/ubuntu/moex_project && /home/ubuntu/moex_project/prod_files/scripts/run_predict.sh SBER >> /var/log/moex_predict.log 2>&1
```

