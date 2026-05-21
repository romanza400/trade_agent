Что сделано
1. packages/signals/src/moex_signals/technical.py — функция compute_amplitude_score()
Агрегирует 4 поля price_dynamics в одно число 0–1:
score = 0.40 × (range_pct_5d / 0.06) + 0.30 × (avg_daily_range_pct / 0.03) + 0.30 × trendiness
2. packages/news/src/moex_news/agent.py — UniverseReviewItem + payload + промпт
Добавлено поле amplitude_score: Optional[float] в UniverseReviewItem
Добавлено в JSON-payload для Pass 2 (candidates_payload)
В REVIEW_SYSTEM_PROMPT добавлен блок «КАК ИСПОЛЬЗОВАТЬ amplitude_score» с описанием диапазонов:
Диапазон
Значение
Влияние на confidence
0.00–0.20
Спящий/боковик
−2
0.20–0.40
Слабое движение
При равных — проигрывает
0.40–0.60
Норм
Нейтрально
0.60–0.80
Активный
+1
0.80–1.00
Очень активный
+1..+2
3. packages/agents/src/moex_agents/judge.py — вычисление и передача
В batch_decide_with_llm_two_pass при формировании review_items для Pass 2:
Вызывается compute_amplitude_score(price_dynamics[ticker])
Результат передаётся в UniverseReviewItem(amplitude_score=amp_score)
Итого по потоку данных:
Pass 1: price_dynamics (4 числа) → LLM видит детально, принимает решение
                ↓
Pass 2: amplitude_score (1 число, агрегат) → LLM видит для ВСЕХ 20 тикеров,
         может сравнивать и предпочитать активные активы при ре-ранжировании

```
Pass 1: price_dynamics (4 числа) → LLM видит детально, принимает решение
                ↓
Pass 2: amplitude_score (1 число, агрегат) → LLM видит для ВСЕХ 20 тикеров,
         может сравнивать и предпочитать активные активы при ре-ранжировании
```

------------

Что добавлено
1. Time Checker — возрастная фиксация прибыли (main.py)
Новый параллельный цикл _time_checker_loop, отдельный от risk watcher'а:
Запускается как asyncio.Task в run() параллельно с основным циклом и risk watcher'ом
Интервал: каждый час (настраивается через time_checker_interval_seconds)
Логика: проходит по всем открытым позициям, для каждой:
Проверяет возраст из реестра _position_entry_times
Если позиция старше 5.5 часов (time_checker_max_hold_minutes: 330) И в плюсе (PnL > 0%) → закрывает
Если PnL ≤ 0 → не трогает (ждём SL или переоткрытие на следующем rebalance)
Координируется через _cycle_lock — не может работать одновременно с rebalance или risk watcher
2. Graceful Shutdown — закрытие позиций по SIGTERM (main.py)
При получении SIGTERM/SIGINT (docker stop, k8s preStop):
request_shutdown() ставит _shutdown_event
Основной цикл и все watcher'ы завершаются
Новое: в shutdown() вызывается _graceful_shutdown_close_all():
Использует уже существующий _flatten_broker_positions_at_cycle_start (до 10 раундов)
Закрывает все позиции у брокера
Логирует результат
Сохраняет финальный snapshot и закрывает соединения
Управляется флагом graceful_shutdown_close_positions: true (можно отключить в конфиге).
3. Конфигурация (config.py + settings.yaml)
```python
# Time Checker
time_checker_enabled: true
time_checker_interval_seconds: 3600   # каждый час
time_checker_max_hold_minutes: 330    # 5.5 часов

# Graceful Shutdown
graceful_shutdown_close_positions: true
```

Как работают все 3 параллельных цикла:
Цикл
Что делает
Интервал
Main rebalance
Скринер → LLM → взвешенный вход
По паттерну (2d/1d)
Risk watcher
TP (≥1.42%) и SL (≤-1.1%) по PnL
120 сек
Time checker
Старше 5.5ч И в плюсе → закрыть
1 час
Все три координируются через _cycle_lock — одновременно работает только один.