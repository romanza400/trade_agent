# MOEX Trading Bot — обзор системы

> Документ для жюри хакатона. Описывает, как устроен бот, как принимаются решения,
> что и где работает параллельно, и каких краевых случаев бот опасается.

---

## TL;DR

Бот торгует акциями на Московской бирже через ArenaGo-песочницу.
Горизонт удержания — **1–2 дня**, корзина — **до 3 позиций** (максимум 2 шорта).
Решения принимает LLM (`deepseek-v4-pro` через polza.ai) в два прохода поверх
ML-бустинга (LightGBM, 9-часовое предсказание) и технического анализа.

Параллельно работают **3 цикла** — основной rebalance, risk watcher и time
checker. Они координируются через единый `asyncio.Lock`, поэтому никогда не
дерутся за брокер. Каждое закрытие позиции по PnL или времени **немедленно
запускает мини-replace** (screener → LLM 2 passes → 1 новый актив).

К моменту дедлайна (`final_liquidation_at` в конфиге) бот гарантированно
выходит в ноль и завершает работу.

---

## Обязательно перед запуском (чек-лист конфига)

Формат: `настройка` — что делает (`пример prod`).

- `broker.type` — выбирает брокер-режим (`arenago`).
- `broker.portfolio_name` — имя портфеля/бота в ArenaGo (`YA_week`).
- `trading.total_capital` — стартовый капитал стратегии (`1000000`).
- `trading.commission_rate` — комиссия на сторону сделки (`0.0005` = 0.05%).
- `schedule.rebalance_top_n` — сколько позиций держим одновременно (`3`).
- `schedule.rebalance_max_shorts` — лимит шортов в портфеле (`2`).
- `schedule.rebalance_day_pattern` — частота полного ребаланса (`[2, 1]`).
- `schedule.profit_watcher_take_profit_pct` — TP для watcher (`1.42`).
- `schedule.stop_loss_pct` — SL для watcher (`1.1`).
- `schedule.time_checker_max_hold_minutes` — через сколько минут фиксировать плюс по времени (`330`).
- `schedule.rebalance_skip_fresh_positions_minutes` — базовая защита свежих позиций от main cycle (`180`).
- `schedule.watcher_replace_immunity_minutes` — расширенный иммунитет позиций от mini-replace (`1440`).
- `schedule.final_liquidation_at` — жёсткое время полного выхода из позиций (`2026-06-10T14:00:00+03:00`).
- `news.llm_model` — рабочая LLM-модель для Pass-1/Pass-2 (`deepseek/deepseek-v4-pro`).
- `news.min_confidence` — минимальная уверенность LLM, ниже которой сигнал режется в HOLD (`3`).
- `boosting.candle_period` — таймфрейм свечи для ML-модели (`3h`).

Что проверить в `config/.env` перед стартом:

- `SANDBOX_API_KEY` — ключ ArenaGo.
- `POLZA_API_KEY` — ключ доступа к LLM API.
- `TZ` — часовой пояс (`Europe/Moscow`).

---

## 1. Архитектура

```
                          ┌──────────────────────────────┐
                          │       TradingBot (main.py)   │
                          │                              │
                          │   ┌─── asyncio.Lock ────┐    │
                          │   │  (общий замок) ──────────┼─→ брокер
                          │   └──────────────────────┘   │
                          └──┬───────────┬───────────┬───┘
                             │           │           │
                ┌────────────▼─┐  ┌──────▼────┐  ┌───▼─────────┐
                │ Main cycle    │  │ Risk      │  │ Time        │
                │ rebalance     │  │ watcher   │  │ checker     │
                │ (по pattern   │  │ (2 мин)   │  │ (1 час)     │
                │  2/1 день)    │  │ TP+SL     │  │ возр.+PnL>0 │
                └───────┬───────┘  └─────┬─────┘  └─────┬───────┘
                        │                │              │
                        ▼                ▼              ▼
        ┌─────────────────────────────────────────────────────────┐
        │              Конвейер принятия решения                  │
        │                                                         │
        │  Screener → Boosting (LightGBM) → Technical (RSI/MACD)  │
        │                       │                                 │
        │                       ▼                                 │
        │            LLM Pass-1 (per-ticker)                      │
        │                       │                                 │
        │                       ▼                                 │
        │            LLM Pass-2 (portfolio review                 │
        │                        + amplitude_score)               │
        │                       │                                 │
        │                       ▼                                 │
        │            Hybrid score (LLM × Boosting)                │
        │                       │                                 │
        │                       ▼                                 │
        │         Ранжирование → выбор TOP-N → веса по score      │
        └──────────────────────┬──────────────────────────────────┘
                               ▼
                  ┌─────────────────────────────┐
                  │ ExecutionAgent              │
                  │ (margin-retry, lot-clip,    │
                  │  tail-flush на закрытии)    │
                  └─────────────┬───────────────┘
                                ▼
                       ArenaGo API / Paper
```

### Пакеты

| Пакет | Что делает |
|-------|-----------|
| `moex_data` | MOEX ISS клиент, OHLCV хранилище (parquet), SQLite журнал |
| `moex_signals` | Технические индикаторы, `price_dynamics`, `amplitude_score` |
| `moex_boosting` | LightGBM-модель: вероятность роста через 3 трёхчасовых свечи (~9ч) |
| `moex_news` | Парсинг новостей (TradingView, Finam, SmartLab) и LLM-агент |
| `moex_agents` | Screener, judge (двух-проходный LLM), technical signal agent |
| `moex_risk` | Risk manager: лимиты, комиссии, валидация решений |
| `moex_execution` | ExecutionAgent + Broker (paper / ArenaGo) |
| `moex_core` | Конфиг (`pydantic`), pydantic-модели, константы тикеров |

---

## 2. Основной торговый цикл

Запускается по `schedule.rebalance_day_pattern: [2, 1]` (через 2 дня, потом
через 1, по кругу). Биржа ArenaGo доступна и в выходные.

### Шаги (один прогон ≈ 2–10 минут)

```
1. ЗАЩИТА СВЕЖИХ ПОЗИЦИЙ
   Берём snapshot брокера. Для каждой позиции проверяем:
     (a) обычная свежесть (entry_time моложе rebalance_skip_fresh_positions_minutes)
     (b) watcher-replace иммунитет (24ч для позиций от mini-replace)
   Защищённые тикеры исключаются из universe и не закрываются.

2. FLATTEN
   Все НЕ защищённые позиции закрываются: до 8 раундов × до 25 leg-заявок
   по тикеру. Каждая заявка через MARGIN-RETRY (уменьшение размера вдвое
   при отказе по обеспечению) и через TAIL-FLUSH на финале.

3. SCREENING + BOOSTING + TECHNICAL
   Screener возвращает ~20 кандидатов из ALLOWED_TICKERS.
   Boosting — proba_up для каждого.
   Technical analyzer — RSI/MACD/volume/composite_score на 1h-свечах.
   Storage отдаёт дневные свечи → считаем price_dynamics.

4. LLM PASS-1 (per-ticker)
   По каждому из 20 тикеров отдельный вызов LLM с полным контекстом
   (новости, бустинг, теханализ, price_dynamics, IMOEX-контекст).
   На выходе: action ∈ {long, short, skip}, confidence 0..10.

5. LLM PASS-2 (portfolio review)
   ОДИН вызов LLM, в нём — компактные сводки всех 20 Pass-1 решений
   плюс agg-метрика amplitude_score (активность цены). LLM пере-ранжирует:
   * Top-N получают confidence ≥ 6.
   * Аутсайдеры — ≤ 4.
   * Среднее звено — 5.
   * Direction (long ↔ short) НЕ переворачивается, кроме экстраординарных
     случаев (это запрещено в промпте).

6. HYBRID SCORE
   Для каждого actionable-решения считаем:
     ml_signed = (proba_up - 0.5) * 2     (для BUY)
               = (0.5 - proba_up) * 2     (для SELL)
     score = 0.6*conf  +  0.4*ml_signed  +  0.2*conf*max(0, ml_signed)
              ▲              ▲                      ▲
          вес LLM    знаковый штраф/бонус     бонус за согласие
                      за бустинг              (LLM ↔ Boosting)

7. SELECTION + ALLOCATION
   Сортируем по score. Берём TOP-3 (с лимитом 2 шортов). Если LLM мало BUY —
   опционально promote'им слабейший SELL в BUY (флаг в конфиге).
   Если ВСЕ skip — fallback: корзина из 3 тикеров по amplitude_score.

   Доля каждой ноги ∝ её score. Кэш у брокера запрашивается ПЕРЕД каждой
   ногой, чтобы учесть округление по лотам после предыдущих fills.

8. ОТКРЫТИЕ ПОЗИЦИЙ
   Через MARGIN-RETRY. Перед открытием — reconcile: если у брокера есть
   хвост в противоположную сторону, его сначала закрывают.

9. SAVE SNAPSHOT, sleep до следующего цикла.
```

---

## 3. Risk watcher (TP + SL)

Каждые `profit_watcher_interval_seconds: 120` (2 минуты), под общим
`_cycle_lock`:

```
для каждой открытой позиции:
    px      = текущая цена с MOEX
    pnl_pct = (px / entry - 1) * 100      (для лонга)
            = (entry / px - 1) * 100      (для шорта)

    если pnl_pct ≥ +1.42% и hold ≥ 1 мин → закрыть (TP)
    иначе если pnl_pct ≤ -1.1% и hold ≥ 1 мин → закрыть (SL)
```

**После любого закрытия:** запускается mini-replace — screener + boosting +
LLM-two-pass → открывается ОДИН новый актив на освободившийся кэш. Закрытый
тикер исключён из кандидатов. Новый тикер получает **24-часовой иммунитет**
от закрытия основным rebalance (но time checker и risk watcher продолжают
работать по своим правилам).

Если ни один сигнал watcher'а не сработал — короткий info-лог
`RISK WATCHER iter#N pos=K trigger=none nearest_TP=... nearest_SL=...`
чтобы было «дыхание» в продакшен-логах.

---

## 4. Time checker (возрастная фиксация прибыли)

Каждый час (`time_checker_interval_seconds: 3600`):

```
для каждой открытой позиции:
    age = self._position_entry_times[ticker]
    если age ≥ 5.5 часа (time_checker_max_hold_minutes: 330)
       И pnl_pct > 0
                              → закрыть позицию + mini-replace
    иначе → не трогаем (ждём TP/SL или следующий main rebalance)
```

**Важно:** time checker **не учитывает** 24-часовой watcher-replace иммунитет.
У него своя работа — фиксировать «лежачие» позиции в плюс, даже если они
открыты watcher'ом. После закрытия — тот же mini-replace, что у risk watcher'а.

Смысл: позиция пожила 5+ часов в плюсе → пусть зафиксирует прибыль, даже если
не дотянула до 1.42% TP. Освободившийся слот сразу пере-заполняется.

---

## 5. Защитные механизмы

### 5.1. `asyncio.Lock` (общий)
`_cycle_lock` гарантирует, что в любой момент времени **только один** из трёх
циклов работает с брокером. Watcher'ы проверяют `_cycle_lock.locked()` перед
входом и пропускают свою итерацию, если основной цикл уже занят. Гонок нет.

### 5.2. Защита свежих позиций от main cycle
Два слоя:

| Слой | Кто получает | Длительность | Кто игнорирует |
|------|--------------|--------------|----------------|
| Стандартная свежесть | Любая только что открытая позиция | 3 часа (`rebalance_skip_fresh_positions_minutes: 180`) | Risk watcher, time checker |
| Watcher-replace иммунитет | Позиции от mini-replace (после TP/SL/time-close) | 24 часа (`watcher_replace_immunity_minutes: 1440`) | Risk watcher, time checker |

Главный rebalance уважает оба слоя. Watcher'ы — нет.

### 5.3. Реестры состояния
| Реестр | Что хранит | Когда обновляется |
|--------|------------|-------------------|
| `_position_entry_times` | datetime открытия | При успешном `execute_buy/short` |
| `_position_entry_prices` | реальная fill-цена | При успешном `execute_buy/short` |
| `_watcher_replace_until` | дедлайн иммунитета | После mini-replace open |

Все три чистятся при подтверждённом закрытии (`_drop_entry_time`) и при
исчезновении тикера из broker snapshot. Реестры **переживают** `_refresh_local_positions_from_broker`, который мог бы их затереть — намеренно.

### 5.4. Final liquidation deadline
`schedule.final_liquidation_at: "2026-06-10T14:00:00+03:00"`. При наступлении:
- Бот перестаёт открывать новые позиции.
- Запускается жёсткий flatten до 6 внешних попыток × 100 раундов × 50 leg-заявок
  с MARGIN-RETRY на каждой → всё в ноль.
- Бот вызывает `request_shutdown()` и завершает работу.

Пауза между циклами и в нерабочее окно **clamp'ится** к дедлайну, чтобы бот
гарантированно проснулся к моменту ликвидации.

---

## 6. Исполнение ордеров — особенности

### 6.1. MARGIN-RETRY
Любая исходящая заявка идёт через `_place_with_size_reduction_retry`:
- FILLED → возвращаем результат.
- REJECTED с маржинальным сообщением (margin / обеспечение / insufficient /
  cash / лимит) → уменьшаем размер вдвое по числу лотов и повторяем.
- REJECTED по другой причине → возвращаем без retry.
- Дошли до 1 лота и всё равно reject → отдаём последний REJECTED + WARNING.

Сходимость: log2(N_лотов) попыток, не более ~14.

### 6.2. Lot-clipping при закрытии
ArenaGo принимает `quantity` в **лотах** (для GAZP lot=10 одна штука = 1 лот).

При закрытии позиции:
- Если позиция ≥ 1 лота → шлём целые лоты вниз, хвост — следующей ногой.
- Если осталось `tail < lot_size` → запускаем **tail-flush**.

### 6.3. Tail-flush (полное закрытие любого размера)
Главный фикс «не до конца продавали актив». Метод `ArenagoBroker._close_sublot_tail`
пробует ДВЕ стратегии последовательно:

```
1. quantity=1 в lots-mode   ← брокер «продай 1 лот», лояльная песочница
                              отдаёт то, что есть в наличии (tail штук)
2. quantity=tail в shares-mode  ← старый override, на случай если кабинет
                                  понимает quantity как штуки
```

Возвращаем **первый FILLED**. Если обе упали — ERROR с диагностикой и
рекомендацией проверить env-флаги `ARENAGO_*_IN_LOTS`.

Дополнительно в `close_position` (agent.py) после leg-loop'а есть **финальная
проверка**: если у брокера всё ещё `qty != 0` — вызываем `_close_sublot_tail`
напрямую и логируем `CLOSE COMPLETE after tail-flush` или `CLOSE INCOMPLETE`.

### 6.4. Pre-check кэша при открытии
Если денег «почти хватает» (округление по лотам + комиссия дали небольшое
превышение), `shares` автоматически уменьшается так, чтобы влезть в cash:
```
Trim YDEX shares to fit broker cash: 965 → 964 (was need ~314031, have 313980.9)
```
Так лечится классический кейс «третья нога не открылась».

---

## 7. Стратегия LLM — почему 2 passes

### Pass-1: per-ticker
По каждому из 20 тикеров отдельный вызов LLM с полным контекстом:
- ticker, current_price, boosting_proba_up, cash_rub, открытые позиции
- IMOEX-контекст (недельная дельта)
- Полный technical_context (RSI/MACD/volume/composite_score + price_dynamics)
- Список новостей за 14 дней (TradingView + Finam + SmartLab)

LLM возвращает `action` + `confidence` + `summary` + `reasons` + `risk_flags`.

### Pass-2: portfolio review (с amplitude_score)
ОДИН вызов LLM, в payload — компактные сводки всех 20 Pass-1 решений плюс
**`amplitude_score`** для каждого тикера. LLM пере-ранжирует confidence
исходя из ОТНОСИТЕЛЬНОЙ силы сигналов:

```
amplitude_score = 0.4 * (range_pct_5d / 6%)
                + 0.3 * (avg_daily_range_pct / 3%)
                + 0.3 * trendiness
                          ▲
                |signed_return_5d| / range_pct_5d
                (1 = чистый тренд, 0 = пила)
```

| Диапазон | Интерпретация | Влияние на confidence |
|----------|---------------|----------------------|
| 0.00–0.20 | Боковик / спящий актив | −2 |
| 0.20–0.40 | Слабое движение | при равных проигрывает |
| 0.40–0.60 | Норм | нейтрально |
| 0.60–0.80 | Активный, есть тренд | +1 |
| 0.80–1.00 | Очень активный | +1..+2 |

Идея — на горизонте 1–2 дня лучше выбирать тикеры с **реальной амплитудой**:
сильный ML-сигнал на боковике редко успевает «дойти» за сутки.

### Что Pass-2 может и НЕ может
**Может**: сдвигать confidence, переводить пограничные cases skip ↔ direction.
**Нельзя**: переворачивать long ↔ short (запрещено промптом), снижать
confidence сильного ML (proba_up ≥ 0.65 или ≤ 0.35) ниже 5.

### Fallback (если Pass-2 упал)
Partial recovery JSON-парсер (`_recover_partial_reviewed_array`) извлекает
все целые `{...}` элементы из обрезанного ответа. Если salvage = 0 →
используем Pass-1 результаты как есть.

---

## 8. Жизненный цикл бота

```
START
  │
  ├─ load_dotenv()  (config/.env)
  ├─ get_settings(config/settings.yaml)
  ├─ setup_logging(json_logs=True)
  ├─ TradingBot.__init__()
  ├─ register signal handlers (SIGINT, SIGTERM)
  │
  ├─ bot.run()
  │   ├─ initialize()  (загрузка снимка портфеля из SQLite)
  │   ├─ start risk_watcher_task    (asyncio.Task)
  │   ├─ start time_checker_task    (asyncio.Task)
  │   │
  │   └─ while running:
  │       ├─ если past final_liquidation → _perform_final_liquidation → break
  │       ├─ если outside market window → sleep до открытия
  │       ├─ под cycle_lock: run_cycle()
  │       │     → flatten → screen → boosting → LLM 2pass → allocate
  │       ├─ sleep до следующего цикла (или до final_liquidation)
  │       └─ при SIGTERM → break
  │
  └─ shutdown()
      ├─ cancel watcher tasks
      ├─ если graceful_shutdown_close_positions=true → flatten всё
      ├─ save final snapshot
      └─ close connections
END
```

---

## 9. Ключевые параметры конфига

`config/settings.yaml`:

| Параметр | Значение | Что значит |
|----------|----------|-----------|
| `broker.type` | `arenago` | Реальная торговля в ArenaGo (или `paper` для симуляции) |
| `broker.portfolio_name` | `YA_week` | Имя бота в ArenaGo |
| `trading.total_capital` | 1000000 ₽ | Стартовый капитал |
| `trading.commission_rate` | 0.0005 | 0.05% за сторону |
| `schedule.rebalance_day_pattern` | `[2, 1]` | Через 2 дня → через 1 → по кругу |
| `schedule.rebalance_top_n` | 3 | Целевое количество одновременных позиций |
| `schedule.rebalance_max_shorts` | 2 | Максимум шортов |
| `schedule.final_liquidation_at` | `2026-06-10T14:00:00+03:00` | Жёсткий дедлайн ликвидации |
| `schedule.profit_watcher_take_profit_pct` | 1.42% | TP-порог |
| `schedule.stop_loss_pct` | 1.1% | SL-порог |
| `schedule.profit_watcher_interval_seconds` | 120 | Опрос watcher'а |
| `schedule.time_checker_max_hold_minutes` | 330 | 5.5ч |
| `schedule.rebalance_skip_fresh_positions_minutes` | 180 | 3ч защита от main rebalance |
| `schedule.watcher_replace_immunity_minutes` | 1440 | 24ч расширенный иммунитет |
| `news.llm_model` | `deepseek/deepseek-v4-pro` | Модель через polza.ai |
| `news.min_confidence` | 3 | LLM-решения с conf<3 → HOLD |
| `boosting.candle_period` | `3h` | Период свечей для модели |

---

## 10. Логи — что искать

В продовом JSON-логе самые информативные маркеры:

```bash
# Полный цикл от старта до конца
grep -E 'REBALANCE_FULL_CYCLE|Cycle complete' log.jsonl

# Решения и ранжирование
grep -E 'REBALANCE score|REBALANCE rank|pass2 summary' log.jsonl

# Watcher и time checker
grep -E 'RISK WATCHER|TIME CHECKER' log.jsonl

# Закрытие позиций и хвосты
grep -E 'CLOSED LEG|CLOSED TAIL|CLOSE COMPLETE|CLOSE INCOMPLETE' log.jsonl

# MARGIN-RETRY и pre-check кэша
grep -E 'MARGIN-RETRY|Trim .* shares to fit broker cash|Insufficient cash' log.jsonl

# Иммунитет и защищённые тикеры
grep -E 'protected position|watcher_replace immunity' log.jsonl

# Final liquidation
grep -E 'FINAL LIQUIDATION|GRACEFUL SHUTDOWN' log.jsonl
```

Сводка по решениям LLM Pass-2 печатается как **одна таблица** на цикл:
```
REBALANCE pass2 summary (sorted by pass2_confidence desc):
 #  ticker    proba_up  tech      p1->p2 action     p1->p2 conf    Δ  delta_reason
 1  SBER         0.703  bullish    long->long       8->8           0  топ-1 по ML
 2  GAZP         0.612  bullish    long->long       6->7          +1  активный, +amp
 ...
```

---

## 11. Краевые случаи и защита от них

| Кейс | Защита |
|------|--------|
| Все LLM-решения = skip | Fallback в корзину из 3 тикеров по amplitude_score |
| Брокер вернул пустой ответ HTTP-flap | Реестры `entry_times/prices/immunity` чистятся только для тех тикеров, которых нет у брокера — но при пустом ответе мы их теряем (TODO P1) |
| Хвост < 1 лота на закрытии | Tail-flush: 1 lot in lots-mode → tail in shares-mode |
| Третья нога не открылась из-за округления | Pre-check + auto-trim shares |
| LLM Pass-2 truncated | Partial recovery JSON-парсер; fallback на Pass-1 |
| Кэш «впритык» на margin | MARGIN-RETRY с уменьшением размера вдвое до 14 попыток |
| Watcher + main cycle одновременно | Общий `_cycle_lock`, watcher просто пропускает итерацию |
| SIGTERM в контейнере | Graceful shutdown: cancel watchers → flatten всё → save snapshot |
| Дедлайн `final_liquidation_at` | 6 внешних × 100 раундов × 50 leg-заявок → `request_shutdown` |
| Позиция переживает рестарт бота | `_get_position_age_minutes()` возвращает None → time checker не трогает, risk watcher трактует как «давно открыта» (math.inf) для антишум-проверок |
| Перевернуть лонг ↔ шорт по тому же тикеру | `_reconcile_opposite_before_weighted_open` сначала закрывает противоположный хвост |

---

## 12. Что НЕ делает бот (намеренно)

- **Не торгует на новостях против сильного ML-сигнала** (proba_up ≥ 0.65
  или ≤ 0.35). Промпт Pass-1 явно запрещает переворот, кроме экстраординарных
  катализаторов (банкротство, делистинг, прямые санкции на эмитента).
- **Не использует stop-loss orders на стороне брокера** — все TP/SL делает
  сам risk watcher на основе локальной цены MOEX (опрос каждые 120с). Это
  компромисс между надёжностью и зависимостью от ArenaGo features.
- **Не торгует против общего настроения IMOEX** более чем на 1 пункт
  confidence — короткий горизонт 1–2 дня не оставляет места «идти против рынка».
- **Не пытается продавать позиции, открытые вне бота**, если их возраст
  неизвестен — после рестарта они становятся «не свежими» автоматически
  и могут попасть под основной rebalance.

---

## 13. Файлы для быстрого старта

| Файл | Что в нём |
|------|-----------|
| `main.py` | Главный orchestrator: `TradingBot`, 3 параллельных цикла |
| `config/settings.yaml` | Все параметры стратегии |
| `config/.env` | Токены (SANDBOX_API_KEY, POLZA_API_KEY) |
| `packages/news/src/moex_news/agent.py` | LLM-промпты Pass-1 и Pass-2 |
| `packages/agents/src/moex_agents/judge.py` | Two-pass merge + ранжирование |
| `packages/signals/src/moex_signals/technical.py` | `amplitude_score` и `price_dynamics` |
| `packages/execution/src/moex_execution/broker.py` | ArenagoBroker + tail-flush |
| `packages/execution/src/moex_execution/agent.py` | ExecutionAgent + margin-retry |
| `REBALANCE_VAZHNO_PERED_ZAPUSKOM.txt` | Чек-лист для запуска (подробный, технический) |
| `BOKOVIK.md` | История ключевых улучшений (amplitude, time checker, graceful shutdown) |

---

## 14. В двух словах

1. **Куда смотрим:** LLM Pass-1 + Pass-2 с amplitude_score, hybrid score
   с штрафом за разногласия LLM↔Boosting, ранг → TOP-3 с лимитом 2 шортов.

2. **Что бежит параллельно:** main rebalance (1–2 дня), risk watcher (2 мин,
   TP/SL), time checker (1 час, возраст+прибыль). Все три под общим Lock.

3. **Как обрабатываем закрытия:** leg-loop по факту брокера + финальный
   tail-flush с двумя стратегиями (lots / shares) — хвосты любого размера
   гарантированно закрываются.

4. **После любого закрытия TP/SL/time** — сразу запускается полноценный
   мини-replace (screener → LLM 2 passes → 1 новый актив) с 24-часовым
   иммунитетом от основного rebalance.

5. **Конец работы:** жёсткий дедлайн `final_liquidation_at` → flatten в ноль
   → shutdown. SIGTERM из docker — graceful close всех позиций.
