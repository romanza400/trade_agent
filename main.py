"""
MOEX Trading Bot - Main Entry Point

Orchestrates the daily trading cycle:
1. Screen universe of tickers
2. Generate technical signals (boosting model)
3. Make trading decisions via Judge Agent (LLM-based)
4. Validate with Risk Manager
5. Execute trades
6. Monitor positions

BORROWED: Integrated with ML boosting model and LLM news agent from team-40-romalev.
"""

import asyncio
import json
import logging
import os
import signal
import sys
from datetime import datetime, time, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

TZ = ZoneInfo(os.environ.get("TZ", "UTC"))
LOG_SEPARATOR = "=" * 60
# Configure logging first
def setup_logging(json_logs: bool = True, log_level: str = "INFO") -> None:
    """Configure structured logging."""
    
    class JsonFormatter(logging.Formatter):
        def format(self, record):
            log_obj = {
                "timestamp": datetime.now(tz=TZ).isoformat(),
                "level": record.levelname,
                "logger": record.name,
                "message": record.getMessage(),
            }
            if record.exc_info:
                log_obj["exception"] = self.formatException(record.exc_info)
            return json.dumps(log_obj, ensure_ascii=False)
    
    handler = logging.StreamHandler(sys.stdout)
    
    if json_logs:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        )
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        handlers=[handler],
    )
    # Silence httpx INFO logs
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # Also silence the lower-level 'httpcore' logger
    logging.getLogger("httpcore").setLevel(logging.WARNING)


# Import packages after logging setup
from moex_core import (
    ALLOWED_TICKERS,
    BoostingSignal,
    DecisionAction,
    PortfolioState,
    Position,
    Settings,
    Trade,
    TradeDecision,
    TradeStatus,
    UniverseCandidate,
    get_settings,
)
from moex_data import DatabaseManager, MoexISSClient, OHLCVStorage
from moex_signals import (
    TechnicalAnalyzer,
    compute_amplitude_score,
    compute_price_dynamics,
)
from moex_agents import JudgeAgent, TechnicalSignalAgent, UniverseScreener
from moex_risk import RiskManager
from moex_execution import ExecutionAgent, PositionMonitor

logger = logging.getLogger(__name__)


def _complete_boosting_for_llm(
    candidates: list[UniverseCandidate],
    raw_boosting: dict[str, BoostingSignal],
    prices_float: dict[str, float],
) -> dict[str, BoostingSignal]:
    """
    Добавляет нейтральный бустинг для тикеров без предсказания модели,
    чтобы судья вызывал LLM по полному списку кандидатов (без пропусков).
    """
    out: dict[str, BoostingSignal] = dict(raw_boosting)
    for c in candidates:
        if c.ticker in out:
            continue
        px = prices_float.get(c.ticker)
        if px is None or px <= 0:
            logger.warning(
                "Neutral boosting fallback for %s: no price, close_price=1.0",
                c.ticker,
            )
            px = 1.0
        out[c.ticker] = BoostingSignal(
            ticker=c.ticker,
            timestamp=datetime.now(tz=TZ),
            proba_up=0.5,
            pred_up=False,
            signal_strength=0.0,
            close_price=float(px),
        )
    return out


class TradingBot:
    """
    Main trading bot orchestrator.
    
    Coordinates all agents and manages the trading cycle.
    """
    
    def __init__(self, config_path: Optional[Path] = None):
        self.settings = get_settings(config_path)
        
        # Initialize components
        self.moex_client = MoexISSClient(self.settings)
        self.db = DatabaseManager(self.settings)
        self.storage = OHLCVStorage(self.settings)
        self.analyzer = TechnicalAnalyzer(self.settings)
        self.risk_manager = RiskManager(self.settings)
        
        # Initialize agents
        self.screener = UniverseScreener(
            self.moex_client, self.storage, self.analyzer, self.settings
        )
        self.signal_agent = TechnicalSignalAgent(
            self.moex_client, self.storage, self.analyzer, self.settings
        )
        self.judge = JudgeAgent(self.settings)
        self.executor = ExecutionAgent(
            self.moex_client,
            self.db,
            self.risk_manager,
            self.settings,
            broker_type=self.settings.broker.type,
        )
        self.monitor = PositionMonitor(
            self.moex_client, self.db, self.risk_manager, self.settings
        )
        
        # State
        self.portfolio: Optional[PortfolioState] = None
        self._running = False
        self._shutdown_event = asyncio.Event()
        self._rebalance_cycle_index = 0
        # Координация основного rebalance и risk-watcher'a: они НИКОГДА
        # не выполняются параллельно. Кто первый вошёл — тот один владеет
        # брокером и портфелем до выхода из критической секции.
        self._cycle_lock = asyncio.Lock()
        # Фоновая задача risk-watcher'а (TP+SL в одном loop) — создаётся
        # в run(), отменяется в shutdown(). Имя поля и метода оставлено как
        # _profit_watcher_* для минимизации диффа; семантика — общий risk watcher.
        self._profit_watcher_task: Optional[asyncio.Task] = None
        # Фоновая задача time-checker'а (возрастная фиксация прибыли).
        self._time_checker_task: Optional[asyncio.Task] = None
        # Счётчик итераций watcher'а — нужен только для лога формата
        # "RISK WATCHER iter#N", чтобы было видно «дыхание» в продакшен-логах.
        self._risk_watcher_iter: int = 0
        # Устойчивый реестр времени открытия позиций. КРИТИЧНО: метод
        # _refresh_local_positions_from_broker сбрасывает Position.entry_time
        # в now каждый раз, когда вызывается (после open, после close, перед
        # flatten). Поэтому Position.entry_time НЕ является надёжным
        # источником истины о реальном моменте открытия. Этот dict —
        # единственное правильное место для учёта возраста позиции,
        # используется и risk watcher'ом (min_hold_minutes), и защитой
        # свежих позиций в основном rebalance (rebalance_skip_fresh_positions_minutes).
        # Обновляется ТОЛЬКО при реальном открытии (_open_weighted_position)
        # и реальном закрытии (через _drop_entry_time). При рестарте бота
        # реестр пуст — все позиции трактуются как «не свежие» (защита не
        # активна), что безопасно: rebalance сможет реорганизовать портфель.
        self._position_entry_times: dict[str, datetime] = {}
        # Аналогичный устойчивый реестр РЕАЛЬНОЙ цены входа (fill price из
        # ответа брокера). Нужен потому, что брокерский снимок позиций
        # возвращает только qty без цены входа, а _refresh_local_positions_
        # from_broker раньше затирал entry_price текущим LAST с биржи. Это
        # приводило к тому, что risk watcher считал PnL не от реальной
        # фил-цены, а от LAST в момент refresh'а (и в логах висел pnl≈0.00%
        # сразу после открытия, хотя UI показывал реальный +/- спред).
        # Реестр заполняется в _open_weighted_position сразу после успешной
        # сделки (trade.price) и чистится в _drop_entry_time при закрытии.
        # При рестарте бота реестр пуст — для уцелевших на брокере позиций
        # entry_price деградирует на текущий LAST (как было раньше), но
        # хотя бы перестаёт «дрейфовать» от refresh к refresh.
        self._position_entry_prices: dict[str, Decimal] = {}
        # Реестр позиций, открытых через mini-replace (risk watcher или
        # time checker после своих закрытий). Ключ — тикер, значение —
        # datetime, до которого ОСНОВНОЙ rebalance не имеет права
        # закрывать эту позицию (расширенный иммунитет, по умолчанию 24 ч).
        # Time checker и risk watcher этот реестр игнорируют — у них своя
        # работа (возрастная фиксация / TP+SL). Чистится в _drop_entry_time
        # при подтверждённом закрытии и в _refresh_local_positions_from_broker
        # для тикеров, которых больше нет у брокера.
        self._watcher_replace_until: dict[str, datetime] = {}
        # Реестр SL-иммунитета для позиций, открытых через mini-replace.
        # Ключ — тикер, значение — datetime, до которого Stop Loss НЕ
        # срабатывает для этой позиции (Take Profit работает в любой момент).
        # Длительность: watcher_replace_sl_immunity_minutes (по умолчанию 5 ч).
        # Чистится в _drop_entry_time и _refresh_local_positions_from_broker.
        self._watcher_sl_immune_until: dict[str, datetime] = {}

    async def initialize(self) -> None:
        """Initialize the bot and load state."""
        logger.info("Initializing trading bot...")
        self.portfolio = self.db.get_latest_portfolio_snapshot()
        
        if self.portfolio is None:
            logger.info("Creating new portfolio state")
            self.portfolio = PortfolioState(
                timestamp= datetime.now(tz=TZ),
                cash=self.settings.trading.total_capital,
                peak_equity=self.settings.trading.total_capital,
                positions=[],
            )
            self.db.save_portfolio_snapshot(self.portfolio)
        else:
            logger.info(
                f"Loaded portfolio: cash={self.portfolio.cash}, "
                f"positions={len(self.portfolio.positions)}, "
                f"equity={self.portfolio.total_equity}"
            )
        
        logger.info("Trading bot initialized")
    
    async def run_cycle(self) -> None:
        """
        Один полный цикл: закрыть все позиции у брокера → скрининг → бустинг → LLM →
        взвешенный набор до rebalance_top_n (см. _run_trading_cycle).
        """
        cycle_start = datetime.now(tz=TZ)
        logger.info(LOG_SEPARATOR)
        logger.info("Starting trading cycle at '%s'", cycle_start)
        logger.info(LOG_SEPARATOR)
        # is_open = await self.executor.is_market_open()
        is_open = True  # TODO temporary for testing
        if not is_open:
            logger.info("Market is closed, skipping cycle")
            return

        await self._run_trading_cycle()

        if self.portfolio.total_equity > self.portfolio.peak_equity:
            self.portfolio.peak_equity = self.portfolio.total_equity

        self.portfolio.timestamp = datetime.now(tz=TZ)
        self.db.save_portfolio_snapshot(self.portfolio)

        cycle_duration = (datetime.now(tz=TZ) - cycle_start).total_seconds()
        logger.info(
            f"Cycle complete in {cycle_duration:.1f}s | "
            f"Equity: {self.portfolio.total_equity} | "
            f"Cash: {self.portfolio.cash} | "
            f"Positions: {len(self.portfolio.positions)} | "
            f"Drawdown: {self.portfolio.drawdown_pct:.2f}%"
        )

    def _hybrid_score(
        self,
        *,
        action: DecisionAction,
        conf: float,
        proba_up: float,
    ) -> tuple[float, float]:
        """
        Гибридный score LLM × Boosting со штрафом за противоречие и бонусом за согласие.

        Формула:
            ml_signed = (proba_up - 0.5) * 2      # для BUY, ∈ [-1, +1]
                      = (0.5 - proba_up) * 2      # для SELL
            score_raw = w_llm * conf
                      + w_boost * ml_signed                  # ЗНАКОВЫЙ вклад — штраф при противоречии
                      + w_agree * conf * max(0, ml_signed)   # БОНУС только при согласии
            score     = max(0, score_raw)                    # clamp ≥ 0 (для аллокации по долям)

        Returns:
            (score, ml_signed). ml_signed возвращается отдельно для логирования
            метки AGREE/DISAGREE и для дебага.
        """
        sched = self.settings.schedule
        w_llm = float(getattr(sched, "score_llm_weight", 0.6))
        w_boost = float(getattr(sched, "score_boost_weight", 0.4))
        w_agree = float(getattr(sched, "score_agreement_bonus", 0.2))

        if action == DecisionAction.BUY:
            ml_signed = (proba_up - 0.5) * 2.0
        else:  # SELL
            ml_signed = (0.5 - proba_up) * 2.0
        ml_signed = max(-1.0, min(1.0, ml_signed))

        conf_c = max(0.0, min(1.0, conf))
        score_raw = (
            w_llm * conf_c
            + w_boost * ml_signed
            + w_agree * conf_c * max(0.0, ml_signed)
        )
        return max(0.0, score_raw), ml_signed

    @staticmethod
    def _agreement_label(ml_signed: float) -> str:
        """Человеко-читаемая метка согласия бустинга с направлением LLM (для логов REBALANCE rank)."""
        if ml_signed >= 0.50:
            return "STRONG_AGREE"
        if ml_signed >= 0.10:
            return "AGREE"
        if ml_signed >= -0.10:
            return "NEUTRAL"
        if ml_signed >= -0.50:
            return "DISAGREE"
        return "STRONG_DISAGREE"

    def _rebalance_ranked_item_as_buy(
        self,
        item: tuple[float, str, float, float, TradeDecision],
        *,
        old_short_score: float,
    ) -> tuple[float, str, float, float, TradeDecision]:
        """Build ranked tuple as BUY with hybrid score recomputed for long side."""
        _score_sell, _action, conf, proba_up, decision = item
        new_score, _ml_signed = self._hybrid_score(
            action=DecisionAction.BUY, conf=conf, proba_up=proba_up
        )
        new_decision = decision.model_copy(
            update={
                "action": DecisionAction.BUY,
                "reason": (
                    f"{decision.reason} [rebalance: weakest SELL → BUY (no LLM long); "
                    f"short_score={old_short_score:.4f}]"
                ),
            }
        )
        return (new_score, DecisionAction.BUY.value, conf, proba_up, new_decision)

    def _rebalance_promote_weakest_shorts_to_buys(
        self,
        buy_ranked: list[tuple[float, str, float, float, TradeDecision]],
        sell_ranked: list[tuple[float, str, float, float, TradeDecision]],
        target_positions: int,
        max_shorts: int,
    ) -> tuple[
        list[tuple[float, str, float, float, TradeDecision]],
        list[tuple[float, str, float, float, TradeDecision]],
    ]:
        """
        If LLM gave too few BUYs to respect max_shorts (need at least one long when shorts<=2),
        optionally promote weakest SELL rows to BUY (only when rebalance_allow_promoted_long).
        """
        if not bool(self.settings.schedule.rebalance_allow_promoted_long):
            if not buy_ranked and sell_ranked:
                logger.info(
                    "Rebalance: rebalance_allow_promoted_long=false — "
                    "no synthetic SELL→BUY; longs только при явном LLM BUY"
                )
            return list(buy_ranked), list(sell_ranked)

        min_longs_needed = max(0, target_positions - max_shorts)
        need = max(0, min_longs_needed - len(buy_ranked))
        if need == 0 or not sell_ranked:
            return list(buy_ranked), list(sell_ranked)

        sell_pool = list(sell_ranked)
        promoted: list[tuple[float, str, float, float, TradeDecision]] = []
        weak_order = sorted(sell_pool, key=lambda x: (x[0], -x[3]))
        for item in weak_order:
            if len(promoted) >= need:
                break
            ticker = item[4].ticker
            if any(p[4].ticker == ticker for p in promoted):
                continue
            old_s = item[0]
            promoted.append(
                self._rebalance_ranked_item_as_buy(item, old_short_score=old_s)
            )
            sell_pool = [s for s in sell_pool if s[4].ticker != ticker]

        if len(promoted) < need:
            logger.warning(
                "Rebalance: need %s promoted long slot(s), got %s (not enough SELL candidates)",
                need,
                len(promoted),
            )
        for p in promoted:
            logger.info(
                "Rebalance promoted SELL→BUY %s (weakest short by score): new_score=%.4f proba_up=%.4f",
                p[4].ticker,
                p[0],
                p[3],
            )

        return list(buy_ranked) + promoted, sell_pool

    async def _fallback_all_in_long(self, *, reason: str) -> None:
        """
        Fallback-сценарий: когда LLM не дала ни одного actionable решения по
        всему universe (все skip → HOLD), бот всё равно остаётся «в рынке».

        Вместо концентрации в одном тикере (старое поведение — весь капитал
        в YDEX) распределяем allocatable cash РАВНЫМИ долями между TOP-N
        тикерами по ``amplitude_score`` (агрегированная метрика активности —
        см. ``compute_amplitude_score``). N = ``rebalance_top_n``, но не больше 3.

        Принцип отбора (без LLM, по чистым числам):
          1) Берём всех кандидатов от screener'а.
          2) Считаем для каждого ``amplitude_score`` из дневных свечей.
          3) Сортируем по убыванию, берём первые N.
          4) Открываем равными долями (cash / N).

        Если ни у одного тикера нет данных для amplitude_score (свежий тикер,
        пустой кэш) — последний резерв: одна позиция в ``YDEX`` на весь cash.

        Учитывается дедлайн final_liquidation_at и наличие кэша.
        """
        target_n = max(1, min(3, int(self.settings.schedule.rebalance_top_n)))
        logger.warning(
            "FALLBACK activated (%s): no actionable LLM signals — "
            "распределяем cash между TOP-%d по amplitude_score",
            reason, target_n,
        )

        if self._is_past_final_liquidation():
            logger.warning(
                "Final liquidation deadline reached — skipping FALLBACK"
            )
            return

        fallback_cash = await self._get_rebalance_allocatable_cash()
        if fallback_cash <= 0:
            logger.warning(
                "FALLBACK skipped: no allocatable cash (%s)", fallback_cash
            )
            return

        # Считаем amplitude_score по всем кандидатам, сортируем и берём TOP-N.
        candidates = await self.screener.screen()
        scored: list[tuple[float, str]] = []
        for c in candidates:
            candle_df = self.storage.load_candles(c.ticker)
            if candle_df.empty:
                continue
            pd_data = compute_price_dynamics(candle_df)
            amp = compute_amplitude_score(pd_data)
            if amp is None:
                continue
            scored.append((amp, c.ticker))

        if scored:
            scored.sort(reverse=True)
            basket = [t for _, t in scored[:target_n]]
            basket_scores = {t: amp for amp, t in scored[:target_n]}
            logger.info(
                "FALLBACK basket by amplitude_score: %s",
                {t: round(basket_scores[t], 3) for t in basket},
            )
        else:
            # Нет данных для amplitude_score нигде — последний резерв: YDEX.
            basket = ["YDEX"]
            basket_scores = {}
            logger.warning(
                "FALLBACK: no amplitude_score data — последний резерв YDEX"
            )

        per_leg_target = (
            (fallback_cash / Decimal(len(basket))).quantize(Decimal("0.01"))
        )
        logger.info(
            "FALLBACK distributed: cash=%s split into %d ног по ~%s",
            fallback_cash, len(basket), per_leg_target,
        )

        for ticker in basket:
            if self._is_past_final_liquidation():
                logger.warning(
                    "FALLBACK: дедлайн внутри распределения — оставшиеся ноги пропущены"
                )
                break
            alloc_now = await self._get_rebalance_allocatable_cash()
            if alloc_now <= 0:
                logger.warning(
                    "FALLBACK: allocatable cash исчерпан, оставшиеся ноги пропущены"
                )
                break
            leg_target = min(per_leg_target, alloc_now)
            amp_note = (
                f" amp_score={basket_scores[ticker]:.3f}"
                if ticker in basket_scores else ""
            )
            decision = TradeDecision(
                ticker=ticker,
                timestamp=datetime.now(tz=TZ),
                action=DecisionAction.BUY,
                confidence=0.5,
                reason=(
                    f"FALLBACK distributed long ({reason}):{amp_note}; "
                    f"basket={basket}, leg={leg_target}"
                ),
            )
            logger.info(
                "FALLBACK leg: %s target_rub=%s%s",
                ticker, leg_target, amp_note,
            )
            await self._open_weighted_position(decision, leg_target)

        self.portfolio.timestamp = datetime.now(tz=TZ)
        self.db.save_portfolio_snapshot(self.portfolio)

    async def _run_trading_cycle(self) -> None:
        """
        Единый цикл:
        0) Защита свежих позиций: тикеры моложе rebalance_skip_fresh_positions_minutes
           НЕ закрываются и НЕ участвуют в новом наборе.
        1) Flatten позиций у брокера (кроме защищённых).
        2) Ранжирование BUY/SELL после LLM (защищённые исключены из universe).
        3) Взвешенный вход в effective_top_n ног с лимитом шортов.
        """
        logger.info("Trading cycle: flatten → screen → LLM → weighted allocate")
        rebalance_cycle_id = datetime.now(tz=TZ).isoformat()
        logger.info(
            "REBALANCE_FULL_CYCLE cycle_id=%s — полный прогон: flatten→скринер→бустинг→"
            "LLM по каждому кандидату→ранг; synthetic_long=%s",
            rebalance_cycle_id,
            bool(self.settings.schedule.rebalance_allow_promoted_long),
        )

        # ---- Защита свежих позиций ----------------------------------------
        # Тикер защищён ОДНИМ ИЗ двух механизмов:
        #   1) Стандартная свежесть: open ≤ rebalance_skip_fresh_positions_minutes
        #      минут назад (по реестру _position_entry_times).
        #   2) Watcher-replace иммунитет: позиция открыта через mini-replace
        #      (risk watcher или time checker) и до сих пор в окне
        #      watcher_replace_immunity_minutes (по реестру _watcher_replace_until).
        # Если обе защиты выключены (=0) и реестры пусты — старое поведение.
        # Time checker и risk watcher эти защиты игнорируют — у них своя работа.
        protected_tickers: set[str] = set()
        protected_long_count = 0
        protected_short_count = 0
        skip_threshold_min = int(
            getattr(self.settings.schedule, "rebalance_skip_fresh_positions_minutes", 0)
        )
        immunity_minutes = int(
            getattr(self.settings.schedule, "watcher_replace_immunity_minutes", 0)
        )
        if skip_threshold_min > 0 or immunity_minutes > 0:
            broker_snapshot = await self.executor.sync_positions_with_broker()
            now_protect = datetime.now(tz=TZ)
            for ticker, qty in broker_snapshot.items():
                shares = int(qty)
                if shares == 0:
                    continue
                protect_reason: Optional[str] = None
                # (1) обычная свежесть
                if skip_threshold_min > 0:
                    age_min = self._get_position_age_minutes(ticker)
                    if age_min is not None and age_min < skip_threshold_min:
                        entry_iso = (
                            self._position_entry_times[ticker].isoformat()
                            if ticker in self._position_entry_times else "n/a"
                        )
                        protect_reason = (
                            f"fresh (held={age_min:.1f}min < {skip_threshold_min}min, "
                            f"entry_time={entry_iso})"
                        )
                # (2) watcher-replace иммунитет (даже если возраст уже больше
                # обычного порога — главное, что watcher открыл недавно).
                if protect_reason is None and immunity_minutes > 0:
                    immunity_until = self._watcher_replace_until.get(ticker)
                    if immunity_until is not None and now_protect < immunity_until:
                        mins_left = (
                            (immunity_until - now_protect).total_seconds() / 60.0
                        )
                        protect_reason = (
                            f"watcher-replace immunity (until={immunity_until.isoformat()}, "
                            f"~{mins_left:.1f}min left)"
                        )
                if protect_reason is None:
                    continue
                protected_tickers.add(ticker)
                if shares > 0:
                    protected_long_count += 1
                else:
                    protected_short_count += 1
                logger.info(
                    "REBALANCE skip protected position: %s shares=%s — %s",
                    ticker, shares, protect_reason,
                )
            if protected_tickers:
                logger.info(
                    "REBALANCE protected tickers: %s (long=%s short=%s)",
                    sorted(protected_tickers),
                    protected_long_count,
                    protected_short_count,
                )
        # ---- /Защита свежих позиций ---------------------------------------

        flat_ok = await self._flatten_broker_positions_at_cycle_start(
            skip_tickers=protected_tickers
        )
        if not flat_ok:
            logger.warning(
                "Flatten не довёл брокер до ноля — цикл продолжаем; хвосты учитыются в слотах и reconcile"
            )
        # Если пока flat'или достигли дедлайна полной ликвидации — НЕ открываем новые позиции.
        if self._is_past_final_liquidation():
            logger.warning(
                "Дедлайн final_liquidation_at достигнут после flatten — "
                "новые позиции не открываем, запускаем финальную ликвидацию"
            )
            await self._perform_final_liquidation()
            return
        # Синхронизация cash с брокером после flatten; расчёт долей — после полного анализа ниже.
        await self._get_rebalance_allocatable_cash()

        # Эффективные лимиты с учётом защищённых: они уже занимают слоты,
        # новые позиции открываются только на оставшиеся.
        cfg_top_n = max(1, int(self.settings.schedule.rebalance_top_n))
        cfg_max_shorts = max(0, int(self.settings.schedule.rebalance_max_shorts))
        effective_top_n = max(0, cfg_top_n - len(protected_tickers))
        effective_max_shorts = max(0, cfg_max_shorts - protected_short_count)
        if protected_tickers:
            logger.info(
                "REBALANCE effective limits: top_n=%s (orig=%s, -%s protected), "
                "max_shorts=%s (orig=%s, -%s protected_short)",
                effective_top_n, cfg_top_n, len(protected_tickers),
                effective_max_shorts, cfg_max_shorts, protected_short_count,
            )
        if effective_top_n == 0:
            logger.info(
                "REBALANCE: все %s слота(ов) заняты защищёнными свежими позициями (%s) — "
                "новые позиции не открываем, цикл завершён",
                cfg_top_n, sorted(protected_tickers),
            )
            self.portfolio.timestamp = datetime.now(tz=TZ)
            self.db.save_portfolio_snapshot(self.portfolio)
            return

        logger.info("Rebalance step 1: Screening universe...")
        candidates = await self.screener.screen()
        if not candidates:
            logger.warning("No candidates passed screening in rebalance cycle")
            return
        logger.info(f"Universe: {len(candidates)} candidates")
        self.db.log_universe_screen(candidates)

        # Защищённые тикеры исключаем из universe ДО boosting/LLM, чтобы не
        # дублировать уже открытые позиции и не тратить токены LLM впустую.
        if protected_tickers:
            before_tickers = {c.ticker for c in candidates}
            removed = sorted(before_tickers & protected_tickers)
            candidates = [c for c in candidates if c.ticker not in protected_tickers]
            logger.info(
                "REBALANCE universe filter: убрали %s защищённых тикеров (%s), "
                "осталось кандидатов %s/%s",
                len(removed), removed, len(candidates), len(before_tickers),
            )
            if not candidates:
                logger.warning(
                    "REBALANCE: после фильтрации защищённых кандидатов не осталось — "
                    "новые позиции не открываем"
                )
                return

        logger.info("Rebalance step 2: Generating boosting signals...")
        boosting_signals = await self.signal_agent.generate_boosting_signals(candidates)
        technical_signals = await self.signal_agent.generate_signals(candidates)

        # Compute price dynamics from cached candles for each candidate
        price_dynamics_map: dict[str, dict] = {}
        for candidate in candidates:
            candle_df = self.storage.load_candles(candidate.ticker)
            if not candle_df.empty:
                price_dynamics_map[candidate.ticker] = compute_price_dynamics(candle_df)
            else:
                price_dynamics_map[candidate.ticker] = {
                    "range_pct_5d": None,
                    "signed_return_5d": None,
                    "avg_daily_range_pct": None,
                    "trendiness": None,
                }
        logger.info(
            "Price dynamics computed for %s tickers", len(price_dynamics_map)
        )

        tickers_all = [c.ticker for c in candidates]
        current_prices = await self.moex_client.get_current_prices(tickers_all)
        prices_float = {k: float(v) for k, v in current_prices.items()}
        boosting_signals = _complete_boosting_for_llm(
            candidates, boosting_signals, prices_float
        )
        boosting_probas_log = {
            ticker: round(float(signal.proba_up), 6)
            for ticker, signal in sorted(boosting_signals.items())
        }
        logger.info(
            f"Boosting probas: {json.dumps(boosting_probas_log, ensure_ascii=False)}"
        )

        imoex_context = await self.moex_client.get_imoex_market_context()
        if imoex_context:
            logger.info(
                f"IMOEX context: {json.dumps(imoex_context, ensure_ascii=False)}"
            )
        decisions = self.judge.batch_decide_with_llm_two_pass(
            candidates=candidates,
            boosting_signals=boosting_signals,
            current_prices=prices_float,
            cash_rub=float(self.portfolio.cash),
            open_positions=len(self.portfolio.positions),
            market_context=imoex_context,
            technical_signals=technical_signals,
            price_dynamics=price_dynamics_map,
        )

        _n_buy = sum(1 for d in decisions if d.action == DecisionAction.BUY)
        _n_sell = sum(1 for d in decisions if d.action == DecisionAction.SELL)
        _n_hold = sum(1 for d in decisions if d.action == DecisionAction.HOLD)
        logger.info(
            "REBALANCE_FULL_CYCLE cycle_id=%s после_LLM BUY=%s SELL=%s HOLD=%s (решения только этого цикла)",
            rebalance_cycle_id,
            _n_buy,
            _n_sell,
            _n_hold,
        )
        ranked_items: list[tuple[float, str, float, float, object]] = []
        for decision in decisions:
            if decision.action not in {DecisionAction.BUY, DecisionAction.SELL}:
                continue
            signal = boosting_signals.get(decision.ticker) if boosting_signals else None
            proba_up = float(getattr(signal, "proba_up", 0.5))
            conf = max(0.0, min(1.0, float(decision.confidence)))
            score, ml_signed = self._hybrid_score(
                action=decision.action, conf=conf, proba_up=proba_up
            )
            logger.info(
                "REBALANCE score %s action=%s conf=%.4f proba_up=%.4f "
                "ml_signed=%+.3f [%s] → score=%.4f",
                decision.ticker,
                decision.action.value,
                conf,
                proba_up,
                ml_signed,
                self._agreement_label(ml_signed),
                score,
            )
            ranked_items.append((score, decision.action.value, conf, proba_up, decision))

        ranked_items.sort(key=lambda item: item[0], reverse=True)
        if not ranked_items:
            await self._fallback_all_in_long(reason="all-skip")
            return

        # Top BUY first (including promoted weakest shorts if no LLM longs), затем SELL до лимита.
        buy_ranked = [item for item in ranked_items if item[1] == DecisionAction.BUY.value]
        sell_ranked = [item for item in ranked_items if item[1] == DecisionAction.SELL.value]
        # Эффективные лимиты учитывают уже защищённые свежие позиции.
        target_positions = max(1, effective_top_n)
        max_shorts = effective_max_shorts

        buy_ranked, sell_ranked = self._rebalance_promote_weakest_shorts_to_buys(
            buy_ranked, sell_ranked, target_positions, max_shorts
        )

        ranked_work: list[tuple[float, str, float, float, object]] = list(buy_ranked) + list(
            sell_ranked
        )
        ranked_work.sort(key=lambda x: x[0], reverse=True)

        legacy_snapshot = {
            k: int(v)
            for k, v in (await self.executor.sync_positions_with_broker()).items()
            if int(v) != 0
        }
        if legacy_snapshot:
            logger.warning(
                "REBALANCE хвосты на брокере перед набором (до %s ног): %s — "
                "если LLM снова в ту же сторону, тикер берём в слот и докупаем/дооткрываем по весу; "
                "если в противоположную — переворот перед входом (reconcile)",
                target_positions,
                legacy_snapshot,
            )

        selected: list[tuple[float, str, float, float, object]] = []
        shorts_selected = 0
        seen_tickers: set[str] = set()
        for item in ranked_work:
            if len(selected) >= target_positions:
                break
            _score, _action_str, _conf, _proba_up, decision = item
            t = decision.ticker
            if t in seen_tickers:
                continue
            if decision.action == DecisionAction.SELL and shorts_selected >= max_shorts:
                continue
            q = int(legacy_snapshot.get(t, 0))
            if q != 0:
                if decision.action == DecisionAction.BUY and q > 0:
                    logger.info(
                        "REBALANCE %s: хвост лонг %s + сигнал BUY — слот берём, докупка по весу",
                        t,
                        q,
                    )
                elif decision.action == DecisionAction.SELL and q < 0:
                    logger.info(
                        "REBALANCE %s: хвост шорт %s + сигнал SHORT — слот берём, дооткрытие по весу",
                        t,
                        abs(q),
                    )

            selected.append(item)
            seen_tickers.add(t)
            if decision.action == DecisionAction.SELL:
                shorts_selected += 1

        if not selected:
            logger.warning("No decisions selected after BUY/SELL selection rules")
            return

        if len(selected) < target_positions:
            logger.warning(
                f"Selected only {len(selected)} assets (target={target_positions}) due to insufficient actionable signals"
            )

        rem_score_sum = sum(item[0] for item in selected)
        if rem_score_sum <= 0:
            logger.warning("Selected decisions have zero score sum, skipping entries")
            return

        allocatable_cash = await self._get_rebalance_allocatable_cash()
        logger.info(
            f"Rebalance selected {len(selected)} assets (target={target_positions}), "
            f"allocatable cash after analysis={allocatable_cash}"
        )
        for rank, (score, action, conf, proba_up, decision) in enumerate(selected, start=1):
            ml_signed = (
                (proba_up - 0.5) * 2.0
                if action == DecisionAction.BUY.value
                else (0.5 - proba_up) * 2.0
            )
            ml_signed = max(-1.0, min(1.0, ml_signed))
            logger.info(
                f"REBALANCE rank #{rank} {decision.ticker}: action={action} "
                f"score={score:.4f} conf={conf:.4f} proba_up={proba_up:.4f} "
                f"ml_signed={ml_signed:+.3f} [{self._agreement_label(ml_signed)}]"
            )

        # Refresh broker cash before each leg so margin/commission matches Arenago after prior fills.
        for leg_idx, (score, action, _conf, _proba_up, decision) in enumerate(selected):
            if self._is_past_final_liquidation():
                logger.warning(
                    "Дедлайн final_liquidation_at достигнут внутри цикла — "
                    "не открываем оставшиеся ноги (с этой #%s)",
                    leg_idx + 1,
                )
                break
            rem_scores = sum(item[0] for item in selected[leg_idx:])
            if rem_scores <= 0:
                break
            alloc_now = await self._get_rebalance_allocatable_cash()
            if alloc_now <= 0:
                logger.warning(
                    f"Rebalance: no allocatable cash before {decision.ticker}, skipping remaining legs"
                )
                break
            fraction = score / rem_scores
            allocation = (alloc_now * Decimal(str(fraction))).quantize(Decimal("0.01"))
            logger.info(
                f"Rebalance leg {leg_idx + 1}/{len(selected)} {decision.ticker}: "
                f"fraction={fraction:.4f} of remaining score, target_rub={allocation} "
                f"(allocatable now={alloc_now})"
            )
            await self._open_weighted_position(decision, allocation)

        self.portfolio.timestamp = datetime.now(tz=TZ)
        self.db.save_portfolio_snapshot(self.portfolio)

    async def _get_rebalance_allocatable_cash(self) -> Decimal:
        """
        Determine allocatable cash after flatten using broker API cash.

        Priority:
        1) Cash returned by broker API (/api/bots for Arenago)
        2) Local portfolio cash fallback
        Then subtract configured safety buffer.
        """
        cash_buffer = Decimal(str(self.settings.schedule.rebalance_cash_buffer_rub))
        broker_cash = await self.executor.get_broker_available_cash()
        if broker_cash is not None:
            self.portfolio.cash = broker_cash
            allocatable = max(Decimal("0"), broker_cash - cash_buffer)
            logger.info(
                f"Using broker cash for allocation: broker_cash={broker_cash}, "
                f"buffer={cash_buffer}, allocatable={allocatable}"
            )
            return allocatable

        fallback_cash = max(Decimal("0"), self.portfolio.cash)
        allocatable = max(Decimal("0"), fallback_cash - cash_buffer)
        logger.warning(
            f"Broker cash unavailable, fallback to local cash: local_cash={fallback_cash}, "
            f"buffer={cash_buffer}, allocatable={allocatable}"
        )
        return allocatable

    async def _flatten_broker_positions_at_cycle_start(
        self,
        *,
        max_flatten_rounds: int = 8,
        settle_after_parallel_sec: float = 2.5,
        flatten_max_close_legs: int = 25,
        log_prefix: str = "Rebalance step 0",
        skip_tickers: Optional[set[str]] = None,
    ) -> bool:
        """
        Закрыть все позиции у брокера в начале цикла, кроме перечисленных
        в `skip_tickers` (защита свежих позиций; для финальной ликвидации
        skip передаётся пустым, чтобы продать ВСЁ).

        Args:
            max_flatten_rounds: верхняя граница раундов flatten (для финальной ликвидации
                передаётся существенно больше, чтобы добиться нуля у брокера наверняка).
            settle_after_parallel_sec: пауза перед повторным sync_positions после раунда.
            flatten_max_close_legs: сколько раз close_position может повторить заявку
                в одном раунде по одному тикеру (Arenago режет на «целые лоты» + хвост).
            log_prefix: префикс в логах (отличает обычный flatten от финальной ликвидации).
            skip_tickers: тикеры, которые НЕ нужно закрывать (защищённые свежие).
                Запросы цен/закрытия по ним не делаем; их позиции остаются у брокера
                и переносятся в self.portfolio.positions после flatten.

        Returns:
            True если после всех раундов на брокере нет открытых позиций
            (кроме защищённых). False если остались незащищённые позиции.
        """
        skip = set(skip_tickers or set())
        logger.info(
            f"{log_prefix}: Fetching broker positions for full flatten "
            f"(skip_tickers={sorted(skip) if skip else 'none'})"
        )
        now_utc = datetime.now(tz=TZ)

        async def _flatten_one_ticker_flat_shot(ticker: str, qty: int) -> None:
            current_price = await self.moex_client.get_current_price(ticker)
            if current_price is None:
                logger.warning(f"Skip flatten for {ticker}: no current price")
                return
            synthetic_position = Position(
                ticker=ticker,
                shares=qty,
                entry_price=current_price,
                entry_time=now_utc,
                current_price=current_price,
                stop_loss_price=current_price,
                take_profit_price=current_price,
            )
            trade = await self.executor.close_position(
                synthetic_position,
                self.portfolio,
                reason="cycle-flatten-start",
                max_close_legs=flatten_max_close_legs,
                leg_pause_seconds=0.35,
            )
            if not trade:
                logger.warning(f"Failed flatten (1 shot) {ticker} x{qty}")
                return
            logger.info(f"Flatten 1-shot {ticker} x{qty} at cycle start")

        for flatten_round in range(max_flatten_rounds):
            broker_positions = await self.executor.sync_positions_with_broker()
            non_zero_positions = {
                ticker: int(qty)
                for ticker, qty in broker_positions.items()
                if int(qty) != 0 and ticker not in skip
            }
            preserved = {
                ticker: int(qty)
                for ticker, qty in broker_positions.items()
                if int(qty) != 0 and ticker in skip
            }
            if not non_zero_positions:
                if flatten_round == 0:
                    if preserved:
                        logger.info(
                            "No broker positions to flatten (preserved fresh: %s)",
                            preserved,
                        )
                    else:
                        logger.info("No broker positions to flatten")
                # Восстанавливаем локальный портфель из preserved (если есть).
                # entry_price берём из реестра (это «свои» свежие позиции бота —
                # реальная fill-цена должна быть зафиксирована при открытии);
                # если по какой-то причине записи нет — деградируем на LAST.
                self.portfolio.positions = []
                for ticker, qty in preserved.items():
                    px = await self.moex_client.get_current_price(ticker)
                    if px is None:
                        continue
                    entry_px = self._position_entry_prices.get(ticker, px)
                    self.portfolio.positions.append(
                        Position(
                            ticker=ticker,
                            shares=int(qty),
                            entry_price=entry_px,
                            entry_time=now_utc,
                            current_price=px,
                            stop_loss_price=entry_px,
                            take_profit_price=entry_px,
                        )
                    )
                return True

            if flatten_round:
                logger.info(
                    f"Flatten round {flatten_round + 1}/{max_flatten_rounds}: "
                    f"{len(non_zero_positions)} positions still open"
                    + (f"; preserved={list(preserved.keys())}" if preserved else "")
                )
            else:
                logger.info(
                    f"Flattening {len(non_zero_positions)} broker positions "
                    f"(parallel, 1 market close per ticker per round)"
                    + (f"; preserved fresh: {list(preserved.keys())}" if preserved else "")
                )

            results = await asyncio.gather(
                *[
                    _flatten_one_ticker_flat_shot(ticker, qty)
                    for ticker, qty in non_zero_positions.items()
                ],
                return_exceptions=True,
            )
            for ticker, res in zip(non_zero_positions.keys(), results):
                if isinstance(res, BaseException):
                    logger.error(
                        f"Flatten task failed for {ticker}: {res}",
                        exc_info=(type(res), res, res.__traceback__),
                    )

            await asyncio.sleep(settle_after_parallel_sec)

            # Re-sync local state with broker after flatten attempt.
            refreshed_positions = await self.executor.sync_positions_with_broker()
            # Подтверждаем закрытие в реестре entry_time: тикеры, которые
            # больше НЕ у брокера и не были в skip — реально закрылись.
            still_at_broker = {t for t, q in refreshed_positions.items() if int(q) != 0}
            for closed_ticker in list(non_zero_positions.keys()):
                if closed_ticker not in still_at_broker:
                    self._drop_entry_time(closed_ticker)

            self.portfolio.positions = []
            for ticker, qty in refreshed_positions.items():
                shares = int(qty)
                if shares == 0:
                    continue
                current_price = await self.moex_client.get_current_price(ticker)
                if current_price is None:
                    continue
                # Хвосты после flatten либо защищённые «свежие» — entry_price
                # берём из реестра, чтобы не сбивать базис PnL текущим LAST.
                entry_px = self._position_entry_prices.get(ticker, current_price)
                self.portfolio.positions.append(
                    Position(
                        ticker=ticker,
                        shares=shares,
                        entry_price=entry_px,
                        entry_time=now_utc,
                        current_price=current_price,
                        stop_loss_price=entry_px,
                        take_profit_price=entry_px,
                    )
                )
            # «Готово» = у брокера нет НЕ-защищённых позиций.
            remaining_unprotected = [
                p for p in self.portfolio.positions if p.ticker not in skip
            ]
            if not remaining_unprotected:
                return True

        logger.warning(
            f"After flatten ({max_flatten_rounds} rounds), "
            f"{sum(1 for p in self.portfolio.positions if p.ticker not in skip)} "
            f"non-protected positions still open at broker"
        )
        return False

    # ------------------------------------------------------------------
    # Final-liquidation deadline (e.g. 10 июня 14:00 МСК — полная продажа)
    # ------------------------------------------------------------------

    def _final_liquidation_dt(self) -> Optional[datetime]:
        """Распарсить ``schedule.final_liquidation_at`` из конфига в TZ-aware datetime."""
        raw = getattr(self.settings.schedule, "final_liquidation_at", None)
        if not raw:
            return None
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError:
            logger.warning(
                "Invalid schedule.final_liquidation_at=%r (ожидается ISO 8601 c TZ, "
                "например '2026-06-10T14:00:00+03:00') — дедлайн игнорируется",
                raw,
            )
            return None
        if dt.tzinfo is None:
            # Без TZ — трактуем как локальную TZ хоста, чтобы не молча уйти в UTC.
            dt = dt.astimezone()
        return dt

    def _is_past_final_liquidation(self) -> bool:
        """True, если текущее время уже на/после дедлайна полной ликвидации."""
        dl = self._final_liquidation_dt()
        if dl is None:
            return False
        # return datetime.now(timezone.utc) >= dl.astimezone(timezone.utc)
        return datetime.now(tz=TZ) >= dl.astimezone(tz=TZ)

    async def _perform_final_liquidation(self) -> None:
        """
        Жёстко продать ВСЁ у брокера в ноль и завершить работу.

        Используется при достижении ``schedule.final_liquidation_at``:
          * раундов flatten — много (до 100), чтобы добиться нуля даже при «впритык» по марже;
          * каждая заявка проходит через ``_place_with_size_reduction_retry`` в ExecutionAgent —
            при отказе по обеспечению/кэшу размер уменьшается вдвое и снова, пока не пройдёт.
        """
        dl = self._final_liquidation_dt()
        logger.info(LOG_SEPARATOR)
        logger.info(
            "FINAL LIQUIDATION reached deadline=%s — закрываем ВСЕ позиции у брокера в ноль",
            dl.isoformat() if dl else "<n/a>",
        )
        logger.info(LOG_SEPARATOR)

        attempts = 0
        max_outer_attempts = 6
        while attempts < max_outer_attempts:
            attempts += 1
            # ВАЖНО: при финальной ликвидации НЕ передаём skip_tickers —
            # rebalance_skip_fresh_positions_minutes сюда не применяется,
            # бот обязан выйти в ноль независимо от возраста позиций.
            ok = await self._flatten_broker_positions_at_cycle_start(
                max_flatten_rounds=100,
                settle_after_parallel_sec=3.0,
                flatten_max_close_legs=50,
                log_prefix=f"FINAL LIQUIDATION attempt {attempts}/{max_outer_attempts}",
            )
            if ok:
                logger.info("FINAL LIQUIDATION: все позиции у брокера = 0")
                break
            logger.warning(
                "FINAL LIQUIDATION attempt %s: хвосты остались, повторяем raw-flatten",
                attempts,
            )
            await asyncio.sleep(5.0)
        else:
            remaining = await self.executor.sync_positions_with_broker()
            tails = {t: int(q) for t, q in remaining.items() if int(q) != 0}
            logger.error(
                "FINAL LIQUIDATION: после %s полных проходов остались позиции у брокера: %s — "
                "вмешательство вручную",
                max_outer_attempts,
                tails,
            )

        self.portfolio.timestamp = datetime.now(tz=TZ)
        self.db.save_portfolio_snapshot(self.portfolio)
        self.request_shutdown()

    async def _refresh_local_positions_from_broker(self) -> None:
        """Выровнять self.portfolio.positions по снимку брокера (для лимитов и учёта хвостов).

        ВАЖНО: Position.entry_time тут принципиально выставляется в now_utc —
        локальный портфель используется как срез брокерского состояния, а не
        как журнал. Реальное время открытия живёт в self._position_entry_times
        (см. __init__), которое не зависит от refresh'ей.

        Цена входа берётся в порядке приоритета:
          1) broker-side ``average_price`` из ``/api/positions/<portfolio>``
             (ArenaGo) — это то же значение, что показывает UI, поэтому
             watcher PnL сходится с экраном без расхождений после доливов;
          2) локальный реестр ``self._position_entry_prices`` (fill из ответа
             брокера при открытии) — fallback на paper-broker или если API
             на этот раз не вернул avg_price;
          3) текущий LAST — последняя страховка (например, тикер появился у
             брокера вне нашего цикла после рестарта).

        Дополнительно: для тикеров, исчезнувших из снимка брокера, очищаем
        запись в обоих реестрах — позиции больше нет.
        """
        now_utc = datetime.now(tz=TZ)
        detail = await self.executor.sync_positions_detail_with_broker()
        broker_tickers = {
            t for t, info in detail.items() if int(info.get("shares", 0)) != 0
        }
        for stale_ticker in list(self._position_entry_times.keys()):
            if stale_ticker not in broker_tickers:
                self._position_entry_times.pop(stale_ticker, None)
        for stale_ticker in list(self._position_entry_prices.keys()):
            if stale_ticker not in broker_tickers:
                self._position_entry_prices.pop(stale_ticker, None)
        for stale_ticker in list(self._watcher_replace_until.keys()):
            if stale_ticker not in broker_tickers:
                self._watcher_replace_until.pop(stale_ticker, None)
        for stale_ticker in list(self._watcher_sl_immune_until.keys()):
            if stale_ticker not in broker_tickers:
                self._watcher_sl_immune_until.pop(stale_ticker, None)
        self.portfolio.positions = []
        for ticker, info in detail.items():
            sh = int(info.get("shares", 0))
            if sh == 0:
                continue
            px = await self.moex_client.get_current_price(ticker)
            if px is None:
                continue
            broker_avg = info.get("average_price")
            if broker_avg is not None and broker_avg > 0:
                entry_px = broker_avg
                # Подтягиваем реестр к broker'у — будущие refresh'и без avg
                # тоже будут видеть актуальную базу.
                self._position_entry_prices[ticker] = broker_avg
            else:
                entry_px = self._position_entry_prices.get(ticker, px)
            self.portfolio.positions.append(
                Position(
                    ticker=ticker,
                    shares=sh,
                    entry_price=entry_px,
                    entry_time=now_utc,
                    current_price=px,
                    stop_loss_price=entry_px,
                    take_profit_price=entry_px,
                )
            )

    def _record_entry_time(self, ticker: str, when: Optional[datetime] = None) -> None:
        """Зафиксировать момент открытия позиции в устойчивом реестре.

        Вызывать СРАЗУ после успешного executor.execute_buy/execute_short,
        ДО _refresh_local_positions_from_broker — чтобы не зависеть от now_utc
        в Position.entry_time.
        """
        ts = when or datetime.now(tz=TZ)
        prev = self._position_entry_times.get(ticker)
        if prev is None:
            self._position_entry_times[ticker] = ts
            logger.debug("entry_time registry: %s opened at %s", ticker, ts.isoformat())
        else:
            # Уже была запись — позиция доливается, не сбрасываем «возраст».
            logger.debug(
                "entry_time registry: %s already tracked since %s (skip overwrite)",
                ticker, prev.isoformat(),
            )

    def _record_entry_price(self, ticker: str, price: Optional[Decimal]) -> None:
        """Зафиксировать реальную fill-цену открытия в устойчивом реестре.

        Вызывать СРАЗУ после успешного executor.execute_buy/execute_short
        с trade.price из ответа брокера. Первое значение «побеждает»: при
        доливе позиции (повторный open того же тикера в ту же сторону)
        базис не сбрасываем, чтобы PnL считался от исходного входа. Если
        нужно учитывать средневзвешенную цену по нескольким легам — это
        отдельная задача, требующая трекинга количества акций.
        """
        if price is None or price <= 0:
            return
        prev = self._position_entry_prices.get(ticker)
        if prev is None:
            self._position_entry_prices[ticker] = price
            logger.debug("entry_price registry: %s opened @ %s", ticker, price)
        else:
            logger.debug(
                "entry_price registry: %s already tracked @ %s (skip overwrite, new fill %s)",
                ticker, prev, price,
            )

    def _drop_entry_time(self, ticker: str) -> None:
        """Удалить запись о позиции (вызывать при подтверждённом закрытии).

        Чистит ВСЕ три реестра — entry_time, entry_price и watcher_replace_until —
        чтобы следующее открытие того же тикера зафиксировало свежий базис
        и при необходимости получило новый иммунитет.
        """
        if self._position_entry_times.pop(ticker, None) is not None:
            logger.debug("entry_time registry: %s closed, dropped", ticker)
        if self._position_entry_prices.pop(ticker, None) is not None:
            logger.debug("entry_price registry: %s closed, dropped", ticker)
        if self._watcher_replace_until.pop(ticker, None) is not None:
            logger.debug("watcher_replace registry: %s closed, dropped", ticker)
        if self._watcher_sl_immune_until.pop(ticker, None) is not None:
            logger.debug("watcher_sl_immune registry: %s closed, dropped", ticker)

    def _mark_watcher_replace_immunity(self, ticker: str) -> None:
        """Поставить тикеру 24-часовой иммунитет от закрытия ОСНОВНЫМ rebalance.

        Используется после успешного открытия позиции через mini-replace
        (risk watcher или time checker). Time checker и risk watcher этот
        иммунитет НЕ учитывают — у них своя работа.

        Длительность берётся из ``schedule.watcher_replace_immunity_minutes``.
        Если параметр 0 — иммунитет не ставится (поведение совместимое
        со «старым»: только обычная защита rebalance_skip_fresh_positions_minutes).
        """
        minutes = int(
            getattr(self.settings.schedule, "watcher_replace_immunity_minutes", 0)
        )
        if minutes <= 0:
            return
        until = datetime.now(tz=TZ) + timedelta(minutes=minutes)
        self._watcher_replace_until[ticker] = until
        logger.info(
            "watcher_replace immunity set: %s protected from main rebalance "
            "until %s (~%d min)",
            ticker, until.isoformat(), minutes,
        )

    def _mark_watcher_sl_immunity(self, ticker: str) -> None:
        """Подавить SL для позиции, открытой через mini-replace (watcher/time-checker).

        В течение watcher_replace_sl_immunity_minutes минут после открытия
        Stop Loss НЕ срабатывает для этой позиции. Take Profit продолжает
        работать в любой момент. По истечении иммунитета SL действует как обычно.

        Длительность берётся из ``schedule.watcher_replace_sl_immunity_minutes``.
        Если параметр 0 — иммунитет не ставится.
        """
        minutes = int(
            getattr(self.settings.schedule, "watcher_replace_sl_immunity_minutes", 0)
        )
        if minutes <= 0:
            return
        until = datetime.now(tz=TZ) + timedelta(minutes=minutes)
        self._watcher_sl_immune_until[ticker] = until
        logger.info(
            "watcher_sl_immunity set: %s SL suppressed until %s (~%d min) — TP still active",
            ticker, until.isoformat(), minutes,
        )

    def _get_position_age_minutes(self, ticker: str) -> Optional[float]:
        """Сколько минут позиция держится по устойчивому реестру.

        Возвращает None, если записи нет (например, после рестарта бота
        или для позиций, ввезённых в брокер вне нашего цикла) — вызывающие
        обязаны интерпретировать None как «возраст неизвестен», а не как
        ноль.
        """
        ts = self._position_entry_times.get(ticker)
        if ts is None:
            return None
        return (datetime.now(tz=TZ) - ts).total_seconds() / 60.0

    async def _reconcile_opposite_before_weighted_open(self, decision: TradeDecision) -> None:
        """Перед взвешенным входом закрыть хвост противоположного знака по тому же тикеру."""
        snap = await self.executor.sync_positions_with_broker()
        t = decision.ticker
        q = int(snap.get(t, 0))
        if q == 0:
            return
        now_utc = datetime.now(tz=TZ)
        px = await self.moex_client.get_current_price(t)
        if px is None:
            logger.warning(f"REBALANCE reconcile: нет цены для {t}, пропуск переворота")
            return
        if decision.action == DecisionAction.BUY and q < 0:
            logger.info(
                "REBALANCE reconcile: закрываем шорт %s x%s перед лонгом", t, abs(q)
            )
            synthetic = Position(
                ticker=t,
                shares=q,
                entry_price=px,
                entry_time=now_utc,
                current_price=px,
                stop_loss_price=px,
                take_profit_price=px,
            )
            await self.executor.close_position(
                synthetic,
                self.portfolio,
                reason="rebalance-flip-to-long",
            )
            await self._refresh_local_positions_from_broker()
        elif decision.action == DecisionAction.SELL and q > 0:
            logger.info("REBALANCE reconcile: закрываем лонг %s x%s перед шортом", t, q)
            synthetic = Position(
                ticker=t,
                shares=q,
                entry_price=px,
                entry_time=now_utc,
                current_price=px,
                stop_loss_price=px,
                take_profit_price=px,
            )
            await self.executor.close_position(
                synthetic,
                self.portfolio,
                reason="rebalance-flip-to-short",
            )
            await self._refresh_local_positions_from_broker()

    async def _open_weighted_position(self, decision, target_rub: Decimal) -> None:
        """Open weighted long/short position by target notional."""
        ticker = decision.ticker
        await self._reconcile_opposite_before_weighted_open(decision)
        is_short = decision.action == DecisionAction.SELL
        if is_short:
            open_shorts = sum(1 for p in self.portfolio.positions if p.shares < 0)
            if open_shorts >= int(self.settings.schedule.rebalance_max_shorts):
                logger.info(
                    f"Skip short {ticker}: max shorts={self.settings.schedule.rebalance_max_shorts}"
                )
                return

        current_price = await self.moex_client.get_current_price(ticker)
        if current_price is None:
            logger.warning(f"Skip {ticker}: could not get current price")
            return
        sec_info = await self.moex_client.get_security_info(ticker)
        lot_size = sec_info.get("lot_size", 1) if sec_info else 1
        shares = self._calculate_weighted_shares(target_rub, current_price, lot_size)
        if shares <= 0:
            logger.info(
                f"Skip {ticker}: target {target_rub} too small for lot_size={lot_size}"
            )
            return

        decision.position_size_rub = (Decimal(shares) * current_price).quantize(Decimal("0.01"))
        decision.shares = shares
        self.db.log_decision(decision)

        if is_short:
            trade = await self.executor.execute_short(decision, self.portfolio)
            if not trade:
                return
            self._record_entry_time(ticker, getattr(trade, "timestamp", None))
            self._record_entry_price(ticker, getattr(trade, "price", None))
            logger.info(
                f"Opened weighted short: {ticker} x{trade.shares} @ {trade.price} "
                f"(target={target_rub})"
            )
            await self._get_rebalance_allocatable_cash()
            await self._refresh_local_positions_from_broker()
            return

        trade = await self.executor.execute_buy(decision, self.portfolio)
        if not trade:
            return
        self._record_entry_time(ticker, getattr(trade, "timestamp", None))
        self._record_entry_price(ticker, getattr(trade, "price", None))
        logger.info(
            f"Opened weighted long: {ticker} x{trade.shares} @ {trade.price} "
            f"(target={target_rub})"
        )
        await self._get_rebalance_allocatable_cash()
        await self._refresh_local_positions_from_broker()

    def _calculate_weighted_shares(
        self,
        target_rub: Decimal,
        price: Decimal,
        lot_size: int,
    ) -> int:
        """Convert target RUB allocation into shares respecting lot size."""
        if price <= 0 or lot_size <= 0 or target_rub <= 0:
            return 0
        shares_raw = int(target_rub / price)
        lots = shares_raw // lot_size
        return lots * lot_size

    # ------------------------------------------------------------------
    # Profit Watcher — параллельный цикл фиксации прибыли (+ мини-replace)
    # ------------------------------------------------------------------

    async def _profit_watcher_loop(self) -> None:
        """
        Параллельный цикл RISK WATCHER (TP + SL в одном loop). Не вмешивается
        в основной rebalance: вся работа с брокером — только под self._cycle_lock.

        Имя метода и task'а оставлено `_profit_watcher_*` для минимизации
        диффа; семантически — общий risk watcher.

        Структура итерации:
          1) Сон profit_watcher_interval_seconds (с возможностью раннего выхода
             по self._shutdown_event).
          2) Жёсткие гарды (final_liquidation, market window, есть ли позиции).
          3) Под lock'ом: опрос цен → ОДИН проход с проверкой TP и SL
             (приоритет TP) → close_position по каждой сработавшей →
             опциональный мини-replace.

        Исключения:
          * CancelledError — корректный shutdown.
          * Прочие исключения — логируем и переходим к следующей итерации
            (одна сбойная итерация не должна обрушить watcher).
        """
        interval = max(5, int(self.settings.schedule.profit_watcher_interval_seconds))
        logger.info("Risk watcher loop started (interval=%ss)", interval)
        try:
            while self._running:
                # Сон с возможностью выйти при shutdown_event.
                try:
                    await asyncio.wait_for(
                        self._shutdown_event.wait(), timeout=interval
                    )
                    break  # shutdown_event сработал → выход
                except asyncio.TimeoutError:
                    pass

                if not self._running:
                    break

                self._risk_watcher_iter += 1
                try:
                    # Жёсткие гарды без удержания lock'а.
                    if self._is_past_final_liquidation():
                        logger.info(
                            "RISK WATCHER iter#%s: past final_liquidation_at — skip",
                            self._risk_watcher_iter,
                        )
                        continue
                    now_local = datetime.now(tz=TZ).astimezone()
                    if not self._is_within_market_window(now_local):
                        logger.info(
                            "RISK WATCHER iter#%s: outside market window — skip",
                            self._risk_watcher_iter,
                        )
                        continue
                    if not self.portfolio or not self.portfolio.positions:
                        logger.info(
                            "RISK WATCHER iter#%s: позиций нет — skip",
                            self._risk_watcher_iter,
                        )
                        continue

                    # Не блокируем основной цикл бесконечно: если он сейчас в
                    # критической секции (flatten/LLM/open) — просто пропускаем
                    # эту итерацию и проверим на следующей.
                    if self._cycle_lock.locked():
                        logger.info(
                            "RISK WATCHER iter#%s: main cycle holds lock — skip",
                            self._risk_watcher_iter,
                        )
                        continue

                    async with self._cycle_lock:
                        # Повторная проверка под lock'ом: за время ожидания
                        # основной цикл мог изменить состояние.
                        if self._is_past_final_liquidation():
                            continue
                        if not self.portfolio or not self.portfolio.positions:
                            continue
                        await self._check_and_handle_profit_takes()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 — любой сбой не должен ронять watcher
                    logger.error(
                        "RISK WATCHER iter#%s error: %s",
                        self._risk_watcher_iter, exc, exc_info=True,
                    )
                    self.db.log_event(
                        "ERROR",
                        f"risk_watcher iteration error: {exc}",
                        component="risk_watcher",
                    )
        except asyncio.CancelledError:
            logger.info("Risk watcher loop cancelled")
            raise
        finally:
            logger.info("Risk watcher loop stopped")

    async def _check_and_handle_profit_takes(self) -> None:
        """
        Одна итерация RISK WATCHER (TP + SL) под уже взятым self._cycle_lock.

        Алгоритм (один проход по позициям, один запрос цен):
          1) Запросить текущие цены всех открытых позиций.
          2) Для каждой посчитать PnL%:
               long:  (price/entry - 1) * 100
               short: (entry/price - 1) * 100  (прибыль = цена упала; убыток = цена выросла)
          3) Определить триггер по приоритету TP над SL (через if/elif):
               * PnL ≥ tp_pct + hold ≥ tp_min_hold + (apply_shorts если шорт)  → TP
               * SL включён + PnL ≤ -sl_pct + hold ≥ sl_min_hold + (apply_shorts) → SL
          4) Закрыть каждую сработавшую позицию через executor.close_position
             с reason=risk-watcher-TP(...) или risk-watcher-SL(...).
          5) Если хоть что-то закрыли и replace включён — запустить мини-replace
             ОДИН раз на освободившийся cash (учитывает все закрытые тикеры).
          6) Если ничего не сработало — короткий info-лог о ближайшей цели
             (виден в каждой итерации, чтобы было «дыхание» watcher'а в логах).

        Возраст позиции берётся из self._position_entry_times (устойчивый
        реестр), а НЕ из Position.entry_time, который перезаписывается
        каждым _refresh_local_positions_from_broker.
        """
        tickers = [p.ticker for p in self.portfolio.positions]
        if not tickers:
            return

        current_prices = await self.moex_client.get_current_prices(tickers)
        if not current_prices:
            logger.warning(
                "RISK WATCHER: не удалось получить текущие цены для %s — пропуск",
                tickers,
            )
            return

        sched = self.settings.schedule
        tp_pct = float(sched.profit_watcher_take_profit_pct)
        tp_apply_shorts = bool(sched.profit_watcher_apply_to_shorts)
        tp_min_hold = max(0, int(sched.profit_watcher_min_hold_minutes))

        sl_enabled = bool(getattr(sched, "stop_loss_enabled", False))
        sl_pct = float(getattr(sched, "stop_loss_pct", 0.0) or 0.0)
        sl_apply_shorts = bool(getattr(sched, "stop_loss_apply_to_shorts", True))
        sl_min_hold = max(0, int(getattr(sched, "stop_loss_min_hold_minutes", 0)))

        now = datetime.now(tz=TZ)

        # (position, current_price, pnl_pct, side_label, trigger="TP"|"SL")
        candidates: list[tuple[Position, Decimal, float, str, str]] = []
        # Снимок состояния всех позиций — нужен для лога "ничего не сработало".
        snapshots: list[tuple[str, str, float, float]] = []

        for pos in list(self.portfolio.positions):
            px = current_prices.get(pos.ticker)
            if px is None or px <= 0:
                continue
            if pos.entry_price <= 0:
                continue

            is_short = pos.shares < 0
            side = "SHORT" if is_short else "LONG"

            if is_short:
                pnl_pct = float((pos.entry_price - px) / pos.entry_price * Decimal("100"))
            else:
                pnl_pct = float((px - pos.entry_price) / pos.entry_price * Decimal("100"))

            pos.current_price = px

            # Возраст из устойчивого реестра. None → возраст неизвестен,
            # трактуем как «давно открыта» (math.inf), чтобы антишум не блокировал
            # SL/TP для позиций, переживших рестарт.
            age_min = self._get_position_age_minutes(pos.ticker)
            hold_min = age_min if age_min is not None else float("inf")
            snapshots.append((pos.ticker, side, pnl_pct, hold_min))

            trigger: Optional[str] = None
            # Приоритет TP: проверяем первым через if/elif.
            if pnl_pct >= tp_pct:
                if is_short and not tp_apply_shorts:
                    pass
                elif hold_min < tp_min_hold:
                    pass
                else:
                    trigger = "TP"
            elif sl_enabled and sl_pct > 0 and pnl_pct <= -sl_pct:
                if is_short and not sl_apply_shorts:
                    pass
                elif hold_min < sl_min_hold:
                    pass
                else:
                    # SL-иммунитет: позиции, открытые watcher'ом/time-checker'ом,
                    # защищены от SL в первые watcher_replace_sl_immunity_minutes.
                    sl_immune_until = self._watcher_sl_immune_until.get(pos.ticker)
                    if sl_immune_until and now < sl_immune_until:
                        mins_left = (sl_immune_until - now).total_seconds() / 60.0
                        logger.info(
                            "RISK WATCHER: %s SL suppressed (watcher_sl_immunity "
                            "~%.0f min left) — skip SL, TP still active",
                            pos.ticker, mins_left,
                        )
                    else:
                        trigger = "SL"

            if trigger:
                candidates.append((pos, px, pnl_pct, side, trigger))

        if not candidates:
            # Краткая info-строка каждую итерацию: «итерация прошла,
            # стопов нет, тейков нет, до ближайшего триггера X%».
            self._log_risk_watcher_idle(
                snapshots=snapshots,
                tp_pct=tp_pct,
                sl_pct=sl_pct,
                sl_enabled=sl_enabled,
            )
            return

        logger.info(LOG_SEPARATOR)
        logger.info(
            "RISK WATCHER trigger: TP=%.2f%% SL=%s%%, к закрытию %s позиц.:",
            tp_pct,
            f"-{sl_pct:.2f}" if sl_enabled and sl_pct > 0 else "off",
            len(candidates),
        )
        for p, px, pnl, side, reason in candidates:
            logger.info(
                "  %s(%s entry=%s px=%s pnl=%+.2f%% reason=%s)",
                p.ticker, side, p.entry_price, px, pnl, reason,
            )
        logger.info(LOG_SEPARATOR)

        closed_tickers: list[str] = []
        for pos, px, pnl_pct, side, trigger in candidates:
            if trigger == "TP":
                close_reason = f"risk-watcher-TP(+{pnl_pct:.2f}%)"
            else:
                close_reason = f"risk-watcher-SL({pnl_pct:+.2f}%)"
            try:
                trade = await self.executor.close_position(
                    pos,
                    self.portfolio,
                    reason=close_reason,
                )
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "RISK WATCHER: исключение при close_position %s [%s]: %s",
                    pos.ticker, trigger, exc, exc_info=True,
                )
                continue
            if trade is None:
                logger.warning(
                    "RISK WATCHER: close_position вернул None для %s [%s, pnl=%+.2f%%] — "
                    "пропускаем (replace для этого тикера тоже не делаем)",
                    pos.ticker, trigger, pnl_pct,
                )
                continue
            self._drop_entry_time(pos.ticker)
            logger.info(
                "RISK WATCHER closed %s %s pnl=%+.2f%% reason=%s @ ~%s",
                pos.ticker, side, pnl_pct, trigger, px,
            )
            self.db.log_event(
                "INFO",
                f"risk_watcher_close ticker={pos.ticker} side={side} "
                f"pnl_pct={pnl_pct:+.2f} reason={trigger} px={px}",
                component="risk_watcher",
            )
            closed_tickers.append(pos.ticker)

        # Синхронизируем локальный портфель с брокером и сохраняем снимок.
        await self._refresh_local_positions_from_broker()
        self.portfolio.timestamp = datetime.now(tz=TZ)
        self.db.save_portfolio_snapshot(self.portfolio)

        if not closed_tickers:
            return

        replace_enabled = bool(self.settings.schedule.profit_watcher_replace_after_close)
        if not replace_enabled:
            logger.info(
                "RISK WATCHER: replace_after_close=false — освобождённый cash "
                "оставляем до следующего основного цикла"
            )
            return

        if self._is_past_final_liquidation():
            logger.info(
                "RISK WATCHER: дедлайн final_liquidation_at — replace отменён, "
                "новые позиции не открываем"
            )
            return

        await self._run_replacement_for_freed_cash(
            exclude_tickers=set(closed_tickers)
        )

    def _log_risk_watcher_idle(
        self,
        *,
        snapshots: list[tuple[str, str, float, float]],
        tp_pct: float,
        sl_pct: float,
        sl_enabled: bool,
    ) -> None:
        """Краткий info-лог: «итерация прошла, стопов/тейков нет, до ближайшего TP/SL X%».

        snapshots: список (ticker, side, pnl_pct, hold_min).
        Логируем ОДНУ строку — компактно, читаемо в продакшен-логах.
        """
        if not snapshots:
            logger.info(
                "RISK WATCHER iter#%s: позиций нет",
                self._risk_watcher_iter,
            )
            return

        # Считаем «расстояние» до триггера для каждой позиции.
        # TP triggers when pnl >= tp_pct → distance = tp_pct - pnl (>0 = ещё далеко).
        # SL triggers when pnl <= -sl_pct → distance = pnl - (-sl_pct) = pnl + sl_pct (>0 = ещё далеко).
        nearest_tp: Optional[tuple[str, float, float]] = None  # (ticker, distance, pnl)
        nearest_sl: Optional[tuple[str, float, float]] = None
        for ticker, _side, pnl, _hold in snapshots:
            tp_dist = tp_pct - pnl
            if nearest_tp is None or tp_dist < nearest_tp[1]:
                nearest_tp = (ticker, tp_dist, pnl)
            if sl_enabled and sl_pct > 0:
                sl_dist = pnl + sl_pct  # distance to PnL = -sl_pct
                if nearest_sl is None or sl_dist < nearest_sl[1]:
                    nearest_sl = (ticker, sl_dist, pnl)

        parts = [
            f"RISK WATCHER iter#{self._risk_watcher_iter}",
            f"pos={len(snapshots)}",
            "trigger=none",
        ]
        if nearest_tp is not None:
            t, dist, pnl = nearest_tp
            parts.append(
                f"nearest_TP={t}(pnl={pnl:+.2f}% need_+{dist:.2f}%)"
            )
        if nearest_sl is not None:
            t, dist, pnl = nearest_sl
            parts.append(
                f"nearest_SL={t}(pnl={pnl:+.2f}% need_-{dist:.2f}%)"
            )
        elif sl_enabled:
            parts.append("nearest_SL=n/a")
        logger.info(" ".join(parts))

    async def _run_replacement_for_freed_cash(
        self, *, exclude_tickers: set[str]
    ) -> None:
        """
        Мини-цикл замены после фиксации прибыли watcher'ом.

        Отличается от полного `_run_trading_cycle` тем, что:
          * НЕ выполняет flatten остальных открытых позиций;
          * выбирает лучшие новые активы (не входящие в exclude_tickers
            и не дублирующие уже открытые позиции) до лимита rebalance_top_n;
          * распределяет освободившийся allocatable cash по оставшимся слотам,
            но не больше profit_watcher_replace_max_position_rub на одну ногу.

        Использует тот же стек, что и основной цикл: screener → boosting →
        technical → LLM (judge.batch_decide_with_llm_two_pass) → _hybrid_score.
        Это гарантирует консистентность критериев отбора.
        """
        allocatable = await self._get_rebalance_allocatable_cash()
        if allocatable <= 0:
            logger.warning(
                "PROFIT WATCHER replace: allocatable cash=%s — пропуск (нечего вкладывать)",
                allocatable,
            )
            return

        open_tickers = {p.ticker for p in self.portfolio.positions}
        blocked = set(exclude_tickers) | open_tickers
        target_positions = max(1, min(3, int(self.settings.schedule.rebalance_top_n)))
        slots_to_fill = max(0, target_positions - len(open_tickers))
        if slots_to_fill <= 0:
            logger.info(
                "PROFIT WATCHER replace: уже открыто %s/%s позиций — добор не нужен",
                len(open_tickers), target_positions,
            )
            return

        configured_cap = Decimal(
            str(
                getattr(
                    self.settings.schedule,
                    "profit_watcher_replace_max_position_rub",
                    self.settings.trading.max_position_size,
                )
            )
        )
        hard_cap = Decimal(str(self.settings.trading.max_position_size))
        single_position_cap = min(configured_cap, hard_cap) if hard_cap > 0 else configured_cap
        if single_position_cap <= 0:
            single_position_cap = allocatable
        logger.info(
            "PROFIT WATCHER replace: ищем до %s новых активов (cash=%s, cap_per_leg=%s, "
            "exclude=%s, open=%s)",
            slots_to_fill, allocatable, single_position_cap,
            sorted(exclude_tickers), sorted(open_tickers),
        )

        candidates = await self.screener.screen()
        if not candidates:
            logger.warning("PROFIT WATCHER replace: screener вернул пустой список")
            return

        candidates_filtered = [c for c in candidates if c.ticker not in blocked]
        if not candidates_filtered:
            logger.warning(
                "PROFIT WATCHER replace: после фильтрации blocked=%s "
                "не осталось кандидатов — replace отменён",
                sorted(blocked),
            )
            return

        boosting_signals = await self.signal_agent.generate_boosting_signals(
            candidates_filtered
        )
        technical_signals = await self.signal_agent.generate_signals(
            candidates_filtered
        )

        # Compute price dynamics for replacement candidates
        price_dynamics_map_replace: dict[str, dict] = {}
        for candidate in candidates_filtered:
            candle_df = self.storage.load_candles(candidate.ticker)
            if not candle_df.empty:
                price_dynamics_map_replace[candidate.ticker] = compute_price_dynamics(candle_df)
            else:
                price_dynamics_map_replace[candidate.ticker] = {
                    "range_pct_5d": None,
                    "signed_return_5d": None,
                    "avg_daily_range_pct": None,
                    "trendiness": None,
                }

        tickers_all = [c.ticker for c in candidates_filtered]
        current_prices = await self.moex_client.get_current_prices(tickers_all)
        prices_float = {k: float(v) for k, v in current_prices.items()}
        boosting_signals = _complete_boosting_for_llm(
            candidates_filtered, boosting_signals, prices_float
        )

        imoex_context = await self.moex_client.get_imoex_market_context()
        decisions = self.judge.batch_decide_with_llm_two_pass(
            candidates=candidates_filtered,
            boosting_signals=boosting_signals,
            current_prices=prices_float,
            cash_rub=float(allocatable),
            open_positions=len(self.portfolio.positions),
            market_context=imoex_context,
            technical_signals=technical_signals,
            price_dynamics=price_dynamics_map_replace,
        )

        max_shorts = max(0, int(self.settings.schedule.rebalance_max_shorts))
        current_shorts = sum(1 for p in self.portfolio.positions if p.shares < 0)

        ranked: list[tuple[float, TradeDecision]] = []
        for d in decisions:
            if d.action not in {DecisionAction.BUY, DecisionAction.SELL}:
                continue
            if d.ticker in blocked:
                continue
            if d.action == DecisionAction.SELL and current_shorts >= max_shorts:
                logger.info(
                    "PROFIT WATCHER replace skip SHORT %s: лимит шортов %s/%s",
                    d.ticker, current_shorts, max_shorts,
                )
                continue
            sig = boosting_signals.get(d.ticker)
            proba_up = float(getattr(sig, "proba_up", 0.5))
            conf = max(0.0, min(1.0, float(d.confidence)))
            score, ml_signed = self._hybrid_score(
                action=d.action, conf=conf, proba_up=proba_up
            )
            logger.info(
                "PROFIT WATCHER replace candidate %s action=%s score=%.4f "
                "conf=%.4f proba_up=%.4f ml_signed=%+.3f [%s]",
                d.ticker, d.action.value, score, conf, proba_up, ml_signed,
                self._agreement_label(ml_signed),
            )
            ranked.append((score, d))

        if not ranked:
            logger.warning(
                "PROFIT WATCHER replace: нет actionable BUY/SELL после LLM — "
                "cash остаётся свободным до следующего основного цикла"
            )
            return

        ranked.sort(key=lambda item: item[0], reverse=True)
        if ranked[0][0] <= 0:
            logger.warning(
                "PROFIT WATCHER replace: лучший score=%.4f <= 0 "
                "(LLM против бустинга) — замена отменена",
                ranked[0][0],
            )
            return

        opened_count = 0
        for score, decision in ranked:
            if score <= 0:
                break
            if opened_count >= slots_to_fill:
                break
            if decision.ticker in blocked:
                continue
            if decision.action == DecisionAction.SELL and current_shorts >= max_shorts:
                logger.info(
                    "PROFIT WATCHER replace skip SHORT %s: лимит шортов %s/%s",
                    decision.ticker, current_shorts, max_shorts,
                )
                continue

            slots_left = max(1, slots_to_fill - opened_count)
            alloc_now = await self._get_rebalance_allocatable_cash()
            if alloc_now <= 0:
                logger.warning(
                    "PROFIT WATCHER replace: allocatable cash исчерпан после %s/%s ног",
                    opened_count, slots_to_fill,
                )
                break
            target_rub = min(
                single_position_cap,
                (alloc_now / Decimal(slots_left)).quantize(Decimal("0.01")),
            )
            if target_rub <= 0:
                break

            logger.info(
                "PROFIT WATCHER replace leg %s/%s: открываем %s action=%s "
                "score=%.4f target_rub=%s (allocatable now=%s)",
                opened_count + 1,
                slots_to_fill,
                decision.ticker,
                decision.action.value,
                score,
                target_rub,
                alloc_now,
            )
            await self._open_weighted_position(decision, target_rub)

            # Если позиция реально открылась (есть запись в реестре entry_time) —
            # ставим расширенный иммунитет на 24 часа от закрытия ОСНОВНЫМ
            # rebalance. Time checker и risk watcher этот иммунитет не учитывают.
            if decision.ticker in self._position_entry_times:
                self._mark_watcher_replace_immunity(decision.ticker)
                self._mark_watcher_sl_immunity(decision.ticker)
                blocked.add(decision.ticker)
                open_tickers.add(decision.ticker)
                opened_count += 1
                if decision.action == DecisionAction.SELL:
                    current_shorts += 1

        if opened_count == 0:
            logger.warning(
                "PROFIT WATCHER replace: не удалось открыть ни одной новой позиции"
            )

        self.portfolio.timestamp = datetime.now(tz=TZ)
        self.db.save_portfolio_snapshot(self.portfolio)

    # ------------------------------------------------------------------
    # Time Checker — возрастная фиксация прибыли (отдельный loop)
    # ------------------------------------------------------------------

    async def _time_checker_loop(self) -> None:
        """
        Параллельный цикл TIME CHECKER. Каждый час проверяет позиции и закрывает
        те, которые:
          a) старше time_checker_max_hold_minutes,
          b) находятся в плюсе (PnL > 0).

        Координируется с основным циклом и risk watcher'ом через self._cycle_lock.
        """
        sched = self.settings.schedule
        interval = max(60, int(getattr(sched, "time_checker_interval_seconds", 3600)))
        max_hold_min = max(1, int(getattr(sched, "time_checker_max_hold_minutes", 330)))
        logger.info(
            "TIME CHECKER loop started (interval=%ss, max_hold=%smin)",
            interval, max_hold_min,
        )
        try:
            while self._running:
                # Сон с возможностью раннего выхода по shutdown_event.
                try:
                    await asyncio.wait_for(
                        self._shutdown_event.wait(), timeout=interval
                    )
                    break
                except asyncio.TimeoutError:
                    pass

                if not self._running:
                    break

                try:
                    # Гарды без lock'а
                    if self._is_past_final_liquidation():
                        continue
                    now_local = datetime.now(tz=TZ).astimezone()
                    if not self._is_within_market_window(now_local):
                        continue
                    if not self.portfolio or not self.portfolio.positions:
                        continue
                    if self._cycle_lock.locked():
                        logger.info("TIME CHECKER: main cycle holds lock — skip")
                        continue

                    async with self._cycle_lock:
                        if not self.portfolio or not self.portfolio.positions:
                            continue
                        await self._check_and_close_aged_positions(max_hold_min)

                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.error(
                        "TIME CHECKER error: %s", exc, exc_info=True
                    )
        except asyncio.CancelledError:
            logger.info("TIME CHECKER loop cancelled")
            raise
        finally:
            logger.info("TIME CHECKER loop stopped")

    async def _check_and_close_aged_positions(self, max_hold_min: int) -> None:
        """
        Один проход time checker'а: найти позиции старше max_hold_min с
        PnL >= time_checker_min_profit_pct и закрыть.
        Вызывается под self._cycle_lock.

        После закрытия — если хотя бы одна позиция закрылась — запускается тот
        же мини-replace, что и в risk watcher'е (screener + LLM two-pass +
        amplitude_score → открыть ОДНУ новую позицию на освободившийся кэш).
        Новая позиция получает watcher_replace_immunity_minutes иммунитета от
        ближайшего основного rebalance (но risk watcher / следующий time-checker
        её всё равно могут закрыть по своим правилам — у них своя работа).
        """
        tickers = [p.ticker for p in self.portfolio.positions]
        if not tickers:
            return

        current_prices = await self.moex_client.get_current_prices(tickers)
        if not current_prices:
            return

        sched = self.settings.schedule
        min_profit_pct = float(getattr(sched, "time_checker_min_profit_pct", 0.0))

        closed_tickers: list[str] = []
        for pos in list(self.portfolio.positions):
            age_min = self._get_position_age_minutes(pos.ticker)
            if age_min is None:
                # Возраст неизвестен (после рестарта) — не трогаем.
                continue
            if age_min < max_hold_min:
                continue

            px = current_prices.get(pos.ticker)
            if px is None or px <= 0:
                continue
            if pos.entry_price <= 0:
                continue

            # Вычислить PnL
            is_short = pos.shares < 0
            if is_short:
                pnl_pct = float((pos.entry_price - px) / pos.entry_price * Decimal("100"))
            else:
                pnl_pct = float((px - pos.entry_price) / pos.entry_price * Decimal("100"))

            if pnl_pct < min_profit_pct:
                # Ниже минимального порога прибыли — не трогаем.
                logger.info(
                    "TIME CHECKER: %s held=%.0fmin pnl=%+.2f%% (< min_profit=%.2f%%) — skip",
                    pos.ticker, age_min, pnl_pct, min_profit_pct,
                )
                continue

            # В прибыли и старше порога → закрываем.
            side = "SHORT" if is_short else "LONG"
            logger.info(LOG_SEPARATOR)
            logger.info(
                "TIME CHECKER: closing %s %s held=%.0fmin pnl=+%.2f%% (> %smin in profit)",
                pos.ticker, side, age_min, pnl_pct, max_hold_min,
            )
            logger.info(LOG_SEPARATOR)

            pos.current_price = px
            close_reason = f"time-checker(held={int(age_min)}min, pnl=+{pnl_pct:.2f}%)"
            try:
                trade = await self.executor.close_position(
                    pos, self.portfolio, reason=close_reason
                )
                if trade:
                    self._drop_entry_time(pos.ticker)
                    closed_tickers.append(pos.ticker)
                    logger.info(
                        "TIME CHECKER closed %s %s pnl=+%.2f%%",
                        pos.ticker, side, pnl_pct,
                    )
                    self.db.log_event(
                        "INFO",
                        f"time_checker_close ticker={pos.ticker} side={side} "
                        f"pnl_pct=+{pnl_pct:.2f} held_min={int(age_min)}",
                        component="time_checker",
                    )
            except Exception as exc:
                logger.error(
                    "TIME CHECKER: error closing %s: %s", pos.ticker, exc, exc_info=True
                )

        if not closed_tickers:
            return

        # Сразу выровнять локальный портфель и сохранить snapshot — чтобы
        # mini-replace ниже видел уже актуальный allocatable cash у брокера.
        await self._refresh_local_positions_from_broker()
        self.portfolio.timestamp = datetime.now(tz=TZ)
        self.db.save_portfolio_snapshot(self.portfolio)

        # Mini-replace (тот же, что использует risk watcher).
        if self._is_past_final_liquidation():
            logger.info(
                "TIME CHECKER: дедлайн final_liquidation_at — replace отменён"
            )
            return
        logger.info(
            "TIME CHECKER: запускаем mini-replace после закрытия %s — "
            "screener + LLM two-pass + amplitude_score, открываем 1 актив",
            closed_tickers,
        )
        try:
            await self._run_replacement_for_freed_cash(
                exclude_tickers=set(closed_tickers)
            )
        except Exception as exc:
            logger.error(
                "TIME CHECKER mini-replace error: %s", exc, exc_info=True
            )

    # ------------------------------------------------------------------

    def _next_cycle_timeout_seconds(self) -> int:
        """Пауза до следующего цикла: тестовые минуты или rebalance_day_pattern (дни)."""
        now_local = datetime.now(tz=TZ).astimezone()
        test_minutes = int(self.settings.schedule.rebalance_test_interval_minutes)
        if test_minutes > 0:
            target = now_local + timedelta(minutes=test_minutes)
            aligned = self._align_to_market_window(target)
            return max(60, int((aligned - now_local).total_seconds()))

        pattern = [int(day) for day in self.settings.schedule.rebalance_day_pattern if int(day) > 0]
        if not pattern:
            pattern = [1]
        days = pattern[self._rebalance_cycle_index % len(pattern)]
        self._rebalance_cycle_index += 1
        target = now_local + timedelta(days=days)
        aligned = self._align_to_market_window(target)
        return max(60, int((aligned - now_local).total_seconds()))

    def _parse_hhmm(self, hhmm: str) -> tuple[int, int]:
        """Parse HH:MM string into (hour, minute)."""
        hour_str, minute_str = hhmm.split(":", 1)
        return int(hour_str), int(minute_str)

    def _market_window_for_day(self, dt_local: datetime) -> tuple[datetime, datetime]:
        """Return market open/close datetimes for a local date."""
        is_weekend = dt_local.weekday() >= 5
        if is_weekend:
            start_hhmm = self.settings.schedule.weekend_start
            end_hhmm = self.settings.schedule.weekend_end
        else:
            start_hhmm = self.settings.schedule.weekday_start
            end_hhmm = self.settings.schedule.weekday_end

        sh, sm = self._parse_hhmm(start_hhmm)
        eh, em = self._parse_hhmm(end_hhmm)
        tz = dt_local.tzinfo
        open_dt = datetime.combine(dt_local.date(), time(sh, sm), tzinfo=tz)
        close_dt = datetime.combine(dt_local.date(), time(eh, em), tzinfo=tz)
        return open_dt, close_dt

    def _is_within_market_window(self, dt_local: datetime) -> bool:
        """Whether local datetime is inside configured market window."""
        open_dt, close_dt = self._market_window_for_day(dt_local)
        return open_dt <= dt_local <= close_dt

    def _next_market_window_start(self, dt_local: datetime) -> datetime:
        """Next market window start at or after dt_local."""
        open_dt, close_dt = self._market_window_for_day(dt_local)
        if dt_local < open_dt:
            return open_dt
        if open_dt <= dt_local <= close_dt:
            return dt_local

        next_day = dt_local + timedelta(days=1)
        while True:
            open_next, _ = self._market_window_for_day(next_day)
            return open_next

    def _align_to_market_window(self, dt_local: datetime) -> datetime:
        """Align target datetime to nearest allowed market window time."""
        open_dt, close_dt = self._market_window_for_day(dt_local)
        if dt_local < open_dt:
            return open_dt
        if dt_local <= close_dt:
            return dt_local
        return self._next_market_window_start(dt_local)
    
    async def run(self) -> None:
        """Run the trading bot continuously."""
        self._running = True
        await self.initialize()
        liq_dt = self._final_liquidation_dt()
        logger.info(
            "Bot running: each cycle flattens broker, then LLM + weighted entries — "
            f"top_n={self.settings.schedule.rebalance_top_n}, "
            f"max_shorts={self.settings.schedule.rebalance_max_shorts}, "
            f"day_pattern={self.settings.schedule.rebalance_day_pattern}, "
            f"test_interval_min={self.settings.schedule.rebalance_test_interval_minutes} "
            "(if >0, overrides day_pattern)"
            + (
                f" | final_liquidation_at={liq_dt.isoformat()}"
                if liq_dt is not None
                else " | final_liquidation_at=<disabled>"
            )
        )

        # Параллельная фоновая задача — RISK WATCHER (TP + SL в одном loop).
        # Координируется с основным циклом через self._cycle_lock, поэтому
        # может запускаться независимо: critical-section всегда у одного
        # владельца за раз.
        sched = self.settings.schedule
        if bool(getattr(sched, "profit_watcher_enabled", False)):
            self._profit_watcher_task = asyncio.create_task(
                self._profit_watcher_loop(), name="risk_watcher_loop"
            )
            sl_enabled = bool(getattr(sched, "stop_loss_enabled", False))
            sl_pct = float(getattr(sched, "stop_loss_pct", 0.0) or 0.0)
            sl_min_hold = int(getattr(sched, "stop_loss_min_hold_minutes", 0))
            sl_apply_shorts = bool(getattr(sched, "stop_loss_apply_to_shorts", True))
            sl_block = (
                f"SL: enabled pct=-{sl_pct:.2f}% min_hold={sl_min_hold}min "
                f"apply_to_shorts={sl_apply_shorts}"
                if sl_enabled and sl_pct > 0
                else "SL: disabled"
            )
            logger.info(
                "Risk watcher запущен параллельно основному циклу: "
                "interval=%ss | TP: pct=+%.2f%% min_hold=%smin apply_to_shorts=%s "
                "replace_after_close=%s | %s",
                int(sched.profit_watcher_interval_seconds),
                float(sched.profit_watcher_take_profit_pct),
                int(sched.profit_watcher_min_hold_minutes),
                bool(sched.profit_watcher_apply_to_shorts),
                bool(sched.profit_watcher_replace_after_close),
                sl_block,
            )
        else:
            logger.info(
                "Risk watcher выключен (schedule.profit_watcher_enabled=false)"
            )

        # Параллельная фоновая задача — TIME CHECKER (возрастная фиксация прибыли).
        if bool(getattr(sched, "time_checker_enabled", False)):
            self._time_checker_task = asyncio.create_task(
                self._time_checker_loop(), name="time_checker_loop"
            )
            logger.info(
                "Time checker запущен: interval=%ss, max_hold=%smin",
                int(getattr(sched, "time_checker_interval_seconds", 3600)),
                int(getattr(sched, "time_checker_max_hold_minutes", 330)),
            )
        else:
            logger.info("Time checker выключен (schedule.time_checker_enabled=false)")

        while self._running:
            try:
                # 1) Жёсткий дедлайн полной ликвидации — приоритет выше окна торгов.
                if self._is_past_final_liquidation():
                    async with self._cycle_lock:
                        await self._perform_final_liquidation()
                    break

                now_local = datetime.now(tz=TZ).astimezone()
                if not self._is_within_market_window(now_local):
                    next_start = self._next_market_window_start(now_local)
                    wait_seconds = max(
                        60,
                        int((next_start - now_local).total_seconds())
                    )
                    # Если дедлайн ликвидации ближе — просыпаемся к нему, чтобы успеть продать.
                    wait_seconds = self._clamp_sleep_to_final_liquidation(wait_seconds)
                    logger.info(
                        f"Outside market window at {now_local.isoformat()}; "
                        f"waiting until {next_start.isoformat()} ({wait_seconds}s)"
                    )
                    try:
                        await asyncio.wait_for(
                            self._shutdown_event.wait(),
                            timeout=wait_seconds
                        )
                        break
                    except asyncio.TimeoutError:
                        pass
                    continue

                # Основной rebalance — под общим lock'ом, чтобы profit-watcher
                # никогда не дёрнул close_position/open во время flatten или
                # взвешенного входа.
                async with self._cycle_lock:
                    await self.run_cycle()

                # 2) После цикла снова проверяем дедлайн (мог наступить за время цикла).
                if self._is_past_final_liquidation():
                    async with self._cycle_lock:
                        await self._perform_final_liquidation()
                    break

                timeout_seconds = self._next_cycle_timeout_seconds()
                timeout_seconds = self._clamp_sleep_to_final_liquidation(timeout_seconds)
                logger.info(f"Next cycle in {timeout_seconds} seconds")
                # Wait for next cycle or shutdown
                try:
                    await asyncio.wait_for(
                        self._shutdown_event.wait(),
                        timeout=timeout_seconds
                    )
                    # If we get here, shutdown was requested
                    break
                except asyncio.TimeoutError:
                    # Normal timeout, continue to next cycle
                    pass
                    
            except Exception as e:
                logger.error(f"Error in trading cycle: {e}", exc_info=True)
                self.db.log_event(
                    "ERROR", f"Cycle error: {e}",
                    component="orchestrator"
                )
                # Wait before retrying
                await asyncio.sleep(60)
        
        await self.shutdown()

    def _clamp_sleep_to_final_liquidation(self, seconds: int) -> int:
        """
        Сжать паузу так, чтобы бот проснулся не позже дедлайна полной ликвидации.

        Возвращает не менее 30 секунд (чтобы не было busy-loop), даже если дедлайн уже близок:
        проверка `_is_past_final_liquidation` в начале следующей итерации сразу даст True и
        запустит финальную ликвидацию.
        """
        dl = self._final_liquidation_dt()
        if dl is None:
            return seconds
        now_utc = datetime.now(tz=TZ)
        secs_to_dl = (dl.astimezone(tz=TZ) - now_utc).total_seconds()
        if secs_to_dl <= 0:
            return 30
        clamped = min(seconds, int(secs_to_dl))
        if clamped < seconds:
            logger.info(
                "Сжимаем паузу до дедлайна final_liquidation_at: %s s → %s s "
                "(до дедлайна %s)",
                seconds,
                max(30, clamped),
                dl.isoformat(),
            )
        return max(30, clamped)
    
    async def shutdown(self) -> None:
        """Gracefully shutdown the bot."""
        logger.info("Shutting down trading bot...")
        
        self._running = False
        self.monitor.stop()

        # Останавливаем risk-watcher (если был запущен). Cancel + await на
        # завершение, чтобы не оставить «висящий» Task в event loop.
        if self._profit_watcher_task is not None and not self._profit_watcher_task.done():
            logger.info("Cancelling risk watcher task...")
            self._profit_watcher_task.cancel()
            try:
                await self._profit_watcher_task
            except asyncio.CancelledError:
                pass
            except Exception as e:
                logger.warning("Risk watcher task ended with error: %s", e)
            self._profit_watcher_task = None

        # Останавливаем time-checker (если был запущен).
        if self._time_checker_task is not None and not self._time_checker_task.done():
            logger.info("Cancelling time checker task...")
            self._time_checker_task.cancel()
            try:
                await self._time_checker_task
            except asyncio.CancelledError:
                pass
            except Exception as e:
                logger.warning("Time checker task ended with error: %s", e)
            self._time_checker_task = None

        # Graceful shutdown: закрыть все позиции у брокера перед выходом
        # (если включено в конфиге). Это нужно при SIGTERM в контейнере,
        # чтобы не оставлять «висящие» позиции без управления.
        if bool(getattr(self.settings.schedule, "graceful_shutdown_close_positions", False)):
            await self._graceful_shutdown_close_all()

        # Save final portfolio state
        if self.portfolio:
            self.portfolio.timestamp = datetime.now(tz=TZ)
            self.db.save_portfolio_snapshot(self.portfolio)
        
        # Close connections
        await self.executor.close()
        await self.moex_client.close()
        self.db.close()
        
        logger.info("Trading bot shutdown complete")

    async def _graceful_shutdown_close_all(self) -> None:
        """
        При graceful shutdown (SIGTERM) закрыть ВСЕ позиции у брокера.
        Не повторяем многократно как в final_liquidation — один проход,
        но с retry через _flatten_broker_positions_at_cycle_start.
        """
        logger.info(LOG_SEPARATOR)
        logger.info("GRACEFUL SHUTDOWN: closing all positions before exit...")
        logger.info(LOG_SEPARATOR)
        try:
            ok = await self._flatten_broker_positions_at_cycle_start(
                max_flatten_rounds=10,
                settle_after_parallel_sec=2.0,
                flatten_max_close_legs=30,
                log_prefix="GRACEFUL SHUTDOWN",
            )
            if ok:
                logger.info("GRACEFUL SHUTDOWN: all positions closed successfully")
            else:
                remaining = await self.executor.sync_positions_with_broker()
                tails = {t: int(q) for t, q in remaining.items() if int(q) != 0}
                logger.warning(
                    "GRACEFUL SHUTDOWN: some positions remain at broker: %s", tails
                )
        except Exception as exc:
            logger.error(
                "GRACEFUL SHUTDOWN: error closing positions: %s", exc, exc_info=True
            )
    
    def request_shutdown(self) -> None:
        """Request a graceful shutdown."""
        self._shutdown_event.set()


async def main() -> None:
    import os
    load_dotenv(dotenv_path="config/.env")
    config_path = Path(os.getenv("CONFIG_PATH", "config/settings.yaml"))
    settings = get_settings(config_path)
    setup_logging(json_logs=settings.json_logs, log_level=settings.log_level)
    logger.info(f"MOEX Trading Bot starting with config: {config_path}...")
    bot = TradingBot(config_path)
    
    def handle_graceful_shutdown_signal(sig, frame):
        logger.info(f"Received signal {sig}, requesting shutdown...")
        bot.request_shutdown()
    
    signal.signal(signal.SIGINT, handle_graceful_shutdown_signal)
    signal.signal(signal.SIGTERM, handle_graceful_shutdown_signal)
    await bot.run()


if __name__ == "__main__":
    asyncio.run(main())

