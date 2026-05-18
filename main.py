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
import signal
import sys
from datetime import datetime, time, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

LOG_SEPARATOR = "=" * 60
# Configure logging first
def setup_logging(json_logs: bool = True, log_level: str = "INFO") -> None:
    """Configure structured logging."""
    
    class JsonFormatter(logging.Formatter):
        def format(self, record):
            log_obj = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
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
from moex_signals import TechnicalAnalyzer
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
            timestamp=datetime.now(),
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
    
    async def initialize(self) -> None:
        """Initialize the bot and load state."""
        logger.info("Initializing trading bot...")
        self.portfolio = self.db.get_latest_portfolio_snapshot()
        
        if self.portfolio is None:
            logger.info("Creating new portfolio state")
            self.portfolio = PortfolioState(
                timestamp= datetime.now(timezone.utc),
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
        Run one complete trading cycle.
        
        BORROWED: Updated to use boosting model and LLM decisions from team-40-romalev.
        
        MAIN TRADING LOOP:
        1. Checks if market is open
        2. Screens universe
        3. Generates boosting signals (ML model)
        4. Makes LLM-based decisions
        5. Validates with risk manager
        6. Executes trades
        7. Checks existing positions for exits
        """
        logger.info("%s\nStarting trading cycle\n%s", LOG_SEPARATOR, LOG_SEPARATOR)
        cycle_start = datetime.now()
        # Step 1: Check market status
        # is_open = await self.executor.is_market_open()
        is_open = True # TODO temporary for testing
        if not is_open:
            logger.info("Market is closed, skipping cycle")
            return

        if self.settings.schedule.rebalance_enabled:
            await self._run_rebalance_cycle()
            return
        
        # Step 2: Check existing positions for exits
        await self._check_exits()
        
        # Step 3: Screen universe
        logger.info("Step 1: Screening universe...")
        candidates = await self.screener.screen()
        
        if not candidates:
            logger.warning("No candidates passed screening")
            return
        
        logger.info(f"Universe: {len(candidates)} candidates")
        self.db.log_universe_screen(candidates)
        
        # Step 4: Generate boosting signals (ML model)
        # BORROWED: Uses boosting model from team-40-romalev
        logger.info("Step 2: Generating boosting signals...")
        boosting_signals = await self.signal_agent.generate_boosting_signals(candidates)
        technical_signals = await self.signal_agent.generate_signals(candidates)
        logger.info("Step 3: Getting current prices (full candidate list)...")
        tickers_all = [c.ticker for c in candidates]
        current_prices = await self.moex_client.get_current_prices(tickers_all)

        # Convert Decimal prices to float for LLM
        prices_float = {k: float(v) for k, v in current_prices.items()}
        boosting_signals = _complete_boosting_for_llm(
            candidates, boosting_signals, prices_float
        )
        boosting_probas_log = {  #NEWS CHECK
            ticker: round(float(signal.proba_up), 6)  #NEWS CHECK
            for ticker, signal in sorted(boosting_signals.items())  #NEWS CHECK
        }  #NEWS CHECK
        logger.info(  #NEWS CHECK
            f"[NEWS CHECK] BOOSTING PROBAS: {json.dumps(boosting_probas_log, ensure_ascii=False)}"  #NEWS CHECK
        )  #NEWS CHECK

        # Step 6: LLM по каждому кандидату (бустинг+новости+техника внутри агента)
        logger.info("Step 4: Making LLM-based trading decisions (full universe)...")
        imoex_context = await self.moex_client.get_imoex_market_context()  #NEWS CHECK
        if imoex_context:  #NEWS CHECK
            logger.info(  #NEWS CHECK
                f"[NEWS CHECK] IMOEX CONTEXT: {json.dumps(imoex_context, ensure_ascii=False)}"  #NEWS CHECK
            )  #NEWS CHECK
        decisions = self.judge.batch_decide_with_llm(
            candidates=candidates,
            boosting_signals=boosting_signals,
            current_prices=prices_float,
            cash_rub=float(self.portfolio.cash),
            open_positions=len(self.portfolio.positions),
            market_context=imoex_context,
            technical_signals=technical_signals,
        )
        
        # Step 7: Filter for actionable decisions (BUY and SELL)
        buy_decisions = [d for d in decisions if d.action == DecisionAction.BUY]
        sell_decisions = [d for d in decisions if d.action == DecisionAction.SELL]
        
        if not buy_decisions:
            logger.info("No BUY decisions in this cycle")
        else:
            ranked_buy_decisions = []
            for decision in buy_decisions:
                signal = boosting_signals.get(decision.ticker) if boosting_signals else None
                proba_up = float(getattr(signal, "proba_up", 0.5))
                ml_buy = max(0.0, (proba_up - 0.5) * 2.0)
                conf = max(0.0, min(1.0, float(decision.confidence)))
                score_buy = 0.6 * conf + 0.4 * ml_buy
                ranked_buy_decisions.append((score_buy, conf, ml_buy, proba_up, decision))
            
            ranked_buy_decisions.sort(key=lambda x: x[0], reverse=True)
            buy_decisions = [item[4] for item in ranked_buy_decisions]
            
            logger.info(f"{len(buy_decisions)} BUY decisions to validate (ranked)")
            for rank, (score_buy, conf, ml_buy, proba_up, decision) in enumerate(
                ranked_buy_decisions, start=1
            ):
                logger.info(
                    f"BUY rank #{rank} {decision.ticker}: "
                    f"score={score_buy:.4f} (conf={conf:.4f}, ml_buy={ml_buy:.4f}, proba_up={proba_up:.4f})"
                )
        
        if not sell_decisions:
            logger.info("No SELL decisions in this cycle")
        else:
            ranked_sell_decisions = []
            for decision in sell_decisions:
                signal = boosting_signals.get(decision.ticker) if boosting_signals else None
                proba_up = float(getattr(signal, "proba_up", 0.5))
                ml_sell = max(0.0, (0.5 - proba_up) * 2.0)
                conf = max(0.0, min(1.0, float(decision.confidence)))
                score_sell = 0.6 * conf + 0.4 * ml_sell
                ranked_sell_decisions.append((score_sell, conf, ml_sell, proba_up, decision))
            
            ranked_sell_decisions.sort(key=lambda x: x[0], reverse=True)
            sell_decisions = [item[4] for item in ranked_sell_decisions]
            
            logger.info(f"{len(sell_decisions)} SELL decisions to validate (ranked)")
            for rank, (score_sell, conf, ml_sell, proba_up, decision) in enumerate(
                ranked_sell_decisions, start=1
            ):
                logger.info(
                    f"SELL rank #{rank} {decision.ticker}: "
                    f"score={score_sell:.4f} (conf={conf:.4f}, ml_sell={ml_sell:.4f}, proba_up={proba_up:.4f})"
                )
        
        # Step 8: Validate and execute trades
        for decision in buy_decisions:
            await self._process_buy_decision(decision)
        
        for decision in sell_decisions:
            await self._process_sell_decision(decision)
        
        # Step 9: Update portfolio snapshot
        self.portfolio.timestamp = datetime.now()
        
        # Update peak equity if current equity is higher
        if self.portfolio.total_equity > self.portfolio.peak_equity:
            self.portfolio.peak_equity = self.portfolio.total_equity
        
        self.db.save_portfolio_snapshot(self.portfolio)
        
        # Log cycle summary
        cycle_duration = (datetime.now() - cycle_start).total_seconds()
        logger.info(
            f"Cycle complete in {cycle_duration:.1f}s | "
            f"Equity: {self.portfolio.total_equity} | "
            f"Cash: {self.portfolio.cash} | "
            f"Positions: {len(self.portfolio.positions)} | "
            f"Drawdown: {self.portfolio.drawdown_pct:.2f}%"
        )
    
    async def _process_buy_decision(self, decision) -> None:
        """Process a BUY decision through risk validation and execution."""
        ticker = decision.ticker
        existing = next((p for p in self.portfolio.positions if p.ticker == ticker), None)
        if existing is not None and existing.shares < 0:
            # BUY signal on an open short: cover short first.
            trade = await self.executor.close_position(
                existing, self.portfolio, reason="model-buy-signal"
            )
            if trade:
                self.portfolio.positions = [
                    p for p in self.portfolio.positions if p.ticker != existing.ticker
                ]
                self.portfolio.cash -= (trade.price * trade.shares + trade.commission)
                logger.info(
                    f"Closed short by BUY decision: {existing.ticker} x{trade.shares} @ {trade.price}"
                )
            return
        
        # Get current price and lot size
        current_price = await self.moex_client.get_current_price(ticker)
        if current_price is None:
            logger.warning(f"Could not get price for {ticker}")
            return
        
        sec_info = await self.moex_client.get_security_info(ticker)
        lot_size = sec_info.get("lot_size", 1) if sec_info else 1
        # Validate with risk manager
        validation = self.risk_manager.validate_trade(
            decision, self.portfolio, current_price, lot_size
        )
        
        if not validation.approved:
            logger.info(f"Risk rejected {ticker}: {validation.reason}")
            self.db.log_event(
                "INFO", f"Trade rejected: {validation.reason}",
                component="risk_manager",
                data={"ticker": ticker, "reason": validation.reason}
            )
            return
        
        # Update decision with position sizing
        decision.position_size_rub = validation.position_size_rub
        decision.shares = validation.shares
        
        # Log the decision
        self.db.log_decision(decision)
        
        # Execute the trade
        trade = await self.executor.execute_buy(decision, self.portfolio)
        
        if trade:
            # Create position and update portfolio
            position = self.executor.create_position(trade)
            self.portfolio.positions.append(position)
            self.portfolio.cash -= (trade.price * trade.shares + trade.commission)
            
            logger.info(
                f"Opened position: {ticker} x{trade.shares} @ {trade.price}"
            )
    
    async def _process_sell_decision(self, decision) -> None:
        """Process a SELL decision: close long if exists, else open short."""
        ticker = decision.ticker
        position = next((p for p in self.portfolio.positions if p.ticker == ticker), None)
        
        if position is not None:
            if position.shares < 0:
                logger.info(f"SELL decision for {ticker} skipped: short already open")
                return
            trade = await self.executor.close_position(
                position, self.portfolio, reason="model-sell-signal"
            )
            if trade:
                self.portfolio.positions = [
                    p for p in self.portfolio.positions if p.ticker != position.ticker
                ]
                self.portfolio.cash += (trade.price * trade.shares - trade.commission)
                logger.info(
                    f"Closed long by SELL decision: {position.ticker} x{trade.shares} @ {trade.price}"
                )
            return

        # No position yet -> try to open short.
        current_price = await self.moex_client.get_current_price(ticker)
        if current_price is None:
            logger.warning(f"Could not get price for {ticker}")
            return
        sec_info = await self.moex_client.get_security_info(ticker)
        lot_size = sec_info.get("lot_size", 1) if sec_info else 1
        validation = self.risk_manager.validate_trade(
            decision, self.portfolio, current_price, lot_size
        )
        if not validation.approved:
            logger.info(f"Risk rejected short {ticker}: {validation.reason}")
            self.db.log_event(
                "INFO", f"Short rejected: {validation.reason}",
                component="risk_manager",
                data={"ticker": ticker, "reason": validation.reason}
            )
            return
        decision.position_size_rub = validation.position_size_rub
        decision.shares = validation.shares
        self.db.log_decision(decision)
        trade = await self.executor.execute_short(decision, self.portfolio)
        if trade:
            short_position = self.executor.create_position(trade)
            self.portfolio.positions.append(short_position)
            self.portfolio.cash += (trade.price * trade.shares - trade.commission)
            logger.info(
                f"Opened short position: {ticker} x{trade.shares} @ {trade.price}"
            )
    
    async def _check_exits(self) -> None:
        """Check existing positions for exit conditions."""
        if not self.portfolio.positions:
            return
        logger.info(f"Checking {len(self.portfolio.positions)} positions for exits...")
        
        exits = await self.monitor.single_check(self.portfolio) # TODO review this logic thoroughly
        
        for position, signal in exits:
            trade = await self.executor.close_position(
                position, self.portfolio, reason=signal.exit_type
            )
            if trade:
                # Update portfolio
                self.portfolio.positions = [
                    p for p in self.portfolio.positions if p.ticker != position.ticker
                ]
                if position.shares > 0:
                    self.portfolio.cash += (trade.price * trade.shares - trade.commission)
                else:
                    self.portfolio.cash -= (trade.price * trade.shares + trade.commission)
                logger.info(
                    f"Closed position: {position.ticker} | "
                    f"P&L: {trade.realized_pnl} | Reason: {signal.exit_type}"
                )

    @staticmethod
    def _rebalance_ranked_item_as_buy(
        item: tuple[float, str, float, float, TradeDecision],
        *,
        old_short_score: float,
    ) -> tuple[float, str, float, float, TradeDecision]:
        """Build ranked tuple as BUY with hybrid score recomputed for long side."""
        _score_sell, _action, conf, proba_up, decision = item
        ml_strength = max(0.0, (proba_up - 0.5) * 2.0)
        new_score = 0.6 * conf + 0.4 * ml_strength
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

    async def _run_rebalance_cycle(self) -> None:
        """
        Rebalance mode:
        1) Flatten broker positions at cycle start.
        2) Build ranked BUY/SELL candidates.
        3) Open weighted top-N positions with max short cap.
        """
        logger.info("Rebalance mode enabled: flatten -> rank -> allocate")
        rebalance_cycle_id = datetime.now(timezone.utc).isoformat()
        logger.info(
            "REBALANCE_FULL_CYCLE cycle_id=%s — полный прогон: flatten→скринер→бустинг→"
            "LLM по каждому кандидату→ранг; synthetic_long=%s",
            rebalance_cycle_id,
            bool(self.settings.schedule.rebalance_allow_promoted_long),
        )
        await self._flatten_broker_positions_at_cycle_start()
        # Синхронизация cash с брокером после flatten; расчёт долей — после полного анализа ниже.
        await self._get_rebalance_allocatable_cash()

        logger.info("Rebalance step 1: Screening universe...")
        candidates = await self.screener.screen()
        if not candidates:
            logger.warning("No candidates passed screening in rebalance cycle")
            return
        logger.info(f"Universe: {len(candidates)} candidates")
        self.db.log_universe_screen(candidates)

        logger.info("Rebalance step 2: Generating boosting signals...")
        boosting_signals = await self.signal_agent.generate_boosting_signals(candidates)
        technical_signals = await self.signal_agent.generate_signals(candidates)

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
            f"[NEWS CHECK] BOOSTING PROBAS: {json.dumps(boosting_probas_log, ensure_ascii=False)}"
        )

        imoex_context = await self.moex_client.get_imoex_market_context()
        if imoex_context:
            logger.info(
                f"[NEWS CHECK] IMOEX CONTEXT: {json.dumps(imoex_context, ensure_ascii=False)}"
            )
        decisions = self.judge.batch_decide_with_llm(
            candidates=candidates,
            boosting_signals=boosting_signals,
            current_prices=prices_float,
            cash_rub=float(self.portfolio.cash),
            open_positions=len(self.portfolio.positions),
            market_context=imoex_context,
            technical_signals=technical_signals,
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
            if decision.action == DecisionAction.BUY:
                ml_strength = max(0.0, (proba_up - 0.5) * 2.0)
            else:
                ml_strength = max(0.0, (0.5 - proba_up) * 2.0)
            score = 0.6 * conf + 0.4 * ml_strength
            ranked_items.append((score, decision.action.value, conf, proba_up, decision))

        ranked_items.sort(key=lambda item: item[0], reverse=True)
        if not ranked_items:
            logger.info("No actionable decisions in rebalance cycle")
            return

        # Always exactly 3 positions; top BUY first (including promoted weakest shorts if no LLM longs).
        buy_ranked = [item for item in ranked_items if item[1] == DecisionAction.BUY.value]
        sell_ranked = [item for item in ranked_items if item[1] == DecisionAction.SELL.value]
        target_positions = 3
        max_shorts = max(0, int(self.settings.schedule.rebalance_max_shorts))

        buy_ranked, sell_ranked = self._rebalance_promote_weakest_shorts_to_buys(
            buy_ranked, sell_ranked, target_positions, max_shorts
        )

        selected: list[tuple[float, str, float, float, object]] = []
        shorts_selected = 0

        # Prefer longs first.
        for item in buy_ranked:
            selected.append(item)
            if len(selected) >= target_positions:
                break

        # If not enough longs, optionally add short(s) up to max_shorts.
        if len(selected) < target_positions and max_shorts > 0:
            for item in sell_ranked:
                if shorts_selected >= max_shorts:
                    break
                selected.append(item)
                shorts_selected += 1
                if len(selected) >= target_positions:
                    break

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
            logger.info(
                f"REBALANCE rank #{rank} {decision.ticker}: action={action} "
                f"score={score:.4f} conf={conf:.4f} proba_up={proba_up:.4f}"
            )

        # Refresh broker cash before each leg so margin/commission matches Arenago after prior fills.
        for leg_idx, (score, action, _conf, _proba_up, decision) in enumerate(selected):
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

        self.portfolio.timestamp = datetime.now()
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

    async def _flatten_broker_positions_at_cycle_start(self) -> None:
        """Fetch broker positions and close everything at cycle start."""
        logger.info("Rebalance step 0: Fetching broker positions for full flatten")
        broker_positions = await self.executor.sync_positions_with_broker()
        non_zero_positions = {
            ticker: int(qty) for ticker, qty in broker_positions.items() if int(qty) != 0
        }
        if not non_zero_positions:
            logger.info("No broker positions to flatten")
            self.portfolio.positions = []
            return

        logger.info(f"Flattening {len(non_zero_positions)} broker positions at cycle start")
        now_utc = datetime.now(timezone.utc)
        for ticker, qty in non_zero_positions.items():
            current_price = await self.moex_client.get_current_price(ticker)
            if current_price is None:
                logger.warning(f"Skip flatten for {ticker}: no current price")
                continue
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
                reason="rebalance-flatten-start",
            )
            if not trade:
                logger.warning(f"Failed to flatten {ticker} x{qty}")
                continue
            if qty > 0:
                self.portfolio.cash += (trade.price * trade.shares - trade.commission)
            else:
                self.portfolio.cash -= (trade.price * trade.shares + trade.commission)
            logger.info(f"Flattened {ticker} x{qty} at cycle start")

        # Re-sync local state with broker after flatten attempt.
        refreshed_positions = await self.executor.sync_positions_with_broker()
        self.portfolio.positions = []
        for ticker, qty in refreshed_positions.items():
            shares = int(qty)
            if shares == 0:
                continue
            current_price = await self.moex_client.get_current_price(ticker)
            if current_price is None:
                continue
            self.portfolio.positions.append(
                Position(
                    ticker=ticker,
                    shares=shares,
                    entry_price=current_price,
                    entry_time=now_utc,
                    current_price=current_price,
                    stop_loss_price=current_price,
                    take_profit_price=current_price,
                )
            )
        if self.portfolio.positions:
            logger.warning(
                f"After flatten, {len(self.portfolio.positions)} positions still open at broker"
            )

    async def _open_weighted_position(self, decision, target_rub: Decimal) -> None:
        """Open weighted long/short position by target notional."""
        ticker = decision.ticker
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
            position = self.executor.create_position(trade)
            self.portfolio.positions.append(position)
            self.portfolio.cash += (trade.price * trade.shares - trade.commission)
            logger.info(
                f"Opened weighted short: {ticker} x{trade.shares} @ {trade.price} "
                f"(target={target_rub})"
            )
            return

        trade = await self.executor.execute_buy(decision, self.portfolio)
        if not trade:
            return
        position = self.executor.create_position(trade)
        self.portfolio.positions.append(position)
        self.portfolio.cash -= (trade.price * trade.shares + trade.commission)
        logger.info(
            f"Opened weighted long: {ticker} x{trade.shares} @ {trade.price} "
            f"(target={target_rub})"
        )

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

    def _next_cycle_timeout_seconds(self) -> int:
        """Compute delay before the next cycle."""
        if not self.settings.schedule.rebalance_enabled:
            return max(60, int(self.settings.schedule.cycle_interval_minutes * 60))

        now_local = datetime.now().astimezone()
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
        if self.settings.schedule.rebalance_enabled:
            logger.info(
                "Bot running in rebalance mode: flatten on cycle start, "
                "target_positions=3 (BUY first, then up to max_shorts SELL), "
                f"max_shorts={self.settings.schedule.rebalance_max_shorts}, "
                f"day_pattern={self.settings.schedule.rebalance_day_pattern}, "
                f"test_interval_min={self.settings.schedule.rebalance_test_interval_minutes}"
            )
        else:
            logger.info(
                f"Bot running. Cycle interval: {self.settings.schedule.cycle_interval_minutes} minutes"
            )
        while self._running:
            try:
                if self.settings.schedule.rebalance_enabled:
                    now_local = datetime.now().astimezone()
                    if not self._is_within_market_window(now_local):
                        next_start = self._next_market_window_start(now_local)
                        wait_seconds = max(
                            60,
                            int((next_start - now_local).total_seconds())
                        )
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

                await self.run_cycle()
                timeout_seconds = self._next_cycle_timeout_seconds()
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
    
    async def shutdown(self) -> None:
        """Gracefully shutdown the bot."""
        logger.info("Shutting down trading bot...")
        
        self._running = False
        self.monitor.stop()
        
        # Save final portfolio state
        if self.portfolio:
            self.portfolio.timestamp = datetime.now()
            self.db.save_portfolio_snapshot(self.portfolio)
        
        # Close connections
        await self.executor.close()
        await self.moex_client.close()
        self.db.close()
        
        logger.info("Trading bot shutdown complete")
    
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

