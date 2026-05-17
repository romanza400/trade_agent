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
from datetime import datetime, timezone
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
    DecisionAction,
    PortfolioState,
    Position,
    Settings,
    Trade,
    TradeStatus,
    get_settings,
)
from moex_data import DatabaseManager, MoexISSClient, OHLCVStorage
from moex_signals import TechnicalAnalyzer
from moex_agents import JudgeAgent, TechnicalSignalAgent, UniverseScreener
from moex_risk import RiskManager
from moex_execution import ExecutionAgent, PositionMonitor

logger = logging.getLogger(__name__)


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
        boosting_probas_log = {  #NEWS CHECK
            ticker: round(float(signal.proba_up), 6)  #NEWS CHECK
            for ticker, signal in sorted(boosting_signals.items())  #NEWS CHECK
        }  #NEWS CHECK
        logger.info(  #NEWS CHECK
            f"[NEWS CHECK] BOOSTING PROBAS: {json.dumps(boosting_probas_log, ensure_ascii=False)}"  #NEWS CHECK
        )  #NEWS CHECK
        
        # Fallback to technical signals if boosting not available
        if not boosting_signals:
            logger.warning("No boosting signals, falling back to technical analysis")
            signals = await self.signal_agent.generate_signals(candidates)
            decisions = self.judge.batch_decide(candidates, signals)
        else:
            # Step 5: Get current prices for LLM decisions
            logger.info("Step 3: Getting current prices...")
            tickers = [c.ticker for c in candidates if c.ticker in boosting_signals]
            current_prices = await self.moex_client.get_current_prices(tickers)
            
            # Convert Decimal prices to float for LLM
            prices_float = {k: float(v) for k, v in current_prices.items()}
            
            # Step 6: Make LLM-based trading decisions
            # BORROWED: Uses LLM decision logic from team-40-romalev
            logger.info("Step 4: Making LLM-based trading decisions...")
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
    
    async def run(self) -> None:
        """Run the trading bot continuously."""
        self._running = True
        await self.initialize()
        cycle_interval = self.settings.schedule.cycle_interval_minutes * 60
        logger.info(
            f"Bot running. Cycle interval: {self.settings.schedule.cycle_interval_minutes} minutes"
        )
        while self._running:
            try:
                await self.run_cycle()
                # Wait for next cycle or shutdown
                try:
                    await asyncio.wait_for(
                        self._shutdown_event.wait(),
                        timeout=cycle_interval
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

