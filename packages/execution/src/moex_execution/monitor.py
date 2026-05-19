"""Position Monitor - monitors open positions for exit conditions."""

import asyncio
import logging
import os
from datetime import datetime
from decimal import Decimal
from typing import Optional
from zoneinfo import ZoneInfo

from moex_core import PortfolioState, Position, Settings, get_settings
from moex_data import DatabaseManager, MoexISSClient
from moex_risk import RiskManager

logger = logging.getLogger(__name__)
TZ = ZoneInfo(os.environ.get("TZ", "UTC"))

class PositionMonitor:
    """
    Monitors open positions for exit conditions.
    
    Polls current prices at configured interval and checks:
    - Stop-loss conditions
    - Take-profit conditions
    - Time-based exit conditions
    """
    
    def __init__(
        self,
        moex_client: MoexISSClient,
        db: DatabaseManager,
        risk_manager: RiskManager,
        settings: Optional[Settings] = None,
    ):
        self.moex_client = moex_client
        self.db = db
        self.risk_manager = risk_manager
        self.settings = settings or get_settings()
        self._running = False
        self._task: Optional[asyncio.Task] = None
    
    async def start(
        self,
        portfolio: PortfolioState,
        on_exit: callable,
    ) -> None:
        """
        Start monitoring positions.
        
        Args:
            portfolio: Portfolio state to monitor
            on_exit: Callback function(position, exit_signal) when exit triggered
        """
        self._running = True
        poll_interval = self.settings.schedule.poll_interval_seconds
        
        logger.info(f"Starting position monitor (poll interval: {poll_interval}s)")
        
        while self._running:
            try:
                await self._check_positions(portfolio, on_exit)
                await asyncio.sleep(poll_interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in position monitor: {e}")
                await asyncio.sleep(poll_interval)
    
    def stop(self) -> None:
        """Stop monitoring positions."""
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()
    
    async def _check_positions(
        self,
        portfolio: PortfolioState,
        on_exit: callable,
    ) -> None:
        """Check all positions for exit conditions."""
        if not portfolio.positions:
            return
        
        # Get current prices for all positions
        tickers = [p.ticker for p in portfolio.positions]
        current_prices = await self.moex_client.get_current_prices(tickers)
        
        if not current_prices:
            logger.warning("Could not fetch current prices")
            return
        
        # Calculate position hours
        now = datetime.now(tz=TZ)
        position_hours = {
            p.ticker: (now - p.entry_time).total_seconds() / 3600
            for p in portfolio.positions
        }
        
        # Check for exits
        exit_signals = self.risk_manager.check_exits(
            portfolio, current_prices, position_hours
        )
        
        # Trigger exit callbacks
        for signal in exit_signals:
            position = next(
                (p for p in portfolio.positions if p.ticker == signal.ticker),
                None
            )
            if position:
                logger.info(f"Exit signal for {signal.ticker}: {signal.reason}")
                await on_exit(position, signal)
    
    async def single_check(
        self,
        portfolio: PortfolioState,
    ) -> list:
        """
        Perform a single check of all positions.
        
        Returns:
            List of (position, exit_signal) tuples for positions needing exit
        """
        from moex_risk.manager import ExitSignal
        
        if not portfolio.positions:
            return []
        
        # Get current prices
        tickers = [p.ticker for p in portfolio.positions]
        current_prices = await self.moex_client.get_current_prices(tickers)
        
        if not current_prices:
            return []
        
        # Calculate position hours
        now = datetime.now(tz=TZ)
        position_hours = {
            p.ticker: (now - p.entry_time).total_seconds() / 3600
            for p in portfolio.positions
        }
        
        # Check for exits
        exit_signals = self.risk_manager.check_exits(
            portfolio, current_prices, position_hours
        )
        
        results = []
        for signal in exit_signals:
            position = next(
                (p for p in portfolio.positions if p.ticker == signal.ticker),
                None
            )
            if position:
                results.append((position, signal))
        
        return results
    
    async def update_position_prices(
        self,
        portfolio: PortfolioState,
    ) -> None:
        """Update all position prices with current market data."""
        if not portfolio.positions:
            return
        
        tickers = [p.ticker for p in portfolio.positions]
        current_prices = await self.moex_client.get_current_prices(tickers)
        
        for pos in portfolio.positions:
            if pos.ticker in current_prices:
                pos.current_price = current_prices[pos.ticker]

