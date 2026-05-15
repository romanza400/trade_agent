"""Execution Agent - places orders and manages trade lifecycle."""

import logging
from datetime import datetime
from decimal import Decimal
from typing import Optional

from moex_core import (
    DecisionAction,
    Position,
    PortfolioState,
    Settings,
    Trade,
    TradeDecision,
    TradeStatus,
    get_settings,
)
from moex_data import DatabaseManager, MoexISSClient
from moex_risk import RiskManager

logger = logging.getLogger(__name__)


class ExecutionAgent:
    """
    Execution agent for order placement and trade management.
    
    For MVP, this agent:
    - Places market orders (mocked - no real broker API)
    - Tracks position entries and exits
    - Calculates commissions
    - Updates portfolio state
    
    In Phase 2, this will integrate with a real broker API.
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
    
    async def execute_buy(
        self,
        decision: TradeDecision,
        portfolio: PortfolioState,
    ) -> Optional[Trade]:
        """
        Execute a BUY order.
        
        Args:
            decision: Trade decision with position sizing
            portfolio: Current portfolio state
            
        Returns:
            Trade object if successful, None otherwise
        """
        ticker = decision.ticker
        
        if decision.action != DecisionAction.BUY:
            logger.warning(f"execute_buy called with non-BUY decision for {ticker}")
            return None
        
        if decision.shares is None or decision.shares <= 0:
            logger.error(f"Invalid shares for {ticker}: {decision.shares}")
            return None
        
        # Get current market price
        current_price = await self.moex_client.get_current_price(ticker)
        if current_price is None:
            logger.error(f"Could not get current price for {ticker}")
            return None
        
        # Calculate trade value and commission
        shares = decision.shares
        trade_value = current_price * Decimal(shares)
        commission = self.risk_manager.calculate_commission(trade_value)
        
        # Check if we have enough cash (including commission)
        total_cost = trade_value + commission
        if portfolio.cash < total_cost:
            logger.warning(
                f"Insufficient cash for {ticker}: need {total_cost}, have {portfolio.cash}"
            )
            return None
        
        # Create trade record
        trade = Trade(
            ticker=ticker,
            action=DecisionAction.BUY,
            shares=shares,
            price=current_price,
            timestamp=datetime.now(),
            status=TradeStatus.OPEN,
            commission=commission,
        )
        
        # Save to database
        trade.id = self.db.save_trade(trade)
        
        # Log the execution
        logger.info(
            f"EXECUTED BUY: {ticker} x{shares} @ {current_price} "
            f"(value: {trade_value}, commission: {commission})"
        )
        
        # In MVP, we simulate immediate fill at current price
        # In production, we would use broker API and handle partial fills
        
        return trade
    
    async def execute_sell(
        self,
        position: Position,
        portfolio: PortfolioState,
        reason: str = "manual",
    ) -> Optional[Trade]:
        """
        Execute a SELL order to close a position.
        
        Args:
            position: Position to close
            portfolio: Current portfolio state
            reason: Exit reason (stop-loss, take-profit, time-based, manual)
            
        Returns:
            Trade object if successful, None otherwise
        """
        ticker = position.ticker
        
        # Get current market price
        current_price = await self.moex_client.get_current_price(ticker)
        if current_price is None:
            logger.error(f"Could not get current price for {ticker}")
            return None
        
        shares = position.shares
        trade_value = current_price * Decimal(shares)
        commission = self.risk_manager.calculate_commission(trade_value)
        
        # Calculate P&L
        entry_value = position.entry_price * Decimal(shares)
        # Account for both entry and exit commissions
        entry_commission = self.risk_manager.calculate_commission(entry_value)
        total_commission = entry_commission + commission
        realized_pnl = (trade_value - entry_value) - total_commission
        
        # Create trade record
        trade = Trade(
            ticker=ticker,
            action=DecisionAction.SELL,
            shares=shares,
            price=current_price,
            timestamp=datetime.now(),
            status=TradeStatus.CLOSED,
            commission=commission,
            exit_price=current_price,
            exit_time=datetime.now(),
            realized_pnl=realized_pnl,
            exit_reason=reason,
        )
        
        # Save to database
        trade.id = self.db.save_trade(trade)
        
        # Log the execution
        pnl_str = f"+{realized_pnl}" if realized_pnl > 0 else str(realized_pnl)
        logger.info(
            f"EXECUTED SELL: {ticker} x{shares} @ {current_price} "
            f"(P&L: {pnl_str}, reason: {reason})"
        )
        
        return trade
    
    def create_position(
        self,
        trade: Trade,
    ) -> Position:
        """Create a Position object from an executed BUY trade."""
        stop_loss, take_profit = self.risk_manager.calculate_position_limits(
            trade.price
        )
        
        return Position(
            ticker=trade.ticker,
            shares=trade.shares,
            entry_price=trade.price,
            entry_time=trade.timestamp,
            current_price=trade.price,
            stop_loss_price=stop_loss,
            take_profit_price=take_profit,
        )
    
    async def is_market_open(self) -> bool:
        """Check if the market is currently open for trading."""
        return await self.moex_client.is_trading_session()

