"""Execution Agent - places orders and manages trade lifecycle."""

import asyncio
import logging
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

from .broker import (
    BaseBroker,
    OrderSide,
    create_broker,
)

logger = logging.getLogger(__name__)


class ExecutionAgent:
    """
    Execution agent for order placement and trade management.

    Supports multiple broker backends:
    - Paper trading: Simulates orders with real MOEX prices
    - Arenago: Test environment trading via Arenago API

    Usage:
        # Paper trading
        agent = ExecutionAgent(moex_client, db, risk_manager, broker_type="paper")

        # Arenago test trading (requires ARENAGO_API_TOKEN env var)
        agent = ExecutionAgent(
            moex_client, db, risk_manager, broker_type="arenago"
        )
    """

    def __init__(
        self,
        moex_client: MoexISSClient,
        db: DatabaseManager,
        risk_manager: RiskManager,
        settings: Optional[Settings] = None,
        broker_type: str = "paper",
        broker: Optional[BaseBroker] = None,
    ):
        self.moex_client = moex_client
        self.db = db
        self.risk_manager = risk_manager
        self.settings = settings or get_settings()

        # Initialize broker
        if broker is not None:
            self._broker = broker
        else:
            # Pass portfolio_name for Arenago broker
            broker_kwargs = {
                "commission_rate": float(self.settings.trading.commission_rate),
            }
            if broker_type == "arenago":
                broker_kwargs["portfolio_name"] = self.settings.broker.portfolio_name
            
            self._broker = create_broker(
                broker_type=broker_type,
                moex_client=moex_client,
                **broker_kwargs,
            )

        logger.info(
            f"ExecutionAgent initialized with {type(self._broker).__name__}"
        )

    @property
    def broker(self) -> BaseBroker:
        """Get the broker instance."""
        return self._broker

    async def execute_buy(
        self,
        decision: TradeDecision,
        portfolio: PortfolioState,
    ) -> Optional[Trade]:
        """
        Execute a BUY order via broker.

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

        shares = decision.shares

        # Get current price for pre-trade validation
        current_price = await self.moex_client.get_current_price(ticker)
        if current_price is None:
            logger.error(f"Could not get current price for {ticker}")
            return None

        # Estimate trade value and check cash
        estimated_value = current_price * Decimal(shares)
        estimated_commission = self.risk_manager.calculate_commission(
            estimated_value
        )
        total_estimated_cost = estimated_value + estimated_commission

        if portfolio.cash < total_estimated_cost:
            logger.warning(
                f"Insufficient cash for {ticker}: need ~{total_estimated_cost}, have {portfolio.cash}"
            )
            return None

        # Check if market is open
        if not await self._broker.is_market_open():
            logger.warning(f"Market is closed, cannot execute buy for {ticker}")
            return None

        # Place order via broker
        logger.info(f"Placing BUY order: {ticker} x{shares}")
        result = await self._broker.place_market_order(
            ticker=ticker,
            side=OrderSide.BUY,
            shares=shares,
        )

        if not result.is_filled:
            logger.error(
                f"BUY order failed for {ticker}: {result.status.value} - {result.message}"
            )
            return None

        # Create trade record from execution result
        trade = Trade(
            ticker=ticker,
            action=DecisionAction.BUY,
            shares=result.filled_shares,
            price=result.average_price,
            timestamp=result.timestamp,
            status=TradeStatus.OPEN,
            commission=result.commission,
            order_id=result.order_id,
        )
        trade.id = self.db.save_trade(trade)

        logger.info(
            f"EXECUTED BUY: {ticker} x{result.filled_shares} @ {result.average_price} "
            f"(value: {result.total_value}, commission: {result.commission}, "
            f"order_id: {result.order_id})"
        )

        return trade

    async def execute_short(
        self,
        decision: TradeDecision,
        portfolio: PortfolioState,
    ) -> Optional[Trade]:
        """
        Execute a SELL order to open a short position.
        """
        ticker = decision.ticker
        if decision.action != DecisionAction.SELL:
            logger.warning(f"execute_short called with non-SELL decision for {ticker}")
            return None
        if decision.shares is None or decision.shares <= 0:
            logger.error(f"Invalid shares for short {ticker}: {decision.shares}")
            return None
        shares = decision.shares

        if not await self._broker.is_market_open():
            logger.warning(f"Market is closed, cannot execute short for {ticker}")
            return None

        logger.info(f"Placing SHORT SELL order: {ticker} x{shares}")
        result = await self._broker.place_market_order(
            ticker=ticker,
            side=OrderSide.SELL,
            shares=shares,
        )
        if not result.is_filled:
            logger.error(
                f"SHORT SELL failed for {ticker}: {result.status.value} - {result.message}"
            )
            return None

        trade = Trade(
            ticker=ticker,
            action=DecisionAction.SELL,
            shares=result.filled_shares,
            price=result.average_price,
            timestamp=result.timestamp,
            status=TradeStatus.OPEN,
            commission=result.commission,
            order_id=result.order_id,
        )
        trade.id = self.db.save_trade(trade)
        logger.info(
            f"EXECUTED SHORT SELL: {ticker} x{result.filled_shares} @ {result.average_price} "
            f"(value: {result.total_value}, commission: {result.commission}, "
            f"order_id: {result.order_id})"
        )
        return trade

    async def close_position(
        self,
        position: Position,
        portfolio: PortfolioState,
        reason: str = "manual",
        *,
        max_close_legs: int = 25,
        leg_pause_seconds: float = 0.5,
    ) -> Optional[Trade]:
        """
        Close an existing position (long via SELL, short via BUY-to-cover).

        По умолчанию — несколько попыток по факту остатка на брокере.
        Для flatten задавайте ``max_close_legs=1``: один рыночный объём на тикер за вызов
        (дожим делает внешний цикл по раундам / параллельный flatten в main).
        """
        ticker = position.ticker
        close_action: Optional[DecisionAction] = None
        last_trade: Optional[Trade] = None

        if not await self._broker.is_market_open():
            logger.warning(f"Market is closed, cannot close position for {ticker}")
            return None

        for leg in range(max(1, max_close_legs)):
            broker_snap = await self._broker.get_positions()
            q = broker_snap.get(ticker)
            if q is None or int(q) == 0:
                if leg == 0:
                    logger.info(f"No broker position for {ticker}, skip close")
                break
            q = int(q)
            shares = abs(q)
            side = OrderSide.SELL if q > 0 else OrderSide.BUY
            close_action = (
                DecisionAction.SELL if side == OrderSide.SELL else DecisionAction.BUY
            )

            logger.info(
                f"Placing CLOSE order (leg {leg + 1}/{max_close_legs}): {ticker} "
                f"x{shares} side={side.value.upper()} (reason: {reason})"
            )
            result = await self._broker.place_market_order(
                ticker=ticker,
                side=side,
                shares=shares,
                closing_position=True,
            )
            if not result.is_filled or result.filled_shares <= 0:
                logger.error(
                    f"Close order failed for {ticker}: {result.status.value} - {result.message}"
                )
                break

            entry_value = position.entry_price * Decimal(shares)
            exit_value = result.average_price * Decimal(result.filled_shares)
            entry_commission = self.risk_manager.calculate_commission(entry_value)
            total_commission = entry_commission + result.commission
            if q > 0:
                realized_pnl = (exit_value - entry_value) - total_commission
            else:
                realized_pnl = (entry_value - exit_value) - total_commission

            trade = Trade(
                ticker=ticker,
                action=close_action,
                shares=result.filled_shares,
                price=result.average_price,
                timestamp=result.timestamp,
                status=TradeStatus.CLOSED,
                commission=result.commission,
                order_id=result.order_id,
                exit_price=result.average_price,
                exit_time=result.timestamp,
                realized_pnl=realized_pnl,
                exit_reason=reason,
            )
            trade.id = self.db.save_trade(trade)
            last_trade = trade

            pnl_str = f"+{realized_pnl:.2f}" if realized_pnl > 0 else f"{realized_pnl:.2f}"
            logger.info(
                f"CLOSED LEG: {ticker} x{result.filled_shares} @ {result.average_price} "
                f"(P&L: {pnl_str}, reason: {reason}, order_id: {result.order_id})"
            )

            if leg_pause_seconds > 0:
                await asyncio.sleep(leg_pause_seconds)

        if last_trade is not None:
            logger.info(
                f"CLOSED POSITION DONE: {ticker} last leg x{last_trade.shares} "
                f"(reason: {reason})"
            )
        return last_trade

    async def execute_sell(
        self,
        position: Position,
        portfolio: PortfolioState,
        reason: str = "manual",
    ) -> Optional[Trade]:
        """
        Execute a SELL order to close a position via broker.

        Args:
            position: Position to close
            portfolio: Current portfolio state
            reason: Exit reason (stop-loss, take-profit, time-based, manual)

        Returns:
            Trade object if successful, None otherwise
        """
        return await self.close_position(position, portfolio, reason=reason)

    def create_position(
        self,
        trade: Trade,
    ) -> Position:
        """Create a Position object from an executed opening trade."""
        is_short = trade.action == DecisionAction.SELL
        stop_loss, take_profit = self.risk_manager.calculate_position_limits(
            trade.price,
            is_short=is_short,
        )
        signed_shares = -trade.shares if is_short else trade.shares
        return Position(
            ticker=trade.ticker,
            shares=signed_shares,
            entry_price=trade.price,
            entry_time=trade.timestamp,
            current_price=trade.price,
            stop_loss_price=stop_loss,
            take_profit_price=take_profit,
        )

    async def is_market_open(self) -> bool:
        """Check if the market is currently open for trading."""
        return await self._broker.is_market_open()

    async def sync_positions_with_broker(self) -> dict[str, int]:
        """
        Sync positions with broker.

        Returns:
            Dict of ticker -> shares from broker
        """
        return await self._broker.get_positions()
    
    async def get_broker_trades_today(self) -> list[dict]:
        """
        Get today's trades from broker.
        
        Useful for logging and reconciliation with Arenago.
        
        Returns:
            List of trade dictionaries
        """
        return await self._broker.get_trades_today()
    
    async def get_broker_portfolio(self) -> dict:
        """
        Get full portfolio state from broker.
        
        Returns:
            Portfolio dict with positions, trades, etc.
        """
        return await self._broker.get_portfolio()

    async def get_broker_available_cash(self) -> Optional[Decimal]:
        """Get available cash reported by broker API."""
        return await self._broker.get_available_cash()

    async def close(self) -> None:
        """Close broker connection."""
        await self._broker.close()
