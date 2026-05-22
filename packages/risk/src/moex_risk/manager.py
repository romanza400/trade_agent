"""Risk Manager - enforces position sizing, limits, and risk controls."""

import logging
from decimal import Decimal
from typing import Optional

from moex_core import (
    CORRELATED_GROUPS,
    TICKER_SECTORS,
    DecisionAction,
    PortfolioState,
    Position,
    Settings,
    TradeDecision,
    get_settings,
)

logger = logging.getLogger(__name__)


class RiskValidationResult:
    """Result of risk validation."""
    
    def __init__(
        self,
        approved: bool,
        position_size_rub: Optional[Decimal] = None,
        shares: Optional[int] = None,
        reason: Optional[str] = None,
    ):
        self.approved = approved
        self.position_size_rub = position_size_rub
        self.shares = shares
        self.reason = reason
    
    def __repr__(self) -> str:
        return f"RiskValidationResult(approved={self.approved}, reason={self.reason})"


class ExitSignal:
    """Signal to exit a position."""
    
    def __init__(
        self,
        ticker: str,
        reason: str,
        exit_type: str,  # stop-loss, take-profit, time-based, max-drawdown
    ):
        self.ticker = ticker
        self.reason = reason
        self.exit_type = exit_type


class RiskManager:
    """
    Algorithmic risk manager (never LLM-based).
    
    Enforces:
    - Position sizing (fixed 100k RUB per position for MVP)
    - Stop-loss (2% below entry)
    - Take-profit (6% above entry)
    - Max portfolio drawdown (10% from peak)
    - Sector concentration (max 40% in one sector)
    - Correlation limit (max 3 positions in correlated groups)
    """
    
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
    
    def validate_trade(
        self,
        decision: TradeDecision,
        portfolio: PortfolioState,
        current_price: Decimal,
        lot_size: int = 1,
    ) -> RiskValidationResult:
        """
        Validate a proposed trade against risk rules.
        
        Args:
            decision: Trade decision from Judge Agent
            portfolio: Current portfolio state
            current_price: Current market price
            lot_size: Lot size for the security
            
        Returns:
            RiskValidationResult with approval status and sizing
        """
        ticker = decision.ticker
        
        # Validate only actionable entries (BUY/SELL). HOLD is non-actionable.
        if decision.action not in {DecisionAction.BUY, DecisionAction.SELL}:
            return RiskValidationResult(approved=True, reason="Non-actionable decision")
        
        # Check if we already have a position
        existing = next((p for p in portfolio.positions if p.ticker == ticker), None)
        if existing:
            return RiskValidationResult(
                approved=False,
                reason=f"Already holding position in {ticker}"
            )

        # Limit number of simultaneously open short positions.
        if decision.action == DecisionAction.SELL:
            open_shorts = sum(1 for p in portfolio.positions if p.shares < 0)
            if open_shorts >= self.settings.risk.max_open_shorts:
                return RiskValidationResult(
                    approved=False,
                    reason=(
                        f"Max open shorts ({self.settings.risk.max_open_shorts}) reached"
                    ),
                )
        
        # Check max positions
        if len(portfolio.positions) >= self.settings.trading.max_positions:
            return RiskValidationResult(
                approved=False,
                reason=f"Max positions ({self.settings.trading.max_positions}) reached"
            )
        
        # Check portfolio drawdown
        if portfolio.drawdown_pct >= self.settings.risk.max_drawdown_pct:
            return RiskValidationResult(
                approved=False,
                reason=f"Portfolio drawdown ({portfolio.drawdown_pct:.1f}%) exceeds max ({self.settings.risk.max_drawdown_pct}%)"
            )
        
        # Check available cash for long entries.
        position_size = self.settings.trading.position_size
        if decision.action == DecisionAction.BUY and portfolio.cash < position_size:
            return RiskValidationResult(
                approved=False,
                reason=f"Insufficient cash ({portfolio.cash} < {position_size})"
            )
        
        # Check sector concentration
        sector = TICKER_SECTORS.get(ticker)
        if sector:
            sector_exposure = portfolio.positions_by_sector.get(sector, Decimal("0"))
            new_sector_exposure = sector_exposure + position_size
            max_sector_value = portfolio.total_equity * Decimal(str(self.settings.risk.max_sector_concentration_pct / 100))
            
            if new_sector_exposure > max_sector_value:
                return RiskValidationResult(
                    approved=False,
                    reason=f"Sector {sector.value} concentration would exceed {self.settings.risk.max_sector_concentration_pct}%"
                )
        
        # Check correlation limits
        correlated_count = self._count_correlated_positions(ticker, portfolio)
        if correlated_count >= self.settings.risk.max_correlated_positions:
            return RiskValidationResult(
                approved=False,
                reason=f"Too many correlated positions ({correlated_count})"
            )
        
        # Apply hard cap: no more than max_position_size per single asset
        max_pos = self.settings.trading.max_position_size
        if position_size > max_pos:
            logger.info(
                f"Position size {position_size} exceeds max_position_size {max_pos} "
                f"for {ticker}, capping."
            )
            position_size = max_pos

        # Calculate position size
        shares = self._calculate_shares(position_size, current_price, lot_size)
        if shares == 0:
            return RiskValidationResult(
                approved=False,
                reason=f"Cannot afford even 1 lot at price {current_price}"
            )
        
        actual_size = Decimal(shares) * current_price
        
        logger.info(
            f"Trade validated for {ticker}: action={decision.action.value}, "
            f"{shares} shares at {current_price}"
        )
        
        return RiskValidationResult(
            approved=True,
            position_size_rub=actual_size,
            shares=shares,
            reason="Trade approved"
        )
    
    def _count_correlated_positions(
        self, ticker: str, portfolio: PortfolioState
    ) -> int:
        """Count how many correlated positions we already hold."""
        # Find which correlation group this ticker belongs to
        ticker_group = None
        for group in CORRELATED_GROUPS:
            if ticker in group:
                ticker_group = group
                break
        
        if ticker_group is None:
            return 0
        
        # Count positions in the same group
        count = 0
        for pos in portfolio.positions:
            if pos.ticker in ticker_group:
                count += 1
        
        return count
    
    def _calculate_shares(
        self, target_value: Decimal, price: Decimal, lot_size: int
    ) -> int:
        """Calculate number of shares to buy (respecting lot size)."""
        if price <= 0:
            return 0
        
        # Calculate lots we can afford
        shares_raw = target_value / price
        lots = int(shares_raw / lot_size)
        
        return lots * lot_size
    
    def check_exits(
        self,
        portfolio: PortfolioState,
        current_prices: dict[str, Decimal],
        position_hours: dict[str, float],  # ticker -> hours since entry
    ) -> list[ExitSignal]:
        """
        Check all positions for exit conditions.
        
        Args:
            portfolio: Current portfolio state
            current_prices: Dict of ticker -> current price
            position_hours: Dict of ticker -> hours since entry
            
        Returns:
            List of ExitSignal for positions that should be closed
        """
        exits = []
        
        for pos in portfolio.positions:
            ticker = pos.ticker
            current_price = current_prices.get(ticker)
            
            if current_price is None:
                logger.warning(f"No current price for {ticker}, skipping exit check")
                continue
            
            # Update position with current price
            pos.current_price = current_price
            
            is_short = pos.shares < 0

            # Check stop-loss / take-profit with direction-aware thresholds.
            if not is_short:
                if current_price <= pos.stop_loss_price:
                    pct_loss = (pos.entry_price - current_price) / pos.entry_price * 100
                    exits.append(ExitSignal(
                        ticker=ticker,
                        reason=f"Stop-loss triggered at {current_price} ({pct_loss:.1f}% loss)",
                        exit_type="stop-loss"
                    ))
                    continue
                if current_price >= pos.take_profit_price:
                    pct_gain = (current_price - pos.entry_price) / pos.entry_price * 100
                    exits.append(ExitSignal(
                        ticker=ticker,
                        reason=f"Take-profit triggered at {current_price} ({pct_gain:.1f}% gain)",
                        exit_type="take-profit"
                    ))
                    continue
            else:
                if current_price >= pos.stop_loss_price:
                    pct_loss = (current_price - pos.entry_price) / pos.entry_price * 100
                    exits.append(ExitSignal(
                        ticker=ticker,
                        reason=f"Short stop-loss triggered at {current_price} ({pct_loss:.1f}% adverse move)",
                        exit_type="stop-loss"
                    ))
                    continue
                if current_price <= pos.take_profit_price:
                    pct_gain = (pos.entry_price - current_price) / pos.entry_price * 100
                    exits.append(ExitSignal(
                        ticker=ticker,
                        reason=f"Short take-profit triggered at {current_price} ({pct_gain:.1f}% favorable move)",
                        exit_type="take-profit"
                    ))
                    continue
            
            # Check time-based exit
            hours = position_hours.get(ticker, 0)
            if hours >= self.settings.trading.time_exit_hours:
                move_pct = abs((current_price - pos.entry_price) / pos.entry_price * 100)
                if move_pct < self.settings.trading.time_exit_min_move_pct:
                    exits.append(ExitSignal(
                        ticker=ticker,
                        reason=f"Time exit after {hours:.1f}h with only {move_pct:.2f}% move",
                        exit_type="time-based"
                    ))
        
        # Check portfolio drawdown
        if portfolio.drawdown_pct >= self.settings.risk.max_drawdown_pct:
            logger.warning(
                f"Portfolio drawdown ({portfolio.drawdown_pct:.1f}%) exceeds max. "
                "Consider closing positions incrementally."
            )
        
        return exits
    
    def calculate_position_limits(
        self,
        entry_price: Decimal,
        is_short: bool = False,
    ) -> tuple[Decimal, Decimal]:
        """
        Calculate stop-loss and take-profit prices.
        
        Returns:
            (stop_loss_price, take_profit_price)
        """
        stop_loss_pct = Decimal(str(self.settings.trading.stop_loss_pct / 100))
        take_profit_pct = Decimal(str(self.settings.trading.take_profit_pct / 100))
        
        if not is_short:
            stop_loss = entry_price * (1 - stop_loss_pct)
            take_profit = entry_price * (1 + take_profit_pct)
        else:
            stop_loss = entry_price * (1 + stop_loss_pct)
            take_profit = entry_price * (1 - take_profit_pct)
        
        return stop_loss, take_profit
    
    def calculate_commission(self, trade_value: Decimal) -> Decimal:
        """Calculate commission for a trade."""
        return trade_value * self.settings.trading.commission_rate

