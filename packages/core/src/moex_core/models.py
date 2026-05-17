"""Data models for MOEX trading bot."""

from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field

from moex_core.constants import Sector


class Ticker(BaseModel):
    """Ticker information."""
    symbol: str
    name: Optional[str] = None
    sector: Sector
    lot_size: int = 1


class OHLCV(BaseModel):
    """OHLCV candle data."""
    ticker: str
    timestamp: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: int
    value: Optional[Decimal] = None  # Trading value in RUB


class SignalDirection(str, Enum):
    """Direction of a trading signal."""
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


class TechnicalSignal(BaseModel):
    """Technical analysis signal for a ticker."""
    ticker: str
    timestamp: datetime
    direction: SignalDirection
    confidence: float = Field(ge=0.0, le=1.0)
    
    # Indicator values
    rsi: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    macd_histogram: Optional[float] = None
    volume_ratio: Optional[float] = None  # Current volume / 20-day avg
    
    # Composite score (-1 to 1, negative = bearish, positive = bullish)
    composite_score: float = Field(ge=-1.0, le=1.0, default=0.0)
    
    # Flags
    rsi_extreme: bool = False  # RSI < 30 or > 70
    macd_crossover: bool = False  # MACD crossed signal line
    volume_spike: bool = False  # Volume > 20-day average


class DecisionAction(str, Enum):
    """Trade action decision."""
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class TradeDecision(BaseModel):
    """Trading decision from Judge Agent."""
    ticker: str
    timestamp: datetime
    action: DecisionAction
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str
    
    # Input signals used for decision
    technical_signal: Optional[TechnicalSignal] = None
    
    # Position sizing (set by Risk Manager)
    position_size_rub: Optional[Decimal] = None
    shares: Optional[int] = None


class TradeStatus(str, Enum):
    """Status of a trade."""
    PENDING = "pending"
    OPEN = "open"
    CLOSED = "closed"
    CANCELLED = "cancelled"


class Position(BaseModel):
    """Open position in the portfolio."""
    ticker: str
    shares: int
    entry_price: Decimal
    entry_time: datetime
    current_price: Decimal
    stop_loss_price: Decimal
    take_profit_price: Decimal
    
    # Calculated fields
    @property
    def market_value(self) -> Decimal:
        return self.current_price * self.shares
    
    @property
    def cost_basis(self) -> Decimal:
        return self.entry_price * self.shares
    
    @property
    def unrealized_pnl(self) -> Decimal:
        return self.market_value - self.cost_basis
    
    @property
    def unrealized_pnl_pct(self) -> float:
        basis_abs = abs(self.cost_basis)
        if basis_abs == 0:
            return 0.0
        return float((self.market_value - self.cost_basis) / basis_abs * 100)


class Trade(BaseModel):
    """Executed trade record."""
    id: Optional[int] = None
    ticker: str
    action: DecisionAction
    shares: int
    price: Decimal
    timestamp: datetime
    status: TradeStatus = TradeStatus.PENDING
    commission: Decimal = Decimal("0")
    order_id: Optional[str] = None
    
    # For closed trades
    exit_price: Optional[Decimal] = None
    exit_time: Optional[datetime] = None
    realized_pnl: Optional[Decimal] = None
    exit_reason: Optional[str] = None  # stop-loss, take-profit, time-based, manual


class PortfolioState(BaseModel):
    """Current state of the portfolio."""
    timestamp: datetime
    cash: Decimal
    positions: list[Position] = Field(default_factory=list)
    peak_equity: Decimal  # For drawdown calculation
    
    @property
    def total_equity(self) -> Decimal:
        positions_value = sum(p.market_value for p in self.positions)
        return self.cash + positions_value
    
    @property
    def drawdown_pct(self) -> float:
        if self.peak_equity == 0:
            return 0.0
        return float((self.peak_equity - self.total_equity) / self.peak_equity * 100)
    
    @property
    def positions_by_sector(self) -> dict[Sector, Decimal]:
        from moex_core.constants import TICKER_SECTORS
        sector_values: dict[Sector, Decimal] = {}
        for pos in self.positions:
            sector = TICKER_SECTORS.get(pos.ticker)
            if sector:
                # Use absolute exposure so shorts count toward concentration limits.
                sector_values[sector] = (
                    sector_values.get(sector, Decimal("0")) + abs(pos.market_value)
                )
        return sector_values


class UniverseCandidate(BaseModel):
    """A ticker that passed universe screening."""
    ticker: str
    sector: Sector
    direction: SignalDirection
    composite_score: float
    avg_volume_20d: float
    current_volume: int
    rsi: Optional[float] = None
    macd_histogram: Optional[float] = None
    passes_liquidity: bool = True
    passes_technical: bool = True


class BoostingSignal(BaseModel):
    """Signal from the ML boosting model."""
    ticker: str
    timestamp: datetime
    proba_up: float = Field(ge=0.0, le=1.0)  # Probability price goes up
    pred_up: bool  # Binary prediction
    signal_strength: float = Field(ge=0.0, le=1.0)  # Distance from 0.5
    close_price: float
    
    @property
    def is_bullish(self) -> bool:
        """Whether prediction is bullish (proba > 0.5)."""
        return self.proba_up > 0.5
    
    @property
    def is_strong_signal(self) -> bool:
        """Whether this is a strong signal (proba >= 0.58 or <= 0.42)."""
        return self.proba_up >= 0.58 or self.proba_up <= 0.42
    
    @property
    def direction(self) -> SignalDirection:
        """Convert to SignalDirection."""
        if self.proba_up >= 0.58:
            return SignalDirection.BULLISH
        elif self.proba_up <= 0.42:
            return SignalDirection.BEARISH
        else:
            return SignalDirection.NEUTRAL


LLMAction = Literal["long", "short", "skip"]


class LLMTradeDecision(BaseModel):
    """Trade decision from LLM-based news agent."""
    ticker: str
    timestamp: datetime
    action: LLMAction
    summary: str
    confidence: int = Field(ge=0, le=10)  # 0-10 scale
    reasons: list[str] = Field(default_factory=list)
    risk_flags: list[str] = Field(default_factory=list)
    news_count: int = 0
    model: Optional[str] = None
    
    @property
    def is_actionable(self) -> bool:
        """Whether this decision suggests taking action."""
        return self.action != "skip"
    
    @property
    def is_bullish(self) -> bool:
        """Whether this is a bullish (long) decision."""
        return self.action == "long"
    
    def to_decision_action(self) -> DecisionAction:
        """Convert LLM action to DecisionAction."""
        if self.action == "long":
            return DecisionAction.BUY
        elif self.action == "short":
            return DecisionAction.SELL
        else:
            return DecisionAction.HOLD

