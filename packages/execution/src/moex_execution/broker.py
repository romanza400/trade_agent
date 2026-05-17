"""Broker interfaces for order placement on MOEX.

Supported brokers:
- Paper Trading (default): Simulates orders with real MOEX prices
- Arenago: Test environment trading via Arenago API

Usage:
    broker = create_broker("paper")  # or "arenago"
    result = await broker.place_market_order("SBER", OrderSide.BUY, 10)
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Optional
import os

import httpx

logger = logging.getLogger(__name__)


class OrderSide(Enum):
    """Order side."""
    BUY = "buy"
    SELL = "sell"


class OrderStatus(Enum):
    """Order execution status."""
    FILLED = "filled"
    PARTIAL = "partial"
    REJECTED = "rejected"
    PENDING = "pending"
    CANCELLED = "cancelled"


@dataclass
class OrderResult:
    """Result of order placement."""
    order_id: str
    ticker: str
    side: OrderSide
    requested_shares: int
    filled_shares: int
    average_price: Decimal
    commission: Decimal
    status: OrderStatus
    timestamp: datetime
    message: Optional[str] = None
    remaining_cash: Optional[Decimal] = None
    
    @property
    def is_filled(self) -> bool:
        return self.status == OrderStatus.FILLED
    
    @property
    def total_value(self) -> Decimal:
        return self.average_price * Decimal(self.filled_shares)


class BaseBroker(ABC):
    """Abstract base class for broker implementations."""
    
    @abstractmethod
    async def place_market_order(
        self,
        ticker: str,
        side: OrderSide,
        shares: int,
    ) -> OrderResult:
        """
        Place a market order.
        
        Args:
            ticker: Stock ticker symbol
            side: BUY or SELL
            shares: Number of shares (not lots)
            
        Returns:
            OrderResult with execution details
        """
        pass
    
    @abstractmethod
    async def get_lot_size(self, ticker: str) -> int:
        """Get lot size for a ticker."""
        pass
    
    @abstractmethod
    async def get_portfolio(self) -> dict:
        """Get current portfolio state from broker."""
        pass
    
    @abstractmethod
    async def get_positions(self) -> dict[str, int]:
        """Get current positions (ticker -> shares)."""
        pass
    
    @abstractmethod
    async def get_trades_today(self) -> list[dict]:
        """Get trades executed today."""
        pass
    
    @abstractmethod
    async def is_market_open(self) -> bool:
        """Check if market is open for trading."""
        pass
    
    @abstractmethod
    async def close(self) -> None:
        """Close broker connection."""
        pass


class PaperBroker(BaseBroker):
    """
    Paper trading broker for simulation.
    
    Simulates order execution using real MOEX prices.
    Does not place actual orders - perfect for testing.
    """
    
    def __init__(self, moex_client, commission_rate: float = 0.0005):
        """
        Args:
            moex_client: MoexISSClient for price data
            commission_rate: Commission per side (default 0.05%)
        """
        from moex_data import MoexISSClient
        self.moex_client: MoexISSClient = moex_client
        self.commission_rate = Decimal(str(commission_rate))
        self._order_counter = 0
        self._lot_size_cache: dict[str, int] = {}
        
        # Virtual positions for tracking
        self._positions: dict[str, int] = {}  # ticker -> shares
        self._trades_today: list[dict] = []
        self._cash = Decimal("1000000")  # Starting cash
        
        logger.info("Paper trading broker initialized")
    
    async def place_market_order(
        self,
        ticker: str,
        side: OrderSide,
        shares: int,
    ) -> OrderResult:
        """Simulate market order execution at current price."""
        self._order_counter += 1
        order_id = f"PAPER-{self._order_counter:08d}"
        
        # Get current market price
        current_price = await self.moex_client.get_current_price(ticker)
        
        if current_price is None:
            logger.error(f"[PAPER] Cannot get price for {ticker}")
            return OrderResult(
                order_id=order_id,
                ticker=ticker,
                side=side,
                requested_shares=shares,
                filled_shares=0,
                average_price=Decimal("0"),
                commission=Decimal("0"),
                status=OrderStatus.REJECTED,
                timestamp=datetime.now(),
                message="Could not get market price",
            )
        
        # Simulate slippage (0.01% for paper trading)
        slippage = Decimal("0.0001")
        if side == OrderSide.BUY:
            fill_price = current_price * (1 + slippage)
        else:
            fill_price = current_price * (1 - slippage)
        
        # Calculate commission
        trade_value = fill_price * Decimal(shares)
        commission = trade_value * self.commission_rate
        
        # Update virtual positions
        current_qty = self._positions.get(ticker, 0)
        if side == OrderSide.BUY:
            self._positions[ticker] = current_qty + shares
            self._cash -= (trade_value + commission)
        else:
            self._positions[ticker] = current_qty - shares
            self._cash += (trade_value - commission)
            if self._positions[ticker] == 0:
                del self._positions[ticker]
        
        # Record trade
        self._trades_today.append({
            "order_id": order_id,
            "ticker": ticker,
            "side": side.value,
            "shares": shares,
            "price": float(fill_price),
            "timestamp": datetime.now().isoformat(),
        })
        
        logger.info(
            f"[PAPER] {side.value.upper()} {ticker} x{shares} @ {fill_price:.2f} "
            f"(value: {trade_value:.2f}, commission: {commission:.2f})"
        )
        
        return OrderResult(
            order_id=order_id,
            ticker=ticker,
            side=side,
            requested_shares=shares,
            filled_shares=shares,  # Paper trading always fills completely
            average_price=fill_price.quantize(Decimal("0.01")),
            commission=commission.quantize(Decimal("0.01")),
            status=OrderStatus.FILLED,
            timestamp=datetime.now(),
            message="Paper trade executed",
            remaining_cash=self._cash,
        )
    
    async def get_lot_size(self, ticker: str) -> int:
        """Get lot size from MOEX."""
        if ticker in self._lot_size_cache:
            return self._lot_size_cache[ticker]
        
        info = await self.moex_client.get_security_info(ticker)
        lot_size = info.get("lot_size", 1) if info else 1
        self._lot_size_cache[ticker] = lot_size
        return lot_size
    
    async def get_portfolio(self) -> dict:
        """Get virtual portfolio."""
        return {
            "positions": dict(self._positions),
            "cash": float(self._cash),
            "broker": "paper",
        }
    
    async def get_positions(self) -> dict[str, int]:
        """Get virtual positions."""
        return dict(self._positions)
    
    async def get_trades_today(self) -> list[dict]:
        """Get today's virtual trades."""
        return list(self._trades_today)
    
    async def is_market_open(self) -> bool:
        """Check trading session."""
        return await self.moex_client.is_trading_session()
    
    async def close(self) -> None:
        """No cleanup needed for paper broker."""
        pass


class ArenagoBroker(BaseBroker):
    """
    Arenago broker integration for MOEX test environment.
    
    Requires:
        - ARENAGO_API_TOKEN environment variable
        - Portfolio/bot name configured
    
    API Endpoints:
        - POST /api/submit_order - Submit market order
        - GET /api/trades/<portfolio> - Get today's trades
        - GET /api/positions/<portfolio> - Get open positions
    """
    
    BASE_URL = "https://arenago.ru"
    
    def __init__(
        self,
        portfolio_name: str = "YA_week",
        moex_client=None,
        commission_rate: float = 0.0005,
    ):
        """
        Args:
            portfolio_name: Name of the portfolio/bot in Arenago
            moex_client: MoexISSClient for price data (used for lot sizes)
            commission_rate: Commission per side (default 0.05%)
        """
        self.portfolio_name = portfolio_name
        self.moex_client = moex_client
        self.commission_rate = Decimal(str(commission_rate))
        
        self.token = os.getenv("ARENAGO_API_TOKEN")
        if not self.token:
            raise ValueError("ARENAGO_API_TOKEN environment variable is required")
        
        self._client: Optional[httpx.AsyncClient] = None
        self._order_counter = 0
        self._lot_size_cache: dict[str, int] = {}
        
        logger.info(f"Arenago broker initialized for portfolio: {portfolio_name}")
    
    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.BASE_URL,
                timeout=30.0,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": self.token,
                },
            )
        return self._client
    
    async def place_market_order(
        self,
        ticker: str,
        side: OrderSide,
        shares: int,
    ) -> OrderResult:
        """
        Place market order via Arenago API.
        
        API: POST /api/submit_order
        """
        self._order_counter += 1
        order_id = f"ARENA-{self._order_counter:08d}"
        
        # Map side to Arenago direction
        direction = "B" if side == OrderSide.BUY else "S"
        
        payload = {
            "direction": direction,
            "secid": ticker,
            "quantity": shares,
            "bot": self.portfolio_name,
        }
        
        try:
            client = await self._get_client()
            response = await client.post("/api/submit_order", json=payload)
            data = response.json()
            
            # Check for error response
            if "error" in data:
                error_msg = data["error"]
                logger.error(f"[ARENAGO] Order failed: {error_msg}")
                
                # Map error to appropriate status
                status = OrderStatus.REJECTED
                
                return OrderResult(
                    order_id=order_id,
                    ticker=ticker,
                    side=side,
                    requested_shares=shares,
                    filled_shares=0,
                    average_price=Decimal("0"),
                    commission=Decimal("0"),
                    status=status,
                    timestamp=datetime.now(),
                    message=error_msg,
                )
            
            # Success response
            if data.get("success"):
                price = Decimal(str(data.get("price", 0)))
                filled_qty = int(data.get("quantity", shares))
                order_value = Decimal(str(data.get("order_value", 0)))
                remaining_cash = Decimal(str(data.get("remaining_cash", 0)))
                
                # Calculate commission
                commission = order_value * self.commission_rate
                
                logger.info(
                    f"[ARENAGO] {side.value.upper()} {ticker} x{filled_qty} @ {price:.2f} "
                    f"(value: {order_value:.2f}, remaining: {remaining_cash:.2f})"
                )
                
                return OrderResult(
                    order_id=order_id,
                    ticker=ticker,
                    side=side,
                    requested_shares=shares,
                    filled_shares=filled_qty,
                    average_price=price,
                    commission=commission.quantize(Decimal("0.01")),
                    status=OrderStatus.FILLED,
                    timestamp=datetime.now(),
                    message=data.get("message", "Trade executed"),
                    remaining_cash=remaining_cash,
                )
            
            # Unknown response format
            logger.warning(f"[ARENAGO] Unexpected response: {data}")
            return OrderResult(
                order_id=order_id,
                ticker=ticker,
                side=side,
                requested_shares=shares,
                filled_shares=0,
                average_price=Decimal("0"),
                commission=Decimal("0"),
                status=OrderStatus.REJECTED,
                timestamp=datetime.now(),
                message=f"Unexpected response: {data}",
            )
            
        except httpx.HTTPError as e:
            logger.error(f"[ARENAGO] HTTP error: {e}")
            return OrderResult(
                order_id=order_id,
                ticker=ticker,
                side=side,
                requested_shares=shares,
                filled_shares=0,
                average_price=Decimal("0"),
                commission=Decimal("0"),
                status=OrderStatus.REJECTED,
                timestamp=datetime.now(),
                message=f"HTTP error: {e}",
            )
        except Exception as e:
            logger.error(f"[ARENAGO] Error: {e}")
            return OrderResult(
                order_id=order_id,
                ticker=ticker,
                side=side,
                requested_shares=shares,
                filled_shares=0,
                average_price=Decimal("0"),
                commission=Decimal("0"),
                status=OrderStatus.REJECTED,
                timestamp=datetime.now(),
                message=f"Error: {e}",
            )
    
    async def get_lot_size(self, ticker: str) -> int:
        """Get lot size from MOEX (Arenago uses shares directly)."""
        if ticker in self._lot_size_cache:
            return self._lot_size_cache[ticker]
        
        if self.moex_client:
            info = await self.moex_client.get_security_info(ticker)
            lot_size = info.get("lot_size", 1) if info else 1
        else:
            lot_size = 1
        
        self._lot_size_cache[ticker] = lot_size
        return lot_size
    
    async def get_portfolio(self) -> dict:
        """Get portfolio information from Arenago."""
        positions = await self.get_positions()
        trades = await self.get_trades_today()
        
        return {
            "positions": positions,
            "trades_today": trades,
            "broker": "arenago",
            "portfolio": self.portfolio_name,
        }
    
    async def get_positions(self) -> dict[str, int]:
        """
        Get open positions from Arenago.
        
        API: GET /api/positions/<portfolio>
        """
        try:
            client = await self._get_client()
            response = await client.get(f"/api/positions/{self.portfolio_name}")
            data = response.json()
            
            if "error" in data:
                logger.warning(f"[ARENAGO] Get positions error: {data['error']}")
                return {}
            
            # Parse positions - assume response is a list or dict of positions
            positions: dict[str, int] = {}
            
            if isinstance(data, list):
                for pos in data:
                    ticker = pos.get("secid") or pos.get("ticker")
                    qty = pos.get("quantity") or pos.get("shares", 0)
                    if ticker and qty:
                        positions[ticker] = int(qty)
            elif isinstance(data, dict):
                # Could be {ticker: quantity} format
                for key, value in data.items():
                    if key not in ("error", "success", "message"):
                        positions[key] = int(value) if isinstance(value, (int, float)) else 0
            
            logger.debug(f"[ARENAGO] Positions: {positions}")
            return positions
            
        except Exception as e:
            logger.error(f"[ARENAGO] Error getting positions: {e}")
            return {}
    
    async def get_trades_today(self) -> list[dict]:
        """
        Get today's trades from Arenago.
        
        API: GET /api/trades/<portfolio>
        """
        try:
            client = await self._get_client()
            response = await client.get(f"/api/trades/{self.portfolio_name}")
            data = response.json()
            
            if "error" in data:
                logger.warning(f"[ARENAGO] Get trades error: {data['error']}")
                return []
            
            if isinstance(data, list):
                logger.debug(f"[ARENAGO] Trades today: {len(data)}")
                return data
            
            return []
            
        except Exception as e:
            logger.error(f"[ARENAGO] Error getting trades: {e}")
            return []
    
    async def is_market_open(self) -> bool:
        """
        Check if market is open.
        
        Arenago trading hours: 00:00 - 23:50 MSK
        We'll use the MOEX client check if available, or assume open.
        """
        if self.moex_client:
            return await self.moex_client.is_trading_session()
        
        # Arenago is almost always open (00:00 - 23:50 MSK)
        # Just check we're not in the 10-minute window
        from datetime import timezone, timedelta
        msk = timezone(timedelta(hours=3))
        now = datetime.now(msk)
        
        # Closed from 23:50 to 00:00 MSK
        if now.hour == 23 and now.minute >= 50:
            return False
        
        return True
    
    async def close(self) -> None:
        """Close HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None


def create_broker(
    broker_type: str = "paper",
    moex_client=None,
    **kwargs
) -> BaseBroker:
    """
    Factory function to create broker instance.
    
    Args:
        broker_type: "paper" or "arenago"
        moex_client: MoexISSClient instance (required for paper trading, optional for arenago)
        **kwargs: Additional broker-specific arguments
            - portfolio_name: For Arenago broker (default: "moex_trading_bot")
            - commission_rate: Commission rate per side (default: 0.0005)
        
    Returns:
        BaseBroker instance
    """
    broker_type = broker_type.lower()
    
    if broker_type == "paper":
        if moex_client is None:
            raise ValueError("moex_client is required for paper trading")
        return PaperBroker(moex_client, **kwargs)
    
    elif broker_type == "arenago":
        return ArenagoBroker(
            moex_client=moex_client,
            **kwargs
        )
    
    else:
        raise ValueError(f"Unknown broker type: {broker_type}. Supported: 'paper', 'arenago'")
