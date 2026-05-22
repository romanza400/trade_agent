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
from decimal import Decimal, ROUND_DOWN
from enum import Enum
from typing import Optional
import os
from zoneinfo import ZoneInfo

import httpx

logger = logging.getLogger(__name__)
TZ = ZoneInfo(os.environ.get("TZ", "UTC"))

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
        *,
        closing_position: bool = False,
    ) -> OrderResult:
        """
        Place a market order.
        
        Args:
            ticker: Stock ticker symbol
            side: BUY or SELL
            shares: Number of shares (not lots)
            closing_position: If True, round size so the full position can close on lot-sized venues
                (round up to whole lots on Arenago); opening orders use conservative rounding.
            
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

    async def get_positions_detail(self) -> dict[str, dict]:
        """
        Get current positions with extra details when broker exposes them.

        Returns:
            dict[ticker, {"shares": int, "average_price": Optional[Decimal]}].

        Default implementation derives shares from ``get_positions()`` and
        sets ``average_price=None``. Brokers that have richer ``/positions``
        endpoints (e.g. ArenaGo returns ``average_price``) should override
        this to surface the broker-side average so that downstream PnL math
        matches the broker UI exactly. Callers must treat ``average_price``
        as optional and fall back to their own entry-price registry.
        """
        shares_map = await self.get_positions()
        return {
            ticker: {"shares": int(qty), "average_price": None}
            for ticker, qty in shares_map.items()
        }

    @abstractmethod
    async def get_available_cash(self) -> Optional[Decimal]:
        """Get available cash from broker, if provided by API."""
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
        *,
        closing_position: bool = False,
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
                timestamp=datetime.now(tz=TZ),
                message="Could not get market price",
            )
        
        trade_shares = shares
        if closing_position:
            current_qty = self._positions.get(ticker, 0)
            if side == OrderSide.SELL and current_qty > 0:
                trade_shares = min(shares, current_qty)
            elif side == OrderSide.BUY and current_qty < 0:
                trade_shares = min(shares, abs(current_qty))
            elif (side == OrderSide.SELL and current_qty <= 0) or (
                side == OrderSide.BUY and current_qty >= 0
            ):
                trade_shares = 0
        if trade_shares <= 0:
            return OrderResult(
                order_id=order_id,
                ticker=ticker,
                side=side,
                requested_shares=shares,
                filled_shares=0,
                average_price=Decimal("0"),
                commission=Decimal("0"),
                status=OrderStatus.REJECTED,
                timestamp=datetime.now(tz=TZ),
                message="Paper: nothing to close at current virtual position",
            )

        # Simulate slippage (0.01% for paper trading)
        slippage = Decimal("0.0001")
        if side == OrderSide.BUY:
            fill_price = current_price * (1 + slippage)
        else:
            fill_price = current_price * (1 - slippage)
        
        # Calculate commission
        trade_value = fill_price * Decimal(trade_shares)
        commission = trade_value * self.commission_rate
        
        # Update virtual positions
        current_qty = self._positions.get(ticker, 0)
        if side == OrderSide.BUY:
            self._positions[ticker] = current_qty + trade_shares
            self._cash -= (trade_value + commission)
        else:
            self._positions[ticker] = current_qty - trade_shares
            self._cash += (trade_value - commission)
            if self._positions[ticker] == 0:
                del self._positions[ticker]
        
        # Record trade
        self._trades_today.append({
            "order_id": order_id,
            "ticker": ticker,
            "side": side.value,
            "shares": trade_shares,
            "price": float(fill_price),
            "timestamp": datetime.now(tz=TZ).isoformat(),
        })
        
        logger.info(
            f"[PAPER] {side.value.upper()} {ticker} x{trade_shares} @ {fill_price:.2f} "
            f"(value: {trade_value:.2f}, commission: {commission:.2f})"
        )
        
        return OrderResult(
            order_id=order_id,
            ticker=ticker,
            side=side,
            requested_shares=trade_shares,
            filled_shares=trade_shares,  # Paper trading always fills completely
            average_price=fill_price.quantize(Decimal("0.01")),
            commission=commission.quantize(Decimal("0.01")),
            status=OrderStatus.FILLED,
            timestamp=datetime.now(tz=TZ),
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

    async def get_available_cash(self) -> Optional[Decimal]:
        """Get virtual available cash."""
        return self._cash
    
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
        - SANDBOX_API_KEY environment variable
          (legacy fallback: ARENAGO_API_TOKEN — kept for local .env compatibility)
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
        
        self.token = os.getenv("SANDBOX_API_KEY")
        if not self.token:
            raise ValueError("SANDBOX_API_KEY environment variable is required")
        
        self._client: Optional[httpx.AsyncClient] = None
        self._order_counter = 0
        self._lot_size_cache: dict[str, int] = {}
        # Arenago /api/submit_order: в проде quantity сейчас трактуется как лоты (GAZP lot=10 при
        # отправке «акций» давал ~10× завышение маржи). При lot_size=1 лоты = акции.
        # Если у вашего кабинета иначе — ARENAGO_SUBMIT_QUANTITY_IN_LOTS=false (шлём акции).
        _q = os.getenv("ARENAGO_SUBMIT_QUANTITY_IN_LOTS", "true").strip().lower()
        self._submit_quantity_in_lots = _q not in ("0", "false", "no", "off")

        # ARENAGO_POSITIONS_IN_LOTS: если не задан явно — наследуем от
        # _submit_quantity_in_lots. На одном кабинете /api/positions и
        # /api/submit_order используют одни единицы (либо лоты, либо штуки).
        # Рассогласование (submit в лотах + positions «как есть») приводило к
        # 10× занижению qty в close_position: каждая нога съедала ~10% хвоста,
        # после 25 ног оставался residue, который потом «случайно» добивался
        # повторным срабатыванием risk_watcher по TP. Жёсткая связка убирает
        # этот класс ошибок; явный override остаётся для атипичных кабинетов.
        _p_env = os.getenv("ARENAGO_POSITIONS_IN_LOTS", "").strip().lower()
        if _p_env in ("1", "true", "yes", "on"):
            self._positions_in_lots = True
        elif _p_env in ("0", "false", "no", "off"):
            self._positions_in_lots = False
        else:
            self._positions_in_lots = self._submit_quantity_in_lots
        logger.info(
            "[ARENAGO] units: submit_in_lots=%s positions_in_lots=%s",
            self._submit_quantity_in_lots,
            self._positions_in_lots,
        )
        
        logger.info(f"Arenago broker initialized for portfolio: {portfolio_name}. Token {self.token[:5]}...")
    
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
    
    async def _close_sublot_tail(
        self,
        *,
        ticker: str,
        side: OrderSide,
        tail: int,
        lot_size: int,
        order_id: str,
    ) -> OrderResult:
        """
        Закрыть «суб-лотовый» хвост (остаток < lot_size) через серию стратегий.

        Зачем: разные кабинеты ArenaGo по-разному трактуют поле ``quantity``
        (как лоты или как штуки). Одна стратегия может не сработать (broker
        отклонит «лот, который больше остатка» ИЛИ откажется работать со
        штучным размером). Поэтому пробуем ПОСЛЕДОВАТЕЛЬНО:

          1) ``quantity=1`` в LOTS-режиме — просим брокера «закрыть 1 лот».
             Лояльные песочницы продают то, что есть в наличии (tail штук),
             даже если 1 лот больше остатка.
          2) ``quantity=tail`` в SHARES-режиме — отправляем штуки явно.

        Возвращаем первый FILLED результат. Если все стратегии отклонены —
        возвращаем последний REJECTED с диагностикой. Это гарантирует, что
        хвост ЛЮБОГО размера будет сделан попыткой закрытия (а не молча
        проигнорирован).
        """
        direction = "B" if side == OrderSide.BUY else "S"
        last_result: Optional[OrderResult] = None
        # (label, payload_quantity, payload_quantity_in_lots)
        strategies: list[tuple[str, int, bool]] = [
            ("1lot_in_lots", 1, True),
            ("tail_in_shares", tail, False),
        ]

        for label, payload_qty, in_lots in strategies:
            payload = {
                "direction": direction,
                "secid": ticker,
                "quantity": payload_qty,
                "bot": self.portfolio_name,
            }
            try:
                client = await self._get_client()
                response = await client.post("/api/submit_order", json=payload)
                data = response.json()

                if isinstance(data, dict) and "error" in data:
                    err_msg = data["error"]
                    logger.warning(
                        f"[ARENAGO] {ticker} tail close strategy={label} "
                        f"(qty={payload_qty} {'lots' if in_lots else 'sh'}) "
                        f"rejected: {err_msg}"
                    )
                    last_result = OrderResult(
                        order_id=order_id,
                        ticker=ticker,
                        side=side,
                        requested_shares=tail,
                        filled_shares=0,
                        average_price=Decimal("0"),
                        commission=Decimal("0"),
                        status=OrderStatus.REJECTED,
                        timestamp=datetime.now(tz=TZ),
                        message=f"Tail strategy {label} rejected: {err_msg}",
                    )
                    continue

                if isinstance(data, dict) and data.get("success"):
                    price = Decimal(str(data.get("price", 0)))
                    order_value = Decimal(str(data.get("order_value", 0)))
                    remaining_cash = Decimal(str(data.get("remaining_cash", 0)))
                    filled_qty_raw = int(data.get("quantity", 0))

                    if price > 0 and order_value > 0:
                        filled_shares = int(
                            (order_value / price).to_integral_value(
                                rounding=ROUND_DOWN
                            )
                        )
                    elif filled_qty_raw > 0:
                        filled_shares = (
                            filled_qty_raw * lot_size if in_lots else filled_qty_raw
                        )
                    else:
                        filled_shares = 0

                    # Кэп по реальному размеру хвоста: брокер не мог продать
                    # больше, чем у нас было.
                    filled_shares = min(filled_shares, tail)
                    commission = order_value * self.commission_rate

                    logger.info(
                        f"[ARENAGO] tail-close OK {ticker} strategy={label} "
                        f"filled {filled_shares} sh of {tail} @ {price:.2f} "
                        f"(value {order_value:.2f}, remaining {remaining_cash:.2f})"
                    )

                    return OrderResult(
                        order_id=order_id,
                        ticker=ticker,
                        side=side,
                        requested_shares=tail,
                        filled_shares=filled_shares,
                        average_price=price,
                        commission=commission.quantize(Decimal("0.01")),
                        status=OrderStatus.FILLED,
                        timestamp=datetime.now(tz=TZ),
                        message=(
                            f"Tail close strategy={label}: "
                            f"{data.get('message', 'OK')}"
                        ),
                        remaining_cash=remaining_cash,
                    )

                # Непонятный формат ответа — пробуем следующую стратегию.
                logger.warning(
                    f"[ARENAGO] {ticker} tail close strategy={label} "
                    f"unexpected response: {data}"
                )
                last_result = OrderResult(
                    order_id=order_id,
                    ticker=ticker,
                    side=side,
                    requested_shares=tail,
                    filled_shares=0,
                    average_price=Decimal("0"),
                    commission=Decimal("0"),
                    status=OrderStatus.REJECTED,
                    timestamp=datetime.now(tz=TZ),
                    message=f"Tail strategy {label}: unexpected response {data}",
                )
            except httpx.HTTPError as e:
                logger.error(
                    f"[ARENAGO] tail close strategy={label} HTTP error: {e}"
                )
                last_result = OrderResult(
                    order_id=order_id,
                    ticker=ticker,
                    side=side,
                    requested_shares=tail,
                    filled_shares=0,
                    average_price=Decimal("0"),
                    commission=Decimal("0"),
                    status=OrderStatus.REJECTED,
                    timestamp=datetime.now(tz=TZ),
                    message=f"Tail HTTP error: {e}",
                )
            except Exception as e:  # noqa: BLE001
                logger.error(
                    f"[ARENAGO] tail close strategy={label} error: {e}"
                )
                last_result = OrderResult(
                    order_id=order_id,
                    ticker=ticker,
                    side=side,
                    requested_shares=tail,
                    filled_shares=0,
                    average_price=Decimal("0"),
                    commission=Decimal("0"),
                    status=OrderStatus.REJECTED,
                    timestamp=datetime.now(tz=TZ),
                    message=f"Tail error: {e}",
                )

        if last_result is None:
            last_result = OrderResult(
                order_id=order_id,
                ticker=ticker,
                side=side,
                requested_shares=tail,
                filled_shares=0,
                average_price=Decimal("0"),
                commission=Decimal("0"),
                status=OrderStatus.REJECTED,
                timestamp=datetime.now(tz=TZ),
                message="Tail close: no strategy attempted",
            )
        logger.warning(
            f"[ARENAGO] tail close {ticker}: ВСЕ стратегии исчерпаны, "
            f"остаток {tail} sh не закрыт — последний статус: {last_result.message}"
        )
        return last_result

    async def place_market_order(
        self,
        ticker: str,
        side: OrderSide,
        shares: int,
        *,
        closing_position: bool = False,
    ) -> OrderResult:
        """
        Place market order via Arenago API.

        API: POST /api/submit_order

        Поле ``quantity`` в payload: по умолчанию **лоты** (см. ``ARENAGO_SUBMIT_QUANTITY_IN_LOTS``).
        Параметр ``shares`` у метода всегда в **акциях**; при открытии — кратность лоту вниз.
        При закрытии:
          * Если позиция кратна лоту (или больше) — шлём целые лоты вниз; хвост
            (если есть, < лота) уходит следующей заявкой.
          * Если на входе ТОЛЬКО суб-лотовый хвост (lots_floor=0, tail>0) — заявка
            идёт через ``_close_sublot_tail`` с несколькими стратегиями отправки
            (1 лот в lots-mode → tail в shares-mode), чтобы хвосты любого размера
            гарантированно сходили в брокер. Это нужно, потому что у разных
            кабинетов ArenaGo поле ``quantity`` может трактоваться как лоты или
            как штуки, и одна стратегия не покрывает все случаи.
        """
        self._order_counter += 1
        order_id = f"ARENA-{self._order_counter:08d}"

        lot_size = await self.get_lot_size(ticker)
        if lot_size <= 0:
            lot_size = 1
        if shares <= 0:
            return OrderResult(
                order_id=order_id,
                ticker=ticker,
                side=side,
                requested_shares=0,
                filled_shares=0,
                average_price=Decimal("0"),
                commission=Decimal("0"),
                status=OrderStatus.REJECTED,
                timestamp=datetime.now(tz=TZ),
                message="Invalid shares <= 0",
            )

        # Как трактовать поле quantity в ответе API для этой заявки
        payload_quantity_in_lots = self._submit_quantity_in_lots
        quantity_lots: int

        if closing_position:
            lots_floor = shares // lot_size
            whole_shares = lots_floor * lot_size
            tail = shares - whole_shares
            if lots_floor > 0:
                quantity_lots = lots_floor
                shares = whole_shares
                if tail > 0:
                    logger.info(
                        f"[ARENAGO] {ticker} close: clip to {shares} sh "
                        f"({quantity_lots} lots × {lot_size}); tail {tail} sh on next leg"
                    )
            elif tail > 0:
                # Чистый суб-лотовый хвост: пробуем несколько стратегий
                # отправки, чтобы продать остаток ЛЮБОГО размера и не оставлять
                # «висящие» позиции в портфеле.
                return await self._close_sublot_tail(
                    ticker=ticker,
                    side=side,
                    tail=tail,
                    lot_size=lot_size,
                    order_id=order_id,
                )
            else:
                return OrderResult(
                    order_id=order_id,
                    ticker=ticker,
                    side=side,
                    requested_shares=0,
                    filled_shares=0,
                    average_price=Decimal("0"),
                    commission=Decimal("0"),
                    status=OrderStatus.REJECTED,
                    timestamp=datetime.now(tz=TZ),
                    message="Close size rounds to zero lots",
                )
        else:
            remainder = shares % lot_size
            if remainder:
                adj = shares - remainder
                logger.warning(
                    f"[ARENAGO] {ticker}: shares {shares} not multiple of lot_size={lot_size}, using {adj}"
                )
                shares = adj
                if shares <= 0:
                    return OrderResult(
                        order_id=order_id,
                        ticker=ticker,
                        side=side,
                        requested_shares=0,
                        filled_shares=0,
                        average_price=Decimal("0"),
                        commission=Decimal("0"),
                        status=OrderStatus.REJECTED,
                        timestamp=datetime.now(tz=TZ),
                        message="Shares rounded to zero lots",
                    )
            quantity_lots = shares // lot_size

        direction = "B" if side == OrderSide.BUY else "S"

        if payload_quantity_in_lots:
            payload_qty = quantity_lots
        else:
            payload_qty = shares

        payload = {
            "direction": direction,
            "secid": ticker,
            "quantity": payload_qty,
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
                    timestamp=datetime.now(tz=TZ),
                    message=error_msg,
                )

            # Success response
            if data.get("success"):
                price = Decimal(str(data.get("price", 0)))
                order_value = Decimal(str(data.get("order_value", 0)))
                remaining_cash = Decimal(str(data.get("remaining_cash", 0)))
                filled_qty_raw = int(data.get("quantity", 0))

                if price > 0 and order_value > 0:
                    filled_shares = int(
                        (order_value / price).to_integral_value(rounding=ROUND_DOWN)
                    )
                elif filled_qty_raw > 0:
                    filled_shares = (
                        filled_qty_raw * lot_size
                        if payload_quantity_in_lots
                        else filled_qty_raw
                    )
                else:
                    filled_shares = 0

                filled_shares = min(filled_shares, shares)

                commission = order_value * self.commission_rate

                lots_sent = quantity_lots
                qty_note = "lots" if payload_quantity_in_lots else "sh"
                logger.info(
                    f"[ARENAGO] {side.value.upper()} {ticker} x{filled_shares} sh "
                    f"(req {shares} sh; payload {payload_qty} {qty_note} ≈ {lots_sent} lot × {lot_size}) "
                    f"@ {price:.2f} (value: {order_value:.2f}, remaining: {remaining_cash:.2f})"
                )

                return OrderResult(
                    order_id=order_id,
                    ticker=ticker,
                    side=side,
                    requested_shares=shares,
                    filled_shares=filled_shares,
                    average_price=price,
                    commission=commission.quantize(Decimal("0.01")),
                    status=OrderStatus.FILLED,
                    timestamp=datetime.now(tz=TZ),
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
                timestamp=datetime.now(tz=TZ),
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
                timestamp=datetime.now(tz=TZ),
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
                timestamp=datetime.now(tz=TZ),
                message=f"Error: {e}",
            )
    
    async def get_lot_size(self, ticker: str) -> int:
        """Lot size from MOEX; при отправке в Arenago quantity = shares // lot_size (лоты)."""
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
        available_cash = await self.get_available_cash()
        
        return {
            "positions": positions,
            "trades_today": trades,
            "broker": "arenago",
            "portfolio": self.portfolio_name,
            "cash": float(available_cash) if available_cash is not None else None,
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
                    raw_qty = (
                        pos.get("position")
                        if pos.get("position") is not None
                        else pos.get("quantity")
                    )
                    if raw_qty is None:
                        raw_qty = pos.get("shares")
                    if raw_qty is None:
                        raw_qty = pos.get("qty")
                    if ticker and raw_qty is not None:
                        try:
                            qty = int(float(raw_qty))
                        except (TypeError, ValueError):
                            logger.warning(
                                f"[ARENAGO] Could not parse position qty for {ticker}: {raw_qty}"
                            )
                            continue
                        if self._positions_in_lots:
                            ls = await self.get_lot_size(ticker)
                            if ls > 1:
                                qty *= ls
                        if qty != 0:
                            positions[ticker] = qty
            elif isinstance(data, dict):
                # Could be {ticker: quantity} format
                for key, value in data.items():
                    if key not in ("error", "success", "message"):
                        qty = int(value) if isinstance(value, (int, float)) else 0
                        if self._positions_in_lots:
                            ls = await self.get_lot_size(key)
                            if ls > 1:
                                qty *= ls
                        if qty != 0:
                            positions[key] = qty
            
            logger.debug(f"[ARENAGO] Positions: {positions}")
            return positions
            
        except Exception as e:
            logger.error(f"[ARENAGO] Error getting positions: {e}")
            return {}

    async def get_positions_detail(self) -> dict[str, dict]:
        """
        Get positions with ArenaGo's ``average_price`` field per position.

        Per official docs (https://arenago.ru/api), ``/api/positions/<portfolio>``
        returns a list of ``{secid, position, average_price, bot, ...}``.
        We expose ``average_price`` to the orchestrator so that watcher PnL
        uses the same entry basis as ArenaGo's UI (avoids the “entry drift”
        recorded earlier when relying only on local fill-price registry).
        ``shares`` continues to honor ``ARENAGO_POSITIONS_IN_LOTS`` so the
        sign/qty stay consistent with ``get_positions()``.
        """
        try:
            client = await self._get_client()
            response = await client.get(f"/api/positions/{self.portfolio_name}")
            data = response.json()
            if isinstance(data, dict) and "error" in data:
                logger.warning(
                    f"[ARENAGO] Get positions detail error: {data['error']}"
                )
                return {}

            in_lots = self._positions_in_lots

            def _parse_avg(value) -> Optional[Decimal]:
                if value is None:
                    return None
                try:
                    px = Decimal(str(value))
                except Exception:  # noqa: BLE001 — лучше None, чем уронить watcher
                    return None
                return px if px > 0 else None

            out: dict[str, dict] = {}
            if isinstance(data, list):
                for pos in data:
                    if not isinstance(pos, dict):
                        continue
                    ticker = pos.get("secid") or pos.get("ticker")
                    raw_qty = (
                        pos.get("position")
                        if pos.get("position") is not None
                        else pos.get("quantity")
                    )
                    if raw_qty is None:
                        raw_qty = pos.get("shares")
                    if raw_qty is None:
                        raw_qty = pos.get("qty")
                    if not ticker or raw_qty is None:
                        continue
                    try:
                        qty = int(float(raw_qty))
                    except (TypeError, ValueError):
                        logger.warning(
                            f"[ARENAGO] Could not parse position qty for {ticker}: {raw_qty}"
                        )
                        continue
                    if in_lots:
                        ls = await self.get_lot_size(ticker)
                        if ls > 1:
                            qty *= ls
                    if qty == 0:
                        continue
                    avg_price = _parse_avg(
                        pos.get("average_price")
                        or pos.get("avg_price")
                        or pos.get("avgPrice")
                    )
                    out[ticker] = {"shares": qty, "average_price": avg_price}
            elif isinstance(data, dict):
                # Fallback: {ticker: qty}-shaped responses don't carry avg_price.
                for key, value in data.items():
                    if key in ("error", "success", "message"):
                        continue
                    try:
                        qty = int(value) if isinstance(value, (int, float)) else 0
                    except (TypeError, ValueError):
                        continue
                    if in_lots:
                        ls = await self.get_lot_size(key)
                        if ls > 1:
                            qty *= ls
                    if qty != 0:
                        out[key] = {"shares": qty, "average_price": None}

            logger.debug(f"[ARENAGO] Positions detail: {out}")
            return out

        except Exception as e:  # noqa: BLE001
            logger.error(f"[ARENAGO] Error getting positions detail: {e}")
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

    async def get_available_cash(self) -> Optional[Decimal]:
        """
        Get available cash for current portfolio/bot.

        API: GET /api/bots
        """
        try:
            client = await self._get_client()
            response = await client.get("/api/bots")
            data = response.json()

            if isinstance(data, dict) and "error" in data:
                logger.warning(f"[ARENAGO] Get bots error: {data['error']}")
                return None

            bots = data if isinstance(data, list) else []
            target_name = str(self.portfolio_name).strip()
            for bot in bots:
                if not isinstance(bot, dict):
                    continue
                name = str(bot.get("name", "")).strip()
                if name != target_name:
                    continue

                raw_cash = bot.get("cash_balance")
                if raw_cash is None:
                    raw_cash = bot.get("cash")
                if raw_cash is None:
                    logger.warning(
                        f"[ARENAGO] Bot {target_name} found but cash field is missing"
                    )
                    return None
                return Decimal(str(raw_cash))

            logger.warning(f"[ARENAGO] Bot {target_name} not found in /api/bots")
            return None
        except Exception as e:
            logger.error(f"[ARENAGO] Error getting available cash: {e}")
            return None
    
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
