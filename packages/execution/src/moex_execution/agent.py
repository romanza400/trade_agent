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
    OrderResult,
    OrderSide,
    OrderStatus,
    create_broker,
)


_MARGIN_REJECT_KEYWORDS: tuple[str, ...] = (
    "margin",
    "обеспеч",
    "обеспеч.",
    "недостат",
    "не хватает",
    "не достаточно",
    "insufficient",
    "not enough",
    "cash",
    "balance",
    "лимит",
    "limit",
    "exceed",
    "collateral",
    "no funds",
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

        # Arenago test trading (requires SANDBOX_API_KEY env var;
        # legacy fallback: ARENAGO_API_TOKEN)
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

    @staticmethod
    def _is_margin_or_cash_reject(result: OrderResult) -> bool:
        """
        Detect rejections caused by insufficient margin / collateral / cash on the broker side.

        Arenago и большинство тестовых брокеров отвечают свободным текстом в поле message
        (например «insufficient margin», «недостаточно средств», «обеспечение», «cash»),
        поэтому единственный надёжный способ — простая проверка по ключевым словам.
        """
        if result.status != OrderStatus.REJECTED:
            return False
        msg = (result.message or "").lower()
        if not msg:
            # Без сообщения трактуем reject консервативно как «возможно по марже»,
            # чтобы цикл попробовал уменьшить размер и снова: см. требование REBALANCE доки.
            return True
        return any(k in msg for k in _MARGIN_REJECT_KEYWORDS)

    async def _place_with_size_reduction_retry(
        self,
        *,
        ticker: str,
        side: OrderSide,
        shares: int,
        closing_position: bool = False,
        max_attempts: int = 14,
    ) -> Optional[OrderResult]:
        """
        Разместить рыночную заявку, и если брокер отказал по марже/обеспечению/кэшу — уменьшать
        размер вдвое (по числу лотов) и повторять, пока заявка не пройдёт или пока размер
        не упадёт ниже одного лота.

        Используется во ВСЕХ исходящих заявках бота (открытие лонга/шорта и закрытие позиции),
        чтобы гарантировать вход/выход даже при «впритык» по марже у Arenago.
        Returns:
            Последний OrderResult (FILLED или REJECTED). None — только если ``shares <= 0``.
        """
        if shares <= 0:
            return None

        lot_size = await self._broker.get_lot_size(ticker)
        if lot_size <= 0:
            lot_size = 1

        current = int(shares)
        last: Optional[OrderResult] = None
        attempt = 0
        while current > 0 and attempt < max_attempts:
            attempt += 1
            last = await self._broker.place_market_order(
                ticker=ticker,
                side=side,
                shares=current,
                closing_position=closing_position,
            )
            if last.is_filled:
                if attempt > 1:
                    logger.info(
                        "[MARGIN-RETRY] %s %s filled on attempt %d: %d sh "
                        "(initial requested %d sh, lot=%d)",
                        ticker,
                        side.value.upper(),
                        attempt,
                        last.filled_shares,
                        shares,
                        lot_size,
                    )
                return last

            if not self._is_margin_or_cash_reject(last):
                # Не маржинальный отказ (например, неизвестный тикер / HTTP / market_closed) —
                # ретраить нельзя.
                return last

            lots = current // lot_size
            if lots <= 1:
                logger.warning(
                    "[MARGIN-RETRY] %s %s: отказ при минимальном размере 1 лот (%d sh): %s",
                    ticker,
                    side.value.upper(),
                    current,
                    last.message,
                )
                return last

            new_lots = max(1, lots // 2)
            new_shares = new_lots * lot_size
            if new_shares >= current:
                new_shares = current - lot_size
            logger.warning(
                "[MARGIN-RETRY] %s %s rejected (%s); уменьшаем %d→%d sh "
                "(лоты %d→%d, lot_size=%d), повторяем",
                ticker,
                side.value.upper(),
                last.message,
                current,
                new_shares,
                lots,
                new_lots,
                lot_size,
            )
            current = new_shares

        if last is not None and not last.is_filled:
            logger.warning(
                "[MARGIN-RETRY] %s %s: исчерпаны попытки (%d), последний статус %s — %s",
                ticker,
                side.value.upper(),
                attempt,
                last.status.value,
                last.message,
            )
        return last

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

        # Estimate trade value. Если денег «почти хватает» (округление по лотам +
        # комиссия дали небольшой перебор по cash брокера) — урезаем shares ровно
        # настолько, чтобы влезть, и продолжаем. Так лечится классический кейс
        # «третья нога не открылась» при overshoot ~0.02% после двух первых ног.
        estimated_value = current_price * Decimal(shares)
        estimated_commission = self.risk_manager.calculate_commission(estimated_value)
        total_estimated_cost = estimated_value + estimated_commission

        if portfolio.cash < total_estimated_cost:
            commission_rate = Decimal(str(self.settings.trading.commission_rate))
            affordable_value = portfolio.cash / (Decimal(1) + commission_rate)
            max_shares = int(affordable_value / current_price) if current_price > 0 else 0
            if max_shares <= 0:
                logger.warning(
                    f"Insufficient cash for {ticker}: even 1 share doesn't fit "
                    f"(need ~{total_estimated_cost}, have {portfolio.cash}); skipping"
                )
                return None
            logger.info(
                f"Trim {ticker} shares to fit broker cash: {shares} → {max_shares} "
                f"(was need ~{total_estimated_cost}, have {portfolio.cash})"
            )
            shares = max_shares
            estimated_value = current_price * Decimal(shares)
            estimated_commission = self.risk_manager.calculate_commission(estimated_value)
            total_estimated_cost = estimated_value + estimated_commission

        # Check if market is open
        if not await self._broker.is_market_open():
            logger.warning(f"Market is closed, cannot execute buy for {ticker}")
            return None

        # Place order via broker (с авто-уменьшением размера на margin/cash reject)
        logger.info(f"Placing BUY order: {ticker} x{shares}")
        result = await self._place_with_size_reduction_retry(
            ticker=ticker,
            side=OrderSide.BUY,
            shares=shares,
            closing_position=False,
        )

        if result is None or not result.is_filled:
            status_str = result.status.value if result is not None else "no-result"
            message_str = result.message if result is not None else "shares<=0"
            logger.error(
                f"BUY order failed for {ticker}: {status_str} - {message_str}"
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
        # Если брокер отказал по обеспечению (margin/collateral/cash) — авто-уменьшаем
        # размер вдвое и пробуем снова, пока не получится или не дойдём до 1 лота.
        result = await self._place_with_size_reduction_retry(
            ticker=ticker,
            side=OrderSide.SELL,
            shares=shares,
            closing_position=False,
        )
        if result is None or not result.is_filled:
            status_str = result.status.value if result is not None else "no-result"
            message_str = result.message if result is not None else "shares<=0"
            logger.error(
                f"SHORT SELL failed for {ticker}: {status_str} - {message_str}"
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

        Алгоритм:
          1. Несколько leg-заявок по факту остатка на брокере. Каждая заявка
             идёт через MARGIN-RETRY (уменьшение размера вдвое при отказе по
             обеспечению).
          2. Если после ``max_close_legs`` остаток всё равно > 0 — делается
             отдельная финальная попытка через ``_close_sublot_tail`` в
             ArenagoBroker (или через стандартный close-shot для PaperBroker).
             Это нужно, потому что суб-лотовый хвост на некоторых кабинетах
             ArenaGo требует другой стратегии отправки (1 лот в lots-mode
             вместо штук в shares-mode), и две попытки покрывают оба варианта.
          3. На выходе логируется итоговый статус: если у брокера всё ещё
             осталась позиция > 0 — печатается ERROR с deatil'ями для
             ручного разбирательства; иначе INFO о полном закрытии.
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
            # При закрытии шорта BUY-to-cover тоже может упасть «по обеспечению» —
            # используем retry с уменьшением размера.
            result = await self._place_with_size_reduction_retry(
                ticker=ticker,
                side=side,
                shares=shares,
                closing_position=True,
            )
            if result is None or not result.is_filled or result.filled_shares <= 0:
                status_str = result.status.value if result is not None else "no-result"
                message_str = result.message if result is not None else "shares<=0"
                logger.error(
                    f"Close order failed for {ticker}: {status_str} - {message_str}"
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

        # --- Финальная проверка полноты закрытия --------------------------
        # После leg-loop'а у брокера НИЧЕГО не должно остаться. Если осталось —
        # это диагностический сигнал: на ArenaGo хвост < lot_size мог уйти
        # как ОТКАЗ из-за интерпретации quantity. Делаем одну прицельную
        # попытку через _close_sublot_tail (для ArenagoBroker) с обеими
        # стратегиями отправки. Для PaperBroker — обычный close-shot.
        try:
            final_snap = await self._broker.get_positions()
            final_qty = int(final_snap.get(ticker, 0))
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                f"close_position {ticker}: не удалось получить финальный snapshot: {exc}"
            )
            final_qty = 0

        if final_qty != 0:
            residue = abs(final_qty)
            side_final = OrderSide.SELL if final_qty > 0 else OrderSide.BUY
            close_action = (
                DecisionAction.SELL if side_final == OrderSide.SELL else DecisionAction.BUY
            )
            logger.warning(
                f"close_position {ticker}: после {max_close_legs} ног остался "
                f"residue={residue} sh — финальная попытка через tail-стратегии"
            )

            # Для ArenagoBroker есть прицельный _close_sublot_tail с обеими
            # стратегиями. Для PaperBroker — обычный place_market_order.
            tail_close = getattr(self._broker, "_close_sublot_tail", None)
            try:
                if callable(tail_close):
                    lot_size = await self._broker.get_lot_size(ticker)
                    self._broker._order_counter += 1  # type: ignore[attr-defined]
                    tail_order_id = (
                        f"ARENA-{self._broker._order_counter:08d}"  # type: ignore[attr-defined]
                    )
                    final_result = await tail_close(
                        ticker=ticker,
                        side=side_final,
                        tail=residue,
                        lot_size=max(1, int(lot_size or 1)),
                        order_id=tail_order_id,
                    )
                else:
                    final_result = await self._broker.place_market_order(
                        ticker=ticker,
                        side=side_final,
                        shares=residue,
                        closing_position=True,
                    )
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    f"close_position {ticker}: финальная tail-попытка упала с "
                    f"исключением: {exc}",
                    exc_info=True,
                )
                final_result = None

            if (
                final_result is not None
                and final_result.is_filled
                and final_result.filled_shares > 0
            ):
                entry_value = position.entry_price * Decimal(final_result.filled_shares)
                exit_value = (
                    final_result.average_price * Decimal(final_result.filled_shares)
                )
                entry_commission = self.risk_manager.calculate_commission(entry_value)
                total_commission = entry_commission + final_result.commission
                if final_qty > 0:
                    realized_pnl = (exit_value - entry_value) - total_commission
                else:
                    realized_pnl = (entry_value - exit_value) - total_commission
                trade = Trade(
                    ticker=ticker,
                    action=close_action,
                    shares=final_result.filled_shares,
                    price=final_result.average_price,
                    timestamp=final_result.timestamp,
                    status=TradeStatus.CLOSED,
                    commission=final_result.commission,
                    order_id=final_result.order_id,
                    exit_price=final_result.average_price,
                    exit_time=final_result.timestamp,
                    realized_pnl=realized_pnl,
                    exit_reason=f"{reason}+tail-flush",
                )
                trade.id = self.db.save_trade(trade)
                last_trade = trade
                logger.info(
                    f"CLOSED TAIL: {ticker} x{final_result.filled_shares} "
                    f"@ {final_result.average_price} (reason: {reason})"
                )

            # Контрольный пересчёт после tail-попытки.
            try:
                after_final = await self._broker.get_positions()
                still = int(after_final.get(ticker, 0))
            except Exception:
                still = final_qty
            if still != 0:
                logger.error(
                    f"CLOSE INCOMPLETE: {ticker} остался хвост {still} sh у "
                    f"брокера после всех попыток (reason: {reason}). Это может "
                    f"быть несоответствие ARENAGO_POSITIONS_IN_LOTS / "
                    f"ARENAGO_SUBMIT_QUANTITY_IN_LOTS — проверьте логи stratagy и "
                    f"состояние UI ArenaGo. Watcher'ы будут пытаться снова."
                )
            else:
                logger.info(
                    f"CLOSE COMPLETE after tail-flush: {ticker} брокер показал 0 "
                    f"(reason: {reason})"
                )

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

    async def sync_positions_detail_with_broker(self) -> dict[str, dict]:
        """
        Sync positions with broker INCLUDING broker-side average price.

        Returns:
            Dict[ticker, {"shares": int, "average_price": Optional[Decimal]}].

        ``average_price`` may be ``None`` (paper broker / API hiccup) — the
        orchestrator must fall back to its local entry-price registry when
        broker does not surface it.
        """
        return await self._broker.get_positions_detail()
    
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
