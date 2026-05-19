"""Judge Agent - makes final BUY/SELL/HOLD decisions."""
# BORROWED: Integrated with LLM-based news agent from team-40-romalev

import logging
import os
from datetime import datetime
from typing import Optional
from zoneinfo import ZoneInfo

from moex_core import (
    BoostingSignal,
    DecisionAction,
    LLMTradeDecision,
    Settings,
    SignalDirection,
    TechnicalSignal,
    TradeDecision,
    UniverseCandidate,
    get_settings,
)

logger = logging.getLogger(__name__)
TZ = ZoneInfo(os.environ.get("TZ", "UTC"))
# Lazy import to avoid circular dependency
_news_agent = None


def _get_news_agent():
    """Lazy load news agent."""
    global _news_agent
    if _news_agent is None:
        try:
            from moex_news import NewsAgent
            settings = get_settings()
            _news_agent = NewsAgent(
                base_url=settings.news.llm_base_url,
                model=settings.news.llm_model,
                timeout_sec=settings.news.llm_timeout_sec,
                news_days_back=settings.news.news_days_back,
                tv_news_days_back=settings.news.tv_news_days_back,
                news_limit=settings.news.news_limit,
            )
        except Exception as e:
            logger.warning(f"Could not initialize news agent: {e}")
            _news_agent = False  # Mark as failed
    return _news_agent if _news_agent else None


class JudgeAgent:
    """
    LLM-based Judge Agent with rule-based fallback.
    
    BORROWED: Uses LLM from team-40-romalev for trade decisions.
    
    Makes BUY/SELL/HOLD decisions based on:
    - Boosting model predictions (proba_up)
    - News sentiment analysis via LLM
    - Technical signals (fallback)
    
    Decision logic (LLM mode):
    - Sends boosting prediction + news to LLM
    - LLM returns long/short/skip with confidence
    - Decisions below min_confidence are treated as HOLD
    
    Decision logic (rule-based fallback):
    - BUY: Bullish signal with confidence > 0.6
    - SELL: Bearish signal with confidence > 0.6  
    - HOLD: Neutral or low confidence
    """
    
    # Rule-based thresholds (used as fallback)
    BUY_THRESHOLD = 0.6
    SELL_THRESHOLD = -0.6
    MIN_CONFIDENCE = 0.5
    
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
    
    def decide_with_llm(
        self,
        candidate: UniverseCandidate,
        boosting_signal: BoostingSignal,
        current_price: float,
        cash_rub: float,
        open_positions: int,
        market_context: Optional[dict] = None,
        technical_signal: Optional[TechnicalSignal] = None,
    ) -> TradeDecision:
        """
        Make a trading decision using LLM-based news agent.
        
        BORROWED: Uses LLM decision logic from team-40-romalev.
        
        Args:
            candidate: Universe candidate
            boosting_signal: Signal from ML boosting model
            current_price: Current stock price
            cash_rub: Available cash
            open_positions: Number of open positions
            
        Returns:
            TradeDecision with action and reasoning
        """
        if not self.settings.news.enabled:
            logger.info(f"LLM disabled, using rule-based fallback for {candidate.ticker}")
            return self._decide_rule_based_from_boosting(candidate, boosting_signal)
        
        news_agent = _get_news_agent()
        if news_agent is None:
            logger.warning(f"News agent unavailable, using rule-based fallback for {candidate.ticker}")
            return self._decide_rule_based_from_boosting(candidate, boosting_signal)
        
        try:
            decision, meta = news_agent.decide(
                ticker=candidate.ticker,
                current_price=current_price,
                boosting_proba_up=boosting_signal.proba_up,
                cash_rub=cash_rub,
                open_positions=open_positions,
                market_context=market_context or {},
                technical_context=self._build_technical_context(
                    candidate, technical_signal
                ),
            )
            
            # Convert LLM decision to TradeDecision
            action = DecisionAction.HOLD
            if decision.confidence >= self.settings.news.min_confidence:
                if decision.action == "long":
                    action = DecisionAction.BUY
                elif decision.action == "short":
                    action = DecisionAction.SELL
            
            # Build reason string
            reasons = [decision.summary]
            reasons.extend(decision.reasons[:3])
            if decision.risk_flags:
                reasons.append(f"Risk flags: {', '.join(decision.risk_flags[:3])}")
            
            trade_decision = TradeDecision(
                ticker=candidate.ticker,
                timestamp=datetime.now(tz=TZ),
                action=action,
                confidence=decision.confidence / 10.0,  # Scale 0-10 to 0-1
                reason="; ".join(reasons),
                technical_signal=None,  # LLM-based, no technical signal
            )
            
            logger.info(
                f"LLM decision for {candidate.ticker}: {action.value} "
                f"(confidence: {decision.confidence}/10, llm_action: {decision.action})"
            )
            
            return trade_decision
            
        except Exception as e:
            logger.error(f"LLM decision failed for {candidate.ticker}: {e}")
            return self._decide_rule_based_from_boosting(candidate, boosting_signal)
    
    def _decide_rule_based_from_boosting(
        self,
        candidate: UniverseCandidate,
        boosting_signal: BoostingSignal,
    ) -> TradeDecision:
        """
        Make a rule-based decision from boosting signal (fallback).
        
        Uses proba_up thresholds from settings:
        - >= strong_bullish_threshold (0.58): BUY
        - <= strong_bearish_threshold (0.42): SELL
        - Otherwise: HOLD
        """
        proba = boosting_signal.proba_up
        bullish_threshold = self.settings.boosting.strong_bullish_threshold
        bearish_threshold = self.settings.boosting.strong_bearish_threshold
        
        reasons = [f"Boosting proba_up: {proba:.4f}"]
        
        if proba >= bullish_threshold:
            action = DecisionAction.BUY
            confidence = (proba - 0.5) * 2  # Scale to 0-1
            reasons.insert(0, "Strong bullish signal from ML model")
        elif proba <= bearish_threshold:
            action = DecisionAction.SELL
            confidence = (0.5 - proba) * 2  # Scale to 0-1
            reasons.insert(0, "Strong bearish signal from ML model")
        else:
            action = DecisionAction.HOLD
            confidence = 1.0 - boosting_signal.signal_strength
            reasons.insert(0, "Weak/uncertain signal from ML model")
        
        decision = TradeDecision(
            ticker=candidate.ticker,
            timestamp=datetime.now(tz=TZ),
            action=action,
            confidence=min(1.0, confidence),
            reason="; ".join(reasons),
            technical_signal=None,
        )
        
        logger.info(
            f"Rule-based decision for {candidate.ticker}: {action.value} "
            f"(confidence: {confidence:.2f}, proba_up: {proba:.4f})"
        )
        
        return decision
    
    # =========================================================================
    # RULE-BASED LOGIC (COMMENTED OUT - kept for reference/fallback)
    # =========================================================================
    
    def decide(
        self,
        candidate: UniverseCandidate,
        technical_signal: TechnicalSignal,
    ) -> TradeDecision:
        """
        Make a trading decision for a candidate (rule-based fallback).
        
        NOTE: This method is kept for backward compatibility.
        For LLM-based decisions, use decide_with_llm() instead.
        
        Args:
            candidate: Universe candidate
            technical_signal: Technical analysis signal
            
        Returns:
            TradeDecision with action and reasoning
        """
        action, confidence, reason = self._evaluate_signals(
            candidate, technical_signal
        )
        
        decision = TradeDecision(
            ticker=candidate.ticker,
            timestamp=datetime.now(tz=TZ),
            action=action,
            confidence=confidence,
            reason=reason,
            technical_signal=technical_signal,
        )
        
        logger.info(
            f"Judge decision for {candidate.ticker}: {action.value} "
            f"(confidence: {confidence:.2f})"
        )
        
        return decision
    
    def _evaluate_signals(
        self,
        candidate: UniverseCandidate,
        signal: TechnicalSignal,
    ) -> tuple[DecisionAction, float, str]:
        """
        Evaluate signals and determine action (rule-based).
        
        # NOTE: Rule-based logic - kept as fallback when LLM unavailable
        
        Returns:
            (action, confidence, reason)
        """
        reasons = []
        
        # Base decision on composite score and direction
        composite = signal.composite_score
        direction = signal.direction
        confidence = signal.confidence
        
        # Build reasoning
        if signal.rsi is not None:
            if signal.rsi < 30:
                reasons.append(f"RSI oversold ({signal.rsi:.1f})")
            elif signal.rsi > 70:
                reasons.append(f"RSI overbought ({signal.rsi:.1f})")
            else:
                reasons.append(f"RSI neutral ({signal.rsi:.1f})")
        
        if signal.macd_histogram is not None:
            if signal.macd_histogram > 0:
                reasons.append("MACD bullish")
            else:
                reasons.append("MACD bearish")
            
            if signal.macd_crossover:
                reasons.append("MACD crossover detected")
        
        if signal.volume_spike:
            reasons.append(f"Volume spike ({signal.volume_ratio:.1f}x avg)")
        
        # Decision logic
        if direction == SignalDirection.BULLISH and composite >= self.BUY_THRESHOLD:
            if confidence >= self.MIN_CONFIDENCE:
                action = DecisionAction.BUY
                reasons.insert(0, "Strong bullish signal")
            else:
                action = DecisionAction.HOLD
                reasons.insert(0, "Bullish signal but low confidence")
        
        elif direction == SignalDirection.BEARISH and composite <= self.SELL_THRESHOLD:
            if confidence >= self.MIN_CONFIDENCE:
                action = DecisionAction.SELL
                reasons.insert(0, "Strong bearish signal")
            else:
                action = DecisionAction.HOLD
                reasons.insert(0, "Bearish signal but low confidence")
        
        else:
            action = DecisionAction.HOLD
            reasons.insert(0, "No clear signal")
        
        # Check minimum expected move requirement
        min_move = self.settings.risk.min_expected_move_pct / 100
        # For MVP, we estimate expected move based on signal strength
        expected_move = abs(composite) * 0.02  # 2% max expected move at full signal
        
        if action != DecisionAction.HOLD and expected_move < min_move:
            action = DecisionAction.HOLD
            reasons.append(f"Expected move ({expected_move*100:.2f}%) below minimum ({min_move*100:.2f}%)")
        
        reason = "; ".join(reasons)
        return action, confidence, reason
    
    def batch_decide(
        self,
        candidates: list[UniverseCandidate],
        signals: dict[str, TechnicalSignal],
    ) -> list[TradeDecision]:
        """
        Make decisions for multiple candidates (rule-based).
        
        NOTE: For LLM-based batch decisions, use batch_decide_with_llm().
        
        Args:
            candidates: List of universe candidates
            signals: Dict mapping ticker to technical signal
            
        Returns:
            List of TradeDecision objects
        """
        decisions = []
        
        for candidate in candidates:
            signal = signals.get(candidate.ticker)
            if signal is None:
                logger.warning(f"No signal for {candidate.ticker}, skipping")
                continue
            
            decision = self.decide(candidate, signal)
            decisions.append(decision)
        
        # Log summary
        buys = sum(1 for d in decisions if d.action == DecisionAction.BUY)
        sells = sum(1 for d in decisions if d.action == DecisionAction.SELL)
        holds = sum(1 for d in decisions if d.action == DecisionAction.HOLD)
        
        logger.info(f"Batch decisions: {buys} BUY, {sells} SELL, {holds} HOLD")
        
        return decisions
    
    def batch_decide_with_llm(
        self,
        candidates: list[UniverseCandidate],
        boosting_signals: dict[str, BoostingSignal],
        current_prices: dict[str, float],
        cash_rub: float,
        open_positions: int,
        market_context: Optional[dict] = None,
        technical_signals: Optional[dict[str, TechnicalSignal]] = None,
    ) -> list[TradeDecision]:
        """
        Make LLM-based decisions for multiple candidates.
        
        BORROWED: Uses LLM decision logic from team-40-romalev.
        
        Args:
            candidates: List of universe candidates
            boosting_signals: Dict mapping ticker to boosting signal
            current_prices: Dict mapping ticker to current price
            cash_rub: Available cash
            open_positions: Number of open positions
            
        Returns:
            List of TradeDecision objects
        """
        decisions = []
        
        for candidate in candidates:
            signal = boosting_signals.get(candidate.ticker)
            price = current_prices.get(candidate.ticker)
            if signal is None:
                logger.warning(
                    f"No boosting signal for {candidate.ticker}, "
                    "using neutral fallback (still calling LLM)"
                )
                fallback_close = (
                    float(price)
                    if price is not None and price > 0
                    else 1.0
                )
                signal = BoostingSignal(
                    ticker=candidate.ticker,
                    timestamp=datetime.now(tz=TZ),
                    proba_up=0.5,
                    pred_up=False,
                    signal_strength=0.0,
                    close_price=fallback_close,
                )
            if price is None or price <= 0:
                logger.warning(
                    f"No price for {candidate.ticker}, using boosting close"
                )
                price = float(signal.close_price)
            
            decision = self.decide_with_llm(
                candidate=candidate,
                boosting_signal=signal,
                current_price=float(price),
                cash_rub=cash_rub,
                open_positions=open_positions,
                market_context=market_context,
                technical_signal=(
                    technical_signals.get(candidate.ticker)
                    if technical_signals is not None
                    else None
                ),
            )
            decisions.append(decision)
        
        # Log summary
        buys = sum(1 for d in decisions if d.action == DecisionAction.BUY)
        sells = sum(1 for d in decisions if d.action == DecisionAction.SELL)
        holds = sum(1 for d in decisions if d.action == DecisionAction.HOLD)
        
        logger.info(f"LLM batch decisions: {buys} BUY, {sells} SELL, {holds} HOLD")
        
        return decisions

    def _build_technical_context(
        self,
        candidate: UniverseCandidate,
        technical_signal: Optional[TechnicalSignal],
    ) -> dict:
        """
        Build technical indicators payload for LLM prompt.

        Notes:
        - Indicators are computed on 1h candles by current analyzer pipeline.
        - Include analyzer parameters so model understands feature provenance.
        """
        signal = technical_signal
        return {
            "candles_interval_minutes": 60,
            "candles_interval_label": "1h",
            "history_days": self.settings.technical.history_days,
            "params": {
                "rsi_period": self.settings.technical.rsi_period,
                "rsi_overbought": self.settings.technical.rsi_overbought,
                "rsi_oversold": self.settings.technical.rsi_oversold,
                "macd_fast": self.settings.technical.macd_fast,
                "macd_slow": self.settings.technical.macd_slow,
                "macd_signal": self.settings.technical.macd_signal,
                "volume_avg_period": self.settings.technical.volume_avg_period,
            },
            "features": {
                "rsi": signal.rsi if signal else candidate.rsi,
                "macd": signal.macd if signal else None,
                "macd_signal": signal.macd_signal if signal else None,
                "macd_histogram": (
                    signal.macd_histogram if signal else candidate.macd_histogram
                ),
                "volume_ratio": signal.volume_ratio if signal else None,
                "composite_score": (
                    signal.composite_score if signal else candidate.composite_score
                ),
                "direction": (
                    signal.direction.value if signal is not None else candidate.direction.value
                ),
                "confidence": signal.confidence if signal else None,
                "rsi_extreme": signal.rsi_extreme if signal else None,
                "macd_crossover": signal.macd_crossover if signal else None,
                "volume_spike": signal.volume_spike if signal else None,
            },
        }

