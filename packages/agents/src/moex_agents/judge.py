"""Judge Agent - makes final BUY/SELL/HOLD decisions."""

import logging
from datetime import datetime
from typing import Optional

from moex_core import (
    DecisionAction,
    Settings,
    SignalDirection,
    TechnicalSignal,
    TradeDecision,
    UniverseCandidate,
    get_settings,
)

logger = logging.getLogger(__name__)


class JudgeAgent:
    """
    Rule-based Judge Agent for MVP.
    
    Makes BUY/SELL/HOLD decisions based on technical signals.
    In Phase 2, this will be enhanced with LLM-based reasoning.
    
    Decision logic:
    - BUY: Bullish signal with confidence > 0.6
    - SELL: Bearish signal with confidence > 0.6
    - HOLD: Neutral or low confidence
    """
    
    # Thresholds for decision making
    BUY_THRESHOLD = 0.6
    SELL_THRESHOLD = -0.6
    MIN_CONFIDENCE = 0.5
    
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
    
    def decide(
        self,
        candidate: UniverseCandidate,
        technical_signal: TechnicalSignal,
    ) -> TradeDecision:
        """
        Make a trading decision for a candidate.
        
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
            timestamp=datetime.now(),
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
        Evaluate signals and determine action.
        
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
        Make decisions for multiple candidates.
        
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

