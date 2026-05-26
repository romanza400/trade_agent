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
from moex_signals import compute_price_dynamics, compute_amplitude_score

# Pass-2 review types are imported lazily inside the two-pass method to keep
# the default import path free of news-agent dependencies (mirrors _get_news_agent).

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
                pass1_max_tokens=settings.news.pass1_max_tokens,
                pass1_thinking_disabled=settings.news.pass1_thinking_disabled,
                pass2_model=settings.news.pass2_model,
                timeout_sec=settings.news.llm_timeout_sec,
                pass2_timeout_sec=settings.news.llm_pass2_timeout_sec,
                pass2_max_tokens=settings.news.pass2_max_tokens,
                pass2_reasoning_enabled=settings.news.pass2_reasoning_enabled,
                pass2_reasoning_exclude=settings.news.pass2_reasoning_exclude,
                pass2_reasoning_effort=settings.news.pass2_reasoning_effort,
                pass2_reasoning_max_tokens=settings.news.pass2_reasoning_max_tokens,
                pass2_market_news_enabled=settings.news.pass2_market_news_enabled,
                pass2_market_news_model=settings.news.pass2_market_news_model,
                pass2_market_news_max_tokens=settings.news.pass2_market_news_max_tokens,
                pass2_market_news_max_results=settings.news.pass2_market_news_max_results,
                pass2_market_news_timeout_sec=settings.news.pass2_market_news_timeout_sec,
                pass2_market_news_query=settings.news.pass2_market_news_query,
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
        price_dynamics_data: Optional[dict] = None,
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
                    candidate, technical_signal, price_dynamics_data=price_dynamics_data
                ),
            )

            trade_decision = self._news_decision_to_trade(candidate, decision)
            logger.info(
                f"LLM decision for {candidate.ticker}: {trade_decision.action.value} "
                f"(confidence: {decision.confidence}/10, llm_action: {decision.action})"
            )
            return trade_decision

        except Exception as e:
            logger.error(f"LLM decision failed for {candidate.ticker}: {e}")
            return self._decide_rule_based_from_boosting(candidate, boosting_signal)

    def _news_decision_to_trade(
        self,
        candidate: UniverseCandidate,
        news_decision,
        extra_reason: Optional[str] = None,
    ) -> TradeDecision:
        """
        Convert a NewsAgentDecision (LLM raw output) into a TradeDecision.

        Applies the ``news.min_confidence`` cutoff: actions with confidence below
        the threshold collapse to HOLD. Confidence is rescaled from 0..10 (LLM)
        to 0..1 (TradeDecision).
        """
        action = DecisionAction.HOLD
        if news_decision.confidence >= self.settings.news.min_confidence:
            if news_decision.action == "long":
                action = DecisionAction.BUY
            elif news_decision.action == "short":
                action = DecisionAction.SELL

        reasons = [news_decision.summary]
        reasons.extend(news_decision.reasons[:3])
        if news_decision.risk_flags:
            reasons.append(f"Risk flags: {', '.join(news_decision.risk_flags[:3])}")
        if extra_reason:
            reasons.append(extra_reason)

        return TradeDecision(
            ticker=candidate.ticker,
            timestamp=datetime.now(tz=TZ),
            action=action,
            confidence=news_decision.confidence / 10.0,
            reason="; ".join(reasons),
            technical_signal=None,
        )
    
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

    def batch_decide_with_llm_two_pass(
        self,
        candidates: list[UniverseCandidate],
        boosting_signals: dict[str, BoostingSignal],
        current_prices: dict[str, float],
        cash_rub: float,
        open_positions: int,
        market_context: Optional[dict] = None,
        technical_signals: Optional[dict[str, TechnicalSignal]] = None,
        portfolio_constraints: Optional[dict] = None,
        price_dynamics: Optional[dict[str, dict]] = None,
    ) -> list[TradeDecision]:
        """
        Two-pass LLM decision flow:

        Pass 1: per-ticker LLM call (same as ``batch_decide_with_llm``) but we keep
                the raw ``NewsAgentDecision`` instead of immediately converting it.
        Pass 2: a single ``review_universe`` call where the LLM sees compact
                summaries of all 20 Pass-1 decisions together and can recalibrate
                confidence / nudge borderline action across the portfolio.

        On any Pass-2 failure we silently fall back to the Pass-1 results, so the
        bot never regresses below the previous behaviour.
        """
        if not bool(getattr(self.settings.news, "two_pass_enabled", True)):
            logger.info(
                "Two-pass disabled by settings.news.two_pass_enabled=false — "
                "falling back to single-pass batch_decide_with_llm"
            )
            return self.batch_decide_with_llm(
                candidates=candidates,
                boosting_signals=boosting_signals,
                current_prices=current_prices,
                cash_rub=cash_rub,
                open_positions=open_positions,
                market_context=market_context,
                technical_signals=technical_signals,
            )

        news_agent = _get_news_agent()
        if news_agent is None or not self.settings.news.enabled:
            logger.warning(
                "Two-pass requested but news agent unavailable — "
                "falling back to single-pass batch_decide_with_llm"
            )
            return self.batch_decide_with_llm(
                candidates=candidates,
                boosting_signals=boosting_signals,
                current_prices=current_prices,
                cash_rub=cash_rub,
                open_positions=open_positions,
                market_context=market_context,
                technical_signals=technical_signals,
            )

        # ---------- Pass 1: per-ticker, capture raw NewsAgentDecision ----------
        from moex_news import UniverseReviewItem  # local import keeps top-level clean

        pass1_pairs: list[tuple[UniverseCandidate, object]] = []  # (candidate, NewsAgentDecision)
        pass1_fallback_decisions: dict[str, TradeDecision] = {}  # rule-based fallbacks

        for candidate in candidates:
            signal = boosting_signals.get(candidate.ticker)
            price = current_prices.get(candidate.ticker)
            if signal is None:
                logger.warning(
                    f"No boosting signal for {candidate.ticker}, using neutral fallback"
                )
                fallback_close = (
                    float(price) if price is not None and price > 0 else 1.0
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
                price = float(signal.close_price)

            tech_sig = (
                technical_signals.get(candidate.ticker)
                if technical_signals is not None
                else None
            )

            try:
                tech_ctx = self._build_technical_context(candidate, tech_sig)
                # Inject price_dynamics into technical_context payload
                if price_dynamics and candidate.ticker in price_dynamics:
                    tech_ctx["price_dynamics"] = price_dynamics[candidate.ticker]
                news_decision, _meta = news_agent.decide(
                    ticker=candidate.ticker,
                    current_price=float(price),
                    boosting_proba_up=signal.proba_up,
                    cash_rub=cash_rub,
                    open_positions=open_positions,
                    market_context=market_context or {},
                    technical_context=tech_ctx,
                )
                pass1_pairs.append((candidate, news_decision))
            except Exception as e:
                logger.error(
                    f"Pass 1 LLM failed for {candidate.ticker}: {e} — using rule-based"
                )
                pass1_fallback_decisions[candidate.ticker] = (
                    self._decide_rule_based_from_boosting(candidate, signal)
                )

        # ---------- Pass 2: single portfolio review call ----------
        review_items: list[UniverseReviewItem] = []
        review_ranked_items: list[tuple[float, int, UniverseReviewItem]] = []
        for candidate, news_decision in pass1_pairs:
            tech_sig = (
                technical_signals.get(candidate.ticker)
                if technical_signals is not None
                else None
            )
            tech_dir = tech_sig.direction.value if tech_sig else candidate.direction.value
            tech_score = (
                float(tech_sig.composite_score) if tech_sig else float(candidate.composite_score)
            )
            signal = boosting_signals.get(candidate.ticker)
            proba_up = float(signal.proba_up) if signal else 0.5

            # Compute amplitude_score from price_dynamics for Pass 2
            amp_score = None
            if price_dynamics and candidate.ticker in price_dynamics:
                amp_score = compute_amplitude_score(price_dynamics[candidate.ticker])

            review_item = UniverseReviewItem(
                ticker=candidate.ticker,
                boosting_proba_up=proba_up,
                technical_direction=tech_dir,
                technical_composite_score=tech_score,
                pass1_action=news_decision.action,
                pass1_confidence=int(news_decision.confidence),
                pass1_summary=news_decision.summary or "",
                pass1_risk_flags=list(news_decision.risk_flags or []),
                amplitude_score=amp_score,
            )
            action = str(news_decision.action)
            conf_score = max(0.0, min(10.0, float(news_decision.confidence))) / 10.0
            if action == "long":
                ml_signed = (proba_up - 0.5) * 2.0
                action_bonus = 0.25
            elif action == "short":
                ml_signed = (0.5 - proba_up) * 2.0
                action_bonus = 0.25
            else:
                ml_signed = -0.25
                action_bonus = 0.0
            ml_bonus = max(-0.25, min(1.0, ml_signed))
            amp_bonus = float(amp_score or 0.0) * 0.10
            review_ranked_items.append(
                (conf_score + ml_bonus + action_bonus + amp_bonus, len(review_ranked_items), review_item)
            )

        pass2_top_n = max(0, int(getattr(self.settings.news, "pass2_top_n", 10)))
        if pass2_top_n > 0 and len(review_ranked_items) > pass2_top_n:
            selected_ranked = sorted(
                review_ranked_items, key=lambda item: item[0], reverse=True
            )[:pass2_top_n]
            selected_order = {idx for _score, idx, _item in selected_ranked}
            review_items = [
                item
                for _score, idx, item in review_ranked_items
                if idx in selected_order
            ]
            logger.info(
                "Pass-2 shortlist: selected top %s/%s candidates for review: %s",
                len(review_items),
                len(review_ranked_items),
                [item.ticker for item in review_items],
            )
        else:
            review_items = [item for _score, _idx, item in review_ranked_items]

        constraints = portfolio_constraints or {
            "target_positions": int(self.settings.schedule.rebalance_top_n),
            "max_shorts": int(self.settings.schedule.rebalance_max_shorts),
            "available_cash_rub": float(cash_rub),
        }

        reviewed: dict = {}
        if review_items:
            try:
                reviewed = news_agent.review_universe(
                    items=review_items,
                    portfolio_constraints=constraints,
                    market_context=market_context or {},
                )
            except Exception as e:
                logger.warning(
                    "Pass 2 review_universe failed (pass2_fallback_to_pass1): "
                    f"{e} — using Pass 1 results as-is"
                )
                reviewed = {}

        # ---------- Merge: apply Pass-2 revisions and build final TradeDecisions ----------
        final_decisions: list[TradeDecision] = []
        # Rows for the consolidated Pass-2 summary table (one per ticker).
        # Each row: (ticker, proba_up, tech_dir, p1_action, p1_conf, p2_action, p2_conf, delta_reason)
        summary_rows: list[tuple[str, float, str, str, int, str, int, str]] = []

        for candidate in candidates:
            ticker = candidate.ticker
            if ticker in pass1_fallback_decisions:
                fb = pass1_fallback_decisions[ticker]
                signal = boosting_signals.get(ticker)
                proba_up = float(signal.proba_up) if signal else 0.5
                summary_rows.append(
                    (ticker, proba_up, candidate.direction.value,
                     "fallback", int(fb.confidence * 10), "fallback",
                     int(fb.confidence * 10), "rule-based (Pass-1 LLM failed)")
                )
                final_decisions.append(fb)
                continue

            news_decision = next(
                (nd for cand, nd in pass1_pairs if cand.ticker == ticker), None
            )
            if news_decision is None:
                logger.warning(
                    f"Missing Pass-1 result for {ticker}; rule-based fallback"
                )
                signal = boosting_signals.get(ticker)
                if signal is None:
                    continue
                final_decisions.append(
                    self._decide_rule_based_from_boosting(candidate, signal)
                )
                continue

            signal = boosting_signals.get(ticker)
            proba_up = float(signal.proba_up) if signal else 0.5
            tech_sig = (
                technical_signals.get(ticker)
                if technical_signals is not None
                else None
            )
            tech_dir = tech_sig.direction.value if tech_sig else candidate.direction.value

            revision = reviewed.get(ticker)
            if revision is None:
                # No Pass-2 revision — keep Pass 1 verbatim.
                final_decisions.append(
                    self._news_decision_to_trade(candidate, news_decision)
                )
                summary_rows.append(
                    (ticker, proba_up, tech_dir,
                     news_decision.action, int(news_decision.confidence),
                     news_decision.action, int(news_decision.confidence),
                     "без пересмотра (Pass-2 не вернул запись)")
                )
                continue

            # Apply Pass-2 revision: replace action + confidence on a clone of news_decision.
            revised_news = type(news_decision)(
                action=revision.action,
                summary=news_decision.summary,
                confidence=revision.confidence,
                reasons=list(news_decision.reasons),
                risk_flags=list(news_decision.risk_flags),
            )
            extra = (
                f"Pass2 {news_decision.action}/{news_decision.confidence}"
                f" → {revision.action}/{revision.confidence}: {revision.delta_reason}"
            )
            trade_decision = self._news_decision_to_trade(
                candidate, revised_news, extra_reason=extra
            )
            logger.info(
                "REBALANCE pass2 %s proba_up=%.3f tech=%s: %s/%s → %s/%s (%s)",
                ticker,
                proba_up,
                tech_dir,
                news_decision.action,
                news_decision.confidence,
                revision.action,
                revision.confidence,
                revision.delta_reason or "no reason",
            )
            final_decisions.append(trade_decision)
            summary_rows.append(
                (ticker, proba_up, tech_dir,
                 news_decision.action, int(news_decision.confidence),
                 revision.action, int(revision.confidence),
                 revision.delta_reason or "")
            )

        self._log_pass2_summary_table(summary_rows)

        # Log summary like batch_decide_with_llm
        buys = sum(1 for d in final_decisions if d.action == DecisionAction.BUY)
        sells = sum(1 for d in final_decisions if d.action == DecisionAction.SELL)
        holds = sum(1 for d in final_decisions if d.action == DecisionAction.HOLD)
        logger.info(
            "LLM two-pass decisions: %s BUY, %s SELL, %s HOLD "
            "(pass1_llm=%s, pass1_fallback=%s, pass2_revised=%s)",
            buys, sells, holds,
            len(pass1_pairs), len(pass1_fallback_decisions), len(reviewed),
        )
        return final_decisions

    @staticmethod
    def _log_pass2_summary_table(
        rows: list[tuple[str, float, str, str, int, str, int, str]],
    ) -> None:
        """
        Log a single consolidated Pass-2 review table (sorted by p2 confidence desc).

        Each row: (ticker, proba_up, tech_dir, p1_action, p1_conf, p2_action, p2_conf, delta_reason).
        """
        if not rows:
            return

        sorted_rows = sorted(rows, key=lambda r: (r[6], r[1]), reverse=True)
        header = (
            f"{'#':>2}  {'ticker':<6}  {'proba_up':>8}  {'tech':<8}  "
            f"{'p1->p2 action':<16}  {'p1->p2 conf':<12}  {'Δ':>3}  delta_reason"
        )
        lines = ["REBALANCE pass2 summary (sorted by pass2_confidence desc):", header]
        for rank, (ticker, proba_up, tech_dir, p1a, p1c, p2a, p2c, reason) in enumerate(
            sorted_rows, start=1
        ):
            delta = p2c - p1c
            delta_str = f"{delta:+d}" if delta != 0 else " 0"
            action_str = f"{p1a:>5}->{p2a:<5}"
            conf_str = f"{p1c:>2}->{p2c:<2}"
            lines.append(
                f"{rank:>2}  {ticker:<6}  {proba_up:>8.3f}  {tech_dir:<8}  "
                f"{action_str:<16}  {conf_str:<12}  {delta_str:>3}  {reason}"
            )
        logger.info("\n".join(lines))

    def _build_technical_context(
        self,
        candidate: UniverseCandidate,
        technical_signal: Optional[TechnicalSignal],
        price_dynamics_data: Optional[dict] = None,
    ) -> dict:
        """
        Build technical indicators payload for LLM prompt.

        Notes:
        - Indicators are computed on 1h candles by current analyzer pipeline.
        - Include analyzer parameters so model understands feature provenance.
        - price_dynamics: daily OHLC-based volatility/trend metrics (may be None).
        """
        signal = technical_signal
        result = {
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
        if price_dynamics_data is not None:
            result["price_dynamics"] = price_dynamics_data
        return result

