"""Technical Signal Agent - produces signals for validated candidates."""
# BORROWED: Integrated with boosting model from team-40-romalev

import logging
import os
from datetime import datetime
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd

from moex_core import (
    BoostingSignal,
    Settings,
    TechnicalSignal,
    UniverseCandidate,
    get_settings,
)
from moex_data import MoexISSClient, OHLCVStorage
from moex_signals import TechnicalAnalyzer

logger = logging.getLogger(__name__)

TZ = ZoneInfo(os.environ.get("TZ", "UTC"))

# Lazy import to avoid circular dependency
_boosting_predictor = None


def _get_boosting_predictor():
    """Lazy load boosting predictor."""
    global _boosting_predictor
    if _boosting_predictor is None:
        try:
            from moex_boosting import BoostingPredictor
            settings = get_settings()
            _boosting_predictor = BoostingPredictor(
                model_path=settings.boosting.model_path,
                features_path=settings.boosting.features_path,
                fill_values_path=settings.boosting.fill_values_path,
                cache_dir=settings.boosting.cache_dir,
            )
        except Exception as e:
            logger.warning(f"Could not initialize boosting predictor: {e}")
            _boosting_predictor = False  # Mark as failed
    return _boosting_predictor if _boosting_predictor else None


class TechnicalSignalAgent:
    """
    Produces technical signals for universe candidates.
    
    Takes universe candidates and generates detailed technical signals
    for use by the Judge Agent.
    
    BORROWED: Now integrates with ML boosting model for enhanced predictions.
    """
    
    def __init__(
        self,
        moex_client: MoexISSClient,
        storage: OHLCVStorage,
        analyzer: TechnicalAnalyzer,
        settings: Optional[Settings] = None,
    ):
        self.moex_client = moex_client
        self.storage = storage
        self.analyzer = analyzer
        self.settings = settings or get_settings()
    
    async def generate_signals(
        self, candidates: list[UniverseCandidate]
    ) -> dict[str, TechnicalSignal]:
        """
        Generate technical signals for all candidates.
        
        Args:
            candidates: List of universe candidates to analyze
            
        Returns:
            Dict mapping ticker to TechnicalSignal
        """
        signals: dict[str, TechnicalSignal] = {}
        
        for candidate in candidates:
            try:
                signal = await self._analyze_candidate(candidate)
                if signal:
                    signals[candidate.ticker] = signal
            except Exception as e:
                logger.error(f"Error generating signal for {candidate.ticker}: {e}")
        
        logger.info(f"Generated {len(signals)} technical signals")
        return signals
    
    async def generate_boosting_signals(
        self, candidates: list[UniverseCandidate]
    ) -> dict[str, BoostingSignal]:
        """
        Generate boosting model signals for all candidates.
        
        BORROWED: Uses ML model from team-40-romalev.
        
        Args:
            candidates: List of universe candidates to analyze
            
        Returns:
            Dict mapping ticker to BoostingSignal
        """
        if not self.settings.boosting.enabled:
            logger.info("Boosting model disabled in settings")
            return {}
        
        predictor = _get_boosting_predictor()
        if predictor is None:
            logger.warning("Boosting predictor not available")
            return {}
        
        signals: dict[str, BoostingSignal] = {}
        
        for candidate in candidates:
            try:
                prediction = predictor.predict(
                    ticker=candidate.ticker,
                    lookback_days=self.settings.boosting.lookback_days,
                    warmup_days=self.settings.boosting.warmup_days,
                )
                
                signal = BoostingSignal(
                    ticker=candidate.ticker,
                    timestamp=datetime.now(tz=TZ),
                    proba_up=prediction.proba_up,
                    pred_up=prediction.pred_up,
                    signal_strength=prediction.signal_strength,
                    close_price=prediction.close,
                )
                signals[candidate.ticker] = signal
                
                logger.info(
                    f"Boosting signal for {candidate.ticker}: "
                    f"proba_up={prediction.proba_up:.4f}, "
                    f"strength={prediction.signal_strength:.2f}"
                )
                
            except Exception as e:
                logger.error(f"Error generating boosting signal for {candidate.ticker}: {e}")
        
        logger.info(f"Generated {len(signals)} boosting signals")
        return signals
    
    async def _analyze_candidate(
        self, candidate: UniverseCandidate
    ) -> Optional[TechnicalSignal]:
        """Analyze a single candidate and produce a signal."""
        ticker = candidate.ticker
        
        # Load historical data
        df = self.storage.load_candles(ticker)
        if df.empty:
            # Try fetching fresh data
            df = await self.moex_client.get_historical_data(
                ticker,
                days=self.settings.technical.history_days,
                interval=60,
            )
        
        if df.empty:
            logger.warning(f"No data available for {ticker}")
            return None
        
        # Run technical analysis
        signal = self.analyzer.analyze(df, ticker)
        return signal
    
    async def get_signal(self, ticker: str) -> Optional[TechnicalSignal]:
        """Get a technical signal for a single ticker."""
        df = self.storage.load_candles(ticker)
        if df.empty:
            df = await self.moex_client.get_historical_data(
                ticker,
                days=self.settings.technical.history_days,
                interval=60,
            )
        
        if df.empty:
            return None
        
        return self.analyzer.analyze(df, ticker)
    
    async def get_boosting_signal(self, ticker: str) -> Optional[BoostingSignal]:
        """Get a boosting model signal for a single ticker."""
        if not self.settings.boosting.enabled:
            return None
        
        predictor = _get_boosting_predictor()
        if predictor is None:
            return None
        
        try:
            prediction = predictor.predict(
                ticker=ticker,
                lookback_days=self.settings.boosting.lookback_days,
                warmup_days=self.settings.boosting.warmup_days,
            )
            
            return BoostingSignal(
                ticker=ticker,
                timestamp=datetime.now(tz=TZ),
                proba_up=prediction.proba_up,
                pred_up=prediction.pred_up,
                signal_strength=prediction.signal_strength,
                close_price=prediction.close,
            )
        except Exception as e:
            logger.error(f"Error getting boosting signal for {ticker}: {e}")
            return None

