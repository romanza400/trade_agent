"""Technical Signal Agent - produces signals for validated candidates."""

import logging
from typing import Optional

import pandas as pd

from moex_core import Settings, TechnicalSignal, UniverseCandidate, get_settings
from moex_data import MoexISSClient, OHLCVStorage
from moex_signals import TechnicalAnalyzer

logger = logging.getLogger(__name__)


class TechnicalSignalAgent:
    """
    Produces technical signals for universe candidates.
    
    Takes universe candidates and generates detailed technical signals
    for use by the Judge Agent.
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

