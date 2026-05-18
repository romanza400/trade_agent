"""Universe Screener Agent - filters tickers based on liquidity and technicals."""

import logging
from datetime import datetime
from typing import Optional

import pandas as pd

from moex_core import (
    ALLOWED_TICKERS,
    TICKER_SECTORS,
    Settings,
    SignalDirection,
    UniverseCandidate,
    get_settings,
)
from moex_data import MoexISSClient, OHLCVStorage
from moex_signals import TechnicalAnalyzer

logger = logging.getLogger(__name__)


class UniverseScreener:
    """
    Builds a tradable universe from all allowed tickers.
    
    Current logic:
    1. Iterate through all ALLOWED_TICKERS
    2. Compute technical indicators for each ticker
    3. Return all successfully analyzed tickers (no pre-filter before LLM)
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
    
    async def screen(self) -> list[UniverseCandidate]:
        """
        Screen all allowed tickers and return candidates for LLM.
        
        Returns:
            List of UniverseCandidate objects for all analyzable tickers
        """
        logger.info("Starting universe screening...")
        candidates: list[UniverseCandidate] = []
        volume_data: dict[str, float] = {}
        
        # Collect data and calculate technicals for all allowed tickers
        for ticker in ALLOWED_TICKERS:
            try:
                # Get historical data
                df = await self._get_or_fetch_data(ticker)
                if df.empty:
                    logger.warning(f"No data for {ticker}, skipping")
                    continue
                
                # Calculate technical analysis
                signal = self.analyzer.analyze(df, ticker)
                if signal is None:
                    logger.warning(f"Could not analyze {ticker}, skipping")
                    continue
                
                # Get volume stats
                vol_stats = self.analyzer.get_volume_stats(df)
                volume_data[ticker] = vol_stats["avg_20d"]
                # Create candidate
                candidate = UniverseCandidate(
                    ticker=ticker,
                    sector=TICKER_SECTORS[ticker],
                    direction=signal.direction,
                    composite_score=signal.composite_score,
                    avg_volume_20d=vol_stats["avg_20d"],
                    current_volume=int(vol_stats["current"]),
                    rsi=signal.rsi,
                    macd_histogram=signal.macd_histogram,
                    # Keep these flags for compatibility, but do not pre-filter.
                    passes_liquidity=True,
                    passes_technical=True,
                )
                candidates.append(candidate)
                
            except Exception as e:
                logger.error(f"Error screening {ticker}: {e}")
                continue
        
        if not candidates:
            logger.warning("No candidates passed initial screening")
            return []
        
        # No pre-filter before LLM: pass all analyzed tickers.
        # LEGACY FILTERS DISABLED:
        # candidates = self._apply_liquidity_filter(candidates)
        # candidates = self._ensure_sector_diversity(candidates)
        # candidates = [c for c in candidates if c.passes_technical]
        # Keep deterministic ordering for logs/debugging.
        candidates.sort(key=lambda c: abs(c.composite_score), reverse=True)
        logger.info(
            f"Universe screening complete: {len(candidates)} candidates "
            f"from {len(set(c.sector for c in candidates))} sectors "
            "(no technical/liquidity pre-filter before LLM)"
        )
        return candidates
    
    async def _get_or_fetch_data(self, ticker: str) -> pd.DataFrame:
        """Get data from storage or fetch from API."""
        # Check if we have recent data
        history_days = self.settings.technical.history_days
        
        if self.storage.has_sufficient_history(ticker, history_days):
            return self.storage.load_candles(ticker)
        
        # Fetch from API
        logger.info(f"Fetching historical data for {ticker}")
        df = await self.moex_client.get_historical_data(
            ticker,
            days=history_days,
            interval=60,  # 1-hour candles
        )
        
        if not df.empty:
            # Store the data
            from moex_core import OHLCV
            candles = []
            for idx, row in df.iterrows():
                candles.append(OHLCV(
                    ticker=ticker,
                    timestamp=idx,
                    open=row["open"],
                    high=row["high"],
                    low=row["low"],
                    close=row["close"],
                    volume=int(row["volume"]),
                ))
            self.storage.save_candles(ticker, candles)
        
        return df
    
    def _check_technical(self, signal) -> bool:
        """LEGACY (DISABLED): technical pre-screen helper."""
        # High conviction: RSI extreme + MACD confirmation + volume spike
        if signal.rsi_extreme and signal.macd_crossover:
            return True
        
        # Medium conviction: Strong composite score
        if abs(signal.composite_score) > 0.5:
            return True
        
        # Low conviction but valid: RSI extreme or MACD crossover with volume
        if (signal.rsi_extreme or signal.macd_crossover) and signal.volume_spike:
            return True
        
        return False
    
    def _apply_liquidity_filter(
        self, candidates: list[UniverseCandidate]
    ) -> list[UniverseCandidate]:
        """LEGACY (DISABLED): liquidity filter (top percentile by volume)."""
        if not candidates:
            return []
        
        # Calculate percentile threshold
        volumes = [c.avg_volume_20d for c in candidates]
        volumes_sorted = sorted(volumes)
        
        # Top 80% means bottom 20% are excluded
        percentile_idx = int(len(volumes_sorted) * (1 - self.settings.universe.liquidity_percentile / 100))
        threshold = volumes_sorted[percentile_idx] if percentile_idx < len(volumes_sorted) else 0
        
        filtered = []
        for c in candidates:
            if c.avg_volume_20d >= threshold:
                c.passes_liquidity = True
                filtered.append(c)
            else:
                c.passes_liquidity = False
                logger.debug(f"{c.ticker} failed liquidity filter (vol: {c.avg_volume_20d:.0f})")
        
        logger.info(f"Liquidity filter: {len(filtered)}/{len(candidates)} passed")
        return filtered
    
    def _ensure_sector_diversity(
        self, candidates: list[UniverseCandidate]
    ) -> list[UniverseCandidate]:
        """LEGACY (DISABLED): ensure sector diversification."""
        min_sectors = self.settings.universe.min_sectors
        
        # Count sectors
        sector_counts: dict[str, list[UniverseCandidate]] = {}
        for c in candidates:
            sector = c.sector.value
            if sector not in sector_counts:
                sector_counts[sector] = []
            sector_counts[sector].append(c)
        
        current_sectors = len(sector_counts)
        
        if current_sectors >= min_sectors:
            return candidates
        
        # If we don't have enough sectors, we need to be less restrictive
        # This is primarily informational in MVP
        logger.warning(
            f"Only {current_sectors} sectors in universe, "
            f"minimum {min_sectors} recommended"
        )
        
        return candidates

