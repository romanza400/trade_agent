"""Technical analysis using pandas-ta indicators."""

import logging
import os
from datetime import datetime
from typing import Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pandas_ta as ta

from moex_core import Settings, SignalDirection, TechnicalSignal, get_settings

logger = logging.getLogger(__name__)
TZ = ZoneInfo(os.environ.get("TZ", "UTC"))

class TechnicalAnalyzer:
    """
    Technical analysis engine using RSI, MACD, and volume indicators.
    
    Produces TechnicalSignal objects with directional forecasts and confidence scores.
    """
    
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.tech = self.settings.technical
    
    def analyze(self, df: pd.DataFrame, ticker: str) -> Optional[TechnicalSignal]:
        """
        Analyze OHLCV data and produce a technical signal.
        
        Args:
            df: DataFrame with columns [open, high, low, close, volume]
            ticker: Ticker symbol
            
        Returns:
            TechnicalSignal with analysis results, or None if insufficient data
        """
        if df.empty or len(df) < self.tech.macd_slow + self.tech.macd_signal:
            logger.warning(f"Insufficient data for {ticker}: {len(df)} rows")
            return None
        try:
            # Ensure we're working with float types
            close = df["close"].astype(float)
            volume = df["volume"].astype(float)
            # Calculate RSI
            rsi_series = ta.rsi(close, length=self.tech.rsi_period)
            rsi = float(rsi_series.iloc[-1]) if rsi_series is not None and not rsi_series.empty else None
            # Calculate MACD
            macd_df = ta.macd(
                close,
                fast=self.tech.macd_fast,
                slow=self.tech.macd_slow,
                signal=self.tech.macd_signal,
            )
            macd_val = None
            macd_signal_val = None
            macd_hist = None
            
            if macd_df is not None and not macd_df.empty:
                macd_col = f"MACD_{self.tech.macd_fast}_{self.tech.macd_slow}_{self.tech.macd_signal}"
                signal_col = f"MACDs_{self.tech.macd_fast}_{self.tech.macd_slow}_{self.tech.macd_signal}"
                hist_col = f"MACDh_{self.tech.macd_fast}_{self.tech.macd_slow}_{self.tech.macd_signal}"
                
                if macd_col in macd_df.columns:
                    macd_val = float(macd_df[macd_col].iloc[-1])
                if signal_col in macd_df.columns:
                    macd_signal_val = float(macd_df[signal_col].iloc[-1])
                if hist_col in macd_df.columns:
                    macd_hist = float(macd_df[hist_col].iloc[-1])
            # Calculate volume ratio
            avg_volume = volume.rolling(window=self.tech.volume_avg_period).mean()
            current_volume = float(volume.iloc[-1])
            avg_vol = float(avg_volume.iloc[-1]) if not pd.isna(avg_volume.iloc[-1]) else current_volume
            volume_ratio = current_volume / avg_vol if avg_vol > 0 else 1.0
            # Determine signal characteristics
            rsi_extreme = False
            macd_crossover = False
            volume_spike = volume_ratio > 1.0
            # RSI extremes
            if rsi is not None:
                rsi_extreme = rsi < self.tech.rsi_oversold or rsi > self.tech.rsi_overbought
            # MACD crossover (check if histogram changed sign recently)
            if macd_df is not None and len(macd_df) >= 2:
                hist_col = f"MACDh_{self.tech.macd_fast}_{self.tech.macd_slow}_{self.tech.macd_signal}"
                if hist_col in macd_df.columns:
                    prev_hist = float(macd_df[hist_col].iloc[-2])
                    curr_hist = float(macd_df[hist_col].iloc[-1])
                    # Crossover if signs are different
                    macd_crossover = (prev_hist < 0 < curr_hist) or (prev_hist > 0 > curr_hist)
            # Calculate composite score and direction
            direction, confidence, composite_score = self._calculate_signal(
                rsi, macd_hist, volume_ratio, rsi_extreme, macd_crossover, volume_spike
            )
            return TechnicalSignal(
                ticker=ticker,
                timestamp=datetime.now(tz=TZ),
                direction=direction,
                confidence=confidence,
                rsi=rsi,
                macd=macd_val,
                macd_signal=macd_signal_val,
                macd_histogram=macd_hist,
                volume_ratio=volume_ratio,
                composite_score=composite_score,
                rsi_extreme=rsi_extreme,
                macd_crossover=macd_crossover,
                volume_spike=volume_spike,
            )
            
        except Exception as e:
            logger.error(f"Error analyzing {ticker}: {e}")
            return None
    
    def _calculate_signal(
        self,
        rsi: Optional[float],
        macd_hist: Optional[float],
        volume_ratio: float,
        rsi_extreme: bool,
        macd_crossover: bool,
        volume_spike: bool,
    ) -> tuple[SignalDirection, float, float]:
        """
        Calculate signal direction, confidence, and composite score.
        
        Scoring logic:
        - RSI: Weight 0.4
          - < 30: +1 (oversold, bullish)
          - > 70: -1 (overbought, bearish)
          - 30-70: Scaled linearly from -1 to +1 around 50
        
        - MACD histogram: Weight 0.4
          - Positive: +1 (bullish momentum)
          - Negative: -1 (bearish momentum)
          - Magnitude affects strength
        
        - Volume: Weight 0.2
          - Above average with bullish indicators: confirms signal
          - Above average with bearish indicators: confirms signal
        
        Returns:
            (direction, confidence, composite_score)
        """
        scores = []
        weights = []
        
        # RSI component (weight: 0.4)
        if rsi is not None:
            if rsi < self.tech.rsi_oversold:
                rsi_score = 1.0  # Strong bullish
            elif rsi > self.tech.rsi_overbought:
                rsi_score = -1.0  # Strong bearish
            else:
                # Linear scale: 30->1, 50->0, 70->-1
                rsi_score = (50 - rsi) / 20
                rsi_score = max(-1.0, min(1.0, rsi_score))
            
            scores.append(rsi_score)
            weights.append(0.4)
        
        # MACD histogram component (weight: 0.4)
        if macd_hist is not None:
            # Normalize MACD histogram (typical range varies, use tanh for bounded scaling)
            macd_score = np.tanh(macd_hist * 10)  # Scale factor determined empirically
            scores.append(macd_score)
            weights.append(0.4)
        
        # Volume component (weight: 0.2)
        # Volume confirms direction of other signals
        if scores:
            avg_score = sum(s * w for s, w in zip(scores, weights)) / sum(weights)
            # If volume is high and we have a directional signal, boost confidence
            if volume_spike:
                vol_score = 0.5 * np.sign(avg_score) if abs(avg_score) > 0.2 else 0
            else:
                vol_score = 0
            scores.append(vol_score)
            weights.append(0.2)
        
        # Calculate weighted composite score
        if not scores:
            return SignalDirection.NEUTRAL, 0.5, 0.0
        
        composite_score = sum(s * w for s, w in zip(scores, weights)) / sum(weights)
        composite_score = max(-1.0, min(1.0, composite_score))
        
        # Determine direction
        if composite_score > 0.2:
            direction = SignalDirection.BULLISH
        elif composite_score < -0.2:
            direction = SignalDirection.BEARISH
        else:
            direction = SignalDirection.NEUTRAL
        
        # Calculate confidence (0-1 scale)
        # Higher confidence for extreme RSI + MACD crossover + volume spike
        confidence = abs(composite_score)
        
        # Boost confidence for confirmation
        if rsi_extreme and macd_crossover:
            confidence = min(1.0, confidence * 1.3)
        if volume_spike and abs(composite_score) > 0.3:
            confidence = min(1.0, confidence * 1.1)
        
        return direction, round(confidence, 3), round(composite_score, 3)
    
    def get_volume_stats(self, df: pd.DataFrame) -> dict:
        """Get volume statistics for universe screening."""
        if df.empty:
            return {"avg_20d": 0, "current": 0, "ratio": 0}
        
        volume = df["volume"].astype(float)
        avg_20d = float(volume.rolling(window=self.tech.volume_avg_period).mean().iloc[-1])
        current = float(volume.iloc[-1])
        
        return {
            "avg_20d": avg_20d,
            "current": current,
            "ratio": current / avg_20d if avg_20d > 0 else 1.0,
        }


def compute_price_dynamics(df: pd.DataFrame) -> dict[str, float | None]:
    """
    Compute price dynamics metrics from OHLCV candles.

    If input candles are intraday (detected by multiple rows per calendar day),
    they are first resampled to daily bars (open=first, high=max, low=min, close=last).

    Requires at least 11 daily bars to produce values; otherwise returns all None.

    Returns dict with keys:
        range_pct_5d, signed_return_5d, avg_daily_range_pct, trendiness
    """
    none_result: dict[str, float | None] = {
        "range_pct_5d": None,
        "signed_return_5d": None,
        "avg_daily_range_pct": None,
        "trendiness": None,
    }

    if df.empty or len(df) < 2:
        return none_result

    work = df.copy()

    # Ensure timestamp column exists and is datetime
    if "timestamp" in work.columns:
        work["timestamp"] = pd.to_datetime(work["timestamp"])
        work = work.set_index("timestamp")
    elif not isinstance(work.index, pd.DatetimeIndex):
        return none_result

    # Detect intraday data: if multiple rows share the same calendar date, resample
    dates_series = work.index.normalize()
    if dates_series.nunique() < len(work):
        # Intraday → aggregate to daily
        work = work.resample("1D").agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
        }).dropna(subset=["close"])

    if len(work) < 11:
        return none_result

    # Ensure float types
    high = work["high"].astype(float)
    low = work["low"].astype(float)
    close = work["close"].astype(float)

    close_today = float(close.iloc[-1])
    if close_today <= 0:
        return none_result

    # 1) range_pct_5d
    max_high_5d = float(high.iloc[-5:].max())
    min_low_5d = float(low.iloc[-5:].min())
    range_pct_5d = (max_high_5d - min_low_5d) / close_today

    # 2) signed_return_5d
    close_5d_ago = float(close.iloc[-6])  # 5 trading days ago (index -6 gives close 5 days back)
    if close_5d_ago <= 0:
        return none_result
    signed_return_5d = (close_today - close_5d_ago) / close_5d_ago

    # 3) avg_daily_range_pct (average over last 10 days)
    daily_range = (high - low) / close
    avg_daily_range_pct = float(daily_range.iloc[-10:].mean())

    # 4) trendiness
    if range_pct_5d > 0:
        trendiness = abs(signed_return_5d) / range_pct_5d
    else:
        trendiness = 0.0

    return {
        "range_pct_5d": round(range_pct_5d, 6),
        "signed_return_5d": round(signed_return_5d, 6),
        "avg_daily_range_pct": round(avg_daily_range_pct, 6),
        "trendiness": round(min(trendiness, 1.0), 6),
    }


def compute_amplitude_score(price_dynamics: dict[str, float | None]) -> float | None:
    """
    Aggregate price_dynamics into a single amplitude score in [0, 1].

    The score combines weekly range, daily amplitude, and trend quality into
    one number that tells "how tradeable / how much this asset moves".

    Interpretation:
        0.00–0.20  — sleeping / sideways (боковик, актив почти не двигается)
        0.20–0.40  — low activity (слабое движение, мало потенциала за 1–2 дня)
        0.40–0.60  — moderate (нормальное движение, базовый кандидат)
        0.60–0.80  — active (хороший размах + выраженный тренд)
        0.80–1.00  — very active (сильное направленное движение, лучшие кандидаты)

    Returns None if any of the required fields are None (insufficient data).
    """
    range_5d = price_dynamics.get("range_pct_5d")
    avg_daily = price_dynamics.get("avg_daily_range_pct")
    trendiness = price_dynamics.get("trendiness")

    if range_5d is None or avg_daily is None or trendiness is None:
        return None

    # Normalize each component to [0, 1]:
    # range_pct_5d: typical good range is ~3-5%; cap at 6%
    range_norm = min(1.0, float(range_5d) / 0.06)
    # avg_daily_range_pct: typical good daily range is ~1.5-2.5%; cap at 3%
    daily_norm = min(1.0, float(avg_daily) / 0.03)
    # trendiness is already in [0, 1]
    trend_norm = float(trendiness)

    # Weighted combination:
    # 40% weekly range (overall amplitude)
    # 30% daily range (consistency of movement)
    # 30% trendiness (quality — trend vs. chop)
    raw_score = 0.40 * range_norm + 0.30 * daily_norm + 0.30 * trend_norm

    return round(min(1.0, max(0.0, raw_score)), 3)


