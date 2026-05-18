# BORROWED from team-40-romalev/prod_files/src/predict_ticker.py
# Adapted to be a reusable class for the application
"""
Boosting model predictor for MOEX trading.

Provides probability predictions for price direction using a trained LightGBM model.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from moex_boosting.pipeline import (
    BuildConfig,
    align_features,
    build_inference_frame,
    init_token_from_env,
)

logger = logging.getLogger(__name__)


@dataclass
class BoostingPrediction:
    """Result of a boosting model prediction."""
    ticker: str
    datetime: str
    close: float
    proba_up: float  # Probability that price will go up
    pred_up: bool    # Binary prediction (proba >= 0.5)
    
    @property
    def signal_strength(self) -> float:
        """Signal strength: distance from 0.5 (neutral)."""
        return abs(self.proba_up - 0.5) * 2  # 0 to 1 scale
    
    @property
    def is_bullish(self) -> bool:
        """Whether prediction is bullish (proba > 0.5)."""
        return self.proba_up > 0.5
    
    @property
    def is_strong_signal(self) -> bool:
        """Whether this is a strong signal (proba >= 0.58 or <= 0.42)."""
        return self.proba_up >= 0.58 or self.proba_up <= 0.42


class BoostingPredictor:
    """
    Predictor using trained LightGBM model for price direction.
    
    Uses 3-hour candles and predicts if price will be higher after 3 candles (9 hours).
    
    Interpretation of proba_up:
    - >= 0.58: Strong bullish signal
    - 0.50 to 0.58: Weak/uncertain signal  
    - < 0.50: Bearish signal (consider short)
    """
    
    def __init__(
        self,
        model_path: str = "config/artifacts/model.pkl",
        features_path: str = "config/artifacts/features.pkl",
        fill_values_path: Optional[str] = "config/artifacts/fill_values.pkl",
        cache_dir: str = "data/cache",
        moex_key_env: str = "MOEX_KEY",
    ):
        """
        Initialize the predictor.
        
        Args:
            model_path: Path to trained model pickle
            features_path: Path to feature names pickle
            fill_values_path: Path to fill values pickle (optional)
            cache_dir: Directory for caching downloaded data
            moex_key_env: Environment variable name for ALGOPACK token
        """
        self.model_path = Path(model_path)
        self.features_path = Path(features_path)
        self.fill_values_path = Path(fill_values_path) if fill_values_path else None
        self.cache_dir = cache_dir
        self.moex_key_env = moex_key_env
        
        self._model = None
        self._feature_names: Optional[list[str]] = None
        self._fill_values: Optional[Dict[str, float]] = None
        self._initialized = False
    
    def _load_pickle(self, path: Path) -> Any:
        """Load a pickle file."""
        with path.open("rb") as f:
            return pickle.load(f)
    
    def initialize(self) -> None:
        """Initialize the predictor by loading model and features."""
        if self._initialized:
            return
            
        # Initialize ALGOPACK token
        try:
            init_token_from_env(self.moex_key_env)
        except RuntimeError as e:
            logger.warning(f"ALGOPACK token not available: {e}")
        
        # Load model
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        self._model = self._load_pickle(self.model_path)
        logger.info(f"Loaded model from {self.model_path}")
        
        # Load feature names
        if not self.features_path.exists():
            raise FileNotFoundError(f"Features file not found: {self.features_path}")
        self._feature_names = self._load_pickle(self.features_path)
        if not isinstance(self._feature_names, list):
            raise ValueError("features.pkl must contain a list of feature names")
        logger.info(f"Loaded {len(self._feature_names)} feature names")
        
        # Load fill values (optional)
        if self.fill_values_path and self.fill_values_path.exists():
            fv = self._load_pickle(self.fill_values_path)
            if isinstance(fv, dict):
                self._fill_values = fv
                logger.info(f"Loaded fill values for {len(self._fill_values)} features")
        
        self._initialized = True
    
    def predict(
        self,
        ticker: str,
        lookback_days: int = 45,
        warmup_days: int = 180,
        end_date: Optional[date] = None,
    ) -> BoostingPrediction:
        """
        Generate a prediction for a single ticker.
        
        Args:
            ticker: Stock ticker symbol
            lookback_days: Number of days of data to use
            warmup_days: Warmup period for indicator calculation
            end_date: End date for prediction (default: today)
            
        Returns:
            BoostingPrediction with probability and signals
        """
        if not self._initialized:
            self.initialize()
        
        end_dt = end_date or date.today()
        start_dt = end_dt - timedelta(days=lookback_days)
        
        ticker = ticker.upper()
        logger.info(f"Building features for {ticker} ({start_dt} to {end_dt})")
        
        # Build feature frame
        cfg = BuildConfig(
            ticker=ticker,
            start=start_dt,
            end=end_dt,
            warmup_days=warmup_days,
            cache_dir=self.cache_dir,
        )
        
        full_df = build_inference_frame(cfg)
        if full_df.empty:
            raise RuntimeError(f"No data available for {ticker}")
        
        # Get latest row for prediction
        last_row = full_df.tail(1).copy()
        x_last = align_features(last_row, self._feature_names, fill_values=self._fill_values)
        
        # Predict
        proba = float(self._model.predict_proba(x_last)[0, 1])
        pred = proba >= 0.5
        
        prediction = BoostingPrediction(
            ticker=ticker,
            datetime=str(last_row["datetime"].iloc[0]),
            close=float(last_row["close"].iloc[0]),
            proba_up=proba,
            pred_up=pred,
        )
        
        logger.info(
            f"Prediction for {ticker}: proba_up={proba:.4f}, "
            f"pred_up={pred}, signal_strength={prediction.signal_strength:.2f}"
        )
        
        return prediction
    
    def predict_batch(
        self,
        tickers: list[str],
        lookback_days: int = 45,
        warmup_days: int = 180,
        end_date: Optional[date] = None,
    ) -> Dict[str, BoostingPrediction]:
        """
        Generate predictions for multiple tickers.
        
        Args:
            tickers: List of stock ticker symbols
            lookback_days: Number of days of data to use
            warmup_days: Warmup period for indicator calculation
            end_date: End date for prediction (default: today)
            
        Returns:
            Dict mapping ticker to BoostingPrediction
        """
        predictions = {}
        
        for ticker in tickers:
            try:
                pred = self.predict(
                    ticker=ticker,
                    lookback_days=lookback_days,
                    warmup_days=warmup_days,
                    end_date=end_date,
                )
                predictions[ticker] = pred
            except Exception as e:
                logger.error(f"Failed to predict for {ticker}: {e}")
                continue
        
        return predictions

