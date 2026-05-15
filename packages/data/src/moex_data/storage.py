"""Parquet storage for OHLCV historical data."""

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from moex_core import OHLCV, Settings, get_settings

logger = logging.getLogger(__name__)


class OHLCVStorage:
    """Parquet-based storage for OHLCV candle data."""
    
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.storage_dir = self.settings.data.data_dir / self.settings.data.parquet_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)
    
    def _get_file_path(self, ticker: str) -> Path:
        """Get the parquet file path for a ticker."""
        return self.storage_dir / f"{ticker}.parquet"
    
    def save_candles(self, ticker: str, candles: list[OHLCV]) -> None:
        """Save OHLCV candles to parquet file."""
        if not candles:
            return
        
        df = pd.DataFrame([c.model_dump() for c in candles])
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        
        # Convert Decimal to float for parquet
        for col in ["open", "high", "low", "close", "value"]:
            if col in df.columns:
                df[col] = df[col].astype(float)
        
        file_path = self._get_file_path(ticker)
        
        # If file exists, merge with existing data
        if file_path.exists():
            existing_df = pd.read_parquet(file_path)
            df = pd.concat([existing_df, df])
            df = df.drop_duplicates(subset=["ticker", "timestamp"], keep="last")
        
        df = df.sort_values("timestamp")
        df.to_parquet(file_path, index=False)
        logger.debug(f"Saved {len(candles)} candles for {ticker}")
    
    def load_candles(
        self,
        ticker: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Load OHLCV candles from parquet file."""
        file_path = self._get_file_path(ticker)
        
        if not file_path.exists():
            logger.warning(f"No data file found for {ticker}")
            return pd.DataFrame()
        
        df = pd.read_parquet(file_path)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        
        if start_date:
            df = df[df["timestamp"] >= start_date]
        if end_date:
            df = df[df["timestamp"] <= end_date]
        
        return df.sort_values("timestamp")
    
    def get_latest_timestamp(self, ticker: str) -> Optional[datetime]:
        """Get the latest timestamp in stored data for a ticker."""
        file_path = self._get_file_path(ticker)
        
        if not file_path.exists():
            return None
        
        df = pd.read_parquet(file_path, columns=["timestamp"])
        if df.empty:
            return None
        
        return pd.to_datetime(df["timestamp"].max()).to_pydatetime()
    
    def has_sufficient_history(self, ticker: str, days: int = 60) -> bool:
        """Check if we have sufficient historical data."""
        file_path = self._get_file_path(ticker)
        
        if not file_path.exists():
            return False
        
        df = pd.read_parquet(file_path, columns=["timestamp"])
        if df.empty:
            return False
        
        min_date = pd.to_datetime(df["timestamp"].min())
        required_date = datetime.now() - timedelta(days=days)
        
        return min_date <= required_date
    
    def delete_ticker_data(self, ticker: str) -> None:
        """Delete stored data for a ticker."""
        file_path = self._get_file_path(ticker)
        if file_path.exists():
            file_path.unlink()
            logger.info(f"Deleted data for {ticker}")
    
    def get_stored_tickers(self) -> list[str]:
        """Get list of tickers with stored data."""
        return [f.stem for f in self.storage_dir.glob("*.parquet")]

