"""
Adapted from team-40-romalev/prod_files/src/pipeline.py
Feature engineering pipeline for MOEX boosting model.

This module provides comprehensive feature engineering for the LightGBM model,
including technical indicators, market metrics from ALGOPACK, alerts, and dividends.
"""

from __future__ import annotations

import inspect
import logging
import os
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np
import pandas as pd
import requests

# Optional ALGOPACK support
try:
    from moexalgo import Market, Ticker, session
    ALGOPACK_AVAILABLE = True
except ImportError:
    ALGOPACK_AVAILABLE = False
    Market = None
    Ticker = None
    session = None
    logger = logging.getLogger(__name__)  # Early logger for import warning

from moex_core import ALLOWED_TICKERS

logger = logging.getLogger(__name__)

# TRAIN_TICKERS = [
#     "SBER",
#     "GAZP",
#     "LKOH",
#     "GMKN",
#     "NVTK",
#     "ROSN",
#     "TATN",
#     "MGNT",
#     "MTSS",
#     "ALRS",
#     "PLZL",
#     "YNDX",
#     "POLY",
#     "CHMF",
#     "NLMK",
#     "MAGN",
#     "PHOR",
#     "AFLT",
#     "VTBR",
#     "SNGSP",
# ]
# TICKER_TO_CAT = {t: i for i, t in enumerate(sorted(TRAIN_TICKERS))}
TICKER_TO_CAT = {t: i for i, t in enumerate(sorted(ALLOWED_TICKERS))}

# Day aggregation columns from branch
DAY_AGG_COLS = [
    "ts_pr_change",
    "ts_pr_high",
    "ts_pr_low",
    "ts_pr_close",
    "ts_pr_open",
    "ts_pr_std",
    "ts_pr_vwap",
    "ts_pr_vwap_b",
    "ts_pr_vwap_s",
    "ts_sec_pr_high",
    "ts_sec_pr_low",
    "ts_sec_pr_close",
    "ts_sec_pr_open",
    "ts_vol",
    "ts_val",
    "ts_trades",
    "ts_trades_b",
    "ts_trades_s",
    "ts_val_b",
    "ts_val_s",
    "ts_vol_b",
    "ts_vol_s",
    "ts_disb",
    "ob_spread_bbo",
    "ob_spread_lv10",
    "ob_spread_1mio",
    "ob_levels_b",
    "ob_levels_s",
    "ob_vol_b",
    "ob_vol_s",
    "ob_val_b",
    "ob_val_s",
    "ob_imbalance_vol_bbo",
    "ob_imbalance_val_bbo",
    "ob_imbalance_vol",
    "ob_imbalance_val",
    "ob_vwap_b",
    "ob_vwap_s",
    "ob_vwap_b_1mio",
    "ob_vwap_s_1mio",
    "os_put_orders_b",
    "os_put_orders_s",
    "os_put_val_b",
    "os_put_val_s",
    "os_put_vol_b",
    "os_put_vol_s",
    "os_put_vwap_b",
    "os_put_vwap_s",
    "os_put_vol",
    "os_put_val",
    "os_put_orders",
    "os_cancel_orders_b",
    "os_cancel_orders_s",
    "os_cancel_val_b",
    "os_cancel_val_s",
    "os_cancel_vol_b",
    "os_cancel_vol_s",
    "os_cancel_vwap_b",
    "os_cancel_vwap_s",
    "os_cancel_vol",
    "os_cancel_val",
    "os_cancel_orders",
    "hi_value",
]


@dataclass
class BuildConfig:
    """Configuration for building inference feature frame."""
    ticker: str
    start: date
    end: date
    period: str = "3h"  # 3-hour candles as per model training
    warmup_days: int = 180
    alerts_cum_start: Optional[date] = None
    cache_dir: str = "data/cache"
    cache_overlap_days: int = 5

    def __post_init__(self):
        if self.alerts_cum_start is None:
            self.alerts_cum_start = date(2023, 1, 1)


def init_token_from_env(env_name: str = "MOEX_KEY") -> None:
    """Initialize ALGOPACK token from environment variable."""
    if not ALGOPACK_AVAILABLE:
        logger.warning("moexalgo not available - ALGOPACK features disabled")
        return
    
    token = os.getenv(env_name)
    if not token:
        raise RuntimeError(f"Environment variable {env_name} not found")
    session.TOKEN = token
    logger.info("ALGOPACK token initialized")


def calc_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Calculate RSI indicator."""
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    return 100 - (100 / (1 + gain / (loss + 1e-9)))


# BORROWED: Feature engineering logic from branch
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build comprehensive technical features for the boosting model.
    
    Features include:
    - Return features (1, 2, 4, 8, 16 period returns)
    - Moving averages and standard deviations
    - RSI (7 and 14 periods)
    - MACD and normalized variants
    - Candlestick patterns (body, wicks, gaps)
    - Volume features
    - Time features (hour, weekday, session markers)
    - Lagged features
    """
    df = df.copy()
    df.sort_values("datetime", inplace=True)
    df.reset_index(drop=True, inplace=True)

    if "date" not in df.columns:
        df["date"] = df["datetime"].dt.date

    # Return features
    for n in [1, 2, 4, 8, 16]:
        df[f"return_{n}"] = df["close"].pct_change(n)

    # Moving averages and related
    for w in [4, 8, 20, 50]:
        df[f"ma_{w}"] = df["close"].rolling(w).mean()
        df[f"vol_ma_{w}"] = df["volume"].rolling(w).mean()
        df[f"std_{w}"] = df["close"].rolling(w).std()
        df[f"dist_ma_{w}"] = (df["close"] - df[f"ma_{w}"]) / (df[f"ma_{w}"] + 1e-9)

    # Trend indicators
    df["trend_4_20"] = (df["ma_4"] > df["ma_20"]).astype(int)
    df["trend_8_50"] = (df["ma_8"] > df["ma_50"]).astype(int)

    # Candlestick features
    df["hl_range"] = (df["high"] - df["low"]) / (df["close"] + 1e-9)
    df["gap"] = (df["open"] - df["close"].shift(1)) / (df["close"].shift(1) + 1e-9)
    df["body"] = (df["close"] - df["open"]) / (df["open"] + 1e-9)

    df["upper_wick"] = (df["high"] - df[["open", "close"]].max(axis=1)) / (df["close"] + 1e-9)
    df["lower_wick"] = (df[["open", "close"]].min(axis=1) - df["low"]) / (df["close"] + 1e-9)
    df["upper_wick"] = df["upper_wick"].clip(lower=0)
    df["lower_wick"] = df["lower_wick"].clip(lower=0)

    # Volume features
    df["volume_rel"] = df["volume"] / (df["vol_ma_20"] + 1e-9)
    df["value_rel"] = df["value"] / (df["value"].rolling(20).mean() + 1e-9)

    # Volatility features
    df["vol_5"] = df["return_1"].rolling(5).std()
    df["vol_20"] = df["return_1"].rolling(20).std()
    df["vol_rel"] = df["vol_5"] / (df["vol_20"] + 1e-9)

    # RSI
    df["rsi_14"] = calc_rsi(df["close"], 14)
    df["rsi_7"] = calc_rsi(df["close"], 7)

    # MACD
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    df["macd_norm"] = df["macd"] / (df["close"] + 1e-9)
    df["macd_hist_norm"] = df["macd_hist"] / (df["close"] + 1e-9)

    # Time features
    df["hour"] = df["datetime"].dt.hour
    df["weekday"] = df["datetime"].dt.weekday
    df["is_morning"] = (df["hour"] <= 11).astype(int)
    df["is_evening"] = (df["hour"] >= 16).astype(int)
    df["is_monday"] = (df["weekday"] == 0).astype(int)
    df["is_friday"] = (df["weekday"] == 4).astype(int)
    df["candle_in_day"] = df.groupby("date").cumcount()

    # Lagged features
    for col in ["return_1", "volume_rel", "vol_5", "rsi_14", "macd_hist", "body", "hl_range"]:
        for lag in [1, 2, 4, 8]:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)

    return df


def _call_method_with_supported_kwargs(method, **kwargs):
    """Call a method with only the kwargs it supports."""
    sig = inspect.signature(method)
    allowed = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return method(**allowed)


def _ensure_cache_dir(cache_dir: str) -> Path:
    """Ensure cache directory exists."""
    p = Path(cache_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _read_cached_csv(
    path: Path, 
    parse_datetime: Optional[list[str]] = None, 
    parse_date: Optional[list[str]] = None
) -> pd.DataFrame:
    """Read cached CSV with datetime parsing."""
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    parse_datetime = parse_datetime or []
    parse_date = parse_date or []
    for c in parse_datetime:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    for c in parse_date:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce").dt.date
    return df


def _save_cached_csv(df: pd.DataFrame, path: Path) -> None:
    """Save DataFrame to CSV cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


# BORROWED: Market data loading from branch
def load_market_data(
    stock, 
    start: date, 
    end: date, 
    data_name: str, 
    prefix: str
) -> Optional[pd.DataFrame]:
    """
    Load market data (tradestats, obstats, orderstats, hi2) from ALGOPACK.
    
    Aggregates daily data and applies shift(1) to prevent lookahead.
    
    Note: Requires moexalgo to be installed. Returns None if not available.
    """
    if not ALGOPACK_AVAILABLE or stock is None:
        return None
    
    method = getattr(stock, data_name, None)
    if method is None:
        return None

    all_fragments = []
    offset = 0
    limit = 10000

    while True:
        frag = _call_method_with_supported_kwargs(
            method,
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            offset=offset,
        )
        if frag is None or len(frag) == 0:
            break
        all_fragments.append(frag)
        if len(frag) < limit:
            break
        offset += limit
        time.sleep(0.05)

    if not all_fragments:
        return None

    data = pd.concat(all_fragments, ignore_index=True)
    date_col = next((c for c in ["ts", "date", "tradedate", "begin"] if c in data.columns), None)
    if date_col is None:
        return None

    data["date"] = pd.to_datetime(data[date_col], errors="coerce").dt.date
    data = data[(data["date"] >= start) & (data["date"] <= end)]
    if data.empty:
        return None

    cols_to_drop = ["secid", "systime", "ticker", date_col]
    data.drop(columns=[c for c in cols_to_drop if c in data.columns], inplace=True, errors="ignore")

    numeric_cols = [c for c in data.select_dtypes(include=["number"]).columns if c != "date"]
    if not numeric_cols:
        return None

    def choose_agg(col_name: str) -> str:
        lc = col_name.lower()
        sum_keywords = ("volume", "_vol", "value", "_val", "trades", "trade", "qty", "quant", "count", "orders")
        return "sum" if any(k in lc for k in sum_keywords) else "mean"

    agg_map = {col: choose_agg(col) for col in numeric_cols}
    data = data.groupby("date", as_index=False).agg(agg_map).sort_values("date")
    # Shift by 1 day to prevent lookahead
    data[numeric_cols] = data[numeric_cols].shift(1)
    data.dropna(subset=numeric_cols, how="all", inplace=True)
    data.columns = [f"{prefix}_{c}" if c != "date" else c for c in data.columns]
    return data


def load_market_data_cached(
    stock,
    ticker: str,
    start: date,
    end: date,
    data_name: str,
    prefix: str,
    cache_dir: str,
    overlap_days: int = 5,
) -> Optional[pd.DataFrame]:
    """Load market data with caching support."""
    if not ALGOPACK_AVAILABLE or stock is None:
        return None
    
    cache_base = _ensure_cache_dir(cache_dir)
    cache_path = cache_base / f"market_{data_name}_{ticker}.csv"
    cached = _read_cached_csv(cache_path, parse_date=["date"])

    if cached.empty:
        fresh = load_market_data(stock, start, end, data_name, prefix)
        if fresh is None or fresh.empty:
            return fresh
        _save_cached_csv(fresh.sort_values("date").drop_duplicates(subset=["date"], keep="last"), cache_path)
        return fresh

    cached = cached.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    last_cached_date = cached["date"].max()
    fetch_from = max(start, last_cached_date - timedelta(days=overlap_days))
    fresh = load_market_data(stock, fetch_from, end, data_name, prefix)

    if fresh is None or fresh.empty:
        return cached[(cached["date"] >= start) & (cached["date"] <= end)].copy()

    merged = pd.concat([cached[cached["date"] < fetch_from], fresh], ignore_index=True)
    merged = merged.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    _save_cached_csv(merged, cache_path)
    return merged[(merged["date"] >= start) & (merged["date"] <= end)].copy()


# BORROWED: Alerts loading from branch
def _fetch_alerts_daily_counts(start: date, end: date, ticker: str) -> pd.DataFrame:
    """Fetch daily alert counts for a ticker from ALGOPACK."""
    if not ALGOPACK_AVAILABLE:
        # Return empty DataFrame with expected structure
        return pd.DataFrame(columns=["date", "daily_count"])
    
    eq = Market("EQ")
    rows = []
    for d in pd.date_range(start=start, end=end, freq="D"):
        daily_count = 0
        try:
            df = eq.alerts(date=d.strftime("%Y-%m-%d"))
            if df is not None and len(df) > 0:
                ticker_col = next((c for c in ["secid", "ticker", "symbol", "code"] if c in df.columns), None)
                if ticker_col is not None:
                    daily_count = int((df[ticker_col] == ticker).sum())
        except Exception:
            daily_count = 0
        rows.append({"date": d.date(), "daily_count": daily_count})
    return pd.DataFrame(rows)


def load_alerts_daily_cached(
    ticker: str,
    start: date,
    end: date,
    cache_dir: str,
    overlap_days: int = 5,
) -> pd.DataFrame:
    """Load daily alert counts with caching."""
    cache_base = _ensure_cache_dir(cache_dir)
    cache_path = cache_base / f"alerts_daily_{ticker}.csv"
    cached = _read_cached_csv(cache_path, parse_date=["date"])

    if cached.empty:
        fresh = _fetch_alerts_daily_counts(start, end, ticker)
        _save_cached_csv(fresh.sort_values("date").drop_duplicates(subset=["date"], keep="last"), cache_path)
        return fresh

    cached = cached.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    last_cached = cached["date"].max()
    fetch_from = max(start, last_cached - timedelta(days=overlap_days))
    fresh = _fetch_alerts_daily_counts(fetch_from, end, ticker)

    merged = pd.concat([cached[cached["date"] < fetch_from], fresh], ignore_index=True)
    merged = merged.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    _save_cached_csv(merged, cache_path)
    return merged[(merged["date"] >= start) & (merged["date"] <= end)].copy()


def add_alert_features_from_daily(raw: pd.DataFrame, alerts_daily: pd.DataFrame) -> pd.DataFrame:
    """Add alert features to the candle DataFrame."""
    raw = raw.copy()
    if alerts_daily.empty or "date" not in alerts_daily.columns:
        raw["alert_count"] = 0
        raw["has_alert"] = 0
        raw["alerts_5d"] = 0
        return raw

    alerts_daily = alerts_daily.copy()
    alerts_daily["date"] = pd.to_datetime(alerts_daily["date"], errors="coerce").dt.date
    alerts_daily["daily_count"] = alerts_daily.get("daily_count", 0).fillna(0).astype(int)
    alerts_daily.dropna(subset=["date"], inplace=True)

    raw_dates = sorted(raw["date"].unique().tolist())
    alert_dates = sorted(alerts_daily["date"].unique().tolist())
    all_dates = sorted(set(raw_dates) | set(alert_dates))
    timeline = pd.DataFrame({"date": all_dates})
    timeline = timeline.merge(alerts_daily[["date", "daily_count"]], on="date", how="left").fillna(0)
    timeline["daily_count"] = timeline["daily_count"].astype(int)

    # Prior-only logic: at date D, only data up to D-1 is used
    timeline["daily_count_prior"] = timeline["daily_count"].shift(1).fillna(0)
    timeline["alert_count_prior"] = timeline["daily_count_prior"].cumsum().astype(int)
    timeline["alerts_5d_prior"] = timeline["daily_count_prior"].rolling(5, min_periods=1).sum().astype(int)

    raw = raw.merge(timeline[["date", "alert_count_prior", "alerts_5d_prior"]], on="date", how="left")
    raw["alert_count"] = raw["alert_count_prior"].fillna(0).astype(int)
    raw["has_alert"] = (raw["alert_count"] > 0).astype(int)
    raw["alerts_5d"] = raw["alerts_5d_prior"].fillna(0).astype(int)
    raw.drop(columns=["alert_count_prior", "alerts_5d_prior"], inplace=True)
    return raw


# BORROWED: Dividend loading from branch
def load_dividends_for_ticker(ticker: str) -> pd.DataFrame:
    """Load dividend data from MOEX ISS API."""
    try:
        url = f"https://iss.moex.com/iss/securities/{ticker}/dividends.json"
        r = requests.get(url, timeout=15)
        if r.status_code != 200:
            return pd.DataFrame()
        data = r.json()
        block = data.get("dividends", {})
        cols = block.get("columns", [])
        rows = block.get("data", [])
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows, columns=cols)
        df["secid"] = ticker
    except Exception:
        return pd.DataFrame()

    for date_col in ["registryclosedate", "close_date", "fixdate"]:
        if date_col in df.columns:
            df["cutoff_date"] = pd.to_datetime(df[date_col], errors="coerce").dt.date
            break
    else:
        date_cols = [c for c in df.columns if "date" in c.lower()]
        if date_cols:
            df["cutoff_date"] = pd.to_datetime(df[date_cols[0]], errors="coerce").dt.date
        else:
            return pd.DataFrame()

    df.dropna(subset=["cutoff_date"], inplace=True)
    return df.sort_values(["secid", "cutoff_date"]).reset_index(drop=True)


def add_dividend_features(raw: pd.DataFrame, dividends_df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Add dividend-related features to the candle DataFrame."""
    raw = raw.copy()
    if dividends_df.empty:
        raw["days_to_dividend"] = 999
        raw["div_window"] = 0
        raw["next_div_value"] = 0.0
        raw["div_yield_pct"] = 0.0
        return raw

    tkr_div = dividends_df[dividends_df["secid"] == ticker].copy()
    if tkr_div.empty:
        raw["days_to_dividend"] = 999
        raw["div_window"] = 0
        raw["next_div_value"] = 0.0
        raw["div_yield_pct"] = 0.0
        return raw

    div_dates = sorted(tkr_div["cutoff_date"].dropna().tolist())
    div_map = dict(zip(tkr_div["cutoff_date"], tkr_div.get("value", pd.Series(0, index=tkr_div.index))))

    def days_to_next(d):
        future = [x for x in div_dates if x >= d]
        return (future[0] - d).days if future else 999

    def next_value(d):
        future = [x for x in div_dates if x >= d]
        return float(div_map.get(future[0], 0.0)) if future else 0.0

    raw["days_to_dividend"] = raw["date"].apply(days_to_next)
    raw["div_window"] = (raw["days_to_dividend"] <= 5).astype(int)
    raw["next_div_value"] = raw["date"].apply(next_value)
    raw["div_yield_pct"] = raw["next_div_value"] / (raw["close"] + 1e-9) * 100
    return raw


def _build_year_ranges(start: date, end: date) -> Iterable[tuple[str, str]]:
    """Build year-by-year date ranges for API calls."""
    cursor = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    while cursor <= end_ts:
        year_end = min(pd.Timestamp(year=cursor.year, month=12, day=31), end_ts)
        yield cursor.strftime("%Y-%m-%d"), year_end.strftime("%Y-%m-%d")
        cursor = year_end + pd.Timedelta(days=1)


def fetch_raw_ticker_frame(cfg: BuildConfig) -> pd.DataFrame:
    """Fetch raw candle data for a ticker with caching."""
    cache_base = _ensure_cache_dir(cfg.cache_dir)
    cache_path = cache_base / f"candles_{cfg.ticker}_{cfg.period}.csv"
    cached = _read_cached_csv(cache_path, parse_datetime=["datetime"], parse_date=["date"])

    stock = Ticker(cfg.ticker)
    if cached.empty:
        fetch_from = cfg.start
    else:
        last_cached_date = cached["date"].max()
        fetch_from = max(cfg.start, last_cached_date - timedelta(days=cfg.cache_overlap_days))

    all_candles = []
    for start_y, end_y in _build_year_ranges(fetch_from, cfg.end):
        try:
            chunk = stock.candles(start=start_y, end=end_y, period=cfg.period)
        except Exception as e:
            logger.warning(f"Failed to fetch candles for {cfg.ticker} ({start_y} to {end_y}): {e}")
            continue
        if chunk is not None and len(chunk) > 0:
            all_candles.append(chunk)
        time.sleep(0.05)

    if all_candles:
        fresh = pd.concat(all_candles, ignore_index=True)
        fresh = fresh[["begin", "open", "high", "low", "close", "volume", "value"]].copy()
        fresh.rename(columns={"begin": "datetime"}, inplace=True)
        fresh["datetime"] = pd.to_datetime(fresh["datetime"], errors="coerce")
        fresh.dropna(subset=["datetime"], inplace=True)
        fresh["date"] = fresh["datetime"].dt.date
        fresh["ticker"] = cfg.ticker

        if cached.empty:
            merged = fresh
        else:
            merged = pd.concat([cached[cached["date"] < fetch_from], fresh], ignore_index=True)
        merged = merged.sort_values("datetime").drop_duplicates(subset=["ticker", "datetime"], keep="last").reset_index(drop=True)
        _save_cached_csv(merged, cache_path)
        cached = merged

    if cached.empty:
        raise RuntimeError(f"No candles available for ticker {cfg.ticker}")

    cached = cached[(cached["date"] >= cfg.start) & (cached["date"] <= cfg.end)].copy()
    return cached.sort_values("datetime").reset_index(drop=True)


def build_inference_frame(cfg: BuildConfig) -> pd.DataFrame:
    """
    Build a complete inference DataFrame with all features.
    
    This is the main entry point for preparing data for model prediction.
    """
    fetch_start = cfg.start - timedelta(days=cfg.warmup_days)
    fetch_cfg = BuildConfig(
        ticker=cfg.ticker,
        start=fetch_start,
        end=cfg.end,
        period=cfg.period,
        warmup_days=cfg.warmup_days,
        alerts_cum_start=cfg.alerts_cum_start,
        cache_dir=cfg.cache_dir,
        cache_overlap_days=cfg.cache_overlap_days,
    )

    raw = fetch_raw_ticker_frame(fetch_cfg)
    stock = Ticker(cfg.ticker) if ALGOPACK_AVAILABLE else None

    # Load ALGOPACK market data (only if available)
    ts_data = load_market_data_cached(stock, cfg.ticker, fetch_start, cfg.end, "tradestats", "ts", cfg.cache_dir, cfg.cache_overlap_days)
    ob_data = load_market_data_cached(stock, cfg.ticker, fetch_start, cfg.end, "obstats", "ob", cfg.cache_dir, cfg.cache_overlap_days)
    os_data = load_market_data_cached(stock, cfg.ticker, fetch_start, cfg.end, "orderstats", "os", cfg.cache_dir, cfg.cache_overlap_days)
    hi_data = load_market_data_cached(stock, cfg.ticker, fetch_start, cfg.end, "hi2", "hi", cfg.cache_dir, cfg.cache_overlap_days)

    for addon in [ts_data, ob_data, os_data, hi_data]:
        if addon is not None and len(addon) > 0:
            raw = raw.merge(addon, on="date", how="left")

    # Load alerts and dividends
    alerts_start = cfg.alerts_cum_start if cfg.alerts_cum_start is not None else fetch_start
    alerts_daily = load_alerts_daily_cached(
        ticker=cfg.ticker,
        start=alerts_start,
        end=cfg.end,
        cache_dir=cfg.cache_dir,
        overlap_days=cfg.cache_overlap_days,
    )
    div_df = load_dividends_for_ticker(cfg.ticker)

    raw = add_alert_features_from_daily(raw, alerts_daily)
    raw = add_dividend_features(raw, div_df, cfg.ticker)
    raw = build_features(raw)

    # Add ticker category for model
    raw["ticker_cat"] = TICKER_TO_CAT.get(cfg.ticker, -1)

    # Remove warmup period, return only requested range
    raw = raw[(raw["date"] >= cfg.start) & (raw["date"] <= cfg.end)].copy()
    return raw.sort_values("datetime").reset_index(drop=True)


def align_features(
    df: pd.DataFrame, 
    feature_names: list[str], 
    fill_values: Optional[Dict[str, float]] = None
) -> pd.DataFrame:
    """
    Align DataFrame columns to match the model's expected feature order.
    
    Missing features are filled with values from fill_values dict or -1.
    """
    aligned = df.copy()
    for col in feature_names:
        if col not in aligned.columns:
            aligned[col] = np.nan
    aligned = aligned[feature_names]

    if fill_values:
        for col, val in fill_values.items():
            if col in aligned.columns:
                aligned[col] = aligned[col].fillna(val)
    aligned = aligned.fillna(-1)
    return aligned

