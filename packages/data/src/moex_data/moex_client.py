"""MOEX ISS API client for fetching market data."""

import asyncio
import logging
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Optional

import httpx
import pandas as pd

from moex_core import OHLCV, Settings, get_settings

logger = logging.getLogger(__name__)


class MoexISSClient:
    """Client for MOEX ISS (Information & Statistical Server) API."""

    BOARD = "TQBR"  # Main board for shares
    ENGINE = "stock"
    MARKET = "shares"

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.base_url = self.settings.data.moex_base_url
        self._rate_limit = self.settings.data.api_rate_limit_per_second
        self._last_request_time: Optional[float] = None
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=30.0, headers={"User-Agent": "MOEX-Trading-Bot/1.0"}
            )
        return self._client

    async def _rate_limit_wait(self) -> None:
        """Enforce rate limiting."""
        if self._last_request_time is not None:
            elapsed = asyncio.get_event_loop().time() - self._last_request_time
            wait_time = (1.0 / self._rate_limit) - elapsed
            if wait_time > 0:
                await asyncio.sleep(wait_time)
        self._last_request_time = asyncio.get_event_loop().time()

    async def _request(self, url: str, params: Optional[dict] = None) -> dict:
        """Make a rate-limited request to MOEX API."""
        await self._rate_limit_wait()
        client = await self._get_client()

        params = params or {}
        params["iss.meta"] = "off"
        params["iss.json"] = "extended"

        try:
            response = await client.get(url, params=params)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as e:
            logger.error(f"MOEX API request failed: {e}")
            raise

    def _extract_rows(self, data: object, block_name: str) -> list[dict]:
        """Extract rows for a block from MOEX extended JSON response."""
        if not isinstance(data, list):
            return []

        for block in data:
            if not isinstance(block, dict) or block_name not in block:
                continue

            payload = block[block_name]
            # With iss.json=extended, payload is usually list[dict].
            if isinstance(payload, list):
                return [row for row in payload if isinstance(row, dict)]

            # Keep compatibility with non-extended tabular format.
            if isinstance(payload, dict):
                rows = payload.get("data")
                cols = payload.get("columns", [])
                if isinstance(rows, list) and rows and isinstance(cols, list) and cols:
                    parsed: list[dict] = []
                    for row in rows:
                        if isinstance(row, (list, tuple)):
                            parsed.append(
                                {str(col): row[i] if i < len(row) else None for i, col in enumerate(cols)}
                            )
                    return parsed

        return []

    async def get_candles(
        self,
        ticker: str,
        interval: int = 60,  # 60 = 1 hour
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> list[OHLCV]:
        """
        Fetch OHLCV candles for a ticker.

        Args:
            ticker: Stock ticker symbol
            interval: Candle interval in minutes (1, 10, 60, 24*60 for daily)
            start_date: Start of date range
            end_date: End of date range

        Returns:
            List of OHLCV records
        """
        url = (
            f"{self.base_url}/engines/{self.ENGINE}/markets/{self.MARKET}"
            f"/boards/{self.BOARD}/securities/{ticker}/candles.json"
        )
        params = {"interval": interval}
        if start_date:
            params["from"] = start_date.strftime("%Y-%m-%d")
        if end_date:
            params["till"] = end_date.strftime("%Y-%m-%d")
        candles: list[OHLCV] = []
        start = 0
        while True:
            params["start"] = start
            data = await self._request(url, params)
            # Parse response - ISS returns data in a specific format
            candle_data = self._parse_candles_response(data, ticker)
            if not candle_data:
                break
            candles.extend(candle_data)
            # Check if we need to paginate
            if len(candle_data) < 500:  # Default page size
                break
            start += len(candle_data)
        logger.info(f"Fetched {len(candles)} candles for {ticker}")
        return candles

    def _parse_candles_response(self, data: dict, ticker: str) -> list[OHLCV]:
        """Parse MOEX candles API response."""
        candles = []
        # ISS extended JSON format has array structure
        if not isinstance(data, list) or len(data) < 2:
            return candles
        # Find the candles data block
        candles_block = None
        for block in data:
            if isinstance(block, dict) and "candles" in block:
                candles_block = block["candles"]
                break
        if not candles_block or not isinstance(candles_block, list):
            return candles
        for row in candles_block:
            if not isinstance(row, dict):
                continue
            try:
                begin = row.get("begin")
                if not begin:
                    continue

                candles.append(
                    OHLCV(
                        ticker=ticker,
                        timestamp=datetime.fromisoformat(str(begin)),
                        open=Decimal(str(row["open"])),
                        high=Decimal(str(row["high"])),
                        low=Decimal(str(row["low"])),
                        close=Decimal(str(row["close"])),
                        volume=int(row["volume"]),
                        value=Decimal(str(row["value"]))
                        if row.get("value") is not None
                        else None,
                    )
                )
            except (KeyError, TypeError, ValueError) as e:
                logger.warning(f"Failed to parse candle row: {e}")
                continue
        return candles
        # columns = candles_block.get("columns", [])
        # data_rows = candles_block.get("data", [])
        #
        # # Map column names to indices
        # col_map = {col: idx for idx, col in enumerate(columns)}
        #
        # for row in data_rows:
        #     try:
        #         candles.append(OHLCV(
        #             ticker=ticker,
        #             timestamp=datetime.fromisoformat(row[col_map.get("begin", 0)]),
        #             open=Decimal(str(row[col_map.get("open", 1)])),
        #             high=Decimal(str(row[col_map.get("high", 2)])),
        #             low=Decimal(str(row[col_map.get("low", 3)])),
        #             close=Decimal(str(row[col_map.get("close", 4)])),
        #             volume=int(row[col_map.get("volume", 5)]),
        #             value=Decimal(str(row[col_map.get("value", 6)])) if col_map.get("value") else None,
        #         ))
        #     except (KeyError, IndexError, ValueError) as e:
        #         logger.warning(f"Failed to parse candle row: {e}")
        #         continue

        # return candles

    async def get_current_price(self, ticker: str) -> Optional[Decimal]:
        """Get the current/last price for a ticker."""
        url = (
            f"{self.base_url}/engines/{self.ENGINE}/markets/{self.MARKET}"
            f"/boards/{self.BOARD}/securities/{ticker}.json"
        )

        params = {"iss.only": "marketdata", "marketdata.columns": "LAST,SECID"}

        try:
            data = await self._request(url, params)
            market_rows = self._extract_rows(data, "marketdata")
            if market_rows:
                last_price = market_rows[0].get("LAST")
                if last_price is not None:
                    return Decimal(str(last_price))

            return None
        except Exception as e:
            logger.error(f"Failed to get current price for {ticker}: {e}")
            return None

    async def get_current_prices(self, tickers: list[str]) -> dict[str, Decimal]:
        """Get current prices for multiple tickers."""
        prices = {}
        for ticker in tickers:
            price = await self.get_current_price(ticker)
            if price is not None:
                prices[ticker] = price
        return prices

    async def get_security_info(self, ticker: str) -> Optional[dict]:
        """Get security information including lot size."""
        url = (
            f"{self.base_url}/engines/{self.ENGINE}/markets/{self.MARKET}"
            f"/boards/{self.BOARD}/securities/{ticker}.json"
        )

        params = {
            "iss.only": "securities",
            "securities.columns": "SECID,LOTSIZE,SECNAME",
        }

        try:
            data = await self._request(url, params)
            sec_rows = self._extract_rows(data, "securities")
            if sec_rows:
                row = sec_rows[0]
                return {
                    "ticker": row.get("SECID", ticker),
                    "lot_size": row.get("LOTSIZE", 1),
                    "name": row.get("SECNAME"),
                }
            return None
        except Exception as e:
            logger.error(f"Failed to get security info for {ticker}: {e}")
            return None

    async def get_historical_data(
        self,
        ticker: str,
        days: int = 60,
        interval: int = 60,
    ) -> pd.DataFrame:
        """
        Get historical OHLCV data as a pandas DataFrame.

        Args:
            ticker: Stock ticker
            days: Number of days of history
            interval: Candle interval in minutes

        Returns:
            DataFrame with OHLCV data
        """
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        candles = await self.get_candles(ticker, interval, start_date, end_date)
        if not candles:
            return pd.DataFrame()
        df = pd.DataFrame([c.model_dump() for c in candles])
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.set_index("timestamp").sort_index()
        # Convert Decimal columns to float for pandas-ta compatibility
        for col in ["open", "high", "low", "close", "value"]:
            if col in df.columns:
                df[col] = df[col].astype(float)
        return df

    async def is_trading_session(self) -> bool:
        """Check if the exchange is currently in a trading session."""
        # TODO Simplified check (taken from Q&A), do we need it at all? Query MOEX API for session state?
        now = datetime.now()
        weekday = now.weekday()
        schedule = self.settings.schedule
        if weekday < 5:  # Weekday
            start = datetime.strptime(schedule.weekday_start, "%H:%M").time()
            end = datetime.strptime(schedule.weekday_end, "%H:%M").time()
        else:  # Weekend
            start = datetime.strptime(schedule.weekend_start, "%H:%M").time()
            end = datetime.strptime(schedule.weekend_end, "%H:%M").time()
        current_time = now.time()
        return start <= current_time <= end

    async def get_imoex_market_context(self) -> dict:
        """
        Get concise IMOEX context for LLM prompts.

        Returns:
            Dict with latest index value and weekly delta metrics.
        """
        url = (
            f"{self.base_url}/engines/stock/markets/index/boards/SNDX/"
            "securities/IMOEX/candles.json"
        )
        now = datetime.now()
        start_date = now - timedelta(days=21)  # keep buffer for non-trading days
        params = {
            "interval": 24,  # daily candles
            "from": start_date.strftime("%Y-%m-%d"),
            "till": now.strftime("%Y-%m-%d"),
        }

        try:
            data = await self._request(url, params)
            rows = self._extract_rows(data, "candles")
            parsed: list[tuple[datetime, Decimal]] = []
            for row in rows:
                begin_raw = row.get("begin") or row.get("BEGIN")
                close_raw = row.get("close") or row.get("CLOSE")
                if begin_raw is None or close_raw is None:
                    continue
                try:
                    dt = datetime.fromisoformat(str(begin_raw))
                    close = Decimal(str(close_raw))
                    parsed.append((dt, close))
                except Exception:
                    continue

            if not parsed:
                return {}

            parsed.sort(key=lambda x: x[0])
            last_dt, last_close = parsed[-1]
            target_dt = last_dt - timedelta(days=7)

            week_ref_dt, week_ref_close = parsed[0]
            for dt, close in reversed(parsed):
                if dt <= target_dt:
                    week_ref_dt, week_ref_close = dt, close
                    break

            delta_abs = last_close - week_ref_close
            delta_pct = (
                (delta_abs / week_ref_close) * Decimal("100")
                if week_ref_close != 0
                else Decimal("0")
            )

            return {
                "imoex_last": float(last_close),
                "imoex_last_date": last_dt.date().isoformat(),
                "imoex_week_ref_date": week_ref_dt.date().isoformat(),
                "imoex_week_delta_abs": float(delta_abs),
                "imoex_week_delta_pct": float(delta_pct),
            }
        except Exception as e:
            logger.warning(f"Failed to fetch IMOEX market context: {e}")
            return {}

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None
