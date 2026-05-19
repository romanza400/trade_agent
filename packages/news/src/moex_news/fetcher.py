# COPIED from team-40-romalev/prod_files/src/trade_agent.py (news fetching logic)
"""
News fetching module for MOEX trading bot.

Fetches news from TradingView, Finam RSS, and SmartLab RSS.
Filters news by ticker relevance.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Optional
from xml.etree import ElementTree as ET
from zoneinfo import ZoneInfo

import requests

logger = logging.getLogger(__name__)
TZ = ZoneInfo(os.environ.get("TZ", "UTC"))

def _log_parsed_news(item: NewsItem) -> None:  #NEWS CHECK
    logger.info(  #NEWS CHECK
        "[NEWS CHECK] parsed source=%s published_at=%s title=%s url=%s",  #NEWS CHECK
        item.source,  #NEWS CHECK
        item.published_at,  #NEWS CHECK
        item.title,  #NEWS CHECK
        item.url or "-",  #NEWS CHECK
    )  #NEWS CHECK
    logger.info("[NEWS CHECK] body_full=%s", item.body or "-")  #NEWS CHECK


@dataclass
class NewsItem:
    """A single news item."""
    title: str
    body: str
    source: str
    published_at: str
    url: str


# COPIED: Ticker aliases for relevance matching
TICKER_ALIASES = {
    "SBER": ["сбер", "sber", "сбербанк", "sberbank"],
    "GAZP": ["газпром", "gazprom"],
    "LKOH": ["лукойл", "lukoil"],
    "NVTK": ["новатэк", "novatek"],
    "ROSN": ["роснефть", "rosneft"],
    "TATN": ["татнефть", "tatneft"],
    "MGNT": ["магнит", "magnit"],
    "AFLT": ["аэрофлот", "aeroflot"],
    "VTBR": ["втб", "vtb"],
    "YDEX": ["яндекс", "yandex"],
    "YNDX": ["яндекс", "yandex"],
    "PLZL": ["полюс", "polyus", "полюс золото"],
    "GMKN": ["норникель", "nornickel", "норильский никель"],
    "CHMF": ["северсталь", "severstal"],
    "NLMK": ["нлмк", "nlmk"],
    "ALRS": ["алроса", "alrosa"],
    "MTSS": ["мтс", "mts"],
    "PIKK": ["пик", "pik"],
    "MOEX": ["мосбиржа", "moex", "московская биржа"],
    "SNGSP": ["сургутнефтегаз", "surgutneftegaz"],
}


def _parse_rss_items(xml_text: str, source: str, days_back: int) -> list[NewsItem]:
    """Parse RSS XML into NewsItem list."""
    out: list[NewsItem] = []
    cutoff = datetime.now(tz=TZ) - timedelta(days=days_back)
    
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return out

    for item in root.findall("./channel/item"):
        title = (item.findtext("title") or "").strip()
        body = (item.findtext("description") or "").strip()
        pub_raw = (item.findtext("pubDate") or "").strip()
        url = (item.findtext("link") or "").strip()
        
        if not title:
            continue

        dt: Optional[datetime] = None
        if pub_raw:
            try:
                dt = parsedate_to_datetime(pub_raw)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=TZ)
            except Exception:
                dt = None
        
        if dt is None:
            dt = datetime.now(tz=TZ)
        
        if dt < cutoff:
            continue

        out.append(
            NewsItem(
                title=title,
                body=body,
                source=source,
                published_at=dt.isoformat(),
                url=url,
            )
        )
        _log_parsed_news(out[-1])  #NEWS CHECK
    return out


def _is_relevant_to_ticker(item: NewsItem, ticker: str) -> bool:
    """Check if a news item is relevant to a specific ticker."""
    # Headlines API is already scoped to RUS:{ticker}; titles often omit the brand/ticker text.
    if item.source.startswith("tradingview:"):
        return True
    txt = f"{item.title} {item.body}".lower()
    terms = [ticker.lower()] + TICKER_ALIASES.get(ticker.upper(), [])
    return any(term in txt for term in terms)


def _dedup_news(items: list[NewsItem], limit: int) -> list[NewsItem]:
    """Deduplicate news items, keeping most recent."""
    seen: set[tuple[str, str]] = set()
    merged: list[NewsItem] = []
    
    for item in sorted(items, key=lambda x: x.published_at, reverse=True):
        key = (item.title.lower(), item.source)
        if key in seen:
            continue
        seen.add(key)
        merged.append(item)
        if len(merged) >= limit:
            break
    
    return merged


def fetch_ticker_news(
    ticker: str, 
    days_back: int = 14, 
    tv_days_back: Optional[int] = None,
    limit: int = 30,
    timeout: int = 20,
) -> list[NewsItem]:
    """
    Fetch news for a ticker from multiple sources.
    
    Sources:
    - TradingView headlines API
    - Finam RSS
    - SmartLab RSS
    
    Args:
        ticker: Stock ticker symbol
        days_back: How many days of RSS news to fetch
        tv_days_back: Optional dedicated window for TradingView headlines
        limit: Maximum number of news items to return
        timeout: Request timeout in seconds
        
    Returns:
        List of NewsItem objects, sorted by recency
    """
    ticker = ticker.upper().strip()
    headers = {"User-Agent": "Mozilla/5.0"}
    collected: list[NewsItem] = []

    # TradingView headlines
    tv_url = "https://news-headlines.tradingview.com/v2/view/headlines/symbol"
    try:
        resp = requests.get(
            tv_url,
            params={"lang": "ru", "symbol": f"RUS:{ticker}", "client": "web"},
            headers={
                **headers,
                "Referer": f"https://ru.tradingview.com/symbols/RUS-{ticker}/news/",
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        tv_window_days = tv_days_back if tv_days_back is not None else days_back
        cutoff = datetime.now(tz=TZ) - timedelta(days=tv_window_days)
        
        for item in payload.get("items", []):
            title = str(item.get("title") or "").strip()
            if not title:
                continue
            try:
                dt = datetime.fromtimestamp(int(item.get("published", 0)), tz=TZ)
            except Exception:
                dt = datetime.now(tz=TZ)
            if dt < cutoff:
                continue
            story_path = str(item.get("storyPath") or "")
            story_url = f"https://ru.tradingview.com{story_path}" if story_path.startswith("/") else ""
            collected.append(
                NewsItem(
                    title=title,
                    body="",
                    source=f"tradingview:{item.get('source') or item.get('provider') or 'unknown'}",
                    published_at=dt.isoformat(),
                    url=story_url,
                )
            )
            _log_parsed_news(collected[-1])  #NEWS CHECK
        logger.debug(
            f"Fetched {len(collected)} items from TradingView for {ticker} "
            f"(window={tv_window_days}d)"
        )
    except Exception as e:
        logger.warning(f"Failed to fetch TradingView news for {ticker}: {e}")

    # RSS feeds
    rss_sources = [
        ("finam_rss", "https://www.finam.ru/analysis/conews/rsspoint/"),
        ("smartlab_rss", "https://smart-lab.ru/news/rss/"),
    ]
    
    for source, url in rss_sources:
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            items = _parse_rss_items(resp.text, source=source, days_back=days_back)
            collected.extend(items)
            logger.debug(f"Fetched {len(items)} items from {source}")
        except Exception as e:
            logger.warning(f"Failed to fetch {source}: {e}")
            continue

    # Filter for relevance
    filtered = [item for item in collected if _is_relevant_to_ticker(item, ticker)]
    
    # If no relevant news found, return all general news
    if not filtered:
        logger.debug(f"No ticker-specific news for {ticker}, using general news")
        filtered = collected
    
    result = _dedup_news(filtered, limit=limit)
    logger.info(f"Fetched {len(result)} news items for {ticker}")
    
    return result


def fetch_market_news(
    days_back: int = 7,
    limit: int = 50,
    timeout: int = 20,
) -> list[NewsItem]:
    """
    Fetch general Russian market news.
    
    Args:
        days_back: How many days of news to fetch
        limit: Maximum number of news items to return
        timeout: Request timeout in seconds
        
    Returns:
        List of NewsItem objects
    """
    headers = {"User-Agent": "Mozilla/5.0"}
    collected: list[NewsItem] = []
    
    rss_sources = [
        ("finam_rss", "https://www.finam.ru/analysis/conews/rsspoint/"),
        ("smartlab_rss", "https://smart-lab.ru/news/rss/"),
    ]
    
    for source, url in rss_sources:
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            items = _parse_rss_items(resp.text, source=source, days_back=days_back)
            collected.extend(items)
        except Exception as e:
            logger.warning(f"Failed to fetch {source}: {e}")
            continue
    
    return _dedup_news(collected, limit=limit)

