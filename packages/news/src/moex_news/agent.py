"""
COPIED from team-40-romalev/prod_files/src/trade_agent.py (LLM decision logic)
News sentiment agent with LLM-based trade decisions.

Uses an LLM to analyze news and model predictions to decide trade actions.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Optional
from zoneinfo import ZoneInfo

import requests

from moex_news.fetcher import NewsItem, fetch_ticker_news

logger = logging.getLogger(__name__)

TZ = ZoneInfo(os.environ.get("TZ", "UTC"))
Action = Literal["long", "short", "skip"]


@dataclass
class NewsAgentInput:
    """Input for the news sentiment agent."""

    ticker: str
    current_price: float
    boosting_proba_up: float  # Probability from ML model
    cash_rub: float
    open_positions: int
    market_context: dict[str, Any] = field(default_factory=dict)
    technical_context: dict[str, Any] = field(default_factory=dict)
    news: list[NewsItem] = field(default_factory=list)


@dataclass
class NewsAgentDecision:
    """Decision from the LLM-based news agent."""

    action: Action
    summary: str
    confidence: int  # 0-10 scale
    reasons: list[str] = field(default_factory=list)
    risk_flags: list[str] = field(default_factory=list)

    @property
    def is_actionable(self) -> bool:
        """Whether this decision suggests taking action (not skip)."""
        return self.action != "skip"

    @property
    def is_bullish(self) -> bool:
        """Whether this is a bullish (long) decision."""
        return self.action == "long"


def _extract_json_object_from_text(text: str) -> dict[str, Any]:
    """Extract JSON object from LLM response text."""
    raw = (text or "").strip()
    if not raw:
        raise RuntimeError("LLM returned empty response")

    # Try direct parse
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Try fenced code block
    fenced = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.IGNORECASE | re.DOTALL
    )
    if fenced:
        try:
            parsed = json.loads(fenced.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    # Try to find JSON object in text
    start = raw.find("{")
    if start == -1:
        raise RuntimeError(f"LLM returned non-JSON:\n{raw[:500]}")

    depth = 0
    in_str = False
    escaped = False
    for i in range(start, len(raw)):
        ch = raw[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    chunk = raw[start : i + 1]
                    try:
                        parsed = json.loads(chunk)
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        break

    raise RuntimeError(f"LLM returned non-JSON:\n{raw[:500]}")


def _coerce_decision_payload_from_text(text: str) -> dict[str, Any]:
    """
    Build a decision payload from partially valid JSON/free-form LLM text.

    This is a strict fallback parser: it extracts only known fields and
    returns a normalized dict suitable for _validate_decision().
    """
    raw = (text or "").strip()
    if not raw:
        raise RuntimeError("LLM returned empty response")

    # Remove markdown fences if present.
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)

    action_match = re.search(
        r'"action"\s*:\s*"(long|short|skip)"', raw, flags=re.IGNORECASE
    ) or re.search(r"\b(long|short|skip)\b", raw, flags=re.IGNORECASE)
    if not action_match:
        raise RuntimeError(f"Cannot parse action from LLM response:\n{raw[:500]}")
    action = action_match.group(1).lower()

    confidence_match = re.search(r'"confidence"\s*:\s*(-?\d+)', raw)
    confidence = int(confidence_match.group(1)) if confidence_match else 0
    confidence = max(0, min(10, confidence))

    def _unescape_json_str(value: str) -> str:
        try:
            return str(json.loads(f'"{value}"'))
        except Exception:
            return value

    summary_match = re.search(r'"summary"\s*:\s*"((?:[^"\\]|\\.)*)"', raw, re.DOTALL)
    if summary_match:
        summary = _unescape_json_str(summary_match.group(1)).strip()
    else:
        # Fallback: use the first non-empty line as summary.
        lines = [ln.strip(" ,") for ln in raw.splitlines() if ln.strip()]
        summary = lines[0] if lines else ""
        summary = summary[:240].strip()
    if not summary:
        summary = "LLM response parsed with fallback formatter"

    def _extract_list(field_name: str) -> list[str]:
        m = re.search(rf'"{field_name}"\s*:\s*\[(.*?)\]', raw, re.DOTALL)
        if not m:
            return []
        body = m.group(1)
        items = re.findall(r'"((?:[^"\\]|\\.)*)"', body)
        parsed: list[str] = []
        for item in items:
            value = _unescape_json_str(item).strip()
            if value:
                parsed.append(value)
        return parsed

    reasons = _extract_list("reasons")
    risk_flags = _extract_list("risk_flags")

    return {
        "action": action,
        "summary": _unescape_json_str(summary),
        "confidence": confidence,
        "reasons": reasons,
        "risk_flags": risk_flags,
    }


def _validate_input(payload: NewsAgentInput) -> None:
    """Validate input payload."""
    if not payload.ticker:
        raise ValueError("ticker is required")
    if payload.current_price <= 0:
        raise ValueError("current_price must be > 0")
    if not (0 <= payload.boosting_proba_up <= 1):
        raise ValueError("boosting_proba_up must be in [0, 1]")
    if payload.cash_rub < 0:
        raise ValueError("cash_rub cannot be negative")
    if payload.open_positions < 0:
        raise ValueError("open_positions cannot be negative")


def _validate_decision(data: dict[str, Any]) -> NewsAgentDecision:
    """Validate and parse LLM decision response."""
    action = str(data.get("action", "")).lower().strip()
    if action not in {"long", "short", "skip"}:
        raise RuntimeError(f"Invalid action from LLM: {action}")

    summary = str(data.get("summary", "")).strip()
    if not summary:
        raise RuntimeError("LLM returned empty summary")

    confidence = int(data.get("confidence", -1))
    if not (0 <= confidence <= 10):
        raise RuntimeError(f"confidence must be 0-10, got: {confidence}")

    reasons = data.get("reasons", [])
    risk_flags = data.get("risk_flags", [])
    if not isinstance(reasons, list):
        reasons = []
    if not isinstance(risk_flags, list):
        risk_flags = []

    return NewsAgentDecision(
        action=action,
        summary=summary,
        confidence=confidence,
        reasons=[str(x) for x in reasons][:5],
        risk_flags=[str(x) for x in risk_flags][:8],
    )


def _decision_prompt_payload(inp: NewsAgentInput) -> dict[str, Any]:
    """Build payload for LLM prompt."""
    return {
        "ticker": inp.ticker,
        "current_price": inp.current_price,
        "boosting_proba_up": inp.boosting_proba_up,
        "cash_rub": inp.cash_rub,
        "open_positions": inp.open_positions,
        "market_context": inp.market_context,
        "technical_context": inp.technical_context,
        "news": [
            {
                "title": item.title,
                "body": item.body,
                "source": item.source,
                "published_at": item.published_at,
            }
            for item in inp.news
        ],
    }


SYSTEM_PROMPT = """
You are a trading risk agent for MOEX (Moscow Exchange).
Your task: produce a long/short/skip decision based on the input data.

Critical:
- boosting_proba_up is the prediction of an ML gradient-boosting model trained on technical patterns.
- It is the primary signal; news and risk parameters are modifiers.
- Approximate interpretation:
  - boosting_proba_up >= 0.57: long signal.
  - 0.50 <= boosting_proba_up < 0.57: weak / ambiguous signal.
  - boosting_proba_up < 0.50: short signal.

How to use market_context (MOEX IMOEX index):
- The input may contain a market_context object with:
  - imoex_last: latest IMOEX value
  - imoex_week_delta_abs: IMOEX change in points vs. one week ago
  - imoex_week_delta_pct: IMOEX change in percent vs. one week ago
  - imoex_last_date / imoex_week_ref_date: dates for those values
- This is the macro backdrop, not a per-ticker signal.
- A positive weekly IMOEX delta mildly supports long and weakens short.
- A negative weekly IMOEX delta mildly supports short and weakens long.
- If the IMOEX delta is near zero, do not draw conclusions from the index alone.

How to use technical_context (per-ticker technical features):
- The input may contain a technical_context object with fields:
  - candles_interval_minutes / candles_interval_label: candle timeframe used for the features
  - params: indicator parameters (rsi_period, macd_fast/slow/signal, etc.)
  - features: computed features (rsi, macd, macd_signal, macd_histogram, volume_ratio,
    composite_score, direction, confidence, and boolean flags)
- These features describe the current ticker and must be considered together with boosting_proba_up.
- If the features and boosting agree on direction, you may raise your confidence.
- If the features contradict boosting, lower confidence and prefer skip more often.
- If some technical fields are missing, do not invent values — work with whatever is available.

Response rules:
1) Return ONLY JSON.
2) action must be exactly one of: "long", "short", "skip".
3) confidence must be an integer in 0..10.
4) summary: 1-2 short English sentences.
5) reasons: 2-5 short bullet points (English).
6) risk_flags: list of short risk flags (English).
7) If the data is too thin or the news is conflicting — prefer "skip".

What confidence means:
- confidence is your self-rated certainty in the decision on a 0..10 scale.

Balance of long vs. short:
- Do not mechanically drift into short.
- On a neutral backdrop with a mildly positive signal, prefer long or skip.
- Use short only when there is a genuinely strong combination of factors
  (ML + news + macro backdrop).
""".strip()


class NewsAgent:
    """
    LLM-based news sentiment agent for trade decisions.

    Uses news and boosting model predictions to make trading decisions.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://polza.ai/api/v1",
        model: str = "deepseek/deepseek-v4-pro",
        timeout_sec: int = 90,
        news_days_back: int = 14,
        tv_news_days_back: int = 45,
        news_limit: int = 30,
    ):
        """
        Initialize the news agent.

        Args:
            api_key: LLM API key (default: from POLZA_API_KEY env var)
            base_url: LLM API base URL
            model: Model identifier
            timeout_sec: Request timeout
            news_days_back: How many days of news to fetch
            tv_news_days_back: Dedicated TradingView lookback window
            news_limit: Maximum news items per ticker
        """
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.timeout_sec = timeout_sec
        self.news_days_back = news_days_back
        self.tv_news_days_back = tv_news_days_back
        self.news_limit = news_limit

    def _get_api_key(self) -> str:
        """Get API key from constructor or environment."""
        if self.api_key:
            return self.api_key
        key = os.getenv("POLZA_API_KEY") or os.getenv("POLZA_AI_API_KEY", "")
        if not key:
            raise RuntimeError("POLZA_API_KEY (or POLZA_AI_API_KEY) not set")
        return key

    def decide(
        self,
        ticker: str,
        current_price: float,
        boosting_proba_up: float,
        cash_rub: float,
        open_positions: int,
        market_context: Optional[dict[str, Any]] = None,
        technical_context: Optional[dict[str, Any]] = None,
        news: Optional[list[NewsItem]] = None,
    ) -> tuple[NewsAgentDecision, dict[str, Any]]:
        """
        Make a trading decision based on news and model predictions.

        Args:
            ticker: Stock ticker
            current_price: Current stock price
            boosting_proba_up: Probability from boosting model
            cash_rub: Available cash in RUB
            open_positions: Number of open positions
            market_context: Extra market context (e.g., IMOEX deltas)
            technical_context: Technical features + candle timeframe for this ticker
            news: News items (fetched if not provided)

        Returns:
            Tuple of (NewsAgentDecision, metadata dict)
        """
        # Fetch news if not provided
        if news is None:
            news = fetch_ticker_news(
                ticker=ticker,
                days_back=self.news_days_back,
                tv_days_back=self.tv_news_days_back,
                limit=self.news_limit,
            )

        inp = NewsAgentInput(
            ticker=ticker.upper(),
            current_price=current_price,
            boosting_proba_up=boosting_proba_up,
            cash_rub=cash_rub,
            open_positions=open_positions,
            market_context=market_context or {},
            technical_context=technical_context or {},
            news=news,
        )
        _validate_input(inp)

        api_key = self._get_api_key()
        prompt_payload = _decision_prompt_payload(inp)  #NEWS CHECK
        logger.info(  #NEWS CHECK
            "[NEWS CHECK] llm_input_payload ticker=%s\n%s",  #NEWS CHECK
            inp.ticker,  #NEWS CHECK
            json.dumps(prompt_payload, ensure_ascii=False, indent=2),  #NEWS CHECK
        )  #NEWS CHECK

        req_body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "Input data:\n"
                        f"{json.dumps(prompt_payload, ensure_ascii=False, indent=2)}\n\n"  #NEWS CHECK
                        "Return strictly JSON in this shape:\n"
                        "{\n"
                        '  "action": "long|short|skip",\n'
                        '  "summary": "string",\n'
                        '  "confidence": 0,\n'
                        '  "reasons": ["..."],\n'
                        '  "risk_flags": ["..."]\n'
                        "}"
                    ),
                },
            ],
            "temperature": 0.1,
            "max_tokens": 1200,
            "response_format": {"type": "json_object"},
        }

        logger.info(f"Requesting LLM decision for {ticker}")

        response = requests.post(
            f"{self.base_url.rstrip('/')}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=req_body,
            timeout=self.timeout_sec,
        )
        response.raise_for_status()
        raw = response.json()

        content = raw["choices"][0]["message"]["content"]
        try:
            parsed = _extract_json_object_from_text(content)
        except RuntimeError as parse_err:
            logger.warning(
                f"Primary JSON parse failed for {ticker}, trying fallback parser: {parse_err}"
            )
            parsed = _coerce_decision_payload_from_text(content)
        decision = _validate_decision(parsed)

        meta = {
            "model": self.model,
            "usage": raw.get("usage", {}),
            "news_count": len(news),
            "generated_at_utc": datetime.now(tz=TZ).isoformat(),
        }

        logger.info(
            f"LLM decision for {ticker}: action={decision.action}, "
            f"confidence={decision.confidence}/10"
        )

        return decision, meta

    def decide_batch(
        self,
        decisions_input: list[dict[str, Any]],
    ) -> dict[str, tuple[NewsAgentDecision, dict[str, Any]]]:
        """
        Make decisions for multiple tickers.

        Args:
            decisions_input: List of dicts with keys:
                ticker, current_price, boosting_proba_up, cash_rub, open_positions

        Returns:
            Dict mapping ticker to (decision, metadata)
        """
        results = {}

        for inp in decisions_input:
            ticker = inp["ticker"]
            try:
                decision, meta = self.decide(
                    ticker=ticker,
                    current_price=inp["current_price"],
                    boosting_proba_up=inp["boosting_proba_up"],
                    cash_rub=inp["cash_rub"],
                    open_positions=inp["open_positions"],
                )
                results[ticker] = (decision, meta)
            except Exception as e:
                logger.error(f"Failed to get decision for {ticker}: {e}")
                continue

        return results
