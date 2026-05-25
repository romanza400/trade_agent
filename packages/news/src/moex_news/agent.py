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
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Optional
from zoneinfo import ZoneInfo

import requests
from pydantic import (
    BaseModel,
    Field as PydanticField,
    ValidationError,
    field_validator,
    model_validator,
)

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


@dataclass
class UniverseReviewItem:
    """Compact summary of one Pass-1 result for Pass-2 portfolio review."""

    ticker: str
    boosting_proba_up: float
    technical_direction: Optional[str] = None  # "bullish" | "bearish" | "neutral"
    technical_composite_score: Optional[float] = None  # in [-1, +1]
    pass1_action: Action = "skip"
    pass1_confidence: int = 0  # 0..10 scale
    pass1_summary: str = ""
    pass1_risk_flags: list[str] = field(default_factory=list)
    amplitude_score: Optional[float] = None  # 0..1 aggregated price dynamics score


@dataclass
class ReviewedDecision:
    """Pass-2 revision of a Pass-1 decision for a single ticker."""

    ticker: str
    action: Action
    confidence: int  # 0..10 scale
    delta_reason: str = ""


class Pass2ReviewEntry(BaseModel):
    """Validated Pass-2 row.

    Compact format: ["SBER", "short", 5, "top ML"].
    Legacy dict format is accepted for backward compatibility.
    """

    ticker: str
    action: Action
    confidence: int
    delta_reason: str = ""

    @model_validator(mode="before")
    @classmethod
    def _from_compact_row(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            if len(value) < 3:
                raise ValueError("compact review row must have at least 3 items")
            return {
                "ticker": value[0],
                "action": value[1],
                "confidence": value[2],
                "delta_reason": value[3] if len(value) > 3 else "",
            }
        return value

    @field_validator("ticker", mode="before")
    @classmethod
    def _normalize_ticker(cls, value: Any) -> str:
        ticker = str(value or "").strip().upper()
        if not ticker:
            raise ValueError("ticker is empty")
        return ticker

    @field_validator("action", mode="before")
    @classmethod
    def _normalize_action(cls, value: Any) -> str:
        return str(value or "").strip().lower()

    @field_validator("confidence", mode="before")
    @classmethod
    def _normalize_confidence(cls, value: Any) -> int:
        try:
            confidence = int(value)
        except (TypeError, ValueError):
            confidence = 0
        return max(0, min(10, confidence))

    @field_validator("delta_reason", mode="before")
    @classmethod
    def _normalize_delta_reason(cls, value: Any) -> str:
        return str(value or "").strip()[:80]


class Pass2ReviewResponse(BaseModel):
    """Validated Pass-2 envelope.

    New compact shape is {"r": [[ticker, action, confidence, tag], ...]}.
    Old {"reviewed": [{"ticker": ...}]} responses are still accepted.
    """

    r: list[Any] = PydanticField(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _accept_legacy_reviewed_key(cls, value: Any) -> Any:
        if isinstance(value, dict) and "r" not in value and "reviewed" in value:
            return {"r": value.get("reviewed")}
        return value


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


def _recover_partial_reviewed_array(text: str) -> list[dict[str, Any]]:
    """
    Best-effort partial recovery for a truncated Pass-2 ``{"reviewed": [ ... ]}``
    response.

    When the LLM hits ``max_tokens`` mid-array, the closing ``]`` and ``}`` are
    missing and standard JSON parsing fails. This helper walks the raw text,
    extracts every fully-closed ``{...}`` object inside the ``reviewed`` array,
    and returns whichever entries are intact. Unfinished trailing object is
    discarded.

    Returns ``[]`` if nothing salvageable is found.
    """
    raw = (text or "").strip()
    if not raw:
        return []

    array_start = raw.find('"reviewed"')
    if array_start == -1:
        return []
    bracket = raw.find("[", array_start)
    if bracket == -1:
        return []

    out: list[dict[str, Any]] = []
    i = bracket + 1
    n = len(raw)
    while i < n:
        # Skip whitespace and commas between entries.
        while i < n and raw[i] in " \t\r\n,":
            i += 1
        if i >= n or raw[i] != "{":
            break

        depth = 0
        in_str = False
        escaped = False
        obj_start = i
        end = -1
        while i < n:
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
                        end = i + 1
                        break
            i += 1

        if end == -1:
            break  # truncated — discard the partial trailing object

        chunk = raw[obj_start:end]
        try:
            parsed = json.loads(chunk)
            if isinstance(parsed, dict):
                out.append(parsed)
        except json.JSONDecodeError:
            pass
        i = end

    return out


def _recover_partial_compact_review_array(text: str) -> list[list[Any]]:
    """
    Best-effort partial recovery for compact Pass-2 ``{"r": [[...], ...]}``.

    If the model truncates the outer array, every fully closed inner row is still
    usable. The unfinished trailing row is discarded.
    """
    raw = (text or "").strip()
    if not raw:
        return []

    array_start = raw.find('"r"')
    if array_start == -1:
        return []
    bracket = raw.find("[", array_start)
    if bracket == -1:
        return []

    out: list[list[Any]] = []
    i = bracket + 1
    n = len(raw)
    while i < n:
        while i < n and raw[i] in " \t\r\n,":
            i += 1
        if i >= n or raw[i] != "[":
            break

        depth = 0
        in_str = False
        escaped = False
        row_start = i
        end = -1
        while i < n:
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
                elif ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                    if depth == 0:
                        end = i + 1
                        break
            i += 1

        if end == -1:
            break

        chunk = raw[row_start:end]
        try:
            parsed = json.loads(chunk)
            if isinstance(parsed, list):
                out.append(parsed)
        except json.JSONDecodeError:
            pass
        i = end

    return out


def _validate_pass2_review_entries(entries: list[Any]) -> list[ReviewedDecision]:
    """Validate compact/legacy Pass-2 rows without letting one bad row fail all."""
    reviewed: list[ReviewedDecision] = []
    for entry in entries:
        try:
            item = Pass2ReviewEntry.model_validate(entry)
        except ValidationError as exc:
            logger.warning("Pass-2 invalid review row ignored: %s", exc)
            continue
        reviewed.append(
            ReviewedDecision(
                ticker=item.ticker,
                action=item.action,
                confidence=item.confidence,
                delta_reason=item.delta_reason,
            )
        )
    return reviewed


def _validate_pass2_review_response(payload: dict[str, Any]) -> list[ReviewedDecision]:
    """Validate a full Pass-2 response envelope with Pydantic."""
    envelope = Pass2ReviewResponse.model_validate(payload)
    if not isinstance(envelope.r, list):
        return []
    return _validate_pass2_review_entries(envelope.r)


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
Ты — портфельный аналитик торгового бота на MOEX (Московская биржа, российский
фондовый рынок — акции и фьючерсы РФ). В каждом вызове ты оцениваешь ОДИН
тикер из вселенной 20 кандидатов, которые соревнуются за 3 портфельных слота
(максимум 2 из них могут быть шортами). 
- Ты можешь ловить либо сильные движения, сигналы его в диапазон до 3 часов с профитом ~ 1% 
- Либо ты ловишь движения подольше, на несколько часов с профитом 1.5%
- Не бойся short, и long анализируй входные данные как фичи, далее лишь направления для тебя.

ГОРИЗОНТ И СТИЛЬ ТОРГОВЛИ
- Удержание позиции: КОРОТКАЯ ДИСТАНЦИЯ, 1–2 торговых дня. Это не интрадей-скальп
  и не долгосрочное удержание. Катализаторы с эффектом > 1 недели имеют слабый
  вес для решения; нужны драйверы, которые реализуются в ближайшие сутки-двое.
- На такой короткой дистанции старайся НЕ торговать против рынка: против текущего
  направления IMOEX (market_context) и против согласованной комбинации
  ML + technical_context. Шанс «дойти» против рынка за 1–2 дня мал — это
  отдельный мощный риск-фактор, отмечай его в risk_flags при появлении.
- Учитывай теханализ (technical_context) и прогноз бустинга в равной мере:
  тех. сигнал должен подтверждать или явно ослаблять ML, а не игнорироваться.
- ML-модель (LightGBM, бустинг) обучена бинарно предсказывать направление цены
  ЧЕРЕЗ 3 ТРЁХЧАСОВЫЕ СВЕЧИ (~9 часов вперёд). Класс 1 = цена пошла вверх (long),
  класс 0 = вниз (short). Поле boosting_proba_up — вероятность класса 1; чем
  выше, тем сильнее сигнал на long, чем ниже — тем сильнее на short. Это
  основной краткосрочный сигнал, согласованный с горизонтом удержания 1–2 дней.

КОНТЕКСТ, КОТОРЫЙ НУЖНО ПОМНИТЬ
- Твоё решение комбинируется с вероятностью ML в относительный score по всем 20 кандидатам.
  Реально открываются только топ-3 по score — слабые сигналы автоматически отсеиваются.
- Поэтому НЕ нужно по-защитному ставить "skip" просто из-за умеренной уверенности.
  Слабый actionable-сигнал просто не выиграет слот — он не повредит портфелю.
- Если почти у всех кандидатов будет "skip", бот уйдёт в fallback и распределит
  капитал РАВНЫМИ долями между TOP-3 тикерами по amplitude_score (активность
  цены за 5–10 дней). Это смягчает риск, но всё равно нежелательно — лучше
  чтобы LLM сама выбрала направление. Не давай системного приоритета long или
  short: выбирай ту сторону, где совокупный сигнал сильнее.
- Каждая открываемая нога масштабируется пропорционально своему score, поэтому один
  actionable-сигнал не ставит весь портфель на одну бумагу.
- Downstream-код трактует confidence < 3 как автоматический skip. Используй 0–2 только
  если action="skip"; если склоняешься к направлению — ставь confidence >= 3.

ИЕРАРХИЯ СИГНАЛОВ (от главного к второстепенным)
1) boosting_proba_up — основной сигнал из обученной LightGBM-модели на технических паттернах. 
    НЕ ОБЯЗАТЕЛЬНОЕ УСЛОВИЕ, просто бери во внимание как доп ФИЧУ.
   - proba_up >= 0.565          → склонность к long (сильная при >= 0.65).
   - 0.435 < proba_up < 0.565   → зона неопределённости (новости/тех. сигналы — тай-брейкер).
   - proba_up <= 0.435          → склонность к short (сильная при <= 0.35).
2) news — модификатор настроения. Свежий сильный катализатор может перевернуть направление
   в зоне неопределённости. Сильный ML-сигнал (>= 0.65 или <= 0.35) — обычно НЕ переворачивается,
   НО НЕ ВСЕГДА: при экстраординарном катализаторе (банкротство, делистинг, прямые санкции
   на эмитента, крупный форс-мажор, отзыв лицензии, остановка торгов) можно перевернуть и
   сильный ML-сигнал — но это редкое исключение, в обычных новостях так не делай.
3) technical_context — индикаторы на 1h-свечах. Используй как подтверждение/опровержение ML.
   features (что приходит и как интерпретировать):
     - rsi: 0..100. Перекупленность при rsi > params.rsi_overbought (обычно 70),
       перепроданность при rsi < params.rsi_oversold (обычно 30). Бери пороги из params.
     - macd, macd_signal: значения линий MACD. Сам по себе уровень не важен,
       важна их разность и пересечения.
     - macd_histogram = macd - macd_signal:
         > 0 → бычий импульс, < 0 → медвежий, рост абсолютной величины → усиление.
     - volume_ratio = текущий объём / средний за params.volume_avg_period (обычно 20).
         > 1 → объём выше среднего; >> 1.5 — заметный всплеск.
     - composite_score ∈ [-1, +1]: взвешенный технический скор.
         > +0.2 → бычий, < -0.2 → медвежий, между — нейтральный. |score| ≈ сила сигнала.
     - direction: "bullish" | "bearish" | "neutral" — итог технического анализа.
     - rsi_extreme: bool — true если rsi в зоне overbought/oversold.
     - macd_crossover: bool — true при пересечении линий MACD и signal (сильный триггер).
     - volume_spike: bool — true при объёмном всплеске.
     - confidence (в technical_context!): уверенность ТЕХНИЧЕСКОГО сигнала в [0, 1].
       НЕ путать с твоим output-полем confidence (0..10) — это разные шкалы и разные сущности.
   Как использовать:
     - direction/composite_score согласуются с ML → повышай твой confidence на 1–2.
     - direction/composite_score противоречат ML → понижай на 1–2, но НЕ переворачивай
       направление, если ML не в зоне неопределённости.
     - macd_crossover=true + согласие с ML → ещё +1 к твоему confidence.
     - rsi_extreme=true + сигнал в ту же сторону (rsi oversold + long, rsi overbought + short)
       → подтверждение; в противоположную сторону → сигнал «возможный разворот», осторожнее.
     - volume_spike=true усиливает уже существующий сигнал, но сам по себе направления не даёт.
     - Отсутствующие/null поля → игнорируй, не выдумывай значения.
   price_dynamics (в technical_context) — метрики ценовой динамики на дневных свечах:
     - range_pct_5d: (max_high_5d - min_low_5d) / close_today — общий размах за 5 дней (в долях, 0.02 = 2%).
     - signed_return_5d: (close_today - close_5d_ago) / close_5d_ago — направленное движение (+ вверх, - вниз).
     - avg_daily_range_pct: среднее за 10 дней от (high-low)/close — типичная дневная амплитуда.
     - trendiness: |signed_return_5d| / range_pct_5d — 1 = чистый тренд, 0 = пила.
     Все значения float в долях. null = нехватка данных → игнорируй.

3.5) price_dynamics — фильтр боковика и поиск активов с реальным движением:
   - range_pct_5d < 0.015 → боковик, confidence -2, risk_flag "боковик"
   - avg_daily_range_pct < 0.010 → спящий актив, confidence -1
   - trendiness < 0.30 при range_pct_5d > 0.030 → пила, не повышай confidence
     на широком range, risk_flag "пила"
   - trendiness > 0.70 → тренд; знак signed_return_5d даёт направление.
     Согласовано с ML → +1, против ML → -1 и risk_flag "против тренда"
   - range_pct_5d > 0.025 И trendiness > 0.50 → здоровое движение с амплитудой
     и направлением. Это предпочтительный сетап для горизонта 1–2 дня: есть куда
     идти и есть тренд. Если ML согласован → +1 к confidence.
   - null поля → пропустить
   ОБЩИЙ ПРИНЦИП: при прочих равных предпочитай кандидатов с заметной амплитудой
   (range_pct_5d > 0.02) и выраженным направлением (trendiness > 0.5). Узкий боковик —
   плохой кандидат даже при сильном ML, потому что цена физически не успеет дойти за
   1–2 дня.

4) market_context (недельная дельта IMOEX) — макро-фон. Сдвигает confidence максимум на ±1.
   Дельта около нуля → игнорируй.

ПРИМЕРНО КОГДА ИСПОЛЬЗОВАТЬ КАЖДОЕ ДЕЙСТВИЕ. ПРАВИЛО НЕ СТРОГИЕ, МОЖНО ОТКЛОНЯТЬСЯ ПРИ НАЛИЧИИ СВОЕГО МНЕНИЯ.
- long  : proba_up >= 0.565, ИЛИ proba_up в [0.50, 0.565) с поддержкой news/technicals/macro.
- short : proba_up <= 0.435, ИЛИ proba_up в (0.435, 0.50] при явно медвежьей комбинации
          news + technicals + macro. Разрешён так же свободно, как и long, если
          суммарный сигнал действительно медвежий.
- skip  : proba_up в зоне неопределённости И вторичные сигналы отсутствуют или конфликтуют
          между собой. Не ставь skip только из-за того, что confidence будет небольшим —
          низкий confidence на реальном направлении нормален, ранжирование его отфильтрует.

КАЛИБРОВКА CONFIDENCE (целое 0..10)
- 0–2  : эквивалент skip. Только при action="skip".
- 3–4  : слабая уверенность. Направление правдоподобно, но вторичные сигналы смешаны.
- 5–6  : уверенно. ML явно склоняется, как минимум один вторичный сигнал подтверждает.
- 7–8  : сильная уверенность. ML сильный И вторичные сигналы выровнены.
- 9–10 : очень сильная. Несколько независимых сигналов выровнены, серьёзных рисков нет.

ПРАВИЛА ВЫВОДА ВАЖНО!
- Возвращай ТОЛЬКО JSON-объект, никакого текста вне JSON.
- action: строго одно из "long" | "short" | "skip".
- confidence: целое число от 0 до 10.
- summary: 1–2 коротких предложения на русском.
- reasons: 2–5 коротких пунктов на русском; ссылайся на proba_up, конкретный индикатор
  или заголовок новости.
- risk_flags: список коротких конкретных рисков на русском (например, "отчётность завтра",
  "низкая ликвидность", "санкционный заголовок").
""".strip()


REVIEW_SYSTEM_PROMPT = """
Ты — портфельный менеджер MOEX-бота. Пересмотри Pass-1 решения по universe и
верни компактный JSON.

Правила:
- Открываются только top-N по score; max_shorts ограничивает число short.
- Меняй в основном confidence: сильные кандидаты >=6, средние 5, слабые 3-4.
- action меняй редко: skip→long/short только при сильном ML, но на твое усмотрение.
  (proba_up>=0.65 или <=0.35); long/short→skip только для слабых conf<=3.
- Не переворачивай long↔short. Не трогай Pass-1 с confidence>=7.
- Сильный ML (>=0.65 или <=0.35) не опускай ниже confidence=5.
- amplitude_score: <0.20 штраф -2; >0.60 бонус +1; >0.80 бонус +1..2.
- market_context даёт только лёгкий сдвиг confidence ±1.
- market_news_summary — свежая краткая выжимка по рынку РФ/MOEX; используй только
  как общий фон и не заменяй ею ML/technical.

Верни ТОЛЬКО JSON:
{"r":[["SBER","long",8,"топ ML"]]}

Для каждого входного ticker нужна одна строка массива в том же порядке:
[ticker, action, confidence, tag]. action строго "long"|"short"|"skip";
confidence целое 0..10; tag — короткий тег до 80 символов.
""".strip()


class NewsAgent:
    """
    LLM-based news sentiment agent for trade decisions.

    Uses news and boosting model predictions to make trading decisions.
    """
    PASS2_MAX_TOKENS = 8192
    PASS2_SUMMARY_MAX_CHARS = 80
    PASS2_RISK_FLAGS_MAX_ITEMS = 2
    PASS2_RETRY_BACKOFF_SECONDS = (2.0, 4.0)
    PASS2_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://polza.ai/api/v1",
        model: str = "deepseek/deepseek-v4-pro",
        pass1_max_tokens: int = 4100,
        pass2_model: str = "qwen/qwen3.6-35b-a3b",
        timeout_sec: int = 230,
        pass2_timeout_sec: Optional[int] = None,
        pass2_max_tokens: int = 8192,
        pass2_reasoning_enabled: bool = True,
        pass2_reasoning_exclude: bool = True,
        pass2_reasoning_effort: str = "low",
        pass2_reasoning_max_tokens: int = 300,
        pass2_market_news_enabled: bool = True,
        pass2_market_news_model: str = "qwen/qwen3.6-35b-a3b",
        pass2_market_news_max_tokens: int = 3500,
        pass2_market_news_max_results: int = 5,
        pass2_market_news_timeout_sec: int = 60,
        pass2_market_news_query: str = (
            "главные новости российского фондового рынка MOEX сегодня акции рубль нефть санкции"
        ),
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
            pass1_max_tokens: Max output budget for pass-1 ticker decision
            pass2_model: Model identifier for portfolio review
            timeout_sec: Request timeout
            pass2_timeout_sec: Dedicated timeout for portfolio review
            pass2_max_tokens: Max output budget for pass-2 (reasoning + content)
            pass2_reasoning_enabled: Enable pass-2 reasoning mode
            pass2_reasoning_exclude: Hide pass-2 reasoning from API response
            pass2_reasoning_effort: pass-2 reasoning effort level
            pass2_reasoning_max_tokens: Max token budget reserved for pass-2 reasoning
            pass2_market_news_enabled: Whether to add web-search market summary to pass-2
            pass2_market_news_model: LLM model used for web-search market summary
            pass2_market_news_max_tokens: Max output budget for market web summary
            pass2_market_news_max_results: Web-search result count for market summary
            pass2_market_news_timeout_sec: Market summary request timeout
            pass2_market_news_query: Search prompt for market summary
            news_days_back: How many days of news to fetch
            tv_news_days_back: Dedicated TradingView lookback window
            news_limit: Maximum news items per ticker
        """
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.pass1_max_tokens = max(512, int(pass1_max_tokens))
        self.pass2_model = pass2_model
        self.timeout_sec = timeout_sec
        self.pass2_timeout_sec = pass2_timeout_sec or timeout_sec
        self.pass2_max_tokens = max(512, int(pass2_max_tokens))
        self.pass2_reasoning_enabled = bool(pass2_reasoning_enabled)
        self.pass2_reasoning_exclude = bool(pass2_reasoning_exclude)
        self.pass2_reasoning_effort = str(pass2_reasoning_effort).strip() or "low"
        self.pass2_reasoning_max_tokens = max(0, int(pass2_reasoning_max_tokens))
        self.pass2_market_news_enabled = pass2_market_news_enabled
        self.pass2_market_news_model = pass2_market_news_model
        self.pass2_market_news_max_tokens = max(256, int(pass2_market_news_max_tokens))
        self.pass2_market_news_max_results = max(1, int(pass2_market_news_max_results))
        self.pass2_market_news_timeout_sec = max(10, int(pass2_market_news_timeout_sec))
        self.pass2_market_news_query = pass2_market_news_query
        self.news_days_back = news_days_back
        self.tv_news_days_back = tv_news_days_back
        self.news_limit = news_limit

    def _get_api_key(self) -> str:
        """Get API key from constructor or environment."""
        if self.api_key:
            return self.api_key
        key = os.getenv("POLZA_API_KEY")
        if not key:
            raise RuntimeError("POLZA_API_KEY not set")
        self.api_key = key
        logger.info(f"POLZA_API_KEY initialized for news agent {self.api_key[:9]}...")
        return key

    @classmethod
    def _is_retryable_pass2_error(cls, exc: Exception) -> bool:
        """Whether pass-2 request error is worth retrying."""
        if isinstance(exc, (requests.Timeout, requests.ConnectionError)):
            return True
        if isinstance(exc, requests.HTTPError) and exc.response is not None:
            return int(exc.response.status_code) in cls.PASS2_RETRYABLE_STATUS_CODES
        return False

    def fetch_pass2_market_news_summary(self) -> str:
        """
        Fetch a short current-market summary via Polza web plugin for pass-2.

        This is intentionally separate from the JSON-only pass-2 request because
        web-search annotations and strict JSON response_format do not mix well.
        Any failure returns an empty string so trading falls back to the normal
        pass-2 payload without stopping the bot.
        """
        if not self.pass2_market_news_enabled:
            return ""

        api_key = self._get_api_key()
        today = datetime.now(tz=TZ).strftime("%Y-%m-%d")
        search_prompt = f"{self.pass2_market_news_query} {today}"
        req_body = {
            "model": self.pass2_market_news_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Ты кратко суммируешь свежий фон российского фондового рынка. "
                        "Верни только 4-6 коротких пунктов на русском: рынок, рубль, нефть, "
                        "санкции/геополитика, ключевые сектора/эмитенты MOEX. Без JSON."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Найди и кратко обобщи главные новости российского фондового "
                        f"рынка/MOEX за сегодня ({today}). Не давай торговых рекомендаций."
                    ),
                },
            ],
            "temperature": 0.2,
            "max_tokens": self.pass2_market_news_max_tokens,
            "plugins": [
                {
                    "id": "web",
                    "max_results": self.pass2_market_news_max_results,
                    "search_prompt": search_prompt,
                }
            ],
        }

        try:
            response = requests.post(
                f"{self.base_url.rstrip('/')}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=req_body,
                timeout=self.pass2_market_news_timeout_sec,
            )
            response.raise_for_status()
            raw = response.json()
            choice0 = (raw.get("choices") or [{}])[0]
            message = choice0.get("message") or {}
            content = str(message.get("content") or "").strip()
            annotations = message.get("annotations") or []
            usage = raw.get("usage", {}) or {}
            if not content:
                logger.warning(
                    "Pass-2 market web summary returned empty content: "
                    "model=%s finish_reason=%s message_keys=%s annotations=%s",
                    self.pass2_market_news_model,
                    choice0.get("finish_reason"),
                    sorted(message.keys()),
                    len(annotations) if isinstance(annotations, list) else "?",
                )
                return ""
            summary = content[:1200]
            logger.info(
                "Pass-2 market web summary fetched: model=%s chars=%s annotations=%s "
                "tokens prompt=%s completion=%s total=%s preview=%r",
                self.pass2_market_news_model,
                len(summary),
                len(annotations) if isinstance(annotations, list) else "?",
                usage.get("prompt_tokens", "?"),
                usage.get("completion_tokens", "?"),
                usage.get("total_tokens", "?"),
                summary[:300],
            )
            return summary
        except Exception as exc:  # noqa: BLE001 - market summary must never stop trading
            logger.warning("Pass-2 market web summary failed: %s", exc)
            return ""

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
        prompt_payload = _decision_prompt_payload(inp)

        req_body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "Входные данные:\n"
                        f"{json.dumps(prompt_payload, ensure_ascii=False, indent=2)}\n\n"
                        "Верни строго JSON в таком виде:\n"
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
            "temperature": 0.3,
            "max_tokens": self.pass1_max_tokens,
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

        usage = raw.get("usage", {}) or {}
        meta = {
            "model": self.model,
            "usage": usage,
            "news_count": len(news),
            "generated_at_utc": datetime.now(tz=TZ).isoformat(),
        }

        logger.info(
            "LLM decision for %s: action=%s, confidence=%s/10 "
            "(tokens prompt=%s completion=%s total=%s)",
            ticker,
            decision.action,
            decision.confidence,
            usage.get("prompt_tokens", "?"),
            usage.get("completion_tokens", "?"),
            usage.get("total_tokens", "?"),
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

    def review_universe(
        self,
        items: list[UniverseReviewItem],
        portfolio_constraints: dict[str, Any],
        market_context: Optional[dict[str, Any]] = None,
    ) -> dict[str, ReviewedDecision]:
        """
        Pass-2 portfolio review: one LLM call that re-ranks Pass-1 decisions
        with awareness of the full candidate universe.

        Args:
            items: Per-ticker compact summaries from Pass 1 (in original order).
            portfolio_constraints: e.g. {"target_positions": 3, "max_shorts": 2,
                                          "available_cash_rub": 950000.0}.
            market_context: IMOEX deltas (same shape as in Pass 1).

        Returns:
            Dict mapping ticker -> ReviewedDecision. Missing tickers (or full failure)
            mean: caller should keep the corresponding Pass-1 result as-is.
        """
        if not items:
            return {}

        candidates_payload = [
            {
                "ticker": it.ticker,
                "boosting_proba_up": round(float(it.boosting_proba_up), 4),
                "technical_direction": it.technical_direction,
                "technical_composite_score": (
                    round(float(it.technical_composite_score), 3)
                    if it.technical_composite_score is not None
                    else None
                ),
                "pass1_action": it.pass1_action,
                "pass1_confidence": int(it.pass1_confidence),
                "pass1_summary": it.pass1_summary[: self.PASS2_SUMMARY_MAX_CHARS],
                "pass1_risk_flags": list(it.pass1_risk_flags or [])[
                    : self.PASS2_RISK_FLAGS_MAX_ITEMS
                ],
                "amplitude_score": (
                    round(float(it.amplitude_score), 3)
                    if it.amplitude_score is not None
                    else None
                ),
            }
            for it in items
        ]
        review_payload = {
            "portfolio_constraints": portfolio_constraints,
            "market_context": market_context or {},
            "candidates": candidates_payload,
        }
        market_news_summary = self.fetch_pass2_market_news_summary()
        if market_news_summary:
            review_payload["market_news_summary"] = market_news_summary

        api_key = self._get_api_key()
        reasoning_payload: dict[str, Any] = {
            "enabled": self.pass2_reasoning_enabled,
            "exclude": self.pass2_reasoning_exclude,
        }
        # Polza API allows only one of reasoning.effort or reasoning.max_tokens.
        if self.pass2_reasoning_max_tokens > 0:
            reasoning_payload["max_tokens"] = self.pass2_reasoning_max_tokens
        else:
            reasoning_payload["effort"] = self.pass2_reasoning_effort
        req_body = {
            "model": self.pass2_model,
            "messages": [
                {"role": "system", "content": REVIEW_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "Данные предварительных решений Pass 1:\n"
                        f"{json.dumps(review_payload, ensure_ascii=False, indent=2)}\n\n"
                        'Верни строго компактный JSON: {"r":[["TICKER","long|short|skip",5,"tag"]]}'
                    ),
                },
            ],
            "temperature": 0.2,
            "max_tokens": self.pass2_max_tokens,
            "response_format": {"type": "json_object"},
            "reasoning": reasoning_payload,
        }

        logger.info(
            "Requesting Pass-2 portfolio review for %s tickers "
            "(model=%s max_tokens=%s timeout=%ss reasoning_enabled=%s "
            "reasoning_exclude=%s reasoning_effort=%s reasoning_max_tokens=%s)",
            len(items),
            self.pass2_model,
            self.pass2_max_tokens,
            self.pass2_timeout_sec,
            self.pass2_reasoning_enabled,
            self.pass2_reasoning_exclude,
            self.pass2_reasoning_effort,
            self.pass2_reasoning_max_tokens,
        )
        endpoint = f"{self.base_url.rstrip('/')}/chat/completions"
        raw: Optional[dict[str, Any]] = None
        max_attempts = len(self.PASS2_RETRY_BACKOFF_SECONDS) + 1
        last_error: Optional[Exception] = None

        for attempt in range(1, max_attempts + 1):
            try:
                response = requests.post(
                    endpoint,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=req_body,
                    timeout=self.pass2_timeout_sec,
                )
                response.raise_for_status()
                raw = response.json()
                break
            except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as exc:
                last_error = exc
                if not self._is_retryable_pass2_error(exc) or attempt >= max_attempts:
                    raise
                delay = self.PASS2_RETRY_BACKOFF_SECONDS[attempt - 1]
                logger.warning(
                    "Pass-2 request attempt %s/%s failed (%s) — retry in %.1fs",
                    attempt,
                    max_attempts,
                    exc,
                    delay,
                )
                time.sleep(delay)

        if raw is None:
            raise RuntimeError(
                f"Pass-2 request failed after {max_attempts} attempts: {last_error}"
            )

        usage = raw.get("usage", {}) or {}
        logger.info(
            "Pass-2 LLM usage: prompt=%s completion=%s total=%s",
            usage.get("prompt_tokens", "?"),
            usage.get("completion_tokens", "?"),
            usage.get("total_tokens", "?"),
        )

        choices = raw.get("choices") or []
        choice0 = choices[0] if choices else {}
        message = choice0.get("message") or {}
        content = message.get("content") or ""
        reasoning_content = (
            message.get("reasoning_content")
            or message.get("reasoning")
            or message.get("thinking")
            or ""
        )
        logger.info(
            "Pass-2 response debug: finish_reason=%s message_keys=%s "
            "content_len=%s reasoning_len=%s content_preview=%r reasoning_preview=%r",
            choice0.get("finish_reason"),
            sorted(message.keys()),
            len(content),
            len(str(reasoning_content)),
            str(content)[:300],
            str(reasoning_content)[:300],
        )

        try:
            parsed = _extract_json_object_from_text(content)
            reviewed_decisions = _validate_pass2_review_response(parsed)
        except (RuntimeError, ValidationError) as parse_err:
            logger.warning(
                "Pass-2 JSON parse failed: %s — trying partial recovery", parse_err
            )
            compact_rows = _recover_partial_compact_review_array(content)
            if compact_rows:
                reviewed_decisions = _validate_pass2_review_entries(compact_rows)
            else:
                legacy_rows = _recover_partial_reviewed_array(content)
                reviewed_decisions = _validate_pass2_review_entries(legacy_rows)

            if not reviewed_decisions:
                return {}
            logger.info(
                "Pass-2 partial recovery salvaged %s valid entries from broken JSON",
                len(reviewed_decisions),
            )

        if not reviewed_decisions:
            logger.warning("Pass-2 returned no valid review rows, ignoring")
            return {}

        result: dict[str, ReviewedDecision] = {}
        for decision in reviewed_decisions:
            result[decision.ticker] = decision

        logger.info(
            "Pass-2 review parsed: %s/%s tickers revised", len(result), len(items)
        )
        return result
