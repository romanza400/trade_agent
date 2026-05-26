"""Configuration management for MOEX trading bot."""

from decimal import Decimal
from pathlib import Path
from typing import Optional

import yaml
from pydantic import ConfigDict, Field
from pydantic_settings import BaseSettings


class TradingSettings(BaseSettings):
    """Trading-related settings."""
    total_capital: Decimal = Decimal("1000000")
    position_size: Decimal = Decimal("100000")
    max_position_size: Decimal = Decimal("370000")  # Hard cap per single asset in RUB
    max_positions: int = 3
    commission_rate: Decimal = Decimal("0.0005")  # 0.05% per side
    
    # Exit parameters
    stop_loss_pct: float = 2.0
    take_profit_pct: float = 6.0
    time_exit_hours: int = 4
    time_exit_min_move_pct: float = 0.3
    flatten_eod: bool = False


class RiskSettings(BaseSettings):
    """Risk management settings."""
    max_drawdown_pct: float = 10.0
    max_sector_concentration_pct: float = 40.0
    max_correlated_positions: int = 3
    max_open_shorts: int = 2
    min_expected_move_pct: float = 0.5  # 5x commission


class TechnicalSettings(BaseSettings):
    """Technical analysis settings."""
    rsi_period: int = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    volume_avg_period: int = 20
    history_days: int = 60


class UniverseSettings(BaseSettings):
    """Universe screening settings."""
    liquidity_percentile: float = 80.0  # Top 80% by volume
    top_n_candidates: int = 10
    min_sectors: int = 3


class ScheduleSettings(BaseSettings):
    """Trading schedule settings (MSK timezone)."""

    model_config = ConfigDict(extra="ignore")

    weekday_start: str = "07:00"
    weekday_end: str = "23:50"
    weekend_start: str = "10:00"
    weekend_end: str = "19:00"
    poll_interval_seconds: int = 30
    # Legacy: unused when cadence comes from rebalance_day_pattern / rebalance_test_interval_minutes.
    cycle_interval_minutes: int = 60
    rebalance_day_pattern: list[int] = Field(default_factory=lambda: [2, 3])
    rebalance_test_interval_minutes: int = 0
    rebalance_top_n: int = 3
    rebalance_max_shorts: int = 2
    rebalance_cash_buffer_rub: Decimal = Decimal("20000")
    # If false (recommended for 2–3d cadence): longs only from real LLM BUY; no SELL→BUY synthetic long.
    rebalance_allow_promoted_long: bool = False
    # Жёсткий дедлайн полной ликвидации портфеля (ISO 8601 с TZ, например "2026-06-10T14:00:00+03:00").
    # По достижении этого момента бот:
    #   1) не открывает НОВЫЕ позиции,
    #   2) запускает строгий flatten до нуля у брокера (повтор раундов + margin-retry),
    #   3) завершает работу.
    # Пустая строка / None — дедлайн отключён.
    final_liquidation_at: Optional[str] = None

    # ---- Hybrid score (LLM × Boosting) ----
    # Формула (см. TradingBot._hybrid_score в main.py):
    #   ml_signed = (proba_up - 0.5) * 2.0    # для BUY: +1=боост за лонг, -1=против
    #             = (0.5 - proba_up) * 2.0    # для SELL: +1=боост за шорт, -1=против
    #   score_raw = w_llm * conf
    #             + w_boost * ml_signed             # знаковый: ШТРАФ при противоречии
    #             + w_agree * conf * max(0, ml_signed)   # БОНУС за согласие
    #   score     = max(0, score_raw)
    # При w_agree=0 и w_boost через max(0, …) — формула вырождается в исходную линейную.
    score_llm_weight: float = 0.6
    score_boost_weight: float = 0.4
    score_agreement_bonus: float = 0.2

    # ---- Risk Watcher (бывший Profit Watcher: один loop для TP и SL) ----
    # Параллельная корутина (см. TradingBot._profit_watcher_loop в main.py,
    # имя сохранено для минимизации диффа; в логах фигурирует как RISK WATCHER).
    # Каждые profit_watcher_interval_seconds опрашивает цены ОТКРЫТЫХ позиций
    # и в ОДНОМ проходе проверяет два сценария:
    #   * Take Profit: PnL ≥ profit_watcher_take_profit_pct
    #   * Stop Loss:   PnL ≤ -stop_loss_pct  (если stop_loss_enabled=true)
    # При обоих условиях одновременно (теоретический гэп) — приоритет TP.
    # При срабатывании позиция закрывается через executor.close_position
    # (long → SELL; short → BUY-to-cover; для шорта «прибыль» = цена упала,
    # «убыток» = цена выросла). Все остальные открытые позиции НЕ трогаются.
    # Watcher и основной rebalance синхронизированы через self._cycle_lock —
    # они никогда не выполняются параллельно (исключаем гонки по cash/брокеру).
    # Watcher не работает: вне рыночного окна, после final_liquidation_at,
    # и в первые *_min_hold_minutes после открытия позиции (защита от шума
    # сразу после _open_weighted_position).
    profit_watcher_enabled: bool = True
    profit_watcher_interval_seconds: int = 60
    profit_watcher_take_profit_pct: float = 1.57
    profit_watcher_min_hold_minutes: int = 10
    # После закрытия позиции (любой триггер — TP или SL): запустить мини-цикл
    # (screener+LLM) и добрать новые активы (не входящие в текущий
    # портфель и не только что закрытые) до rebalance_top_n.
    # Полный flatten остальных позиций НЕ выполняется.
    profit_watcher_replace_after_close: bool = True
    profit_watcher_replace_max_position_rub: Decimal = Decimal("350000")
    profit_watcher_apply_to_shorts: bool = True

    # Stop Loss — часть того же risk watcher'а (общий loop и интервал опроса).
    # Параметры независимые от TP, чтобы можно было настроить более чувствительный
    # антишум и независимое включение для шортов.
    stop_loss_enabled: bool = False
    stop_loss_pct: float = 2.0
    stop_loss_min_hold_minutes: int = 5
    stop_loss_apply_to_shorts: bool = True

    # Защита свежих позиций от ближайшего основного rebalance.
    # Если позиция открыта менее N минут назад (по реестру entry_time в
    # TradingBot, см. self._position_entry_times) — основной цикл её НЕ
    # закрывает, не пересчитывает и не пытается открыть тот же тикер заново.
    # Risk watcher (TP/SL) на свежие позиции продолжает действовать как обычно.
    # 0 = старое поведение (флэтить всё подряд).
    # NOTE: hold считается календарно, без учёта закрытых рынков (упрощение).
    rebalance_skip_fresh_positions_minutes: int = 0

    # Расширенный иммунитет для позиций, открытых через mini-replace
    # (risk watcher или time checker после фиксации/закрытия).
    # Эти позиции защищены от закрытия ОСНОВНЫМ rebalance в течение
    # watcher_replace_immunity_minutes минут после открытия.
    # Time checker и risk watcher НЕ учитывают этот иммунитет —
    # у них своя работа (TP/SL и возрастная фиксация прибыли).
    # Реестр живёт в TradingBot._watcher_replace_until.
    # 0 = иммунитет отключён (стандартное поведение).
    watcher_replace_immunity_minutes: int = 1440  # 24 часа

    # SL-иммунитет для позиций, открытых через mini-replace
    # (risk watcher или time checker).
    # В течение watcher_replace_sl_immunity_minutes минут после открытия
    # Stop Loss НЕ срабатывает для таких позиций.
    # Take Profit продолжает работать в любой момент.
    # После истечения иммунитета SL работает как обычно.
    # Реестр живёт в TradingBot._watcher_sl_immune_until.
    # 0 = отключить SL-иммунитет (SL действует сразу после sl_min_hold_minutes).
    watcher_replace_sl_immunity_minutes: int = 300  # 5 часов

    # ---- Time Checker (возрастная фиксация прибыли) ----
    # Отдельный параллельный цикл (не связан с risk watcher'ом). Каждые
    # time_checker_interval_seconds проходит по позициям и закрывает те,
    # которые:
    #   a) старше time_checker_max_hold_minutes минут (по реестру entry_time);
    #   b) PnL >= time_checker_min_profit_pct (минимальный порог прибыли, %).
    # Смысл: позиция живёт достаточно долго → пусть фиксирует прибыль, даже
    # если она не дотянула до TP%. Если PnL ниже порога — не трогаем, ждём или SL.
    # Порог защищает от закрытия с нулевой/отрицательной прибылью и потери
    # на комиссии при почти нулевом PnL.
    time_checker_enabled: bool = True
    time_checker_interval_seconds: int = 3600  # 1 час
    time_checker_max_hold_minutes: int = 330   # ~5.5 часов
    time_checker_min_profit_pct: float = 0.14  # минимальный PnL%, ниже которого не закрываем

    # ---- Graceful Shutdown (закрытие позиций по SIGTERM) ----
    # Когда контейнер получает SIGTERM (docker stop / k8s preStop), бот:
    #   1) request_shutdown() → _shutdown_event.set()
    #   2) в shutdown() закрывает ВСЕ открытые позиции у брокера (graceful_shutdown_close_positions=true)
    #   3) завершается.
    # Если false — при SIGTERM позиции остаются у брокера (старое поведение).
    graceful_shutdown_close_positions: bool = True


class DataSettings(BaseSettings):
    """Data storage and API settings."""
    moex_base_url: str = "https://iss.moex.com/iss"
    data_dir: Path = Path("/data")
    sqlite_db: str = "trading.db"
    parquet_dir: str = "ohlcv"
    api_rate_limit_per_second: float = 1.0

class BrokerSettings(BaseSettings):
    """Broker configuration."""
    type: str = "arenago"  # "paper" or "arenago"
    portfolio_name: str = "moex_trading_bot"  # Portfolio/bot name for Arenago

class BoostingSettings(BaseSettings):
    """ML boosting model settings."""
    enabled: bool = True
    model_path: str = "config/artifacts/model.pkl"
    features_path: str = "config/artifacts/features.pkl"
    fill_values_path: str = "config/artifacts/fill_values.pkl"
    cache_dir: str = "/data/cache"
    lookback_days: int = 45
    warmup_days: int = 180
    candle_period: str = "3h"  # 3-hour candles for model
    # Signal thresholds
    strong_bullish_threshold: float = 0.58  # proba_up >= this = strong long
    strong_bearish_threshold: float = 0.42  # proba_up <= this = strong short


class NewsSettings(BaseSettings):
    """News sentiment and LLM settings."""
    enabled: bool = True
    two_pass_enabled: bool = True
    llm_base_url: str = "https://polza.ai/api/v1"
    llm_model: str = "deepseek/deepseek-v4-flash"
    pass1_max_tokens: int = 4100
    pass1_thinking_disabled: bool = True
    pass2_model: str = "qwen/qwen3.6-35b-a3b"
    llm_timeout_sec: int = 230
    llm_pass2_timeout_sec: int = 900
    pass2_max_tokens: int = 8192
    pass2_reasoning_enabled: bool = True
    pass2_reasoning_exclude: bool = True
    pass2_reasoning_effort: str = "low"
    pass2_reasoning_max_tokens: int = 300
    pass2_top_n: int = 10
    pass2_market_news_enabled: bool = True
    pass2_market_news_model: str = "qwen/qwen3.6-35b-a3b"
    pass2_market_news_max_tokens: int = 3500
    pass2_market_news_max_results: int = 5
    pass2_market_news_timeout_sec: int = 180
    pass2_market_news_query: str = (
        "главные новости российского фондового рынка MOEX сегодня акции рубль нефть санкции"
    )
    news_days_back: int = 14
    tv_news_days_back: int = 45
    news_limit: int = 30
    # Decision thresholds
    min_confidence: int = 5  # 0-10 scale, decisions below this are treated as skip


class Settings(BaseSettings):
    """Main settings container."""
    trading: TradingSettings = Field(default_factory=TradingSettings)
    risk: RiskSettings = Field(default_factory=RiskSettings)
    technical: TechnicalSettings = Field(default_factory=TechnicalSettings)
    universe: UniverseSettings = Field(default_factory=UniverseSettings)
    schedule: ScheduleSettings = Field(default_factory=ScheduleSettings)
    data: DataSettings = Field(default_factory=DataSettings)
    broker: BrokerSettings = Field(default_factory=BrokerSettings)
    boosting: BoostingSettings = Field(default_factory=BoostingSettings)
    news: NewsSettings = Field(default_factory=NewsSettings)
    
    # Logging
    log_level: str = "INFO"
    json_logs: bool = True
    
    @classmethod
    def from_yaml(cls, path: Path) -> "Settings":
        """Load settings from YAML file."""
        if not path.exists():
            return cls()
        
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        
        return cls(
            trading=TradingSettings(**data.get("trading", {})),
            risk=RiskSettings(**data.get("risk", {})),
            technical=TechnicalSettings(**data.get("technical", {})),
            universe=UniverseSettings(**data.get("universe", {})),
            schedule=ScheduleSettings(**data.get("schedule", {})),
            data=DataSettings(**data.get("data", {})),
            broker=BrokerSettings(**data.get("broker", {})),
            boosting=BoostingSettings(**data.get("boosting", {})),
            news=NewsSettings(**data.get("news", {})),
            log_level=data.get("log_level", "INFO"),
            json_logs=data.get("json_logs", True),
        )


_settings: Optional[Settings] = None


def get_settings(config_path: Optional[Path] = None) -> Settings:
    """Get or create settings instance."""
    global _settings
    if _settings is None:
        if config_path is None:
            config_path = Path("config/settings.yaml")
        _settings = Settings.from_yaml(config_path)
    return _settings


def reset_settings() -> None:
    """Reset settings (for testing)."""
    global _settings
    _settings = None

