"""SQLite database manager for trade logs and portfolio state."""

import json
import logging
import sqlite3
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Optional

from moex_core import (
    DecisionAction,
    Position,
    PortfolioState,
    Settings,
    Trade,
    TradeDecision,
    TradeStatus,
    UniverseCandidate,
    get_settings,
)

logger = logging.getLogger(__name__)


class DatabaseManager:
    """SQLite database manager for persistence."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.db_path = self.settings.data.data_dir / self.settings.data.sqlite_db
        self._connection: Optional[sqlite3.Connection] = None
        self._ensure_tables()

    def _get_connection(self) -> sqlite3.Connection:
        """Get or create database connection."""
        if self._connection is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._connection = sqlite3.connect(
                str(self.db_path),
                detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES,
            )
            self._connection.row_factory = sqlite3.Row
        return self._connection

    def _ensure_tables(self) -> None:
        """Create tables if they don't exist."""
        conn = self._get_connection()

        conn.executescript("""
            -- Trades table
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                action TEXT NOT NULL,
                shares INTEGER NOT NULL,
                price REAL NOT NULL,
                timestamp TEXT NOT NULL,
                status TEXT NOT NULL,
                commission REAL DEFAULT 0,
                order_id TEXT,
                exit_price REAL,
                exit_time TEXT,
                realized_pnl REAL,
                exit_reason TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            
            -- Portfolio state snapshots
            CREATE TABLE IF NOT EXISTS portfolio_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                cash REAL NOT NULL,
                total_equity REAL NOT NULL,
                peak_equity REAL NOT NULL,
                positions_json TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            
            -- Trading decisions log
            CREATE TABLE IF NOT EXISTS decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                action TEXT NOT NULL,
                confidence REAL NOT NULL,
                reason TEXT,
                technical_signal_json TEXT,
                position_size_rub REAL,
                shares INTEGER,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            
            -- Universe screening results
            CREATE TABLE IF NOT EXISTS universe_screens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                candidates_json TEXT NOT NULL,
                total_candidates INTEGER NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            
            -- Daily summary reports
            CREATE TABLE IF NOT EXISTS daily_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL UNIQUE,
                starting_equity REAL,
                ending_equity REAL,
                pnl REAL,
                trades_count INTEGER,
                win_count INTEGER,
                loss_count INTEGER,
                max_drawdown REAL,
                report_json TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            
            -- Event logs
            CREATE TABLE IF NOT EXISTS event_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                level TEXT NOT NULL,
                component TEXT,
                message TEXT NOT NULL,
                data_json TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            
            -- Create indexes
            CREATE INDEX IF NOT EXISTS idx_trades_ticker ON trades(ticker);
            CREATE INDEX IF NOT EXISTS idx_trades_timestamp ON trades(timestamp);
            CREATE INDEX IF NOT EXISTS idx_trades_status ON trades(status);
            CREATE INDEX IF NOT EXISTS idx_trades_order_id ON trades(order_id);
            CREATE INDEX IF NOT EXISTS idx_decisions_ticker ON decisions(ticker);
            CREATE INDEX IF NOT EXISTS idx_decisions_timestamp ON decisions(timestamp);
            CREATE INDEX IF NOT EXISTS idx_event_logs_timestamp ON event_logs(timestamp);
        """)

        conn.commit()
        logger.info(f"Database initialized at {self.db_path}")

    # Trade operations

    def save_trade(self, trade: Trade) -> int:
        """Save a trade and return its ID."""
        conn = self._get_connection()
        cursor = conn.execute(
            """
            INSERT INTO trades (ticker, action, shares, price, timestamp, status, commission,
                              order_id, exit_price, exit_time, realized_pnl, exit_reason)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trade.ticker,
                trade.action.value,
                trade.shares,
                float(trade.price),
                trade.timestamp.isoformat(),
                trade.status.value,
                float(trade.commission),
                trade.order_id,
                float(trade.exit_price) if trade.exit_price else None,
                trade.exit_time.isoformat() if trade.exit_time else None,
                float(trade.realized_pnl) if trade.realized_pnl else None,
                trade.exit_reason,
            ),
        )
        conn.commit()
        return cursor.lastrowid

    def update_trade(self, trade: Trade) -> None:
        """Update an existing trade."""
        if trade.id is None:
            raise ValueError("Trade must have an ID to update")

        conn = self._get_connection()
        conn.execute(
            """
            UPDATE trades SET
                status = ?, exit_price = ?, exit_time = ?, realized_pnl = ?, exit_reason = ?
            WHERE id = ?
            """,
            (
                trade.status.value,
                float(trade.exit_price) if trade.exit_price else None,
                trade.exit_time.isoformat() if trade.exit_time else None,
                float(trade.realized_pnl) if trade.realized_pnl else None,
                trade.exit_reason,
                trade.id,
            ),
        )
        conn.commit()

    def get_open_trades(self) -> list[Trade]:
        """Get all open trades."""
        conn = self._get_connection()
        cursor = conn.execute(
            "SELECT * FROM trades WHERE status = ?",
            (TradeStatus.OPEN.value,),
        )
        return [self._row_to_trade(row) for row in cursor.fetchall()]

    def get_trades_by_ticker(self, ticker: str) -> list[Trade]:
        """Get all trades for a ticker."""
        conn = self._get_connection()
        cursor = conn.execute(
            "SELECT * FROM trades WHERE ticker = ? ORDER BY timestamp DESC",
            (ticker,),
        )
        return [self._row_to_trade(row) for row in cursor.fetchall()]

    def _row_to_trade(self, row: sqlite3.Row) -> Trade:
        """Convert a database row to a Trade object."""
        return Trade(
            id=row["id"],
            ticker=row["ticker"],
            action=DecisionAction(row["action"]),
            shares=row["shares"],
            price=Decimal(str(row["price"])),
            timestamp=datetime.fromisoformat(row["timestamp"]),
            status=TradeStatus(row["status"]),
            commission=Decimal(str(row["commission"])),
            exit_price=Decimal(str(row["exit_price"])) if row["exit_price"] else None,
            exit_time=datetime.fromisoformat(row["exit_time"]) if row["exit_time"] else None,
            realized_pnl=Decimal(str(row["realized_pnl"])) if row["realized_pnl"] else None,
            exit_reason=row["exit_reason"],
        )

    # Portfolio operations

    def save_portfolio_snapshot(self, state: PortfolioState) -> None:
        """Save a portfolio state snapshot."""
        conn = self._get_connection()
        positions_json = json.dumps([p.model_dump(mode="json") for p in state.positions])

        conn.execute(
            """
            INSERT INTO portfolio_snapshots (timestamp, cash, total_equity, peak_equity, positions_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                state.timestamp.isoformat(),
                float(state.cash),
                float(state.total_equity),
                float(state.peak_equity),
                positions_json,
            ),
        )
        conn.commit()

    def get_latest_portfolio_snapshot(self) -> Optional[PortfolioState]:
        """Get the most recent portfolio snapshot."""
        conn = self._get_connection()
        cursor = conn.execute(
            "SELECT * FROM portfolio_snapshots ORDER BY timestamp DESC LIMIT 1"
        )
        row = cursor.fetchone()

        if row is None:
            return None

        positions_data = json.loads(row["positions_json"]) if row["positions_json"] else []
        positions = [Position(**p) for p in positions_data]

        return PortfolioState(
            timestamp=datetime.fromisoformat(row["timestamp"]),
            cash=Decimal(str(row["cash"])),
            peak_equity=Decimal(str(row["peak_equity"])),
            positions=positions,
        )

    # Decision logging

    def log_decision(self, decision: TradeDecision) -> None:
        """Log a trading decision."""
        conn = self._get_connection()

        tech_signal_json = None
        if decision.technical_signal:
            tech_signal_json = decision.technical_signal.model_dump_json()

        conn.execute(
            """
            INSERT INTO decisions (ticker, timestamp, action, confidence, reason,
                                 technical_signal_json, position_size_rub, shares)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                decision.ticker,
                decision.timestamp.isoformat(),
                decision.action.value,
                decision.confidence,
                decision.reason,
                tech_signal_json,
                float(decision.position_size_rub) if decision.position_size_rub else None,
                decision.shares,
            ),
        )
        conn.commit()

    # Universe screening

    def log_universe_screen(self, candidates: list[UniverseCandidate]) -> None:
        """Log universe screening results."""
        conn = self._get_connection()
        candidates_json = json.dumps([c.model_dump(mode="json") for c in candidates])

        conn.execute(
            """
            INSERT INTO universe_screens (timestamp, candidates_json, total_candidates)
            VALUES (?, ?, ?)
            """,
            (
                datetime.now().isoformat(),
                candidates_json,
                len(candidates),
            ),
        )
        conn.commit()

    # Event logging

    def log_event(
        self,
        level: str,
        message: str,
        component: Optional[str] = None,
        data: Optional[dict] = None,
    ) -> None:
        """Log an event to the database."""
        conn = self._get_connection()
        conn.execute(
            """
            INSERT INTO event_logs (timestamp, level, component, message, data_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                datetime.now().isoformat(),
                level,
                component,
                message,
                json.dumps(data) if data else None,
            ),
        )
        conn.commit()

    # Daily reports

    def save_daily_report(
        self,
        date: str,
        starting_equity: Decimal,
        ending_equity: Decimal,
        trades_count: int,
        win_count: int,
        loss_count: int,
        max_drawdown: float,
        report_data: Optional[dict] = None,
    ) -> None:
        """Save a daily summary report."""
        conn = self._get_connection()
        pnl = ending_equity - starting_equity

        conn.execute(
            """
            INSERT OR REPLACE INTO daily_reports 
            (date, starting_equity, ending_equity, pnl, trades_count, win_count, loss_count, max_drawdown, report_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                date,
                float(starting_equity),
                float(ending_equity),
                float(pnl),
                trades_count,
                win_count,
                loss_count,
                max_drawdown,
                json.dumps(report_data) if report_data else None,
            ),
        )
        conn.commit()

    def close(self) -> None:
        """Close the database connection."""
        if self._connection is not None:
            self._connection.close()
            self._connection = None

