import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "polymarket.db")


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS traders (
            address     TEXT PRIMARY KEY,
            username    TEXT,
            name        TEXT,
            profile_image TEXT,
            bio         TEXT,
            twitter     TEXT,
            website     TEXT,
            added_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_fetched TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS trades (
            id              TEXT PRIMARY KEY,
            trader_address  TEXT NOT NULL,
            market_id       TEXT,
            market_question TEXT,
            outcome         TEXT,
            side            TEXT,
            size            REAL,
            price           REAL,
            usd_size        REAL,
            timestamp       INTEGER,
            tx_hash         TEXT,
            FOREIGN KEY (trader_address) REFERENCES traders(address)
        );

        CREATE INDEX IF NOT EXISTS idx_trades_trader    ON trades(trader_address);
        CREATE INDEX IF NOT EXISTS idx_trades_timestamp ON trades(timestamp DESC);
    """)
    conn.commit()
    conn.close()
