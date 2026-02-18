"""
fetcher.py — runs independently; polls Polymarket every 60 seconds and
stores results in the local SQLite database.

Usage:
    python fetcher.py
"""

import hashlib
import logging
import time

import requests
import schedule

from db import get_db, init_db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

GAMMA_API = "https://gamma-api.polymarket.com"
DATA_API  = "https://data-api.polymarket.com"
HEADERS   = {"User-Agent": "polymarket-tracker/1.0"}
TIMEOUT   = 12  # seconds per HTTP request


# ---------------------------------------------------------------------------
# Polymarket helpers
# ---------------------------------------------------------------------------

def _get(url: str, params: dict | None = None) -> dict | list | None:
    try:
        r = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
        if r.ok:
            return r.json()
        log.warning("HTTP %s for %s", r.status_code, url)
    except requests.RequestException as exc:
        log.error("Request error: %s", exc)
    return None


def _profile(address: str) -> dict:
    data = _get(f"{GAMMA_API}/profiles", {"address": address})
    if isinstance(data, list):
        return data[0] if data else {}
    return data or {}


def _activity(address: str, limit: int = 200) -> list:
    data = _get(f"{DATA_API}/activity", {"user": address, "limit": limit})
    if isinstance(data, list):
        return data
    # Some endpoints wrap in {"data": [...]}
    if isinstance(data, dict):
        return data.get("data") or data.get("history") or []
    return []


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

def update_trader(address: str) -> None:
    raw = _profile(address)
    if not raw:
        return
    conn = get_db()
    conn.execute(
        """
        UPDATE traders SET
            username      = COALESCE(?, username),
            name          = COALESCE(?, name),
            profile_image = COALESCE(?, profile_image),
            bio           = COALESCE(?, bio),
            twitter       = COALESCE(?, twitter),
            website       = COALESCE(?, website),
            last_fetched  = CURRENT_TIMESTAMP
        WHERE address = ?
        """,
        (
            raw.get("username") or raw.get("pseudonym"),
            raw.get("name"),
            raw.get("profileImage") or raw.get("profile_image"),
            raw.get("bio"),
            raw.get("twitterHandle") or raw.get("twitter"),
            raw.get("website"),
            address,
        ),
    )
    conn.commit()
    conn.close()
    log.info("Profile refreshed: %s", address[:10] + "…")


def _trade_id(activity: dict, address: str) -> str:
    """Build a stable unique ID for a trade row."""
    candidates = [
        activity.get("id"),
        activity.get("transactionHash"),
        activity.get("tx_hash"),
    ]
    for c in candidates:
        if c:
            return str(c)
    # Fallback: hash the relevant fields
    raw = f"{address}|{activity.get('timestamp')}|{activity.get('size')}|{activity.get('price')}"
    return hashlib.sha1(raw.encode()).hexdigest()


def fetch_and_store_trades(address: str) -> int:
    activities = _activity(address)
    if not activities:
        return 0

    conn = get_db()
    new = 0
    for act in activities:
        tid = _trade_id(act, address)
        market_question = (
            act.get("title")
            or act.get("question")
            or act.get("market_question")
            or act.get("name")
        )
        side = (act.get("side") or act.get("type") or "").upper()
        try:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO trades
                    (id, trader_address, market_id, market_question,
                     outcome, side, size, price, usd_size, timestamp, tx_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tid,
                    address,
                    act.get("market") or act.get("conditionId") or act.get("market_id"),
                    market_question,
                    act.get("outcome") or act.get("outcomeIndex"),
                    side,
                    float(act.get("size")     or 0),
                    float(act.get("price")    or 0),
                    float(act.get("usdcSize") or act.get("usd_size") or 0),
                    act.get("timestamp"),
                    act.get("transactionHash") or act.get("tx_hash"),
                ),
            )
            new += cur.rowcount
        except Exception as exc:
            log.error("Insert error (%s): %s", tid, exc)
    conn.commit()
    conn.close()
    return new


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run_once() -> None:
    conn = get_db()
    traders = [r["address"] for r in conn.execute("SELECT address FROM traders").fetchall()]
    conn.close()

    if not traders:
        log.info("No traders tracked yet — add some via the web UI.")
        return

    for addr in traders:
        log.info("Fetching: %s", addr)
        update_trader(addr)
        added = fetch_and_store_trades(addr)
        if added:
            log.info("  +%d new trade(s)", added)


def main() -> None:
    init_db()
    log.info("Polymarket fetcher started — polling every 60 s")
    run_once()                          # immediate first run
    schedule.every(60).seconds.do(run_once)
    while True:
        schedule.run_pending()
        time.sleep(5)


if __name__ == "__main__":
    main()
