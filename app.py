import requests
from flask import Flask, jsonify, render_template, request
from db import get_db, init_db

app = Flask(__name__)

GAMMA_API = "https://gamma-api.polymarket.com"
HEADERS = {"User-Agent": "polymarket-tracker/1.0"}


def _fetch_polymarket_profile(address: str) -> dict:
    try:
        r = requests.get(
            f"{GAMMA_API}/profiles",
            params={"address": address},
            headers=HEADERS,
            timeout=10,
        )
        if r.ok:
            data = r.json()
            if isinstance(data, list):
                return data[0] if data else {}
            return data or {}
    except Exception:
        pass
    return {}


def _profile_row(raw: dict) -> tuple:
    """Extract consistent fields from a raw Polymarket profile dict."""
    return (
        raw.get("username") or raw.get("pseudonym"),
        raw.get("name"),
        raw.get("profileImage") or raw.get("profile_image"),
        raw.get("bio"),
        raw.get("twitterHandle") or raw.get("twitter"),
        raw.get("website"),
    )


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


# ---------------------------------------------------------------------------
# Traders API
# ---------------------------------------------------------------------------

@app.route("/api/traders", methods=["GET"])
def list_traders():
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM traders ORDER BY added_at DESC"
    ).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


@app.route("/api/traders", methods=["POST"])
def add_trader():
    body = request.get_json(force=True) or {}
    address = (body.get("address") or "").strip().lower()
    if not address:
        return jsonify({"error": "address required"}), 400

    raw = _fetch_polymarket_profile(address)
    username, name, profile_image, bio, twitter, website = _profile_row(raw)

    conn = get_db()
    try:
        conn.execute(
            """
            INSERT OR IGNORE INTO traders
                (address, username, name, profile_image, bio, twitter, website)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (address, username, name, profile_image, bio, twitter, website),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM traders WHERE address = ?", (address,)
        ).fetchone()
        return jsonify(dict(row)), 201
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
    finally:
        conn.close()


@app.route("/api/traders/<address>", methods=["DELETE"])
def remove_trader(address):
    address = address.lower()
    conn = get_db()
    conn.execute("DELETE FROM trades  WHERE trader_address = ?", (address,))
    conn.execute("DELETE FROM traders WHERE address = ?", (address,))
    conn.commit()
    conn.close()
    return jsonify({"ok": True})


@app.route("/api/traders/<address>/refresh", methods=["POST"])
def refresh_trader(address):
    """Manually trigger a profile + trade refresh for one trader."""
    address = address.lower()
    from fetcher import update_trader, fetch_and_store_trades
    update_trader(address)
    fetch_and_store_trades(address)
    conn = get_db()
    row = conn.execute("SELECT * FROM traders WHERE address = ?", (address,)).fetchone()
    conn.close()
    if row is None:
        return jsonify({"error": "trader not found"}), 404
    return jsonify(dict(row))


# ---------------------------------------------------------------------------
# Trades API
# ---------------------------------------------------------------------------

@app.route("/api/trades", methods=["GET"])
def list_trades():
    address = request.args.get("address", "").strip().lower() or None
    limit  = min(int(request.args.get("limit",  100)), 500)
    offset = int(request.args.get("offset", 0))

    conn = get_db()
    if address:
        rows = conn.execute(
            """
            SELECT t.*, tr.username, tr.name, tr.profile_image
            FROM   trades t
            JOIN   traders tr ON tr.address = t.trader_address
            WHERE  t.trader_address = ?
            ORDER  BY t.timestamp DESC
            LIMIT  ? OFFSET ?
            """,
            (address, limit, offset),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT t.*, tr.username, tr.name, tr.profile_image
            FROM   trades t
            JOIN   traders tr ON tr.address = t.trader_address
            ORDER  BY t.timestamp DESC
            LIMIT  ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


@app.route("/api/stats", methods=["GET"])
def stats():
    conn = get_db()
    total_traders = conn.execute("SELECT COUNT(*) FROM traders").fetchone()[0]
    total_trades  = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
    conn.close()
    return jsonify({"traders": total_traders, "trades": total_trades})


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    init_db()
    app.run(debug=True, port=5000, use_reloader=False)
