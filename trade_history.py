"""Full trade history and performance numbers for the paper-trading bot.

The bot's own decisions only say what it *asked* for. What really happened
(bracket take-profits and stop-losses fill on Alpaca's side, between runs)
is in Alpaca's filled orders, so those are the source of truth for trades.

Supabase keeps a permanent copy (Alpaca paper accounts can be reset, and the
GitHub Actions CSV log expires after 90 days):
  - trade_fills       every filled order, one row per Alpaca order id
  - trade_decisions   every decision the bot made, with its reason
  - equity_snapshots  account value once per day, for the equity curve
The tables are created by supabase/migrations/20261218000000_trade_history.sql.

The matching and statistics below are plain Python with no network calls.
Saving to Supabase is best effort: a failure prints a warning and never
stops the bot from trading.
"""

import math
from datetime import date, datetime, timezone

from alpaca.trading.enums import QueryOrderStatus
from alpaca.trading.requests import GetOrdersRequest

FILLS_TABLE = "trade_fills"
DECISIONS_TABLE = "trade_decisions"
EQUITY_TABLE = "equity_snapshots"

ORDERS_PAGE_SIZE = 500   # Alpaca's maximum per request
MAX_ORDER_PAGES = 20     # 10,000 orders; far more than the bot places


def _warn(message):
    print(f"::warning file=trade_history.py::{message}")


def _enum_value(value):
    """'buy' from OrderSide.BUY, and plain strings unchanged."""
    if value is None:
        return None
    return str(getattr(value, "value", value)).lower()


def _to_float(value):
    """A JSON-safe float (numpy numbers included), or None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _iso(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat()
    return str(value)


def _parse_time(value):
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    text = str(value).replace("Z", "+00:00")
    parsed = datetime.fromisoformat(text)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


# --- Alpaca orders -> fill rows -------------------------------------------

def order_to_fill_row(order):
    """One trade_fills row for a filled (or partly filled) order, else None."""
    filled_qty = _to_float(getattr(order, "filled_qty", None))
    price = _to_float(getattr(order, "filled_avg_price", None))
    filled_at = getattr(order, "filled_at", None)
    if not filled_qty or filled_qty <= 0 or not price or filled_at is None:
        return None
    return {
        "order_id": str(order.id),
        "symbol": order.symbol,
        "side": _enum_value(order.side),
        "qty": filled_qty,
        "price": price,
        "filled_at": _iso(filled_at),
        "order_type": _enum_value(getattr(order, "order_type", None) or getattr(order, "type", None)),
        "order_class": _enum_value(getattr(order, "order_class", None)),
        "status": _enum_value(getattr(order, "status", None)),
    }


def _flatten_orders(orders):
    """Orders plus any bracket legs nested inside them, each once."""
    seen = set()
    for order in orders:
        for item in [order, *(getattr(order, "legs", None) or [])]:
            key = str(item.id)
            if key not in seen:
                seen.add(key)
                yield item


def fetch_filled_orders(client, max_pages=MAX_ORDER_PAGES):
    """Every filled order on the account, as trade_fills rows (oldest first).

    The whole history is read each time, not only recent orders: Alpaca
    filters by submission time, and a bracket's take-profit or stop-loss leg
    is submitted with the buy but can fill weeks later.
    """
    rows = {}
    until = None
    for _ in range(max_pages):
        request = GetOrdersRequest(
            status=QueryOrderStatus.CLOSED, limit=ORDERS_PAGE_SIZE,
            direction="desc", nested=False, until=until,
        )
        page = client.get_orders(filter=request)
        for order in _flatten_orders(page):
            row = order_to_fill_row(order)
            if row:
                rows[row["order_id"]] = row
        if len(page) < ORDERS_PAGE_SIZE:
            break
        oldest = min(o.submitted_at for o in page if o.submitted_at is not None)
        if until is not None and oldest >= until:
            break  # no progress; stop instead of looping
        until = oldest
    return sorted(rows.values(), key=lambda r: _parse_time(r["filled_at"]))


# --- Fills -> closed trades ------------------------------------------------

def exit_reason(order_type):
    """How a sell happened, from its Alpaca order type."""
    return {
        "limit": "Take-profit",
        "stop": "Stop-loss",
        "stop_limit": "Stop-loss",
        "trailing_stop": "Stop-loss",
        "market": "Bot sell",
    }.get(order_type or "", order_type or "Unknown")


def match_round_trips(fills):
    """Pair sells with earlier buys of the same stock, first in first out.

    Returns (closed_trades, unmatched_sell_qty). Each sell becomes one closed
    trade. Sell shares with no earlier buy in the history (for example a
    position bought before the history starts) are counted, not guessed.
    """
    open_lots = {}   # symbol -> list of [qty, price, time]
    trades = []
    unmatched = 0.0
    for fill in sorted(fills, key=lambda f: _parse_time(f["filled_at"])):
        symbol, qty, price = fill["symbol"], float(fill["qty"]), float(fill["price"])
        when = _parse_time(fill["filled_at"])
        lots = open_lots.setdefault(symbol, [])
        if fill["side"] == "buy":
            lots.append([qty, price, when])
            continue

        remaining, cost, matched, first_entry = qty, 0.0, 0.0, None
        while remaining > 1e-9 and lots:
            lot = lots[0]
            take = min(lot[0], remaining)
            cost += take * lot[1]
            matched += take
            first_entry = first_entry or lot[2]
            lot[0] -= take
            remaining -= take
            if lot[0] <= 1e-9:
                lots.pop(0)
        unmatched += remaining
        if matched <= 0:
            continue

        entry_price = cost / matched
        pnl = (price - entry_price) * matched
        trades.append({
            "symbol": symbol,
            "entry_time": first_entry,
            "exit_time": when,
            "qty": round(matched, 6),
            "entry_price": round(entry_price, 4),
            "exit_price": round(price, 4),
            "pnl": round(pnl, 2),
            "pnl_pct": round((price / entry_price - 1) * 100, 2),
            "holding_days": round((when - first_entry).total_seconds() / 86400, 1),
            "exit_reason": exit_reason(fill.get("order_type")),
        })
    return trades, round(unmatched, 6)


# --- Statistics ------------------------------------------------------------

def max_drawdown_pct(values):
    """Largest fall from a peak, in percent (0.0 when it only rises)."""
    peak, worst = None, 0.0
    for value in values:
        if value is None or value <= 0:
            continue
        peak = value if peak is None else max(peak, value)
        worst = min(worst, (value / peak - 1) * 100)
    return round(worst, 2)


def performance_summary(trades, equity_values=()):
    """Win rate, P/L and risk numbers for closed trades and the equity curve."""
    pnls = [t["pnl"] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    gross_loss = -sum(p for p in losses if p < 0)
    equity = [v for v in equity_values if v]
    return {
        "trades": len(pnls),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(len(wins) / len(pnls) * 100, 1) if pnls else None,
        "realized_pnl": round(sum(pnls), 2),
        "avg_win": round(sum(wins) / len(wins), 2) if wins else None,
        "avg_loss": round(sum(losses) / len(losses), 2) if losses else None,
        "best_trade": max(pnls) if pnls else None,
        "worst_trade": min(pnls) if pnls else None,
        "profit_factor": round(sum(wins) / gross_loss, 2) if gross_loss > 0 else None,
        "avg_holding_days": round(sum(t["holding_days"] for t in trades) / len(trades), 1) if trades else None,
        "total_return_pct": round((equity[-1] / equity[0] - 1) * 100, 2) if len(equity) >= 2 else None,
        "max_drawdown_pct": max_drawdown_pct(equity) if len(equity) >= 2 else None,
    }


def equity_from_portfolio_history(history):
    """[(date, equity)] from Alpaca's portfolio history, skipping empty days."""
    points = {}
    for stamp, value in zip(history.timestamp or [], history.equity or []):
        value = _to_float(value)
        if value and value > 0:
            points[datetime.fromtimestamp(stamp, tz=timezone.utc).date()] = value
    return sorted(points.items())


def merge_equity(alpaca_points, snapshot_points):
    """One daily curve: Alpaca's numbers, with Supabase snapshots filling gaps
    (such as days from before a paper-account reset)."""
    merged = {d: v for d, v in snapshot_points if v}
    merged.update({d: v for d, v in alpaca_points if v})
    return sorted(merged.items())


# --- Supabase (best effort) -----------------------------------------------

def decision_row(market_report, decision, execution_status, decided_at=None):
    # The old ml_* columns stay in the table for earlier rows; new rows leave them empty.
    return {
        "decided_at": _iso(decided_at or datetime.now(timezone.utc)),
        "symbol": market_report["symbol"],
        "price": _to_float(market_report.get("latest_close")),
        "action": decision["action"],
        "risk_level": decision["risk_level"],
        "execution_status": execution_status,
        "reason": decision["reason"],
    }


def save_decision(supabase, market_report, decision, execution_status):
    if not supabase:
        return False
    try:
        supabase.table(DECISIONS_TABLE).insert(
            decision_row(market_report, decision, execution_status)
        ).execute()
        return True
    except Exception as exc:
        _warn(f"Could not save {market_report.get('symbol')} decision to Supabase ({type(exc).__name__}).")
        return False


def equity_snapshot_row(account, today=None):
    return {
        "snapshot_date": (today or date.today()).isoformat(),
        "equity": _to_float(account.equity),
        "cash": _to_float(account.cash),
        "last_equity": _to_float(account.last_equity),
        "recorded_at": _iso(datetime.now(timezone.utc)),
    }


def sync_trade_history(client, supabase):
    """Copy Alpaca's filled orders and today's account value to Supabase.

    Returns the number of fills saved, or None if nothing could be saved.
    """
    if not supabase:
        _warn("Supabase credentials missing; trade history not saved.")
        return None
    saved = None
    try:
        fills = fetch_filled_orders(client)
        if fills:
            supabase.table(FILLS_TABLE).upsert(fills, on_conflict="order_id").execute()
        saved = len(fills)
        print(f"Trade history: {saved} filled order(s) saved to Supabase.")
    except Exception as exc:
        _warn(f"Could not sync filled orders to Supabase ({type(exc).__name__}: {exc}).")
    try:
        supabase.table(EQUITY_TABLE).upsert(
            equity_snapshot_row(client.get_account()), on_conflict="snapshot_date"
        ).execute()
    except Exception as exc:
        _warn(f"Could not save today's equity snapshot ({type(exc).__name__}).")
    return saved
