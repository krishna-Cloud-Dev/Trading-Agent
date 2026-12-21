"""Trade history matching, performance numbers and the Supabase sync (no network)."""

import os
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
from alpaca.trading.enums import OrderSide, OrderType
from streamlit.testing.v1 import AppTest

import paper_trader
import trade_history as th

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T0 = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc)


def fill(side, qty, price, days, symbol="AAPL", order_type="market", order_id=None):
    return {
        "order_id": order_id or f"{symbol}-{side}-{days}-{price}", "symbol": symbol, "side": side,
        "qty": qty, "price": price, "filled_at": (T0 + timedelta(days=days)).isoformat(),
        "order_type": order_type,
    }


def order(order_id, side=OrderSide.BUY, filled_qty="10", price="100.5", filled_at=T0,
          order_type=OrderType.MARKET, legs=None, submitted_at=T0):
    return SimpleNamespace(
        id=order_id, symbol="AAPL", side=side, filled_qty=filled_qty, filled_avg_price=price,
        filled_at=filled_at, order_type=order_type, order_class="bracket", status="filled",
        legs=legs, submitted_at=submitted_at,
    )


# --- Orders -> fill rows ---

def test_order_to_fill_row_reads_filled_orders():
    row = th.order_to_fill_row(order("a1"))
    assert row["order_id"] == "a1" and row["side"] == "buy" and row["order_type"] == "market"
    assert row["qty"] == 10.0 and row["price"] == 100.5
    assert row["filled_at"].startswith("2026-12-01T15:00:00")


def test_unfilled_orders_are_skipped():
    assert th.order_to_fill_row(order("x", filled_qty="0", price=None, filled_at=None)) is None


def test_fetch_includes_bracket_legs_once_and_skips_cancelled():
    take_profit = order("tp", side=OrderSide.SELL, price="110", order_type=OrderType.LIMIT,
                        filled_at=T0 + timedelta(days=5))
    stop_loss = order("sl", side=OrderSide.SELL, filled_qty="0", price=None, filled_at=None,
                      order_type=OrderType.STOP)
    parent = order("buy", legs=[take_profit, stop_loss])

    class Client:
        def get_orders(self, filter):
            return [parent, take_profit]  # the leg also appears on its own

    rows = th.fetch_filled_orders(Client())
    assert [r["order_id"] for r in rows] == ["buy", "tp"]


def test_fetch_pages_back_through_history():
    pages = [
        [order(f"new{i}", submitted_at=T0 - timedelta(minutes=i)) for i in range(th.ORDERS_PAGE_SIZE)],
        [order("old", submitted_at=T0 - timedelta(days=30), filled_at=T0 - timedelta(days=30))],
    ]
    requests = []

    class Client:
        def get_orders(self, filter):
            requests.append(filter)
            return pages[len(requests) - 1]

    rows = th.fetch_filled_orders(Client())
    assert len(rows) == th.ORDERS_PAGE_SIZE + 1 and rows[0]["order_id"] == "old"
    assert requests[1].until == T0 - timedelta(minutes=th.ORDERS_PAGE_SIZE - 1)


# --- Matching ---

def test_round_trip_pnl_and_exit_reason():
    trades, unmatched = th.match_round_trips([
        fill("buy", 10, 100, 0), fill("sell", 10, 110, 4, order_type="limit"),
    ])
    assert unmatched == 0
    [t] = trades
    assert t["pnl"] == 100.0 and t["pnl_pct"] == 10.0 and t["holding_days"] == 4.0
    assert t["exit_reason"] == "Take-profit"


def test_fifo_matching_across_lots_and_stocks():
    trades, _ = th.match_round_trips([
        fill("buy", 5, 100, 0), fill("buy", 5, 120, 1), fill("buy", 2, 50, 1, symbol="MSFT"),
        fill("sell", 8, 90, 3, order_type="stop"),       # 5 @ 100 + 3 @ 120
        fill("sell", 2, 55, 3, symbol="MSFT"),
    ])
    aapl, msft = trades
    assert aapl["qty"] == 8 and aapl["entry_price"] == 107.5
    assert aapl["pnl"] == round((90 - 107.5) * 8, 2) and aapl["exit_reason"] == "Stop-loss"
    assert msft["pnl"] == 10.0 and msft["exit_reason"] == "Bot sell"


def test_sell_without_earlier_buy_is_counted_not_guessed():
    trades, unmatched = th.match_round_trips([fill("buy", 3, 100, 1), fill("sell", 5, 110, 2)])
    assert unmatched == 2 and trades[0]["qty"] == 3 and trades[0]["pnl"] == 30.0


def test_fills_are_sorted_before_matching():
    trades, unmatched = th.match_round_trips([fill("sell", 1, 110, 2), fill("buy", 1, 100, 0)])
    assert unmatched == 0 and trades[0]["pnl"] == 10.0


def test_open_positions_are_not_trades():
    trades, unmatched = th.match_round_trips([fill("buy", 1, 100, 0)])
    assert trades == [] and unmatched == 0


# --- Statistics ---

def test_performance_summary():
    trades = [
        {"pnl": 100.0, "holding_days": 2.0}, {"pnl": -50.0, "holding_days": 4.0},
        {"pnl": 30.0, "holding_days": 6.0}, {"pnl": 0.0, "holding_days": 1.0},
    ]
    s = th.performance_summary(trades, [100_000, 110_000, 99_000, 105_000])
    assert s["trades"] == 4 and s["wins"] == 2 and s["losses"] == 2 and s["win_rate_pct"] == 50.0
    assert s["realized_pnl"] == 80.0 and s["avg_win"] == 65.0 and s["avg_loss"] == -25.0
    assert s["profit_factor"] == 2.6 and s["best_trade"] == 100.0 and s["worst_trade"] == -50.0
    assert s["avg_holding_days"] == 3.2
    assert s["total_return_pct"] == 5.0 and s["max_drawdown_pct"] == -10.0


def test_performance_summary_with_no_trades():
    s = th.performance_summary([], [])
    assert s["trades"] == 0 and s["win_rate_pct"] is None and s["realized_pnl"] == 0
    assert s["profit_factor"] is None and s["max_drawdown_pct"] is None


def test_max_drawdown_only_rising_is_zero():
    assert th.max_drawdown_pct([1, 2, 3]) == 0.0


def test_equity_curve_from_alpaca_skips_empty_days_and_merges_snapshots():
    stamp = int(datetime(2026, 12, 1, tzinfo=timezone.utc).timestamp())
    history = SimpleNamespace(timestamp=[stamp, stamp + 86400, stamp + 2 * 86400],
                              equity=[0.0, 100_500.0, None])
    alpaca = th.equity_from_portfolio_history(history)
    assert alpaca == [(date(2026, 12, 2), 100_500.0)]
    merged = th.merge_equity(alpaca, [(date(2026, 11, 30), 99_000.0), (date(2026, 12, 2), 1.0)])
    assert merged == [(date(2026, 11, 30), 99_000.0), (date(2026, 12, 2), 100_500.0)]


# --- Supabase ---

class FakeTable:
    def __init__(self, db, name):
        self.db, self.name = db, name

    def insert(self, rows):
        self.db.calls.append(("insert", self.name, rows, None))
        return self

    def upsert(self, rows, on_conflict=None):
        self.db.calls.append(("upsert", self.name, rows, on_conflict))
        return self

    def execute(self):
        if self.db.fail:
            raise ConnectionError("supabase down")
        return SimpleNamespace(data=[])


class FakeSupabase:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def table(self, name):
        return FakeTable(self, name)


class FakeAlpaca:
    def get_orders(self, filter):
        return [order("b1")]

    def get_account(self):
        return SimpleNamespace(equity="101000", cash="90000", last_equity="100000")


def test_decision_row_is_json_safe():
    report = {"symbol": "AAPL", "latest_close": np.float64(100.5)}
    row = th.decision_row(report, {"action": "HOLD", "risk_level": "LOW", "reason": "r"}, "NO ORDER")
    assert type(row["price"]) is float and row["price"] == 100.5
    assert not any(key.startswith("ml_") for key in row)  # the ML model was removed
    nan_row = th.decision_row({"symbol": "AAPL", "latest_close": np.float64("nan")},
                              {"action": "HOLD", "risk_level": "LOW", "reason": "r"}, "NO ORDER")
    assert nan_row["price"] is None


def test_sync_saves_fills_and_equity_snapshot():
    db = FakeSupabase()
    assert th.sync_trade_history(FakeAlpaca(), db) == 1
    (kind1, table1, rows, key1), (kind2, table2, snapshot, key2) = db.calls
    assert (kind1, table1, key1) == ("upsert", "trade_fills", "order_id") and rows[0]["order_id"] == "b1"
    assert (table2, key2) == ("equity_snapshots", "snapshot_date") and snapshot["equity"] == 101000.0


def test_sync_failure_only_warns(capsys):
    assert th.sync_trade_history(FakeAlpaca(), FakeSupabase(fail=True)) is None
    assert th.sync_trade_history(FakeAlpaca(), None) is None
    assert "::warning" in capsys.readouterr().out


def test_bot_saves_each_decision_to_supabase(monkeypatch, tmp_path):
    db = FakeSupabase()
    monkeypatch.setattr(paper_trader, "supabase", db)
    monkeypatch.chdir(tmp_path)
    report = {"symbol": "AAPL", "latest_close": 100.0, "fast_average": 99.0, "slow_average": 95.0}
    paper_trader.log_trade_decision(report, {"action": "HOLD", "risk_level": "LOW", "reason": "r"}, "x")
    paper_trader.save_decision(db, report, {"action": "HOLD", "risk_level": "LOW", "reason": "r"}, "x")
    assert db.calls[0][:2] == ("insert", "trade_decisions")


def test_bot_decision_save_failure_does_not_stop_trading():
    db = FakeSupabase(fail=True)
    assert th.save_decision(db, {"symbol": "AAPL"}, {"action": "HOLD", "risk_level": "LOW", "reason": "r"}, "x") is False


# --- Page ---

def test_performance_page_stops_cleanly_without_alpaca_keys(monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY", "")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "")
    at = AppTest.from_file(os.path.join(ROOT, "pages", "2_performance.py")).run(timeout=30)
    assert not at.exception
    assert any("ALPACA_API_KEY" in e.value for e in at.error)
