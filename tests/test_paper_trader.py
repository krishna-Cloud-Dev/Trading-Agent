"""Run run_agent_for_stock against fake Alpaca/Gemini clients (no network)."""

import json
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest

import paper_trader
from alpaca.trading.enums import OrderSide, OrderStatus, OrderType, QueryOrderStatus


class FakeTradingClient:
    def __init__(self, cash=100_000.0, equity=100_000.0, positions=None, open_orders=None):
        self.account = SimpleNamespace(cash=str(cash), equity=str(equity), last_equity=str(equity))
        self.positions = positions or []
        self.open_orders = open_orders or []
        self.submitted = []
        self.closed = []
        self.cancelled = []
        self.closed_orders = []   # what a status=CLOSED order query returns
        self.fills_at_once = True
        self._orders = {}

    def get_account(self):
        return self.account

    def get_all_positions(self):
        return self.positions

    stuck_orders = False      # cancels never take effect
    close_error = None        # exception raised by close_position

    def get_orders(self, filter=None):
        if filter is not None and filter.status == QueryOrderStatus.CLOSED:
            return self.closed_orders
        if self.stuck_orders:
            return self.open_orders
        return [o for o in self.open_orders if o.id not in self.cancelled]

    submit_error = None       # exception raised by submit_order for trailing stops

    def submit_order(self, order_data):
        if self.submit_error and order_data.type == OrderType.TRAILING_STOP:
            raise self.submit_error
        self.submitted.append(order_data)
        order = SimpleNamespace(
            id=f"new{len(self.submitted)}",
            status=OrderStatus.FILLED if self.fills_at_once else OrderStatus.NEW,
            filled_qty=str(order_data.qty) if self.fills_at_once else "0",
        )
        self._orders[order.id] = order
        return order

    def get_order_by_id(self, order_id):
        return self._orders[order_id]

    def close_position(self, symbol):
        if self.close_error:
            raise self.close_error
        self.closed.append(symbol)

    def cancel_order_by_id(self, order_id):
        self.cancelled.append(order_id)


def gemini_says(action, risk="LOW"):
    text = json.dumps({"action": action, "risk_level": risk, "reason": "test"})
    return lambda *args, **kwargs: SimpleNamespace(text=text)


@pytest.fixture
def setup(monkeypatch, tmp_path):
    def _setup(trend, gemini_action, risk="LOW", client=None, beats_baseline=True,
               probability=50.0, rsi=50.0, last_trend_down_date=date(2026, 11, 2)):
        client = client or FakeTradingClient()
        report = {
            "symbol": "AAPL", "latest_close": 100.0, "fast_average": 99.0 if trend == "up" else 90.0,
            "slow_average": 95.0, "relative_strength_index": rsi, "ml_up_probability": probability,
            "ml_walk_forward_accuracy": 60.0, "ml_baseline_accuracy": 55.0,
            "ml_folds_won": 6, "ml_folds_tested": 10, "ml_beats_baseline": beats_baseline,
            "last_trend_down_date": last_trend_down_date,
        }
        monkeypatch.setattr(paper_trader, "trading_client", client)
        monkeypatch.setattr(paper_trader, "analyze_stock", lambda symbol: report)
        monkeypatch.setattr(paper_trader, "get_recent_headlines", lambda symbol: ["headline"])
        monkeypatch.setattr(paper_trader, "generate_with_retry", gemini_says(gemini_action, risk))
        monkeypatch.setattr(paper_trader, "send_telegram_alert", lambda message: True)
        monkeypatch.setattr(paper_trader.time, "sleep", lambda s: None)
        monkeypatch.chdir(tmp_path)  # trade_log.csv goes to a temp folder
        return client
    return _setup


def test_gemini_buy_in_a_downtrend_places_no_order(setup):
    client = setup("down", gemini_action="BUY")
    paper_trader.run_agent_for_stock("AAPL", {})
    assert client.submitted == []


def test_valid_buy_submits_market_buy_then_trailing_stop(setup):
    # RSI 80, ML 10% and an untrusted model no longer block a buy in an uptrend.
    client = setup("up", gemini_action="BUY", rsi=80.0, probability=10.0, beats_baseline=False)
    paper_trader.run_agent_for_stock("AAPL", {"AAPL": (10.0, 5.0)})
    buy, stop = client.submitted
    assert buy.side == OrderSide.BUY and buy.qty == 200  # 20% of 100k at $100
    assert buy.type == OrderType.MARKET and buy.take_profit is None and buy.stop_loss is None
    assert stop.side == OrderSide.SELL and stop.type == OrderType.TRAILING_STOP
    assert stop.qty == 200 and stop.trail_percent == 15.0
    assert "trailing stop 15% on 200 shares" in open("trade_log.csv").read()


def test_slow_fill_leaves_trailing_stop_for_the_end_of_run(setup):
    client = FakeTradingClient()
    client.fills_at_once = False
    setup("up", gemini_action="BUY", client=client)
    paper_trader.run_agent_for_stock("AAPL", {})
    assert len(client.submitted) == 1
    assert "not filled yet" in open("trade_log.csv").read()


def trailing_stop_fill(filled_at):
    return SimpleNamespace(id="ts0", side=OrderSide.SELL, type=OrderType.TRAILING_STOP, qty="200",
                           filled_qty="200", filled_at=filled_at)


def test_no_rebuy_after_trailing_stop_until_trend_resets(setup):
    client = FakeTradingClient()
    client.closed_orders = [trailing_stop_fill(datetime(2026, 12, 10, 15, 0, tzinfo=timezone.utc))]
    setup("up", gemini_action="BUY", client=client, last_trend_down_date=date(2026, 12, 1))
    paper_trader.run_agent_for_stock("AAPL", {})
    assert client.submitted == []
    assert "waiting for the 20-day average" in open("trade_log.csv").read()

    # The trend dipped after the stop: a fresh cross may buy again.
    setup("up", gemini_action="BUY", client=client, last_trend_down_date=date(2026, 12, 15))
    paper_trader.run_agent_for_stock("AAPL", {})
    assert client.submitted[0].side == OrderSide.BUY


def test_a_later_normal_sell_ends_the_wait(setup):
    client = FakeTradingClient()
    market_sell = SimpleNamespace(id="m1", side=OrderSide.SELL, type=OrderType.MARKET, qty="200",
                                  filled_qty="200", filled_at=datetime(2026, 12, 12, 15, tzinfo=timezone.utc))
    client.closed_orders = [trailing_stop_fill(datetime(2026, 12, 10, 15, tzinfo=timezone.utc)), market_sell]
    setup("up", gemini_action="BUY", client=client, last_trend_down_date=None)
    paper_trader.run_agent_for_stock("AAPL", {})
    assert client.submitted[0].side == OrderSide.BUY


def test_high_risk_buy_blocked(setup):
    client = setup("up", gemini_action="BUY", risk="HIGH")
    paper_trader.run_agent_for_stock("AAPL", {})
    assert client.submitted == []


def test_pending_buy_skips_symbol(setup):
    pending = SimpleNamespace(id="o1", side=OrderSide.BUY, qty="1", limit_price=None)
    client = setup("up", gemini_action="BUY",
                   client=FakeTradingClient(open_orders=[pending]))
    paper_trader.run_agent_for_stock("AAPL", {})
    assert client.submitted == []


def test_trade_log_records_final_action(setup, tmp_path):
    setup("down", gemini_action="BUY")
    paper_trader.run_agent_for_stock("AAPL", {})
    log = (tmp_path / "trade_log.csv").read_text()
    assert ",SELL," in log and "Gemini said BUY" in log


# --- market clock ------------------------------------------------------------

class ClockClient:
    def __init__(self, is_open=None, error=None):
        self.is_open, self.error = is_open, error

    def get_clock(self):
        if self.error:
            raise self.error
        return SimpleNamespace(is_open=self.is_open, next_open="2026-12-17T09:30:00-05:00")


def test_market_open():
    assert paper_trader.check_market_open(ClockClient(is_open=True))[0] is True


def test_market_closed_skips():
    is_open, message = paper_trader.check_market_open(ClockClient(is_open=False))
    assert is_open is False and "closed" in message


def test_clock_error_fails_safe():
    is_open, message = paper_trader.check_market_open(ClockClient(error=ConnectionError("down")))
    assert is_open is False and "ConnectionError" in message


# --- safe SELL -----------------------------------------------------------------

def exit_orders():
    """Old bracket legs: a take-profit limit and a stop-loss stop."""
    return [
        SimpleNamespace(id="tp1", side=OrderSide.SELL, type=OrderType.LIMIT, qty="10", limit_price="110"),
        SimpleNamespace(id="sl1", side=OrderSide.SELL, type=OrderType.STOP, qty="10", limit_price=None),
    ]


def holding(client):
    client.positions = [SimpleNamespace(symbol="AAPL", qty="10", market_value="1000")]
    return client


def test_sell_cancels_then_closes(monkeypatch):
    client = holding(FakeTradingClient(open_orders=exit_orders()))
    monkeypatch.setattr(paper_trader, "trading_client", client)
    sold, status = paper_trader.sell_position("AAPL", client.open_orders, 10.0, sleep=lambda s: None)
    assert sold and client.cancelled == ["tp1", "sl1"] and client.closed == ["AAPL"]


def test_sell_does_not_close_while_orders_still_open(monkeypatch):
    client = holding(FakeTradingClient(open_orders=exit_orders()))
    client.stuck_orders = True
    monkeypatch.setattr(paper_trader, "trading_client", client)
    sold, status = paper_trader.sell_position("AAPL", client.open_orders, 10.0, sleep=lambda s: None)
    assert not sold and client.closed == [] and "still open" in status


def test_sell_close_failure_reports_unprotected(monkeypatch):
    client = holding(FakeTradingClient(open_orders=exit_orders()))
    client.close_error = RuntimeError("insufficient qty")
    monkeypatch.setattr(paper_trader, "trading_client", client)
    sold, status = paper_trader.sell_position("AAPL", client.open_orders, 10.0, sleep=lambda s: None)
    assert not sold and "UNPROTECTED" in status


def test_cancel_error_is_tolerated_when_order_gone(monkeypatch):
    client = holding(FakeTradingClient(open_orders=exit_orders()))
    real_cancel = client.cancel_order_by_id

    def flaky_cancel(order_id):
        real_cancel(order_id)
        if order_id == "tp1":
            raise RuntimeError("order already filled")

    client.cancel_order_by_id = flaky_cancel
    monkeypatch.setattr(paper_trader, "trading_client", client)
    sold, _ = paper_trader.sell_position("AAPL", client.open_orders, 10.0, sleep=lambda s: None)
    assert sold and client.closed == ["AAPL"]


def test_failed_sell_sends_action_needed_alert(setup, monkeypatch):
    client = holding(FakeTradingClient(open_orders=exit_orders()))
    client.stuck_orders = True
    setup("down", gemini_action="SELL", client=client)
    alerts = []
    monkeypatch.setattr(paper_trader, "send_telegram_alert", alerts.append)
    monkeypatch.setattr(paper_trader.time, "sleep", lambda s: None)
    paper_trader.run_agent_for_stock("AAPL", {})
    assert client.closed == [] and any("ACTION NEEDED" in a for a in alerts)


def test_daily_loss_limit_blocks_buy_but_not_sell(setup):
    client = FakeTradingClient(equity=96_000)
    client.account.last_equity = "100000"  # down 4% today
    setup("up", gemini_action="BUY", client=client)
    paper_trader.run_agent_for_stock("AAPL", {})
    assert client.submitted == []

    client = holding(FakeTradingClient(equity=96_000))
    client.account.last_equity = "100000"
    setup("down", gemini_action="SELL", client=client)
    paper_trader.run_agent_for_stock("AAPL", {})
    assert client.closed == ["AAPL"]


# --- free-tier fallback: all Gemini models busy -> rules-only ----------------

from google.genai import errors as genai_errors  # noqa: E402


def gemini_fails(code):
    def _raise(*args, **kwargs):
        raise genai_errors.APIError(code, {"error": {"code": code, "message": "busy"}})
    return _raise


def test_gemini_busy_still_sells_by_rules(setup, monkeypatch):
    client = holding(FakeTradingClient(open_orders=exit_orders()))
    setup("down", gemini_action="HOLD", client=client)
    monkeypatch.setattr(paper_trader, "generate_with_retry", gemini_fails(429))
    monkeypatch.setattr(paper_trader.time, "sleep", lambda s: None)
    assert paper_trader.run_agent_for_stock("AAPL", {}) == "rules_only"
    assert client.closed == ["AAPL"]


def test_gemini_busy_never_buys(setup, monkeypatch, tmp_path):
    client = setup("up", gemini_action="BUY")
    monkeypatch.setattr(paper_trader, "generate_with_retry", gemini_fails(503))
    assert paper_trader.run_agent_for_stock("AAPL", {}) == "rules_only"
    assert client.submitted == []
    assert "Gemini unavailable" in (tmp_path / "trade_log.csv").read_text()


def test_gemini_auth_error_is_not_hidden(setup, monkeypatch):
    client = setup("down", gemini_action="HOLD")
    monkeypatch.setattr(paper_trader, "generate_with_retry", gemini_fails(400))
    with pytest.raises(genai_errors.APIError):
        paper_trader.run_agent_for_stock("AAPL", {})
    assert client.closed == [] and client.submitted == []


def test_gemini_ok_returns_ok(setup):
    setup("up", gemini_action="HOLD")
    assert paper_trader.run_agent_for_stock("AAPL", {}) == "ok"


def test_backup_list_has_several_free_models():
    from trading_agent import GEMINI_MODELS
    assert len(GEMINI_MODELS) >= 3 and len(set(GEMINI_MODELS)) == len(GEMINI_MODELS)


def test_retry_moves_to_next_free_model(monkeypatch):
    import trading_agent
    monkeypatch.setattr(trading_agent.time, "sleep", lambda s: None)
    calls = []

    class Models:
        def generate_content(self, model, contents, config=None):
            calls.append(model)
            if model == "busy-model":
                raise genai_errors.APIError(429, {"error": {"code": 429, "message": "busy"}})
            return SimpleNamespace(text="ok")

    client = SimpleNamespace(models=Models())
    result = trading_agent.generate_with_retry(client, "p", models=["busy-model", "free-model"])
    assert result.text == "ok"
    assert calls == ["busy-model"] * 3 + ["free-model"]


# --- trailing stop protection ---------------------------------------------------

def trailing(qty="10", order_id="ts1"):
    return SimpleNamespace(id=order_id, side=OrderSide.SELL, type=OrderType.TRAILING_STOP, qty=qty, limit_price=None)


def test_old_brackets_are_replaced_by_a_trailing_stop(monkeypatch):
    client = holding(FakeTradingClient(open_orders=exit_orders()))
    monkeypatch.setattr(paper_trader, "trading_client", client)
    changed, problems = paper_trader.protect_open_positions(sleep=lambda s: None)
    assert client.cancelled == ["tp1", "sl1"] and problems == []
    (stop,) = client.submitted
    assert stop.type == OrderType.TRAILING_STOP and stop.qty == 10 and stop.trail_percent == 15.0
    assert "replaced old exit orders" in changed[0]


def test_existing_trailing_stop_is_left_alone(monkeypatch):
    client = holding(FakeTradingClient(open_orders=[trailing()]))
    monkeypatch.setattr(paper_trader, "trading_client", client)
    assert paper_trader.protect_open_positions(sleep=lambda s: None) == ([], [])
    assert client.cancelled == [] and client.submitted == []


def test_trailing_stop_for_wrong_share_count_is_replaced(monkeypatch):
    client = holding(FakeTradingClient(open_orders=[trailing(qty="6")]))
    monkeypatch.setattr(paper_trader, "trading_client", client)
    changed, _ = paper_trader.protect_open_positions(sleep=lambda s: None)
    assert client.cancelled == ["ts1"] and client.submitted[0].qty == 10 and changed


def test_unprotected_position_gets_a_trailing_stop_and_pending_close_is_untouched(monkeypatch):
    client = holding(FakeTradingClient())
    monkeypatch.setattr(paper_trader, "trading_client", client)
    changed, _ = paper_trader.protect_open_positions(sleep=lambda s: None)
    assert client.submitted[0].qty == 10 and changed

    closing = SimpleNamespace(id="m1", side=OrderSide.SELL, type=OrderType.MARKET, qty="10", limit_price=None)
    client = holding(FakeTradingClient(open_orders=[closing]))
    monkeypatch.setattr(paper_trader, "trading_client", client)
    assert paper_trader.protect_open_positions(sleep=lambda s: None) == ([], [])
    assert client.cancelled == [] and client.submitted == []


def test_protection_failures_are_reported(monkeypatch):
    client = holding(FakeTradingClient(open_orders=exit_orders()))
    client.stuck_orders = True
    monkeypatch.setattr(paper_trader, "trading_client", client)
    _, problems = paper_trader.protect_open_positions(sleep=lambda s: None)
    assert client.submitted == [] and "still open" in problems[0]

    client = holding(FakeTradingClient(open_orders=exit_orders()))
    client.submit_error = RuntimeError("rejected")
    monkeypatch.setattr(paper_trader, "trading_client", client)
    _, problems = paper_trader.protect_open_positions(sleep=lambda s: None)
    assert "UNPROTECTED" in problems[0]


def test_sell_cancels_the_trailing_stop_first(monkeypatch):
    client = holding(FakeTradingClient(open_orders=[trailing()]))
    monkeypatch.setattr(paper_trader, "trading_client", client)
    sold, _ = paper_trader.sell_position("AAPL", client.open_orders, 10.0, sleep=lambda s: None)
    assert sold and client.cancelled == ["ts1"] and client.closed == ["AAPL"]
