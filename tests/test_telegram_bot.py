"""Telegram commands, against fake Telegram, Supabase and Alpaca (no network)."""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

import paper_trader
from alpaca.trading.enums import OrderSide
import telegram_bot as tb

OWNER = "12345"


# --- fakes ---------------------------------------------------------------------

class FakeResponse:
    def __init__(self, data, status=200):
        self.data, self.status_code, self.ok, self.text = data, status, status < 400, ""

    def json(self):
        return self.data


class FakeTelegram:
    """Records every API call; getUpdates returns the waiting updates."""

    def __init__(self, updates=None, fail=None):
        self.updates = updates or []
        self.fail = fail or set()
        self.calls = []

    def post(self, address, json=None, timeout=None):
        method = address.rsplit("/", 1)[1]
        self.calls.append((method, json))
        if method in self.fail:
            return FakeResponse({"ok": False, "description": "Conflict: webhook is active"}, 409)
        if method == "getUpdates":
            offset = (json or {}).get("offset")
            if offset is not None:
                self.updates = [u for u in self.updates if u["update_id"] >= offset]
                return FakeResponse({"ok": True, "result": []})
            return FakeResponse({"ok": True, "result": list(self.updates)})
        return FakeResponse({"ok": True, "result": True})

    def sent(self):
        return [payload["text"] for method, payload in self.calls if method == "sendMessage"]


def update(update_id, text, chat_id=OWNER):
    return {"update_id": update_id, "message": {"chat": {"id": int(chat_id)}, "text": text}}


class FakeQuery:
    def __init__(self, table, action=None, row=None):
        self.table, self.action, self.row, self.key = table, action, row, None

    def select(self, columns):
        return FakeQuery(self.table, "select")

    def eq(self, column, value):
        self.key = value
        return self

    def upsert(self, row, on_conflict=None):
        return FakeQuery(self.table, "upsert", row)

    def execute(self):
        if self.table.error:
            raise self.table.error
        if self.action == "upsert":
            self.table.rows[self.row["key"]] = dict(self.row)
            return SimpleNamespace(data=[self.row])
        row = self.table.rows.get(self.key)
        return SimpleNamespace(data=[row] if row else [])


class FakeSupabase:
    def __init__(self, rows=None, error=None):
        self.rows = rows or {}
        self.error = error

    def table(self, name):
        assert name == "bot_control"
        return FakeQuery(self)


def missing_table_error():
    return Exception("{'code': 'PGRST205', 'message': \"Could not find the table 'public.bot_control'\"}")


class FakeAlpaca:
    def __init__(self, positions=None, clock_error=False):
        self.positions = positions or []
        self.clock_error = clock_error

    def get_account(self):
        return SimpleNamespace(equity="101000", last_equity="100000", cash="80000")

    def get_all_positions(self):
        return self.positions

    def get_clock(self):
        if self.clock_error:
            raise ConnectionError("down")
        return SimpleNamespace(is_open=False, next_open=datetime(2026, 12, 21, 14, 30, tzinfo=timezone.utc),
                               next_close=datetime(2026, 12, 21, 21, 0, tzinfo=timezone.utc))


def position(symbol="AAPL", pl="50", plpc="0.05"):
    return SimpleNamespace(symbol=symbol, qty="10", avg_entry_price="100", current_price="105",
                           market_value="1050", unrealized_pl=pl, unrealized_plpc=plpc)


def context(supabase=None, alpaca=None, settings=None):
    supabase = supabase if supabase is not None else FakeSupabase()
    return tb.CommandContext(tb.ControlStore(supabase), alpaca or FakeAlpaca(),
                             load_settings=lambda: settings or {}, default_settings=(10.0, 5.0))


def run(updates, ctx=None, **telegram_kwargs):
    telegram = FakeTelegram(updates, **telegram_kwargs)
    handled = tb.process_commands("TOKEN", OWNER, ctx or context(), http=telegram)
    return telegram, handled


# --- parsing and who may send commands ----------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("/status", ("status", [])),
    ("/Pause@MyTradingBot BUYS", ("pause", ["buys"])),
    ("  /resume  ", ("resume", [])),
    ("hello", None),
    ("", None),
    (None, None),
    ("/", None),
])
def test_parse_command(text, expected):
    assert tb.parse_command(text) == expected


def test_commands_from_other_chats_are_ignored():
    telegram, handled = run([update(1, "/pause", chat_id="999"), update(2, "/help")])
    assert handled == 1
    assert len(telegram.sent()) == 1 and "/pause buys" in telegram.sent()[0]  # help text only


def test_stranger_cannot_pause():
    supabase = FakeSupabase()
    run([update(1, "/pause", chat_id="999")], ctx=context(supabase))
    assert "pause" not in supabase.rows


def test_updates_are_marked_read_after_handling():
    telegram, _ = run([update(7, "/help"), update(9, "not a command")])
    assert telegram.calls[-1] == ("getUpdates", {"offset": 10, "timeout": 0, "limit": 1})
    assert telegram.updates == []


def test_no_updates_sends_nothing():
    telegram, handled = run([])
    assert handled == 0 and telegram.sent() == []
    assert [m for m, _ in telegram.calls] == ["getUpdates"]


def test_telegram_error_never_raises():
    telegram, handled = run([update(1, "/status")], fail={"getUpdates"})
    assert handled == 0 and telegram.sent() == []


def test_missing_secrets_skip_quietly():
    assert tb.process_commands("", OWNER, context(), http=FakeTelegram()) == 0
    assert tb.process_commands("TOKEN", "", context(), http=FakeTelegram()) == 0


def test_token_is_hidden_in_errors():
    class Leaky(FakeTelegram):
        def post(self, address, json=None, timeout=None):
            return FakeResponse({"ok": False, "description": "bad bot SECRET-TOKEN"}, 401)

    with pytest.raises(tb.TelegramError) as info:
        tb.get_updates("SECRET-TOKEN", http=Leaky())
    assert "SECRET-TOKEN" not in str(info.value)


def test_long_reply_is_cut_to_telegram_limit():
    telegram = FakeTelegram()
    tb.send_message("TOKEN", OWNER, "x" * 10_000, http=telegram)
    assert len(telegram.sent()[0]) <= tb.MAX_MESSAGE_LENGTH


# --- pause / resume -------------------------------------------------------------

def test_pause_then_resume_in_order():
    supabase = FakeSupabase()
    telegram, handled = run([update(1, "/pause"), update(2, "/resume")], ctx=context(supabase))
    assert handled == 2
    assert supabase.rows["pause"]["value"] == tb.PAUSE_OFF
    assert "Paused" in telegram.sent()[0] and "Resumed" in telegram.sent()[1]


@pytest.mark.parametrize("text, mode", [
    ("/pause", tb.PAUSE_ALL), ("/pause all", tb.PAUSE_ALL),
    ("/pause buys", tb.PAUSE_BUYS), ("/pause buy", tb.PAUSE_BUYS),
])
def test_pause_modes(text, mode):
    supabase = FakeSupabase()
    run([update(1, text)], ctx=context(supabase))
    assert supabase.rows["pause"]["value"] == mode


def test_pause_with_unknown_word_changes_nothing():
    supabase = FakeSupabase()
    telegram, _ = run([update(1, "/pause sells")], ctx=context(supabase))
    assert "pause" not in supabase.rows and "/pause buys" in telegram.sent()[0]


def test_pause_without_table_says_how_to_fix():
    telegram, _ = run([update(1, "/pause")], ctx=context(FakeSupabase(error=missing_table_error())))
    assert "Nothing changed" in telegram.sent()[0] and "README" in telegram.sent()[0]


def test_pause_without_supabase():
    ctx = tb.CommandContext(tb.ControlStore(None), FakeAlpaca())
    assert "not configured" in tb.handle_command("pause", [], ctx)


# --- what a trading run does with the switch ------------------------------------

def test_trading_run_reads_pause_mode():
    store = tb.ControlStore(FakeSupabase({"pause": {"key": "pause", "value": "buys"}}))
    assert store.pause_mode_for_trading() == (tb.PAUSE_BUYS, None)


def test_trading_run_not_paused_by_default():
    assert tb.ControlStore(FakeSupabase()).pause_mode_for_trading() == (tb.PAUSE_OFF, None)


def test_switch_never_set_up_trades_normally_with_warning():
    mode, warning = tb.ControlStore(None).pause_mode_for_trading()
    assert mode == tb.PAUSE_OFF and "not set up" in warning
    mode, warning = tb.ControlStore(FakeSupabase(error=missing_table_error())).pause_mode_for_trading()
    assert mode == tb.PAUSE_OFF and "not set up" in warning


def test_unreadable_switch_stops_buys_only():
    store = tb.ControlStore(FakeSupabase(error=TimeoutError("slow")))
    mode, warning = store.pause_mode_for_trading()
    assert mode == tb.PAUSE_BUYS and "no new buys" in warning


def test_unknown_stored_value_counts_as_paused():
    store = tb.ControlStore(FakeSupabase({"pause": {"key": "pause", "value": "maybe"}}))
    assert store.pause_mode() == tb.PAUSE_ALL


def test_record_run_and_show_it_in_status():
    supabase = FakeSupabase()
    store = tb.ControlStore(supabase)
    store.record_run("scanned 4 stock(s)", now=datetime(2026, 12, 18, 14, 40, tzinfo=timezone.utc))
    text = tb.handle_command("status", [], context(supabase))
    assert "Last run: 18 Dec 20:10 IST - scanned 4 stock(s)" in text


def test_record_run_failure_does_not_raise():
    assert tb.ControlStore(FakeSupabase(error=TimeoutError())).record_run("x") is False


# --- read-only commands ---------------------------------------------------------

def test_status_reply():
    supabase = FakeSupabase({"pause": {"key": "pause", "value": "all"}})
    text = tb.handle_command("status", [], context(supabase, FakeAlpaca([position()])))
    assert "PAUSED: no new orders" in text
    assert "Total value: $101,000.00" in text and "Today: $+1,000.00 (+1.00%)" in text
    assert "Invested: $1,050.00 in 1 position(s)" in text
    assert "Market: closed (opens 21 Dec 20:00 IST)" in text
    assert "Last run: not recorded yet" in text


def test_status_survives_clock_and_store_errors():
    ctx = context(FakeSupabase(error=TimeoutError()), FakeAlpaca(clock_error=True))
    text = tb.handle_command("status", [], ctx)
    assert "Market: unknown" in text and "pause switch unavailable" in text


def test_status_when_alpaca_fails():
    class Broken(FakeAlpaca):
        def get_all_positions(self):
            raise ConnectionError("down")

    assert "Could not read the Alpaca account" in tb.handle_command("status", [], context(alpaca=Broken()))


def test_positions_reply():
    text = tb.handle_command("positions", [], context(alpaca=FakeAlpaca([
        position("MSFT", "-20", "-0.02"), position("AAPL", "50", "0.05")])))
    assert text.index("AAPL") < text.index("MSFT")
    assert "AAPL: 10 sh @ $100.00, now $105.00 ($+50.00, +5.0%)" in text
    assert "Total open P/L: $+30.00" in text


def test_no_positions():
    assert tb.handle_command("positions", [], context()) == "No open positions."


def test_settings_reply():
    reply = tb.handle_command("settings", [], context(settings={"AAPL": (12.0, 4.0)}))
    assert "AAPL" in reply and "15% trailing stop" in reply and "no longer used" in reply
    assert "default watchlist" in tb.handle_command("settings", [], context())


def test_unknown_command_shows_help():
    assert tb.handle_command("buy", ["AAPL"], context()).startswith("Unknown command /buy")


def test_a_failing_command_does_not_block_the_rest():
    def broken_settings():
        raise RuntimeError("boom")

    ctx = context()
    ctx.load_settings = broken_settings
    telegram, handled = run([update(1, "/settings"), update(2, "/help")], ctx=ctx)
    assert handled == 2 and "failed" in telegram.sent()[0] and "/status" in telegram.sent()[1]


# --- paper_trader respects /pause buys ------------------------------------------

def test_paused_buys_block_a_valid_buy(monkeypatch, tmp_path):
    from tests.test_paper_trader import FakeTradingClient, gemini_says

    client = FakeTradingClient()
    report = {
        "symbol": "AAPL", "latest_close": 100.0, "fast_average": 99.0, "slow_average": 95.0,
        "relative_strength_index": 50.0, "ml_up_probability": 70.0, "ml_beats_baseline": True,
    }
    monkeypatch.setattr(paper_trader, "trading_client", client)
    monkeypatch.setattr(paper_trader, "analyze_stock", lambda symbol: report)
    monkeypatch.setattr(paper_trader, "get_recent_headlines", lambda symbol: [])
    monkeypatch.setattr(paper_trader, "generate_with_retry", gemini_says("BUY"))
    monkeypatch.setattr(paper_trader, "send_telegram_alert", lambda message: True)
    monkeypatch.chdir(tmp_path)

    paper_trader.run_agent_for_stock("AAPL", {}, buys_paused=True)
    assert client.submitted == []
    assert "paused from Telegram" in (tmp_path / "trade_log.csv").read_text()

    paper_trader.run_agent_for_stock("AAPL", {}, buys_paused=False)
    assert client.submitted[0].side == OrderSide.BUY


def test_paused_buys_still_sell(monkeypatch, tmp_path):
    from tests.test_paper_trader import FakeTradingClient, gemini_says

    client = FakeTradingClient(positions=[SimpleNamespace(symbol="AAPL", qty="10", market_value="1000")])
    report = {
        "symbol": "AAPL", "latest_close": 100.0, "fast_average": 90.0, "slow_average": 95.0,
        "relative_strength_index": 50.0, "ml_up_probability": 30.0, "ml_beats_baseline": True,
    }
    monkeypatch.setattr(paper_trader, "trading_client", client)
    monkeypatch.setattr(paper_trader, "analyze_stock", lambda symbol: report)
    monkeypatch.setattr(paper_trader, "get_recent_headlines", lambda symbol: [])
    monkeypatch.setattr(paper_trader, "generate_with_retry", gemini_says("SELL"))
    monkeypatch.setattr(paper_trader, "send_telegram_alert", lambda message: True)
    monkeypatch.chdir(tmp_path)

    paper_trader.run_agent_for_stock("AAPL", {}, buys_paused=True)
    assert client.closed == ["AAPL"]


def test_read_error_names_the_database_reason():
    class APIError(Exception):
        code, message = "42501", "permission denied for table bot_control"

    mode, warning = tb.ControlStore(FakeSupabase(error=APIError())).pause_mode_for_trading()
    assert mode == tb.PAUSE_BUYS
    assert "42501 permission denied for table bot_control" in warning
