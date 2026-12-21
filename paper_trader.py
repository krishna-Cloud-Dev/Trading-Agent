import os
import csv
import math
import time
import requests
from datetime import datetime
from zoneinfo import ZoneInfo
from dotenv import load_dotenv
from google import genai
from google.genai import errors
from supabase import create_client
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import (
    MarketOrderRequest,
    GetOrdersRequest,
    TrailingStopOrderRequest,
)
from alpaca.trading.enums import OrderSide, OrderStatus, OrderType, TimeInForce, QueryOrderStatus
from trading_agent import (
    GEMINI_MODELS,
    RETRYABLE_STATUS_CODES,
    analyze_stock,
    build_trade_prompt,
    generate_with_retry,
    get_recent_headlines,
    TradeDecision,
)
from risk_rules import (
    DEFAULT_STOP_LOSS_PCT,
    DEFAULT_TAKE_PROFIT_PCT,
    MAX_PORTFOLIO_FRACTION,
    MAX_SYMBOL_FRACTION,
    TRAILING_STOP_PCT,
    calculate_shares_to_buy,
    daily_loss_exceeded,
    final_action,
    MAX_DAILY_LOSS_PCT,
    parse_stock_settings,
    rule_signal,
    waiting_for_new_trend,
)
import telegram_bot
from telegram_bot import PAUSE_ALL, PAUSE_BUYS, ControlStore, CommandContext
from trade_history import save_decision, sync_trade_history

# 1. Load secret keys and connect to Alpaca (Paper Mode), Gemini, and Supabase
load_dotenv()

trading_client = TradingClient(
    os.getenv("ALPACA_API_KEY"),
    os.getenv("ALPACA_SECRET_KEY"),
    paper=True,
)
ai_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
supabase = create_client(SUPABASE_URL, SUPABASE_KEY) if SUPABASE_URL and SUPABASE_KEY else None

DEFAULT_WATCHLIST = ["AAPL", "MSFT", "NVDA", "GOOGL"]
MARKET_TIMEZONE = ZoneInfo("America/New_York")

# 2. Helper functions
def check_market_open(client=None):
    """Return (is_open, message) from Alpaca's market clock.

    Fails safe: if the clock cannot be read, the market is treated as closed
    so no orders are queued at an unknown price.
    """
    client = client or trading_client
    try:
        clock = client.get_clock()
    except Exception as exc:
        return False, f"Could not read Alpaca market clock ({type(exc).__name__}); skipping trades."
    if clock.is_open:
        return True, "Market is open."
    return False, f"Market is closed (next open: {clock.next_open}); skipping trades."


def load_supabase_stock_settings():
    """Fetch the watchlist (and its old per-stock TP/SL values) from Supabase `stock_settings`."""
    if not supabase:
        print("::warning file=paper_trader.py::Supabase credentials missing—using 10.0% TP / 5.0% SL defaults.")
        return {}

    try:
        response = supabase.table("stock_settings").select("*").order("symbol").execute()
        settings, problems = parse_stock_settings(response.data or [])
        for problem in problems:
            print(f"::warning file=paper_trader.py::Skipping invalid Supabase setting: {problem}")
        print(f"Loaded Supabase settings for {len(settings)} stock(s): {settings}")
        return settings
    except Exception as exc:
        print(f"::warning file=paper_trader.py::Failed to read Supabase settings ({exc})—using defaults.")
        return {}


def get_owned_shares(symbol):
    # Listing positions returns an empty list when there is no position, while
    # API failures propagate and stop this symbol's trade instead of assuming zero.
    position = next((p for p in trading_client.get_all_positions() if p.symbol == symbol), None)
    return float(position.qty) if position else 0.0


def get_open_orders_for_symbol(symbol):
    request = GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol])
    return trading_client.get_orders(filter=request)


def wait_for_orders_cleared(symbol, timeout_seconds=15.0, poll_seconds=0.5, sleep=None, side=None):
    """Poll until the symbol has no open orders (of that side, if given). Returns those still open."""
    sleep = sleep or time.sleep

    def still_open():
        return [o for o in get_open_orders_for_symbol(symbol) if side is None or o.side == side]

    remaining = still_open()
    waited = 0.0
    while remaining and waited < timeout_seconds:
        sleep(poll_seconds)
        waited += poll_seconds
        remaining = still_open()
    return remaining


def cancel_orders(symbol, orders):
    for order in orders:
        try:
            trading_client.cancel_order_by_id(order.id)
        except Exception as exc:
            # The order may have just filled or already been cancelled; the
            # caller's check decides whether it is safe to continue.
            print(f"::warning file=paper_trader.py::Cancel of {symbol} order {order.id} failed ({type(exc).__name__})")


def is_trailing_stop(order):
    return getattr(order, "type", None) == OrderType.TRAILING_STOP


def sell_position(symbol, open_orders, owned_shares, sleep=None):
    """Cancel exit orders (trailing stop, old brackets), confirm they are gone, then close the position.

    Returns (sold, status). The position is only closed after Alpaca confirms
    no open orders remain, so shares are never left locked or half-protected.
    """
    cancel_orders(symbol, open_orders)

    if open_orders:
        remaining = wait_for_orders_cleared(symbol, sleep=sleep)
        if remaining:
            return False, (
                f"FAILED SELL: {len(remaining)} exit order(s) still open after cancel; "
                f"position not closed. Check {symbol} protection in Alpaca."
            )

    try:
        trading_client.close_position(symbol)
    except Exception as exc:
        protection = "its stop-loss/take-profit orders were cancelled" if open_orders else "no exit orders were open"
        return False, (
            f"FAILED SELL: close_position error ({type(exc).__name__}: {exc}); "
            f"{protection}, so the position may be UNPROTECTED."
        )
    return True, f"SUBMITTED SELL {owned_shares} shares"


def ensure_trailing_stop(symbol, owned_shares, open_orders, sleep=None):
    """Make sure the position has one trailing stop sell order covering all its shares.

    Old bracket take-profit / stop-loss legs, or a trailing stop for the wrong
    number of shares, are cancelled first and replaced. A pending market sell
    (the bot closing the position) is left alone. Returns (ok, status, changed).
    """
    shares = math.floor(owned_shares)
    if shares <= 0:
        return True, "no whole shares to protect", False
    sells = [o for o in open_orders if o.side == OrderSide.SELL]
    if any(getattr(o, "type", None) == OrderType.MARKET for o in sells):
        return True, "a sell is already pending", False
    covered = sum(float(o.qty or 0) for o in sells if is_trailing_stop(o))
    if sells and all(is_trailing_stop(o) for o in sells) and covered == shares:
        return True, f"trailing stop already covers {shares} shares", False

    if sells:
        cancel_orders(symbol, sells)
        remaining = wait_for_orders_cleared(symbol, sleep=sleep, side=OrderSide.SELL)
        if remaining:
            return False, (f"{len(remaining)} old exit order(s) still open after cancel; "
                           f"no trailing stop added. Check {symbol} in Alpaca."), True
    try:
        trading_client.submit_order(order_data=TrailingStopOrderRequest(
            symbol=symbol,
            qty=shares,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.GTC,
            trail_percent=TRAILING_STOP_PCT,
        ))
    except Exception as exc:
        state = "its old exit orders were cancelled, so it is UNPROTECTED" if sells else "it is UNPROTECTED"
        return False, f"trailing stop order failed ({type(exc).__name__}: {exc}); {state}.", True
    replaced = " (replaced old exit orders)" if sells else ""
    return True, f"trailing stop {TRAILING_STOP_PCT:g}% on {shares} shares{replaced}", True


def protect_open_positions(sleep=None):
    """Give every open position a trailing stop. Returns (changed, problems) as text lines."""
    changed, problems = [], []
    for position in trading_client.get_all_positions():
        symbol = position.symbol
        try:
            ok, status, did_change = ensure_trailing_stop(
                symbol, float(position.qty), get_open_orders_for_symbol(symbol), sleep=sleep)
        except Exception as exc:
            ok, status, did_change = False, f"could not check its orders ({type(exc).__name__})", False
        print(f"Protection {symbol}: {status}")
        if not ok:
            problems.append(f" - {symbol}: {status}")
        elif did_change:
            changed.append(f" - {symbol}: {status}")
    return changed, problems


def wait_for_fill(order_id, timeout_seconds=30.0, poll_seconds=1.0, sleep=None):
    """Poll a market order until it is filled. Returns the shares filled so far."""
    sleep = sleep or time.sleep
    waited = 0.0
    while True:
        order = trading_client.get_order_by_id(order_id)
        if order.status == OrderStatus.FILLED or waited >= timeout_seconds:
            return float(order.filled_qty or 0)
        sleep(poll_seconds)
        waited += poll_seconds


def last_trailing_stop_exit_date(symbol):
    """New York date of the symbol's latest sell fill if a trailing stop made it, else None."""
    request = GetOrdersRequest(status=QueryOrderStatus.CLOSED, symbols=[symbol], side=OrderSide.SELL, limit=100)
    filled = [o for o in trading_client.get_orders(filter=request)
              if o.filled_at is not None and float(o.filled_qty or 0) > 0]
    if not filled:
        return None
    latest = max(filled, key=lambda o: o.filled_at)
    return latest.filled_at.astimezone(MARKET_TIMEZONE).date() if is_trailing_stop(latest) else None


def log_trade_decision(market_report, decision, execution_status, filename="trade_log.csv"):
    file_exists = os.path.isfile(filename)

    with open(filename, mode="a", newline="") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow([
                "Timestamp", "Symbol", "Price", "ML_Up_Probability",
                "Action", "Risk_Level", "Execution_Status", "Reason",
                "ML_Walk_Forward_Accuracy", "ML_Baseline_Accuracy", "ML_Beats_Baseline",
            ])
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            market_report["symbol"],
            market_report["latest_close"],
            market_report["ml_up_probability"],
            decision["action"],
            decision["risk_level"],
            execution_status,
            decision["reason"],
            market_report.get("ml_walk_forward_accuracy"),
            market_report.get("ml_baseline_accuracy"),
            market_report.get("ml_beats_baseline"),
        ])


# 3. Main function that analyzes and trades a single stock
def run_agent_for_stock(symbol, stock_settings, buys_paused=False):
    print(f"\n--- Scanning {symbol} ---")
    account = trading_client.get_account()
    available_cash = float(account.cash)
    owned_shares = get_owned_shares(symbol)
    open_orders = get_open_orders_for_symbol(symbol)
    has_pending_buy = any(order.side == OrderSide.BUY for order in open_orders)

    market_report = analyze_stock(symbol)
    news_headlines = get_recent_headlines(symbol)
    print(
        f"ML walk-forward check: {market_report.get('ml_walk_forward_accuracy')}% right vs "
        f"{market_report.get('ml_baseline_accuracy')}% for always 'up', won "
        f"{market_report.get('ml_folds_won')}/{market_report.get('ml_folds_tested')} test periods -> "
        f"{'beats' if market_report.get('ml_beats_baseline') is True else 'does NOT beat'} baseline"
    )

    print(
        f"Cash Available: ${available_cash:,.2f} | Owned ({symbol}): {owned_shares} | "
        f"Pending Buy: {has_pending_buy} | Open Orders: {len(open_orders)}"
    )

    prompt = build_trade_prompt(market_report, news_headlines)

    rules_only = False
    try:
        response = generate_with_retry(
            ai_client,
            prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": TradeDecision,
            },
        )
        decision = TradeDecision.model_validate_json(response.text).model_dump()
    except errors.APIError as api_error:
        if api_error.code not in RETRYABLE_STATUS_CODES:
            raise  # e.g. bad API key: report it instead of trading blind
        # Every free Gemini model is busy. Rules-only mode: the Python rules
        # may still SELL to protect a position, but no BUY without Gemini's
        # news check.
        rules_only = True
        decision = {
            "action": "HOLD",
            "risk_level": "MEDIUM",
            "reason": f"Gemini unavailable (HTTP {api_error.code}); rules-only mode: sells allowed, buys skipped.",
        }
        print(f"::warning file=paper_trader.py::{symbol}: {decision['reason']}")

    llm_action = decision["action"].upper()
    risk_level = decision["risk_level"].upper()

    # After a trailing stop, wait for the trend to reset before buying again.
    wait_for_new_trend = False
    if owned_shares == 0 and not has_pending_buy and rule_signal(market_report) == "BUY":
        wait_for_new_trend = waiting_for_new_trend(
            last_trailing_stop_exit_date(symbol), market_report.get("last_trend_down_date"))

    # The Python rules decide; Gemini can only veto a BUY (or de-risk when the trend is unknown).
    action, override_note = final_action(llm_action, risk_level, market_report, wait_for_new_trend)
    if rules_only and action == "HOLD" and override_note:
        override_note = "BLOCKED: Gemini unavailable, buys need its news check"

    print(f"Agent Decision: {llm_action} (Risk: {risk_level}) -> Final: {action}")
    print(f"Reason: {decision['reason']}")
    if override_note:
        print(f"Rule override: {override_note}")

    # Risk Manager Guardrail & Order Execution
    if has_pending_buy:
        execution_status = "SKIPPED: Pending BUY order already exists"
    elif action == "BUY" and buys_paused:
        execution_status = "BLOCKED: New buys paused from Telegram (/resume to undo)"
    elif override_note and override_note.startswith("BLOCKED"):
        execution_status = override_note
    elif action == "BUY" and daily_loss_exceeded(float(account.equity), float(account.last_equity)):
        execution_status = f"BLOCKED: Daily loss limit ({MAX_DAILY_LOSS_PCT}%) reached; no new buys today"
    elif action == "BUY" and owned_shares == 0:
        account_equity = float(account.equity)
        positions = trading_client.get_all_positions()
        held_value = sum(float(position.market_value) for position in positions)
        all_open_orders = trading_client.get_orders(
            filter=GetOrdersRequest(status=QueryOrderStatus.OPEN)
        )
        pending_buy_value = 0.0
        has_unpriced_pending_buy = False
        for order in all_open_orders:
            if order.side != OrderSide.BUY:
                continue
            price = order.limit_price
            if price is None:
                has_unpriced_pending_buy = True
                continue
            pending_buy_value += float(order.qty or 0) * float(price)

        # Caps (see risk_rules): MAX_PORTFOLIO_FRACTION of equity in total,
        # MAX_SYMBOL_FRACTION per symbol, MAX_CASH_FRACTION of cash per buy.
        current_price = market_report["latest_close"]
        shares_to_buy = calculate_shares_to_buy(
            current_price, available_cash, account_equity, held_value,
            pending_buy_value, has_unpriced_pending_buy,
        )

        if shares_to_buy > 0:
            order = trading_client.submit_order(order_data=MarketOrderRequest(
                symbol=symbol,
                qty=shares_to_buy,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.DAY,
            ))
            # The trailing stop can only be placed on shares already owned.
            filled = wait_for_fill(order.id)
            if filled > 0:
                protected, protection, _ = ensure_trailing_stop(symbol, filled, [])
            else:
                protected, protection = False, "not filled yet; the trailing stop is added at the end of this run"
            execution_status = f"SUBMITTED BUY {shares_to_buy} shares; {protection}"
            send_telegram_alert(
                f"BUY {symbol}: {shares_to_buy} shares @ ${current_price:.2f}\n"
                f"Exit: {TRAILING_STOP_PCT:g}% trailing stop, or when the 20-day average drops below the 50-day\n"
                f"Reason: {decision['reason']}"
            )
            if not protected and filled > 0:
                send_telegram_alert(f"ACTION NEEDED: {symbol} bought but {protection}")
        else:
            execution_status = (f"SKIPPED: No room within the caps ({MAX_SYMBOL_FRACTION:.0%} per stock, "
                                f"{MAX_PORTFOLIO_FRACTION:.0%} in total)")
    elif action == "SELL" and owned_shares > 0:
        sold, execution_status = sell_position(symbol, open_orders, owned_shares)
        if sold:
            send_telegram_alert(
                f"SELL {symbol}: {owned_shares} shares @ ${market_report['latest_close']:.2f}\n"
                f"Reason: {decision['reason']}"
            )
        else:
            send_telegram_alert(f"ACTION NEEDED: {symbol} SELL failed. {execution_status}")
    else:
        execution_status = f"NO ORDER: Action={action}, Owned={owned_shares}"

    if override_note and override_note not in execution_status:
        execution_status = f"{execution_status} [Gemini said {llm_action}; {override_note}]"
    print(f"Result: {execution_status}")
    final_decision = {**decision, "action": action}
    log_trade_decision(market_report, final_decision, execution_status)
    save_decision(supabase, market_report, final_decision, execution_status)
    return "rules_only" if rules_only else "ok"


def send_telegram_alert(message):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")

    if not token or not chat_id:
        print("::warning file=paper_trader.py::Telegram secrets missing—skipping alert.")
        return False

    address = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat_id, "text": message}

    try:
        response = requests.post(address, json=payload, timeout=10)
        try:
            data = response.json()
        except ValueError:
            data = {}

        if not response.ok or not data.get("ok"):
            description = data.get("description", response.text or "Unknown error")
            print(
                f"::error file=paper_trader.py::Telegram alert failed "
                f"(HTTP {response.status_code}): {description}"
            )
            return False

        return True

    except requests.RequestException as exc:
        safe_error = str(exc).replace(token, "***")
        print(f"::error file=paper_trader.py::Telegram network error: {safe_error}")
        return False


def send_daily_portfolio_summary():
    account = trading_client.get_account()
    equity = float(account.equity)
    last_equity = float(account.last_equity)
    cash = float(account.cash)

    daily_change = equity - last_equity
    daily_percent = (daily_change / last_equity) * 100 if last_equity > 0 else 0.0

    positions = trading_client.get_all_positions()
    if positions:
        position_lines = []
        for position in positions:
            profit_loss = float(position.unrealized_pl)
            profit_percent = float(position.unrealized_plpc) * 100
            position_lines.append(
                f" - {position.symbol}: {position.qty} shares (${profit_loss:+.2f}, {profit_percent:+.1f}%)"
            )
        holdings_text = "\n".join(position_lines)
    else:
        holdings_text = " - No open positions yet"

    summary_message = (
        f"Daily Portfolio Summary ({datetime.now().strftime('%Y-%m-%d')})\n"
        f"Total Value: ${equity:,.2f}\n"
        f"Cash Available: ${cash:,.2f}\n"
        f"Today's Change: ${daily_change:+,.2f} ({daily_percent:+.2f}%)\n\n"
        f"Open Positions:\n{holdings_text}"
    )

    if send_telegram_alert(summary_message):
        print("Daily portfolio summary sent to Telegram.")


def check_telegram_commands(stock_settings, store):
    """Answer commands sent since the last check, before deciding whether to trade."""
    context = CommandContext(
        store, trading_client, load_settings=lambda: stock_settings,
        default_settings=(DEFAULT_TAKE_PROFIT_PCT, DEFAULT_STOP_LOSS_PCT),
    )
    telegram_bot.process_commands(
        os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID"), context
    )


# 4. Run the agent across your entire watchlist
if __name__ == "__main__":
    stock_settings = load_supabase_stock_settings()
    watchlist = list(stock_settings.keys()) if stock_settings else DEFAULT_WATCHLIST
    skipped_stocks = []
    rules_only_stocks = []

    # A /pause sent from Telegram takes effect here, even if the commands
    # workflow has not run since it was sent.
    control_store = ControlStore(supabase)
    check_telegram_commands(stock_settings, control_store)
    pause_mode, pause_warning = control_store.pause_mode_for_trading()
    if pause_warning:
        print(f"::warning file=paper_trader.py::{pause_warning}")
    buys_paused = pause_mode == PAUSE_BUYS

    market_open, market_message = check_market_open()
    print(market_message)
    if pause_mode == PAUSE_ALL:
        run_summary = "paused, no trades"
        send_telegram_alert("Bot is paused from Telegram: no trades this run. Send /resume to restart.")
        watchlist = []
    elif not market_open:
        # Orders placed now would queue until the open and fill at an unknown
        # price, with TP/SL computed from a stale close. Only send the summary.
        run_summary = "market closed, no trades"
        send_telegram_alert(f"No trades this run: {market_message}")
        watchlist = []
    else:
        run_summary = f"scanned {len(watchlist)} stock(s)" + (", buys paused" if buys_paused else "")
        if pause_warning and buys_paused:
            send_telegram_alert(pause_warning)

    for stock_symbol in watchlist:
        try:
            if run_agent_for_stock(stock_symbol, stock_settings, buys_paused) == "rules_only":
                rules_only_stocks.append(stock_symbol)
        except errors.APIError as api_error:
            reason = f"Gemini API {api_error.code}: {api_error.message}"
            print(f"Error scanning {stock_symbol}: {reason}")
            skipped_stocks.append(f" - {stock_symbol}: {reason}")
        except Exception as error:
            print(f"Error scanning {stock_symbol}: {error}")
            skipped_stocks.append(f" - {stock_symbol}: {error}")

        time.sleep(5)

    if rules_only_stocks:
        send_telegram_alert(
            "Gemini was busy for: " + ", ".join(rules_only_stocks)
            + ". Ran rules-only (sells allowed, no new buys)."
        )

    if skipped_stocks:
        alert_text = (
            f"Warning: {len(skipped_stocks)} stock(s) skipped during scan:\n"
            + "\n".join(skipped_stocks)
        )
        send_telegram_alert(alert_text)
        print("Skipped-stock alert sent to Telegram.")

    # Every position gets a trailing stop: new buys whose fill came late, and
    # positions bought under the old take-profit / stop-loss brackets.
    if watchlist:
        try:
            protection_changes, protection_problems = protect_open_positions()
        except Exception as error:
            protection_changes, protection_problems = [], [f" - could not list positions ({error})"]
        if protection_changes:
            send_telegram_alert("Trailing stops placed:\n" + "\n".join(protection_changes))
        if protection_problems:
            send_telegram_alert("ACTION NEEDED: some positions have no trailing stop:\n"
                                + "\n".join(protection_problems))

    if skipped_stocks:
        run_summary += f", {len(skipped_stocks)} skipped"
    control_store.record_run(run_summary)

    # Keep the full trade history (fills, including trailing stops and old
    # bracket legs that filled between runs) and today's account value.
    try:
        sync_trade_history(trading_client, supabase)
    except Exception as error:
        print(f"::warning file=paper_trader.py::Trade history sync failed ({error})")

    send_daily_portfolio_summary()

    print("\nWatchlist scan complete! All decisions logged to trade_log.csv (and Supabase when configured).")
