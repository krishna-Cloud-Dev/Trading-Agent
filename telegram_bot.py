"""Telegram commands for the paper-trading bot.

The trading bot only runs once or twice a weekday in GitHub Actions, so it
cannot listen to Telegram all the time. Instead, commands are read by polling
Telegram's getUpdates:

- `.github/workflows/telegram_commands.yml` runs `python telegram_bot.py`
  every 15 minutes (and on demand), answers the commands waiting since the
  last check, then exits.
- `paper_trader.py` also reads waiting commands at the start of each trading
  run, so a /pause sent just before a run is never missed.

Telegram keeps unread messages for 24 hours, and getUpdates with an offset
marks them read, so no offset needs to be stored here.

The pause switch lives in the Supabase table `bot_control` (key/value), the
only place that survives between GitHub runners. Commands are only accepted
from TELEGRAM_CHAT_ID: anyone can message a bot, and everyone else is ignored.

Commands:
    /status            account value, today's change, market and pause state, last run
    /positions         open positions with profit/loss
    /settings          watchlist and exit rules
    /pause             no new orders at all (existing trailing stops stay active)
    /pause buys        no new buys; sells by the rules still happen
    /resume            trade normally again
    /help              this list
"""

import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import requests

from risk_rules import TRAILING_STOP_PCT

TELEGRAM_API = "https://api.telegram.org/bot{token}/{method}"
MAX_MESSAGE_LENGTH = 4096  # Telegram's limit for one message

PAUSE_OFF = "off"
PAUSE_ALL = "all"
PAUSE_BUYS = "buys"
PAUSE_MODES = (PAUSE_OFF, PAUSE_ALL, PAUSE_BUYS)

CONTROL_TABLE = "bot_control"
DISPLAY_TIMEZONE = os.getenv("BOT_TIMEZONE") or "Asia/Kolkata"

BOT_COMMANDS = [
    ("status", "Account value, today's change, pause state"),
    ("positions", "Open positions with profit/loss"),
    ("settings", "Watchlist and exit rules"),
    ("pause", "Stop new orders (/pause buys: stop only buys)"),
    ("resume", "Trade normally again"),
    ("help", "List the commands"),
]

HELP_TEXT = (
    "Commands (answered within about 15 minutes, and at the start of every trading run):\n"
    "/status - account value, today's change, pause state, last run\n"
    "/positions - open positions with profit/loss\n"
    "/settings - watchlist and exit rules\n"
    "/pause - no new orders at all (existing trailing stop orders stay active)\n"
    "/pause buys - no new buys; the bot can still sell\n"
    "/resume - trade normally again\n"
    "/help - this list"
)


# --- Telegram API -------------------------------------------------------------

class TelegramError(Exception):
    pass


def _call(token, method, payload, http=None, timeout=15):
    http = http or requests
    address = TELEGRAM_API.format(token=token, method=method)
    try:
        response = http.post(address, json=payload, timeout=timeout)
    except requests.RequestException as exc:
        raise TelegramError(f"network error ({type(exc).__name__})") from None
    try:
        data = response.json()
    except ValueError:
        data = {}
    if not response.ok or not data.get("ok"):
        description = data.get("description") or f"HTTP {response.status_code}"
        raise TelegramError(str(description).replace(token, "***"))
    return data.get("result")


def send_message(token, chat_id, text, http=None):
    """Send one message. Returns True on success; never raises."""
    if len(text) > MAX_MESSAGE_LENGTH:
        text = text[: MAX_MESSAGE_LENGTH - 20] + "\n... (cut)"
    try:
        _call(token, "sendMessage", {"chat_id": chat_id, "text": text}, http=http)
        return True
    except TelegramError as exc:
        print(f"::error file=telegram_bot.py::Telegram reply failed: {exc}")
        return False


def get_updates(token, http=None):
    """Unread updates, oldest first (at most 100, no waiting)."""
    return _call(token, "getUpdates", {"timeout": 0, "limit": 100,
                                       "allowed_updates": ["message"]}, http=http) or []


def mark_read(token, last_update_id, http=None):
    """Tell Telegram every update up to last_update_id has been handled."""
    _call(token, "getUpdates", {"offset": last_update_id + 1, "timeout": 0, "limit": 1}, http=http)


def register_commands(token, http=None):
    """Show the commands in Telegram's "/" menu. Only needs to run once."""
    commands = [{"command": name, "description": text} for name, text in BOT_COMMANDS]
    _call(token, "setMyCommands", {"commands": commands}, http=http)


# --- reading commands ---------------------------------------------------------

def parse_command(text):
    """'/Pause@MyBot buys' -> ('pause', ['buys']). Returns None for non-commands."""
    words = (text or "").strip().split()
    if not words or not words[0].startswith("/"):
        return None
    name = words[0][1:].split("@", 1)[0].lower()
    if not name:
        return None
    return name, [word.lower() for word in words[1:]]


def commands_from_updates(updates, allowed_chat_id):
    """Pick out (update_id, command, args) sent from the owner's chat only.

    Returns (commands, ignored_count, last_update_id).
    """
    commands, ignored, last_id = [], 0, None
    for update in updates:
        update_id = update.get("update_id")
        if isinstance(update_id, int):
            last_id = update_id if last_id is None else max(last_id, update_id)
        message = update.get("message") or {}
        chat_id = (message.get("chat") or {}).get("id")
        parsed = parse_command(message.get("text"))
        if parsed is None:
            continue
        if str(chat_id) != str(allowed_chat_id).strip():
            ignored += 1
            continue
        commands.append((update_id, *parsed))
    return commands, ignored, last_id


# --- pause switch and last run, stored in Supabase -----------------------------

class ControlStoreError(Exception):
    pass


def _describe(exc):
    """'APIError 42501: permission denied for table bot_control' (no keys in it)."""
    code = getattr(exc, "code", None)
    message = getattr(exc, "message", None)
    detail = " ".join(str(part) for part in (code, message) if part)
    return f"{type(exc).__name__} {detail}".strip()[:200] if detail else type(exc).__name__


def _missing_table(exc):
    text = str(exc)
    return "PGRST205" in text or "42P01" in text or "does not exist" in text \
        or "Could not find the table" in text


class ControlStore:
    """Key/value rows in Supabase `bot_control`: pause mode, last run."""

    def __init__(self, supabase_client):
        self.client = supabase_client

    @property
    def available(self):
        return self.client is not None

    def get(self, key):
        if not self.client:
            raise ControlStoreError("Supabase is not configured")
        try:
            rows = (self.client.table(CONTROL_TABLE).select("value,updated_at")
                    .eq("key", key).execute().data or [])
        except Exception as exc:
            if _missing_table(exc):
                raise ControlStoreError(f"table '{CONTROL_TABLE}' does not exist yet") from None
            raise ControlStoreError(f"read failed ({_describe(exc)})") from None
        return rows[0] if rows else None

    def set(self, key, value):
        if not self.client:
            raise ControlStoreError("Supabase is not configured")
        row = {"key": key, "value": value, "updated_at": datetime.now(timezone.utc).isoformat()}
        try:
            self.client.table(CONTROL_TABLE).upsert(row, on_conflict="key").execute()
        except Exception as exc:
            if _missing_table(exc):
                raise ControlStoreError(f"table '{CONTROL_TABLE}' does not exist yet") from None
            raise ControlStoreError(f"save failed ({_describe(exc)})") from None

    def pause_mode(self):
        """Current pause mode. Raises ControlStoreError if it can't be read."""
        row = self.get("pause")
        value = (row or {}).get("value") or PAUSE_OFF
        return value if value in PAUSE_MODES else PAUSE_ALL  # unknown value: stay safe

    def pause_mode_for_trading(self):
        """(mode, warning) for a trading run.

        Fails safe: if the switch was set up but cannot be read right now, new
        buys are stopped for this run (sells still allowed), because the
        owner may have paused the bot. If Supabase or the table was never set
        up, there is no switch to respect, so the bot trades normally.
        """
        try:
            return self.pause_mode(), None
        except ControlStoreError as exc:
            message = str(exc)
            if "not configured" in message or "does not exist" in message:
                return PAUSE_OFF, f"Telegram /pause is not set up ({message})."
            return PAUSE_BUYS, (
                f"Could not read the pause switch ({message}); "
                "no new buys this run, sells still allowed."
            )

    def record_run(self, summary, now=None):
        now = now or datetime.now(timezone.utc)
        try:
            self.set("last_run", f"{now.isoformat()}|{summary}")
            return True
        except ControlStoreError as exc:
            print(f"::warning file=telegram_bot.py::Could not save last run ({exc})")
            return False


# --- formatting ---------------------------------------------------------------

def format_time(value, tz_name=DISPLAY_TIMEZONE):
    """ISO time or datetime -> '18 Dec 20:07 IST'. Returns the input if unreadable."""
    try:
        moment = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        local = moment.astimezone(ZoneInfo(tz_name))
        return local.strftime("%d %b %H:%M %Z")
    except (ValueError, TypeError, KeyError):
        return str(value)


def describe_pause(mode):
    return {
        PAUSE_OFF: "Running (not paused)",
        PAUSE_ALL: "PAUSED: no new orders (trailing stop orders still active)",
        PAUSE_BUYS: "PAUSED for buys: no new buys, sells still allowed",
    }.get(mode, f"Unknown ({mode})")


def describe_last_run(row):
    if not row or not row.get("value"):
        return "Last run: not recorded yet"
    when, _, summary = str(row["value"]).partition("|")
    return f"Last run: {format_time(when)}" + (f" - {summary}" if summary else "")


def format_status(account, positions, clock, pause_text, last_run_text):
    equity = float(account.equity)
    last_equity = float(account.last_equity)
    cash = float(account.cash)
    change = equity - last_equity
    percent = (change / last_equity) * 100 if last_equity > 0 else 0.0
    invested = sum(float(p.market_value) for p in positions)
    if clock is None:
        market = "Market: unknown (could not read Alpaca clock)"
    elif clock.is_open:
        market = f"Market: open (closes {format_time(clock.next_close)})"
    else:
        market = f"Market: closed (opens {format_time(clock.next_open)})"
    return (
        f"Bot: {pause_text}\n"
        f"{last_run_text}\n"
        f"{market}\n\n"
        f"Total value: ${equity:,.2f}\n"
        f"Cash: ${cash:,.2f}\n"
        f"Invested: ${invested:,.2f} in {len(positions)} position(s)\n"
        f"Today: ${change:+,.2f} ({percent:+.2f}%)"
    )


def format_positions(positions):
    if not positions:
        return "No open positions."
    lines = ["Open positions:"]
    total = 0.0
    for p in sorted(positions, key=lambda p: p.symbol):
        pl = float(p.unrealized_pl)
        total += pl
        lines.append(
            f"{p.symbol}: {p.qty} sh @ ${float(p.avg_entry_price):,.2f}, now ${float(p.current_price):,.2f} "
            f"(${pl:+,.2f}, {float(p.unrealized_plpc) * 100:+.1f}%)"
        )
    lines.append(f"Total open P/L: ${total:+,.2f}")
    return "\n".join(lines)


EXIT_RULE_TEXT = (f"Exits: a {TRAILING_STOP_PCT:g}% trailing stop, or a sell when the 20-day average drops below the 50-day. "
                  "The saved take-profit / stop-loss % are no longer used.")


def format_settings(settings, defaults):
    if not settings:
        return f"No Supabase settings; using the default watchlist.\n{EXIT_RULE_TEXT}"
    lines = ["Watchlist:"]
    lines += [symbol for symbol in sorted(settings)]
    lines.append(EXIT_RULE_TEXT)
    return "\n".join(lines)


# --- handling commands ----------------------------------------------------------

class CommandContext:
    """What the commands need. Each piece is loaded only when a command uses it."""

    def __init__(self, store, trading_client=None, load_settings=None, default_settings=None):
        self.store = store
        self.trading_client = trading_client
        self.load_settings = load_settings
        self.default_settings = default_settings or (10.0, 5.0)


def _set_pause(ctx, mode):
    if not ctx.store.available:
        return "Can't change the pause switch: Supabase is not configured for the bot."
    try:
        ctx.store.set("pause", mode)
    except ControlStoreError as exc:
        hint = " Create it with the SQL in the README." if "does not exist" in str(exc) else ""
        return f"Could not save that ({exc}). Nothing changed.{hint}"
    if mode == PAUSE_OFF:
        return "Resumed. The next trading run will trade normally."
    if mode == PAUSE_BUYS:
        return ("Paused new buys. The bot can still sell by its rules, and existing "
                "trailing stop orders stay active. Send /resume to undo.")
    return ("Paused. The bot will place no new orders. Existing trailing stop "
            "orders at Alpaca stay active. Send /resume to undo.")


def _pause_text(ctx):
    try:
        return describe_pause(ctx.store.pause_mode())
    except ControlStoreError as exc:
        return f"pause switch unavailable ({exc})"


def _last_run_text(ctx):
    try:
        return describe_last_run(ctx.store.get("last_run"))
    except ControlStoreError:
        return "Last run: unknown"


def handle_command(name, args, ctx):
    """Return the reply text for one command."""
    if name in ("help", "start"):
        return HELP_TEXT
    if name == "pause":
        if args and args[0] not in ("buys", "buy", "all"):
            return "Use /pause (stop all new orders) or /pause buys (stop only new buys)."
        return _set_pause(ctx, PAUSE_BUYS if args and args[0].startswith("buy") else PAUSE_ALL)
    if name in ("resume", "unpause"):
        return _set_pause(ctx, PAUSE_OFF)
    if name == "settings":
        settings = ctx.load_settings() if ctx.load_settings else {}
        return format_settings(settings, ctx.default_settings)
    if name in ("status", "positions"):
        if ctx.trading_client is None:
            return "Can't reach Alpaca: API keys are not configured."
        try:
            positions = ctx.trading_client.get_all_positions()
            if name == "positions":
                return format_positions(positions)
            account = ctx.trading_client.get_account()
        except Exception as exc:
            return f"Could not read the Alpaca account ({type(exc).__name__}). Try again later."
        try:
            clock = ctx.trading_client.get_clock()
        except Exception:
            clock = None
        return format_status(account, positions, clock, _pause_text(ctx), _last_run_text(ctx))
    return f"Unknown command /{name}.\n\n{HELP_TEXT}"


def process_commands(token, chat_id, ctx, http=None):
    """Answer every waiting command from the owner's chat, then mark them read.

    Returns the number of commands handled. Never raises: a Telegram problem
    must not stop a trading run.
    """
    if not token or not chat_id:
        print("::warning file=telegram_bot.py::Telegram secrets missing; commands not checked.")
        return 0
    try:
        updates = get_updates(token, http=http)
    except TelegramError as exc:
        print(f"::warning file=telegram_bot.py::Could not read Telegram commands: {exc}")
        return 0

    commands, ignored, last_id = commands_from_updates(updates, chat_id)
    if ignored:
        print(f"Ignored {ignored} command(s) from other chats.")
    for _update_id, name, args in commands:
        try:
            reply = handle_command(name, args, ctx)
        except Exception as exc:  # one bad command should not block the rest
            reply = f"/{name} failed ({type(exc).__name__})."
        send_message(token, chat_id, reply, http=http)
    # Logs of this public repo are public: print only the command names.
    if commands:
        print("Answered: " + ", ".join(f"/{name}" for _, name, _ in commands))

    if last_id is not None:
        try:
            mark_read(token, last_id, http=http)
        except TelegramError as exc:
            print(f"::warning file=telegram_bot.py::Could not mark commands read: {exc}")
    return len(commands)


# --- entry point (Telegram commands workflow) -----------------------------------

def build_context_from_env():
    """Clients from environment variables. Imported lazily so tests need no keys."""
    from dotenv import load_dotenv
    from risk_rules import DEFAULT_STOP_LOSS_PCT, DEFAULT_TAKE_PROFIT_PCT, parse_stock_settings

    load_dotenv()
    supabase_client = None
    if os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_KEY"):
        from supabase import create_client
        supabase_client = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))

    trading_client = None
    if os.getenv("ALPACA_API_KEY") and os.getenv("ALPACA_SECRET_KEY"):
        from alpaca.trading.client import TradingClient
        trading_client = TradingClient(os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY"),
                                       paper=True)

    def load_settings():
        if not supabase_client:
            return {}
        rows = supabase_client.table("stock_settings").select("*").order("symbol").execute().data
        return parse_stock_settings(rows)[0]

    return CommandContext(ControlStore(supabase_client), trading_client, load_settings,
                          (DEFAULT_TAKE_PROFIT_PCT, DEFAULT_STOP_LOSS_PCT))


if __name__ == "__main__":
    import sys
    from dotenv import load_dotenv

    load_dotenv()
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if "--register-commands" in sys.argv:
        register_commands(token)
        print("Command menu registered with Telegram.")
    else:
        handled = process_commands(token, chat_id, build_context_from_env())
        print(f"Handled {handled} command(s).")
