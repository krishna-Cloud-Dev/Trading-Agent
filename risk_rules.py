"""Deterministic trading and risk rules for the paper-trading bot.

Everything here is plain Python with no network calls, so it can be tested.
Gemini's answer is treated as advice: it can veto a BUY (or, when the trend
is unknown, ask for a protective SELL), but it can never make the bot buy
when these rules say no.

The live rule is the trend rule that backtested best (backtest_strategy.py,
trend_20_over_50_trailing): own a stock while its 20-day average is above
its 50-day average, sell when it drops to or below it, and protect every
position with a 15% trailing stop. After a trailing stop sells a stock, the
bot waits for the 20-day average to dip to or below the 50-day before it
buys that stock again, so it does not buy straight back into the same move.

The ML up-probability thresholds below are the old buy/sell rule. They are
kept for the backtest's comparison and the ML report, but no longer decide
live trades.
"""

import math
import re
from datetime import date, datetime

# Old ML rule (backtest comparison only, see the module docstring).
BUY_MIN_PROBABILITY = 55.0   # ML 5-day up probability (%) needed to buy
SELL_MAX_PROBABILITY = 45.0  # at or below this the old rules said sell
RSI_OVERBOUGHT = 70.0        # old rule: no new buys at or above this RSI

TRAILING_STOP_PCT = 15.0     # sell once the price falls this far below its high since buying
TRAILING_STOP_RANGE = (1.0, 50.0)

DEFAULT_TAKE_PROFIT_PCT = 10.0
DEFAULT_STOP_LOSS_PCT = 5.0
# Old bracket exits, still used by the backtest's bracket strategies and kept
# in the Supabase settings table. Same bounds as the Streamlit settings page.
TAKE_PROFIT_RANGE = (1.0, 100.0)
STOP_LOSS_RANGE = (1.0, 50.0)

# Raised from 5% / 5% / 20% (Dec 2026): at 20% in total the bot averaged only
# 12-15% invested and earned about 4% a year in the backtest. With the default
# four stocks, 20% each lets every stock in an uptrend be held at full size,
# and 80% in total keeps a fifth of the account in cash.
MAX_SYMBOL_FRACTION = 0.20     # max share of equity in one new symbol
MAX_CASH_FRACTION = 0.95       # max share of cash spent on one buy (never borrow on margin)
MAX_PORTFOLIO_FRACTION = 0.80  # max total invested + pending buys
MAX_DAILY_LOSS_PCT = 3.0       # no new buys once equity is down this much today

SYMBOL_PATTERN = re.compile(r"[A-Z][A-Z0-9.-]{0,9}")


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _as_date(value):
    """A date (datetimes lose their time), or None."""
    if isinstance(value, datetime):
        return value.date()
    return value if isinstance(value, date) else None


def trend_signal(fast_average, slow_average):
    """BUY while the 20-day average is above the 50-day, SELL once it is not.

    HOLD when either average is missing or not a number.
    """
    if not (_is_number(fast_average) and _is_number(slow_average)):
        return "HOLD"
    return "BUY" if fast_average > slow_average else "SELL"


def rule_signal(market_report):
    """Return BUY, SELL or HOLD from the 20/50-day trend alone."""
    return trend_signal(market_report.get("fast_average"), market_report.get("slow_average"))


def waiting_for_new_trend(last_trailing_stop_date, last_trend_down_date):
    """True if a trailing stop sold the stock and the trend has not reset since.

    The trend resets when the 20-day average is at or below the 50-day on the
    day of the stop or later. Both arguments are dates or None.
    """
    stop_date, trend_down_date = _as_date(last_trailing_stop_date), _as_date(last_trend_down_date)
    if stop_date is None:
        return False
    if trend_down_date is None:
        return True
    return trend_down_date < stop_date


def final_action(llm_action, llm_risk_level, market_report, wait_for_new_trend=False):
    """Combine the rules with Gemini's advice.

    Returns (action, note). note explains any override, or is None.
    While the trend is up, the trailing stop is the only early exit: Gemini
    can veto a new buy but not sell a position the trend still supports.
    """
    llm_action = (llm_action or "").upper()
    llm_risk_level = (llm_risk_level or "").upper()
    rule = rule_signal(market_report)

    if rule == "SELL":
        return "SELL", None if llm_action == "SELL" else "Rules require SELL (20-day average at or below the 50-day)"
    if rule == "BUY":
        if wait_for_new_trend:
            return "HOLD", ("BLOCKED: a trailing stop sold this stock; waiting for the 20-day average "
                            "to dip to the 50-day before buying again")
        if llm_action != "BUY":
            return "HOLD", f"Gemini did not confirm BUY (said {llm_action or 'nothing'})"
        if llm_risk_level == "HIGH":
            return "HOLD", "BLOCKED: Risk Manager stopped HIGH risk trade"
        return "BUY", None
    # Trend unknown (missing averages): Gemini may only de-risk, never open a position.
    if llm_action == "SELL":
        return "SELL", "Protective SELL requested by Gemini"
    if llm_action == "BUY":
        return "HOLD", "BLOCKED: Gemini BUY does not meet the rules"
    return "HOLD", None


def validate_trailing_stop(trail_pct):
    """Return the trailing stop % as a float, or raise ValueError if out of range."""
    try:
        trail = float(trail_pct)
    except (TypeError, ValueError):
        raise ValueError(f"Trailing stop must be a number, got {trail_pct!r}")
    if not (math.isfinite(trail) and TRAILING_STOP_RANGE[0] <= trail <= TRAILING_STOP_RANGE[1]):
        raise ValueError(f"Trailing stop {trail}% outside {TRAILING_STOP_RANGE}")
    return trail


def calculate_shares_to_buy(price, cash, equity, held_value, pending_buy_value=0.0,
                            has_unpriced_pending_buy=False):
    """Whole shares to buy within the per-symbol, cash and portfolio caps."""
    if has_unpriced_pending_buy:
        return 0
    if not all(_is_number(v) for v in (price, cash, equity, held_value, pending_buy_value)):
        return 0
    if price <= 0 or cash <= 0 or equity <= 0:
        return 0
    portfolio_room = equity * MAX_PORTFOLIO_FRACTION - held_value - pending_buy_value
    max_spend = min(cash * MAX_CASH_FRACTION, portfolio_room, equity * MAX_SYMBOL_FRACTION)
    if max_spend <= 0:
        return 0
    return int(max_spend // price)


def daily_loss_exceeded(equity, last_equity, max_loss_pct=MAX_DAILY_LOSS_PCT):
    """True if today's equity drop is at or beyond the limit (or data is bad).

    Fails safe: unreadable account numbers count as exceeded, so no buys.
    """
    if not (_is_number(equity) and _is_number(last_equity)) or last_equity <= 0:
        return True
    return (last_equity - equity) / last_equity * 100 >= max_loss_pct


def bracket_prices(price, take_profit_pct, stop_loss_pct):
    """Return (take_profit_price, stop_loss_price), rounded to cents."""
    take_profit_pct, stop_loss_pct = validate_stock_setting(take_profit_pct, stop_loss_pct)
    if not _is_number(price) or price <= 0:
        raise ValueError(f"Invalid price: {price!r}")
    take_profit = round(price * (1 + take_profit_pct / 100), 2)
    stop_loss = round(price * (1 - stop_loss_pct / 100), 2)
    if not (take_profit > price > stop_loss > 0):
        raise ValueError(f"Bracket prices invalid for price {price}: TP {take_profit}, SL {stop_loss}")
    return take_profit, stop_loss


def validate_stock_setting(take_profit_pct, stop_loss_pct):
    """Return floats if both percentages are in range, else raise ValueError."""
    try:
        tp = float(take_profit_pct)
        sl = float(stop_loss_pct)
    except (TypeError, ValueError):
        raise ValueError(f"TP/SL must be numbers, got {take_profit_pct!r}, {stop_loss_pct!r}")
    if not (math.isfinite(tp) and TAKE_PROFIT_RANGE[0] <= tp <= TAKE_PROFIT_RANGE[1]):
        raise ValueError(f"Take-profit {tp}% outside {TAKE_PROFIT_RANGE}")
    if not (math.isfinite(sl) and STOP_LOSS_RANGE[0] <= sl <= STOP_LOSS_RANGE[1]):
        raise ValueError(f"Stop-loss {sl}% outside {STOP_LOSS_RANGE}")
    return tp, sl


def is_valid_symbol(symbol):
    return isinstance(symbol, str) and bool(SYMBOL_PATTERN.fullmatch(symbol))


def parse_stock_settings(rows):
    """Turn Supabase rows into {SYMBOL: (tp, sl)}.

    Returns (settings, problems). Rows with a bad symbol or out-of-range
    values are left out, so the bot does not trade them.
    """
    settings, problems = {}, []
    for row in rows or []:
        symbol = str(row.get("symbol") or "").upper().strip()
        if not is_valid_symbol(symbol):
            problems.append(f"invalid symbol {row.get('symbol')!r}")
            continue
        try:
            settings[symbol] = validate_stock_setting(row.get("take_profit_pct"), row.get("stop_loss_pct"))
        except ValueError as exc:
            problems.append(f"{symbol}: {exc}")
    return settings, problems
