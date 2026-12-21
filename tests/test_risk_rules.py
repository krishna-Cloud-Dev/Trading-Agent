import math
import os
import sys
from datetime import date, datetime

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from risk_rules import (  # noqa: E402
    TRAILING_STOP_PCT,
    bracket_prices,
    calculate_shares_to_buy,
    daily_loss_exceeded,
    final_action,
    parse_stock_settings,
    rule_signal,
    trend_signal,
    validate_stock_setting,
    validate_trailing_stop,
    waiting_for_new_trend,
)


def report(fast=110.0, slow=100.0):
    return {"fast_average": fast, "slow_average": slow}


UP, DOWN = report(110.0, 100.0), report(95.0, 100.0)


# --- rule_signal: the 20/50-day trend ------------------------------------------

@pytest.mark.parametrize("fast, slow, expected", [
    (100.01, 100.0, "BUY"),
    (100.0, 100.0, "SELL"),    # at the 50-day counts as a break
    (90.0, 100.0, "SELL"),
    (float("nan"), 100.0, "HOLD"),
    (None, 100.0, "HOLD"),
    (110.0, None, "HOLD"),
    ("110", 100.0, "HOLD"),
])
def test_rule_signal(fast, slow, expected):
    assert rule_signal(report(fast, slow)) == expected
    assert trend_signal(fast, slow) == expected


def test_ml_probability_no_longer_decides():
    # A low ML probability or high RSI does not sell or block a buy.
    up = {**UP, "ml_up_probability": 10.0, "relative_strength_index": 90.0, "ml_beats_baseline": False}
    assert rule_signal(up) == "BUY"
    assert final_action("BUY", "LOW", up) == ("BUY", None)


# --- final_action: Gemini can veto buys, never force one ---------------------

def test_buy_needs_both_trend_and_gemini():
    assert final_action("BUY", "MEDIUM", UP) == ("BUY", None)
    action, note = final_action("HOLD", "LOW", UP)
    assert action == "HOLD" and "did not confirm" in note


def test_gemini_buy_ignored_in_a_downtrend():
    action, note = final_action("BUY", "LOW", DOWN)
    assert action == "SELL" and "20-day" in note


def test_high_risk_buy_blocked():
    action, note = final_action("BUY", "HIGH", UP)
    assert action == "HOLD" and note.startswith("BLOCKED")


def test_gemini_cannot_sell_while_the_trend_is_up():
    # The trailing stop is the only early exit; a held stock stays held.
    action, _ = final_action("SELL", "HIGH", UP)
    assert action == "HOLD"


def test_trend_break_sells_even_if_gemini_holds():
    action, note = final_action("HOLD", "LOW", DOWN)
    assert action == "SELL" and note
    assert final_action("SELL", "LOW", DOWN) == ("SELL", None)


def test_unknown_trend_allows_only_a_protective_sell():
    unknown = report(None, 100.0)
    action, note = final_action("SELL", "HIGH", unknown)
    assert action == "SELL" and "Protective" in note
    action, note = final_action("BUY", "LOW", unknown)
    assert action == "HOLD" and note.startswith("BLOCKED")
    assert final_action("HOLD", "LOW", unknown) == ("HOLD", None)


def test_lowercase_and_missing_llm_values():
    assert final_action("buy", "low", UP) == ("BUY", None)
    assert final_action(None, None, UP)[0] == "HOLD"


def test_no_rebuy_after_a_trailing_stop_until_the_trend_resets():
    action, note = final_action("BUY", "LOW", UP, wait_for_new_trend=True)
    assert action == "HOLD" and note.startswith("BLOCKED") and "trailing stop" in note
    # Waiting never blocks a sell.
    assert final_action("HOLD", "LOW", DOWN, wait_for_new_trend=True)[0] == "SELL"


@pytest.mark.parametrize("stop_date, trend_down_date, expected", [
    (None, None, False),                                # never trailing-stopped
    (date(2026, 12, 10), None, True),                   # trend never broke
    (date(2026, 12, 10), date(2026, 12, 1), True),      # broke before the stop only
    (date(2026, 12, 10), date(2026, 12, 10), False),    # broke the same day
    (date(2026, 12, 10), date(2026, 12, 15), False),    # broke after: fresh cross allowed
    (datetime(2026, 12, 10, 15, 0), date(2026, 12, 15), False),
    ("2026-12-10", date(2026, 12, 15), False),          # unreadable stop date counts as none
])
def test_waiting_for_new_trend(stop_date, trend_down_date, expected):
    assert waiting_for_new_trend(stop_date, trend_down_date) is expected


@pytest.mark.parametrize("value", [0, 0.5, 51, "abc", None, math.inf])
def test_validate_trailing_stop_rejects(value):
    with pytest.raises(ValueError):
        validate_trailing_stop(value)


def test_default_trailing_stop_is_valid():
    assert validate_trailing_stop(TRAILING_STOP_PCT) == 15.0


# --- position sizing ---------------------------------------------------------

def test_shares_capped_at_20_percent_per_stock():
    # equity 100k, cash 100k -> max spend 20k -> 200 shares at $100
    assert calculate_shares_to_buy(100.0, 100_000, 100_000, 0.0) == 200


def test_cash_cap_applies_when_cash_is_low():
    # 95% of 10k cash = 9.5k -> 95 shares; never more than the cash on hand
    assert calculate_shares_to_buy(100.0, 10_000, 100_000, 0.0) == 95


def test_portfolio_cap_80_percent():
    # 80k room - 78k held - 1k pending = 1k -> 10 shares
    assert calculate_shares_to_buy(100.0, 100_000, 100_000, 78_000, 1_000) == 10
    assert calculate_shares_to_buy(100.0, 100_000, 100_000, 80_000) == 0
    assert calculate_shares_to_buy(100.0, 100_000, 100_000, 85_000) == 0


def test_unpriced_pending_buy_blocks():
    assert calculate_shares_to_buy(100.0, 100_000, 100_000, 0.0, 0.0, True) == 0


@pytest.mark.parametrize("price, cash, equity", [
    (0.0, 1000, 1000), (-5.0, 1000, 1000), (float("nan"), 1000, 1000),
    (10.0, 0, 1000), (10.0, -100, 1000), (10.0, 1000, 0), (None, 1000, 1000),
])
def test_bad_inputs_buy_nothing(price, cash, equity):
    assert calculate_shares_to_buy(price, cash, equity, 0.0) == 0


def test_price_above_budget_buys_nothing():
    assert calculate_shares_to_buy(30_000.0, 100_000, 100_000, 0.0) == 0


# --- bracket prices and settings ----------------------------------------------

def test_bracket_prices():
    assert bracket_prices(100.0, 10.0, 5.0) == (110.0, 95.0)


def test_bracket_prices_rejects_bad_settings():
    with pytest.raises(ValueError):
        bracket_prices(100.0, 0.0, 5.0)
    with pytest.raises(ValueError):
        bracket_prices(100.0, 10.0, -5.0)
    with pytest.raises(ValueError):
        bracket_prices(0.0, 10.0, 5.0)


def test_bracket_rejects_penny_price_where_rounding_collapses():
    # 1% of $0.10 rounds to the same cent, so the bracket would be invalid.
    with pytest.raises(ValueError):
        bracket_prices(0.10, 1.0, 1.0)


@pytest.mark.parametrize("tp, sl", [
    (0.5, 5), (101, 5), (10, 0.5), (10, 51), ("abc", 5), (None, 5), (math.inf, 5), (10, math.nan),
])
def test_validate_stock_setting_rejects(tp, sl):
    with pytest.raises(ValueError):
        validate_stock_setting(tp, sl)


def test_validate_stock_setting_accepts_strings_from_db():
    assert validate_stock_setting("12.5", "4") == (12.5, 4.0)


def test_parse_stock_settings_skips_bad_rows():
    rows = [
        {"symbol": "aapl", "take_profit_pct": 10, "stop_loss_pct": 5},
        {"symbol": "MSFT", "take_profit_pct": 0, "stop_loss_pct": 5},
        {"symbol": "DROP TABLE", "take_profit_pct": 10, "stop_loss_pct": 5},
        {"take_profit_pct": 10, "stop_loss_pct": 5},
        {"symbol": "BRK.B", "take_profit_pct": 8, "stop_loss_pct": 3},
    ]
    settings, problems = parse_stock_settings(rows)
    assert settings == {"AAPL": (10.0, 5.0), "BRK.B": (8.0, 3.0)}
    assert len(problems) == 3


def test_parse_stock_settings_empty():
    assert parse_stock_settings(None) == ({}, [])


# --- daily loss stop -----------------------------------------------------------

@pytest.mark.parametrize("equity, last_equity, expected", [
    (100_000, 100_000, False),
    (98_000, 100_000, False),   # -2%
    (97_000, 100_000, True),    # -3% hits the limit
    (90_000, 100_000, True),
    (105_000, 100_000, False),  # up day
    (100_000, 0, True),         # bad data fails safe
    (float("nan"), 100_000, True),
])
def test_daily_loss_exceeded(equity, last_equity, expected):
    assert daily_loss_exceeded(equity, last_equity) is expected
