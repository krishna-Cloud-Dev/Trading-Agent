import numpy
import pandas
import pytest

import backtest_strategy as bt
import risk_rules


def bars(closes, opens=None, highs=None, lows=None, prob=60.0, rsi=50.0, trusted=True,
         fast=110.0, slow=100.0):
    """Hand-made signal rows in the shape prepare_signals returns.

    By default the 20-day average (fast) is above the 50-day (slow): an uptrend.
    """
    n = len(closes)
    closes = numpy.asarray(closes, dtype=float)
    data = pandas.DataFrame({
        "Open": closes if opens is None else opens,
        "High": closes if highs is None else highs,
        "Low": closes if lows is None else lows,
        "Close": closes,
        "Fast_Average": fast,
        "Slow_Average": slow,
        "RSI": rsi,
        "Up_Probability": prob,
        "ML_Trusted": trusted,
    }, index=pandas.bdate_range("2024-01-01", periods=n))
    return data


def test_buy_fills_next_open_and_take_profit_closes_trade():
    # Day 0 signal BUY at close 100 -> TP 110 / SL 95; day 1 opens 100, day 2 high 111.
    data = bars([100, 100, 105, 105], highs=[100, 101, 111, 106], lows=[100, 99, 100, 104])
    equity, trades = bt.run_backtest({"AAA": data}, "bot_without_ml_gate", slippage=0)
    first = trades.iloc[0]
    assert first["entry_date"] == data.index[1]
    assert first["entry_price"] == 100
    assert first["exit_reason"] == "take_profit"
    assert first["exit_price"] == pytest.approx(110)
    # Sizing follows the bot: 20% of $100k -> $20,000 -> 200 shares at $100.
    assert first["shares"] == 200
    assert first["profit"] == pytest.approx(2000)


def test_stop_loss_wins_when_both_levels_hit_same_day_and_gaps_fill_at_open():
    data = bars([100, 100, 100], highs=[100, 100, 120], lows=[100, 100, 80])
    _, trades = bt.run_backtest({"AAA": data}, "brackets_only", slippage=0)
    assert trades.iloc[0]["exit_reason"] == "stop_loss"
    assert trades.iloc[0]["exit_price"] == pytest.approx(95)

    gap = bars([100, 100, 90], opens=[100, 100, 90], highs=[100, 100, 91], lows=[100, 100, 89])
    _, trades = bt.run_backtest({"AAA": gap}, "brackets_only", slippage=0)
    assert trades.iloc[0]["exit_price"] == pytest.approx(90)  # gapped below the 95 stop


def test_ml_gate_blocks_buys_when_model_not_trusted():
    data = bars([100] * 10, trusted=False)
    _, gated = bt.run_backtest({"AAA": data}, "bot_with_ml_gate")
    _, ungated = bt.run_backtest({"AAA": data}, "bot_without_ml_gate")
    assert len(gated) == 0
    assert len(ungated) == 1


def test_sell_signal_exits_at_next_open():
    probs = [60, 60, 40, 40, 40]
    data = bars([100, 100, 101, 102, 103], prob=probs)
    _, trades = bt.run_backtest({"AAA": data}, "bot_without_ml_gate", slippage=0)
    assert trades.iloc[0]["exit_reason"] == "sell_signal"
    assert trades.iloc[0]["exit_date"] == data.index[3]
    assert trades.iloc[0]["exit_price"] == 102


def test_rsi_overbought_blocks_buys():
    data = bars([100] * 5, rsi=75.0)
    for strategy in bt.BRACKET_STRATEGIES:
        _, trades = bt.run_backtest({"AAA": data}, strategy)
        assert len(trades) == 0


def test_total_invested_stays_within_bot_cap():
    rng = numpy.random.default_rng(1)
    symbols = {}
    for k in range(8):  # more stocks than the 80% cap can hold at 20% each
        closes = 100 * numpy.exp(numpy.cumsum(rng.normal(0.001, 0.01, 300)))
        symbols[f"S{k}"] = bars(closes)
    equity, trades = bt.run_backtest(symbols, "brackets_only")
    invested = equity.attrs["invested_fraction"]
    # Small overshoot allowed for price moves after buying.
    assert invested.max() <= risk_rules.MAX_PORTFOLIO_FRACTION + 0.03
    assert len(trades) > 0


def test_buy_and_hold_twenty_percent_moves_a_fifth_as_much():
    data = bars([100, 120, 150])
    full = bt.buy_and_hold({"AAA": data}, 1.0, slippage=0)
    fifth = bt.buy_and_hold({"AAA": data}, 0.2, slippage=0)
    assert full.iloc[-1] == pytest.approx(150_000)
    assert fifth.iloc[-1] == pytest.approx(80_000 + 30_000)


def test_point_in_time_trust_uses_only_earlier_folds():
    # Model perfect in folds 1-4, then the answers flip: fold 5 is still
    # trusted (judged on 1-4), fold 1-4 are not (too few earlier folds).
    index = pandas.bdate_range("2024-01-01", periods=60 * 6)
    target = numpy.tile([1, 0], len(index) // 2)
    fold = numpy.repeat(numpy.arange(1, 7), 60)
    prob = numpy.where(target == 1, 0.9, 0.1)
    predictions = pandas.DataFrame({"Fold": fold, "Target": target, "Up_Probability": prob}, index=index)
    trust = bt.point_in_time_trust(predictions)
    assert [trust[f] for f in range(1, 5)] == [False] * 4
    assert trust[5] is True


def test_prepare_signals_is_out_of_sample_and_runs_end_to_end():
    rng = numpy.random.default_rng(0)
    n = 900
    close = 100 * numpy.exp(numpy.cumsum(rng.normal(0.0005, 0.015, n)))
    data = pandas.DataFrame({"Close": close}, index=pandas.bdate_range("2020-01-01", periods=n))
    data["Open"] = data["Close"].shift(1).fillna(data["Close"])
    data["High"] = data[["Open", "Close"]].max(axis=1) * 1.005
    data["Low"] = data[["Open", "Close"]].min(axis=1) * 0.995
    data["Fast_Average"] = data["Close"].rolling(20).mean()
    data["Slow_Average"] = data["Close"].rolling(50).mean()
    data["Relative_Strength_Index"] = 50.0 + rng.normal(0, 10, n)
    data = data.dropna()

    signals = bt.prepare_signals(data)
    # First tested day comes after ~2 years of training rows.
    assert len(signals) < len(data) - 500
    assert signals["Up_Probability"].between(0, 100).all()
    summaries, _ = bt.run_all({"AAA": signals}, 10.0, 5.0)
    assert set(summaries) == set(bt.STRATEGIES) | {"buy_and_hold_100", "buy_and_hold_80"}
    print(bt.format_table(summaries))


# ---------- Longer-holding (trend) rules ----------------------------------

def test_trend_rule_holds_through_gains_and_dips_until_the_cross_down():
    # Up 30% and a 7% dip on the way: brackets would have closed it, the trend rule holds.
    closes = [100, 100, 110, 130, 121, 125, 125, 125]
    fast = [110, 110, 110, 110, 110, 110, 90, 90]  # 20-day drops below 50-day on day 6
    data = bars(closes, fast=fast)
    _, trades = bt.run_backtest({"AAA": data}, "trend_20_over_50", slippage=0)
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["entry_date"] == data.index[1]
    assert trade["exit_reason"] == "sell_signal"
    assert trade["exit_date"] == data.index[7]  # decided at day 6 close, filled day 7 open
    assert trade["days_held"] == 6

    _, bracket_trades = bt.run_backtest({"AAA": data}, "brackets_only", slippage=0)
    assert bracket_trades.iloc[0]["exit_reason"] == "take_profit"


def test_trend_rule_never_buys_in_a_downtrend_or_without_averages():
    down = bars([100] * 6, fast=90.0)
    missing = bars([100] * 6, fast=numpy.nan)
    for strategy in bt.TREND_STRATEGIES:
        for data in (down, missing):
            _, trades = bt.run_backtest({"AAA": data}, strategy)
            assert len(trades) == 0, strategy


def test_trend_rule_ignores_rsi_and_uses_the_bot_sizing_caps():
    data = bars([100] * 5, rsi=80.0)
    _, trades = bt.run_backtest({"AAA": data}, "trend_20_over_50", slippage=0)
    assert trades.iloc[0]["shares"] == 200  # 20% of $100k at $100, same cap as the bot
    assert trades.iloc[0]["exit_reason"] == "still_open"


def test_trailing_stop_sells_below_peak_and_waits_for_a_fresh_cross():
    closes = [100, 100, 120, 101, 101, 101, 101, 101, 101]
    #          buy  fill  peak  -15.8% -> sell at day 4 open, trend still up, no re-buy
    fast = [110, 110, 110, 110, 110, 110, 90, 110, 110]  # breaks on day 6, back up on day 7
    data = bars(closes, fast=fast)
    _, trades = bt.run_backtest({"AAA": data}, "trend_20_over_50_trailing", slippage=0,
                                trailing_stop_pct=15.0)
    assert list(trades["exit_reason"]) == ["trailing_stop", "still_open"]
    assert trades.iloc[0]["exit_date"] == data.index[4]
    assert trades.iloc[1]["entry_date"] == data.index[8]  # re-bought after the new cross on day 7

    _, plain = bt.run_backtest({"AAA": data}, "trend_20_over_50", slippage=0)
    assert plain.iloc[0]["exit_reason"] == "sell_signal"  # no trailing stop: held to the cross down


def test_trailing_stop_must_be_a_sensible_percentage():
    with pytest.raises(ValueError):
        bt.run_backtest({"AAA": bars([100] * 3)}, "trend_20_over_50_trailing", trailing_stop_pct=0)


def test_trend_with_ml_needs_the_probability_to_buy_but_not_to_hold():
    probs = [50, 60, 40, 40, 40]
    data = bars([100] * 5, prob=probs)
    _, trades = bt.run_backtest({"AAA": data}, "trend_20_over_50_ml", slippage=0)
    assert len(trades) == 1
    assert trades.iloc[0]["entry_date"] == data.index[2]   # day 1 had 60%
    assert trades.iloc[0]["exit_reason"] == "still_open"   # low ML probability alone does not sell


def test_close_over_50_sells_when_the_close_drops_below_the_50_day():
    data = bars([105, 105, 99, 99], slow=100.0)
    _, trades = bt.run_backtest({"AAA": data}, "close_over_50", slippage=0)
    assert trades.iloc[0]["exit_reason"] == "sell_signal"
    assert trades.iloc[0]["exit_date"] == data.index[3]


def test_equal_sizing_can_be_fully_invested_but_never_overspends():
    rng = numpy.random.default_rng(2)
    symbols = {f"S{k}": bars(100 * numpy.exp(numpy.cumsum(rng.normal(0.001, 0.01, 200))))
               for k in range(4)}
    equity, trades = bt.run_backtest(symbols, "trend_20_over_50", sizing="equal")
    invested = equity.attrs["invested_fraction"]
    assert invested.iloc[5:].min() > 0.9
    assert invested.max() <= 1.0
    capped, _ = bt.run_backtest(symbols, "trend_20_over_50")
    assert capped.attrs["invested_fraction"].max() <= risk_rules.MAX_PORTFOLIO_FRACTION + 0.03
    with pytest.raises(ValueError):
        bt.run_backtest(symbols, "trend_20_over_50", sizing="everything")


# ---------- The live rule: trend + Alpaca-style trailing stop ----------------

def test_intraday_trailing_stop_follows_daily_highs_and_sells_during_the_day():
    # Bought at the day-1 open of 100. Day 2's high of 130 raises the stop to
    # 110.50; day 3's low of 108 hits it, so it sells at 110.50 that day.
    closes = [100, 100, 125, 112, 112, 112]
    highs = [100, 100, 130, 125, 112, 112]
    lows = [100, 100, 118, 108, 112, 112]
    data = bars(closes, highs=highs, lows=lows)
    _, trades = bt.run_backtest({"AAA": data}, bt.LIVE_STRATEGY, slippage=0, trailing_stop_pct=15.0)
    first = trades.iloc[0]
    assert first["exit_reason"] == "trailing_stop"
    assert first["exit_date"] == data.index[3]
    assert first["exit_price"] == pytest.approx(110.5)
    assert len(trades) == 1  # trend never broke, so no re-buy


def test_intraday_trailing_stop_gap_fills_at_the_open_and_rebuys_after_a_new_cross():
    closes = [100, 100, 80, 80, 80, 80, 80]
    opens = [100, 100, 80, 80, 80, 80, 80]
    fast = [110, 110, 110, 110, 90, 110, 110]  # breaks on day 4, back up on day 5
    data = bars(closes, opens=opens, fast=fast)
    _, trades = bt.run_backtest({"AAA": data}, bt.LIVE_STRATEGY, slippage=0, trailing_stop_pct=15.0)
    assert list(trades["exit_reason"]) == ["trailing_stop", "still_open"]
    assert trades.iloc[0]["exit_price"] == pytest.approx(80)  # gapped below the 85 stop
    assert trades.iloc[1]["entry_date"] == data.index[6]


def test_live_strategy_uses_the_bots_trend_signal():
    row = {"Fast_Average": 101.0, "Slow_Average": 100.0, "Close": 100.0, "Up_Probability": 10.0, "RSI": 90.0}
    assert bt.strategy_signal(bt.LIVE_STRATEGY, row) == risk_rules.trend_signal(101.0, 100.0) == "BUY"
    row["Fast_Average"] = 100.0
    assert bt.strategy_signal(bt.LIVE_STRATEGY, row) == "SELL"
