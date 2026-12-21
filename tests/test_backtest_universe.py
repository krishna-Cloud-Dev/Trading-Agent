import numpy
import pandas

import backtest_strategy as bt
import backtest_universe as bu


def indicators(closes, start="2019-01-01"):
    closes = numpy.asarray(closes, dtype=float)
    data = pandas.DataFrame({"Open": closes, "High": closes, "Low": closes, "Close": closes},
                            index=pandas.bdate_range(start, periods=len(closes)))
    data["Fast_Average"] = data["Close"].rolling(20).mean()
    data["Slow_Average"] = data["Close"].rolling(50).mean()
    data["Relative_Strength_Index"] = 50.0
    return data.dropna()


def test_signals_have_the_columns_the_simulation_needs_and_trade_the_live_rule():
    signals = bu.signals_from_indicators(indicators(numpy.linspace(100, 200, 300)))
    equity, trades = bt.run_backtest({"UP": signals}, bt.LIVE_STRATEGY)
    assert len(trades) == 1 and trades.iloc[0]["exit_reason"] == "still_open"
    assert equity.iloc[-1] > bt.STARTING_CASH


def test_window_and_coverage():
    signals = bu.signals_from_indicators(indicators(numpy.linspace(100, 200, 300)))
    windowed = bu.in_window(signals, "2019-06-03")
    assert windowed.index[0] >= pandas.Timestamp("2019-06-03")
    assert bu.covers(windowed, pandas.Timestamp("2019-06-03"), windowed.index[-1])
    assert not bu.covers(windowed, pandas.Timestamp("2019-01-01"), windowed.index[-1])


def test_rule_limits_damage_on_a_falling_stock_and_reports_each_stock():
    rise = numpy.concatenate([numpy.linspace(100, 150, 150), numpy.linspace(150, 60, 150)])
    universe = {
        "UP": bu.signals_from_indicators(indicators(numpy.linspace(100, 200, 300))),
        "CRASH": bu.signals_from_indicators(indicators(rise)),
    }
    table = bu.per_stock_results(universe, 15.0)
    assert set(table.index) == {"UP", "CRASH"}
    crash = table.loc["CRASH"]
    assert crash["rule_drop"] > crash["hold_drop"]  # the trailing stop got out earlier
    samples = bu.random_watchlists(universe, 2, 3, seed=1, trailing_stop_pct=15.0)
    assert len(samples) == 3 and {"rule_yr", "hold80_yr"} <= set(samples.columns)


def test_ranking_gives_cash_to_the_strongest_trend_first():
    # Five stocks in an uptrend, 20% each, 80% in total: only four fit.
    weak = bu.signals_from_indicators(indicators(numpy.linspace(100, 120, 300)))
    strong = bu.signals_from_indicators(indicators(numpy.linspace(100, 300, 300)))
    stocks = {f"WEAK{n}": weak for n in range(4)}
    stocks["STRONG"] = strong  # listed last
    _, listed = bt.run_backtest(stocks, bt.LIVE_STRATEGY)
    _, ranked = bt.run_backtest(stocks, bt.LIVE_STRATEGY, rank_by="Trend_Gap")
    cost = lambda trades: float((trades.shares * trades.entry_price)[trades.symbol == "STRONG"].sum())
    assert cost(listed) < 1_000      # only the scraps left under the 80% cap
    assert cost(ranked) > 19_000     # a full 20% position
    _, top1 = bt.run_backtest(stocks, bt.LIVE_STRATEGY, rank_by="Trend_Gap", rank_top=1)
    assert set(top1.symbol) == {"STRONG"}
    _, small = bt.run_backtest(stocks, bt.LIVE_STRATEGY, symbol_fraction=0.10)
    assert len(set(small.symbol)) == 5  # 10% each: all five fit
