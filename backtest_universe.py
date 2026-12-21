"""Test the live trading rule on a wide watchlist, not just four past winners.

The default watchlist (AAPL, MSFT, NVDA, GOOGL) was picked with hindsight:
all four were huge winners, which flatters any rule that holds them. This
script replays the live rule (backtest_strategy.LIVE_STRATEGY: 20/50-day
trend plus a 15% intraday trailing stop, the bot's 20% / 80% caps) on a
universe chosen as it stood BEFORE the test: the ~50 largest US stocks at
the end of 2015, winners and laggards alike (GE, IBM, Intel, Exxon, AT&T,
Walgreens, ...). Stocks Yahoo no longer has (bought out or delisted, such as
Celgene or Allergan) are reported and left out, so some survivorship bias
remains.

Reports:
1. Whole universe, bot caps. With 50 stocks and 20% per stock the bot can
   hold only about 4 at a time, chosen by watchlist order on the day, so the
   rule runs on several random orders of the list.
2. Whole universe, fully invested (each stock up to 1/N of the account).
3. Each stock on its own, fully invested: the rule versus buying and
   holding that stock. How often does the rule win, and does it limit the
   damage on the losers?
4. Random 4-stock watchlists at the bot's caps, versus buying and holding
   the same four at 80% invested (MAX_PORTFOLIO_FRACTION).
5. Ranking: the live rule on the whole universe, but each day new buys go
   to the strongest trends first (RANK_SCORES), optionally only within the
   day's top 10, and with smaller per-stock caps so more stocks fit.
Benchmarks: equal-weight buy-and-hold of the universe, and SPY.

No ML here: the rules tested do not use it, so no model is trained.
Run: python backtest_universe.py --period 10y --start 2019-03-01
"""

import argparse
import math
import random

import pandas

import risk_rules
from backtest_strategy import (
    LIVE_STRATEGY,
    STARTING_CASH,
    buy_and_hold,
    format_table,
    run_backtest,
    summarize,
)

# The ~50 largest US-listed companies by market value at the end of 2015,
# the list a person would have picked before this backtest's window.
# Yahoo symbols (BRK-B for Berkshire, META for the old FB).
UNIVERSE_2015 = [
    "AAPL", "GOOGL", "MSFT", "BRK-B", "XOM", "AMZN", "META", "GE", "JNJ", "WFC",
    "JPM", "PG", "T", "VZ", "PFE", "KO", "WMT", "CVX", "ORCL", "DIS",
    "INTC", "MRK", "HD", "CMCSA", "GILD", "V", "PEP", "IBM", "CSCO", "BAC",
    "C", "AMGN", "PM", "MO", "MA", "UNH", "MDT", "CVS", "MCD", "BMY",
    "ABBV", "SLB", "BA", "QCOM", "UPS", "KHC", "SBUX", "NKE", "MMM", "UNP",
    "LLY", "HON", "WBA", "CELG", "AGN", "NVDA",
]
BOT_WATCHLIST = ["AAPL", "MSFT", "NVDA", "GOOGL"]
BENCHMARK = "SPY"
STRATEGIES = [LIVE_STRATEGY, "brackets_only"]
SHORT_NAMES = {LIVE_STRATEGY: "live_rule", "brackets_only": "brackets_only"}


# Trend-strength scores for ranking buys (report 5). Each uses only closes
# up to that day; higher is stronger.
RANK_SCORES = {
    "Trend_Gap": "how far the 20-day average is above the 50-day",
    "Momentum_6m": "6-month price change",
    "Momentum_12_1": "12-month change, leaving out the last month",
    "Momentum_6m_Risk": "6-month change divided by its volatility",
}


SCORE_LABELS = {"Trend_Gap": "gap", "Momentum_6m": "mom6", "Momentum_12_1": "mom12-1",
                "Momentum_6m_Risk": "mom6/vol"}


def signals_from_indicators(stock_data):
    """The columns run_backtest needs, plus the RANK_SCORES columns.

    Call this on the full history, before in_window, so the 6- and 12-month
    scores already have their lookback on the first test day.
    """
    signals = stock_data[["Open", "High", "Low", "Close", "Fast_Average", "Slow_Average"]].copy()
    signals["RSI"] = stock_data["Relative_Strength_Index"]
    close = signals["Close"]
    signals["Trend_Gap"] = signals["Fast_Average"] / signals["Slow_Average"] - 1
    signals["Momentum_6m"] = close / close.shift(126) - 1
    signals["Momentum_12_1"] = close.shift(21) / close.shift(252) - 1
    volatility = close.pct_change().rolling(126).std() * math.sqrt(126)
    signals["Momentum_6m_Risk"] = signals["Momentum_6m"] / volatility
    return signals


def in_window(signals, start, end=None):
    signals = signals[signals.index >= pandas.Timestamp(start)]
    return signals if end is None else signals[signals.index <= pandas.Timestamp(end)]


def covers(signals, start, end, slack_days=10):
    """True if a stock has prices for (nearly) the whole window."""
    return (len(signals) > 0 and signals.index[0] <= start + pandas.Timedelta(days=slack_days)
            and signals.index[-1] >= end - pandas.Timedelta(days=slack_days))


def yearly(summary):
    return summary["yearly_return_pct"]


def per_stock_results(signals_by_symbol, trailing_stop_pct):
    """Rule vs buy-and-hold on each stock alone, fully invested. DataFrame by symbol."""
    rows = []
    for symbol, signals in signals_by_symbol.items():
        one = {symbol: signals}
        equity, trades = run_backtest(one, LIVE_STRATEGY, trailing_stop_pct=trailing_stop_pct, sizing="equal")
        rule = summarize(equity, trades)
        hold = summarize(buy_and_hold(one, 1.0))
        rows.append({
            "symbol": symbol,
            "rule_yr": yearly(rule), "rule_drop": rule["max_drawdown_pct"],
            "rule_invested": rule["avg_invested_pct"], "trades": rule["trades"],
            "hold_yr": yearly(hold), "hold_drop": hold["max_drawdown_pct"],
        })
    table = pandas.DataFrame(rows).set_index("symbol").sort_values("hold_yr")
    table["rule_minus_hold"] = table["rule_yr"] - table["hold_yr"]
    return table


def describe(values):
    values = pandas.Series(values)
    return (f"median {values.median():+.1f}, middle half {values.quantile(0.25):+.1f} to "
            f"{values.quantile(0.75):+.1f}, worst {values.min():+.1f}, best {values.max():+.1f}")


def random_watchlists(signals_by_symbol, size, samples, seed, trailing_stop_pct):
    """Live rule (bot caps) vs buy-and-hold 80% on random `size`-stock watchlists."""
    rng = random.Random(seed)
    symbols = sorted(signals_by_symbol)
    rows = []
    for _ in range(samples):
        picked = rng.sample(symbols, size)
        subset = {s: signals_by_symbol[s] for s in picked}
        equity, trades = run_backtest(subset, LIVE_STRATEGY, trailing_stop_pct=trailing_stop_pct)
        rule = summarize(equity, trades)
        hold = summarize(buy_and_hold(subset, risk_rules.MAX_PORTFOLIO_FRACTION))
        rows.append({"stocks": " ".join(picked), "rule_yr": yearly(rule), "rule_drop": rule["max_drawdown_pct"],
                     "hold80_yr": yearly(hold), "hold80_drop": hold["max_drawdown_pct"]})
    return pandas.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--symbols", nargs="+", default=UNIVERSE_2015)
    parser.add_argument("--period", default="12y",
                        help="Yahoo history; keep 1+ year before --start for the 12-month score")
    parser.add_argument("--start", default="2019-03-01",
                        help="First test day; the default matches backtest_strategy.py's window")
    parser.add_argument("--end", default=None)
    parser.add_argument("--trailing-stop", type=float, default=risk_rules.TRAILING_STOP_PCT)
    parser.add_argument("--orders", type=int, default=5, help="Random watchlist orders for report 1")
    parser.add_argument("--samples", type=int, default=200, help="Random 4-stock watchlists for report 4")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--csv", help="Write the per-stock table to this CSV file")
    parser.add_argument("--only-ranking", action="store_true", help="Skip reports 1-4")
    args = parser.parse_args(argv)

    from get_stock_data import get_stock_indicators  # needs network, so imported here

    raw = {}
    missing = []
    for symbol in dict.fromkeys(args.symbols + [BENCHMARK] + BOT_WATCHLIST):
        try:
            data = get_stock_indicators(symbol, period=args.period)
        except Exception as error:  # Yahoo raises or returns nothing for delisted symbols
            missing.append(f"{symbol} ({type(error).__name__})")
            continue
        if data is None or not len(data):
            missing.append(f"{symbol} (no data)")
            continue
        raw[symbol] = in_window(signals_from_indicators(data), args.start, args.end)

    start = pandas.Timestamp(args.start)
    end = max(s.index[-1] for s in raw.values())
    if args.end:
        end = min(end, pandas.Timestamp(args.end))
    partial = [s for s, sig in raw.items() if not covers(sig, start, end)]
    for symbol in partial:
        sig = raw.pop(symbol)
        span = f"{sig.index[0].date()} to {sig.index[-1].date()}" if len(sig) else "nothing in window"
        missing.append(f"{symbol} (only {span})")

    benchmark = {BENCHMARK: raw.pop(BENCHMARK)} if BENCHMARK in raw else None
    universe = {s: raw[s] for s in args.symbols if s in raw}
    bot_list = {s: raw[s] for s in BOT_WATCHLIST if s in raw}
    dates = None
    for sig in universe.values():
        dates = sig.index if dates is None else dates.intersection(sig.index)
    years = len(dates) / 252
    print(f"Window {dates[0].date()} to {dates[-1].date()} ({len(dates)} trading days, {years:.1f} years), "
          f"${STARTING_CASH:,.0f} start, trailing stop {args.trailing_stop:g}%")
    print(f"Universe: {len(universe)} stocks: {' '.join(universe)}")
    if missing:
        print(f"Left out (no full price history on Yahoo): {', '.join(missing)}")

    # Benchmarks
    print("\nBenchmarks (buy on day one, hold):")
    bench = {}
    if benchmark:
        for fraction in (1.0, risk_rules.MAX_PORTFOLIO_FRACTION):
            value = buy_and_hold(benchmark, fraction)
            bench[f"SPY_{round(fraction * 100)}"] = summarize(value)
    for fraction in (1.0, risk_rules.MAX_PORTFOLIO_FRACTION):
        value = buy_and_hold(universe, fraction)
        bench[f"universe_equal_{round(fraction * 100)}"] = summarize(value)
    print(format_table(bench))

    # Reference: the bot's own four stocks on the same window.
    print(f"\nReference, the bot's watchlist ({' '.join(bot_list)}) at the bot's caps:")
    ref = {}
    for strategy in STRATEGIES:
        equity, trades = run_backtest(bot_list, strategy, trailing_stop_pct=args.trailing_stop)
        ref[strategy] = summarize(equity, trades)
    ref["buy_and_hold_80"] = summarize(buy_and_hold(bot_list, risk_rules.MAX_PORTFOLIO_FRACTION))
    print(format_table(ref))

    if not args.only_ranking:
        basic_reports(universe, bench, args)
    ranking_report(universe, bench, args)


def ranking_report(universe, bench, args):
    """5. The live rule with buys ranked by trend strength, on the whole universe."""
    caps = [risk_rules.MAX_SYMBOL_FRACTION, 0.10, 0.05]
    print(f"\n5. Whole universe, live rule, new buys ranked by trend strength (strongest first). "
          f"Total cap {risk_rules.MAX_PORTFOLIO_FRACTION:.0%}; per-stock cap 20% (the bot), 10% or 5%. "
          f"'top 10' = only buy stocks ranked in the day's top 10.")
    for score, meaning in RANK_SCORES.items():
        print(f"   {SCORE_LABELS[score]}: {meaning}")
    results = {}
    for cap in caps:
        equity, trades = run_backtest(universe, LIVE_STRATEGY, trailing_stop_pct=args.trailing_stop,
                                      symbol_fraction=cap)
        results[f"as listed cap {cap:.0%}"] = summarize(equity, trades)
        for score in RANK_SCORES:
            for top in (None, 10):
                equity, trades = run_backtest(universe, LIVE_STRATEGY, trailing_stop_pct=args.trailing_stop,
                                              rank_by=score, rank_top=top, symbol_fraction=cap)
                label = f"{SCORE_LABELS[score]}{' top10' if top else ''} cap {cap:.0%}"
                results[label] = summarize(equity, trades)
    results["universe_equal_80"] = bench["universe_equal_80"]
    results["universe_equal_100"] = bench["universe_equal_100"]
    if "SPY_100" in bench:
        results["SPY_100"] = bench["SPY_100"]
    print(format_table(results))
    ranked = {k: v for k, v in results.items() if "%" in k and not k.startswith("as listed")}
    best = max(ranked, key=lambda k: yearly(ranked[k]))
    print(f"\nBest ranked version: {best}: {yearly(ranked[best]):+.1f}%/yr, worst drop "
          f"{ranked[best]['max_drawdown_pct']:.1f}%, vs holding the universe at 80% "
          f"{yearly(bench['universe_equal_80']):+.1f}%/yr, {bench['universe_equal_80']['max_drawdown_pct']:.1f}%.")


def basic_reports(universe, bench, args):
    """Reports 1-4."""
    # 1. Whole universe at the bot's caps, several watchlist orders.
    print(f"\n1. Whole universe ({len(universe)} stocks) at the bot's caps "
          f"({risk_rules.MAX_SYMBOL_FRACTION:.0%} per stock, {risk_rules.MAX_PORTFOLIO_FRACTION:.0%} in total). "
          f"Which stocks get bought depends on list order, so {args.orders} random orders:")
    rng = random.Random(args.seed)
    order_results = {}
    for n in range(args.orders):
        symbols = list(universe)
        if n:
            rng.shuffle(symbols)
        ordered = {s: universe[s] for s in symbols}
        for strategy in STRATEGIES:
            equity, trades = run_backtest(ordered, strategy, trailing_stop_pct=args.trailing_stop)
            label = f"{SHORT_NAMES[strategy]} order {n}" + (" (as listed)" if n == 0 else "")
            order_results[label] = summarize(equity, trades)
    order_results["universe_equal_80"] = bench["universe_equal_80"]
    print(format_table(order_results))

    # 2. Whole universe, fully invested.
    print(f"\n2. Whole universe, allowed to be fully invested (each stock up to 1/{len(universe)} of the account):")
    full = {}
    for strategy in STRATEGIES:
        equity, trades = run_backtest(universe, strategy, trailing_stop_pct=args.trailing_stop, sizing="equal")
        full[strategy] = summarize(equity, trades)
    full["universe_equal_100"] = bench["universe_equal_100"]
    print(format_table(full))

    # 3. Each stock alone.
    table = per_stock_results(universe, args.trailing_stop)
    wins = int((table["rule_minus_hold"] > 0).sum())
    losers = table[table["hold_yr"] < 0]
    print(f"\n3. Each stock alone, fully invested: live rule vs buy-and-hold of that stock "
          f"(per yr % and worst drop %), sorted by buy-and-hold:")
    print(f"{'stock':<7}{'hold/yr':>9}{'hold drop':>10}{'rule/yr':>9}{'rule drop':>10}{'invested':>9}"
          f"{'trades':>7}{'rule-hold':>10}")
    for symbol, r in table.iterrows():
        print(f"{symbol:<7}{r['hold_yr']:>+9.1f}{r['hold_drop']:>10.1f}{r['rule_yr']:>+9.1f}{r['rule_drop']:>10.1f}"
              f"{r['rule_invested']:>8.0f}%{int(r['trades']):>7}{r['rule_minus_hold']:>+10.1f}")
    print(f"\nRule beat buy-and-hold on {wins} of {len(table)} stocks. "
          f"Rule per yr: {describe(table['rule_yr'])}. Hold per yr: {describe(table['hold_yr'])}.")
    print(f"Worst drop, rule: {describe(table['rule_drop'])}; hold: {describe(table['hold_drop'])}.")
    if len(losers):
        print(f"On the {len(losers)} stocks that lost money held: rule averaged {losers['rule_yr'].mean():+.1f}%/yr "
              f"vs hold {losers['hold_yr'].mean():+.1f}%/yr, worst drop {losers['rule_drop'].mean():.1f}% "
              f"vs {losers['hold_drop'].mean():.1f}%.")
    quarter = max(1, len(table) // 4)
    for name, part in (("bottom", table.head(quarter)), ("top", table.tail(quarter))):
        print(f"{name.capitalize()} quarter by hold return ({len(part)} stocks): rule {part['rule_yr'].mean():+.1f}%/yr, "
              f"hold {part['hold_yr'].mean():+.1f}%/yr.")
    if args.csv:
        table.to_csv(args.csv)

    # 4. Random 4-stock watchlists.
    if args.samples and len(universe) >= len(BOT_WATCHLIST):
        samples = random_watchlists(universe, len(BOT_WATCHLIST), args.samples, args.seed, args.trailing_stop)
        beat = int((samples["rule_yr"] > samples["hold80_yr"]).sum())
        print(f"\n4. {len(samples)} random {len(BOT_WATCHLIST)}-stock watchlists from the universe, bot caps:")
        print(f"   Live rule per yr:        {describe(samples['rule_yr'])}")
        print(f"   Buy-and-hold 80% per yr: {describe(samples['hold80_yr'])}")
        print(f"   Live rule worst drop:    {describe(samples['rule_drop'])}")
        print(f"   Hold 80% worst drop:     {describe(samples['hold80_drop'])}")
        print(f"   Rule beat buy-and-hold 80% on {beat} of {len(samples)} watchlists; "
              f"rule lost money on {int((samples['rule_yr'] < 0).sum())}.")
        if args.csv:
            samples.to_csv(args.csv.replace(".csv", "_watchlists.csv"), index=False)


if __name__ == "__main__":
    main()
