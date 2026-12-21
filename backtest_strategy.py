"""Backtest the bot's own trading rules on historical daily prices.

The simulation reuses the bot's rule functions from risk_rules.py (trend
signal, position sizing, daily loss limit, take-profit / stop-loss brackets),
so it tests what the bot actually does rather than a look-alike.

Strategies compared on one shared paper account:

- trend_20_over_50_trailing_intraday: the live bot since Dec 2026. The
  20/50-day trend rule below, with a trailing stop that works like Alpaca's:
  it follows the highest price since buying (each day's high) and sells
  during the day as soon as the low touches the stop. A gap below the stop
  fills at the open. Then it waits for a fresh 20-over-50 cross to buy again.
- brackets_only: buy whenever a stock is not held and RSI < 70; the only
  exits are the take-profit and stop-loss brackets (the bot's old exits).
- trend_20_over_50: hold a stock while its 20-day average is above its
  50-day average. Buy when the 20-day is above the 50-day, sell when it
  drops to or below it. No take-profit, no fixed stop-loss.
- trend_20_over_50_trailing: the same, plus a trailing stop: sell when the
  close falls the trailing-stop % below the highest close since buying.
  After a trailing stop it waits for a fresh 20-over-50 cross to buy again.
- close_over_50: hold while the close is above the 50-day average. Reacts
  faster than the 20/50 cross, but is shaken out more often.
- buy_and_hold_100 / buy_and_hold_<cap>: split the account equally across
  the stocks on day one and hold. The second invests only the bot's cap on
  total invested money (MAX_PORTFOLIO_FRACTION), so it shows what the same
  exposure earns with no trading at all.

The ML model (a RandomForest 5-day up probability) was removed in Dec 2026:
out of sample it never beat always guessing "up", and as a buy gate or an
extra buy filter it added nothing over these rules.

Honesty rules:
- The first WARMUP_DAYS rows are skipped, so the test window starts about
  two years in (the same window as earlier backtests, which used those years
  to train the ML model).
- Decisions use a day's close; orders fill at the next day's open (with a
  small slippage). The live bot runs near 9:37 ET, so this is close to real.
- A bracket checks each day's high and low. If both the take-profit and the
  stop-loss could have filled the same day, the stop-loss is assumed first.
  A gap through a level fills at the open.

Sizing: by default every strategy uses the bot's caps from risk_rules.py
(MAX_SYMBOL_FRACTION per stock, MAX_PORTFOLIO_FRACTION of the account in total). With sizing="equal"
each stock may take an equal share of the whole account instead, which shows
what a rule earns when it is allowed to be fully invested; compare that with
buy_and_hold_100. Of the trend rules, the live bot uses
trend_20_over_50_trailing_intraday; the others exist only in this backtest.

Not simulated: Gemini (assumed to always agree with a rule BUY and never ask
for a protective sell, so the bot's buys here are an upper bound), news,
interest on cash, and dividends.

Run: python backtest_strategy.py --period 10y   (needs Yahoo Finance access)
"""

import argparse
import math

import pandas

import risk_rules

DEFAULT_SYMBOLS = ["AAPL", "MSFT", "NVDA", "GOOGL"]
STARTING_CASH = 100_000.0     # Alpaca paper accounts start with $100,000
SLIPPAGE = 0.0005             # 0.05% worse price on market and stop fills
TRADING_DAYS_PER_YEAR = 252
# Rows skipped before the test window: about 2 years. Matches the first test
# day of backtests from before the ML model was removed (10 rows for its
# volatility input, 504 training rows and a 5-day gap).
WARMUP_DAYS = 519

EQUAL_WEIGHT_BUFFER = 0.98         # sizing="equal" leaves 2% room for the next open's gap

BRACKET_STRATEGIES = ["brackets_only"]
LIVE_STRATEGY = "trend_20_over_50_trailing_intraday"
TREND_STRATEGIES = [LIVE_STRATEGY, "trend_20_over_50", "trend_20_over_50_trailing", "close_over_50"]
TRAILING_STRATEGIES = {"trend_20_over_50_trailing", LIVE_STRATEGY}
STRATEGIES = BRACKET_STRATEGIES + TREND_STRATEGIES
SIZINGS = ["bot", "equal"]


# ---------- Signals -------------------------------------------------------

def prepare_signals(stock_data, warmup_days=WARMUP_DAYS):
    """Daily rows the backtest trades on, for one stock.

    stock_data comes from get_stock_indicators (Open/High/Low/Close plus
    Fast_Average, Slow_Average, Relative_Strength_Index). Returns the rows
    after the first warmup_days, with columns Open, High, Low, Close,
    Fast_Average (20-day), Slow_Average (50-day) and RSI. The averages only
    use closes up to that day, so they are known at the close the decision
    is made on.
    """
    rows = stock_data.dropna(subset=["Close", "Fast_Average", "Slow_Average", "Relative_Strength_Index"])
    signals = rows[["Open", "High", "Low", "Close", "Fast_Average", "Slow_Average"]].copy()
    signals["RSI"] = rows["Relative_Strength_Index"]
    return signals.iloc[warmup_days:]


def _above(value, level):
    """True / False, or None when either number is missing."""
    try:
        value, level = float(value), float(level)
    except (TypeError, ValueError):
        return None
    if math.isnan(value) or math.isnan(level):
        return None
    return value > level


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(value) else value


def strategy_signal(strategy, row):
    """BUY, SELL or HOLD for one stock on one day.

    Trend strategies say BUY while the trend is up and SELL once it is not
    (HOLD if an average is missing); the 20/50 ones use the live bot's
    risk_rules.trend_signal. brackets_only buys while RSI < 70 and never sells
    on a signal (its brackets close every trade).
    """
    if strategy in TREND_STRATEGIES:
        if strategy == "close_over_50":
            up = _above(row["Close"], row["Slow_Average"])
            signal = "HOLD" if up is None else ("BUY" if up else "SELL")
        else:
            signal = risk_rules.trend_signal(_number(row["Fast_Average"]), _number(row["Slow_Average"]))
        return signal
    rsi = _number(row["RSI"])
    return "BUY" if rsi is not None and rsi < risk_rules.RSI_OVERBOUGHT else "HOLD"


# ---------- Simulation ----------------------------------------------------

def _common_dates(signals_by_symbol):
    dates = None
    for signals in signals_by_symbol.values():
        dates = signals.index if dates is None else dates.intersection(signals.index)
    return dates.sort_values()


def shares_to_buy(sizing, price, cash, equity, held_value, pending_buy_value, symbol_count, symbol_fraction=None):
    """Whole shares for a new buy. "bot" uses the bot's caps; "equal" allows
    an equal share of the whole account per stock, limited by free cash.
    symbol_fraction, if given, lowers the bot's per-stock cap (backtest only)."""
    if sizing == "bot":
        shares = risk_rules.calculate_shares_to_buy(price, cash, equity, held_value, pending_buy_value)
        if symbol_fraction is not None and price > 0:
            shares = min(shares, int(equity * symbol_fraction // price))
        return shares
    if price <= 0 or equity <= 0 or symbol_count <= 0:
        return 0
    spend = min(equity / symbol_count * EQUAL_WEIGHT_BUFFER, (cash - pending_buy_value) * EQUAL_WEIGHT_BUFFER)
    return int(spend // price) if spend > 0 else 0


def run_backtest(signals_by_symbol, strategy, take_profit_pct=risk_rules.DEFAULT_TAKE_PROFIT_PCT,
                 stop_loss_pct=risk_rules.DEFAULT_STOP_LOSS_PCT, starting_cash=STARTING_CASH,
                 slippage=SLIPPAGE, trailing_stop_pct=risk_rules.TRAILING_STOP_PCT, sizing="bot",
                 rank_by=None, rank_top=None, symbol_fraction=None):
    """Simulate one strategy on one account. Returns (equity Series, trades DataFrame).

    Backtest-only options for wide watchlists, where cash runs out before
    every BUY can be filled: rank_by names a signal column (higher is
    better); each day stocks are considered strongest first instead of in
    watchlist order, and missing scores go last. rank_top also skips new
    buys outside the day's top rank_top scores. symbol_fraction lowers the
    per-stock cap of "bot" sizing (more, smaller positions).

    take_profit_pct / stop_loss_pct are either numbers or {symbol: number};
    they apply only to the bracket strategies. trailing_stop_pct applies to
    the two trailing strategies: trend_20_over_50_trailing checks it on
    closes (the sell fills at the next open, like every other signal);
    trend_20_over_50_trailing_intraday checks it during the day, as Alpaca's
    trailing stop order does.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}")
    if sizing not in SIZINGS:
        raise ValueError(f"Unknown sizing {sizing!r}")
    uses_brackets = strategy in BRACKET_STRATEGIES
    uses_trailing = strategy in TRAILING_STRATEGIES
    trailing_intraday = strategy == LIVE_STRATEGY
    if uses_trailing and not (0 < trailing_stop_pct < 100):
        raise ValueError(f"Trailing stop {trailing_stop_pct}% must be between 0 and 100")
    dates = _common_dates(signals_by_symbol)
    data = {symbol: signals.loc[dates] for symbol, signals in signals_by_symbol.items()}

    def pct(setting, symbol):
        return setting.get(symbol) if isinstance(setting, dict) else setting

    cash = float(starting_cash)
    positions = {}       # symbol -> dict(shares, entry_date, entry_price, tp, sl, peak)
    pending_buys = {}    # symbol -> dict(shares, tp, sl) to fill at next open
    pending_sells = {}   # symbol -> exit reason, to fill at next open
    wait_for_new_trend = set()  # trailing-stopped symbols: no re-buy until the trend breaks
    trades = []
    equity_curve = []
    invested_curve = []
    previous_equity = None

    def close_trade(symbol, date, price, reason):
        nonlocal cash
        position = positions.pop(symbol)
        cash += position["shares"] * price
        trades.append({
            "symbol": symbol,
            "entry_date": position["entry_date"],
            "entry_price": position["entry_price"],
            "exit_date": date,
            "exit_price": price,
            "shares": position["shares"],
            "exit_reason": reason,
            "profit": position["shares"] * (price - position["entry_price"]),
            "return_pct": (price / position["entry_price"] - 1) * 100,
            "days_held": int((dates.get_loc(date) - dates.get_loc(position["entry_date"]))),
        })

    for i, date in enumerate(dates):
        # 1. Morning: yesterday's orders fill at today's open.
        for symbol in sorted(pending_sells):
            if symbol in positions:
                close_trade(symbol, date, data[symbol].at[date, "Open"] * (1 - slippage), pending_sells[symbol])
        pending_sells.clear()
        for symbol, order in pending_buys.items():
            fill = data[symbol].at[date, "Open"] * (1 + slippage)
            cash -= order["shares"] * fill
            positions[symbol] = {**order, "entry_date": date, "entry_price": fill, "peak": fill}
        pending_buys.clear()

        # 2. During the day: take-profit and stop-loss brackets.
        for symbol in list(positions) if uses_brackets else []:
            bar = data[symbol].loc[date]
            position = positions[symbol]
            if bar["Low"] <= position["sl"]:
                close_trade(symbol, date, min(bar["Open"], position["sl"]) * (1 - slippage), "stop_loss")
            elif bar["High"] >= position["tp"]:
                close_trade(symbol, date, max(bar["Open"], position["tp"]), "take_profit")

        # 2b. During the day: Alpaca-style trailing stop. The stop follows the
        # highest price seen; the low is checked against the stop set by
        # earlier days (and the entry fill), then today's high raises it. That
        # assumes the worst order when a day has both a new high and a drop.
        for symbol in list(positions) if trailing_intraday else []:
            bar = data[symbol].loc[date]
            position = positions[symbol]
            stop = position["peak"] * (1 - trailing_stop_pct / 100)
            if bar["Low"] <= stop:
                close_trade(symbol, date, min(bar["Open"], stop) * (1 - slippage), "trailing_stop")
                wait_for_new_trend.add(symbol)
            else:
                position["peak"] = max(position["peak"], float(bar["High"]))

        # 3. Close: value the account, then decide tomorrow's orders.
        held_value = sum(p["shares"] * data[s].at[date, "Close"] for s, p in positions.items())
        equity = cash + held_value
        equity_curve.append(equity)
        invested_curve.append(held_value / equity if equity > 0 else 0.0)
        if i == len(dates) - 1:
            break

        loss_limit_hit = previous_equity is not None and risk_rules.daily_loss_exceeded(equity, previous_equity)
        previous_equity = equity
        pending_buy_value = 0.0
        order, allowed = list(data), None
        if rank_by:
            scores = {s: _number(data[s].at[date, rank_by]) for s in data}
            order = sorted(data, key=lambda s: (scores[s] is None, -(scores[s] or 0.0)))
            if rank_top:
                allowed = {s for s in order[:rank_top] if scores[s] is not None}
        for symbol in order:
            row = data[symbol].loc[date]
            signal = strategy_signal(strategy, row)
            if signal == "SELL":
                wait_for_new_trend.discard(symbol)
            if symbol in positions and uses_trailing and not trailing_intraday:
                position = positions[symbol]
                position["peak"] = max(position["peak"], float(row["Close"]))
                if signal != "SELL" and row["Close"] <= position["peak"] * (1 - trailing_stop_pct / 100):
                    pending_sells[symbol] = "trailing_stop"
                    wait_for_new_trend.add(symbol)
                    continue
            if signal == "SELL" and symbol in positions:
                pending_sells[symbol] = "sell_signal"
            elif (signal == "BUY" and symbol not in positions and not loss_limit_hit
                  and symbol not in wait_for_new_trend and (allowed is None or symbol in allowed)):
                price = float(row["Close"])
                shares = shares_to_buy(sizing, price, cash, equity, held_value, pending_buy_value, len(data),
                                       symbol_fraction)
                if shares > 0:
                    tp = sl = None
                    if uses_brackets:
                        tp, sl = risk_rules.bracket_prices(price, pct(take_profit_pct, symbol), pct(stop_loss_pct, symbol))
                    pending_buys[symbol] = {"shares": shares, "tp": tp, "sl": sl}
                    pending_buy_value += shares * price

    # Positions still open at the end are valued at the last close.
    last = dates[-1]
    for symbol in list(positions):
        close_trade(symbol, last, data[symbol].at[last, "Close"], "still_open")

    equity = pandas.Series(equity_curve, index=dates, name=strategy)
    equity.attrs["invested_fraction"] = pandas.Series(invested_curve, index=dates)
    return equity, pandas.DataFrame(trades)


def buy_and_hold(signals_by_symbol, invested_fraction=1.0, starting_cash=STARTING_CASH, slippage=SLIPPAGE):
    """Equal-weight buy at the first open, hold to the end. Fractional shares."""
    dates = _common_dates(signals_by_symbol)
    budget = starting_cash * invested_fraction / len(signals_by_symbol)
    value = pandas.Series(starting_cash * (1 - invested_fraction), index=dates)
    for signals in signals_by_symbol.values():
        signals = signals.loc[dates]
        shares = budget / (signals["Open"].iloc[0] * (1 + slippage))
        value = value + shares * signals["Close"]
    value.name = f"buy_and_hold_{round(invested_fraction * 100)}"
    value.attrs["invested_fraction"] = pandas.Series(invested_fraction, index=dates)
    return value


# ---------- Report --------------------------------------------------------

def maximum_drawdown(values):
    """Worst drop from a running peak, as a negative fraction."""
    return float((values / values.cummax() - 1).min())


def summarize(equity, trades=None, starting_value=STARTING_CASH):
    days = len(equity)
    total_return = equity.iloc[-1] / starting_value - 1 if days else float("nan")
    years = days / TRADING_DAYS_PER_YEAR
    cagr = (1 + total_return) ** (1 / years) - 1 if years > 0 and total_return > -1 else float("nan")
    summary = {
        "final_value": float(equity.iloc[-1]),
        "total_return_pct": total_return * 100,
        "yearly_return_pct": cagr * 100,
        "max_drawdown_pct": maximum_drawdown(equity) * 100,
        "avg_invested_pct": float(equity.attrs.get("invested_fraction", pandas.Series([1.0])).mean()) * 100,
        "trades": 0,
        "win_rate_pct": float("nan"),
        "avg_trade_return_pct": float("nan"),
        "avg_days_held": float("nan"),
        "exits": {},
    }
    if trades is not None and len(trades):
        summary.update({
            "trades": len(trades),
            "win_rate_pct": float((trades["profit"] > 0).mean() * 100),
            "avg_trade_return_pct": float(trades["return_pct"].mean()),
            "avg_days_held": float(trades["days_held"].mean()),
            "exits": trades["exit_reason"].value_counts().to_dict(),
        })
    return summary


def _fmt(value, spec):
    return "-" if value is None or (isinstance(value, float) and math.isnan(value)) else format(value, spec)


def format_table(summaries):
    header = (f"{'strategy':<27}{'final $':>12}{'total %':>9}{'per yr %':>9}{'worst drop %':>13}"
              f"{'invested %':>11}{'trades':>7}{'win %':>7}{'avg trade %':>12}{'avg days':>9}")
    lines = [header, "-" * len(header)]
    for name, s in summaries.items():
        lines.append(
            f"{name:<27}{_fmt(s['final_value'], ',.0f'):>12}{_fmt(s['total_return_pct'], '+.1f'):>9}"
            f"{_fmt(s['yearly_return_pct'], '+.1f'):>9}{_fmt(s['max_drawdown_pct'], '.1f'):>13}"
            f"{_fmt(s['avg_invested_pct'], '.0f'):>11}{s['trades']:>7}{_fmt(s['win_rate_pct'], '.0f'):>7}"
            f"{_fmt(s['avg_trade_return_pct'], '+.2f'):>12}{_fmt(s['avg_days_held'], '.1f'):>9}"
        )
    return "\n".join(lines)


def per_symbol_table(trades):
    if trades is None or not len(trades):
        return "  (no trades)"
    lines = []
    for symbol, group in trades.groupby("symbol"):
        exits = ", ".join(f"{k} {v}" for k, v in group["exit_reason"].value_counts().items())
        lines.append(f"  {symbol:<6} {len(group):>4} trades, win {(group['profit'] > 0).mean() * 100:>3.0f}%, "
                     f"P/L ${group['profit'].sum():>+10,.0f}  ({exits})")
    return "\n".join(lines)


def run_all(signals_by_symbol, take_profit_pct, stop_loss_pct,
            trailing_stop_pct=risk_rules.TRAILING_STOP_PCT, sizing="bot", strategies=None):
    """Strategies plus both buy-and-hold benchmarks. Returns (summaries, trades by strategy)."""
    summaries, all_trades = {}, {}
    for strategy in strategies or STRATEGIES:
        equity, trades = run_backtest(signals_by_symbol, strategy, take_profit_pct, stop_loss_pct,
                                      trailing_stop_pct=trailing_stop_pct, sizing=sizing)
        summaries[strategy] = summarize(equity, trades)
        all_trades[strategy] = trades
    for fraction in (1.0, risk_rules.MAX_PORTFOLIO_FRACTION):
        value = buy_and_hold(signals_by_symbol, fraction)
        summaries[value.name] = summarize(value)
    return summaries, all_trades


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    parser.add_argument("--period", default="10y", help="Yahoo history to download (the first ~2 years are skipped as warm-up)")
    parser.add_argument("--take-profit", type=float, default=risk_rules.DEFAULT_TAKE_PROFIT_PCT)
    parser.add_argument("--stop-loss", type=float, default=risk_rules.DEFAULT_STOP_LOSS_PCT)
    parser.add_argument("--trailing-stop", type=float, default=risk_rules.TRAILING_STOP_PCT,
                        help="Trailing stop %% for the two trailing-stop trend rules")
    parser.add_argument("--grid", action="store_true",
                        help="Also try other take-profit / stop-loss pairs and trailing stops")
    parser.add_argument("--trades-csv", help="Write every simulated trade to this CSV file")
    args = parser.parse_args(argv)

    from get_stock_data import get_stock_indicators  # needs network, so imported here

    signals_by_symbol = {}
    for symbol in args.symbols:
        signals = prepare_signals(get_stock_indicators(symbol, period=args.period))
        signals_by_symbol[symbol] = signals
        if signals.empty:
            raise SystemExit(f"{symbol}: not enough price history after the {WARMUP_DAYS}-day warm-up")
        print(f"{symbol}: {len(signals)} test days from {signals.index[0].date()} to {signals.index[-1].date()}")

    dates = _common_dates(signals_by_symbol)
    print(f"\nBacktest {dates[0].date()} to {dates[-1].date()} ({len(dates)} trading days), "
          f"${STARTING_CASH:,.0f} start, TP {args.take_profit:g}% / SL {args.stop_loss:g}% (bracket rules), "
          f"trailing stop {args.trailing_stop:g}% (trailing-stop trend rules)\n")
    print(f"With the bot's sizing caps ({risk_rules.MAX_SYMBOL_FRACTION:.0%} per stock, "
          f"{risk_rules.MAX_PORTFOLIO_FRACTION:.0%} in total). The live bot is {LIVE_STRATEGY}:")
    summaries, all_trades = run_all(signals_by_symbol, args.take_profit, args.stop_loss, args.trailing_stop)
    print(format_table(summaries))
    for strategy in STRATEGIES:
        print(f"\n{strategy}:")
        print(per_symbol_table(all_trades[strategy]))

    full_strategies = ["brackets_only"] + TREND_STRATEGIES
    print(f"\nAllowed to be fully invested (each stock up to 1/{len(signals_by_symbol)} of the account):")
    full_summaries, full_trades = run_all(signals_by_symbol, args.take_profit, args.stop_loss, args.trailing_stop,
                                          sizing="equal", strategies=full_strategies)
    print(format_table(full_summaries))
    for strategy in TREND_STRATEGIES:
        print(f"\n{strategy} (fully invested):")
        print(per_symbol_table(full_trades[strategy]))
    all_trades.update({f"{name}_full": trades for name, trades in full_trades.items()})

    if args.grid:
        print("\nOther take-profit / stop-loss pairs (yearly return % / worst drop % / win %):")
        pairs = [(tp, sl) for tp in (5.0, 10.0, 20.0) for sl in (3.0, 5.0, 10.0)]
        print(f"{'TP/SL':<10}" + "".join(f"{s:>30}" for s in BRACKET_STRATEGIES))
        for tp, sl in pairs:
            cells = []
            for strategy in BRACKET_STRATEGIES:
                equity, trades = run_backtest(signals_by_symbol, strategy, tp, sl)
                s = summarize(equity, trades)
                cells.append(f"{_fmt(s['yearly_return_pct'], '+.1f')} / {_fmt(s['max_drawdown_pct'], '.1f')} / "
                             f"{_fmt(s['win_rate_pct'], '.0f')}")
            print(f"{f'{tp:g}/{sl:g}':<10}" + "".join(f"{c:>30}" for c in cells))

        print("\nOther trailing stops (yearly return % / worst drop % / win %):")
        columns = [(strategy, sizing) for strategy in ("trend_20_over_50_trailing", LIVE_STRATEGY) for sizing in SIZINGS]
        print(f"{'trail %':<10}" + "".join(f"{('intraday' if st == LIVE_STRATEGY else 'on closes') + ', ' + sz + ' sizing':>30}"
                                           for st, sz in columns))
        for trail in (5.0, 8.0, 10.0, 15.0, 20.0, 25.0):
            cells = []
            for strategy, sizing in columns:
                equity, trades = run_backtest(signals_by_symbol, strategy, trailing_stop_pct=trail, sizing=sizing)
                s = summarize(equity, trades)
                cells.append(f"{_fmt(s['yearly_return_pct'], '+.1f')} / {_fmt(s['max_drawdown_pct'], '.1f')} / "
                             f"{_fmt(s['win_rate_pct'], '.0f')}")
            print(f"{f'{trail:g}':<10}" + "".join(f"{c:>30}" for c in cells))

    if args.trades_csv:
        frames = [t.assign(strategy=name) for name, t in all_trades.items() if len(t)]
        (pandas.concat(frames) if frames else pandas.DataFrame()).to_csv(args.trades_csv, index=False)
        print(f"\nTrades written to {args.trades_csv}")


if __name__ == "__main__":
    main()
