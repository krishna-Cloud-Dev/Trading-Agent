# AI Paper Trading Agent

An automated **paper-trading** bot (Alpaca paper account, no real money) that combines
technical indicators, a RandomForest model and Gemini news analysis, plus a Streamlit dashboard.

## How it works

1. **GitHub Actions** (`.github/workflows/daily_trade.yml`) runs on weekdays at 14:37 UTC.
   It installs dependencies, runs the safety tests, then runs `paper_trader.py`.
2. `paper_trader.py` loads the watchlist from the Supabase `stock_settings` table (default:
   AAPL, MSFT, NVDA, GOOGL). Its take-profit / stop-loss % are no longer used by the live bot.
3. If Alpaca's market clock says the market is closed, no orders are placed.
4. For each stock, `trading_agent.analyze_stock` downloads 5 years of prices (yfinance),
   computes 20/50-day averages and RSI, and trains a RandomForest for a 5-day up probability.
   Before trusting it, `model_evaluation.py` runs a walk-forward test: train on the past,
   score on the next 3 months, step forward, repeat (with a 5-day gap so no training answer
   uses a test-period price). The model must beat always guessing "the stock goes up" by at
   least 3 percentage points overall and in at least half of the test periods.
5. Gemini reviews the numbers and recent headlines and returns BUY / SELL / HOLD with a risk level.
6. **`risk_rules.py` has the final say** (Gemini can only veto a buy). Since Dec 2026 the bot
   follows the rule that backtested best (`trend_20_over_50_trailing_intraday` in the backtest):
   - BUY when the 20-day average is above the 50-day average, Gemini agrees and risk is not HIGH
   - SELL when the 20-day average drops to or below the 50-day average
   - Every position has a 15% trailing stop at Alpaca (sells once the price falls 15% below its
     high since buying). After a trailing stop, the bot waits for the 20-day average to dip to
     the 50-day before buying that stock again
   - Max 20% of equity per new stock, 80% of equity invested in total, never more than 95% of cash
   - No new buys once the account is down 3% or more today
   - The ML probability and its walk-forward check are still reported and logged, but no longer
     decide trades (they never beat "the stock goes up" in the backtest)
7. Buys are market orders; once filled, the bot places the trailing stop. At the end of every run
   it checks every open position: one without a trailing stop (a late fill, or a position from the
   old take-profit / stop-loss brackets) gets its old exit orders cancelled and a trailing stop
   placed. Sells cancel the trailing stop, confirm the cancel, then close the position; a failed
   sell or a missing trailing stop sends an "ACTION NEEDED" Telegram alert.
8. Decisions are written to `trade_log.csv`, saved as a run artifact in GitHub Actions, and to
   the Supabase `trade_decisions` table.
9. At the end of every run, `trade_history.py` copies every filled Alpaca order (including
   take-profit and stop-loss legs that filled between runs) to `trade_fills` and the day's
   account value to `equity_snapshots`. A Supabase failure only prints a warning.

The Streamlit app (`dashboard.py`) shows the paper account and runs the analysis on demand;
`pages/1_stock_settings.py` edits the Supabase settings the bot uses; `pages/2_performance.py`
shows the account value over time, win rate, realized and unrealized P/L, profit factor, worst
drop, results by stock and by exit type (take-profit, stop-loss, bot sell), and every closed trade.
Trades are matched first in, first out from the filled orders.

### Trade history tables (one-time setup)

Run `supabase/migrations/20261218000000_trade_history.sql` once in the Supabase SQL Editor
(or `supabase db push`). It creates `trade_fills`, `trade_decisions` and `equity_snapshots`
with row-level security. Until it is run, the bot keeps trading and the performance page
reads what Alpaca still has.

## Setup

```bash
python3.12 -m venv trading_environment
source trading_environment/bin/activate
pip install -r requirements-dev.txt
```

Create a `.env` file (never commit it) with:

```
GEMINI_API_KEY=
ALPACA_API_KEY=
ALPACA_SECRET_KEY=
SUPABASE_URL=
SUPABASE_KEY=
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=
SETTINGS_PASSWORD=   # optional, protects the Stock Settings page
```

The same names go in GitHub Actions secrets and Streamlit Secrets.

## Run

```bash
python -m pytest -q tests      # safety tests, no network or real keys needed
streamlit run dashboard.py     # dashboard
python paper_trader.py         # one bot run against the paper account
python train_model_RFC.py MSFT # walk-forward report for one stock, by test period
python backtest_strategy.py    # replay the bot's rules on 10 years of prices (needs Yahoo)
python telegram_bot.py         # answer waiting Telegram commands once
```

### Backtest

`backtest_strategy.py` replays the bot's own rules from `risk_rules.py` (signals, sizing caps,
daily loss limit, take-profit / stop-loss brackets) on one $100,000 paper account and compares:
the bot as it runs (with the ML gate), the same rules without the gate, brackets only (no ML,
buy when RSI < 70), and buy-and-hold with 100% and with 20% of the account (the bot's cap on
invested money). ML probabilities are out of sample. Gemini is not simulated: it is assumed
to agree with every rule BUY, so real buys can only be fewer.

It also tests longer-holding trend rules that exist only in the backtest (the live bot does not
use them): hold while the 20-day average is above the 50-day (`trend_20_over_50`), the same with
a trailing stop (`--trailing-stop`, default 15%), the same with an ML probability check on buys,
and hold while the close is above the 50-day average (`close_over_50`). Trend rules have no
take-profit or fixed stop-loss. The report shows every rule twice: with the bot's sizing caps
(5% per stock, 20% in total) and allowed to be fully invested, to compare with buy-and-hold 100%. Yahoo is blocked in cloud sessions,
so run it from the Actions tab ("Backtest trading strategy"); the report is in the run summary
and every trade is in the `backtest-trades` artifact.

## Telegram commands

Send these to your bot in Telegram (only messages from `TELEGRAM_CHAT_ID` are answered;
everyone else is ignored):

| Command | What it does |
|---|---|
| `/status` | Pause state, last bot run, market open/closed, account value, cash, today's change |
| `/positions` | Open positions with entry price, current price and profit/loss |
| `/settings` | Watchlist with take-profit / stop-loss % |
| `/pause` | No new orders at all. Stop-loss / take-profit orders already at Alpaca stay active |
| `/pause buys` | No new buys; the bot can still sell by its rules |
| `/resume` | Trade normally again |
| `/help` | The list above |

The bot only runs once a weekday, so it can't listen all the time. Instead
`.github/workflows/telegram_commands.yml` runs `telegram_bot.py` every 15 minutes: it reads the
messages waiting at Telegram (`getUpdates`), replies, and marks them read. The trading run also
reads waiting commands before it trades, so a `/pause` sent just before a run always counts.
GitHub runs schedules late at times; for quicker replies, trigger that workflow from cron-job.org
every 5 minutes. Telegram keeps unread messages for 24 hours. This only works while the bot has
no webhook set (it has none unless you added one).

The pause switch is stored in Supabase. Create its table once (Supabase → SQL editor):

```sql
create table if not exists bot_control (
  key text primary key,
  value text not null,
  updated_at timestamptz not null default now()
);
-- New Supabase projects don't give the API roles access to tables made in the SQL editor,
-- so the bot gets "permission denied" without this line:
grant select, insert, update on public.bot_control to service_role;
-- If SUPABASE_KEY is the anon key and row level security is on, allow the bot to use it,
-- the same way stock_settings is set up:
-- alter table bot_control enable row level security;
-- create policy "bot can read and write" on bot_control for all using (true) with check (true);
```

Without the table the commands still answer, `/pause` replies that it can't save, and the bot
trades as before. If the table exists but can't be read during a run, the bot makes no new buys
that run (sells still allowed) and says so in Telegram. To show the commands in Telegram's `/`
menu, run the "Telegram commands" workflow once with "register menu" ticked.

## Safety notes

- `TradingClient(..., paper=True)` is used everywhere; this project never trades real money.
- Protect the Streamlit app (set `SETTINGS_PASSWORD` or make the app private), since the
  settings page controls what the bot trades.
- Use the Supabase anon key with row-level security on `stock_settings`.
