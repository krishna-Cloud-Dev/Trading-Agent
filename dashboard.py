import os
import streamlit as st
import pandas as pd
import yfinance as yf
from dotenv import load_dotenv
from google import genai
from trading_agent import (
    analyze_stock,
    build_trade_prompt,
    generate_with_retry,
    get_recent_headlines,
    TradeDecision,
)
from risk_rules import final_action, is_valid_symbol
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetOrdersRequest
from alpaca.trading.enums import QueryOrderStatus

# Load local .env file (Streamlit Cloud automatically loads Secrets as environment variables)
load_dotenv()

st.set_page_config(page_title="AI Paper Trading Dashboard", layout="wide")
st.title("AI Paper Trading Dashboard (V1)")
st.caption("Live Alpaca Paper Account • The bot's watchlist is managed on the Stock Settings page")

# Initialize Alpaca client
api_key = os.getenv("ALPACA_API_KEY")
secret_key = os.getenv("ALPACA_SECRET_KEY")

if not api_key or not secret_key:
    st.error("Missing ALPACA_API_KEY or ALPACA_SECRET_KEY. Add them to .env locally or Streamlit Secrets in the cloud.")
    st.stop()

trading_client = TradingClient(api_key, secret_key, paper=True)

# --- Section 1: Account KPIs ---
account = trading_client.get_account()
equity = float(account.equity)
last_equity = float(account.last_equity)
cash = float(account.cash)
daily_change = equity - last_equity
daily_pct = (daily_change / last_equity * 100) if last_equity > 0 else 0.0

col1, col2, col3 = st.columns(3)
col1.metric("Total Portfolio Value", f"${equity:,.2f}", f"${daily_change:+,.2f} ({daily_pct:+.2f}%)")
col2.metric("Cash Available", f"${cash:,.2f}")
col3.metric("Buying Power", f"${float(account.buying_power):,.2f}")

st.divider()

# --- Section 2: Open Positions & Pending Orders ---
left, right = st.columns(2)

with left:
    st.subheader("Open Positions")
    positions = trading_client.get_all_positions()
    if positions:
        pos_data = [
            {
                "Symbol": p.symbol,
                "Shares": float(p.qty),
                "Avg Entry": f"${float(p.avg_entry_price):.2f}",
                "Current Price": f"${float(p.current_price):.2f}",
                "Unrealized P/L": f"${float(p.unrealized_pl):+.2f} ({float(p.unrealized_plpc)*100:+.1f}%)",
            }
            for p in positions
        ]
        st.dataframe(pd.DataFrame(pos_data), use_container_width=True, hide_index=True)
    else:
        st.info("No open positions right now.")

with right:
    st.subheader("Pending Orders")
    orders = trading_client.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN))
    if orders:
        order_data = [
            {
                "Symbol": o.symbol,
                "Side": str(o.side).split(".")[-1],
                "Qty": o.qty,
                "Type": str(o.order_type).split(".")[-1],
                "Status": str(o.status).split(".")[-1],
            }
            for o in orders
        ]
        st.dataframe(pd.DataFrame(order_data), use_container_width=True, hide_index=True)
    else:
        st.info("No pending orders right now.")

st.divider()

# --- Section 3: Quick Stock Price Chart ---
st.subheader("Watchlist & Quick Price Check")
ticker = st.text_input("Enter a stock ticker to inspect (e.g., AAPL, MSFT, NVDA, GOOGL):", value="AAPL").upper().strip()

if ticker and not is_valid_symbol(ticker):
    st.error("Ticker must be 1-10 characters: letters, digits, periods or hyphens.")
elif ticker:
    data = yf.download(ticker, period="3mo", progress=False)
    if data.empty:
        st.warning(f"No data found for {ticker}.")
    else:
        # Handle multi-index columns if returned by yfinance
        close_prices = data["Close"][ticker] if isinstance(data.columns, pd.MultiIndex) else data["Close"]
        st.line_chart(close_prices)

        if st.button(f"Run AI + ML Analyzer on {ticker}", type="primary"):
            gemini_key = os.getenv("GEMINI_API_KEY")
            if not gemini_key:
                st.error("Missing GEMINI_API_KEY. Add it to .env locally or Streamlit Secrets in the cloud.")
                st.stop()
            try:
                with st.spinner(f"Running ML model and Gemini news analysis for {ticker}..."):
                    report = analyze_stock(ticker)
                    news_headlines = get_recent_headlines(ticker)
                    response = generate_with_retry(
                        genai.Client(api_key=gemini_key),
                        build_trade_prompt(report, news_headlines),
                        config={
                            "response_mime_type": "application/json",
                            "response_schema": TradeDecision,
                        },
                    )
                    decision = TradeDecision.model_validate_json(response.text).model_dump()
            except Exception as exc:
                st.error(f"Analysis failed for {ticker}: {type(exc).__name__}. Check the logs for details.")
                st.stop()

            # Show what the bot itself would do after the Python rules.
            bot_action, override_note = final_action(decision["action"], decision["risk_level"], report)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Gemini Decision", decision["action"])
            c2.metric("Bot Action (after rules)", bot_action)
            c3.metric("Risk Level", decision["risk_level"])
            c4.metric("ML 5-Day Up Probability", f"{report['ml_up_probability']:.1f}%")

            st.caption(
                f"ML track record (walk-forward, {report['ml_folds_tested']} test periods): "
                f"right {report['ml_walk_forward_accuracy']}% of the time vs "
                f"{report['ml_baseline_accuracy']}% for always guessing \"up\". "
                + ("Beats the baseline." if report["ml_beats_baseline"] else "Does NOT beat the baseline.")
                + " The bot now trades the 20/50-day trend with a 15% trailing stop, so this is for information only."
            )
            st.info(f"**Gemini Reasoning:** {decision['reason']}")
            if override_note:
                st.caption(f"Rule override: {override_note}")
