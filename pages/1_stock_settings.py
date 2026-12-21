import hmac
import os
import sys
import requests
import streamlit as st
from dotenv import load_dotenv
from supabase import create_client

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from risk_rules import (  # noqa: E402
    DEFAULT_STOP_LOSS_PCT,
    DEFAULT_TAKE_PROFIT_PCT,
    STOP_LOSS_RANGE,
    TAKE_PROFIT_RANGE,
    is_valid_symbol,
    parse_stock_settings,
)

load_dotenv()
supabase_url = os.getenv("SUPABASE_URL")
supabase_key = os.getenv("SUPABASE_KEY")

st.set_page_config(page_title="Stock Risk Settings", layout="wide")
st.title("Per-Stock Take-Profit & Stop-Loss Settings")
st.caption("Changes saved here sync directly to your automated GitHub Actions trading bot.")
st.info("The bot now trades the watchlist below with the 20/50-day trend rule and a 15% trailing stop. "
        "The take-profit / stop-loss % here are no longer used for new trades; adding or removing "
        "a stock still changes what the bot trades.")

# Optional password gate: set SETTINGS_PASSWORD in .env or Streamlit Secrets.
settings_password = os.getenv("SETTINGS_PASSWORD")
if settings_password:
    entered = st.text_input("Settings password", type="password")
    if not hmac.compare_digest(entered.encode(), settings_password.encode()):
        if entered:
            st.error("Wrong password.")
        st.stop()
else:
    st.warning("This page is not password-protected. Anyone with the app link can change what the bot trades. "
               "Set SETTINGS_PASSWORD in Streamlit Secrets, or make the app private.")

if not supabase_url or not supabase_key:
    st.error("Missing SUPABASE_URL or SUPABASE_KEY. Add them to your environment or Streamlit Secrets.")
    st.stop()

supabase = create_client(supabase_url, supabase_key)

# Load current settings from Supabase
try:
    response = supabase.table("stock_settings").select("*").order("symbol").execute()
except Exception as exc:
    st.error(f"Could not load settings from Supabase ({type(exc).__name__}).")
    st.stop()
rows = response.data or []
_, load_problems = parse_stock_settings(rows)
for problem in load_problems:
    st.warning(f"The bot is skipping an invalid saved setting: {problem}")

updated_rows = []
for row in rows:
    symbol = row["symbol"]
    st.subheader(symbol)
    col1, col2 = st.columns(2)
    tp = col1.number_input(
        f"{symbol} Take-Profit (%)",
        min_value=TAKE_PROFIT_RANGE[0], max_value=TAKE_PROFIT_RANGE[1],
        value=min(max(float(row["take_profit_pct"] or 0), TAKE_PROFIT_RANGE[0]), TAKE_PROFIT_RANGE[1]), step=0.5, key=f"tp_{symbol}"
    )
    sl = col2.number_input(
        f"{symbol} Stop-Loss (%)",
        min_value=STOP_LOSS_RANGE[0], max_value=STOP_LOSS_RANGE[1],
        value=min(max(float(row["stop_loss_pct"] or 0), STOP_LOSS_RANGE[0]), STOP_LOSS_RANGE[1]), step=0.5, key=f"sl_{symbol}"
    )
    updated_rows.append({"symbol": symbol, "take_profit_pct": tp, "stop_loss_pct": sl})

st.divider()

# Optional: Add a new stock to the watchlist
new_symbol = st.text_input("Add a new stock ticker (optional):").upper().strip()
if new_symbol and not is_valid_symbol(new_symbol):
    st.error("Ticker must be 1–10 characters and contain only letters, digits, periods, or hyphens.")
elif new_symbol and new_symbol not in [r["symbol"].upper() for r in updated_rows]:
    updated_rows.append({"symbol": new_symbol, "take_profit_pct": DEFAULT_TAKE_PROFIT_PCT,
                         "stop_loss_pct": DEFAULT_STOP_LOSS_PCT})

if st.button("Save Settings to Cloud", type="primary"):
    if new_symbol and not is_valid_symbol(new_symbol):
        st.error("Fix the ticker format before saving.")
        st.stop()
    supabase.table("stock_settings").upsert(updated_rows).execute()

    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if token and chat_id:
        lines = "\n".join(
            f"- {r['symbol']}: TP {r['take_profit_pct']}% | SL {r['stop_loss_pct']}%"
            for r in updated_rows
        )
        try:
            requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat_id, "text": f"Updated Stock Settings:\n{lines}"},
                timeout=10,
            )
        except requests.RequestException as exc:
            # Never show the exception text: the request URL contains the bot token.
            st.warning(f"Settings saved, but the Telegram notice failed ({type(exc).__name__}).")

    st.success("Saved to Supabase! Your bot will use these Take-Profit and Stop-Loss limits.")
    st.rerun()
