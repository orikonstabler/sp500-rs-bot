import json
from datetime import datetime, timezone
import yfinance as yf

POSITIONS_FILE = "positions.json"
PRICES_FILE = "prices.json"

# Add any extra tickers you hold manually (e.g. ["AAPL", "NVDA", "SPY"])
EXTRA_TICKERS = ["MU" , "NVDA" , "TSM" , "CRWD" , "GE" , "SNDK" , "LLY" , "CELH" , "XOM" , "MRNA" , "ORCL" , "CBRS" ]

with open(POSITIONS_FILE, "r", encoding="utf-8") as f:
    raw = json.load(f)

if isinstance(raw, list):
    bot_tickers = [p.get("ticker") or p.get("symbol") for p in raw]
elif isinstance(raw, dict) and isinstance(raw.get("positions"), list):
    bot_tickers = [p.get("ticker") or p.get("symbol") for p in raw["positions"]]
else:
    bot_tickers = list(raw.keys())

tickers = sorted({t.strip().upper() for t in (bot_tickers + EXTRA_TICKERS) if t})
prices = {}

for ticker in tickers:
    hist = yf.Ticker(ticker).history(period="5d")
    if len(hist) >= 2:
        prices[ticker] = {
            "price": round(float(hist["Close"].iloc[-1]), 2),
            "prev_close": round(float(hist["Close"].iloc[-2]), 2),
        }
    elif len(hist) == 1:
        val = round(float(hist["Close"].iloc[-1]), 2)
        prices[ticker] = {"price": val, "prev_close": val}

output = {
    "updated_at": datetime.now(timezone.utc).isoformat(),
    "prices": prices,
}

with open(PRICES_FILE, "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2)

print(f"Updated {len(prices)} tickers in {PRICES_FILE}")
