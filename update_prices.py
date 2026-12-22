import json
import math
from datetime import datetime, timezone
import yfinance as yf

POSITIONS_FILE = "positions.json"
PRICES_FILE = "prices.json"

# Add any extra Core tickers you hold manually
EXTRA_TICKERS = ["IREN" , "VRAX" , "MU" , "NVDA" , "TSM" , "CRWD" , "GE" , "SNDK" , "LLY" , "CELH" , "XOM" , "MRNA" , "ORCL" , "CBRS" ]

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
    hist = yf.Ticker(ticker).history(period="1y")
    closes = hist["Close"].dropna()
    if len(closes) == 0:
        continue

    last = float(closes.iloc[-1])
    prev = float(closes.iloc[-2]) if len(closes) >= 2 else last
    entry = {
        "price": round(last, 2),
        "prev_close": round(prev, 2),
    }

    if len(closes) >= 20:
        log_rets = [
            math.log(float(closes.iloc[i]) / float(closes.iloc[i - 1]))
            for i in range(1, len(closes))
            if float(closes.iloc[i - 1]) > 0 and float(closes.iloc[i]) > 0
        ]
        if log_rets:
            mean_r = sum(log_rets) / len(log_rets)
            var_r = sum((r - mean_r) ** 2 for r in log_rets) / len(log_rets)
            entry["vol_1y"] = round(math.sqrt(var_r) * math.sqrt(252), 4)
        first = float(closes.iloc[0])
        if first > 0:
            entry["ret_1y"] = round((last / first) - 1.0, 4)

    prices[ticker] = entry

output = {
    "updated_at": datetime.now(timezone.utc).isoformat(),
    "prices": prices,
}

with open(PRICES_FILE, "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2)

print(f"Updated {len(prices)} tickers with 1Y stats in {PRICES_FILE}")