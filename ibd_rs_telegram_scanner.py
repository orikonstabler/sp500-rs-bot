import json
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ==============================================================================
# Configuration (override via Environment Variables / GitHub Actions Secrets)
# ==============================================================================
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()

ACCOUNT_EQUITY = float(os.getenv("ACCOUNT_EQUITY", "50000"))
RISK_PCT = float(os.getenv("RISK_PCT", "0.02"))
ATR_MULT = float(os.getenv("ATR_MULT", "2.0"))
TP_PCT = float(os.getenv("TP_PCT", "0.10"))
MAX_HOLD_DAYS = int(os.getenv("MAX_HOLD_DAYS", "20"))
EXIT_MODE = os.getenv("EXIT_MODE", "trail_no_tp").strip().lower()  # "trail_no_tp" or "fixed_10tp"

POSITIONS_FILE = os.getenv("POSITIONS_FILE", "positions.json")
FORCE_RUN = os.getenv("FORCE_RUN", "false").strip().lower() == "true"
SEND_EMPTY_REPORT = os.getenv("SEND_EMPTY_REPORT", "true").strip().lower() == "true"

NY_TZ = ZoneInfo("America/New_York")
USER_AGENT = "Mozilla/5.0 (compatible; S&P500-RS-Scanner/1.0)"


def is_market_close_window(now_ny: datetime) -> bool:
    """Guard against DST double-triggers and weekend runs."""
    if now_ny.weekday() >= 5:
        return False
    minutes = now_ny.hour * 60 + now_ny.minute
    # Allow 15:35 to 15:59 ET (covers 3:45 PM ET cron with GitHub Actions queue jitter)
    return (15 * 60 + 35) <= minutes <= (15 * 60 + 59)


def fetch_sp500_tickers() -> list[str]:
    """Fetch current S&P 500 constituents from Wikipedia with GitHub CSV fallback."""
    try:
        resp = requests.get(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
            headers={"User-Agent": USER_AGENT},
            timeout=20,
        )
        resp.raise_for_status()
        tables = pd.read_html(resp.text)
        tickers = tables[0]["Symbol"].astype(str).str.replace(".", "-", regex=False).tolist()
        if len(tickers) >= 450:
            return sorted(set(tickers))
    except Exception as exc:
        print(f"Wikipedia constituent fetch failed ({exc}), trying CSV fallback...")

    resp = requests.get(
        "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv",
        headers={"User-Agent": USER_AGENT},
        timeout=20,
    )
    resp.raise_for_status()
    from io import StringIO
    df = pd.read_csv(StringIO(resp.text))
    tickers = df["Symbol"].astype(str).str.replace(".", "-", regex=False).tolist()
    return sorted(set(tickers))


def download_ohlcv(tickers: list[str], period: str = "16mo", chunk_size: int = 100) -> dict[str, pd.DataFrame]:
    """Download daily adjusted OHLCV in chunks to avoid rate/memory issues."""
    all_tickers = sorted(set(tickers + ["SPY"]))
    data: dict[str, pd.DataFrame] = {}

    for i in range(0, len(all_tickers), chunk_size):
        batch = all_tickers[i : i + chunk_size]
        raw = yf.download(
            batch,
            period=period,
            interval="1d",
            auto_adjust=True,
            group_by="ticker",
            threads=False,
            progress=False,
        )
        if raw.empty:
            continue

        if isinstance(raw.columns, pd.MultiIndex):
            lvl0 = set(raw.columns.get_level_values(0))
            for sym in batch:
                if sym in lvl0:
                    df = raw[sym].dropna(subset=["Open", "High", "Low", "Close", "Volume"])
                    if not df.empty:
                        data[sym] = df
        else:
            df = raw.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
            if not df.empty:
                data[batch[0]] = df

        time.sleep(0.3)

    return data


def wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def wilder_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["High"]
    low = df["Low"]
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def compute_ibd_raw_rs(close: pd.Series) -> pd.Series:
    """IBD-style weighted momentum: 0.4*3M + 0.2*6M + 0.2*9M + 0.2*12M."""
    r3 = close / close.shift(63) - 1.0
    r6 = close / close.shift(126) - 1.0
    r9 = close / close.shift(189) - 1.0
    r12 = close / close.shift(252) - 1.0
    return 0.4 * r3 + 0.2 * r6 + 0.2 * r9 + 0.2 * r12


def load_positions(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception as exc:
        print(f"Warning: could not read {path}: {exc}")
        return []


def send_telegram_message(text: str) -> None:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram credentials not set. Message output:\n")
        print(text)
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    max_len = 4000
    chunks = [text[i : i + max_len] for i in range(0, len(text), max_len)] or [text]
    for chunk in chunks:
        resp = requests.post(
            url,
            json={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": chunk,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=20,
        )
        resp.raise_for_status()


def main() -> None:
    now_ny = datetime.now(NY_TZ)
    if not FORCE_RUN and not is_market_close_window(now_ny):
        print(f"Outside 15:35-15:59 ET window ({now_ny.strftime('%Y-%m-%d %H:%M %Z')}). Skipping.")
        return

    tickers = fetch_sp500_tickers()
    ohlcv = download_ohlcv(tickers)

    if "SPY" not in ohlcv or ohlcv["SPY"].empty:
        raise RuntimeError("Failed to download SPY benchmark data.")

    spy_df = ohlcv["SPY"]
    latest_bar_date = pd.Timestamp(spy_df.index[-1]).date()
    today_ny_date = now_ny.date()

    if not FORCE_RUN and latest_bar_date != today_ny_date:
        print(f"Market closed today ({today_ny_date}); latest bar is {latest_bar_date}. Skipping.")
        return

    spy_dates = spy_df.index
    raw_rs_today = {}
    raw_rs_20d = {}
    metrics = {}

    for sym in tickers:
        df = ohlcv.get(sym)
        if df is None or len(df) < 275:
            continue

        close = df["Close"]
        raw_rs = compute_ibd_raw_rs(close)
        rsi = wilder_rsi(close, 14)
        atr = wilder_atr(df, 14)

        if pd.isna(raw_rs.iloc[-1]) or pd.isna(raw_rs.iloc[-21]) or pd.isna(rsi.iloc[-1]) or pd.isna(atr.iloc[-1]):
            continue

        raw_rs_today[sym] = float(raw_rs.iloc[-1])
        raw_rs_20d[sym] = float(raw_rs.iloc[-21])

        last_row = df.iloc[-1]
        metrics[sym] = {
            "open": float(last_row["Open"]),
            "high": float(last_row["High"]),
            "low": float(last_row["Low"]),
            "close": float(last_row["Close"]),
            "volume": float(last_row["Volume"]),
            "rsi": float(rsi.iloc[-1]),
            "atr": float(atr.iloc[-1]),
        }

    if not raw_rs_today:
        raise RuntimeError("No valid stock metrics computed.")

    rs_today_rank = (pd.Series(raw_rs_today).rank(pct=True) * 98.0 + 1.0).round(2)
    rs_20d_rank = (pd.Series(raw_rs_20d).rank(pct=True) * 98.0 + 1.0).round(2)

    risk_dollars = ACCOUNT_EQUITY * RISK_PCT
    buy_signals = []

    for sym, m in metrics.items():
        rs_now = float(rs_today_rank.get(sym, 0.0))
        rs_prev = float(rs_20d_rank.get(sym, 0.0))
        dollar_vol = m["close"] * m["volume"]

        if (
            m["close"] < m["open"]            # Red day
            and m["close"] > 5.0              # Price > $5
            and dollar_vol > 20_000_000.0     # Dollar volume > $20M
            and rs_now >= 90.0                # RS >= 90
            and rs_now < rs_prev              # RS pullback vs 20 sessions ago
            and m["rsi"] < 40.0               # RSI(14) < 40
        ):
            stop_dist = ATR_MULT * m["atr"]
            if stop_dist <= 0:
                continue
            shares = int(risk_dollars // stop_dist)
            if shares <= 0:
                continue

            stop_price = m["close"] - stop_dist
            pos_val = shares * m["close"]
            buy_signals.append(
                {
                    "ticker": sym,
                    "close": m["close"],
                    "rs_now": rs_now,
                    "rs_prev": rs_prev,
                    "rsi": m["rsi"],
                    "atr": m["atr"],
                    "shares": shares,
                    "pos_val": pos_val,
                    "stop_price": stop_price,
                    "target_price": m["close"] * (1.0 + TP_PCT) if EXIT_MODE == "fixed_10tp" else None,
                }
            )

    buy_signals.sort(key=lambda x: x["rs_now"], reverse=True)

    open_positions = load_positions(POSITIONS_FILE)
    pos_alerts = []
    for pos in open_positions:
        sym = str(pos.get("ticker", "")).upper().strip()
        if not sym or sym not in ohlcv:
            continue
        df = ohlcv[sym]
        atr_series = wilder_atr(df, 14)
        cur_close = float(df["Close"].iloc[-1])
        cur_high = float(df["High"].iloc[-1])
        cur_low = float(df["Low"].iloc[-1])
        cur_atr = float(atr_series.iloc[-1])

        entry_price = float(pos.get("entry_price", cur_close))
        stop_price = float(pos.get("stop_price", entry_price - ATR_MULT * cur_atr))
        target_price = pos.get("target_price")
        target_price = float(target_price) if target_price is not None else None
        entry_date = pd.Timestamp(pos.get("entry_date", str(latest_bar_date)))
        sessions_held = int((spy_dates > entry_date).sum())
        pnl_pct = (cur_close / entry_price - 1.0) * 100.0

        status_flags = []
        new_stop = stop_price
        if EXIT_MODE == "trail_no_tp":
            candidate_stop = cur_close - ATR_MULT * cur_atr
            if candidate_stop > new_stop:
                new_stop = candidate_stop
            if cur_low <= stop_price or cur_close <= new_stop:
                status_flags.append("STOP HIT / EXIT")
        else:
            if cur_low <= stop_price or cur_close <= stop_price:
                status_flags.append("STOP HIT / EXIT")
            if target_price and (cur_high >= target_price or cur_close >= target_price):
                status_flags.append("+10% TP HIT / EXIT")

        if sessions_held >= MAX_HOLD_DAYS:
            status_flags.append(f"DAY {sessions_held} TIME EXIT")

        pos_alerts.append(
            {
                "ticker": sym,
                "close": cur_close,
                "pnl_pct": pnl_pct,
                "sessions_held": sessions_held,
                "old_stop": stop_price,
                "new_stop": new_stop,
                "target_price": target_price,
                "flags": status_flags,
            }
        )

    if not buy_signals and not pos_alerts and not SEND_EMPTY_REPORT:
        print("No buy signals or open position alerts today. Skipping Telegram send.")
        return

    mode_label = "Fixed 2.0 ATR + 10% TP" if EXIT_MODE == "fixed_10tp" else "2.0 ATR Trail (No TP)"
    lines = [
        f"<b>S&amp;P 500 IBD RS Scanner</b> ({latest_bar_date})",
        f"Mode: <code>{mode_label}</code> | Account: <b>${ACCOUNT_EQUITY:,.0f}</b> (2% = ${risk_dollars:,.0f})",
        "",
    ]

    if buy_signals:
        lines.append(f"<b>BUY SETUPS ({len(buy_signals)}):</b>")
        for s in buy_signals:
            tp_str = f" | TP: <b>${s['target_price']:.2f}</b>" if s["target_price"] else ""
            lines.append(
                f"• <b>{s['ticker']}</b> @ ${s['close']:.2f} | "
                f"Buy <b>{s['shares']} sh</b> (~${s['pos_val']:,.0f})\n"
                f"  SL: <b>${s['stop_price']:.2f}</b>{tp_str} | "
                f"RS {s['rs_now']:.0f} (was {s['rs_prev']:.0f}) | RSI {s['rsi']:.1f}"
            )
    else:
        lines.append("<b>BUY SETUPS:</b> None today.")

    if pos_alerts:
        lines.append("")
        lines.append(f"<b>OPEN POSITIONS ({len(pos_alerts)}):</b>")
        for p in pos_alerts:
            flag_str = f" — <b>{', '.join(p['flags'])}</b>" if p["flags"] else ""
            trail_note = (
                f" -> Raise SL to <b>${p['new_stop']:.2f}</b>"
                if EXIT_MODE == "trail_no_tp" and p["new_stop"] > p["old_stop"] + 0.01
                else f" | SL: ${p['new_stop']:.2f}"
            )
            tp_note = f" | TP: ${p['target_price']:.2f}" if p["target_price"] else ""
            lines.append(
                f"• <b>{p['ticker']}</b> ${p['close']:.2f} ({p['pnl_pct']:+.1f}%, Day {p['sessions_held']}/{MAX_HOLD_DAYS})"
                f"{trail_note}{tp_note}{flag_str}"
            )

    message = "\n".join(lines)
    send_telegram_message(message)
    print("Scan complete.")


if __name__ == "__main__":
    main()
