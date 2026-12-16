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
DIVIDER = "━━━━━━━━━━━━━━━━━━━━"
NUM_EMOJIS = ["1️⃣", "2️⃣", "3️⃣", "4️⃣", "5️⃣", "6️⃣", "7️⃣", "8️⃣", "9️⃣"]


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
    """Download daily adjusted OHLCV in chunks, patching missing/NaN recent days from 1h bars."""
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
        raw_1h = yf.download(
            batch,
            period="5d",
            interval="1h",
            auto_adjust=True,
            group_by="ticker",
            threads=False,
            progress=False,
        )

        lvl0_1d = set(raw.columns.get_level_values(0)) if not raw.empty and isinstance(raw.columns, pd.MultiIndex) else set()
        lvl0_1h = set(raw_1h.columns.get_level_values(0)) if not raw_1h.empty and isinstance(raw_1h.columns, pd.MultiIndex) else set()

        for sym in batch:
            df = pd.DataFrame()
            if not raw.empty:
                if isinstance(raw.columns, pd.MultiIndex):
                    if sym in lvl0_1d:
                        df = raw[sym].dropna(subset=["Open", "High", "Low", "Close", "Volume"])
                elif len(batch) == 1:
                    df = raw.dropna(subset=["Open", "High", "Low", "Close", "Volume"])

            df_1h = pd.DataFrame()
            if not raw_1h.empty:
                if isinstance(raw_1h.columns, pd.MultiIndex):
                    if sym in lvl0_1h:
                        df_1h = raw_1h[sym].dropna(subset=["Open", "High", "Low", "Close"])
                elif len(batch) == 1:
                    df_1h = raw_1h.dropna(subset=["Open", "High", "Low", "Close"])

            if not df_1h.empty:
                idx = pd.to_datetime(df_1h.index)
                if idx.tz is None:
                    idx = idx.tz_localize("UTC")
                df_1h = df_1h.copy()
                df_1h.index = idx.tz_convert("America/New_York")
                df_1h = df_1h.between_time("09:30", "16:00")
                if not df_1h.empty:
                    agg = df_1h.groupby(df_1h.index.date).agg(
                        Open=("Open", "first"),
                        High=("High", "max"),
                        Low=("Low", "min"),
                        Close=("Close", "last"),
                        Volume=("Volume", "sum"),
                    )
                    agg.index = pd.to_datetime(agg.index)
                    if df.empty:
                        df = agg
                    else:
                        df = df.copy()
                        df.index = pd.to_datetime(df.index).tz_localize(None)
                        missing_dates = agg.index.difference(df.index)
                        if not missing_dates.empty:
                            df = pd.concat([df, agg.loc[missing_dates]]).sort_index()
                        latest_1h_date = agg.index[-1]
                        if latest_1h_date in df.index and latest_1h_date >= df.index[-1]:
                            df.loc[latest_1h_date, ["Open", "High", "Low", "Close"]] = agg.loc[
                                latest_1h_date, ["Open", "High", "Low", "Close"]
                            ]
                            if agg.loc[latest_1h_date, "Volume"] > df.loc[latest_1h_date, "Volume"]:
                                df.loc[latest_1h_date, "Volume"] = agg.loc[latest_1h_date, "Volume"]

            if not df.empty:
                data[sym] = df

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
        if not isinstance(data, list):
            return []
        return [p for p in data if str(p.get("ticker", "")).upper().strip() not in ("", "EXAMPLE")]
    except Exception as exc:
        print(f"Warning: could not read {path}: {exc}")
        return []


def save_positions(path: str, positions: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(positions, f, indent=2)
        f.write("\n")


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


def fetch_latest_quote_and_atr(ticker: str) -> tuple[float, float] | None:
    """Fetch latest live price (fast_info fallback to daily close) and 14-day Wilder ATR."""
    try:
        df = yf.download(
            ticker,
            period="3mo",
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        if df.empty or len(df) < 15:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df = df.droplevel(1, axis=1)
        df = df.dropna(subset=["Open", "High", "Low", "Close"])
        if df.empty:
            return None
        atr_val = float(wilder_atr(df, 14).iloc[-1])
        close_val = float(df["Close"].iloc[-1])
        try:
            live_price = yf.Ticker(ticker).fast_info.get("lastPrice")
            if live_price is not None and not np.isnan(float(live_price)) and float(live_price) > 0:
                close_val = float(live_price)
        except Exception:
            pass
        if np.isnan(atr_val) or np.isnan(close_val) or atr_val <= 0:
            return None
        return close_val, atr_val
    except Exception as exc:
        print(f"Failed to fetch quote/ATR for {ticker}: {exc}")
        return None


def _parse_num(token: str) -> float:
    return float(token.replace("$", "").replace(",", "").strip())


def process_telegram_commands(now_ny: datetime) -> None:
    """Check Telegram getUpdates for /buy, /sell, /list, /help commands and update positions.json."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/getUpdates"
    try:
        resp = requests.get(url, params={"timeout": 5}, timeout=15)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        print(f"Warning: could not poll Telegram updates: {exc}")
        return

    updates = payload.get("result", [])
    if not updates:
        return

    positions = load_positions(POSITIONS_FILE)
    positions_changed = False
    replies: list[str] = []
    max_update_id = 0

    for upd in updates:
        max_update_id = max(max_update_id, int(upd.get("update_id", 0)))
        msg = upd.get("message") or upd.get("edited_message")
        if not msg:
            continue

        chat_id = str(msg.get("chat", {}).get("id", ""))
        if chat_id != str(TELEGRAM_CHAT_ID):
            continue

        text = str(msg.get("text", "")).strip()
        if not text.startswith("/"):
            continue

        parts = text.split()
        cmd = parts[0].split("@")[0].lower()

        if cmd in ("/help", "/start"):
            replies.append(
                "🤖 <b>Bot Commands</b>\n"
                f"{DIVIDER}\n"
                "• <code>/buy MPC</code> — Auto-fills price, size &amp; 2.0 ATR stop\n"
                "• <code>/buy MPC 344.20</code> — Uses your price, auto-computes size &amp; stop\n"
                "• <code>/buy MPC 344.20 34 315.50</code> — Exact price, shares &amp; stop\n"
                "• <code>/sell MPC</code> — Removes position from tracker\n"
                "• <code>/list</code> — Shows your tracked open positions\n\n"
                "<i>Note: Commands are processed when the bot runs (daily at 3:45 PM ET or manual run).</i>"
            )

        elif cmd in ("/list", "/positions"):
            if not positions:
                replies.append("💼 <b>Open Positions:</b> None tracked right now.")
            else:
                lines = [f"💼 <b>Tracked Positions ({len(positions)})</b>", DIVIDER]
                for idx, p in enumerate(positions):
                    badge = NUM_EMOJIS[idx] if idx < len(NUM_EMOJIS) else "🔹"
                    lines.append(
                        f"{badge} <b>{p['ticker']}</b>  •  <code>{p['shares']} sh</code> @ <code>${p['entry_price']:.2f}</code>\n"
                        f"└ 🛑 SL: <b>${p['stop_price']:.2f}</b>  |  📅 {p['entry_date']}"
                    )
                replies.append("\n".join(lines))

        elif cmd == "/buy":
            if len(parts) < 2:
                replies.append("⚠️ Usage: <code>/buy TICKER [PRICE] [SHARES] [STOP]</code>")
                continue

            ticker = parts[1].upper().replace("$", "").strip()
            entry_price = None
            shares = None
            stop_price = None

            try:
                if len(parts) >= 3:
                    entry_price = _parse_num(parts[2])
                if len(parts) >= 4:
                    shares = int(round(_parse_num(parts[3])))
                if len(parts) >= 5:
                    stop_price = _parse_num(parts[4])
            except ValueError:
                replies.append(f"⚠️ Could not parse numbers for <code>{ticker}</code>. Example: <code>/buy {ticker} 344.20 34 315.50</code>")
                continue

            if entry_price is None or shares is None or stop_price is None:
                quote = fetch_latest_quote_and_atr(ticker)
                if quote is None:
                    replies.append(
                        f"⚠️ Could not fetch market data for <b>{ticker}</b>. "
                        f"Specify full details: <code>/buy {ticker} PRICE SHARES STOP</code>"
                    )
                    continue
                live_close, live_atr = quote
                if entry_price is None:
                    entry_price = round(live_close, 2)
                stop_dist = ATR_MULT * live_atr
                if stop_price is None:
                    stop_price = round(entry_price - stop_dist, 2)
                if shares is None:
                    risk_dollars = ACCOUNT_EQUITY * RISK_PCT
                    shares = max(1, int(risk_dollars // max(entry_price - stop_price, 0.01)))

            entry_date = now_ny.strftime("%Y-%m-%d")
            new_pos = {
                "ticker": ticker,
                "entry_date": entry_date,
                "entry_price": round(float(entry_price), 2),
                "shares": int(shares),
                "stop_price": round(float(stop_price), 2),
            }
            if EXIT_MODE == "fixed_10tp":
                new_pos["target_price"] = round(entry_price * (1.0 + TP_PCT), 2)

            existing_idx = next((i for i, p in enumerate(positions) if p.get("ticker", "").upper() == ticker), None)
            if existing_idx is not None:
                positions[existing_idx] = new_pos
                action_word = "Updated"
            else:
                positions.append(new_pos)
                action_word = "Added"

            positions_changed = True
            pos_val = new_pos["shares"] * new_pos["entry_price"]
            stop_pct = (new_pos["stop_price"] / new_pos["entry_price"] - 1.0) * 100.0
            replies.append(
                f"✅ <b>{action_word} Position: {ticker}</b>\n"
                f"├ 📦 Size: <b>{new_pos['shares']} sh</b> @ <code>${new_pos['entry_price']:.2f}</code> (~${pos_val:,.0f})\n"
                f"└ 🛑 Initial SL: <b>${new_pos['stop_price']:.2f}</b> ({stop_pct:.1f}%)"
            )

        elif cmd in ("/sell", "/close"):
            if len(parts) < 2:
                replies.append("⚠️ Usage: <code>/sell TICKER</code>")
                continue
            ticker = parts[1].upper().replace("$", "").strip()
            before_count = len(positions)
            positions = [p for p in positions if str(p.get("ticker", "")).upper() != ticker]
            if len(positions) < before_count:
                positions_changed = True
                replies.append(f"🔴 <b>Closed &amp; Removed:</b> <b>{ticker}</b> from tracked positions.")
            else:
                replies.append(f"ℹ️ <b>{ticker}</b> was not in your tracked positions.")

    if positions_changed:
        save_positions(POSITIONS_FILE, positions)

    for reply in replies:
        send_telegram_message(reply)

    # Acknowledge processed updates so they are not re-read on future runs
    if max_update_id > 0:
        try:
            requests.get(url, params={"offset": max_update_id + 1, "timeout": 0}, timeout=10)
        except Exception as exc:
            print(f"Warning: could not acknowledge Telegram updates: {exc}")


def main() -> None:
    now_ny = datetime.now(NY_TZ)

    # Always process queued /buy, /sell, /list, /help commands first
    process_telegram_commands(now_ny)

    if not FORCE_RUN and not is_market_close_window(now_ny):
        print(f"Outside 15:35-15:59 ET window ({now_ny.strftime('%Y-%m-%d %H:%M %Z')}). Skipping scan.")
        return

    tickers = fetch_sp500_tickers()
    ohlcv = download_ohlcv(tickers)

    if "SPY" not in ohlcv or ohlcv["SPY"].empty:
        raise RuntimeError("Failed to download SPY benchmark data.")

    spy_df = ohlcv["SPY"]
    latest_bar_date = pd.Timestamp(spy_df.index[-1]).date()
    today_ny_date = now_ny.date()

    if not FORCE_RUN and latest_bar_date != today_ny_date:
        print(f"Market closed today ({today_ny_date}); latest bar is {latest_bar_date}. Skipping scan.")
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
            stop_pct = (stop_price / m["close"] - 1.0) * 100.0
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
                    "stop_pct": stop_pct,
                    "target_price": m["close"] * (1.0 + TP_PCT) if EXIT_MODE == "fixed_10tp" else None,
                }
            )

    buy_signals.sort(key=lambda x: x["rs_now"], reverse=True)

    open_positions = load_positions(POSITIONS_FILE)
    positions_updated = False
    pos_alerts = []

    for pos in open_positions:
        sym = str(pos.get("ticker", "")).upper().strip()
        if not sym:
            continue
        if sym not in ohlcv:
            extra = download_ohlcv([sym], period="3mo", chunk_size=1)
            if sym in extra:
                ohlcv[sym] = extra[sym]
            else:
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
            candidate_stop = round(cur_close - ATR_MULT * cur_atr, 2)
            if candidate_stop > new_stop + 0.01:
                new_stop = candidate_stop
                pos["stop_price"] = new_stop
                positions_updated = True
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

    if positions_updated:
        save_positions(POSITIONS_FILE, open_positions)

    if not buy_signals and not pos_alerts and not SEND_EMPTY_REPORT:
        print("No buy signals or open position alerts today. Skipping Telegram send.")
        return

    mode_label = "Fixed 2.0 ATR + 10% TP" if EXIT_MODE == "fixed_10tp" else "2.0 ATR Trail (No TP)"
    lines = [
        "📊 <b>S&amp;P 500 IBD RS SCANNER</b>",
        f"📅 <code>{latest_bar_date}</code>  •  🛡 <code>{mode_label}</code>",
        f"💰 Account: <b>${ACCOUNT_EQUITY:,.0f}</b>  |  Risk (2%): <b>${risk_dollars:,.0f}</b>",
        DIVIDER,
    ]

    if buy_signals:
        lines.append(f"🎯 <b>BUY SETUPS ({len(buy_signals)})</b>\n")
        for idx, s in enumerate(buy_signals):
            badge = NUM_EMOJIS[idx] if idx < len(NUM_EMOJIS) else "🔹"
            tp_str = f"  •  🎯 TP: <b>${s['target_price']:.2f}</b>" if s["target_price"] else ""
            lines.append(
                f"{badge} <b>{s['ticker']}</b>  •  <code>${s['close']:.2f}</code>\n"
                f"├ 📦 Size: <b>{s['shares']} sh</b> (~${s['pos_val']:,.0f})\n"
                f"├ 🛑 Stop: <b>${s['stop_price']:.2f}</b> ({s['stop_pct']:.1f}%){tp_str}\n"
                f"└ 📈 RS: <b>{s['rs_now']:.0f}</b> (was {s['rs_prev']:.0f})  •  RSI: <b>{s['rsi']:.1f}</b>\n"
            )
    else:
        lines.append("🎯 <b>BUY SETUPS (0)</b>")
        lines.append("😴 <i>No qualifying pullbacks today.</i>\n")

    if pos_alerts:
        lines.append(DIVIDER)
        lines.append(f"💼 <b>OPEN POSITIONS ({len(pos_alerts)})</b>\n")
        for p in pos_alerts:
            if p["flags"]:
                icon = "🚨"
            elif p["pnl_pct"] >= 0:
                icon = "🟢"
            else:
                icon = "🔴"

            trail_raised = EXIT_MODE == "trail_no_tp" and p["new_stop"] > p["old_stop"] + 0.01
            stop_line = (
                f"🔼 Trail SL: <b>${p['new_stop']:.2f}</b> <i>(raised from ${p['old_stop']:.2f})</i>"
                if trail_raised
                else f"🛑 Stop: <b>${p['new_stop']:.2f}</b>"
            )
            tp_note = f"  |  🎯 TP: ${p['target_price']:.2f}" if p["target_price"] else ""

            if p["flags"]:
                lines.append(
                    f"{icon} <b>{p['ticker']}</b>  •  <code>${p['close']:.2f}</code> (<b>{p['pnl_pct']:+.1f}%</b>)\n"
                    f"├ ⏱ Hold: Day <b>{p['sessions_held']}</b>/{MAX_HOLD_DAYS}\n"
                    f"├ {stop_line}{tp_note}\n"
                    f"└ 🚨 <b>ACTION: {', '.join(p['flags'])}</b>\n"
                )
            else:
                lines.append(
                    f"{icon} <b>{p['ticker']}</b>  •  <code>${p['close']:.2f}</code> (<b>{p['pnl_pct']:+.1f}%</b>)\n"
                    f"├ ⏱ Hold: Day <b>{p['sessions_held']}</b>/{MAX_HOLD_DAYS}\n"
                    f"└ {stop_line}{tp_note}\n"
                )

    lines.append(DIVIDER)
    lines.append("🤖 <i>Reply:</i> <code>/buy TICKER</code> • <code>/sell TICKER</code> • <code>/list</code>")

    message = "\n".join(lines)
    send_telegram_message(message)
    print("Scan complete.")


if __name__ == "__main__":
    main()
