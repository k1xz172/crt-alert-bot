"""
CRT (Candle Range Theory) alert bot  -  notifications only, no trading.

Logic (same as the TradingView indicator):
  1. Range candle  = the 1H candle BEFORE the latest one  -> CRH / CRL
  2. Sweep         = the latest (live) 1H candle wicks beyond CRH or CRL (one side only)
  3. Confirmation  = price is back inside the range after the sweep
  4. Entry         = a 5m fair value gap formed in the reversal direction AFTER the sweep
  5. SL            = beyond the sweep extreme, TP1 = 50% of range, TP2 = opposite side of range

Sends ONE Telegram message per pair / direction / hour.
"""
import os, sys, json, datetime as dt
import requests
import pandas as pd

# ═══════════════════════════ SETTINGS (edit these) ═══════════════════════════
PAIRS = {                      # name : Yahoo Finance ticker
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
}
ACTIVE_HOURS_UTC = (7, 21)     # only alert between these UTC hours (London open -> NY close). None = 24h
MIN_RR_TP2   = 1.5             # skip setups where TP2 is less than this many R
MIN_FVG_ATR  = 0.1             # ignore tiny gaps (fraction of 5m ATR14)
SL_BUFFER_ATR = 0.25           # extra room beyond the sweep wick (fraction of 5m ATR14)
ENTRY_MODE   = "mid"           # "mid" = 50% of the FVG, "edge" = the FVG edge nearest price
TREND_FILTER = True            # longs only above the 1H EMA, shorts only below it
EMA_LEN      = 50
MAX_AGE_MIN  = 20              # skip if the newest candle is older than this (market closed / data stale)
STATE_FILE   = "state.json"
# ═════════════════════════════════════════════════════════════════════════════


def pip_size(name):
    return 0.01 if "JPY" in name else 0.0001


def fmt(name, x):
    return f"{x:.3f}" if "JPY" in name else f"{x:.5f}"


def fetch_5m(ticker):
    import yfinance as yf
    df = yf.download(ticker, period="10d", interval="5m", progress=False, auto_adjust=False)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df.index = pd.to_datetime(df.index)
    df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    return df


def find_signal(name, df5, now):
    """Return a signal dict or None. df5 = 5m OHLC (UTC index). now = tz-aware UTC timestamp."""
    # only COMPLETED 5m candles
    df5 = df5[df5.index + pd.Timedelta(minutes=5) <= now].copy()
    if len(df5) < 100:
        return None
    if (now - (df5.index[-1] + pd.Timedelta(minutes=5))) > pd.Timedelta(minutes=MAX_AGE_MIN):
        return None  # stale data / market closed

    tr = pd.concat([df5.High - df5.Low,
                    (df5.High - df5.Close.shift()).abs(),
                    (df5.Low - df5.Close.shift()).abs()], axis=1).max(axis=1)
    atr = float(tr.rolling(14).mean().iloc[-1])

    h1 = df5.resample("1h", label="left", closed="left").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()

    live_start = now.floor("1h")
    range_start = live_start - pd.Timedelta(hours=1)
    if range_start not in h1.index:
        return None
    rc = h1.loc[range_start]
    crh, crl = float(rc.High), float(rc.Low)
    eq = (crh + crl) / 2

    lb = df5[df5.index >= live_start]          # completed 5m bars of the live 1H candle
    if len(lb) < 3:
        return None
    highs, lows, closes = lb.High.values, lb.Low.values, lb.Close.values
    swept_low, swept_high = lows.min() < crl, highs.max() > crh
    if swept_low == swept_high:                # neither, or both sides (outside bar) -> no setup
        return None
    bull = swept_low
    last_close = float(closes[-1])

    ema = h1.Close.ewm(span=EMA_LEN, adjust=False).mean()
    ema_rc = float(ema.loc[range_start])
    trend_ok = (rc.Close > ema_rc) if bull else (rc.Close < ema_rc)
    if TREND_FILTER and not trend_ok:
        return None

    if bull:
        sweep_pos = int(lows.argmin()); sweep_px = float(lows.min())
        if not (crl < last_close < crh):       # must be back inside the range
            return None
    else:
        sweep_pos = int(highs.argmax()); sweep_px = float(highs.max())
        if not (crl < last_close < crh):
            return None

    # most recent unmitigated FVG formed after the sweep extreme
    fvg = None
    for i in range(len(lb) - 1, 1, -1):
        if i - 1 < sweep_pos:
            break
        if bull:
            gap = lows[i] - highs[i - 2]
            if gap > 0 and gap >= MIN_FVG_ATR * atr:
                top, bot = float(lows[i]), float(highs[i - 2])
                if (closes[i + 1:] < bot).any():
                    continue                    # mitigated
                fvg = (i, top, bot); break
        else:
            gap = lows[i - 2] - highs[i]
            if gap > 0 and gap >= MIN_FVG_ATR * atr:
                top, bot = float(lows[i - 2]), float(highs[i])
                if (closes[i + 1:] > top).any():
                    continue
                fvg = (i, top, bot); break
    if fvg is None:
        return None
    i, top, bot = fvg

    if bull:
        entry = (top + bot) / 2 if ENTRY_MODE == "mid" else top
        sl = sweep_px - SL_BUFFER_ATR * atr
        tp1, tp2 = eq, crh
        if not (sl < entry < tp1):             # must be in the discount half
            return None
        touched = bool((lows[i + 1:] <= entry).any()) if i + 1 < len(lb) else False
    else:
        entry = (top + bot) / 2 if ENTRY_MODE == "mid" else bot
        sl = sweep_px + SL_BUFFER_ATR * atr
        tp1, tp2 = eq, crl
        if not (tp1 < entry < sl):             # must be in the premium half
            return None
        touched = bool((highs[i + 1:] >= entry).any()) if i + 1 < len(lb) else False

    risk = abs(entry - sl)
    rr1, rr2 = abs(tp1 - entry) / risk, abs(tp2 - entry) / risk
    if rr2 < MIN_RR_TP2:
        return None

    pip = pip_size(name)
    return dict(
        name=name, side="BUY" if bull else "SELL", entry=entry, sl=sl, tp1=tp1, tp2=tp2,
        rr1=rr1, rr2=rr2, risk_pips=risk / pip, crh=crh, crl=crl, sweep_px=sweep_px,
        sweep_time=lb.index[sweep_pos], fvg_time=lb.index[i], last_close=last_close,
        dist_pips=(last_close - entry) / pip * (1 if bull else -1), touched=touched,
        key=f"{name}|{live_start.isoformat()}|{'BUY' if bull else 'SELL'}",
    )


def build_message(s):
    n = s["name"]
    icon = "🟢" if s["side"] == "BUY" else "🔴"
    kind = "BUY LIMIT" if s["side"] == "BUY" else "SELL LIMIT"
    sweep_side = "low (CRL)" if s["side"] == "BUY" else "high (CRH)"
    if s["touched"]:
        status = "⚠️ Price has ALREADY traded into the entry. Check the chart - only take it if it still makes sense."
    elif s["dist_pips"] >= 0:
        status = f"Pending - price is {s['dist_pips']:.1f} pips from the entry."
    else:
        status = "⚠️ Price is already beyond the entry - check the chart before acting."
    return (
        f"{icon} {n} {kind}  (CRT 1H sweep -> 5m FVG)\n"
        f"Entry: {fmt(n, s['entry'])}\n"
        f"SL:    {fmt(n, s['sl'])}  ({s['risk_pips']:.1f} pips risk)\n"
        f"TP1:   {fmt(n, s['tp1'])}  (50% of 1H range, ~{s['rr1']:.1f}R) - take half, move SL to break-even\n"
        f"TP2:   {fmt(n, s['tp2'])}  (opposite side of 1H range, ~{s['rr2']:.1f}R)\n\n"
        f"1H range: {fmt(n, s['crl'])} - {fmt(n, s['crh'])}\n"
        f"Swept the {sweep_side} at {s['sweep_time']:%H:%M} UTC, FVG formed {s['fvg_time']:%H:%M} UTC\n"
        f"{status}\n\n"
        f"Check news and your broker's own chart (feed prices can differ by a pip or two). "
        f"Cancel if a 1H candle closes beyond the sweep. Not financial advice."
    )


def send_telegram(text):
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("[no Telegram secrets set - printing instead]\n" + text)
        return
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      data={"chat_id": chat, "text": text}, timeout=20)
    r.raise_for_status()


def load_state():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except Exception:
        return {"sent": []}


def save_state(state):
    state["sent"] = state["sent"][-300:]
    with open(STATE_FILE, "w") as f:
        json.dump(state, f)


def main():
    if "--test" in sys.argv:
        send_telegram("✅ CRT alert bot is connected. You will get trade alerts here.")
        return
    now = pd.Timestamp.now(tz="UTC")
    if ACTIVE_HOURS_UTC and not (ACTIVE_HOURS_UTC[0] <= now.hour < ACTIVE_HOURS_UTC[1]):
        print("Outside active hours."); return
    state = load_state()
    for name, ticker in PAIRS.items():
        try:
            df = fetch_5m(ticker)
            if df is None:
                print(f"{name}: no data"); continue
            sig = find_signal(name, df, now)
            if sig is None:
                print(f"{name}: no setup"); continue
            if sig["key"] in state["sent"]:
                print(f"{name}: already alerted"); continue
            send_telegram(build_message(sig))
            state["sent"].append(sig["key"])
            print(f"{name}: ALERT SENT")
        except Exception as e:
            print(f"{name}: error {e}")
    save_state(state)


if __name__ == "__main__":
    main()
