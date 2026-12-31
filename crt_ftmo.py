"""
CRT 3-CANDLE BOT for an FTMO $100k account  -  Telegram alerts only, it never places trades.

Recreates the common "Candle Range Theory + Daily/Weekly bias" indicator logic from its public description and screenshot:
  C1 = the range candle        (its high / low = CRT H / CRT L, with a 0.5 line)
  C2 = the trap candle         (wicks beyond C1's high or low, then closes back inside as a reversal candle)
  C3 = the entry candle        (the bot alerts once C3 has opened; ENTRY = C3 open)
  STOP   = the extreme of C2 (the sweep wick), as in the screenshot       TARGET = 2R by default
  Daily + Weekly bias use the rules from the indicator description.

FTMO PROTECTION BUILT IN (100k, 2-Step): daily loss limit 5% = $5,000 (floating P/L counts), max loss 10% = $10,000 static.
  Fixed lot size per instrument + a per-trade dollar-risk cap + a daily alert cap + news / Friday filters.
"""
import os, sys, io, json
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import requests

ET = ZoneInfo("America/New_York")
PRAGUE = ZoneInfo("Europe/Prague")        # FTMO's trading day resets at 00:00 Prague time

# ═══════════════════════════════ SETTINGS (edit these) ═══════════════════════════════
PROFILE = "2step"            # "2step" (daily loss 5%) or "1step" (daily loss 3%, trailing max loss)
PROFILES = {
    "2step": dict(max_risk_usd=750, max_alerts_day=3, max_alerts_instr=2, lot_mult=1.0),   # worst day = 3 x $750 = $2,250 (2.25%)
    "1step": dict(max_risk_usd=400, max_alerts_day=2, max_alerts_instr=1, lot_mult=0.5),   # worst day = 2 x $400 = $800 (0.8%)
}

INSTRUMENTS = [
    # tf = candle timeframe in minutes (15 = 15m).  active = UTC hours the bot may alert (NAS100: US session, EURUSD: London + NY).  lots = FIXED lot size (2-step profile). contract = units per 1.0 lot at FTMO (US100.cash = 1, EURUSD = 100,000).
    dict(name="NAS100", ticker="NQ=F", tf=15, lots=10.0, contract=1, unit=1.0, unit_name="pts", dec=1,
         ccys=["USD"], min_risk=6.0, active=(13, 20),
         note="Feed = Nasdaq FUTURES. FTMO's US100.cash price differs, so use the distances (pts from your own entry), not these exact prices."),
    dict(name="EURUSD", ticker="EURUSD=X", tf=15, lots=3.0, contract=100000, unit=0.0001, unit_name="pips", dec=5,
         ccys=["USD", "EUR"], min_risk=3.0, active=(7, 17), note=""),
]

RR               = 2.0           # take-profit multiple of the risk ("2:1+")
TP_MODE          = "fixed_rr"    # "fixed_rr" or "further_of_rr_and_crt" (uses the opposite CRT level if it pays more than RR)
SL_MODE          = "c2_extreme"  # "c2_extreme" = beyond the sweep wick (as in the screenshot) or "crt_level" = exactly on CRT H / CRT L
REQUIRE_CLOSE_INSIDE = True      # C2 must close back inside C1's range
ALLOW_OUTSIDE_BAR    = False     # skip C2 candles that swept BOTH sides
MIN_SWEEP_ATR    = 0.10          # C2 must poke beyond C1 by at least this x ATR (filters tiny pokes)
MIN_RANGE_ATR    = 0.60          # C1 range must be at least this x ATR
C3_CONFIRM       = True          # price must be trading on the trade side of C3's open when the alert is sent
MIN_RR_NOW       = 1.5           # skip if, entering at the CURRENT price, the same SL/TP would pay less than this
BIAS_MODE        = "block_opposite"   # "off" | "block_opposite" (default) | "require_match"  (uses the DAILY bias)
NEWS_FILTER      = True          # skip alerts close to high-impact news (FTMO funded Standard accounts forbid executions +-2 min)
NEWS_AHEAD_MIN   = 45
NEWS_BEHIND_MIN  = 10
FRIDAY_CUTOFF_UTC = 18           # no new alerts on Friday after this UTC hour (weekend-gap rules)
MAX_AGE_MIN      = 12            # skip if the newest 5m bar is older than this (market closed / feed stale)
NEWS_URL         = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
STATE_FILE       = "state_ftmo.json"
# ═════════════════════════════════════════════════════════════════════════════════════

AGG = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}


# ───────────────────────────────────────── data ─────────────────────────────────────────
def fetch_5m(ticker):
    import yfinance as yf
    df = yf.download(ticker, period="30d", interval="5m", progress=False, auto_adjust=False)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df.index = pd.to_datetime(df.index)
    df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    return df


def atr(df, n=14):
    tr = pd.concat([df.High - df.Low, (df.High - df.Close.shift()).abs(),
                    (df.Low - df.Close.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


# ───────────────────────────────────────── daily / weekly bias ─────────────────────────────────────────
def htf_completed(df5, kind):
    """Completed daily or weekly candles. The trading day rolls over at 17:00 New York time (FTMO server day)."""
    d = df5.copy()
    d.index = (df5.index.tz_convert(ET) + pd.Timedelta(hours=7)).tz_localize(None)
    r = d.resample("1D" if kind == "D" else "W-SUN").agg(AGG).dropna()
    return r.iloc[:-1]                       # drop the still-forming candle


def bias_from(x1, x0):
    """Bias rules from the indicator description. x1 = latest completed candle, x0 = the one before."""
    if x1.Close > x0.High:
        return "Bullish", "closed above the previous high"
    if x1.Close < x0.Low:
        return "Bearish", "closed below the previous low"
    broke_hi, broke_lo = x1.High > x0.High, x1.Low < x0.Low
    if broke_hi and broke_lo:
        return "Neutral", "outside bar, both sides swept"
    if broke_hi:
        return "Bearish", "failed break above the previous high"
    if broke_lo:
        return "Bullish", "failed break below the previous low"
    return "Neutral", "inside the previous range"


def get_bias(df5):
    out = {}
    for k, name in (("D", "Daily"), ("W", "Weekly")):
        c = htf_completed(df5, k)
        out[name] = bias_from(c.iloc[-1], c.iloc[-2]) if len(c) >= 2 else ("Neutral", "not enough data")
    return out


# ───────────────────────────────────────── news ─────────────────────────────────────────
def load_news(state):
    now = pd.Timestamp.now(tz="UTC")
    cache = state.get("news")
    def decode(ev):
        return [(pd.Timestamp(t), c, ti) for t, c, ti in ev]
    if cache and now - pd.Timestamp(cache["ts"]) < pd.Timedelta(minutes=60):
        return decode(cache["events"]), True
    try:
        r = requests.get(NEWS_URL, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        ev = []
        for e in r.json():
            if str(e.get("impact", "")).lower() == "high":
                t = pd.Timestamp(e["date"])
                t = t.tz_convert("UTC") if t.tzinfo else t.tz_localize("UTC")
                ev.append((t.isoformat(), e.get("country", ""), e.get("title", "")))
        state["news"] = {"ts": now.isoformat(), "events": ev}
        return decode(ev), True
    except Exception as e:
        print("news calendar unavailable:", e)
        return (decode(cache["events"]) if cache else []), False


def news_block(events, ccys, now):
    for t, c, title in events:
        if c in ccys and now - pd.Timedelta(minutes=NEWS_BEHIND_MIN) <= t <= now + pd.Timedelta(minutes=NEWS_AHEAD_MIN):
            return f"{c} {title} at {t:%H:%M} UTC"
    return None


# ───────────────────────────────────────── strategy ─────────────────────────────────────────
def time_ok(inst, now):
    if now.weekday() >= 5:
        return False
    if now.weekday() == 4 and now.hour >= FRIDAY_CUTOFF_UTC:
        return False
    return inst["active"][0] <= now.hour < inst["active"][1]


def find_signal(inst, df5, now, news_events=None, news_ok=True, max_risk_usd=750, lot_mult=1.0):
    if len(df5) < 400 or not time_ok(inst, now):
        return None
    if now - df5.index[-1] > pd.Timedelta(minutes=MAX_AGE_MIN + 5):
        return None                                                        # stale data / market closed
    tf = inst["tf"]
    tfd = pd.Timedelta(minutes=tf)
    c3_start = now.floor(f"{tf}min")
    c2_start, c1_start = c3_start - tfd, c3_start - 2 * tfd
    cs = df5.resample(f"{tf}min", label="left", closed="left").agg(AGG).dropna()
    if c1_start not in cs.index or c2_start not in cs.index:
        return None
    c1, c2 = cs.loc[c1_start], cs.loc[c2_start]
    a = float(atr(cs.loc[:c2_start]).iloc[-1])
    if not a > 0:
        return None

    swept_hi, swept_lo = c2.High > c1.High, c2.Low < c1.Low
    if swept_hi and swept_lo and not ALLOW_OUTSIDE_BAR:
        return None
    sell = bool(swept_hi and c2.Close < c2.Open)                           # bearish CRT
    buy = bool(swept_lo and c2.Close > c2.Open)                            # bullish CRT
    if sell == buy:
        return None
    if REQUIRE_CLOSE_INSIDE and not (c1.Low < c2.Close < c1.High):
        return None
    sweep = (c2.High - c1.High) if sell else (c1.Low - c2.Low)
    if sweep < MIN_SWEEP_ATR * a or (c1.High - c1.Low) < MIN_RANGE_ATR * a:
        return None

    c3 = df5[df5.index >= c3_start]                                        # C3 so far (includes the forming 5m bar)
    if len(c3) < 1:
        return None
    entry, price = float(c3.Open.iloc[0]), float(c3.Close.iloc[-1])
    c3_hi, c3_lo = float(c3.High.max()), float(c3.Low.min())

    if SL_MODE == "crt_level":
        sl = float(c1.High) if sell else float(c1.Low)
    else:
        sl = float(c2.High) if sell else float(c2.Low)
    risk = abs(sl - entry)
    if (sell and not sl > entry) or (buy and not sl < entry) or risk <= 0:
        return None
    tp = entry - RR * risk if sell else entry + RR * risk
    if TP_MODE == "further_of_rr_and_crt":
        opp = float(c1.Low) if sell else float(c1.High)
        tp = min(tp, opp) if sell else max(tp, opp)
    reward = abs(entry - tp)

    # not already stopped / targeted on C3, and C3 still confirming the idea
    if (sell and c3_hi >= sl) or (buy and c3_lo <= sl):
        return None
    if (sell and c3_lo <= tp) or (buy and c3_hi >= tp):
        return None
    if C3_CONFIRM and ((sell and price >= entry) or (buy and price <= entry)):
        return None

    # FTMO sizing / risk
    lots = round(inst["lots"] * lot_mult, 2)
    usd = lots * inst["contract"]
    risk_usd, reward_usd = usd * risk, usd * reward
    risk_now_usd = usd * abs(sl - price)
    if risk / inst["unit"] < inst["min_risk"]:
        return None
    if max(risk_usd, risk_now_usd) > max_risk_usd:
        return None
    rr_now = abs(price - tp) / abs(sl - price) if abs(sl - price) > 0 else 0
    if rr_now < MIN_RR_NOW:
        return None

    # daily / weekly bias
    bias = get_bias(df5)
    d_bias = bias["Daily"][0]
    if BIAS_MODE == "block_opposite" and ((sell and d_bias == "Bullish") or (buy and d_bias == "Bearish")):
        return None
    if BIAS_MODE == "require_match" and ((sell and d_bias != "Bearish") or (buy and d_bias != "Bullish")):
        return None

    # news
    news_msg = None
    if NEWS_FILTER:
        blocked = news_block(news_events or [], inst["ccys"], now)
        if blocked:
            return None
        if not news_ok:
            news_msg = "News calendar unavailable - check high-impact news yourself before entering."

    return dict(
        inst=inst, side="SELL" if sell else "BUY", tf=tf, entry=entry, sl=sl, tp=tp, risk=risk, reward=reward,
        lots=lots, risk_usd=risk_usd, reward_usd=reward_usd, rr=reward / risk, rr_now=rr_now,
        c1=c1, c2=c2, c1_start=c1_start, c2_start=c2_start, c3_start=c3_start, price=price,
        move_pct_r=((entry - price) if sell else (price - entry)) / risk,
        bias=bias, news_msg=news_msg, cs=cs, atr=a,
        key=f"{inst['name']}|{tf}|{c3_start.isoformat()}|{'SELL' if sell else 'BUY'}",
    )


# ───────────────────────────────────────── output ─────────────────────────────────────────
def fp(inst, x):
    return f"{x:,.{inst['dec']}f}"


def build_message(s):
    i, u = s["inst"], s["inst"]["unit_name"]
    icon = "🔴" if s["side"] == "SELL" else "🟢"
    d, w = s["bias"]["Daily"], s["bias"]["Weekly"]
    sweep_side = "high" if s["side"] == "SELL" else "low"
    lines = [
        f"{icon} {s['side']} {i['name']} · CRT {s['tf']}m",
        f"C2 swept C1's {sweep_side} and closed back inside. C3 is open.",
        "",
        f"ENTRY  at C3 open (market)  {fp(i, s['entry'])}",
        f"STOP   {fp(i, s['sl'])}   {s['risk']/i['unit']:.1f} {u}  ({'high' if s['side']=='SELL' else 'low'} of C2)",
        f"TARGET {fp(i, s['tp'])}   {s['reward']/i['unit']:.1f} {u}  ({s['rr']:.1f}R)",
        "",
        f"LOTS {s['lots']:g}  ->  risk ${s['risk_usd']:,.0f} ({s['risk_usd']/1000:.2f}% of 100k) · reward ${s['reward_usd']:,.0f}",
        f"Price now {fp(i, s['price'])}  ·  entering now gives {s['rr_now']:.1f}R",
        "",
        f"Daily bias:  {d[0]} ({d[1]})",
        f"Weekly bias: {w[0]} ({w[1]})",
    ]
    if s["news_msg"]:
        lines += ["", "⚠️ " + s["news_msg"]]
    lines += ["", "Cancel if price takes the stop before you are in. Move/close before high-impact news on a funded account.",
              "Fixed lots / risk cap set for FTMO 100k. Check your own platform's contract size. Not financial advice."]
    if i["note"]:
        lines.append(i["note"])
    return "\n".join(lines)


def render_chart(s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    i, cs, sell = s["inst"], s["cs"], s["side"] == "SELL"
    d = cs[cs.index <= s["c3_start"]].iloc[-40:]
    n = len(d)
    BG, FG, GRID = "#0b0e14", "#aab4c3", "#161c28"
    UP, DN, BLUE, AMB = "#26a69a", "#ef5350", "#4c8dff", "#ffb74d"
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=140)
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    o, h, l, c = (d[k].values for k in ("Open", "High", "Low", "Close"))
    for k in range(n):
        col = UP if c[k] >= o[k] else DN
        al = 0.55 if k == n - 1 else 1.0
        ax.vlines(k, l[k], h[k], color=col, linewidth=1.1, zorder=3, alpha=al)
        ax.add_patch(Rectangle((k - 0.34, min(o[k], c[k])), 0.68, max(abs(c[k] - o[k]), (h[k] - l[k]) * 0.03, 1e-9),
                               facecolor=col, edgecolor=col, zorder=3, alpha=al))
    xr = n + 11
    k1, k2, k3 = n - 3, n - 2, n - 1
    top = max(h[-12:].max(), s["sl"], s["tp"], s["entry"]); bot = min(l[-12:].min(), s["sl"], s["tp"], s["entry"])
    pad = (top - bot) * 0.12
    y0, y1 = bot - pad, top + pad
    ax.set_ylim(y0, y1); ax.set_xlim(-1, xr)
    crh, crl = float(s["c1"].High), float(s["c1"].Low)
    for y, t, ls in ((crh, "CRT H", "-"), (crl, "CRT L", "-"), ((crh + crl) / 2, "0.5", ":")):
        ax.hlines(y, k1, k3 + 3.2, colors="#c9d1d9", linestyles=ls, linewidth=1.0, zorder=2)
        ax.text(k3 + 3.4, y, t, color="#c9d1d9", fontsize=8, va="center")
    x0 = k3 - 0.4
    ax.add_patch(Rectangle((x0, min(s["entry"], s["sl"])), xr - x0, abs(s["sl"] - s["entry"]), facecolor=DN, alpha=0.22, zorder=1))
    ax.add_patch(Rectangle((x0, min(s["entry"], s["tp"])), xr - x0, abs(s["tp"] - s["entry"]), facecolor=UP, alpha=0.20, zorder=1))
    for y, col, ls in ((s["entry"], BLUE, "--"), (s["sl"], DN, "-"), (s["tp"], UP, "-")):
        ax.hlines(y, x0, xr, colors=col, linestyles=ls, linewidth=1.4, zorder=4)

    def tag(y, text, col, ha="right", x=None):
        ax.text(xr - 0.3 if x is None else x, y, text, color="white", fontsize=8.5, fontweight="bold", ha=ha, va="center", zorder=6,
                bbox=dict(boxstyle="round,pad=0.28", facecolor=col, edgecolor="none", alpha=0.95))
    u = i["unit_name"]
    tag(s["sl"], f"STOP  {s['risk']/i['unit']:.1f} {u}   -${s['risk_usd']:,.0f}", "#b3303a")
    tag(s["tp"], f"TARGET  {s['reward']/i['unit']:.1f} {u}   +${s['reward_usd']:,.0f}   {s['rr']:.1f}R", "#1d7f74")
    tag(s["entry"], f"ENTRY  {fp(i, s['entry'])}   ·  {s['lots']:g} lots", BLUE)
    lab_y = lambda k, hi: (h[k] + pad * 0.5) if hi else (l[k] - pad * 0.5)
    for k, t, col in ((k1, "C1", "#8b97aa"), (k2, "C2 · CRT", AMB), (k3, "C3 · entry", BLUE)):
        ax.text(k, lab_y(k, True), t, color=col, fontsize=9, fontweight="bold", ha="center", va="bottom", zorder=7)
    ax.yaxis.tick_right(); ax.tick_params(axis="y", colors=FG, labelsize=8)
    ticks = list(range(0, n, 6)); ax.set_xticks(ticks)
    ax.set_xticklabels([d.index[k].strftime("%H:%M") for k in ticks], color=FG, fontsize=8)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: fp(i, v)))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for sp in ax.spines.values(): sp.set_visible(False)
    fig.text(0.06, 0.955, f"{i['name']}  ·  {s['side']}  ·  CRT {s['tf']}m", color="white", fontsize=15, fontweight="bold")
    fig.text(0.06, 0.915, f"Daily {s['bias']['Daily'][0]}  ·  Weekly {s['bias']['Weekly'][0]}  ·  {s['rr']:.1f}R  ·  times UTC",
             color=FG, fontsize=9)
    buf = io.BytesIO(); fig.savefig(buf, format="png", facecolor=BG, bbox_inches="tight"); plt.close(fig)
    return buf.getvalue()


# ───────────────────────────────────────── telegram + state ─────────────────────────────────────────
def send_text(text):
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("[no Telegram secrets set - printing instead]\n" + text); return
    requests.post(f"https://api.telegram.org/bot{token}/sendMessage", data={"chat_id": chat, "text": text}, timeout=30).raise_for_status()


def send_signal(msg, png):
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("[no Telegram secrets set - printing instead]\n" + msg); return
    if png:
        try:
            files = {"photo": ("setup.png", png, "image/png")}
            if len(msg) <= 1000:
                requests.post(f"https://api.telegram.org/bot{token}/sendPhoto", data={"chat_id": chat, "caption": msg}, files=files, timeout=60).raise_for_status()
                return
            requests.post(f"https://api.telegram.org/bot{token}/sendPhoto", data={"chat_id": chat}, files=files, timeout=60).raise_for_status()
        except Exception as e:
            print("photo failed, sending text only:", e)
    send_text(msg)


def load_state():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except Exception:
        return {"sent": [], "day": "", "counts": {}}


def save_state(state):
    state["sent"] = state["sent"][-300:]
    with open(STATE_FILE, "w") as f:
        json.dump(state, f)


def main():
    if "--test" in sys.argv:
        send_text("✅ CRT FTMO bot is connected. 3-candle CRT alerts (entry / stop / target / lots) will arrive here.")
        return
    now = pd.Timestamp.now(tz="UTC")
    P = PROFILES[PROFILE]
    state = load_state()
    today = now.tz_convert(PRAGUE).strftime("%Y-%m-%d")           # FTMO day = 00:00 Prague time
    if state.get("day") != today:
        state["day"], state["counts"] = today, {}
    counts = state["counts"]
    active = [i for i in INSTRUMENTS if time_ok(i, now)]
    if not active:
        print("Outside active hours."); save_state(state); return
    news_events, news_ok = (load_news(state) if NEWS_FILTER else ([], True))
    for inst in active:
        name = inst["name"]
        try:
            if sum(counts.values()) >= P["max_alerts_day"]:
                print("Daily alert cap reached - staying quiet."); break
            if counts.get(name, 0) >= P["max_alerts_instr"]:
                print(f"{name}: per-instrument cap reached"); continue
            df = fetch_5m(inst["ticker"])
            if df is None:
                print(f"{name}: no data"); continue
            sig = find_signal(inst, df, now, news_events, news_ok, P["max_risk_usd"], P["lot_mult"])
            if sig is None:
                print(f"{name}: no setup"); continue
            if sig["key"] in state["sent"]:
                print(f"{name}: already alerted"); continue
            try:
                png = render_chart(sig)
            except Exception as e:
                print("chart failed:", e); png = None
            send_signal(build_message(sig), png)
            state["sent"].append(sig["key"]); counts[name] = counts.get(name, 0) + 1
            print(f"{name}: ALERT SENT")
        except Exception as e:
            print(f"{name}: error {e}")
    save_state(state)


if __name__ == "__main__":
    main()
