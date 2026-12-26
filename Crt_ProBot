"""
CRT PRO  -  one combined strategy, sent to Telegram with a clean chart.  Notifications only, no trading.

WHAT IT COMBINES
  Candle Range Theory : 1H range candle -> liquidity sweep that closes back inside -> 5m fair value gap entry
  Trend               : 1H EMA direction (trade with the trend only)
  Market open timing  : London and New York kill zones (New York time)
  Order flow          : prior-session volume profile (POC), VWAP, prior-day high/low   (needs volume data)
  Market structure    : 15m candle-BODY support/resistance levels used as take-profit targets

TRADE PLAN (same on every alert)
  ENTRY = limit order at the 50% of the 5m FVG      STOP = just beyond the sweep wick
  TP1 = 1R (take half, stop to break-even)          TP2 = opposite side of the 1H range
  TP3 = next liquidity beyond the range (prior-day high/low or a 15m body level)
  An alert is only sent if the FINAL target pays at least MIN_RR and enough confluence lines up.
"""
import os, sys, io, json
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import requests

ET = ZoneInfo("America/New_York")

# ═══════════════════════════════ SETTINGS (edit these) ═══════════════════════════════
INSTRUMENTS = [
    # name, Yahoo ticker, price unit used for distances, decimals, has real volume?, note
    dict(name="NAS100", ticker="NQ=F",     unit=1.0,    unit_name="pts",  dec=1, volume=True,
         note="Price feed is Nasdaq FUTURES - on IG use the distances from current price, not the exact numbers."),
    dict(name="XAUUSD", ticker="GC=F",     unit=1.0,    unit_name="pts",  dec=1, volume=True,
         note="Price feed is gold FUTURES - on your broker use the distances from current price, not the exact numbers."),
    dict(name="EURUSD", ticker="EURUSD=X", unit=0.0001, unit_name="pips", dec=5, volume=False, note=""),
]
MIN_RR          = 4.0            # minimum R to the FINAL target. Raise to 6.0 for rarer, bigger-R setups
MIN_SCORE       = 0.67           # share of the available confluence points that must be ticked
REQUIRE_KILLZONE = True
KILLZONES_ET    = [("03:00", "06:00"), ("09:30", "12:00")]   # London, New York (New York time)
EMA_LEN         = 50             # 1H trend EMA
MIN_FVG_ATR     = 0.15           # smallest FVG accepted (x 5m ATR14)
STRONG_FVG_ATR  = 0.50           # FVG this big counts as 'strong displacement' for the score
SL_BUFFER_ATR   = 0.20           # room beyond the sweep wick (x 5m ATR14)
MAX_RISK_H1_ATR = 1.0            # skip if the stop is wider than this many 1H ATRs
MAX_AGE_MIN     = 20             # skip if data is older than this (market closed / feed stale)
STATE_FILE      = "state.json"
# ═════════════════════════════════════════════════════════════════════════════════════

AGG = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}


# ───────────────────────────────────────── data ─────────────────────────────────────────
def fetch_5m(ticker):
    import yfinance as yf
    df = yf.download(ticker, period="10d", interval="5m", progress=False, auto_adjust=False)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Open", "High", "Low", "Close"])
    df["Volume"] = df["Volume"].fillna(0.0)
    df.index = pd.to_datetime(df.index)
    df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    return df


def atr(df, n=14):
    tr = pd.concat([df.High - df.Low, (df.High - df.Close.shift()).abs(),
                    (df.Low - df.Close.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def hm(s):
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def in_killzone(now):
    if not REQUIRE_KILLZONE:
        return True
    et = now.tz_convert(ET)
    m = et.hour * 60 + et.minute
    return any(hm(a) <= m < hm(b) for a, b in KILLZONES_ET)


def trading_day(index):
    """Trading day label: rolls over at 17:00 New York time (standard FX / futures day)."""
    return (index.tz_convert(ET) + pd.Timedelta(hours=7)).normalize()


def value_area(d, bins=60, pct=0.70):
    if d.empty or d.Volume.sum() <= 0:
        return None
    lo, hi = float(d.Low.min()), float(d.High.max())
    if hi <= lo:
        return None
    vols = np.zeros(bins)
    for h_, l_, v_ in zip(d.High.values, d.Low.values, d.Volume.values):
        i0 = min(bins - 1, int((l_ - lo) / (hi - lo) * bins))
        i1 = min(bins - 1, int((h_ - lo) / (hi - lo) * bins))
        vols[i0:i1 + 1] += v_ / (i1 - i0 + 1)
    poc = int(vols.argmax())
    i_lo = i_hi = poc
    acc, tot = vols[poc], vols.sum()
    while acc < pct * tot and (i_lo > 0 or i_hi < bins - 1):
        up = vols[i_hi + 1] if i_hi < bins - 1 else -1.0
        dn = vols[i_lo - 1] if i_lo > 0 else -1.0
        if up >= dn:
            i_hi += 1; acc += up
        else:
            i_lo -= 1; acc += dn
    step = (hi - lo) / bins
    return lo + i_lo * step, lo + (i_hi + 1) * step, lo + (poc + 0.5) * step   # VAL, VAH, POC


def body_levels(df5, now, left=3, right=3):
    """Unbroken 15m support / resistance built from candle BODIES (not wicks)."""
    m15 = df5.resample("15min", label="left", closed="left").agg(AGG).dropna(subset=["Open"])
    m15 = m15[m15.index + pd.Timedelta(minutes=15) <= now]
    if len(m15) < left + right + 2:
        return [], []
    bh = np.maximum(m15.Open.values, m15.Close.values)
    bl = np.minimum(m15.Open.values, m15.Close.values)
    cl = m15.Close.values
    res, sup = [], []
    for i in range(left, len(m15) - right):
        if bh[i] >= bh[i - left:i + right + 1].max() and not (cl[i + right + 1:] > bh[i]).any():
            res.append(float(bh[i]))
        if bl[i] <= bl[i - left:i + right + 1].min() and not (cl[i + right + 1:] < bl[i]).any():
            sup.append(float(bl[i]))
    return sorted(set(res)), sorted(set(sup))


# ───────────────────────────────────────── strategy ─────────────────────────────────────────
def find_signal(inst, df5, now):
    df5 = df5[df5.index + pd.Timedelta(minutes=5) <= now].copy()          # completed 5m candles only
    if len(df5) < 300:
        return None
    if now - (df5.index[-1] + pd.Timedelta(minutes=5)) > pd.Timedelta(minutes=MAX_AGE_MIN):
        return None                                                        # stale data / market closed
    if not in_killzone(now):
        return None

    a5 = float(atr(df5).iloc[-1])
    h1 = df5.resample("1h", label="left", closed="left").agg(AGG).dropna(subset=["Open"])

    live_start = now.floor("1h")
    range_start = live_start - pd.Timedelta(hours=1)
    if range_start not in h1.index:
        return None
    hc = h1.loc[:range_start]
    if len(hc) < EMA_LEN + 5:
        return None
    rc = hc.iloc[-1]
    crh, crl = float(rc.High), float(rc.Low)
    rng = crh - crl
    if rng <= 0:
        return None
    eq = (crh + crl) / 2
    a1 = float(atr(hc).iloc[-1])

    lb = df5[df5.index >= live_start]                                      # live 1H candle (completed 5m bars)
    if len(lb) < 4:
        return None
    off = len(df5) - len(lb)
    H, L, C = lb.High.values, lb.Low.values, lb.Close.values
    swept_low, swept_high = L.min() < crl, H.max() > crh
    if swept_low == swept_high:                                            # no sweep, or both sides
        return None
    bull = bool(swept_low)
    last = float(C[-1])
    if not (crl < last < crh):                                             # must be back inside the range
        return None

    # trend filter (trade with the 1H trend only)
    ema = hc.Close.ewm(span=EMA_LEN, adjust=False).mean()
    slope = float(ema.iloc[-1] - ema.iloc[-4])
    trend_ok = (rc.Close > ema.iloc[-1] and slope > 0) if bull else (rc.Close < ema.iloc[-1] and slope < 0)
    if not trend_ok:
        return None

    sweep_pos = int(L.argmin()) if bull else int(H.argmax())
    sweep_px = float(L.min()) if bull else float(H.max())

    # newest unmitigated 5m FVG formed AFTER the sweep extreme
    fvg = None
    for i in range(len(lb) - 1, 1, -1):
        if i - 1 < sweep_pos:
            break
        if bull:
            gap = L[i] - H[i - 2]
            if gap > 0 and gap >= MIN_FVG_ATR * a5:
                top, bot = float(L[i]), float(H[i - 2])
                if (C[i + 1:] < bot).any():
                    continue
                fvg = (i, top, bot, float(gap)); break
        else:
            gap = L[i - 2] - H[i]
            if gap > 0 and gap >= MIN_FVG_ATR * a5:
                top, bot = float(L[i - 2]), float(H[i])
                if (C[i + 1:] > top).any():
                    continue
                fvg = (i, top, bot, float(gap)); break
    if fvg is None:
        return None
    fi, top, bot, gap = fvg

    entry = (top + bot) / 2
    sl = sweep_px - SL_BUFFER_ATR * a5 if bull else sweep_px + SL_BUFFER_ATR * a5
    risk = abs(entry - sl)
    if risk <= 0 or risk > MAX_RISK_H1_ATR * a1:
        return None
    if bull and not (sl < entry < eq):                                     # longs from the discount half
        return None
    if (not bull) and not (eq < entry < sl):                               # shorts from the premium half
        return None

    # ---- liquidity targets -------------------------------------------------------------
    day = trading_day(df5.index)
    cur_day = day[-1]
    prev_days = day[day < cur_day]
    pdh = pdl = None
    prior = None
    if len(prev_days):
        prior = df5[day == prev_days.max()]
        pdh, pdl = float(prior.High.max()), float(prior.Low.min())
    res, sup = body_levels(df5, now)

    if bull:
        tp1, tp2 = entry + risk, crh
        if tp2 <= tp1:
            return None
        cands = [p for p in res if p >= crh + 0.25 * rng] + ([pdh] if pdh and pdh >= crh + 0.25 * rng else [])
        tp3 = min(cands) if cands else None
        tp3_lbl = "prior-day high" if (tp3 is not None and pdh is not None and abs(tp3 - pdh) < 1e-9) else "15m resistance"
    else:
        tp1, tp2 = entry - risk, crl
        if tp2 >= tp1:
            return None
        cands = [p for p in sup if p <= crl - 0.25 * rng] + ([pdl] if pdl and pdl <= crl - 0.25 * rng else [])
        tp3 = max(cands) if cands else None
        tp3_lbl = "prior-day low" if (tp3 is not None and pdl is not None and abs(tp3 - pdl) < 1e-9) else "15m support"
    final = tp3 if tp3 is not None else tp2
    r2 = abs(tp2 - entry) / risk
    r3 = abs(tp3 - entry) / risk if tp3 is not None else None
    final_r = r3 if r3 is not None else r2
    if final_r < MIN_RR:
        return None

    # ---- confluence checklist ------------------------------------------------------------
    scored = []
    scored.append(("Range candle was a pullback candle", bool(rc.Close < rc.Open) if bull else bool(rc.Close > rc.Open)))
    scored.append(("Strong FVG displacement", gap >= STRONG_FVG_ATR * a5))
    if pdh is not None:
        took = sweep_px < pdl if bull else sweep_px > pdh
        scored.append((f"Sweep also took the prior-day {'low' if bull else 'high'}", bool(took)))
    use_vol = inst["volume"] and df5.Volume.sum() > 0
    poc = None
    if use_vol:
        cur = df5[day == cur_day]
        tpv = (cur.High + cur.Low + cur.Close) / 3
        vwap = float((tpv * cur.Volume).sum() / cur.Volume.sum()) if cur.Volume.sum() > 0 else None
        if vwap is not None:
            scored.append((f"Price {'above' if bull else 'below'} VWAP", last > vwap if bull else last < vwap))
        va = value_area(prior) if prior is not None else None
        if va is not None:
            poc = va[2]
            scored.append((f"Price {'above' if bull else 'below'} prior-day POC", last > poc if bull else last < poc))
    n_ok = sum(1 for _, ok in scored if ok)
    pct = n_ok / len(scored)
    if pct < MIN_SCORE:
        return None

    mandatory = [
        f"1H sweep of the {'low' if bull else 'high'}, closed back inside",
        "5m FVG formed after the sweep",
        f"Trend {'up' if bull else 'down'} (1H EMA{EMA_LEN})",
        f"Entry in the {'discount' if bull else 'premium'} half of the range",
        "Inside the London / New York kill zone" if REQUIRE_KILLZONE else "Time window not required",
    ]
    touched = bool((L[fi + 1:] <= entry).any()) if bull and fi + 1 < len(lb) else \
              bool((H[fi + 1:] >= entry).any()) if (not bull) and fi + 1 < len(lb) else False

    return dict(
        inst=inst, side="BUY" if bull else "SELL", entry=entry, sl=sl, risk=risk,
        tp1=tp1, tp2=tp2, tp3=tp3, tp3_lbl=tp3_lbl, r2=r2, r3=r3, final_r=final_r,
        crh=crh, crl=crl, sweep_px=sweep_px, sweep_i=off + sweep_pos, fvg_i=off + fi, fvg_top=top, fvg_bot=bot,
        mandatory=mandatory, scored=scored, n_ok=n_ok, pct=pct, grade="A+" if pct >= 0.85 else "A",
        last=last, dist=(last - entry) / inst["unit"] * (1 if bull else -1), touched=touched,
        expires=live_start + pd.Timedelta(hours=1), df=df5,
        key=f"{inst['name']}|{live_start.isoformat()}|{'BUY' if bull else 'SELL'}",
    )


# ───────────────────────────────────────── output ─────────────────────────────────────────
def fp(inst, x):
    return f"{x:,.{inst['dec']}f}"


def build_message(s):
    i = s["inst"]
    u = i["unit_name"]
    icon = "🟢" if s["side"] == "BUY" else "🔴"
    if s["touched"]:
        status = "⚠️ Price already traded into the entry - check the chart before acting."
    elif s["dist"] >= 0:
        status = f"Price now {fp(i, s['last'])} ({s['dist']:.1f} {u} {'above' if s['side']=='BUY' else 'below'} entry)"
    else:
        status = "⚠️ Price is already beyond the entry - check the chart before acting."
    lines = [
        f"{icon} {s['side']} LIMIT · {i['name']}",
        f"Grade {s['grade']} · confluence {s['n_ok']}/{len(s['scored'])} · up to {s['final_r']:.1f}R",
        "",
        f"ENTRY  {fp(i, s['entry'])}",
        f"STOP   {fp(i, s['sl'])}   ({s['risk']/i['unit']:.1f} {u})",
        f"TP1    {fp(i, s['tp1'])}   1.0R · take half, stop to break-even",
        f"TP2    {fp(i, s['tp2'])}   {s['r2']:.1f}R · 1H range {'high' if s['side']=='BUY' else 'low'}",
    ]
    if s["tp3"] is not None:
        lines.append(f"TP3    {fp(i, s['tp3'])}   {s['r3']:.1f}R · {s['tp3_lbl']}")
    lines.append("")
    lines += [f"✓ {t}" for t in s["mandatory"]]
    lines += [f"{'✓' if ok else '✗'} {t}" for t, ok in s["scored"]]
    lines += ["", status,
              f"Valid until {s['expires']:%H:%M} UTC. Cancel if TP1 is hit before you are filled, "
              f"or a 1H candle closes beyond the sweep."]
    if i["note"]:
        lines.append(i["note"])
    lines.append("Not financial advice.")
    return "\n".join(lines)


def render_chart(s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    i, df = s["inst"], s["df"]
    bull = s["side"] == "BUY"
    N, EXT = 84, 30
    d = df.iloc[-N:]
    n = len(d)
    off = len(df) - n
    BG, FG, GRID = "#0b0e14", "#aab4c3", "#161c28"
    UP, DN, BLUE, AMB = "#26a69a", "#ef5350", "#4c8dff", "#ffb74d"

    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=140)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    o, h, l, c = (d[k].values for k in ("Open", "High", "Low", "Close"))
    for k in range(n):
        col = UP if c[k] >= o[k] else DN
        ax.vlines(k, l[k], h[k], color=col, linewidth=1.0, zorder=3)
        ax.add_patch(Rectangle((k - 0.34, min(o[k], c[k])), 0.68, max(abs(c[k] - o[k]), (h[k] - l[k]) * 0.03, 1e-9),
                               facecolor=col, edgecolor=col, zorder=3))

    xr = n + EXT
    entry, sl = s["entry"], s["sl"]
    top = max(h.max(), s["tp2"], entry, sl)
    bot = min(l.min(), s["tp2"], entry, sl)
    span = top - bot
    if s["tp3"] is not None and bot - 0.45 * span <= s["tp3"] <= top + 0.45 * span:
        top, bot = max(top, s["tp3"]), min(bot, s["tp3"])
        span = top - bot
    pad = span * 0.08
    y0, y1 = bot - pad, top + pad
    ax.set_ylim(y0, y1)
    ax.set_xlim(-1, xr)

    final = s["tp3"] if s["tp3"] is not None else s["tp2"]
    x0 = n - 0.5
    ax.add_patch(Rectangle((x0, min(entry, final)), xr - x0, abs(final - entry), facecolor=UP, alpha=0.10, zorder=1))
    ax.add_patch(Rectangle((x0, min(entry, sl)), xr - x0, abs(sl - entry), facecolor=DN, alpha=0.16, zorder=1))
    fx = s["fvg_i"] - off
    ax.add_patch(Rectangle((fx - 1, s["fvg_bot"]), xr - (fx - 1), s["fvg_top"] - s["fvg_bot"],
                           facecolor=BLUE, alpha=0.20, zorder=2))
    for y, t in ((s["crh"], "1H range high"), (s["crl"], "1H range low")):
        ax.hlines(y, 0, xr, colors="#7d8aa0", linestyles="--", linewidth=0.8, zorder=2)
        ax.text(0.3, y, t, color="#7d8aa0", fontsize=7.5, va="bottom")

    def line(y, col, lw=1.4, ls="-"):
        ax.hlines(y, x0 - 8, xr, colors=col, linewidth=lw, linestyles=ls, zorder=4)

    def tag(y, text, col):
        ax.text(xr - 0.4, y, text, color="white", fontsize=8.5, fontweight="bold", ha="right", va="center", zorder=6,
                bbox=dict(boxstyle="round,pad=0.28", facecolor=col, edgecolor="none", alpha=0.95))

    line(entry, BLUE, 1.6, "--")
    line(sl, DN, 1.4)
    line(s["tp1"], UP, 1.0, ":")
    line(s["tp2"], UP, 1.4)
    tag(entry, f"ENTRY  {fp(i, entry)}", BLUE)
    tag(sl, f"STOP  {fp(i, sl)}", "#b3303a")
    tag(s["tp1"], f"TP1  1.0R  {fp(i, s['tp1'])}", "#1d7f74")
    tag(s["tp2"], f"TP2  {s['r2']:.1f}R  {fp(i, s['tp2'])}", "#1d7f74")
    if s["tp3"] is not None:
        if y0 <= s["tp3"] <= y1:
            line(s["tp3"], UP, 1.4)
            tag(s["tp3"], f"TP3  {s['r3']:.1f}R  {fp(i, s['tp3'])}", "#1d7f74")
        else:
            ytxt = y1 - pad * 0.5 if bull else y0 + pad * 0.5
            tag(ytxt, f"TP3 {'↑' if bull else '↓'} {s['r3']:.1f}R  {fp(i, s['tp3'])}", "#1d7f74")

    sx = s["sweep_i"] - off
    if 0 <= sx < n:
        ax.annotate("sweep", xy=(sx, s["sweep_px"]), xytext=(max(sx - 9, 1), s["sweep_px"] + (-1 if bull else 1) * pad * 1.3),
                    color=AMB, fontsize=8.5, fontweight="bold",
                    arrowprops=dict(arrowstyle="-|>", color=AMB, lw=1.2), zorder=6)

    ax.yaxis.tick_right()
    ax.tick_params(axis="y", colors=FG, labelsize=8)
    ax.set_yticks(np.linspace(y0, y1, 7))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: fp(i, v)))
    ticks = list(range(0, n, 12))
    ax.set_xticks(ticks)
    ax.set_xticklabels([d.index[k].strftime("%H:%M") for k in ticks], color=FG, fontsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.text(0.06, 0.955, f"{i['name']}  ·  {s['side']} LIMIT  ·  5m", color="white", fontsize=15, fontweight="bold")
    fig.text(0.06, 0.915, f"Grade {s['grade']}   ·   confluence {s['n_ok']}/{len(s['scored'])}   ·   up to {s['final_r']:.1f}R   ·   times UTC",
             color=FG, fontsize=9)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


# ───────────────────────────────────────── telegram + state ─────────────────────────────────────────
def send_text(text):
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("[no Telegram secrets set - printing instead]\n" + text)
        return
    requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                  data={"chat_id": chat, "text": text}, timeout=30).raise_for_status()


def send_signal(msg, png):
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("[no Telegram secrets set - printing instead]\n" + msg)
        return
    if png:
        try:
            if len(msg) <= 1000:
                requests.post(f"https://api.telegram.org/bot{token}/sendPhoto", data={"chat_id": chat, "caption": msg},
                              files={"photo": ("setup.png", png, "image/png")}, timeout=60).raise_for_status()
                return
            requests.post(f"https://api.telegram.org/bot{token}/sendPhoto", data={"chat_id": chat},
                          files={"photo": ("setup.png", png, "image/png")}, timeout=60).raise_for_status()
        except Exception as e:
            print("photo failed, sending text only:", e)
    send_text(msg)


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
        send_text("✅ CRT PRO bot is connected. Trade alerts with a chart will arrive here.")
        return
    now = pd.Timestamp.now(tz="UTC")
    state = load_state()
    for inst in INSTRUMENTS:
        name = inst["name"]
        try:
            df = fetch_5m(inst["ticker"])
            if df is None:
                print(f"{name}: no data"); continue
            sig = find_signal(inst, df, now)
            if sig is None:
                print(f"{name}: no setup"); continue
            if sig["key"] in state["sent"]:
                print(f"{name}: already alerted"); continue
            try:
                png = render_chart(sig)
            except Exception as e:
                print("chart failed:", e); png = None
            send_signal(build_message(sig), png)
            state["sent"].append(sig["key"])
            print(f"{name}: ALERT SENT")
        except Exception as e:
            print(f"{name}: error {e}")
    save_state(state)


if __name__ == "__main__":
    main()
