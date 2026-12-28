#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ALTIN BOT V3 - 1 saatlik EMA200 + kirilim + ATR trailing stop

V2 degisiklikleri:
- Uc maliyet senaryosu AYNI parametre yolunu ve AYNI islemleri kullanir.
- Parametre seciminde sabit referans maliyeti (SELECTION_COST) kullanilir.
- Haftalik/aylik getiri, islem giris haftasina gore degil, saatlik MTM equity
  serisinden hesaplanir.
- Kapanis bazli DD ve mum ici yaklasik adverse DD ayri raporlanir.
- Ilk canli calismada mevcut veri araliginin tamamini replay eder; veri seti
  baslamadan once acilmis pozisyonlari yine de bilemez.
- Kayitlarda risk ve maliyet acikca saklanir.

UYARI:
- Emir gondermez; yalnizca teorik sinyal/pozisyon takibi yapar.
- Yahoo GC=F vadeli altin kontratidir, spot XAU/USD degildir.
- COSTS degerleri giris+cikis toplam (round-trip) $/ons maliyet varsayimidir.
"""

import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

COSTS = [0.50, 1.00, 1.50]       # round-trip toplam maliyet, $/ons
SELECTION_COST = 1.00            # uc senaryoda da sabit parametre secim maliyeti
RISK = 0.01                      # islem basina sermaye riski
TRAIN_DAYS = 90
TEST_DAYS = 7
MIN_TRADES = 8
HOUR = pd.Timedelta(hours=1)
STATE_FILE = Path(os.getenv("STATE_FILE", "altin_state.json"))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "altin_cikti_v3"))

GRID = list(itertools.product(
    [24, 48, 72],       # kirilim penceresi (saat)
    [1.5, 2.0, 3.0],    # ilk stop ATR kati
    [2.0, 3.0, 4.0],    # trailing stop ATR kati
))


# ------------------------------- DATA --------------------------------

def load_data(csv_path=None, period="700d"):
    if csv_path:
        d = pd.read_csv(csv_path)
        d.columns = [str(c).strip().lower() for c in d.columns]
        required = {"time", "open", "high", "low", "close"}
        missing = required - set(d.columns)
        if missing:
            raise ValueError(f"CSV eksik sutunlar: {sorted(missing)}")
        d.index = pd.to_datetime(d.pop("time"), utc=True, errors="coerce")
    else:
        try:
            import yfinance as yf
        except ImportError as exc:
            raise SystemExit("yfinance kurulu degil: pip install yfinance") from exc
        d = yf.download(
            "GC=F", interval="1h", period=period,
            progress=False, auto_adjust=False
        )
        if d.empty:
            raise SystemExit("Yahoo Finance veri indirmedi. --csv ile veri verin.")
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d.columns = [str(c).strip().lower().replace(" ", "_") for c in d.columns]
        d.index = pd.to_datetime(d.index, utc=True)

    d = d[["open", "high", "low", "close"]].copy()
    for col in d.columns:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d[~d.index.isna()].dropna()
    d = d[~d.index.duplicated(keep="last")].sort_index()

    if d.empty:
        raise ValueError("Gecerli OHLC veri bulunamadi.")
    if (d[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC fiyatlari pozitif olmali.")
    if (d["high"] < d[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("High degeri OHLC degerlerinden dusuk olan mum var.")
    if (d["low"] > d[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("Low degeri OHLC degerlerinden yuksek olan mum var.")

    # Yalnizca tamamen kapanmis saatlik mumlar.
    now = pd.Timestamp.now(tz="UTC")
    d = d[d.index + HOUR <= now]
    if len(d) < TRAIN_DAYS * 24 + 250:
        raise ValueError(
            f"Yetersiz veri: {len(d)} kapanmis mum. 90 gun egitim ve isinma verisi gerekli."
        )
    return d


# ---------------------------- INDICATORS -----------------------------

def indicators(d, n):
    prev_close = d["close"].shift(1)
    tr = pd.concat([
        d["high"] - d["low"],
        (d["high"] - prev_close).abs(),
        (d["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    ema = d["close"].ewm(span=200, adjust=False).mean()
    prior_high = d["high"].rolling(n).max().shift(1)
    prior_low = d["low"].rolling(n).min().shift(1)

    long_signal = (d["close"] > prior_high) & (d["close"] > ema)
    short_signal = (d["close"] < prior_low) & (d["close"] < ema)
    sig = long_signal.astype(int) - short_signal.astype(int)
    sig.iloc[:200] = 0
    return sig.to_numpy(dtype=np.int8), atr.to_numpy(dtype=float)


def build_cache(d):
    cache = {n: indicators(d, n) for n in sorted({p[0] for p in GRID})}
    # ATR ayni n'den bagimsiz; acik ve deterministik ortak dizi.
    atr = cache[min(cache)][1]
    return cache, atr


# ----------------------------- TRADING -------------------------------

def open_position(direction, price, risk, trail_k, time):
    return {
        "dir": int(direction),
        "entry": float(price),
        "risk": float(risk),
        "tr_k": float(trail_k),
        "stop": float(price - direction * risk),
        "best": float(price),
        "time": pd.Timestamp(time).isoformat(),
    }


def manage_position(pos, open_, high, low, atr):
    """Once mevcut stop kontrol edilir; stop calismazsa trailing kapanista guncellenir."""
    direction = pos["dir"]
    adverse = low if direction == 1 else high

    if direction * (adverse - pos["stop"]) <= 0:
        if direction * (open_ - pos["stop"]) <= 0:
            return float(open_)  # stop seviyesinin ote tarafinda gap
        return float(pos["stop"])

    if direction == 1:
        pos["best"] = float(max(pos["best"], high))
    else:
        pos["best"] = float(min(pos["best"], low))

    new_stop = float(pos["best"] - direction * pos["tr_k"] * atr)
    if direction == 1:
        pos["stop"] = float(max(pos["stop"], new_stop))
    else:
        pos["stop"] = float(min(pos["stop"], new_stop))
    return None


def side(direction):
    return "AL" if int(direction) == 1 else "SAT"


def make_record(pos, exit_time, exit_price, cost, still_open=False):
    gross = pos["dir"] * (float(exit_price) - pos["entry"])
    pnl = gross - cost
    risk = float(pos["risk"])
    return {
        "entry_time": pd.Timestamp(pos["time"]),
        "exit_time": pd.Timestamp(exit_time),
        "dir": int(pos["dir"]),
        "entry": float(pos["entry"]),
        "exit": float(exit_price),
        "risk": risk,
        "cost": float(cost),
        "gross_pnl": float(gross),
        "pnl": float(pnl),
        "r": float(pnl / risk) if risk > 0 else np.nan,
        "open": bool(still_open),
    }


def simulate_one_setting(d, params):
    """Parametre seciminde kullanilan maliyetsiz ham trade dizisi."""
    n, sl_k, trail_k = params
    sig, atr = indicators(d, n)
    o, h, l = (d[k].to_numpy() for k in ("open", "high", "low"))
    trades, pos = [], None

    for i in range(1, len(d)):
        if pos is None and sig[i - 1] != 0 and np.isfinite(atr[i - 1]):
            distance = float(sl_k * atr[i - 1])
            if distance > 0:
                pos = open_position(sig[i - 1], o[i], distance, trail_k, d.index[i])

        if pos is not None:
            exit_price = manage_position(pos, o[i], h[i], l[i], atr[i])
            if exit_price is not None:
                trades.append({
                    "entry_time": pd.Timestamp(pos["time"]),
                    "exit_time": d.index[i],
                    "dir": pos["dir"],
                    "entry": pos["entry"],
                    "exit": exit_price,
                    "risk": pos["risk"],
                })
                pos = None

    if pos is not None:
        trades.append({
            "entry_time": pd.Timestamp(pos["time"]),
            "exit_time": pd.NaT,
            "dir": pos["dir"],
            "entry": pos["entry"],
            "exit": np.nan,
            "risk": pos["risk"],
        })

    return pd.DataFrame(trades, columns=[
        "entry_time", "exit_time", "dir", "entry", "exit", "risk"
    ])


def choose_parameters(d, all_trades, end_time, selection_cost=SELECTION_COST):
    """end_time'dan onceki son kapanisla mark-to-market; gelecek veri kullanmaz."""
    end_time = pd.Timestamp(end_time)
    start_time = end_time - pd.Timedelta(days=TRAIN_DAYS)
    mark_idx = d.index.searchsorted(end_time, side="left") - 1
    if mark_idx < 0:
        return None
    mark_price = float(d["close"].iloc[mark_idx])

    best_params, best_score = None, 0.0
    for params, trades in all_trades.items():
        if trades.empty:
            continue
        w = trades[
            (trades["entry_time"] >= start_time) &
            (trades["entry_time"] < end_time)
        ]
        if len(w) < MIN_TRADES:
            continue

        closed = w["exit_time"].notna() & (w["exit_time"] < end_time)
        px = w["exit"].where(closed, mark_price)
        r = (w["dir"] * (px - w["entry"]) - selection_cost) / w["risk"]
        score = float(r.sum())
        if score > best_score:
            best_score, best_params = score, params

    return best_params


def process_bars(d, state, all_trades, execution_cost, cache=None, atr_all=None):
    """Backtest/canli ortak motor; sinyal mum kapanisinda, giris sonraki mum acilisinda."""
    if cache is None or atr_all is None:
        cache, atr_all = build_cache(d)

    o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    last_time = pd.Timestamp(state["last"])
    start_i = d.index.searchsorted(last_time, side="right")
    events, completed = [], []

    for i in range(start_i, len(d)):
        pending = state.get("pending")
        if pending:
            pos = open_position(
                pending["dir"], o[i], pending["risk"],
                pending["tr_k"], d.index[i]
            )
            state["pos"] = pos
            state["pending"] = None
            events.append((d.index[i], f"GIRIS {side(pos['dir'])} @ {o[i]:.2f} | stop {pos['stop']:.2f}"))

        pos = state.get("pos")
        if pos is not None:
            old_stop = pos["stop"]
            exit_price = manage_position(pos, o[i], h[i], l[i], atr_all[i])
            if exit_price is not None:
                tr = make_record(pos, d.index[i], exit_price, execution_cost)
                completed.append(tr)
                prefix = "[IZLEME] " if pos.get("shadow") else ""
                events.append((d.index[i], prefix + f"CIKIS {side(pos['dir'])} @ {exit_price:.2f} | {tr['r']:+.2f}R"))
                state["pos"] = None
            elif pos["stop"] != old_stop:
                prefix = "[IZLEME] " if pos.get("shadow") else ""
                events.append((d.index[i], prefix + f"STOP {old_stop:.2f} -> {pos['stop']:.2f}"))

        decision_time = d.index[i] + HOUR
        next_pick = state.get("next_pick")
        if next_pick is None or decision_time >= pd.Timestamp(next_pick):
            params = choose_parameters(d, all_trades, decision_time, SELECTION_COST)
            state["params"] = list(params) if params else None
            state["next_pick"] = (decision_time + pd.Timedelta(days=TEST_DAYS)).isoformat()

        params = state.get("params")
        if params and state.get("pos") is None and state.get("pending") is None:
            params = tuple(params)
            sig, atr = cache[params[0]]
            if sig[i] != 0 and np.isfinite(atr[i]) and atr[i] > 0:
                direction = int(sig[i])
                distance = float(params[1] * atr[i])
                state["pending"] = {
                    "dir": direction,
                    "risk": distance,
                    "tr_k": float(params[2]),
                }
                events.append((decision_time, f"SINYAL {side(direction)}; sonraki mum acilisinda giris | kapanis {c[i]:.2f}"))

        state["last"] = d.index[i].isoformat()

    return events, completed


# ----------------------------- BACKTEST ------------------------------

def backtest(d, all_trades, cost, first_test_time, cache=None, atr_all=None):
    initial = choose_parameters(d, all_trades, first_test_time, SELECTION_COST)
    state = {
        "last": (pd.Timestamp(first_test_time) - HOUR).isoformat(),
        "params": list(initial) if initial else None,
        "next_pick": (pd.Timestamp(first_test_time) + pd.Timedelta(days=TEST_DAYS)).isoformat(),
        "pos": None,
        "pending": None,
    }
    _, trades = process_bars(
        d, state, all_trades, cost, cache=cache, atr_all=atr_all
    )
    if state.get("pos") is not None:
        trades.append(make_record(
            state["pos"], d.index[-1], d["close"].iloc[-1],
            cost, still_open=True
        ))
    return pd.DataFrame(trades)


# ------------------------ EQUITY / DRAWDOWN --------------------------

def build_equity_curve(d, trades, cost):
    """
    Saatlik kapanis MTM equity. Round-trip maliyet giriste hesaba katilir.
    Acik pozisyon son mum kapanisindan degerlenir.
    """
    equity = pd.Series(1.0, index=d.index, dtype=float)
    base = 1.0

    if trades.empty:
        return equity

    ordered = trades.sort_values("entry_time")
    for x in ordered.itertuples():
        start = pd.Timestamp(x.entry_time)
        end = pd.Timestamp(x.exit_time)
        bars = d.loc[(d.index >= start) & (d.index <= end)]
        if bars.empty or x.risk <= 0:
            continue

        for j, (ts, bar) in enumerate(bars.iterrows()):
            is_exit_bar = (j == len(bars) - 1 and not x.open)
            mark = float(x.exit) if is_exit_bar else float(bar["close"])
            r_mtm = (x.dir * (mark - x.entry) - cost) / x.risk
            equity.loc[ts] = base * (1 + RISK * r_mtm)

        if not x.open:
            base *= (1 + RISK * x.r)
            equity.loc[end:] = base
        else:
            # Acik pozisyon icin base sabit; son mum MTM degeri korunur.
            pass

    return equity.ffill().fillna(1.0)


def drawdown_metrics(d, trades, cost, equity):
    close_dd = float((equity / equity.cummax() - 1).min())

    # Mum ici adverse fiyat DD; intrabar high/low sirasi OHLC'den bilinemez.
    peak = 1.0
    worst = 0.0
    base = 1.0

    for x in trades.sort_values("entry_time").itertuples():
        bars = d.loc[(d.index >= x.entry_time) & (d.index <= x.exit_time)]
        if bars.empty or x.risk <= 0:
            continue
        for j, (ts, bar) in enumerate(bars.iterrows()):
            last_closed = (j == len(bars) - 1 and not x.open)
            if last_closed:
                adverse = float(x.exit)
                favorable = float(x.exit)
            elif x.dir == 1:
                adverse, favorable = float(bar["low"]), float(bar["high"])
            else:
                adverse, favorable = float(bar["high"]), float(bar["low"])

            fav_r = (x.dir * (favorable - x.entry) - cost) / x.risk
            adv_r = (x.dir * (adverse - x.entry) - cost) / x.risk
            peak = max(peak, base * (1 + RISK * fav_r))
            adverse_equity = base * (1 + RISK * adv_r)
            if peak > 0:
                worst = min(worst, adverse_equity / peak - 1)

        if not x.open:
            base *= (1 + RISK * x.r)
            peak = max(peak, base)

    return close_dd, float(worst)


def period_returns(equity, freq):
    sampled = equity.resample(freq).last().dropna()
    if sampled.empty:
        return pd.Series(dtype=float)
    previous = sampled.shift(1)
    previous.iloc[0] = 1.0
    return sampled / previous - 1.0


def stats_counts(returns):
    return {
        "positive": int((returns > 0).sum()),
        "negative": int((returns < 0).sum()),
        "flat": int((returns == 0).sum()),
    }


# -------------------------------- REPORT -----------------------------

def report(d, output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    min_required = TRAIN_DAYS * 24 + 250
    if len(d) < min_required:
        raise ValueError(f"Yetersiz veri: en az {min_required} saatlik mum gerekli.")

    print("Parametre egitimi icin tum GRID simulasyonlari hazirlaniyor...")
    all_trades = {p: simulate_one_setting(d, p) for p in GRID}
    cache, atr_all = build_cache(d)

    test_start = max(
        d.index[0] + pd.Timedelta(days=TRAIN_DAYS),
        d.index[-1] - pd.Timedelta(days=365)
    )
    first_i = d.index.searchsorted(test_start, side="left")
    if first_i >= len(d):
        raise ValueError("Test baslangici veri araligi disinda.")
    first = d.index[first_i]
    test_data = d.loc[first:]

    print(f"Test donemi: {first:%Y-%m-%d} -> {d.index[-1]:%Y-%m-%d}")
    print(f"Parametre secim maliyeti tum senaryolarda sabit: {SELECTION_COST:.2f} $/ons")
    print("Bu nedenle maliyet senaryolari ayni sinyal/parametre yolunu kullanir.")
    print("Veri: GC=F vadeli altin; spot XAU/USD ile birebir ayni degildir.")

    summary_rows = []
    reference_trade_keys = None

    for cost in COSTS:
        trades = backtest(
            d, all_trades, cost, first, cache=cache, atr_all=atr_all
        )
        if trades.empty:
            print(f"\nCOST {cost:.2f}: islem yok")
            summary_rows.append({"cost": cost, "trades": 0})
            continue

        # Islem kimlikleri maliyetler arasinda ayni mi kontrol et.
        keys = list(zip(
            trades["entry_time"].astype(str),
            trades["exit_time"].astype(str),
            trades["dir"].astype(int),
        ))
        if reference_trade_keys is None:
            reference_trade_keys = keys
        elif keys != reference_trade_keys:
            print("UYARI: Maliyet senaryolari arasinda islem listesi farkli cikti.")

        closed = trades[~trades["open"]].copy()
        equity = build_equity_curve(test_data, trades, cost)
        close_dd, intrabar_dd = drawdown_metrics(test_data, trades, cost, equity)
        weekly = period_returns(equity, "W-FRI")
        monthly = period_returns(equity, "ME")
        wstats = stats_counts(weekly)
        mstats = stats_counts(monthly)

        final_return = float((equity.iloc[-1] - 1) * 100)
        if not closed.empty:
            win_rate = float((closed["pnl"] > 0).mean() * 100)
            gp = float(closed.loc[closed["pnl"] > 0, "pnl"].sum())
            gl = float(-closed.loc[closed["pnl"] < 0, "pnl"].sum())
            pf = gp / gl if gl > 0 else float("inf")
            avg_r = float(closed["r"].mean())
        else:
            win_rate, pf, avg_r = np.nan, np.nan, np.nan

        long = closed[closed["dir"] == 1]
        short = closed[closed["dir"] == -1]

        print(f"\nCOST {cost:.2f} $/ons")
        print(
            f"  Islem: {len(trades)} | kapanan: {len(closed)} | "
            f"acik: {int(trades['open'].sum())} | kazanma: %{win_rate:.1f}"
        )
        print(f"  PF: {pf:.2f} | getiri: {final_return:+.2f}% | kapanis DD: {close_dd*100:.2f}%")
        print(f"  Mum-ici yaklasik adverse DD: {intrabar_dd*100:.2f}% | ortalama: {avg_r:+.2f}R")
        print(
            f"  Haftalik MTM: +{wstats['positive']} / -{wstats['negative']} / "
            f"0:{wstats['flat']}"
        )
        print(
            f"  Aylik MTM: +{mstats['positive']} / -{mstats['negative']} / "
            f"0:{mstats['flat']}"
        )
        print(f"  AL: {len(long)} kapanan | {long['r'].sum():+.2f}R")
        print(f"  SAT: {len(short)} kapanan | {short['r'].sum():+.2f}R")

        trades.to_csv(output_dir / f"islemler_{cost:.2f}.csv", index=False)
        equity.rename("equity").to_csv(output_dir / f"equity_{cost:.2f}.csv")
        weekly.rename("weekly_return").to_csv(output_dir / f"haftalik_{cost:.2f}.csv")
        monthly.rename("monthly_return").to_csv(output_dir / f"aylik_{cost:.2f}.csv")

        summary_rows.append({
            "cost": cost,
            "trades": len(trades),
            "closed_trades": len(closed),
            "open_trades": int(trades["open"].sum()),
            "win_rate_pct": win_rate,
            "profit_factor": pf,
            "return_pct": final_return,
            "close_drawdown_pct": close_dd * 100,
            "intrabar_adverse_dd_pct": intrabar_dd * 100,
            "avg_closed_R": avg_r,
            "long_R": float(long["r"].sum()),
            "short_R": float(short["r"].sum()),
            "positive_weeks": wstats["positive"],
            "negative_weeks": wstats["negative"],
            "positive_months": mstats["positive"],
            "negative_months": mstats["negative"],
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "ozet_v3.csv", index=False)

    if len(summary) > 1 and summary["trades"].nunique() == 1:
        print("\nKONTROL: Tum maliyetlerde islem sayisi ayni.")
    print(f"\nCikti klasoru: {output_dir.resolve()}")
    print("Dosyalar: ozet_v3.csv, islemler_*.csv, equity_*.csv, haftalik_*.csv, aylik_*.csv")


# ------------------------------ TELEGRAM -----------------------------

def send_telegram(message):
    token = os.getenv("TELEGRAM_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("Telegram ayarlanmamis; mesaj ekrana yazildi.")
        return
    import requests
    response = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat_id, "text": message},
        timeout=20,
    )
    response.raise_for_status()


def save_state_atomic(state, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def live_signal(d, execution_cost, state_path):
    all_trades = {p: simulate_one_setting(d, p) for p in GRID}
    cache, atr_all = build_cache(d)
    state_path = Path(state_path)
    first_run = not state_path.exists()

    if first_run:
        # Mevcut veri setinin tamamini replay ederek acik teorik pozisyonu ara.
        # Veri baslangicindan daha once acilmis bir pozisyon yine bulunamaz.
        state = {
            "last": (d.index[0] - HOUR).isoformat(),
            "params": None,
            "next_pick": None,
            "pos": None,
            "pending": None,
        }
    else:
        with state_path.open("r", encoding="utf-8") as f:
            state = json.load(f)

    events, _ = process_bars(
        d, state, all_trades, execution_cost, cache=cache, atr_all=atr_all
    )

    if first_run:
        if state.get("pos") is not None:
            state["pos"]["shadow"] = True
            events = [(
                d.index[-1] + HOUR,
                f"[IZLEME] Gecmisten tasinan teorik {side(state['pos']['dir'])} pozisyon acik. "
                "Bu pozisyona girme; kapanana kadar yeni sinyal beklenmeyecek."
            )]
        elif state.get("pending") is not None:
            events = [e for e in events if "SINYAL" in e[1]][-1:]
        else:
            events = []

    if events:
        message = "\n".join(
            f"{ts:%d.%m.%Y %H:%M} UTC  {msg}" for ts, msg in events[-20:]
        )
        print(message)
        send_telegram(message)
    else:
        print("Yeni olay yok.")

    save_state_atomic(state, state_path)
    print(f"State kaydedildi: {state_path.resolve()}")
    print("UYARI: Emir gonderilmez; teorik pozisyon takibi yapilir.")


# -------------------------------- MAIN -------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", help="OHLC CSV: time,open,high,low,close")
    parser.add_argument("--signal", action="store_true")
    parser.add_argument("--cost", type=float, default=1.00,
                        help="Canli sinyalde round-trip maliyet varsayimi")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--state-file", default=str(STATE_FILE))
    args = parser.parse_args()

    d = load_data(args.csv)
    if args.signal:
        live_signal(d, args.cost, args.state_file)
    else:
        report_v3(d, args.output_dir)




# ------------------------- V3 ROBUSTNESS TESTS ------------------------
MC_ITERATIONS = 25000
MC_BLOCK_LENGTH = 5


def _trade_r(trades):
    x = trades.loc[~trades["open"]].copy()
    return x


def _compound(r_values):
    r = np.asarray(r_values, dtype=float)
    if len(r) == 0:
        return 0.0
    factors = np.maximum(1e-9, 1.0 + RISK * r)
    return float((np.prod(factors) - 1.0) * 100.0)


def _max_dd_from_r(r_values):
    r = np.asarray(r_values, dtype=float)
    if len(r) == 0:
        return 0.0
    eq = np.concatenate([[1.0], np.cumprod(np.maximum(1e-9, 1.0 + RISK * r))])
    return float((eq / np.maximum.accumulate(eq) - 1.0).min() * 100.0)


def _profit_factor(r_values):
    r = np.asarray(r_values, dtype=float)
    wins = r[r > 0].sum()
    losses = -r[r < 0].sum()
    return float(wins / losses) if losses > 0 else float("inf")


def robustness_reports(d, all_trades, first_test_time, output_dir):
    """V2 strateji motorundan çıkan aynı walk-forward işlemlerini analiz eder."""
    output_dir = Path(output_dir)
    base = backtest(d, all_trades, 1.00, first_test_time)
    closed = _trade_r(base).sort_values("entry_time").reset_index(drop=True)
    if closed.empty:
        print("V3 ek testleri atlandı: kapanmış işlem yok.")
        return
    r = closed["r"].to_numpy(float)

    # 1) LONG / SHORT: aynı seçilmiş sinyal yolunun yön bazlı ayrıştırması.
    side_rows = []
    for direction, name in [(1, "LONG"), (-1, "SHORT")]:
        s = closed.loc[closed["dir"] == direction, "r"].to_numpy(float)
        side_rows.append({
            "side": name, "trades": len(s), "win_rate_pct": float((s > 0).mean() * 100) if len(s) else np.nan,
            "total_R": float(s.sum()), "avg_R": float(s.mean()) if len(s) else np.nan,
            "profit_factor": _profit_factor(s), "compounded_return_pct": _compound(s),
            "max_drawdown_pct": _max_dd_from_r(s),
        })
    pd.DataFrame(side_rows).to_csv(output_dir / "longshort_analizi.csv", index=False)

    # 2) Outlier sensitivity: en iyi 3/5/10 işlemi tanısal olarak çıkar.
    out_rows = []
    for n in [0, 3, 5, 10]:
        keep = closed.drop(closed.nlargest(n, "r").index) if n else closed
        vals = keep["r"].to_numpy(float)
        out_rows.append({
            "removed_best_trades": n, "remaining_trades": len(vals), "total_R": float(vals.sum()),
            "avg_R": float(vals.mean()) if len(vals) else np.nan,
            "profit_factor": _profit_factor(vals), "compounded_return_pct": _compound(vals),
            "max_drawdown_pct": _max_dd_from_r(vals),
        })
    pd.DataFrame(out_rows).to_csv(output_dir / "outlier_testi.csv", index=False)

    # 3) Monte Carlo: IID shuffle ve circular moving-block bootstrap.
    # IID sıralama duyarlılığını; block bootstrap kısa dönem bağımlılığını kısmen korur.
    rng = np.random.default_rng(20261229)
    ntr = len(r)
    iid_final = np.empty(MC_ITERATIONS)
    iid_dd = np.empty(MC_ITERATIONS)
    iid_streak = np.empty(MC_ITERATIONS, dtype=int)
    block_final = np.empty(MC_ITERATIONS)
    block_dd = np.empty(MC_ITERATIONS)
    block_streak = np.empty(MC_ITERATIONS, dtype=int)

    def longest_loss_streak(a):
        best = cur = 0
        for v in a:
            if v < 0:
                cur += 1; best = max(best, cur)
            else:
                cur = 0
        return best

    for k in range(MC_ITERATIONS):
        # IID bootstrap: trade getirilerini yerine koyarak örnekle (with replacement).
        perm = rng.choice(r, size=ntr, replace=True)
        iid_final[k] = _compound(perm)
        iid_dd[k] = _max_dd_from_r(perm)
        iid_streak[k] = longest_loss_streak(perm)

        # Circular blocks, length 5 trades; sample enough blocks then trim.
        chunks = []
        while sum(len(z) for z in chunks) < ntr:
            start = int(rng.integers(0, ntr))
            idx = (start + np.arange(MC_BLOCK_LENGTH)) % ntr
            chunks.append(r[idx])
        sample = np.concatenate(chunks)[:ntr]
        block_final[k] = _compound(sample)
        block_dd[k] = _max_dd_from_r(sample)
        block_streak[k] = longest_loss_streak(sample)

    mc_rows = []
    for method, finals, dds, streaks in [
        ("IID_bootstrap", iid_final, iid_dd, iid_streak),
        (f"Circular_block_{MC_BLOCK_LENGTH}", block_final, block_dd, block_streak),
    ]:
        mc_rows.append({
            "method": method, "iterations": MC_ITERATIONS, "trades_in_sample": ntr,
            "final_return_p05_pct": float(np.percentile(finals, 5)),
            "final_return_median_pct": float(np.median(finals)),
            "final_return_p95_pct": float(np.percentile(finals, 95)),
            "prob_negative_return_pct": float((finals < 0).mean() * 100),
            "max_dd_p05_pct": float(np.percentile(dds, 5)),
            "max_dd_median_pct": float(np.median(dds)),
            "max_dd_p95_pct": float(np.percentile(dds, 95)),
            "prob_dd_below_minus20_pct": float((dds <= -20).mean() * 100),
            "loss_streak_p95": float(np.percentile(streaks, 95)),
            "loss_streak_max": int(streaks.max()),
        })
    pd.DataFrame(mc_rows).to_csv(output_dir / "monte_carlo_25000.csv", index=False)

    # 4) Regime analysis: entry-time EMA200 slope + past-only 30d realized volatility.
    ema = d["close"].ewm(span=200, adjust=False).mean()
    slope = (ema / ema.shift(24 * 5) - 1.0) * 100.0
    ret = d["close"].pct_change()
    vol = ret.rolling(24 * 30, min_periods=24 * 15).std() * np.sqrt(24 * 365) * 100
    # Quantile boundaries are computed on the available history; regime is descriptive, not a filter.
    # Esik degerleri yalnizca test oncesi veriden; giris rejimi onceki mumdan alinir.
    train_vol = vol.loc[vol.index < first_test_time].dropna()
    if len(train_vol) < 30:
        train_vol = vol.dropna()
    vol_q1, vol_q2 = train_vol.quantile([1/3, 2/3]).tolist()
    slope = slope.shift(1)
    vol = vol.shift(1)
    regime = pd.Series(index=d.index, dtype="object")
    regime.loc[slope > 0.25] = "EMA_up"
    regime.loc[slope < -0.25] = "EMA_down"
    regime.loc[slope.between(-0.25, 0.25)] = "EMA_flat"
    vol_band = pd.Series(index=d.index, dtype="object")
    vol_band.loc[vol <= vol_q1] = "vol_low"
    vol_band.loc[(vol > vol_q1) & (vol <= vol_q2)] = "vol_mid"
    vol_band.loc[vol > vol_q2] = "vol_high"
    ent = pd.to_datetime(closed["entry_time"], utc=True)
    idx = d.index.get_indexer(ent, method="pad")
    valid = idx >= 0
    closed2 = closed.loc[valid].copy()
    closed2["ema_regime"] = [regime.iloc[i] for i in idx[valid]]
    closed2["vol_regime"] = [vol_band.iloc[i] for i in idx[valid]]
    reg_rows = []
    for col in ["ema_regime", "vol_regime"]:
        for label, grp in closed2.groupby(col, dropna=False):
            vals = grp["r"].to_numpy(float)
            reg_rows.append({"dimension": col, "regime": str(label), "trades": len(vals),
                             "win_rate_pct": float((vals > 0).mean() * 100), "total_R": float(vals.sum()),
                             "avg_R": float(vals.mean()), "profit_factor": _profit_factor(vals),
                             "compounded_return_pct": _compound(vals)})
    pd.DataFrame(reg_rows).to_csv(output_dir / "rejim_analizi.csv", index=False)

    # 5) Sensitivity: same fixed parameter candidates, same test interval; diagnostic only.
    sens_rows = []
    test_end = d.index[-1]
    for params, raw in all_trades.items():
        t = raw[(raw["entry_time"] >= first_test_time) & (raw["entry_time"] <= test_end)].copy()
        t = t[t["exit_time"].notna() & (t["exit_time"] <= test_end)]
        if t.empty:
            vals = np.array([], dtype=float)
        else:
            vals = (t["dir"] * (t["exit"] - t["entry"]) - 1.00) / t["risk"]
        sens_rows.append({"breakout_hours": params[0], "initial_stop_atr": params[1],
                          "trailing_stop_atr": params[2], "trades": len(vals),
                          "total_R": float(vals.sum()) if len(vals) else 0.0,
                          "avg_R": float(vals.mean()) if len(vals) else np.nan,
                          "profit_factor": _profit_factor(vals),
                          "compounded_return_pct": _compound(vals),
                          "max_drawdown_pct": _max_dd_from_r(vals)})
    sens = pd.DataFrame(sens_rows).sort_values(["total_R", "profit_factor"], ascending=False)
    sens.to_csv(output_dir / "parametre_duyarliligi.csv", index=False)

    print("\nV3 ROBUSTLUK TESTLERI TAMAMLANDI")
    print(f"Monte Carlo: {MC_ITERATIONS:,} tekrar; IID bootstrap + {MC_BLOCK_LENGTH}-islem blok bootstrap")
    print("CSV: longshort_analizi.csv, monte_carlo_25000.csv, outlier_testi.csv,")
    print("     rejim_analizi.csv, parametre_duyarliligi.csv")
    print("Not: Rejim ve parametre tabloları tanısaldır; stratejiye yeni filtre eklemez.")


def report_v3(d, output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    min_required = TRAIN_DAYS * 24 + 250
    if len(d) < min_required:
        raise ValueError(f"Yetersiz veri: en az {min_required} saatlik mum gerekli.")
    all_trades = {p: simulate_one_setting(d, p) for p in GRID}
    test_start = max(d.index[0] + pd.Timedelta(days=TRAIN_DAYS),
                     d.index[-1] - pd.Timedelta(days=365))
    first = d.index[d.index.searchsorted(test_start, side="left")]
    # Ana V2 raporu: ayni strateji, V3 cikti klasoru.
    report(d, output_dir=output_dir)
    robustness_reports(d, all_trades, first, output_dir)


if __name__ == "__main__":
    main()
