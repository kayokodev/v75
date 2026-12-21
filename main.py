#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
V75 BBMA OMA ALLY LWMA - TELEGRAM SIGNAL BOT (FINAL)
====================================================
Instrument : Deriv Volatility 75 Index (2s), default symbol R_75
Mode       : FLEXIBLE
Signals    : TREND CONTINUATION + EARLY REVERSAL (MHV)
Timeframes : H1 direction -> M15 confirmation -> M5 execution
Indicators : BBMA Oma Ally, LWMA 5/10 High-Low, BB(20,2),
             EMA 20/50/200, TDI-style RSI lines, ATR(14)
Execution  : SIGNAL ONLY. This program never places trades.

Important:
- Setup score is a rule-based setup-quality score, NOT win probability.
- Lot sizing is disabled unless the user supplies a verified
  POINT_VALUE_PER_LOT and contract lot limits for their Deriv account.
- Candle analysis uses completed candles only.
- Active signal outcomes use a separate live tick subscription.
- Expiry is evaluated using the tick timestamp before TP/SL checks.
- No broker order is sent by this script.

Install:
    pip install websocket-client pandas numpy

Required environment:
    DERIV_SYMBOL=R_75
    TELEGRAM_BOT_TOKEN=...
    TELEGRAM_CHAT_ID=...

Optional:
    DERIV_APP_ID=1089
    SCAN_INTERVAL=10
    CANDLE_COUNT=220
    SIGNAL_VALIDITY_SECONDS=3600
    MIN_SETUP_SCORE=75
    AI_ENABLED=false
    AI_API_KEY=...
    AI_BASE_URL=https://api.openai.com/v1
    AI_MODEL=gpt-4o-mini

Run:
    python v75_bbma_lwma_telegram_final.py
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import signal as os_signal
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import websocket


# =========================================================
# 1. CONFIGURATION
# =========================================================

APP_ID = os.getenv("DERIV_APP_ID", "1089")
SYMBOL = os.getenv("DERIV_SYMBOL", "R_75")
# NOTE: wss://ws.derivws.com gets Cloudflare 520 on many networks.
# api.derivws.com works reliably — same API, no app_id needed for public data.
DERIV_WS_URL = os.getenv(
    "DERIV_WS_URL", "wss://api.derivws.com/trading/v1/options/ws/public"
)

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

SCAN_INTERVAL = int(os.getenv("SCAN_INTERVAL", "10"))
CANDLE_COUNT = int(os.getenv("CANDLE_COUNT", "220"))
MIN_SETUP_SCORE = float(os.getenv("MIN_SETUP_SCORE", "75"))
SIGNAL_VALIDITY_SECONDS = int(os.getenv("SIGNAL_VALIDITY_SECONDS", "3600"))
SETUP_COOLDOWN_SECONDS = int(os.getenv("SETUP_COOLDOWN_SECONDS", "1800"))
ANTI_SPIKE_ATR_MULT = float(os.getenv("ANTI_SPIKE_ATR_MULT", "2.2"))
EXTREME_SPIKE_ATR_MULT = float(os.getenv("EXTREME_SPIKE_ATR_MULT", "2.8"))
SL_ATR_BUFFER = float(os.getenv("SL_ATR_BUFFER", "0.20"))
MIN_SL_ATR = float(os.getenv("MIN_SL_ATR", "1.40"))
MAX_SL_ATR = float(os.getenv("MAX_SL_ATR", "2.50"))
TAKE_PROFIT_RR = float(os.getenv("TAKE_PROFIT_RR", "1.60"))
SWING_LOOKBACK = int(os.getenv("SWING_LOOKBACK", "10"))
ATR_PERIOD = int(os.getenv("ATR_PERIOD", "14"))
BB_PERIOD = int(os.getenv("BB_PERIOD", "20"))
BB_STD = float(os.getenv("BB_STD", "2.0"))

# Lot sizing is deliberately OFF by default. Do not guess these values.
LOT_CALCULATION_ENABLED = os.getenv("LOT_CALCULATION_ENABLED", "false").lower() == "true"
POINT_VALUE_PER_LOT = float(os.getenv("POINT_VALUE_PER_LOT", "0") or "0")
RISK_AMOUNT = float(os.getenv("RISK_AMOUNT", "1.0"))
MIN_LOT = float(os.getenv("MIN_LOT", "0") or "0")
MAX_LOT = float(os.getenv("MAX_LOT", "0") or "0")
LOT_STEP = float(os.getenv("LOT_STEP", "0") or "0")

# Optional spread filter. It is only applied if enabled and live bid/ask
# values are available. For synthetic indices, keep disabled unless verified.
SPREAD_FILTER_ENABLED = os.getenv("SPREAD_FILTER_ENABLED", "false").lower() == "true"
MAX_SPREAD_POINTS = float(os.getenv("MAX_SPREAD_POINTS", "0") or "0")

# Optional AI commentary. AI does not create or approve signals.
AI_ENABLED = os.getenv("AI_ENABLED", "true").lower() == "true"
AI_API_KEY = os.getenv("AI_API_KEY", "")
AI_BASE_URL = os.getenv("AI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
AI_MODEL = os.getenv("AI_MODEL", "gpt-4o-mini")
AI_TIMEOUT = int(os.getenv("AI_TIMEOUT", "12"))

STATE_FILE = Path(os.getenv("STATE_FILE", "v75_bbma_state.json"))
CSV_FILE = Path(os.getenv("CSV_FILE", "v75_bbma_signals.csv"))
WIB = ZoneInfo("Asia/Jakarta")

TIMEFRAMES = {"H1": 3600, "M15": 900, "M5": 300}
STOP_EVENT = threading.Event()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger("V75-BBMA")


# =========================================================
# 2. DATA STRUCTURES
# =========================================================

@dataclass
class Signal:
    signal_id: str
    daily_number: int
    symbol: str
    direction: str
    signal_type: str
    created_epoch: int
    expiry_epoch: int
    entry: float
    sl: float
    tp: float
    sl_distance: float
    tp_distance: float
    rr: float
    atr_m5: float
    setup_score: float
    reasons: List[str]
    milestone: Optional[float] = None
    lot: Optional[float] = None
    status: str = "ACTIVE"
    outcome_epoch: Optional[int] = None
    outcome_price: Optional[float] = None


# =========================================================
# 3. GENERAL HELPERS
# =========================================================

def now_epoch() -> int:
    return int(time.time())


def fmt_time(epoch: Optional[int], zone: ZoneInfo = WIB) -> str:
    if not epoch:
        return "-"
    return datetime.fromtimestamp(int(epoch), tz=timezone.utc).astimezone(zone).strftime("%Y-%m-%d %H:%M:%S")


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        x = float(value)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def normalize_price(value: float) -> float:
    # Preserve the instrument's actual quoted precision; do not impose
    # a hard-coded number of decimal places.
    return float(f"{value:.8f}")


def load_state() -> Dict[str, Any]:
    default = {
        "last_m5_epoch": 0,
        "daily_date": "",
        "daily_counter": 0,
        "last_signal_epoch": 0,
        "active_signal": None,
        "last_signal_key": "",
    }
    if not STATE_FILE.exists():
        return default
    try:
        with STATE_FILE.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return default
        default.update(data)
        return default
    except Exception as exc:
        log.error("State file tidak dapat dibaca: %s", exc)
        return default


def save_state(state: Dict[str, Any]) -> None:
    tmp = STATE_FILE.with_suffix(STATE_FILE.suffix + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
        tmp.replace(STATE_FILE)
    except Exception:
        log.exception("Gagal menyimpan state")


def ensure_csv() -> None:
    if CSV_FILE.exists():
        return
    with CSV_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "signal_id", "daily_number", "symbol", "direction", "signal_type",
            "created_wib", "expiry_wib", "entry", "sl", "tp", "rr",
            "setup_score", "status", "outcome_wib", "outcome_price", "reasons",
        ])


def append_signal_csv(sig: Signal) -> None:
    ensure_csv()
    with CSV_FILE.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            sig.signal_id, sig.daily_number, sig.symbol, sig.direction,
            sig.signal_type, fmt_time(sig.created_epoch), fmt_time(sig.expiry_epoch),
            sig.entry, sig.sl, sig.tp, sig.rr, sig.setup_score, sig.status,
            fmt_time(sig.outcome_epoch), sig.outcome_price, " | ".join(sig.reasons),
        ])


def update_signal_csv(sig: Signal) -> None:
    # Rebuild the small journal atomically so the latest lifecycle status
    # is reflected without creating duplicate outcome rows.
    ensure_csv()
    rows: List[Dict[str, str]] = []
    try:
        with CSV_FILE.open("r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        found = False
        for row in rows:
            if row.get("signal_id") == sig.signal_id:
                row.update({
                    "status": sig.status,
                    "outcome_wib": fmt_time(sig.outcome_epoch),
                    "outcome_price": str(sig.outcome_price or ""),
                })
                found = True
                break
        if not found:
            append_signal_csv(sig)
            return
        tmp = CSV_FILE.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            fields = [
                "signal_id", "daily_number", "symbol", "direction", "signal_type",
                "created_wib", "expiry_wib", "entry", "sl", "tp", "rr",
                "setup_score", "status", "outcome_wib", "outcome_price", "reasons",
            ]
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(CSV_FILE)
    except Exception:
        log.exception("Gagal memperbarui jurnal CSV")


# =========================================================
# 4. TELEGRAM + OPTIONAL AI COMMENTARY
# =========================================================

def telegram_send(message: str) -> bool:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        log.warning("Telegram belum dikonfigurasi; pesan hanya dicatat di log.")
        log.info("\n%s", message)
        return False

    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = json.dumps({
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }).encode("utf-8")

    for attempt in range(1, 4):
        try:
            req = Request(url, data=payload, headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=15) as response:
                result = json.loads(response.read().decode("utf-8"))
            if result.get("ok"):
                return True
            log.warning("Telegram menolak pesan: %s", result)
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            log.warning("Telegram gagal (%s/3): %s", attempt, exc)
        time.sleep(2 * attempt)
    return False


def telegram_send_to(chat_id: Any, message: str) -> bool:
    """Send a message to a specific chat_id (used for command replies)."""
    if not TELEGRAM_TOKEN:
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = json.dumps({
        "chat_id": chat_id,
        "text": message,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }).encode("utf-8")
    try:
        req = Request(url, data=payload, headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=15) as response:
            result = json.loads(response.read().decode("utf-8"))
        if not result.get("ok"):
            log.warning("Telegram menolak pesan ke chat %s: %s", chat_id, result)
            return False
        return True
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        log.warning("Telegram gagal kirim ke chat %s: %s", chat_id, exc)
        return False


def ai_commentary(context: Dict[str, Any]) -> str:
    """Optional explanation only. Never changes score, direction, SL or TP."""
    if not AI_ENABLED or not AI_API_KEY:
        return "AI commentary: nonaktif; keputusan sinyal berasal dari rule-based engine."
    try:
        prompt = (
            "Berikan komentar singkat dalam Bahasa Indonesia (maksimal 2 kalimat) "
            "tentang konteks teknikal berikut. Jangan mengubah arah sinyal, jangan "
            "menjanjikan profit, dan jangan menyebut setup score sebagai win rate. "
            "Jika data tampak bertentangan, sebutkan risikonya.\n\n"
            + json.dumps(context, ensure_ascii=False)
        )
        body = {
            "model": AI_MODEL,
            "temperature": 0.2,
            "max_tokens": 120,
            "messages": [
                {"role": "system", "content": "Anda analis teknikal yang berhati-hati."},
                {"role": "user", "content": prompt},
            ],
        }
        req = Request(
            f"{AI_BASE_URL}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {AI_API_KEY}",
                "Content-Type": "application/json",
            },
        )
        with urlopen(req, timeout=AI_TIMEOUT) as response:
            result = json.loads(response.read().decode("utf-8"))
        return str(result["choices"][0]["message"]["content"]).strip()
    except Exception as exc:
        log.warning("AI commentary gagal: %s", exc)
        return "AI commentary tidak tersedia; rule-based signal tetap digunakan."


# =========================================================
# 5. DERIV MARKET DATA
# =========================================================

class DerivMarketData:
    def __init__(self, symbol: str):
        self.symbol = symbol
        self.tick_lock = threading.Lock()
        self.latest_tick: Optional[Dict[str, Any]] = None
        self.latest_bid: Optional[float] = None
        self.latest_ask: Optional[float] = None
        self.tick_thread: Optional[threading.Thread] = None
        self.tick_app: Optional[websocket.WebSocketApp] = None

    def fetch_candles(self, granularity: int, count: int = CANDLE_COUNT) -> pd.DataFrame:
        ws = None
        try:
            ws = websocket.create_connection(DERIV_WS_URL, timeout=20,
                                            header=["Origin: https://app.deriv.com"])
            request = {
                "ticks_history": self.symbol,
                "adjust_start_time": 1,
                "count": int(count),
                "end": "latest",
                "granularity": int(granularity),
                "style": "candles",
            }
            ws.send(json.dumps(request))
            deadline = time.time() + 25
            while time.time() < deadline:
                raw = ws.recv()
                msg = json.loads(raw)
                if msg.get("error"):
                    raise RuntimeError(msg["error"].get("message", "Deriv API error"))
                candles = msg.get("candles")
                if not candles:
                    continue
                candles = msg.get("candles")
                if not candles:
                    raise RuntimeError("Deriv tidak mengembalikan candle.")
                df = pd.DataFrame(candles)
                df = df.rename(columns={
                    "epoch": "epoch", "open": "open", "high": "high",
                    "low": "low", "close": "close",
                })
                for col in ("epoch", "open", "high", "low", "close"):
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                df = df.dropna(subset=["epoch", "open", "high", "low", "close"])
                df = df.drop_duplicates(subset=["epoch"]).sort_values("epoch").reset_index(drop=True)
                # Keep only fully closed candles; epoch is candle start time.
                cutoff = now_epoch()
                df = df[df["epoch"] + int(granularity) <= cutoff].reset_index(drop=True)
                if len(df) < max(60, BB_PERIOD + ATR_PERIOD + 5):
                    raise RuntimeError(f"Data candle tertutup terlalu sedikit: {len(df)}")
                return df
            raise TimeoutError("Timeout menunggu candle Deriv.")
        finally:
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass

    def start_tick_stream(self) -> None:
        if self.tick_thread and self.tick_thread.is_alive():
            return

        def on_message(_ws: websocket.WebSocketApp, message: str) -> None:
            try:
                msg = json.loads(message)
                if msg.get("msg_type") == "tick":
                    tick = msg.get("tick", {})
                    quote = safe_float(tick.get("quote"), float("nan"))
                    epoch = int(tick.get("epoch", now_epoch()))
                    if math.isfinite(quote):
                        with self.tick_lock:
                            self.latest_tick = {"price": quote, "epoch": epoch}
                elif msg.get("msg_type") == "proposal":
                    proposal = msg.get("proposal", {})
                    display = proposal.get("display_value")
                    ask = safe_float(display, float("nan"))
                    if math.isfinite(ask):
                        with self.tick_lock:
                            self.latest_ask = ask
            except Exception:
                log.debug("Pesan tick tidak dapat diproses.", exc_info=True)

        def on_open(ws: websocket.WebSocketApp) -> None:
            ws.send(json.dumps({"ticks": self.symbol, "subscribe": 1}))
            log.info("Live tick stream aktif untuk %s", self.symbol)

        def on_error(_ws: websocket.WebSocketApp, error: Any) -> None:
            log.warning("Tick stream error: %s", error)

        def on_close(_ws: websocket.WebSocketApp, *_args: Any) -> None:
            log.warning("Tick stream terputus.")

        def runner() -> None:
            while not STOP_EVENT.is_set():
                try:
                    self.tick_app = websocket.WebSocketApp(
                        DERIV_WS_URL,
                        on_open=on_open,
                        on_message=on_message,
                        on_error=on_error,
                        on_close=on_close,
                    )
                    # Deriv requires application-level {"ping": 1}, not protocol-level pings.
                    # run_forever without ping_interval to avoid protocol-level ping that Deriv drops.
                    self.tick_app.run_forever()
                except Exception:
                    log.exception("Tick stream reconnect error")
                if not STOP_EVENT.is_set():
                    time.sleep(3)

        self.tick_thread = threading.Thread(target=runner, name="deriv-ticks", daemon=True)
        self.tick_thread.start()

        # Application-level keepalive: send {"ping": 1} every 30s
        def keepalive_worker() -> None:
            while not STOP_EVENT.is_set():
                time.sleep(30)
                if STOP_EVENT.is_set():
                    break
                if self.tick_app is not None:
                    try:
                        self.tick_app.send(json.dumps({"ping": 1}))
                    except Exception:
                        pass  # connection may be down; runner will reconnect

        self.keepalive_thread = threading.Thread(target=keepalive_worker, name="deriv-keepalive", daemon=True)
        self.keepalive_thread.start()

    def get_tick(self) -> Optional[Dict[str, Any]]:
        with self.tick_lock:
            return dict(self.latest_tick) if self.latest_tick else None


# =========================================================
# 6. INDICATORS - BBMA OMA ALLY / LWMA / TDI / ATR
# =========================================================

def lwma(series: pd.Series, period: int) -> pd.Series:
    weights = np.arange(1, period + 1, dtype=float)
    denominator = weights.sum()
    return series.rolling(period).apply(
        lambda x: float(np.dot(x, weights) / denominator), raw=True
    )


def rsi_wilder(series: pd.Series, period: int = 13) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    # Correct edge cases: all gains -> 100; all losses -> 0; no movement -> 50.
    no_loss = avg_loss.eq(0) & avg_gain.gt(0)
    no_gain = avg_gain.eq(0) & avg_loss.gt(0)
    no_movement = avg_gain.eq(0) & avg_loss.eq(0)
    rsi = rsi.mask(no_loss, 100.0).mask(no_gain, 0.0).mask(no_movement, 50.0)
    return rsi.clip(0, 100)


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    out["ema20"] = close.ewm(span=20, adjust=False).mean()
    out["ema50"] = close.ewm(span=50, adjust=False).mean()
    out["ema200"] = close.ewm(span=200, adjust=False).mean()

    out["bb_mid"] = close.rolling(BB_PERIOD).mean()
    std = close.rolling(BB_PERIOD).std(ddof=0)
    out["bb_upper"] = out["bb_mid"] + BB_STD * std
    out["bb_lower"] = out["bb_mid"] - BB_STD * std
    out["bb_width"] = out["bb_upper"] - out["bb_lower"]

    # BBMA Oma Ally LWMA High-Low bands.
    out["lwma5_high"] = lwma(out["high"], 5)
    out["lwma5_low"] = lwma(out["low"], 5)
    out["lwma10_high"] = lwma(out["high"], 10)
    out["lwma10_low"] = lwma(out["low"], 10)

    prev_close = close.shift(1)
    tr = pd.concat([
        out["high"] - out["low"],
        (out["high"] - prev_close).abs(),
        (out["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    out["atr"] = tr.ewm(alpha=1 / ATR_PERIOD, adjust=False, min_periods=ATR_PERIOD).mean()

    out["rsi"] = rsi_wilder(close, 13)
    out["tdi_green"] = out["rsi"].rolling(2).mean()
    out["tdi_red"] = out["rsi"].rolling(7).mean()
    out["tdi_yellow"] = out["rsi"].rolling(34).mean()
    out["tdi_upper"] = out["rsi"].rolling(34).mean() + 1.618 * out["rsi"].rolling(34).std(ddof=0)
    out["tdi_lower"] = out["rsi"].rolling(34).mean() - 1.618 * out["rsi"].rolling(34).std(ddof=0)
    return out


def valid_last_rows(df: pd.DataFrame, needed: int = 3) -> bool:
    if len(df) < needed:
        return False
    cols = ["ema50", "bb_mid", "atr", "lwma5_high", "lwma5_low", "tdi_green", "tdi_red"]
    return bool(df[cols].tail(needed).notna().all().all())


# =========================================================
# 7. STRATEGY ENGINE
# =========================================================

def candle_body_ratio(row: pd.Series) -> float:
    span = max(float(row["high"] - row["low"]), 1e-12)
    return abs(float(row["close"] - row["open"])) / span


def close_position(row: pd.Series) -> float:
    span = max(float(row["high"] - row["low"]), 1e-12)
    return (float(row["close"]) - float(row["low"])) / span


def is_bullish_rejection(row: pd.Series) -> bool:
    body = abs(row["close"] - row["open"])
    lower_wick = min(row["open"], row["close"]) - row["low"]
    return row["close"] > row["open"] and lower_wick >= max(body * 0.8, 1e-12)


def is_bearish_rejection(row: pd.Series) -> bool:
    body = abs(row["close"] - row["open"])
    upper_wick = row["high"] - max(row["open"], row["close"])
    return row["close"] < row["open"] and upper_wick >= max(body * 0.8, 1e-12)


def h1_direction(h1: pd.DataFrame) -> Tuple[Optional[str], List[str], Dict[str, Any]]:
    if not valid_last_rows(h1, 3):
        return None, ["Data H1 indikator belum lengkap"], {}

    cur = h1.iloc[-1]
    prev = h1.iloc[-2]
    atr = max(float(cur["atr"]), 1e-12)
    body_ratio = candle_body_ratio(cur)
    cpos = close_position(cur)

    bullish_structure = cur["close"] > cur["ema50"] and cur["close"] > cur["bb_mid"]
    bearish_structure = cur["close"] < cur["ema50"] and cur["close"] < cur["bb_mid"]

    # Flexible mode: accept a valid directional close/structure without
    # demanding three completed H1 candles after the initial breakout.
    bullish_break = (
        cur["close"] > cur["ema50"] and prev["close"] <= prev["ema50"]
    ) or (
        cur["close"] > cur["bb_mid"] and prev["close"] <= prev["bb_mid"]
    )
    bearish_break = (
        cur["close"] < cur["ema50"] and prev["close"] >= prev["ema50"]
    ) or (
        cur["close"] < cur["bb_mid"] and prev["close"] >= prev["bb_mid"]
    )

    info = {
        "close": float(cur["close"]), "ema50": float(cur["ema50"]),
        "bb_mid": float(cur["bb_mid"]), "atr": atr,
        "body_ratio": body_ratio, "close_position": cpos,
    }
    if bullish_structure and (bullish_break or cur["close"] > prev["close"]):
        reasons = ["H1 bullish: close di atas EMA50 dan BB Mid"]
        if bullish_break:
            reasons.append("H1 breakout EMA50/BB Mid terdeteksi")
        if body_ratio >= 0.45 and cpos >= 0.62:
            reasons.append("Body dan posisi close H1 mendukung BUY")
        return "BUY", reasons, info
    if bearish_structure and (bearish_break or cur["close"] < prev["close"]):
        reasons = ["H1 bearish: close di bawah EMA50 dan BB Mid"]
        if bearish_break:
            reasons.append("H1 breakout EMA50/BB Mid terdeteksi")
        if body_ratio >= 0.45 and cpos <= 0.38:
            reasons.append("Body dan posisi close H1 mendukung SELL")
        return "SELL", reasons, info

    return None, ["H1 belum memberi arah yang cukup jelas"], info


def m15_confirmation(m15: pd.DataFrame, direction: str) -> Tuple[bool, List[str], Dict[str, Any]]:
    if not valid_last_rows(m15, 5):
        return False, ["Data M15 indikator belum lengkap"], {}

    df = m15.reset_index(drop=True)
    cur = df.iloc[-1]
    prev = df.iloc[-2]
    reasons: List[str] = []
    atr = max(float(cur["atr"]), 1e-12)

    if direction == "BUY":
        crossed = cur["close"] > cur["ema50"] and prev["close"] <= prev["ema50"]
        structure = cur["close"] > cur["ema50"] and cur["close"] > cur["bb_mid"]
        corridor_low = min(float(cur["ema50"]), float(cur["bb_mid"])) - 0.15 * atr
        corridor_high = max(float(cur["ema50"]), float(cur["bb_mid"])) + 0.15 * atr
        in_corridor = corridor_low <= cur["low"] <= corridor_high or corridor_low <= cur["close"] <= corridor_high
        # Find the MOST RECENT breakout, then only accept a later candle's
        # re-entry; the breakout candle itself cannot count as re-entry.
        recent_break_index = None
        for i in range(len(df) - 2, max(-1, len(df) - 9), -1):
            row = df.iloc[i]
            prior = df.iloc[i - 1] if i > 0 else row
            if row["close"] > row["ema50"] and prior["close"] <= prior["ema50"]:
                recent_break_index = i
                break
        reentry = False
        if recent_break_index is not None and recent_break_index < len(df) - 1:
            later = df.iloc[recent_break_index + 1:]
            reentry = bool(((later["low"] <= later["ema50"] + 0.15 * later["atr"]) &
                            (later["close"] >= later["ema50"] - 0.15 * later["atr"])).any())
        if crossed:
            reasons.append("M15 breakout EMA50 BUY")
        if reentry:
            reasons.append("M15 re-entry setelah breakout ke area EMA50")
        if structure:
            reasons.append("M15 close berada di atas EMA50 dan BB Mid")
        ok = structure and (crossed or reentry or in_corridor)
    else:
        crossed = cur["close"] < cur["ema50"] and prev["close"] >= prev["ema50"]
        structure = cur["close"] < cur["ema50"] and cur["close"] < cur["bb_mid"]
        corridor_low = min(float(cur["ema50"]), float(cur["bb_mid"])) - 0.15 * atr
        corridor_high = max(float(cur["ema50"]), float(cur["bb_mid"])) + 0.15 * atr
        in_corridor = corridor_low <= cur["high"] <= corridor_high or corridor_low <= cur["close"] <= corridor_high
        recent_break_index = None
        for i in range(len(df) - 2, max(-1, len(df) - 9), -1):
            row = df.iloc[i]
            prior = df.iloc[i - 1] if i > 0 else row
            if row["close"] < row["ema50"] and prior["close"] >= prior["ema50"]:
                recent_break_index = i
                break
        reentry = False
        if recent_break_index is not None and recent_break_index < len(df) - 1:
            later = df.iloc[recent_break_index + 1:]
            reentry = bool(((later["high"] >= later["ema50"] - 0.15 * later["atr"]) &
                            (later["close"] <= later["ema50"] + 0.15 * later["atr"])).any())
        if crossed:
            reasons.append("M15 breakout EMA50 SELL")
        if reentry:
            reasons.append("M15 re-entry setelah breakout ke area EMA50")
        if structure:
            reasons.append("M15 close berada di bawah EMA50 dan BB Mid")
        ok = structure and (crossed or reentry or in_corridor)

    body = candle_body_ratio(cur)
    if body >= 0.40:
        reasons.append("Body candle M15 memadai")
    info = {
        "close": float(cur["close"]), "ema50": float(cur["ema50"]),
        "bb_mid": float(cur["bb_mid"]), "bb_upper": float(cur["bb_upper"]),
        "bb_lower": float(cur["bb_lower"]), "atr": atr,
        "bb_width_atr": float(cur["bb_width"] / atr),
        "body_ratio": body,
    }
    # Avoid a compressed/sideways M15 environment.
    if info["bb_width_atr"] < 0.18:
        reasons.append("M15 squeeze terlalu sempit")
        ok = False
    return bool(ok), reasons, info


def tdi_situational(row: pd.Series, direction: str) -> Tuple[bool, str]:
    green = safe_float(row["tdi_green"], 50)
    red = safe_float(row["tdi_red"], 50)
    yellow = safe_float(row["tdi_yellow"], 50)
    rsi = safe_float(row["rsi"], 50)

    if direction == "BUY":
        aligned = green >= red or (rsi > 50 and green > yellow)
        not_exhausted = rsi < 78
        if aligned and not_exhausted:
            return True, "TDI situasional mendukung BUY (momentum/posisi garis)"
        return False, "TDI belum mendukung BUY atau momentum terlalu jenuh"
    aligned = green <= red or (rsi < 50 and green < yellow)
    not_exhausted = rsi > 22
    if aligned and not_exhausted:
        return True, "TDI situasional mendukung SELL (momentum/posisi garis)"
    return False, "TDI belum mendukung SELL atau momentum terlalu jenuh"


def detect_mhv(h1: pd.DataFrame, m15: pd.DataFrame, m5: pd.DataFrame) -> Tuple[Optional[str], List[str]]:
    """Early reversal warning/entry: exhaustion at outer BB, then return toward mid."""
    if len(h1) < 5 or len(m15) < 5 or len(m5) < 5:
        return None, []
    h = h1.iloc[-1]
    m = m15.iloc[-1]
    x = m5.iloc[-1]
    atr = max(float(x["atr"]), 1e-12)

    recent_h1 = h1.tail(8)
    bearish_exhaustion = (recent_h1["high"] >= recent_h1["bb_upper"]).any()
    bullish_exhaustion = (recent_h1["low"] <= recent_h1["bb_lower"]).any()

    # MHV is treated as an early reversal setup, not a confirmed reversal
    # until M15/M5 show a directional close back toward the BB mid.
    if bearish_exhaustion and m["close"] < m["bb_mid"] and x["close"] < x["open"]:
        if x["close"] < x["lwma5_low"] or is_bearish_rejection(x):
            return "SELL", [
                "MHV early reversal: H1 pernah mencapai upper BB",
                "M15 kembali di bawah BB Mid",
                "M5 memberi konfirmasi bearish",
            ]
    if bullish_exhaustion and m["close"] > m["bb_mid"] and x["close"] > x["open"]:
        if x["close"] > x["lwma5_high"] or is_bullish_rejection(x):
            return "BUY", [
                "MHV early reversal: H1 pernah mencapai lower BB",
                "M15 kembali di atas BB Mid",
                "M5 memberi konfirmasi bullish",
            ]
    return None, []


def anti_spike_ok(m5: pd.DataFrame) -> Tuple[bool, str]:
    cur = m5.iloc[-1]
    prev = m5.iloc[-2]
    atr = max(float(cur["atr"]), 1e-12)
    candle_range = float(cur["high"] - cur["low"])
    gap_move = abs(float(cur["close"] - prev["close"]))
    if candle_range >= EXTREME_SPIKE_ATR_MULT * atr or gap_move >= EXTREME_SPIKE_ATR_MULT * atr:
        return False, "Extreme spike terdeteksi; sinyal ditahan"
    if candle_range >= ANTI_SPIKE_ATR_MULT * atr or gap_move >= ANTI_SPIKE_ATR_MULT * atr:
        return False, "Lonjakan harga melebihi batas anti-spike"
    return True, "Anti-spike lolos"


def m5_execution(m5: pd.DataFrame, direction: str) -> Tuple[bool, List[str], Dict[str, Any]]:
    if not valid_last_rows(m5, 3):
        return False, ["Data M5 indikator belum lengkap"], {}
    cur = m5.iloc[-1]
    prev = m5.iloc[-2]
    body = candle_body_ratio(cur)
    cpos = close_position(cur)
    reasons: List[str] = []

    if direction == "BUY":
        trend_ok = cur["close"] > cur["ema50"] and cur["close"] > cur["bb_mid"]
        lwma_ok = cur["close"] > cur["lwma5_high"] or (
            cur["close"] > cur["lwma5_low"] and cur["close"] > prev["close"]
        )
        candle_ok = cur["close"] > cur["open"] and cpos >= 0.60
        rejection_ok = is_bullish_rejection(cur)
        ok = trend_ok and (lwma_ok or rejection_ok) and candle_ok
        if trend_ok:
            reasons.append("M5 berada di atas EMA50 dan BB Mid")
        if lwma_ok:
            reasons.append("M5 close mengonfirmasi LWMA 5 High/Low")
        if rejection_ok:
            reasons.append("M5 bullish rejection")
    else:
        trend_ok = cur["close"] < cur["ema50"] and cur["close"] < cur["bb_mid"]
        lwma_ok = cur["close"] < cur["lwma5_low"] or (
            cur["close"] < cur["lwma5_high"] and cur["close"] < prev["close"]
        )
        candle_ok = cur["close"] < cur["open"] and cpos <= 0.40
        rejection_ok = is_bearish_rejection(cur)
        ok = trend_ok and (lwma_ok or rejection_ok) and candle_ok
        if trend_ok:
            reasons.append("M5 berada di bawah EMA50 dan BB Mid")
        if lwma_ok:
            reasons.append("M5 close mengonfirmasi LWMA 5 High/Low")
        if rejection_ok:
            reasons.append("M5 bearish rejection")

    if body >= 0.35:
        reasons.append("Body candle M5 memenuhi batas minimum")
    info = {
        "entry": float(cur["close"]),
        "atr": float(cur["atr"]),
        "body_ratio": body,
        "close_position": cpos,
        "ema50": float(cur["ema50"]),
        "bb_mid": float(cur["bb_mid"]),
        "lwma5_high": float(cur["lwma5_high"]),
        "lwma5_low": float(cur["lwma5_low"]),
    }
    return bool(ok), reasons, info


def calculate_setup_score(
    direction: str,
    h1_info: Dict[str, Any],
    m15_info: Dict[str, Any],
    m5_info: Dict[str, Any],
    tdi_ok: bool,
    signal_type: str,
) -> Tuple[float, List[str]]:
    score = 52.0
    reasons: List[str] = []
    if h1_info.get("body_ratio", 0) >= 0.55:
        score += 8
        reasons.append("Momentum H1 kuat")
    if m15_info.get("body_ratio", 0) >= 0.40:
        score += 7
        reasons.append("Konfirmasi M15 cukup kuat")
    if m5_info.get("body_ratio", 0) >= 0.45:
        score += 7
        reasons.append("Eksekusi M5 memiliki body kuat")
    if tdi_ok:
        score += 8
        reasons.append("TDI situasional mendukung")
    else:
        score -= 6
        reasons.append("TDI belum selaras; skor dikurangi, bukan veto mutlak")
    if signal_type == "EARLY REVERSAL MHV":
        score -= 3  # reversal is inherently more counter-trend/uncertain
        reasons.append("Penyesuaian risiko untuk setup reversal awal")
    score = clamp(score, 0, 95)
    return round(score, 1), reasons


# =========================================================
# 8. RISK LEVELS + OPTIONAL LOT ESTIMATE
# =========================================================

def calculate_sl_tp(
    direction: str,
    entry: float,
    m5: pd.DataFrame,
) -> Tuple[float, float, float, float]:
    atr = max(float(m5.iloc[-1]["atr"]), 1e-12)
    recent = m5.tail(SWING_LOOKBACK)
    if direction == "BUY":
        swing = float(recent["low"].min())
        raw_dist = entry - (swing - SL_ATR_BUFFER * atr)
    else:
        swing = float(recent["high"].max())
        raw_dist = (swing + SL_ATR_BUFFER * atr) - entry

    min_dist = MIN_SL_ATR * atr
    max_dist = MAX_SL_ATR * atr
    sl_dist = clamp(raw_dist, min_dist, max_dist)

    if direction == "BUY":
        sl = entry - sl_dist
        tp = entry + sl_dist * TAKE_PROFIT_RR
    else:
        sl = entry + sl_dist
        tp = entry - sl_dist * TAKE_PROFIT_RR

    return normalize_price(sl), normalize_price(tp), float(sl_dist), atr


def calculate_lot(sl_distance: float) -> Optional[float]:
    if not LOT_CALCULATION_ENABLED:
        return None
    # Require verified contract data. Do not force min lot when it breaches risk.
    if POINT_VALUE_PER_LOT <= 0 or MIN_LOT <= 0 or MAX_LOT <= 0 or LOT_STEP <= 0:
        log.warning("Lot sizing diminta tetapi contract metadata belum lengkap; lot dikosongkan.")
        return None
    risk_per_lot = sl_distance * POINT_VALUE_PER_LOT
    if risk_per_lot <= 0:
        return None
    raw = RISK_AMOUNT / risk_per_lot
    stepped = math.floor(raw / LOT_STEP) * LOT_STEP
    if stepped < MIN_LOT:
        log.warning("Lot minimum melebihi batas risiko; sinyal tidak diberi estimasi lot.")
        return None
    lot = min(stepped, MAX_LOT)
    return round(lot, 8)


def valid_milestone(direction: str, entry: float, candidate: float, atr: float) -> Optional[float]:
    min_distance = max(0.25 * atr, 1e-12)
    if direction == "BUY" and candidate > entry + min_distance:
        return normalize_price(candidate)
    if direction == "SELL" and candidate < entry - min_distance:
        return normalize_price(candidate)
    return None


# =========================================================
# 9. SIGNAL GENERATION
# =========================================================

def build_signal(
    state: Dict[str, Any],
    direction: str,
    signal_type: str,
    reasons: List[str],
    h1_info: Dict[str, Any],
    m15_info: Dict[str, Any],
    m5_info: Dict[str, Any],
    m5_df: pd.DataFrame,
    tdi_ok: bool,
) -> Signal:
    entry = normalize_price(float(m5_info["entry"]))
    sl, tp, sl_dist, atr = calculate_sl_tp(direction, entry, m5_df)
    now = now_epoch()

    today = datetime.fromtimestamp(now, tz=timezone.utc).astimezone(WIB).strftime("%Y-%m-%d")
    if state.get("daily_date") != today:
        state["daily_date"] = today
        state["daily_counter"] = 0
    state["daily_counter"] = int(state.get("daily_counter", 0)) + 1

    # Milestone must be in the favorable direction and separated from entry.
    candidate = float(m15_info.get("bb_upper" if direction == "BUY" else "bb_lower", 0) or 0)
    if not candidate:
        candidate = float(m15_info.get("ema50", entry))
    milestone = valid_milestone(direction, entry, candidate, atr)

    score, score_reasons = calculate_setup_score(
        direction, h1_info, m15_info, m5_info, tdi_ok, signal_type
    )
    all_reasons = list(dict.fromkeys(reasons + score_reasons))
    return Signal(
        signal_id=uuid.uuid4().hex[:10].upper(),
        daily_number=int(state["daily_counter"]),
        symbol=SYMBOL,
        direction=direction,
        signal_type=signal_type,
        created_epoch=now,
        expiry_epoch=now + SIGNAL_VALIDITY_SECONDS,
        entry=entry,
        sl=sl,
        tp=tp,
        sl_distance=sl_dist,
        tp_distance=sl_dist * TAKE_PROFIT_RR,
        rr=TAKE_PROFIT_RR,
        atr_m5=atr,
        setup_score=score,
        reasons=all_reasons,
        milestone=milestone,
        lot=calculate_lot(sl_dist),
    )


def evaluate_market(
    h1_raw: pd.DataFrame,
    m15_raw: pd.DataFrame,
    m5_raw: pd.DataFrame,
) -> Optional[Signal]:
    h1, m15, m5 = map(add_indicators, (h1_raw, m15_raw, m5_raw))
    if not all(valid_last_rows(x, 3) for x in (h1, m15, m5)):
        log.info("Indikator belum siap.")
        return None

    anti_ok, anti_msg = anti_spike_ok(m5)
    if not anti_ok:
        log.info("%s", anti_msg)
        return None

    bias, h1_reasons, h1_info = h1_direction(h1)
    if bias:
        m15_ok, m15_reasons, m15_info = m15_confirmation(m15, bias)
        if m15_ok:
            m5_ok, m5_reasons, m5_info = m5_execution(m5, bias)
            if m5_ok:
                tdi_ok, tdi_msg = tdi_situational(m5.iloc[-1], bias)
                reasons = h1_reasons + m15_reasons + m5_reasons + [anti_msg, tdi_msg]
                # TDI is situational: a neutral/mixed TDI is not a hard veto.
                score, _ = calculate_setup_score(
                    bias, h1_info, m15_info, m5_info, tdi_ok, "TREND CONTINUATION"
                )
                if score >= MIN_SETUP_SCORE:
                    return build_signal(
                        {}, bias, "TREND CONTINUATION", reasons,
                        h1_info, m15_info, m5_info, m5, tdi_ok
                    )

    # Both signal types are enabled: MHV early reversal can qualify even
    # when H1 continuation bias is absent, but still requires M15/M5 evidence.
    reversal_dir, mhv_reasons = detect_mhv(h1, m15, m5)
    if reversal_dir:
        m15_ok, m15_reasons, m15_info = m15_confirmation(m15, reversal_dir)
        m5_ok, m5_reasons, m5_info = m5_execution(m5, reversal_dir)
        if m15_ok and m5_ok:
            tdi_ok, tdi_msg = tdi_situational(m5.iloc[-1], reversal_dir)
            score, _ = calculate_setup_score(
                reversal_dir, h1_info, m15_info, m5_info, tdi_ok, "EARLY REVERSAL MHV"
            )
            if score >= MIN_SETUP_SCORE:
                return build_signal(
                    {}, reversal_dir, "EARLY REVERSAL MHV",
                    mhv_reasons + m15_reasons + m5_reasons + [anti_msg, tdi_msg],
                    h1_info, m15_info, m5_info, m5, tdi_ok
                )
    return None


# =========================================================
# 10. SIGNAL MESSAGE + LIFECYCLE
# =========================================================

def signal_message(sig: Signal, ai_text: str = "") -> str:
    lot_line = f"Estimasi lot: {sig.lot}\n" if sig.lot is not None else (
        "Estimasi lot: tidak ditampilkan (nilai kontrak belum diverifikasi)\n"
    )
    milestone_line = f"Milestone: {sig.milestone}\n" if sig.milestone is not None else ""
    reasons = "\n".join(f"• {r}" for r in sig.reasons[:10])
    return (
        f"📊 <b>V75 BBMA OMA ALLY LWMA</b>\n"
        f"━━━━━━━━━━━━━━━━━━\n"
        f"🔢 Sinyal hari ini: #{sig.daily_number}\n"
        f"🆔 ID: {sig.signal_id}\n"
        f"Instrumen: {sig.symbol}\n"
        f"Jenis: {sig.signal_type}\n"
        f"Arah: <b>{sig.direction}</b>\n\n"
        f"Entry acuan: <code>{sig.entry}</code>\n"
        f"Stop Loss: <code>{sig.sl}</code>\n"
        f"Take Profit: <code>{sig.tp}</code>\n"
        f"Risk/Reward: 1:{sig.rr:.2f}\n"
        f"ATR M5: {sig.atr_m5:.5f}\n"
        f"{lot_line}{milestone_line}\n"
        f"Setup quality score: <b>{sig.setup_score:.1f}/100</b>\n"
        f"<i>Score bukan probabilitas profit atau win rate.</i>\n\n"
        f"Valid sampai: {fmt_time(sig.expiry_epoch)} WIB\n"
        f"Waktu sinyal: {fmt_time(sig.created_epoch)} WIB\n\n"
        f"Alasan:\n{reasons}\n\n"
        f"{ai_text}\n\n"
        f"⚠️ Signal-only. Entry/SL/TP adalah level analisis, bukan order otomatis."
    )


def lifecycle_message(sig: Signal, status: str, price: float, epoch: int) -> str:
    labels = {
        "TP": "🎯 TAKE PROFIT TERCAPAI",
        "SL": "🛑 STOP LOSS TERSENTUH",
        "EXPIRED": "⌛ SINYAL KEDALUWARSA",
        "BEP_ZONE": "🟡 HARGA MENCAPAI AREA MILESTONE",
    }
    return (
        f"{labels.get(status, status)}\n"
        f"V75 | {sig.direction} | #{sig.daily_number}\n"
        f"ID: {sig.signal_id}\n"
        f"Harga terpantau: {price}\n"
        f"Waktu: {fmt_time(epoch)} WIB\n"
        f"Entry: {sig.entry} | SL: {sig.sl} | TP: {sig.tp}\n"
        f"Status: {status}"
    )


def signal_to_dict(sig: Signal) -> Dict[str, Any]:
    return asdict(sig)


def signal_from_dict(data: Dict[str, Any]) -> Signal:
    return Signal(**data)


def monitor_active_signal(state: Dict[str, Any], market: DerivMarketData) -> None:
    raw = state.get("active_signal")
    if not raw:
        return
    try:
        sig = signal_from_dict(raw)
    except Exception:
        log.exception("Active signal dalam state rusak; dibersihkan.")
        state["active_signal"] = None
        save_state(state)
        return

    tick = market.get_tick()
    if not tick:
        return
    price = safe_float(tick.get("price"), float("nan"))
    tick_epoch = int(tick.get("epoch", now_epoch()))
    if not math.isfinite(price):
        return

    # Expiry is evaluated FIRST. A tick timestamp later than expiry must not
    # retroactively count as a TP/SL touch after the signal validity ended.
    if tick_epoch > sig.expiry_epoch:
        sig.status = "EXPIRED"
        sig.outcome_epoch = sig.expiry_epoch
        sig.outcome_price = price
        telegram_send(lifecycle_message(sig, "EXPIRED", price, tick_epoch))
        update_signal_csv(sig)
        state["active_signal"] = None
        save_state(state)
        return

    if sig.direction == "BUY":
        hit_sl = price <= sig.sl
        hit_tp = price >= sig.tp
        hit_milestone = sig.milestone is not None and price >= sig.milestone
    else:
        hit_sl = price >= sig.sl
        hit_tp = price <= sig.tp
        hit_milestone = sig.milestone is not None and price <= sig.milestone

    # If TP and SL are both crossed between observed ticks, the tick stream
    # cannot reveal the intratick path; conservatively classify as ambiguous SL.
    if hit_sl and hit_tp:
        sig.status = "AMBIGUOUS_SL_TP"
    elif hit_sl:
        sig.status = "SL"
    elif hit_tp:
        sig.status = "TP"
    elif hit_milestone:
        sig.status = "BEP_ZONE"
        # Notify milestone once, then disable repeated milestone notifications.
        sig.milestone = None
        state["active_signal"] = signal_to_dict(sig)
        save_state(state)
        telegram_send(lifecycle_message(sig, "BEP_ZONE", price, tick_epoch))
        return
    else:
        return

    sig.outcome_epoch = tick_epoch
    sig.outcome_price = price
    telegram_send(lifecycle_message(sig, sig.status, price, tick_epoch))
    update_signal_csv(sig)
    state["active_signal"] = None
    save_state(state)


# =========================================================
# 11. SPREAD FILTER (OPTIONAL)
# =========================================================

def spread_filter_passes(market: DerivMarketData) -> bool:
    if not SPREAD_FILTER_ENABLED:
        return True
    if MAX_SPREAD_POINTS <= 0:
        log.warning("Spread filter aktif tetapi MAX_SPREAD_POINTS belum benar.")
        return False
    # A tick subscription supplies quote, not necessarily both bid and ask.
    # Do not fabricate spread. If bid/ask are unavailable, fail closed.
    with market.tick_lock:
        bid, ask = market.latest_bid, market.latest_ask
    if bid is None or ask is None:
        log.info("Spread filter aktif tetapi bid/ask tidak tersedia; sinyal ditahan.")
        return False
    return (ask - bid) <= MAX_SPREAD_POINTS


# =========================================================
# 12. MAIN SCANNER
# =========================================================

def format_startup_message() -> str:
    return (
        "🤖 <b>V75 BBMA LWMA BOT ONLINE</b>\n"
        f"Symbol: {SYMBOL}\n"
        "Mode: FLEXIBLE\n"
        "Signal: Trend continuation + Early reversal MHV\n"
        "Flow: H1 → M15 → M5\n"
        "TDI: situasional (bukan mandatory crossover)\n"
        "Execution: signal-only, tanpa auto-trading\n"
        f"Validitas sinyal: {SIGNAL_VALIDITY_SECONDS // 60} menit\n"
        f"Waktu server lokal: {fmt_time(now_epoch())} WIB"
    )


def scan_once(
    market: DerivMarketData,
    state: Dict[str, Any],
) -> None:
    # Fetch all timeframes before advancing last_m5_epoch. If any request
    # fails, the M5 candle remains eligible for retry on the next scan.
    h1 = market.fetch_candles(TIMEFRAMES["H1"])
    m15 = market.fetch_candles(TIMEFRAMES["M15"])
    m5 = market.fetch_candles(TIMEFRAMES["M5"])

    latest_m5_epoch = int(m5.iloc[-1]["epoch"])
    if latest_m5_epoch <= int(state.get("last_m5_epoch", 0)):
        return

    # Validate input data before marking the candle processed.
    for name, frame in (("H1", h1), ("M15", m15), ("M5", m5)):
        if frame.empty or not frame[["open", "high", "low", "close"]].notna().all().all():
            raise RuntimeError(f"Data {name} tidak valid.")
        if (frame["high"] < frame["low"]).any():
            raise RuntimeError(f"OHLC {name} tidak konsisten.")

    if not spread_filter_passes(market):
        state["last_m5_epoch"] = latest_m5_epoch
        save_state(state)
        return

    # A currently active signal blocks a new signal to avoid overlapping alerts.
    if state.get("active_signal"):
        state["last_m5_epoch"] = latest_m5_epoch
        save_state(state)
        return

    now = now_epoch()
    last_signal = int(state.get("last_signal_epoch", 0))
    if now - last_signal < SETUP_COOLDOWN_SECONDS:
        state["last_m5_epoch"] = latest_m5_epoch
        save_state(state)
        return

    sig = evaluate_market(h1, m15, m5)

    # Mark candle processed only after all required retrieval and evaluation
    # steps completed successfully.
    state["last_m5_epoch"] = latest_m5_epoch

    if sig is None:
        save_state(state)
        return

    # Reapply persisted daily counter/date because evaluate_market is pure.
    today = datetime.fromtimestamp(now, tz=timezone.utc).astimezone(WIB).strftime("%Y-%m-%d")
    if state.get("daily_date") != today:
        state["daily_date"] = today
        state["daily_counter"] = 0
    state["daily_counter"] = int(state.get("daily_counter", 0)) + 1
    sig.daily_number = state["daily_counter"]

    ai_context = {
        "symbol": SYMBOL,
        "direction": sig.direction,
        "signal_type": sig.signal_type,
        "setup_score": sig.setup_score,
        "entry": sig.entry,
        "sl": sig.sl,
        "tp": sig.tp,
        "rr": sig.rr,
        "reasons": sig.reasons,
    }
    ai_text = ai_commentary(ai_context) if AI_ENABLED else ""
    append_signal_csv(sig)
    state["active_signal"] = signal_to_dict(sig)
    state["last_signal_epoch"] = now
    state["last_signal_key"] = f"{latest_m5_epoch}:{sig.direction}:{sig.signal_type}"
    save_state(state)
    telegram_send(signal_message(sig, ai_text))


def request_shutdown(_signum: int, _frame: Any) -> None:
    log.info("Shutdown diminta.")
    STOP_EVENT.set()


def run_bot() -> None:
    if not SYMBOL:
        raise RuntimeError("DERIV_SYMBOL belum diisi.")
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        log.warning("Token/chat Telegram belum lengkap. Bot tetap berjalan dalam mode log.")
    if LOT_CALCULATION_ENABLED and (
        POINT_VALUE_PER_LOT <= 0 or MIN_LOT <= 0 or MAX_LOT <= 0 or LOT_STEP <= 0
    ):
        log.warning(
            "Lot sizing aktif tetapi contract metadata tidak lengkap. "
            "Estimasi lot akan dikosongkan."
        )

    os_signal.signal(os_signal.SIGINT, request_shutdown)
    if hasattr(os_signal, "SIGTERM"):
        os_signal.signal(os_signal.SIGTERM, request_shutdown)

    ensure_csv()
    state = load_state()
    market = DerivMarketData(SYMBOL)
    market.start_tick_stream()

    telegram_send(format_startup_message())
    log.info("Bot berjalan. Symbol=%s | mode=FLEXIBLE | signal-only", SYMBOL)

    def lifecycle_worker() -> None:
        while not STOP_EVENT.is_set():
            try:
                monitor_active_signal(state, market)
            except Exception:
                log.exception("Active signal monitor error")
            STOP_EVENT.wait(0.5)

    monitor_thread = threading.Thread(
        target=lifecycle_worker, name="signal-lifecycle", daemon=True
    )
    monitor_thread.start()

    # Telegram command polling — handles /ping and other incoming commands
    def telegram_polling_worker() -> None:
        if not TELEGRAM_TOKEN:
            return
        offset = 0
        while not STOP_EVENT.is_set():
            try:
                req = Request(
                    f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/getUpdates?offset={offset}&timeout=30",
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(req, timeout=40) as response:
                    data = json.loads(response.read().decode("utf-8"))
                updates = data.get("result", [])
                for update in updates:
                    offset = update.get("update_id", 0) + 1
                    msg = update.get("message", {})
                    text = msg.get("text", "").strip()
                    if not text:
                        continue
                    chat_id = msg.get("chat", {}).get("id")
                    if text.lower() == "/ping":
                        telegram_send_to(chat_id, "🏓 Pong! V75 bot aktif.")
                    elif text.lower() in ("/start", "/help"):
                        telegram_send_to(
                            chat_id,
                            "🤖 Bot V7.5 R_75 BBMA/LWMA.\n"
                            "Untuk menerima signal otomatis, bot harus berada di grup yang sama.\n"
                            "Ketik /ping untuk cek status bot.",
                        )
            except (HTTPError, URLError, TimeoutError, OSError) as exc:
                log.warning("Telegram polling error: %s", exc)
                STOP_EVENT.wait(10)
            except Exception:
                log.exception("Telegram polling error")
                STOP_EVENT.wait(10)

    telegram_polling_thread = threading.Thread(
        target=telegram_polling_worker, name="telegram-polling", daemon=True
    )
    telegram_polling_thread.start()

    while not STOP_EVENT.is_set():
        try:
            scan_once(market, state)
        except KeyboardInterrupt:
            STOP_EVENT.set()
        except Exception as exc:
            log.exception("Scanner error; candle akan dicoba ulang: %s", exc)
        STOP_EVENT.wait(max(3, SCAN_INTERVAL))

    telegram_send(f"⏹ V75 BBMA LWMA bot offline.\nWaktu: {fmt_time(now_epoch())} WIB")
    log.info("Bot berhenti.")


if __name__ == "__main__":
    run_bot()
