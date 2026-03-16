"""
ICT (Inner Circle Trader) Dealing Range Analysis Tool

Implements core ICT concepts for reading price charts:
  - Dealing Range (swing high to swing low)
  - Premium / Discount arrays
  - Equilibrium (50% level)
  - Fibonacci arrays (21 / 29.5 / 38.2 / 50 / 61.8 / 70.5 / 79%)
  - Fair Value Gaps (FVG / IFVG)
  - Order Blocks (bullish & bearish)
  - Breaker Blocks
  - Liquidity (equal highs / equal lows)
  - Market Structure (HH/HL/LH/LL, CHoCH, MSS)
  - Power of Three — AMD (Accumulation, Manipulation, Distribution)
  - BISI / SIBI classification of FVGs
"""

from typing import Optional
import csv
import io

from src.common import _make_api_request
from src.tools.registry import tool


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _parse_ohlcv(csv_text: str) -> list[dict]:
    """Parse Alpha Vantage CSV into a list of OHLCV dicts, oldest-first."""
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    rows = []
    for row in reader:
        try:
            rows.append({
                "timestamp": row.get("timestamp") or row.get("time") or "",
                "open":  float(row["open"]),
                "high":  float(row["high"]),
                "low":   float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row.get("volume", 0)),
            })
        except (KeyError, ValueError):
            continue
    # Alpha Vantage returns newest-first; reverse to get oldest-first
    rows.reverse()
    return rows


def _swing_points(candles: list[dict], lookback: int = 5) -> tuple[list, list]:
    """
    Identify swing highs and swing lows using a simple pivot approach.
    A swing high is a candle whose high is the highest in the surrounding window.
    A swing low  is a candle whose low  is the lowest  in the surrounding window.
    Returns (swing_highs, swing_lows) — each item is (index, price).
    """
    highs, lows = [], []
    n = len(candles)
    for i in range(lookback, n - lookback):
        window_h = [c["high"] for c in candles[i - lookback: i + lookback + 1]]
        window_l = [c["low"]  for c in candles[i - lookback: i + lookback + 1]]
        if candles[i]["high"] == max(window_h):
            highs.append((i, candles[i]["high"], candles[i]["timestamp"]))
        if candles[i]["low"] == min(window_l):
            lows.append((i, candles[i]["low"], candles[i]["timestamp"]))
    return highs, lows


def _fib_levels(low: float, high: float) -> dict:
    """
    Calculate ICT Fibonacci dealing-range levels.
    Premium array: 61.8 / 70.5 / 79
    Discount array: 38.2 / 29.5 / 21
    """
    rng = high - low
    levels = {
        "range_low_0pct":   round(low, 5),
        "discount_21pct":   round(low + rng * 0.21,  5),
        "discount_oте_29pct": round(low + rng * 0.295, 5),
        "discount_ote_38pct": round(low + rng * 0.382, 5),
        "equilibrium_50pct":  round(low + rng * 0.50,  5),
        "premium_ote_62pct":  round(low + rng * 0.618, 5),
        "premium_ote_70pct":  round(low + rng * 0.705, 5),
        "premium_79pct":      round(low + rng * 0.79,  5),
        "range_high_100pct":  round(high, 5),
    }
    return levels


def _classify_price(price: float, low: float, high: float) -> str:
    eq = low + (high - low) * 0.50
    if price >= eq:
        return "PREMIUM"
    return "DISCOUNT"


def _detect_fvg(candles: list[dict]) -> list[dict]:
    """
    Detect Fair Value Gaps (3-candle pattern).
    Bullish FVG : candle[i-2].high < candle[i].low   → gap to the upside
    Bearish FVG : candle[i-2].low  > candle[i].high  → gap to the downside
    """
    gaps = []
    for i in range(2, len(candles)):
        c0, c1, c2 = candles[i - 2], candles[i - 1], candles[i]
        # Bullish FVG
        if c0["high"] < c2["low"]:
            gaps.append({
                "type": "BULLISH_FVG",
                "timestamp": c1["timestamp"],
                "gap_low":  round(c0["high"], 5),
                "gap_high": round(c2["low"],  5),
                "size":     round(c2["low"] - c0["high"], 5),
                "classification": "BISI",  # Buy-side imbalance / sell-side inefficiency
                "candle_idx": i - 1,
            })
        # Bearish FVG
        elif c0["low"] > c2["high"]:
            gaps.append({
                "type": "BEARISH_FVG",
                "timestamp": c1["timestamp"],
                "gap_low":  round(c2["high"], 5),
                "gap_high": round(c0["low"],  5),
                "size":     round(c0["low"] - c2["high"], 5),
                "classification": "SIBI",  # Sell-side imbalance / buy-side inefficiency
                "candle_idx": i - 1,
            })
    return gaps


def _detect_order_blocks(candles: list[dict], swing_highs: list, swing_lows: list) -> list[dict]:
    """
    Detect Order Blocks.
    Bullish OB : last *bearish* candle before price sweeps a swing low and rallies.
    Bearish OB : last *bullish* candle before price sweeps a swing high and drops.
    Simplified: last opposite-colour candle immediately before a strong impulse.
    """
    obs = []
    swing_low_idxs  = {s[0] for s in swing_lows}
    swing_high_idxs = {s[0] for s in swing_highs}

    for i in range(1, len(candles) - 3):
        c = candles[i]
        # Bullish OB: bearish candle followed by 3 consecutive bullish closes
        if c["close"] < c["open"]:
            future = candles[i + 1: i + 4]
            if all(f["close"] > f["open"] for f in future):
                obs.append({
                    "type": "BULLISH_OB",
                    "timestamp": c["timestamp"],
                    "ob_high": round(c["high"],  5),
                    "ob_low":  round(c["low"],   5),
                    "ob_open": round(c["open"],  5),
                    "ob_close": round(c["close"], 5),
                    "candle_idx": i,
                })
        # Bearish OB: bullish candle followed by 3 consecutive bearish closes
        elif c["close"] > c["open"]:
            future = candles[i + 1: i + 4]
            if all(f["close"] < f["open"] for f in future):
                obs.append({
                    "type": "BEARISH_OB",
                    "timestamp": c["timestamp"],
                    "ob_high": round(c["high"],  5),
                    "ob_low":  round(c["low"],   5),
                    "ob_open": round(c["open"],  5),
                    "ob_close": round(c["close"], 5),
                    "candle_idx": i,
                })
    return obs


def _detect_breaker_blocks(candles: list[dict], order_blocks: list[dict]) -> list[dict]:
    """
    A Breaker Block is a former Order Block that has been violated (price swept
    through it), turning it into a counter-trend entry point.
    """
    breakers = []
    for ob in order_blocks:
        idx = ob["candle_idx"]
        if ob["type"] == "BULLISH_OB":
            # If price subsequently trades below the OB low, it becomes a bearish breaker
            for j in range(idx + 1, len(candles)):
                if candles[j]["low"] < ob["ob_low"]:
                    breakers.append({
                        "type": "BEARISH_BREAKER",
                        "origin_ob_timestamp": ob["timestamp"],
                        "broken_at_timestamp": candles[j]["timestamp"],
                        "ob_high": ob["ob_high"],
                        "ob_low":  ob["ob_low"],
                    })
                    break
        elif ob["type"] == "BEARISH_OB":
            # If price subsequently trades above the OB high, it becomes a bullish breaker
            for j in range(idx + 1, len(candles)):
                if candles[j]["high"] > ob["ob_high"]:
                    breakers.append({
                        "type": "BULLISH_BREAKER",
                        "origin_ob_timestamp": ob["timestamp"],
                        "broken_at_timestamp": candles[j]["timestamp"],
                        "ob_high": ob["ob_high"],
                        "ob_low":  ob["ob_low"],
                    })
                    break
    return breakers


def _detect_liquidity(candles: list[dict], tolerance_pct: float = 0.001) -> dict:
    """
    Identify liquidity pools:
    - Equal Highs (EQH) → Buy-side liquidity (BSL) sitting above
    - Equal Lows  (EQL) → Sell-side liquidity (SSL) sitting below
    """
    eqh, eql = [], []
    highs = [(i, c["high"]) for i, c in enumerate(candles)]
    lows  = [(i, c["low"])  for i, c in enumerate(candles)]

    for i in range(len(highs) - 1):
        for j in range(i + 1, min(i + 20, len(highs))):
            h1, h2 = highs[i][1], highs[j][1]
            if abs(h1 - h2) / max(h1, 1e-9) <= tolerance_pct:
                eqh.append({
                    "price": round((h1 + h2) / 2, 5),
                    "timestamp_1": candles[highs[i][0]]["timestamp"],
                    "timestamp_2": candles[highs[j][0]]["timestamp"],
                    "liquidity_type": "BUY_SIDE_LIQUIDITY",
                })
                break

    for i in range(len(lows) - 1):
        for j in range(i + 1, min(i + 20, len(lows))):
            l1, l2 = lows[i][1], lows[j][1]
            if abs(l1 - l2) / max(l1, 1e-9) <= tolerance_pct:
                eql.append({
                    "price": round((l1 + l2) / 2, 5),
                    "timestamp_1": candles[lows[i][0]]["timestamp"],
                    "timestamp_2": candles[lows[j][0]]["timestamp"],
                    "liquidity_type": "SELL_SIDE_LIQUIDITY",
                })
                break

    return {"equal_highs_BSL": eqh[-5:], "equal_lows_SSL": eql[-5:]}


def _market_structure(candles: list[dict], swing_highs: list, swing_lows: list) -> dict:
    """
    Determine market structure: trend direction (HH/HL vs LH/LL),
    and detect Change of Character (CHoCH) / Market Structure Shift (MSS).
    """
    if len(swing_highs) < 2 or len(swing_lows) < 2:
        return {"trend": "INSUFFICIENT_DATA", "choch": [], "mss": []}

    last_highs = sorted(swing_highs, key=lambda x: x[0])[-3:]
    last_lows  = sorted(swing_lows,  key=lambda x: x[0])[-3:]

    # Simple trend: compare last two swing highs and lows
    hh = last_highs[-1][1] > last_highs[-2][1]  # Higher High
    hl = last_lows[-1][1]  > last_lows[-2][1]   # Higher Low
    ll = last_lows[-1][1]  < last_lows[-2][1]   # Lower Low
    lh = last_highs[-1][1] < last_highs[-2][1]  # Lower High

    if hh and hl:
        trend = "BULLISH (HH/HL)"
    elif ll and lh:
        trend = "BEARISH (LL/LH)"
    elif hh and ll:
        trend = "RANGING / EXPANSION"
    else:
        trend = "CONSOLIDATION"

    # CHoCH: bullish market breaks a prior swing low → bearish CHoCH
    choch = []
    mss   = []
    last_candle = candles[-1]
    prior_swing_low  = last_lows[-2][1]  if len(last_lows)  >= 2 else None
    prior_swing_high = last_highs[-2][1] if len(last_highs) >= 2 else None

    if prior_swing_low and last_candle["close"] < prior_swing_low:
        choch.append({"type": "BEARISH_CHOCH", "level": round(prior_swing_low, 5),
                      "timestamp": last_candle["timestamp"]})
    if prior_swing_high and last_candle["close"] > prior_swing_high:
        choch.append({"type": "BULLISH_CHOCH", "level": round(prior_swing_high, 5),
                      "timestamp": last_candle["timestamp"]})

    return {"trend": trend, "choch": choch, "mss": mss}


def _power_of_three(candles: list[dict], session_bars: int = 20) -> dict:
    """
    Power of Three (AMD) — Accumulation, Manipulation, Distribution.
    Analyses the last `session_bars` candles for the typical ICT 3-phase pattern.
    """
    if len(candles) < session_bars:
        session_bars = len(candles)

    session = candles[-session_bars:]
    opens   = [c["open"]  for c in session]
    closes  = [c["close"] for c in session]
    highs   = [c["high"]  for c in session]
    lows    = [c["low"]   for c in session]

    session_open  = opens[0]
    session_close = closes[-1]
    session_high  = max(highs)
    session_low   = min(lows)

    # Accumulation: consolidation near open
    acc_range = round(abs(session_high - session_low), 5)

    # Manipulation: sweep of liquidity (high or low taken out first)
    high_idx = highs.index(session_high)
    low_idx  = lows.index(session_low)

    if high_idx < low_idx:
        manipulation = "HIGH_SWEPT_FIRST (bearish manipulation — buy-side liquidity taken)"
        distribution_bias = "BEARISH"
    else:
        manipulation = "LOW_SWEPT_FIRST (bullish manipulation — sell-side liquidity taken)"
        distribution_bias = "BULLISH"

    # Distribution: net displacement from open
    net_move = round(session_close - session_open, 5)

    return {
        "session_open":  round(session_open,  5),
        "session_high":  round(session_high,  5),
        "session_low":   round(session_low,   5),
        "session_close": round(session_close, 5),
        "range":         acc_range,
        "manipulation":  manipulation,
        "distribution_bias": distribution_bias,
        "net_displacement":  net_move,
        "bars_analysed":     session_bars,
    }


# ---------------------------------------------------------------------------
# Public MCP tool
# ---------------------------------------------------------------------------

@tool
def ict_dealing_range_analysis(
    symbol: str,
    interval: str = "daily",
    lookback_candles: int = 100,
    swing_lookback: int = 5,
    fvg_recent: int = 10,
    ob_recent: int = 5,
    liquidity_tolerance_pct: float = 0.001,
) -> dict:
    """
    Applies ICT (Inner Circle Trader) dealing-range methodology to a symbol's
    price chart, returning a structured thesis covering all key ICT concepts.

    Concepts analysed:
    - Dealing Range: most recent significant swing high → swing low
    - Premium / Discount classification (above / below 50% equilibrium)
    - Fibonacci arrays: 0 / 21 / 29.5 / 38.2 / 50 / 61.8 / 70.5 / 79 / 100%
    - Fair Value Gaps (FVG): bullish (BISI) and bearish (SIBI), most recent N
    - Order Blocks (OB): bullish and bearish, most recent N
    - Breaker Blocks: violated OBs that flip polarity
    - Liquidity: Equal Highs (buy-side) and Equal Lows (sell-side)
    - Market Structure: trend (HH/HL vs LL/LH), CHoCH / MSS signals
    - Power of Three (AMD): Accumulation, Manipulation, Distribution

    Args:
        symbol: Ticker symbol to analyse. Examples: AAPL, EURUSD, BTCUSD
        interval: Time-frame. Supported: 1min, 5min, 15min, 30min, 60min, daily, weekly, monthly
        lookback_candles: Number of candles to fetch (compact=100, full=full)
        swing_lookback: Pivot lookback window for swing-high/low detection (default 5)
        fvg_recent: Number of most recent FVGs to include in output (default 10)
        ob_recent: Number of most recent Order Blocks to include in output (default 5)
        liquidity_tolerance_pct: Price tolerance for equal highs/lows detection (default 0.001 = 0.1%)

    Returns:
        Dict containing the full ICT dealing-range thesis with all sub-analyses.
    """
    # -----------------------------------------------------------------------
    # 1. Fetch OHLCV data
    # -----------------------------------------------------------------------
    outputsize = "compact" if lookback_candles <= 100 else "full"
    intraday_intervals = {"1min", "5min", "15min", "30min", "60min"}

    if interval in intraday_intervals:
        raw = _make_api_request("TIME_SERIES_INTRADAY", {
            "symbol": symbol,
            "interval": interval,
            "outputsize": outputsize,
            "datatype": "csv",
        })
    elif interval == "weekly":
        raw = _make_api_request("TIME_SERIES_WEEKLY", {
            "symbol": symbol,
            "datatype": "csv",
        })
    elif interval == "monthly":
        raw = _make_api_request("TIME_SERIES_MONTHLY", {
            "symbol": symbol,
            "datatype": "csv",
        })
    else:
        raw = _make_api_request("TIME_SERIES_DAILY", {
            "symbol": symbol,
            "outputsize": outputsize,
            "datatype": "csv",
        })

    # If we got a preview dict (large response), handle gracefully
    if isinstance(raw, dict):
        sample = raw.get("sample_data", "")
        if not sample:
            return {"error": "No data returned from Alpha Vantage", "raw_response": raw}
        csv_text = sample
    else:
        csv_text = raw

    candles = _parse_ohlcv(csv_text)
    if len(candles) < 10:
        return {"error": f"Insufficient candle data ({len(candles)} candles). Try a different symbol or interval."}

    # Trim to requested lookback
    candles = candles[-lookback_candles:]

    # -----------------------------------------------------------------------
    # 2. Swing points → Dealing Range
    # -----------------------------------------------------------------------
    swing_highs, swing_lows = _swing_points(candles, lookback=swing_lookback)

    if not swing_highs or not swing_lows:
        return {"error": "Could not identify swing points. Try a larger lookback_candles or smaller swing_lookback."}

    # Use the most recent significant swing high and swing low for the range
    recent_high = max(swing_highs, key=lambda x: x[0])  # most recent
    recent_low  = max(swing_lows,  key=lambda x: x[0])

    range_high = recent_high[1]
    range_low  = recent_low[1]

    # Ensure high > low
    if range_high < range_low:
        range_high, range_low = range_low, range_high

    range_size = round(range_high - range_low, 5)

    # -----------------------------------------------------------------------
    # 3. Fibonacci / Premium-Discount arrays
    # -----------------------------------------------------------------------
    fib = _fib_levels(range_low, range_high)
    current_price = candles[-1]["close"]
    price_zone    = _classify_price(current_price, range_low, range_high)

    pct_in_range  = round((current_price - range_low) / range_size * 100, 2) if range_size else 0.0

    # -----------------------------------------------------------------------
    # 4. Fair Value Gaps
    # -----------------------------------------------------------------------
    all_fvgs  = _detect_fvg(candles)
    recent_fvgs = all_fvgs[-fvg_recent:]

    # -----------------------------------------------------------------------
    # 5. Order Blocks
    # -----------------------------------------------------------------------
    all_obs   = _detect_order_blocks(candles, swing_highs, swing_lows)
    recent_obs = all_obs[-ob_recent:]

    # -----------------------------------------------------------------------
    # 6. Breaker Blocks
    # -----------------------------------------------------------------------
    breakers = _detect_breaker_blocks(candles, all_obs)[-ob_recent:]

    # -----------------------------------------------------------------------
    # 7. Liquidity
    # -----------------------------------------------------------------------
    liquidity = _detect_liquidity(candles, tolerance_pct=liquidity_tolerance_pct)

    # -----------------------------------------------------------------------
    # 8. Market Structure
    # -----------------------------------------------------------------------
    structure = _market_structure(candles, swing_highs, swing_lows)

    # -----------------------------------------------------------------------
    # 9. Power of Three (AMD)
    # -----------------------------------------------------------------------
    amd = _power_of_three(candles, session_bars=min(20, len(candles)))

    # -----------------------------------------------------------------------
    # 10. Dealing-range thesis summary
    # -----------------------------------------------------------------------
    # Determine directional bias
    if price_zone == "DISCOUNT" and structure["trend"].startswith("BULLISH"):
        bias = "BULLISH — price in discount, structure intact → look for longs near OTE (29.5–38.2%)"
    elif price_zone == "PREMIUM" and structure["trend"].startswith("BEARISH"):
        bias = "BEARISH — price in premium, structure intact → look for shorts near OTE (61.8–70.5%)"
    elif price_zone == "DISCOUNT":
        bias = "POTENTIAL BULLISH — price in discount zone; await structural confirmation"
    elif price_zone == "PREMIUM":
        bias = "POTENTIAL BEARISH — price in premium zone; await structural confirmation"
    else:
        bias = "NEUTRAL / RANGING — price at equilibrium; wait for displacement"

    return {
        # ── Meta ──────────────────────────────────────────────────────────
        "symbol":         symbol.upper(),
        "interval":       interval,
        "candles_used":   len(candles),
        "latest_candle":  candles[-1]["timestamp"],
        "current_price":  round(current_price, 5),

        # ── Dealing Range ─────────────────────────────────────────────────
        "dealing_range": {
            "range_high":       round(range_high, 5),
            "range_high_ts":    recent_high[2],
            "range_low":        round(range_low, 5),
            "range_low_ts":     recent_low[2],
            "range_size":       range_size,
            "current_price":    round(current_price, 5),
            "pct_in_range":     pct_in_range,
            "current_zone":     price_zone,
        },

        # ── Fibonacci Arrays ──────────────────────────────────────────────
        "fibonacci_arrays": fib,

        # ── Market Structure ──────────────────────────────────────────────
        "market_structure": {
            "trend":              structure["trend"],
            "swing_highs_count":  len(swing_highs),
            "swing_lows_count":   len(swing_lows),
            "last_swing_high":    {"price": round(recent_high[1], 5), "timestamp": recent_high[2]},
            "last_swing_low":     {"price": round(recent_low[1],  5), "timestamp": recent_low[2]},
            "choch_signals":      structure["choch"],
            "mss_signals":        structure["mss"],
        },

        # ── Fair Value Gaps ───────────────────────────────────────────────
        "fair_value_gaps": {
            "total_detected":     len(all_fvgs),
            "bullish_fvg_count":  sum(1 for g in all_fvgs if g["type"] == "BULLISH_FVG"),
            "bearish_fvg_count":  sum(1 for g in all_fvgs if g["type"] == "BEARISH_FVG"),
            "recent_fvgs":        recent_fvgs,
        },

        # ── Order Blocks ──────────────────────────────────────────────────
        "order_blocks": {
            "total_detected":     len(all_obs),
            "bullish_ob_count":   sum(1 for o in all_obs if o["type"] == "BULLISH_OB"),
            "bearish_ob_count":   sum(1 for o in all_obs if o["type"] == "BEARISH_OB"),
            "recent_obs":         recent_obs,
        },

        # ── Breaker Blocks ────────────────────────────────────────────────
        "breaker_blocks":          breakers,

        # ── Liquidity ─────────────────────────────────────────────────────
        "liquidity":               liquidity,

        # ── Power of Three (AMD) ──────────────────────────────────────────
        "power_of_three_amd":      amd,

        # ── Directional Bias (Thesis Summary) ────────────────────────────
        "ict_thesis": {
            "bias":               bias,
            "price_zone":         price_zone,
            "equilibrium":        fib["equilibrium_50pct"],
            "discount_ote_zone":  f"{fib['discount_oте_29pct']} – {fib['discount_ote_38pct']}",
            "premium_ote_zone":   f"{fib['premium_ote_62pct']} – {fib['premium_ote_70pct']}",
            "key_bsl_above":      [l["price"] for l in liquidity["equal_highs_BSL"]],
            "key_ssl_below":      [l["price"] for l in liquidity["equal_lows_SSL"]],
            "active_choch":       [c["type"] for c in structure["choch"]],
            "amd_bias":           amd["distribution_bias"],
        },
    }
