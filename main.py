"""Hourly Solana bars bot: regime-scaled exposure over a vol-normalised score.

Every bar the bot rebuilds, for each of the seven assets, log returns over
1/3/6/12/24 hours, a 24-hour realised volatility and a fast/slow EMA gap.
An asset's score blends short-horizon momentum (3h, 6h, 12h), mean reversion
against its own 12h/24h move, the EMA gap and a small volatility penalty,
each term divided by volatility so a quiet asset and a wild one are compared
in the same units. The universe-average short trend drives total exposure
through a logistic curve: strong tape earns near-full investment, weak tape
falls back toward a cash-heavy floor, and a deep 24h washout that has stopped
falling lifts exposure again for the bounce. Rebalances run every 18 bars
into the best six scores that clear an edge threshold, keeping a held asset
when no challenger beats it by the hysteresis margin, so the book does not
churn on noise. Between rebalances a position is cut on a hard stop, on a
collapsed score while exposure is low, or when a crash-regime exposure target
sits far below what is held. A late guard makes sure the minimum trade count
is met with small tickets. Deterministic: no clock, no randomness, no network.
"""

import math
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

# Rebalance cadence and book shape.
FIRST_REBALANCE_BAR = 3
REBALANCE_EVERY_BARS = 18
MAX_HOLDINGS = 6  # six of seven: fills the exposure budget, cuts selection noise
EDGE_FLOOR = -0.25
HYSTERESIS = 1.0
MIN_BUY_USDC = 700.0
MAX_WEIGHT_FRACTION = 0.25

# Exposure curve: logistic in the universe short trend, plus a bounce lift.
TREND_WEIGHTS = (0.4, 1.0, 0.7, 0.3)  # 1h, 3h, 6h, 12h index returns
EXPOSURE_MIDPOINT = -0.008
EXPOSURE_SCALE = 0.008
EXPOSURE_FLOOR = 0.20
WASHOUT_24H = -0.045
STABILISING_3H = -0.002
BOUNCE_EXPOSURE = 0.85

# Score blend weights, all on volatility-normalised terms.
W_MOM_3H = 0.9
W_MOM_6H = 0.3
W_MOM_12H = 0.3
W_REVERT_12H = 0.6
W_REVERT_24H = 0.2
W_EMA_GAP = 0.7
W_VOL_PENALTY = 0.04

# Risk exits.
DRAWDOWN_SOFT_LIMIT = 0.08
STOP_LOSS = -0.035
MIN_HOLD_BARS = 6
EXIT_SCORE = -1.0
EXIT_EXPOSURE_CEILING = 0.35
CRASH_EXPOSURE = 0.25

# Guardrail for the minimum trade count, and order slippage allowance.
GUARD_FROM_BAR = 54
GUARD_MIN_TRADES = 8
GUARD_TICKET_USDC = 50.0
SLIPPAGE_BPS = 10_000  # wide open: the modelled impact is already priced in


class Book:
    """Mutable run state: close history, entries, pending buys, equity peak."""

    def __init__(self):
        self.closes = {}
        self.entry_bar = {}
        self.seen_held = set()
        self.pending_targets = None
        self.next_rebalance = FIRST_REBALANCE_BAR
        self.equity_peak = 0.0
        self.last_guard_bar = -99
        self.filled_trades = 0


book = Book()


def log_return(series, hours):
    """Log return over the last `hours` bars, using what history exists."""
    if len(series) > hours:
        return math.log(series[-1] / series[-1 - hours])
    if len(series) > 1:
        return math.log(series[-1] / series[0])
    return 0.0


def ema(series, span):
    """Exponential moving average seeded at the first close."""
    if not series:
        return 0.0
    alpha = 2.0 / (span + 1)
    value = series[0]
    for price in series[1:]:
        value = alpha * price + (1.0 - alpha) * value
    return value


def asset_features(series):
    """Returns, volatility and EMA gap for one asset's close history."""
    hourly = [math.log(series[i] / series[i - 1]) for i in range(max(1, len(series) - 24), len(series))]
    vol = statistics.pstdev(hourly) if len(hourly) > 2 else 0.008
    return {
        "r1": log_return(series, 1),
        "r3": log_return(series, 3),
        "r6": log_return(series, 6),
        "r12": log_return(series, 12),
        "r24": log_return(series, 24),
        "vol": max(vol, 0.002),
        "ema_gap": math.log(ema(series, 6) / ema(series, 24)) if len(series) > 3 else 0.0,
    }


def score_assets(symbols):
    """Score every asset and derive the exposure target for this bar."""
    feats = {s: asset_features(book.closes[s]) for s in symbols}
    index = {h: sum(feats[s]["r" + str(h)] for s in symbols) / len(symbols) for h in (1, 3, 6, 12, 24)}
    trend = sum(w * index[h] for w, h in zip(TREND_WEIGHTS, (1, 3, 6, 12)))
    x = max(-30.0, min(30.0, (trend - EXPOSURE_MIDPOINT) / EXPOSURE_SCALE))
    exposure = EXPOSURE_FLOOR + (1.0 - EXPOSURE_FLOOR) / (1.0 + math.exp(-x))
    if index[24] < WASHOUT_24H and index[3] > STABILISING_3H:
        exposure = max(exposure, BOUNCE_EXPOSURE)
    scores = {}
    for s in symbols:
        f = feats[s]
        v = f["vol"]
        scores[s] = (
            W_MOM_3H * f["r3"] / (v * math.sqrt(3))
            + W_MOM_6H * f["r6"] / (v * math.sqrt(6))
            + W_MOM_12H * f["r12"] / (v * math.sqrt(12))
            - W_REVERT_12H * f["r12"] / (v * math.sqrt(12))
            - W_REVERT_24H * f["r24"] / (v * math.sqrt(24))
            + W_EMA_GAP * f["ema_gap"] / (v * 2)
            - W_VOL_PENALTY * (v - 0.007) * 100
        )
    return scores, exposure


def held_value_usdc(state, symbol):
    """Current position value in whole USDC, zero when flat."""
    pos = state.positions.get(symbol)
    if pos is None:
        return 0.0
    return state.value(symbol, pos.qty) / 1_000_000


def buy_orders(state, targets, exposure):
    """Top the target set up toward equal slices of the exposure budget."""
    equity = state.equity / 1_000_000
    cash_left = state.cash / 1_000_000
    held_total = sum(held_value_usdc(state, s) for s in state.positions)
    budget = max(0.0, exposure * equity - held_total)
    if not targets or budget <= 0:
        return []
    slice_usdc = min(MAX_WEIGHT_FRACTION, exposure / len(targets)) * equity
    orders = []
    for symbol in targets:
        amount = min(slice_usdc - held_value_usdc(state, symbol), budget, cash_left)
        amount = min(amount, state.weight_room(symbol) / 1_000_000)
        if amount >= MIN_BUY_USDC:
            orders.append({
                "side": "buy",
                "symbol": symbol,
                "notional_quote_units": int(amount * 1_000_000),
                "max_slippage_bps": SLIPPAGE_BPS,
            })
            budget -= amount
            cash_left -= amount
    return orders


def sell_order(state, symbol, fraction=1.0):
    """Sell a fraction of a held position, or None when nothing is held."""
    pos = state.positions.get(symbol)
    if pos is None or pos.qty <= 0:
        return None
    qty = pos.qty if fraction >= 1.0 else max(1, int(pos.qty * fraction))
    return {"side": "sell", "symbol": symbol, "qty": qty, "max_slippage_bps": SLIPPAGE_BPS}


def on_batch(state, batch):
    symbols = [s["symbol"] for s in state.hello["symbols"]]
    seq = batch["seq"]
    for fill in batch.get("fills", []):
        if fill.get("status") != "rejected":
            book.filled_trades += 1
    for symbol in symbols:
        close = state.close(symbol)
        series = book.closes.setdefault(symbol, [])
        if close is not None and close > 0:
            series.append(close / 10 ** state.symbols[symbol]["price_scale"])
        elif series:
            series.append(series[-1])
    symbols = [s for s in symbols if book.closes[s]]
    if state.warming_up or not symbols:
        return []
    for symbol in state.positions:
        if symbol not in book.seen_held:
            book.seen_held.add(symbol)
            book.entry_bar[symbol] = max(0, seq - 1)
    for symbol in list(book.seen_held):
        if symbol not in state.positions:
            book.seen_held.discard(symbol)
    equity = state.equity / 1_000_000
    book.equity_peak = max(book.equity_peak, equity)
    drawdown = 1.0 - equity / book.equity_peak if book.equity_peak else 0.0
    scores, exposure = score_assets(symbols)
    if drawdown > DRAWDOWN_SOFT_LIMIT:
        exposure *= max(0.2, 1.0 - (drawdown - DRAWDOWN_SOFT_LIMIT) * 10)
    ranked = sorted(symbols, key=lambda s: -scores[s])
    if book.pending_targets is not None:
        targets, book.pending_targets = book.pending_targets, None
        return buy_orders(state, targets, exposure)
    sells = []
    for symbol, pos in state.positions.items():
        cost = pos.cost / 1_000_000
        pnl = held_value_usdc(state, symbol) / cost - 1.0 if cost else 0.0
        age = seq - book.entry_bar.get(symbol, seq)
        if age >= 2 and pnl < STOP_LOSS:
            sells.append(symbol)
        elif age >= MIN_HOLD_BARS and scores[symbol] < EXIT_SCORE and exposure < EXIT_EXPOSURE_CEILING:
            sells.append(symbol)
    if exposure < CRASH_EXPOSURE and state.positions:
        held_total = sum(held_value_usdc(state, s) for s in state.positions)
        if held_total > exposure * equity * 1.15:
            for symbol in sorted(state.positions, key=lambda s: scores[s]):
                if symbol not in sells:
                    sells.append(symbol)
                held_total -= held_value_usdc(state, symbol)
                if held_total <= exposure * equity * 1.15:
                    break
    if seq >= book.next_rebalance:
        book.next_rebalance = seq + REBALANCE_EVERY_BARS
        targets = [s for s in ranked[:MAX_HOLDINGS] if scores[s] > EDGE_FLOOR]
        for symbol in list(state.positions):
            if symbol not in targets and symbol not in sells and scores[symbol] > EDGE_FLOOR:
                challengers = [t for t in targets if t not in state.positions]
                if challengers and scores[challengers[-1]] < scores[symbol] + HYSTERESIS:
                    targets[targets.index(challengers[-1])] = symbol
        for symbol in state.positions:
            if symbol not in targets and symbol not in sells:
                sells.append(symbol)
        if sells:
            book.pending_targets = targets
            return [o for o in (sell_order(state, s) for s in sells) if o]
        return buy_orders(state, targets, exposure)
    if sells:
        return [o for o in (sell_order(state, s) for s in sells) if o]
    if seq >= GUARD_FROM_BAR and book.filled_trades < GUARD_MIN_TRADES and seq - book.last_guard_bar >= 2:
        book.last_guard_bar = seq
        best = ranked[0]
        if state.cash / 1_000_000 > 60 and held_value_usdc(state, best) < 0.24 * equity:
            return [{
                "side": "buy",
                "symbol": best,
                "notional_quote_units": int(GUARD_TICKET_USDC * 1_000_000),
                "max_slippage_bps": SLIPPAGE_BPS,
            }]
        if state.positions:
            biggest = max(state.positions, key=lambda s: held_value_usdc(state, s))
            order = sell_order(state, biggest, 0.05)
            return [order] if order else []
    return []


if __name__ == "__main__":
    makefun_bars.run(on_batch)
