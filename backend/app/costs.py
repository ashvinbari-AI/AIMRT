"""NSE cash-segment trading costs (brokerage, STT, exchange, SEBI, stamp, DP, GST, slippage).
Used by every backtest and live grade to turn returns into after-cost returns."""
from __future__ import annotations

from .config import settings


def estimate_costs(buy_value: float, sell_value: float, brokerage_per_order: float = 20.0,
                   slippage_bps: float | None = None, delivery: bool = False) -> dict:
    """Approximate NSE cash-segment charges. Intraday by default; `delivery=True` for overnight holds.
    Illustrative: verify current rates with your broker's tariff and contract notes."""
    slippage_bps = settings.slippage_bps if slippage_bps is None else slippage_bps
    buy, sell = max(0.0, buy_value), max(0.0, sell_value)
    turnover = buy + sell
    brokerage = min(brokerage_per_order, buy * 0.0003) + min(brokerage_per_order, sell * 0.0003)
    stt = (buy + sell) * 0.001 if delivery else sell * 0.00025
    exchange = turnover * 0.0000297
    sebi = turnover * 0.000001
    stamp = buy * (0.00015 if delivery else 0.00003)
    dp = 15.93 if delivery and sell > 0 else 0.0
    gst = 0.18 * (brokerage + exchange + sebi + dp)
    slippage = turnover * (slippage_bps / 10000)
    total = brokerage + stt + exchange + sebi + stamp + dp + gst + slippage
    return {"brokerage_estimate": round(brokerage, 2), "stt_estimate": round(stt, 2),
            "exchange_txn_estimate": round(exchange, 2), "sebi_fee_estimate": round(sebi, 2),
            "stamp_duty_estimate": round(stamp, 2), "dp_charge_estimate": round(dp, 2), "gst_estimate": round(gst, 2),
            "slippage_estimate": round(slippage, 2), "total_estimated_cost": round(total, 2),
            "product": "delivery" if delivery else "intraday",
            "disclaimer": "Illustrative only. Rates, rounding, broker plan and exchange levies change; verify with a contract note."}
