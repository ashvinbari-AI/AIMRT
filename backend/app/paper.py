"""Paper trading only. Nothing in this module (or this project) submits broker orders.

Gaps, slippage, halts and missing data can produce losses larger than the planned risk budget.
"""
from __future__ import annotations

import json
import math
import uuid
from datetime import datetime

from . import db
from .config import IST, settings

MODE = "PAPER_ONLY_NO_BROKER_ORDER"


def now_iso() -> str:
    return datetime.now(IST).isoformat()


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


def risk_budget() -> float:
    return round(settings.sim_capital * settings.risk_per_trade_pct / 100, 2)


def size_position(entry: float, stop: float, cash_available: float | None = None) -> dict:
    """Quantity limited by the ₹ risk budget (including estimated costs at the stop) and available cash."""
    if not entry or not stop or entry <= 0 or stop <= 0 or stop >= entry:
        raise ValueError("Require entry > stop > 0 for a long paper trade")
    budget = risk_budget()
    cash = settings.sim_capital if cash_available is None else cash_available
    per_share = entry - stop
    qty = max(0, min(math.floor(budget / per_share), math.floor(cash / entry)))
    while qty > 0 and per_share * qty + estimate_costs(entry * qty, stop * qty)["total_estimated_cost"] > budget:
        qty -= 1
    costs = estimate_costs(entry * qty, stop * qty) if qty else None
    return {"quantity": qty, "risk_budget_inr": budget, "risk_per_share": round(per_share, 2),
            "planned_loss_at_stop_inr": round(per_share * qty + (costs["total_estimated_cost"] if costs else 0), 2),
            "gross_value_inr": round(entry * qty, 2), "cash_available_inr": round(cash, 2),
            "estimated_costs_at_stop": costs,
            "reason_if_zero": None if qty else "Stop distance too wide for the ₹ risk budget after costs, or insufficient cash",
            "warning": "Gaps and slippage can make real losses exceed the planned amount."}


def _trades() -> list[dict]:
    out = []
    for r in db.rows("SELECT * FROM paper_trades ORDER BY entry_time_ist"):
        if r.get("payload"):
            try:
                r["estimated_costs"] = json.loads(r["payload"]).get("estimated_costs")
            except Exception:
                pass
        out.append(r)
    return out


def migrate_json_journal() -> int:
    """One-time import of the legacy data/reports/paper_trades.json journal."""
    p = settings.reports_dir / "paper_trades.json"
    if not p.exists():
        return 0
    try:
        legacy = json.loads(p.read_text(encoding="utf-8")).get("trades", [])
    except Exception:
        return 0
    have = {r["id"] for r in db.rows("SELECT id FROM paper_trades")}
    n = 0
    for t in legacy:
        if t.get("id") in have:
            continue
        db.insert("paper_trades", {
            "id": t["id"], "ticker": t["ticker"], "symbol": t.get("symbol"), "side": "BUY",
            "entry_price": t["entry_price"], "stop_loss": t["stop_loss"], "target_price": t.get("target_price"),
            "quantity": t["quantity"], "planned_risk_inr": t.get("planned_risk_inr"),
            "planned_loss_including_costs_inr": t.get("planned_loss_including_costs_inr"),
            "entry_time_ist": t.get("entry_time_ist"), "status": t.get("status", "OPEN"),
            "exit_price": t.get("exit_price"), "exit_time_ist": t.get("exit_time_ist"),
            "gross_pnl_inr": t.get("gross_pnl_inr"), "net_pnl_inr": t.get("net_pnl_inr"),
            "estimated_costs_inr": (t.get("estimated_costs") or {}).get("total_estimated_cost"),
            "data_source": "legacy intraday watchlist (Yahoo 5m)", "notes": t.get("notes"),
            "payload": {"migrated_from": "paper_trades.json", **{k: t.get(k) for k in ("estimated_costs", "estimated_costs_at_stop")}}})
        n += 1
    if n:
        p.rename(p.with_suffix(".json.migrated"))
    return n


def _today_realized_loss() -> float:
    today = datetime.now(IST).date().isoformat()
    r = db.one("SELECT COALESCE(SUM(net_pnl_inr),0) AS s FROM paper_trades WHERE status='CLOSED' AND substr(exit_time_ist,1,10)=?", (today,))
    return float(r["s"]) if r else 0.0


def account_state() -> dict:
    ts = _trades()
    open_t = [t for t in ts if t["status"] == "OPEN"]
    closed = [t for t in ts if t["status"] == "CLOSED"]
    realized = sum(t.get("net_pnl_inr") or 0 for t in closed)
    open_value = sum(t["entry_price"] * t["quantity"] for t in open_t)
    equity = settings.sim_capital + realized
    return {"starting_capital_inr": settings.sim_capital, "realized_net_pnl_inr": round(realized, 2),
            "equity_inr": round(equity, 2), "open_gross_exposure_inr": round(open_value, 2),
            "cash_available_inr": round(max(0.0, equity - open_value), 2),
            "open_risk_at_stops_inr": round(sum(t.get("planned_loss_including_costs_inr") or 0 for t in open_t), 2),
            "today_realized_pnl_inr": round(_today_realized_loss(), 2),
            "daily_loss_limit_inr": settings.daily_loss_limit_inr, "risk_budget_per_trade_inr": risk_budget(),
            "max_open_positions": settings.max_open_positions}


def risk_checks(payload: dict) -> dict:
    """Every rule a practice trade must pass, in plain words. Used by the dashboard checklist and by paper_open.
    NSE shares only (Indian market)."""
    ticker = str(payload.get("ticker", "")).strip().upper()
    entry, stop = float(payload.get("entry_price") or 0), float(payload.get("stop_loss") or 0)
    qty = int(payload.get("quantity") or 0)
    target = float(payload.get("target_price") or 0) or (entry + 2 * (entry - stop))
    st = account_state()
    ts = _trades()
    today = datetime.now(IST).date().isoformat()
    opened_today = sum(1 for t in ts if str(t.get("entry_time_ist", ""))[:10] == today)
    open_now = sum(1 for t in ts if t["status"] == "OPEN")
    value = entry * qty
    costs = estimate_costs(value, stop * qty) if entry > 0 and qty > 0 else {"total_estimated_cost": 0.0}
    planned = (entry - stop) * qty + costs["total_estimated_cost"]
    cap_pct = value / st["equity_inr"] * 100 if st["equity_inr"] > 0 else 100
    rr = (target - entry) / (entry - stop) if entry > stop > 0 else 0
    checks = [
        ("NSE share (Indian market)", ticker.endswith(".NS"), f"{ticker or '—'}: only NSE shares (ending .NS) are allowed"),
        ("Stop-loss below buy price", entry > stop > 0 and qty >= 1, f"buy ₹{entry:g}, stop-loss ₹{stop:g}, quantity {qty}"),
        (f"Loss at stop-loss within the {settings.risk_per_trade_pct:g}% risk budget (₹{risk_budget():g})", planned <= risk_budget() + 0.01,
         f"if the stop-loss is hit you lose about ₹{planned:.0f} including brokerage and taxes"),
        (f"Not more than {settings.max_position_pct:g}% of money in one share", cap_pct <= settings.max_position_pct + 0.01,
         f"this trade uses ₹{value:,.0f} = {cap_pct:.0f}% of your ₹{st['equity_inr']:,.0f}"),
        ("Enough practice cash", value <= st["cash_available_inr"] + 0.01, f"cash available ₹{st['cash_available_inr']:,.0f}"),
        (f"Profit target at least {settings.min_reward_risk:g}× the risk", rr >= settings.min_reward_risk - 1e-9,
         f"target ₹{target:g} → possible gain {rr:.1f}× the possible loss"),
        (f"Maximum open positions: {settings.max_open_positions} shares at once", open_now < settings.max_open_positions,
         f"{open_now} open now"),
        (f"Max {settings.max_trades_per_day} new trades per day", opened_today < settings.max_trades_per_day,
         f"{opened_today} opened today"),
        (f"Daily paper loss limit ₹{settings.daily_loss_limit_inr:g} not reached", st["today_realized_pnl_inr"] > -settings.daily_loss_limit_inr,
         f"today's result so far ₹{st['today_realized_pnl_inr']:,.0f}"),
    ]
    items = [{"rule": r, "ok": bool(ok), "detail": d} for r, ok, d in checks]
    return {"pass": all(i["ok"] for i in items), "checks": items, "planned_loss_inr": round(planned, 2), "costs": costs}


def paper_open(payload: dict) -> dict:
    ticker = str(payload.get("ticker", "")).strip().upper()
    entry, stop = float(payload.get("entry_price") or 0), float(payload.get("stop_loss") or 0)
    qty = int(payload.get("quantity") or 0)
    if not payload.get("manual_approval"):
        raise ValueError("Manual approval flag is required for every paper entry")
    rc = risk_checks(payload)
    if not rc["pass"]:
        failed = [f"{c['rule']} ({c['detail']})" for c in rc["checks"] if not c["ok"]]
        raise ValueError("BLOCKED by risk check: " + "; ".join(failed))
    costs, planned = rc["costs"], rc["planned_loss_inr"]
    trade = {"id": uuid.uuid4().hex[:8], "ticker": ticker, "symbol": payload.get("symbol") or ticker.split(".")[0],
             "side": "BUY", "entry_price": round(entry, 2), "stop_loss": round(stop, 2),
             "target_price": round(float(payload["target_price"]), 2) if payload.get("target_price") else round(entry + 2 * (entry - stop), 2),
             "quantity": qty, "planned_risk_inr": round((entry - stop) * qty, 2),
             "planned_loss_including_costs_inr": round(planned, 2), "entry_time_ist": now_iso(), "status": "OPEN",
             "forecast_id": payload.get("forecast_id"), "model_version": payload.get("model_version"),
             "data_source": payload.get("data_source"), "data_timestamp": payload.get("data_timestamp"),
             "notes": str(payload.get("notes") or "Manual approval confirmed for PAPER trade only")[:500],
             "payload": {"estimated_costs_at_stop": costs}}
    db.insert("paper_trades", trade)
    return {"trade": trade, "mode": MODE}


def paper_close(trade_id: str, payload: dict) -> dict:
    t = db.one("SELECT * FROM paper_trades WHERE id=? AND status='OPEN'", (trade_id,))
    if not t:
        raise ValueError("Open paper trade not found")
    price = float(payload.get("exit_price") or 0)
    if price <= 0:
        raise ValueError("exit_price must be positive")
    costs = estimate_costs(t["entry_price"] * t["quantity"], price * t["quantity"])
    gross = (price - t["entry_price"]) * t["quantity"]
    pl = json.loads(t["payload"] or "{}")
    pl["estimated_costs"] = costs
    with db.session() as con:
        con.execute("""UPDATE paper_trades SET status='CLOSED', exit_price=?, exit_time_ist=?, gross_pnl_inr=?,
                       estimated_costs_inr=?, net_pnl_inr=?, exit_notes=?, payload=? WHERE id=?""",
                    (round(price, 2), now_iso(), round(gross, 2), costs["total_estimated_cost"],
                     round(gross - costs["total_estimated_cost"], 2), str(payload.get("notes") or "Manual paper close")[:500],
                     json.dumps(pl), trade_id))
    return {"trade": db.one("SELECT * FROM paper_trades WHERE id=?", (trade_id,)), "mode": MODE}


def journal_summary() -> dict:
    ts = _trades()
    closed = [t for t in ts if t["status"] == "CLOSED"]
    return {"trades": ts, "open_count": sum(t["status"] == "OPEN" for t in ts), "closed_count": len(closed),
            "gross_pnl_inr": round(sum(t.get("gross_pnl_inr") or 0 for t in closed), 2),
            "estimated_costs_inr": round(sum(t.get("estimated_costs_inr") or 0 for t in closed), 2),
            "net_pnl_inr": round(sum(t.get("net_pnl_inr") or 0 for t in closed), 2),
            "account": account_state(), "mode": MODE,
            "warning": "Simulated only. Gaps, slippage and missing data can cause losses beyond the planned risk budget."}
