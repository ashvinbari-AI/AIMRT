import pytest
from fastapi.testclient import TestClient

from app import db, paper


@pytest.fixture(autouse=True)
def _clean_trades():
    db.execute("DELETE FROM paper_trades")
    yield


def test_cost_estimate_known_values():
    c = paper.estimate_costs(10000, 10000, slippage_bps=5)
    # brokerage 3+3, STT 2.5, exchange 0.594, SEBI 0.02, stamp 0.3, GST 18% of 6.614, slippage 10
    assert c["brokerage_estimate"] == 6.0 and c["stt_estimate"] == 2.5 and c["slippage_estimate"] == 10.0
    assert c["total_estimated_cost"] == pytest.approx(20.6, abs=0.01)
    d = paper.estimate_costs(10000, 10000, slippage_bps=5, delivery=True)
    assert d["stt_estimate"] == 20.0 and d["total_estimated_cost"] > c["total_estimated_cost"]


def test_sizing_respects_risk_budget_and_cash():
    s = paper.size_position(500, 490, cash_available=10000)
    assert s["risk_budget_inr"] == 100
    assert s["quantity"] <= 10 and s["planned_loss_at_stop_inr"] <= 100
    assert s["gross_value_inr"] <= 10000
    wide = paper.size_position(5000, 4000, cash_available=10000)
    assert wide["quantity"] == 0 and wide["reason_if_zero"]
    with pytest.raises(ValueError):
        paper.size_position(100, 101)


def test_open_requires_manual_approval_and_budget():
    base = {"ticker": "TEST.NS", "entry_price": 500, "stop_loss": 495, "quantity": 5}
    with pytest.raises(ValueError, match="Manual approval"):
        paper.paper_open(base)
    with pytest.raises(ValueError, match="risk budget"):
        paper.paper_open({**base, "quantity": 19, "manual_approval": True})
    with pytest.raises(ValueError, match="NSE"):
        paper.paper_open({**base, "ticker": "TEST.BO", "manual_approval": True})


def test_journal_persistence_pnl_and_limits():
    t1 = paper.paper_open({"ticker": "AAA.NS", "entry_price": 500, "stop_loss": 495, "quantity": 5, "manual_approval": True,
                           "model_version": "preopen-linear-x", "forecast_id": 1})["trade"]
    paper.paper_open({"ticker": "BBB.NS", "entry_price": 200, "stop_loss": 198, "quantity": 10, "manual_approval": True})
    with pytest.raises(ValueError, match="Maximum open"):
        paper.paper_open({"ticker": "CCC.NS", "entry_price": 100, "stop_loss": 99, "quantity": 5, "manual_approval": True})
    closed = paper.paper_close(t1["id"], {"exit_price": 510})["trade"]
    gross = (510 - 500) * 5
    assert closed["gross_pnl_inr"] == gross
    assert closed["net_pnl_inr"] == pytest.approx(gross - closed["estimated_costs_inr"], abs=0.01)
    j = paper.journal_summary()                   # re-read from SQLite
    assert j["closed_count"] == 1 and j["open_count"] == 1
    assert j["trades"][0]["model_version"] == "preopen-linear-x"
    assert j["account"]["equity_inr"] == pytest.approx(10000 + closed["net_pnl_inr"])


def test_daily_loss_limit_blocks_new_entries():
    for i in range(3):
        t = paper.paper_open({"ticker": f"L{i}.NS", "entry_price": 100, "stop_loss": 99, "quantity": 50,
                              "manual_approval": True})["trade"]
        paper.paper_close(t["id"], {"exit_price": 97.5})
        if paper.account_state()["today_realized_pnl_inr"] <= -200:
            break
    with pytest.raises(ValueError, match="Daily paper loss limit"):
        paper.paper_open({"ticker": "Z.NS", "entry_price": 100, "stop_loss": 99, "quantity": 5, "manual_approval": True})


def test_api_routes(setup_universe):
    from app.main import app
    c = TestClient(app)
    h = c.get("/api/health").json()
    assert h["status"] == "ok" and "gemini_configured" in h and "GEMINI" not in str(h.get("active_models"))
    assert c.get("/api/stock/..%2F..%2Fetc").status_code in (400, 404)
    assert c.get("/api/stock/NOTREAL$").status_code == 400
    assert c.get("/api/universe").json()["count"] == len(setup_universe)
    assert c.get("/api/report/history").status_code == 200
    assert c.get("/api/data/status").status_code == 200
    r = c.post("/api/paper/size", json={"entry_price": 500, "stop_loss": 490})
    assert r.status_code == 200 and r.json()["quantity"] > 0
    bad = c.post("/api/paper/open", json={"ticker": "X.NS", "entry_price": 100, "stop_loss": 99, "quantity": 1})
    assert bad.status_code == 400
    assert c.post("/api/paper/open", json={"ticker": "bad ticker", "entry_price": 1, "stop_loss": 0.5, "quantity": 1}).status_code == 422
    assert c.get("/api/paper/journal").json()["mode"] == "PAPER_ONLY_NO_BROKER_ORDER"


def test_risk_checklist_explains_each_rule(monkeypatch):
    """The dashboard checklist: one plain-language line per rule; concentration and reward/risk are enforced."""
    from app import paper
    from app.config import settings
    monkeypatch.setattr(settings, "max_position_pct", 20.0)
    ok = paper.risk_checks({"ticker": "SYN01.NS", "entry_price": 100, "stop_loss": 99, "target_price": 102, "quantity": 15})
    assert ok["pass"] and len(ok["checks"]) >= 9 and all(c["detail"] for c in ok["checks"])
    big = paper.risk_checks({"ticker": "SYN01.NS", "entry_price": 100, "stop_loss": 99.5, "quantity": 30})   # 30% of capital
    assert not big["pass"] and [c["rule"] for c in big["checks"] if not c["ok"]] == ["Not more than 20% of money in one share"]
    low_rr = paper.risk_checks({"ticker": "SYN01.NS", "entry_price": 100, "stop_loss": 99, "target_price": 100.5, "quantity": 10})
    assert not low_rr["pass"] and any("Profit target" in c["rule"] for c in low_rr["checks"] if not c["ok"])
    us = paper.risk_checks({"ticker": "AAPL", "entry_price": 100, "stop_loss": 99, "quantity": 10})
    assert not us["checks"][0]["ok"]                                               # Indian market only
