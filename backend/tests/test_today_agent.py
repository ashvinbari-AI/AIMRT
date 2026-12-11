"""Today's-shares agent: filters, ordering, news matching and the evening grading."""
import json

import pandas as pd

from app import today_agent as ta


def _row(sym, exp, rank=1, gap_open=100.0, prev=100.0, **kw):
    return {"symbol": sym, "name": f"{sym.title()} Industries Limited", "yahoo_symbol": f"{sym}.NS", "rank": rank,
            "expected_return_from_open_pct": exp, "data_confidence": "high", "opening_price": gap_open,
            "previous_close": prev, **kw}


def test_pick_filters_and_orders():
    rows = [_row("AAA", 1.0), _row("BBB", 2.0),
            _row("BAD", 3.0, announcements=[{"title": "SEBI penalty on company"}]),
            _row("SOLD", 2.5), _row("JUMP", 2.8, gap_open=108.0), _row("DOWN", -1.0), _row("NORANK", 4.0, rank=None)]
    deals = {"SOLD": [{"kind": "Block deal", "side": "SELL", "client": "X", "qty": 1e6, "price": 100}],
             "AAA": [{"kind": "Bulk deal", "side": "BUY", "client": "Some Mutual Fund", "qty": 5e5, "price": 100}]}
    pre = {"AAA": {"iep_pct": 0.5, "buy_qty": 300, "sell_qty": 100, "buy_share": 0.75}}
    picks, n = ta.pick(rows, pre, deals, [])
    assert [p["symbol"] for p in picks] == ["BBB", "AAA"]          # BAD/SOLD/JUMP removed, DOWN/NORANK never candidates
    assert n == 5
    aaa = picks[1]
    assert any("Mutual Fund" in w for w in aaa["why"]) and any("3.0x" in w for w in aaa["why"])


def test_market_headline_matched_by_company_name():
    r = _row("ZZZ", 1.0, name="Zentrix Power Limited")
    hl = [{"title": "Zentrix bags Rs 500 crore order", "source": "ET"}, {"title": "Nifty ends flat", "source": "ET"}]
    news = ta._news_for(r, hl)
    assert [n["title"] for n in news] == ["Zentrix bags Rs 500 crore order"]


def test_grade_uses_open_to_close_after_costs(monkeypatch, tmp_path):
    monkeypatch.setattr(ta, "DIR", tmp_path / "today")
    hist = tmp_path / "history"
    hist.mkdir()
    monkeypatch.setattr(ta, "HISTORY", hist)
    (hist / "R1.json").write_text(json.dumps({"rows": [_row("AAA", 1.0), _row("BBB", 0.5, rank=2)]}))
    ta.DIR.mkdir()
    (ta.DIR / "2026-11-16.json").write_text(json.dumps({"status": "ok", "session": "2026-11-16", "report_id": "R1",
                                                         "picks": [{"yahoo_symbol": "AAA.NS", "buy_price": 100.0}]}))
    import app.accuracy as acc
    monkeypatch.setattr(acc, "actual_closes", lambda t, s: (pd.Series({"AAA.NS": 102.0, "BBB.NS": 99.0}), True, {}))
    assert ta.grade_all() == 1
    d = json.loads((ta.DIR / "2026-11-16.json").read_text())
    from app.modeling import round_trip_cost_pct
    cost = round_trip_cost_pct(delivery=False) * 100
    assert abs(d["picks"][0]["result_pct"] - (2.0 - cost)) < 0.01
    assert d["grade"]["won"] == 1 and d["grade"]["final"]
    tr = ta.track_record()
    assert tr["days"] == 1 and tr["beat_average_days"] == 1


def test_hold_list_archive_and_check(monkeypatch, tmp_path):
    from app import swing_check as sc
    monkeypatch.setattr(sc, "DIR", tmp_path / "swing")
    ts = {"cases": 900, "hold_win_rate": 0.6, "hold_avg_pct": 2.0}
    rows = [{"symbol": "AAA", "name": "A", "yahoo_symbol": "AAA.NS", "price": 100, "expected_pct": 3, "rank": 1, "target_stop": ts},
            {"symbol": "NEW", "name": "N", "yahoo_symbol": "NEW.NS", "price": 50, "expected_pct": 9, "rank": 2,
             "target_stop": {**ts, "cases": 100}},                       # too little history: left out
            {"symbol": "DN", "name": "D", "yahoo_symbol": "DN.NS", "price": 10, "expected_pct": -1, "rank": 3, "target_stop": ts}]
    sc.archive({"buy_day": "2026-01-05", "sell_day": "2026-02-02", "hold_sessions": 20, "rows": rows})
    saved = json.loads((sc.DIR / "2026-01-05.json").read_text())
    assert [p["symbol"] for p in saved["picks"]] == ["AAA"]
    idx = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-02-02", "2026-02-03"])
    monkeypatch.setattr(sc, "_closes", lambda t, s: {"AAA.NS": pd.Series([100.0, 101, 110, 90], index=idx),
                                                     "^NSEI": pd.Series([100.0, 100, 102, 101], index=idx)})
    r = sc.check()
    l = r["lists"][0]
    from app.modeling import round_trip_cost_pct
    assert l["finished"] and abs(l["picks"][0]["move_pct"] - (10 - round_trip_cost_pct(delivery=True) * 100)) < 0.01
    assert l["nifty_pct"] == 2.0 and r["finished"]["beat_nifty"] == 1


def test_archive_keeps_full_preopen_and_never_overwrites(tmp_path, monkeypatch):
    import gzip
    monkeypatch.setattr(ta, "ARCHIVE", tmp_path)
    pre = {"AAA": {"iep_pct": 0.5, "buy_qty": 300, "sell_qty": 100, "buy_share": 0.75}}
    ta.archive("2026-11-17", pre, {"AAA": []}, "16-Nov-2026", [{"who": "FII", "net_cr": -10}])
    ta.archive("2026-11-17", {"BBB": {}}, {}, None, [])             # second call the same day is ignored
    ta.archive("2026-11-18", {}, {}, None, [])                      # no pre-open data -> nothing saved
    d = json.loads(gzip.decompress((tmp_path / "2026-11-17.json.gz").read_bytes()))
    assert list(d["preopen"]) == ["AAA"] and d["deals_day"] == "16-Nov-2026"
    assert not (tmp_path / "2026-11-18.json.gz").exists()
