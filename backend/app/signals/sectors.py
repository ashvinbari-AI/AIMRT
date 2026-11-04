"""Strategy 4 - sector strength.

Sector of each share: NSE's index constituent lists (Nifty Total Market, Nifty 500, Microcap 250) give the sector
for most shares; the rest use Yahoo's sector mapped to NSE names. Cached in data/sector_map.csv.
The map is today's classification applied to history (sectors rarely change; small bias, noted).

Sector returns are built from the shares in our own universe (equal weight), so every sector has a series and
nothing needs to be downloaded per index. All inputs are previous-session values (already shifted in X):

  s_sec_r1, s_sec_r5         sector's average previous-session and 5-session return
  s_rel_sec_r1, s_rel_sec_r5 share's return minus its sector's
  s_sec_rank_r1, s_sec_rank_r5  sector's rank among all sectors (0 = weakest, 1 = strongest)
  s_sec_breadth              share of the sector's stocks that rose in the previous session
"""
from __future__ import annotations

import logging

import pandas as pd

from ..config import settings
from ..sources import nse

log = logging.getLogger("imi.sectors")
MAP_FILE = settings.data_dir / "sector_map.csv"
LISTS = ["ind_niftytotalmarket_list.csv", "ind_nifty500list.csv", "ind_niftymicrocap250_list.csv"]
YAHOO_TO_NSE = {"Technology": "Information Technology", "Financial Services": "Financial Services",
                "Healthcare": "Healthcare", "Industrials": "Capital Goods", "Basic Materials": "Chemicals",
                "Consumer Cyclical": "Consumer Durables", "Consumer Defensive": "Fast Moving Consumer Goods",
                "Energy": "Oil Gas & Consumable Fuels", "Utilities": "Power", "Real Estate": "Realty",
                "Communication Services": "Telecommunication"}
SECTOR_FEATURES = ["s_sec_r1", "s_sec_r5", "s_rel_sec_r1", "s_rel_sec_r5", "s_sec_rank_r1", "s_sec_rank_r5", "s_sec_breadth"]


def sector_map(symbols: list[str], refresh: bool = False) -> pd.Series:
    """NSE symbol -> sector name ('Unknown' if NSE has none)."""
    known = pd.read_csv(MAP_FILE, index_col="symbol")["sector"] if MAP_FILE.exists() and not refresh else pd.Series(dtype=str)
    missing = [s for s in symbols if s not in known.index]
    if missing:
        found = {}
        for f in LISTS:
            p = nse.archive_file(f"https://nsearchives.nseindia.com/content/indices/{f}", f)
            if p:
                lst = pd.read_csv(p)
                found.update({s: i for s, i in zip(lst["Symbol"], lst["Industry"]) if s in missing})
        # Not in any NSE list: use Yahoo's sector, translated to NSE's sector names.
        import yfinance as yf
        for s in missing:
            if s in found:
                continue
            if nse.OFFLINE:
                found[s] = "Unknown"
                continue
            try:
                ysec = yf.Ticker(f"{s}.NS").info.get("sector") or ""
            except Exception:
                ysec = ""
            found[s] = YAHOO_TO_NSE.get(ysec, "Unknown")
        known = pd.concat([known, pd.Series(found, dtype=str)])
        known.rename("sector").rename_axis("symbol").to_csv(MAP_FILE)
    return known.reindex(symbols).fillna("Unknown")


def add_sector_features(X: pd.DataFrame, min_members: int = 3) -> pd.DataFrame:
    tick = X.index.get_level_values("ticker")
    syms = pd.Index(tick.unique()).str.replace(r"\.NS$", "", regex=True)
    smap = sector_map(list(syms))
    sec = pd.Series(smap.to_numpy(), index=pd.Index(tick.unique())).reindex(tick).to_numpy()
    X = X.assign(sector=sec)
    keys = [X.index.get_level_values("date"), X["sector"]]
    g = X.groupby(keys)
    n = g["f_r1"].transform("count")
    ok = (X["sector"] != "Unknown") & (n >= min_members)
    X["s_sec_r1"] = g["f_r1"].transform("mean").where(ok)
    X["s_sec_r5"] = g["f_r5"].transform("mean").where(ok)
    X["s_rel_sec_r1"] = X["f_r1"] - X["s_sec_r1"]
    X["s_rel_sec_r5"] = X["f_r5"] - X["s_sec_r5"]
    X["s_sec_breadth"] = g["f_r1"].transform(lambda s: (s > 0).mean()).where(ok)
    # Rank of each sector among sectors on the same date.
    sub = X.loc[ok, ["sector", "s_sec_r1", "s_sec_r5"]]
    per = sub.groupby([sub.index.get_level_values("date"), sub["sector"]])[["s_sec_r1", "s_sec_r5"]].first()
    rk = per.groupby(level=0).rank(pct=True)
    idx = pd.MultiIndex.from_arrays(keys)
    X["s_sec_rank_r1"] = rk["s_sec_r1"].reindex(idx).to_numpy()
    X["s_sec_rank_r5"] = rk["s_sec_r5"].reindex(idx).to_numpy()
    return X
