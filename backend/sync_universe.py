"""Download the official NSE equity list (EQUITY_L.csv) into data/universe.csv.

Keeps SERIES and ISIN so the liquid-universe builder can restrict itself to EQ-series shares.
BSE-only rows already present in data/universe.csv are preserved. Run with --liquid to also rebuild the
liquid universe (data/universe_liquid.csv) from provider data.
"""
from pathlib import Path
import io, sys
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
OUT = DATA / "universe.csv"
URLS = ["https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"]
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/130 Safari/537.36"}


def _frame(src: pd.DataFrame) -> pd.DataFrame:
    src.columns = [str(c).strip().upper() for c in src.columns]
    if "SYMBOL" not in src.columns:
        raise ValueError("CSV must contain a SYMBOL column.")
    name_col = next((c for c in ["NAME OF COMPANY", "COMPANY NAME", "NAME"] if c in src.columns), None)
    df = pd.DataFrame({
        "symbol": src["SYMBOL"].astype(str).str.strip(),
        "name": src[name_col].astype(str).str.strip() if name_col else src["SYMBOL"].astype(str).str.strip(),
        "exchange": "NSE",
        "series": src["SERIES"].astype(str).str.strip() if "SERIES" in src.columns else "",
        "isin": src["ISIN NUMBER"].astype(str).str.strip() if "ISIN NUMBER" in src.columns else "",
    })
    df["yahoo_symbol"] = df["symbol"] + ".NS"
    return df[df["symbol"].notna() & (df["symbol"] != "") & (df["symbol"].str.lower() != "nan")]


def main():
    df = None
    for url in URLS:
        try:
            r = requests.get(url, headers=HEADERS, timeout=25)
            r.raise_for_status()
            df = _frame(pd.read_csv(io.BytesIO(r.content)))
            break
        except Exception as e:
            print(f"Could not fetch {url}: {e}")
    if df is None:
        manual = DATA / "nse_equities.csv"
        print("Automatic download failed. Get the official NSE equity CSV from:")
        print("https://www.nseindia.com/static/market-data/securities-available-for-trading")
        print("Save it as data/nse_equities.csv and rerun this script.")
        if not manual.exists():
            sys.exit(1)
        df = _frame(pd.read_csv(manual))
    if OUT.exists():
        try:
            old = pd.read_csv(OUT, dtype=str)
            if "exchange" in old.columns:
                bse = old[old["exchange"].astype(str).str.upper().eq("BSE")]
                df = pd.concat([df, bse], ignore_index=True)
        except Exception:
            pass
    cols = ["symbol", "name", "exchange", "yahoo_symbol", "series", "isin"]
    df = df.reindex(columns=cols).fillna("").drop_duplicates("yahoo_symbol")
    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df)} securities to {OUT} (series: {df['series'].value_counts().to_dict()})")
    print("This is an NSE-derived list, not a guarantee of every NSE+BSE-listed security.")
    if "--liquid" in sys.argv:
        sys.path.insert(0, str(ROOT / "backend"))
        from app.universe import build_liquid_universe
        meta = build_liquid_universe()
        print(f"Liquid universe: {meta['selected']} selected from {meta['candidates_eq_series']} EQ candidates; "
              f"excluded: {meta['excluded_counts']}")


if __name__ == "__main__":
    main()
