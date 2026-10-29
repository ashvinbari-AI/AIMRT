"""Best-effort NSE equity universe downloader; BSE-exclusive securities can be appended manually."""
from pathlib import Path
import io, sys
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
OUT = DATA / "universe.csv"
URLS = [
    "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
]
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/130 Safari/537.36"}

def main():
    df = None
    for url in URLS:
        try:
            r = requests.get(url, headers=HEADERS, timeout=25)
            r.raise_for_status()
            candidate = pd.read_csv(io.BytesIO(r.content))
            candidate.columns = [str(c).strip().upper() for c in candidate.columns]
            if "SYMBOL" in candidate.columns:
                name_col = next((c for c in ["NAME OF COMPANY", "COMPANY NAME", "NAME"] if c in candidate.columns), None)
                df = pd.DataFrame({
                    "symbol": candidate["SYMBOL"].astype(str).str.strip(),
                    "name": candidate[name_col].astype(str).str.strip() if name_col else candidate["SYMBOL"].astype(str).str.strip(),
                    "exchange": "NSE",
                })
                df["yahoo_symbol"] = df["symbol"] + ".NS"
                df = df[df["symbol"].notna() & (df["symbol"] != "") & (df["symbol"].str.lower() != "nan")]
                break
        except Exception as e:
            print(f"Could not fetch {url}: {e}")
    if df is None:
        print("Automatic download failed. Get the official NSE equity CSV from:")
        print("https://www.nseindia.com/static/market-data/securities-available-for-trading")
        print("Save it as data/nse_equities.csv and rerun this script.")
        manual = DATA / "nse_equities.csv"
        if not manual.exists():
            sys.exit(1)
        src = pd.read_csv(manual)
        src.columns = [str(c).strip().upper() for c in src.columns]
        if "SYMBOL" not in src.columns:
            raise SystemExit("CSV must contain a SYMBOL column.")
        name_col = next((c for c in ["NAME OF COMPANY", "COMPANY NAME", "NAME"] if c in src.columns), None)
        df = pd.DataFrame({
            "symbol": src["SYMBOL"].astype(str).str.strip(),
            "name": src[name_col].astype(str).str.strip() if name_col else src["SYMBOL"].astype(str).str.strip(),
            "exchange": "NSE",
        })
        df["yahoo_symbol"] = df["symbol"] + ".NS"
    if OUT.exists():
        try:
            old = pd.read_csv(OUT)
            if "exchange" in old.columns:
                bse = old[old["exchange"].astype(str).str.upper().eq("BSE")]
                df = pd.concat([df, bse], ignore_index=True)
        except Exception:
            pass
    df = df[["symbol", "name", "exchange", "yahoo_symbol"]].drop_duplicates("yahoo_symbol")
    df.to_csv(OUT, index=False)
    print(f"Wrote {len(df)} securities to {OUT}")
    print("This is an NSE-derived universe, not a guarantee of every NSE+BSE-listed security.")
    print("Add BSE-exclusive securities to data/universe.csv using official BSE list + verified Yahoo symbols.")

if __name__ == "__main__":
    main()
