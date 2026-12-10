from __future__ import annotations
import json, pathlib, re, datetime
import numpy as np, pandas as pd
from vixscan.helpers import DataError

CHAIN_COLS = ["symbol", "root", "expiry", "right", "strike", "bid", "ask", "bid_size", "ask_size", "volume", "open_interest"]
OCC_RE = re.compile(r"^([A-Z]+)(\d{6})([CP])(\d{8})$")

# root, then yymmdd of the settlement date, C or P, strike times 1000 in eight digits
def parse_symbol(sym:str) -> tuple[str, pd.Timestamp, str, float]:
  if (m:=OCC_RE.match(sym.strip())) is None: raise DataError(f"{sym!r} is not an option symbol")
  return m[1], pd.Timestamp(datetime.datetime.strptime(m[2], "%y%m%d")), m[3], int(m[4])/1000

def _finish(df:pd.DataFrame, where:str) -> pd.DataFrame:
  df = df.astype({"strike": float, "bid": float, "ask": float, "bid_size": float, "ask_size": float, "volume": float, "open_interest": float})
  if not set(df.right) <= {"C", "P"}: raise DataError(f"{where}: right must be C or P")
  if df[["strike", "bid", "ask"]].isna().any().any() or (df.strike <= 0).any() or (df[["bid", "ask"]] < 0).any().any():
    raise DataError(f"{where}: bad strikes or quotes")
  if df.duplicated(["root", "expiry", "right", "strike"]).any(): raise DataError(f"{where}: the same option appears twice")
  return df.sort_values(["expiry", "root", "strike", "right"]).reset_index(drop=True)[CHAIN_COLS]

# the delayed-quote JSON Cboe serves to its own quote table. Cboe's site terms prohibit pulling it with a program, so this reads a file you saved
def load_cboe_json(path:pathlib.Path|str) -> tuple[pd.DataFrame, dict]:
  doc = json.loads(pathlib.Path(path).read_text())
  try: opts, data = doc["data"]["options"], doc["data"]
  except (KeyError, TypeError) as e: raise DataError(f"{path}: not a Cboe delayed-quote file") from e
  if not opts: raise DataError(f"{path}: empty chain")
  parsed = [parse_symbol(o["option"]) for o in opts]
  df = pd.DataFrame({"symbol": [o["option"] for o in opts], "root": [p[0] for p in parsed], "expiry": [p[1] for p in parsed],
                     "right": [p[2] for p in parsed], "strike": [p[3] for p in parsed], "bid": [o["bid"] for o in opts],
                     "ask": [o["ask"] for o in opts], "bid_size": [o.get("bid_size", np.nan) for o in opts],
                     "ask_size": [o.get("ask_size", np.nan) for o in opts], "volume": [o.get("volume", np.nan) for o in opts],
                     "open_interest": [o.get("open_interest", np.nan) for o in opts]})
  stamp = data.get("last_trade_time") or doc.get("timestamp")
  return _finish(df, str(path)), {"asof": pd.Timestamp(stamp).normalize() if stamp else None, "spot": data.get("current_price"),
                                  "source": "cboe-json", "stamp": stamp}

# any broker export works once its columns are renamed to: expiry, right, strike, bid, ask, and optionally root, symbol, bid_size, ask_size, volume,
# open_interest
def load_csv(path:pathlib.Path|str) -> tuple[pd.DataFrame, dict]:
  df = pd.read_csv(path)
  if (missing:={"expiry", "right", "strike", "bid", "ask"} - set(df.columns)): raise DataError(f"{path}: missing columns {sorted(missing)}")
  df["expiry"], df["right"] = pd.to_datetime(df.expiry), df.right.astype(str).str.upper().str[0]
  for col, default in (("root", "VIX"), ("bid_size", np.nan), ("ask_size", np.nan), ("volume", np.nan), ("open_interest", np.nan)):
    if col not in df.columns: df[col] = default
  if "symbol" not in df.columns: df["symbol"] = [f"{r}{e:%y%m%d}{c}{round(k*1000):08d}" for r,e,c,k in zip(df.root, df.expiry, df.right, df.strike)]
  return _finish(df, str(path)), {"asof": None, "spot": None, "source": "csv", "stamp": None}

def load_chain(path:pathlib.Path|str) -> tuple[pd.DataFrame, dict]:
  return load_cboe_json(path) if str(path).lower().endswith(".json") else load_csv(path)
