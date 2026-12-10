from __future__ import annotations
import json, pathlib
import numpy as np, pandas as pd, yaml
from vixscan.config import Config, parse_config
from vixscan.helpers import sha256, MONTH_CODES
from vixscan.sessions import sessions, vx_expiry, contract_symbol

REPO = pathlib.Path(__file__).resolve().parent.parent
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
CAL = sessions("XCBF", "2004-01-01", "2028-12-31")

def make_config(root, **overrides) -> Config:
  doc = yaml.safe_load((REPO/"config.yaml").read_text())
  for path, v in overrides.items():
    section, key = path.split("__")
    doc[section][key] = v
  return parse_config(doc, pathlib.Path(root))

def days(start:str, end:str) -> pd.DatetimeIndex: return CAL[(CAL >= start) & (CAL <= end)]

# one char per session: S spike (VIX 40, inverted), I inverted and calm, U upward, . neither. 300 calm sessions of VIX history come first
def pattern_curve(pattern:str, start:str="2018-01-02") -> tuple[pd.DataFrame, pd.DataFrame]:
  i0 = CAL.searchsorted(pd.Timestamp(start))
  dates, hist = CAL[i0:i0+len(pattern)], CAL[i0-300:i0]
  vix = np.array([40.0 if c == "S" else 15.0 for c in pattern])
  curve = pd.DataFrame({"date": dates, "vix": vix, "inverted": [c in "SI" for c in pattern], "upward": [c == "U" for c in pattern]})
  return curve, pd.DataFrame({"date": hist.append(dates), "close": np.r_[np.full(300, 15.0), vix]})

# full synthetic futures history. regime per session: +1 upward, -1 inverted, 0 neither. settles are a deterministic function of the VIX close
def synth(start:str, end:str, vix, regime) -> tuple[pd.DataFrame, pd.DataFrame]:
  dates = days(start, end)
  vix, regime = np.broadcast_to(np.asarray(vix, dtype=float), len(dates)), np.broadcast_to(np.asarray(regime), len(dates))
  rows = []
  for p in pd.period_range(dates[0], dates[-1] + pd.Timedelta(days=150), freq="M"):
    expiry = vx_expiry(p.year, p.month, CAL)
    live = (dates <= expiry) & (dates >= expiry - pd.Timedelta(days=250))
    dte = (expiry - dates[live]).days.to_numpy()
    settle = np.where(regime[live] == 0, vix[live] - 2 + 0.01*dte, vix[live] + regime[live]*(1 + 0.01*dte))
    rows.append(pd.DataFrame({"date": dates[live], "contract": contract_symbol(p.year, p.month), "expiry": expiry, "open": settle, "high": settle,
                              "low": settle, "close": settle, "settle": settle, "volume": 1000.0, "open_interest": 5000.0,
                              "is_final": dates[live] == expiry, "source": "synth"}))
  fut = pd.concat([r for r in rows if len(r)], ignore_index=True).sort_values(["date", "expiry"]).reset_index(drop=True)
  hist = CAL[CAL.searchsorted(dates[0])-300:CAL.searchsorted(dates[0])]
  return fut, pd.DataFrame({"date": hist.append(dates), "open": np.r_[np.full(300, vix[0]), vix], "high": np.r_[np.full(300, vix[0]), vix],
                            "low": np.r_[np.full(300, vix[0]), vix], "close": np.r_[np.full(300, vix[0]), vix]})

def set_price(fut:pd.DataFrame, contract:str, date:str, settle:float|None=None, high:float|None=None) -> None:
  hit = (fut.contract == contract) & (fut.date == pd.Timestamp(date))
  assert hit.sum() == 1, f"{contract} {date} matches {hit.sum()} rows"
  if settle is not None: fut.loc[hit, ["settle", "high"]] = settle
  if high is not None: fut.loc[hit, "high"] = high

def futures_csv(g:pd.DataFrame, archive:bool, scale:float=1.0, preamble:str="", trailing_comma:bool=False) -> bytes:
  year, month = g.expiry.iloc[0].year, g.expiry.iloc[0].month
  label = f"{MONTH_CODES[month-1]} ({MONTHS[month-1]} {year%100:02d})" if archive else f"{MONTH_CODES[month-1]} ({MONTHS[month-1]} {year})"
  lines = [preamble] if preamble else []
  lines.append("Trade Date,Futures,Open,High,Low,Close,Settle,Change,Total Volume,EFP,Open Interest")
  for r in g.itertuples(index=False):
    s = r.settle*(scale if archive and r.date < pd.Timestamp("2007-03-26") else 1.0)
    lines.append(f"{r.date:%m/%d/%Y}" if archive else f"{r.date:%Y-%m-%d}")
    lines[-1] += f",{label},{s:.4f},{s:.4f},{s:.4f},{s:.4f},{s:.4f},0,{int(r.volume)},0,{int(r.open_interest)}" + ("," if trailing_comma else "")
  return ("\n".join(lines) + "\n").encode()

def futures_name(g:pd.DataFrame, archive:bool) -> str:
  e = g.expiry.iloc[0]
  return f"CFE_{MONTH_CODES[e.month-1]}{e.year%100:02d}_VX.csv" if archive else f"VX_{e:%Y-%m-%d}.csv"

def vix_csv(vix:pd.DataFrame) -> bytes:
  rows = [f"{r.date:%m/%d/%Y},{r.open:.6f},{r.high:.6f},{r.low:.6f},{r.close:.6f}" for r in vix.itertuples(index=False)]
  return ("DATE,OPEN,HIGH,LOW,CLOSE\n" + "\n".join(rows) + "\n").encode()

def write_raw(cfg:Config, files:dict[str, bytes]) -> None:
  cfg.raw.mkdir(parents=True, exist_ok=True)
  for name, body in files.items(): (cfg.raw/name).write_bytes(body)
  entries = {n:{"url": "test", "sha256": sha256(b), "bytes": len(b), "downloaded_at": "test", "history": []} for n,b in files.items()}
  (cfg.raw/"manifest.json").write_text(json.dumps(entries))

def raw_files(fut:pd.DataFrame, vix:pd.DataFrame, archive:bool=False, **kw) -> dict[str, bytes]:
  out = {futures_name(g, archive): futures_csv(g, archive, **kw) for _,g in fut.groupby("contract")}
  return {**out, "VIX_History.csv": vix_csv(vix)}
