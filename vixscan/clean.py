from __future__ import annotations
import csv, json, re, datetime
import numpy as np, pandas as pd
from vixscan.config import Config
from vixscan.fetch import verify_raw, FUTURES_HEADER
from vixscan.helpers import MONTH_CODES, DataError, atomic_write, log
from vixscan.sessions import sessions, vx_expiry, contract_symbol

MONTH_NAMES = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
NUMERIC = ("open", "high", "low", "close", "settle", "change", "volume", "efp", "open_interest")
FUTURES_COLS = ["date", "contract", "expiry", "open", "high", "low", "close", "settle", "volume", "open_interest", "is_final", "source"]
ARCHIVE_RE, LISTED_RE = re.compile(r"^CFE_([FGHJKMNQUVXZ])(\d\d)_VX\.csv$"), re.compile(r"^VX_(\d{4}-\d\d-\d\d)\.csv$")
LABEL_RE = re.compile(r"^([FGHJKMNQUVXZ]) \(([A-Z][a-z]{2}) (\d{2}|\d{4})\)$")
# a settle further than this from both neighbours, which agree with each other, is a bad print and not a move
REVERT_LOG, NEIGHBOUR_LOG, VIX_RATIO = 0.30, 0.15, (0.25, 4.0)

def _num(x:str, where:str) -> float:
  if (x:=x.strip()) == "": return float("nan")
  try: return float(x)
  except ValueError as e: raise DataError(f"{where}: {x!r} is not a number") from e

def _date(x:str, where:str) -> pd.Timestamp:
  for fmt in ("%Y-%m-%d", "%m/%d/%Y"):
    try: return pd.Timestamp(datetime.datetime.strptime(x.strip(), fmt))
    except ValueError: pass
  raise DataError(f"{where}: {x!r} is not a date")

# the files differ in date format, preamble lines, blank lines and trailing commas, but never in column order
def parse_futures_file(name:str, text:str) -> pd.DataFrame:
  lines, header = text.lstrip("﻿").splitlines(), FUTURES_HEADER.decode()
  if (start:=next((i for i,line in enumerate(lines) if line.strip() == header), None)) is None: raise DataError(f"{name}: header row not found")
  rows = []
  for n,rec in enumerate(csv.reader(lines[start+1:]), start+2):
    while rec and rec[-1].strip() == "": rec.pop()
    if not rec: continue
    if len(rec) != 11: raise DataError(f"{name}:{n}: expected 11 fields, got {len(rec)}")
    rows.append((_date(rec[0], f"{name}:{n}"), rec[1].strip(), *(_num(x, f"{name}:{n}") for x in rec[2:])))
  if not rows: raise DataError(f"{name}: no data rows")
  df = pd.DataFrame(rows, columns=["date", "label", *NUMERIC])
  if df.label.nunique() != 1 or (m:=LABEL_RE.match(df.label[0])) is None: raise DataError(f"{name}: unexpected contract labels {set(df.label)}")
  code, mon, yr = m.groups()
  year, month = int(yr)%100 + 2000, MONTH_CODES.index(code)+1
  if MONTH_NAMES[month-1] != mon: raise DataError(f"{name}: label {df.label[0]!r} mixes month code and month name")
  if (am:=ARCHIVE_RE.match(name)) is not None and (am[1], int(am[2])) != (code, year%100):
    raise DataError(f"{name}: label {df.label[0]!r} is a different contract")
  if (lm:=LISTED_RE.match(name)) is not None and lm[1][:7] != f"{year}-{month:02d}":
    raise DataError(f"{name}: label {df.label[0]!r} is a different contract")
  if am is None and lm is None: raise DataError(f"{name}: not a VX futures file name")
  if df.date.duplicated().any() or not df.date.is_monotonic_increasing: raise DataError(f"{name}: trade dates are duplicated or out of order")
  return df.assign(year=year, month=month, source=name, listed_expiry=pd.Timestamp(lm[1]) if lm is not None else pd.NaT).drop(columns=["label"])

def _fmt(df:pd.DataFrame, cols:list[str], limit:int=12) -> str:
  return df[cols].head(limit).to_string(index=False) + (f"\n... {len(df)-limit} more" if len(df) > limit else "")

def find_bad_prints(fut:pd.DataFrame, vix:pd.Series) -> pd.DataFrame:
  g = fut.sort_values(["contract", "date"]).groupby("contract").settle
  a, b = np.log(fut.settle/g.shift(1)), np.log(fut.settle/g.shift(-1))
  revert = (a.abs() > REVERT_LOG) & (b.abs() > REVERT_LOG) & (np.sign(a) == np.sign(b)) & ((a-b).abs() < NEIGHBOUR_LOG)
  ratio = fut.settle/fut.date.map(vix)
  return fut[revert | (ratio < VIX_RATIO[0]) | (ratio > VIX_RATIO[1])]

# the index history runs back past the first future, so it gets its own stretch of the calendar. a session the file lacks must be listed
def clean_vix(cfg:Config, last_year:int) -> tuple[pd.DataFrame, dict]:
  df = pd.read_csv(cfg.raw/"VIX_History.csv")
  if list(df.columns) != ["DATE", "OPEN", "HIGH", "LOW", "CLOSE"]: raise DataError(f"VIX_History.csv: unexpected columns {list(df.columns)}")
  df = df.set_axis(["date", "open", "high", "low", "close"], axis=1).assign(date=lambda x: pd.to_datetime(x.date, format="%m/%d/%Y"))
  if df.date.duplicated().any() or not df.date.is_monotonic_increasing: raise DataError("VIX_History.csv: dates are duplicated or out of order")
  cal = sessions(cfg.data.calendar, f"{min(df.date.iloc[0].year, cfg.data.futures_start_year)}-01-01", f"{last_year+1}-12-31")
  off = df[~df.date.isin(cal)]
  df = df[df.date.isin(cal)].reset_index(drop=True)
  if not len(df): raise DataError("VIX_History.csv: no rows on exchange sessions")
  known = pd.DatetimeIndex([pd.Timestamp(d) for d in cfg.data.vix_missing_sessions])
  missing = cal[(cal >= df.date.iloc[0]) & (cal <= df.date.iloc[-1])].difference(pd.DatetimeIndex(df.date))
  if len(new:=missing.difference(known)):
    raise DataError(f"VIX index has no row for sessions {list(new.date)[:10]}, list in data.vix_missing_sessions if real")
  if len(stale:=known[(known >= df.date.iloc[0]) & (known <= df.date.iloc[-1])].difference(missing)):
    raise DataError(f"data.vix_missing_sessions lists sessions the VIX file has: {list(stale.date)}")
  if (df.date < pd.Timestamp(cfg.data.required_from)).sum() < cfg.data.min_vix_history:
    raise DataError(f"VIX history starts {df.date.iloc[0].date()}, fewer than data.min_vix_history sessions before {cfg.data.required_from}")
  if df[["open", "high", "low", "close"]].isna().any().any() or (df.close <= 0).any():
    raise DataError("VIX_History.csv: missing or non-positive prices")
  return df, {"rows": len(df), "first": df.date.iloc[0], "last": df.date.iloc[-1], "off_calendar_rows_dropped": len(off),
              "listed_missing_sessions": len(missing)}

def clean_futures(cfg:Config, cal:pd.DatetimeIndex, vix:pd.DataFrame) -> tuple[pd.DataFrame, dict]:
  names = sorted(p.name for p in cfg.raw.glob("*.csv") if ARCHIVE_RE.match(p.name) or LISTED_RE.match(p.name))
  if not names: raise DataError(f"no futures files in {cfg.raw}")
  raw = pd.concat([parse_futures_file(n, (cfg.raw/n).read_text()) for n in names], ignore_index=True)
  raw["contract"] = [contract_symbol(y, m) for y,m in zip(raw.year, raw.month)]
  q:dict = {"files": len(names), "raw_rows": len(raw)}

  bad_keys = {(f, pd.Timestamp(d)) for f,d in (b.split("@") for b in cfg.data.bad_prints)}
  is_bad = pd.Series([k in bad_keys for k in zip(raw.source, raw.date)], index=raw.index)
  if (stale:=bad_keys - set(zip(raw.source[is_bad], raw.date[is_bad]))): raise DataError(f"data.bad_prints entries match no raw row: {sorted(stale)}")
  raw = raw[~is_bad]

  old = raw.date < pd.Timestamp(cfg.data.rescale_date)
  raw.loc[old, ["open", "high", "low", "close", "settle"]] /= cfg.data.rescale_factor
  q["bad_prints_dropped"], q["rows_rescaled"], q["unsettled_rows_dropped"] = len(bad_keys), int(old.sum()), int((~(raw.settle > 0)).sum())
  raw = raw[raw.settle > 0]

  off = raw[~raw.date.isin(cal)]
  if len(unknown:=off[~off.date.isin(pd.DatetimeIndex(cfg.data.futures_only_sessions))]):
    raise DataError(f"futures rows on days {cfg.data.calendar} is closed, list in data.futures_only_sessions if real:\n"
                    + _fmt(unknown, ["source", "date", "settle"]))
  q["futures_only_session_rows_dropped"] = len(off)
  raw = raw[raw.date.isin(cal)]

  # the archive and the per-contract files overlap for 2013-2015 expiries and must agree wherever both carry a settle
  spread = raw.groupby(["contract", "date"]).settle.agg(["min", "max", "size"])
  if len(conflict:=spread[spread["max"]-spread["min"] > 1e-6]):
    raise DataError(f"archive and per-contract files disagree:\n{conflict.head(12).to_string()}")
  q["overlap_rows_agreeing"] = int((spread["size"] > 1).sum())
  fut = raw.sort_values("source").drop_duplicates(["contract", "date"], keep="last").sort_values(["date", "year", "month"]).reset_index(drop=True)

  # expiry comes from the rule, the files only confirm it
  contracts = fut.groupby("contract").agg(year=("year", "first"), month=("month", "first"), last=("date", "max"), listed=("listed_expiry", "max"))
  contracts["expiry"] = [vx_expiry(y, m, cal) for y,m in zip(contracts.year, contracts.month)]
  data_end = fut.date.max()
  seen = contracts.listed.where(contracts.listed.notna(), contracts["last"].where(contracts["last"] < data_end))
  wrong = contracts[seen.notna() & (seen != contracts.expiry)].assign(seen=seen)
  req = pd.Timestamp(cfg.data.required_from)
  if len(fatal:=wrong[wrong.expiry >= req]):
    raise DataError(f"settlement dates differ from the expiry rule:\n{fatal[['expiry', 'seen']].to_string()}")
  contracts.loc[wrong.index, "expiry"] = wrong.seen
  q["pre_required_expiry_exceptions"] = {k:str(v.date()) for k,v in wrong.seen.items()}

  have = set(zip(contracts.year, contracts.month))
  want = [(p.year, p.month) for p in pd.period_range(req, contracts.expiry.max(), freq="M")]
  if (gaps:=[contract_symbol(y, m) for y,m in want if (y, m) not in have]): raise DataError(f"contract months missing from {req.date()} on: {gaps}")

  fut["expiry"] = fut.contract.map(contracts.expiry)
  if len(late:=fut[fut.date > fut.expiry]): raise DataError(f"rows dated after final settlement:\n{_fmt(late, ['source', 'date', 'expiry'])}")
  fut["is_final"] = fut.date == fut.expiry
  expired = contracts[(contracts.expiry <= data_end) & (contracts.expiry >= req)]
  if (unsettled:=sorted(set(expired.index) - set(fut.contract[fut.is_final]))):
    raise DataError(f"expired contracts with no final settlement row: {unsettled}")

  if len(bad:=find_bad_prints(fut, vix.set_index("date").close)):
    raise DataError("suspect settles, list in data.bad_prints as FILE@DATE if wrong:\n" + _fmt(bad, ["source", "date", "contract", "settle"]))
  if fut[["settle", "volume", "open_interest"]].isna().any().any(): raise DataError("futures rows with missing settle, volume or open interest")

  first = fut.groupby("contract").date.min()
  holes = {c: [str(d.date()) for d in cal[(cal >= first[c]) & (cal <= min(e, data_end))].difference(pd.DatetimeIndex(fut.date[fut.contract == c]))]
           for c,e in contracts.expiry.items()}
  q["contracts"], q["rows"], q["first"], q["last"] = len(contracts), len(fut), fut.date.min(), data_end
  q["session_gaps"] = {c:{"n": len(h), "first": h[0], "last": h[-1]} for c,h in holes.items() if h}
  return fut[FUTURES_COLS], q

def clean_spy(cfg:Config, cal:pd.DatetimeIndex, vix:pd.DataFrame, end:pd.Timestamp) -> tuple[pd.DataFrame|None, dict]:
  if not (p:=cfg.raw/"SPY.csv").exists(): return None, {"present": False}
  df = pd.read_csv(p, parse_dates=["Date"]).rename(columns={"Date": "date", "Close": "close", "Adj Close": "adj_close"})
  df = df[["date", "close", "adj_close"]]
  df = df[df.date.isin(cal) & (df.date <= end)].reset_index(drop=True)
  want = cal[(cal >= pd.Timestamp(cfg.data.required_from)) & (cal <= end)]
  if len(missing:=want.difference(pd.DatetimeIndex(df.date))): raise DataError(f"SPY has no row for sessions {list(missing.date)[:10]}")
  if df[["close", "adj_close"]].isna().any().any() or (df[["close", "adj_close"]] <= 0).any().any():
    raise DataError("SPY: missing or non-positive prices")
  ret, factor = df.adj_close.pct_change(), df.adj_close/df.close
  corr = float(ret.corr(df.date.map(vix.set_index("date").close).pct_change()))
  # NOTE: these catch a wrong ticker, a split-broken series or unadjusted data. they do not replace a spot check against an official source
  if ret.abs().max() > 0.25 or (factor > 1+1e-6).any() or (factor.diff().dropna() < -1e-4).any() or corr > -0.5:
    raise DataError(f"SPY fails sanity checks: max |return| {ret.abs().max():.3f}, adjustment factor max {factor.max():.4f}, VIX corr {corr:.2f}")
  return df, {"present": True, "rows": len(df), "first": df.date.iloc[0], "last": df.date.iloc[-1], "corr_with_vix_changes": round(corr, 3),
              "total_return_factor": round(float(df.adj_close.iloc[-1]/df.adj_close.iloc[0]), 4)}

def clean(cfg:Config) -> dict:
  verify_raw(cfg)
  years = [int(m[1][:4]) for p in cfg.raw.glob("VX_*.csv") if (m:=LISTED_RE.match(p.name))]
  years += [2000+int(m[2]) for p in cfg.raw.glob("CFE_*.csv") if (m:=ARCHIVE_RE.match(p.name))]
  if not years: raise DataError(f"no futures files in {cfg.raw}")
  last_year = max(years)
  cal = sessions(cfg.data.calendar, f"{cfg.data.futures_start_year}-01-01", f"{last_year+1}-12-31")
  vix, qv = clean_vix(cfg, last_year)
  fut, qf = clean_futures(cfg, cal, vix)
  spy, qs = clean_spy(cfg, cal, vix, min(vix.date.iloc[-1], fut.date.max()))
  cfg.clean.mkdir(parents=True, exist_ok=True)
  fut.to_parquet(cfg.clean/"futures.parquet", index=False)
  vix.to_parquet(cfg.clean/"vix.parquet", index=False)
  if spy is not None: spy.to_parquet(cfg.clean/"spy.parquet", index=False)
  quality = {"config": cfg.digest, "calendar": cfg.data.calendar, "vix": qv, "futures": qf, "spy": qs}
  atomic_write(cfg.clean/"quality.json", json.dumps(quality, indent=1, default=str).encode())
  log(f"clean: {qf['rows']} futures rows over {qf['contracts']} contracts {str(qf['first'])[:10]}..{str(qf['last'])[:10]}, {qv['rows']} VIX rows")
  return quality

def load(cfg:Config, name:str) -> pd.DataFrame:
  if not (p:=cfg.clean/f"{name}.parquet").exists(): raise DataError(f"{p} is missing, run `python -m vixscan build` first")
  return pd.read_parquet(p)
