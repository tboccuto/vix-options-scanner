from __future__ import annotations
import numpy as np, pandas as pd
from vixscan.config import Config
from vixscan.helpers import DataError
from vixscan.sessions import sessions

CURVE_COLS = ["date", "vix", "f1", "f2", "f1_expiry", "f2_expiry", "f1_sessions", "f1_settle", "f2_settle", "inverted", "upward"]

def calendar_for(cfg:Config, fut:pd.DataFrame) -> pd.DatetimeIndex:
  return sessions(cfg.data.calendar, f"{cfg.data.futures_start_year}-01-01", f"{fut.expiry.max().year+1}-12-31")

def contract_table(fut:pd.DataFrame) -> pd.DataFrame:
  ret = fut.groupby("contract", as_index=False).expiry.first().sort_values("expiry").reset_index(drop=True)
  if ret.expiry.duplicated().any(): raise DataError("two contracts share a settlement date")
  return ret

def settle_matrix(fut:pd.DataFrame, col:str="settle") -> pd.DataFrame: return fut.pivot(index="date", columns="contract", values=col)

# F1 is the nearest contract with at least f1_min_sessions sessions left, counting the settlement session and not today. F2 is the next one
def build_curve(cfg:Config, fut:pd.DataFrame, vix:pd.DataFrame) -> pd.DataFrame:
  cal, contracts, settle = calendar_for(cfg, fut), contract_table(fut), settle_matrix(fut)
  end = min(vix.date.max(), fut.date.max())
  days = cal[(cal >= pd.Timestamp(cfg.data.required_from)) & (cal <= end)]
  if not len(days): raise DataError(f"no sessions between {cfg.data.required_from} and {end.date()}")
  if len(missing:=days.difference(pd.DatetimeIndex(vix.date))): raise DataError(f"VIX index has no row for sessions {list(missing.date)[:10]}")
  exp_pos = cal.get_indexer(pd.DatetimeIndex(contracts.expiry))
  assert (exp_pos >= 0).all(), "a settlement date is not a calendar session"
  i1 = np.searchsorted(exp_pos, cal.get_indexer(days) + cfg.curve.f1_min_sessions, side="left")
  if i1.max()+1 >= len(contracts): raise DataError(f"no F2 contract listed for {days[i1+1 >= len(contracts)][0].date()}")
  f1, f2 = contracts.contract.to_numpy()[i1], contracts.contract.to_numpy()[i1+1]
  rows, cols = settle.index.get_indexer(days), settle.columns.get_indexer
  if (rows < 0).any(): raise DataError(f"no futures rows at all for sessions {list(days[rows < 0].date)[:10]}")
  s1, s2 = settle.to_numpy()[rows, cols(f1)], settle.to_numpy()[rows, cols(f2)]
  if (bad:=np.isnan(s1) | np.isnan(s2)).any():
    lines = [f"  {d.date()} F1={a} F2={b}" for d,a,b in list(zip(days[bad], f1[bad], f2[bad]))[:12]]
    raise DataError("missing F1 or F2 settle, refusing to fill:\n" + "\n".join(lines))
  close = vix.set_index("date").close.reindex(days).to_numpy()
  return pd.DataFrame({"date": days, "vix": close, "f1": f1, "f2": f2, "f1_expiry": contracts.expiry.to_numpy()[i1],
                       "f2_expiry": contracts.expiry.to_numpy()[i1+1], "f1_sessions": exp_pos[i1] - cal.get_indexer(days), "f1_settle": s1,
                       "f2_settle": s2, "inverted": s1 > s2, "upward": (s2 > s1) & (s1 > close)})[CURVE_COLS]
