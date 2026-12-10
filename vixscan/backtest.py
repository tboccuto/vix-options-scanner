from __future__ import annotations
import subprocess
from dataclasses import dataclass
from typing import Any
import numpy as np, pandas as pd
from vixscan.config import Config
from vixscan.curve import contract_table, settle_matrix
from vixscan.helpers import DataError, HoldoutLocked, append_jsonl, read_jsonl, now_utc
from vixscan.sessions import sessions
from vixscan.strategies import Spec

FILL_COLS = ["contract", "expiry", "days_to_expiry", "sessions_held", "entry", "exit", "gross", "costs", "net", "ret", "worst_settle", "worst_high",
             "worst_loss", "spy_ret", "final_settle"]
TRADE_COLS = ["signal_date", "entry_date", "exit_date", "exit_reason", "armed_on", *FILL_COLS]
DATE_COLS = ("signal_date", "entry_date", "exit_date", "armed_on", "expiry")

@dataclass(frozen=True)
class Unlock: reason:str; commit:str; strategy:str=""; digest:str="" # noqa: E702

# the commit that last touched the files, or None when any of them is untracked or has pending changes
def frozen_commit(cfg:Config, *paths:str) -> str|None:
  def git(*args:str) -> subprocess.CompletedProcess: return subprocess.run(["git", "-C", str(cfg.root), *args], capture_output=True, text=True)
  if git("ls-files", "--error-unmatch", *paths).returncode != 0 or git("status", "--porcelain", "--", *paths).stdout.strip(): return None
  return git("log", "-1", "--format=%H", "--", *paths).stdout.strip() or None

# the only way to get an Unlock outside tests. config.yaml and the strategy's spec must be committed and unmodified, so the rules were frozen
# before the run, and a spec that already has a logged holdout evaluation is refused unless rerun is set
def unlock_holdout(cfg:Config, spec:Spec, reason:str, rerun:bool=False) -> Unlock:
  if not reason.strip(): raise HoldoutLocked("a holdout run needs --reason")
  files = ("config.yaml", f"strategies/{spec.name}.yaml")
  if (commit:=frozen_commit(cfg, *files)) is None:
    raise HoldoutLocked(f"{' and '.join(files)} must be committed to git with no pending changes before a holdout run")
  done = [r for r in read_jsonl(cfg.runs/"holdout_log.jsonl") if r.get("config") == spec.digest and str(r.get("purpose", "")).startswith("evaluate")]
  if done and not rerun:
    raise HoldoutLocked(f"the holdout was already run for {spec.name} at {done[0]['at']}, it is meant to run once (--rerun overrides and is logged)")
  return Unlock(reason, commit, spec.name, spec.digest)

# every price used for P&L comes through a Market. it holds nothing after `end`, and building one that reaches the holdout needs an Unlock.
# prices sit in session-by-contract arrays with contracts in settlement order, so a batch of trades fills without a loop
class Market:
  def __init__(self, cfg:Config, fut:pd.DataFrame, curve:pd.DataFrame, vix:pd.DataFrame, end:pd.Timestamp, spy:pd.DataFrame|None=None,
               unlock:Unlock|None=None, purpose:str="", fills:bool=True):
    if fills and end.date() >= cfg.holdout.start:
      if unlock is None: raise HoldoutLocked(f"prices through {end.date()} reach the holdout that starts {cfg.holdout.start}, pass --unlock-holdout")
      append_jsonl(cfg.runs/"holdout_log.jsonl", {"at": now_utc(), "end": end.date(), "reason": unlock.reason, "commit": unlock.commit,
                                                  "strategy": unlock.strategy, "config": unlock.digest, "purpose": purpose})
    self.cfg, self.end, self.fills, self.contracts = cfg, end, fills, contract_table(fut)
    fut, self.curve = fut[fut.date <= end], curve[curve.date <= end].reset_index(drop=True)
    self.dates, self.expiry = pd.DatetimeIndex(self.curve.date), pd.DatetimeIndex(self.contracts.expiry)
    self.names = self.contracts.contract.to_numpy()
    self.settle = settle_matrix(fut).reindex(index=self.dates, columns=self.names)
    self.S, self.H = self.settle.to_numpy(), settle_matrix(fut, "high").reindex(index=self.dates, columns=self.names).to_numpy()
    self.spy = spy.set_index("date").adj_close.reindex(self.dates).to_numpy() if spy is not None else None
    self.vix = vix[vix.date <= end].reset_index(drop=True)
    self.inverted, self.upward, self.close = self.curve.inverted.to_numpy(), self.curve.upward.to_numpy(), self.curve.vix.to_numpy()
    self.cal = sessions(cfg.data.calendar, f"{cfg.data.futures_start_year}-01-01", f"{self.expiry.max().year+1}-12-31")
    self.date_pos, self.expiry_pos = self.cal.get_indexer(self.dates), self.cal.get_indexer(self.expiry)
    self.pick, self.expiry_row = self.pick_column(self.dates), self.dates.get_indexer(self.expiry)

  # a market over every session for signal state alone. it fills nothing, so it needs no unlock
  @classmethod
  def for_signals(cls, cfg:Config, fut:pd.DataFrame, curve:pd.DataFrame, vix:pd.DataFrame) -> Market:
    return cls(cfg, fut, curve, vix, curve.date.max(), fills=False)

  # column of the nearest contract with at least min_calendar_days to settlement on each date, len(names) when there is none
  def pick_column(self, dates:Any) -> Any:
    return np.searchsorted(self.expiry.values, np.asarray(dates, dtype="datetime64[ns]") + np.timedelta64(self.cfg.trade.min_calendar_days, "D"))

  def pick_contract(self, entry_date:pd.Timestamp) -> tuple[str, pd.Timestamp]:
    if (c:=int(self.pick_column(entry_date))) >= len(self.names):
      raise DataError(f"no contract with {self.cfg.trade.min_calendar_days} days left on {entry_date.date()}")
    return self.names[c], self.expiry[c]

  def next_session(self) -> pd.Timestamp: return self.cal[self.date_pos[-1]+1]

  # short one contract at the settle on session a[i], cover at the settle on session b[i]
  def fill_many(self, a:np.ndarray, b:np.ndarray, round_trip:float|None=None) -> dict[str, np.ndarray]:
    if not self.fills: raise HoldoutLocked("this market carries signal state only and fills nothing")
    t, costs, c = self.cfg.trade, self.cfg.costs.round_trip if round_trip is None else round_trip, self.pick[a]
    if not len(a): return {k:np.empty(0, dtype=object if k == "contract" else "datetime64[ns]" if k == "expiry" else float) for k in FILL_COLS}
    if (none:=c >= len(self.names)).any(): raise DataError(f"no contract with {t.min_calendar_days} days left on {self.dates[a[none][0]].date()}")
    assert (a < b).all() and (self.dates.values[b] < self.expiry.values[c]).all(), "a trade is empty or reaches its contract's settlement"
    steps = np.minimum(a[:, None] + np.arange((b-a).max()+1), b[:, None])
    path, highs = self.S[steps, c[:, None]], self.H[steps[:, 1:], c[:, None]]
    if (bad:=np.isnan(path)).any():
      i, k = np.argwhere(bad)[0]
      raise DataError(f"{self.names[c[i]]} has no settle on {self.dates[steps[i, k]].date()} during a trade, refusing to fill")
    entry, exit_, peak = path[:, 0], path[:, -1], path[:, 1:].max(axis=1)
    worst_high = np.maximum(np.maximum(np.where(highs > 0, highs, -np.inf).max(axis=1), peak) - entry, 0.0)
    gross, row, days = t.multiplier*(entry - exit_), self.expiry_row[c], (self.expiry.values[c] - self.dates.values[a])/np.timedelta64(1, "D")
    return {"contract": self.names[c], "expiry": self.expiry.values[c], "days_to_expiry": days.astype(int),
            "sessions_held": b-a, "entry": entry, "exit": exit_, "gross": gross, "costs": np.full(len(a), costs), "net": gross-costs,
            "ret": (gross-costs)/(t.multiplier*entry), "worst_settle": np.maximum(peak - entry, 0.0), "worst_high": worst_high,
            "worst_loss": t.multiplier*worst_high, "spy_ret": self.spy[b]/self.spy[a] - 1 if self.spy is not None else np.full(len(a), np.nan),
            "final_settle": np.where(row >= 0, self.S[np.maximum(row, 0), c], np.nan)}

  def fill(self, entry_date:pd.Timestamp, exit_date:pd.Timestamp, round_trip:float|None=None) -> dict:
    a, b = self.dates.get_loc(entry_date), self.dates.get_loc(exit_date)
    return {"entry_date": entry_date, "exit_date": exit_date, **{k:v[0] for k,v in self.fill_many(np.array([a]), np.array([b]), round_trip).items()}}

def fill_trades(market:Market, schedule:pd.DataFrame, round_trip:float|None=None) -> pd.DataFrame:
  done = schedule[schedule.exit_date.notna()]
  assert (done.entry_date > done.signal_date).all(), "a trade fills on its own signal session"
  fills = market.fill_many(market.dates.get_indexer(done.entry_date), market.dates.get_indexer(done.exit_date), round_trip)
  out = pd.DataFrame({**{k:done[k].to_numpy() for k in schedule.columns}, **fills}, columns=TRADE_COLS)
  return out.astype({c:"datetime64[ns]" for c in DATE_COLS})

def in_period(trades:pd.DataFrame, start, end) -> pd.DataFrame:
  return trades[(trades.entry_date >= pd.Timestamp(start)) & (trades.entry_date <= pd.Timestamp(end))].reset_index(drop=True)
