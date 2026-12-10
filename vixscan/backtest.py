from __future__ import annotations
import subprocess
from dataclasses import dataclass
import numpy as np, pandas as pd
from vixscan.config import Config
from vixscan.curve import contract_table, settle_matrix
from vixscan.helpers import DataError, HoldoutLocked, append_jsonl, read_jsonl, now_utc

TRADE_COLS = ["signal_date", "entry_date", "exit_date", "exit_reason", "armed_on", "contract", "expiry", "days_to_expiry", "sessions_held", "entry",
              "exit", "gross", "costs", "net", "ret", "worst_settle", "worst_high", "worst_loss", "spy_ret", "final_settle"]

@dataclass(frozen=True)
class Unlock: reason:str; commit:str # noqa: E702

def config_commit(cfg:Config) -> str|None:
  def git(*args:str) -> subprocess.CompletedProcess: return subprocess.run(["git", "-C", str(cfg.root), *args], capture_output=True, text=True)
  if git("ls-files", "--error-unmatch", "config.yaml").returncode != 0 or git("status", "--porcelain", "--", "config.yaml").stdout.strip():
    return None
  return git("log", "-1", "--format=%H", "--", "config.yaml").stdout.strip() or None

# the only way to get an Unlock outside tests. config.yaml must be committed and unmodified, so the parameters were frozen before the run, and a
# config that already has a logged holdout evaluation is refused unless rerun is set
def unlock_holdout(cfg:Config, reason:str, rerun:bool=False) -> Unlock:
  if not reason.strip(): raise HoldoutLocked("a holdout run needs --reason")
  if (commit:=config_commit(cfg)) is None: raise HoldoutLocked("config.yaml must be committed to git with no pending changes before a holdout run")
  done = [r for r in read_jsonl(cfg.runs/"holdout_log.jsonl") if r.get("config") == cfg.digest and str(r.get("purpose", "")).startswith("evaluate")]
  if done and not rerun:
    raise HoldoutLocked(f"the holdout was already run with this config at {done[0]['at']}, it is meant to run once (--rerun overrides and is logged)")
  return Unlock(reason, commit)

# every price used for P&L comes through a Market. it holds nothing after `end`, and building one that reaches the holdout needs an Unlock
class Market:
  def __init__(self, cfg:Config, fut:pd.DataFrame, curve:pd.DataFrame, end:pd.Timestamp, spy:pd.DataFrame|None=None, unlock:Unlock|None=None,
               purpose:str=""):
    if end.date() >= cfg.holdout.start:
      if unlock is None: raise HoldoutLocked(f"prices through {end.date()} reach the holdout that starts {cfg.holdout.start}, pass --unlock-holdout")
      append_jsonl(cfg.runs/"holdout_log.jsonl", {"at": now_utc(), "end": end.date(), "reason": unlock.reason, "commit": unlock.commit,
                                                  "config": cfg.digest, "purpose": purpose, "params": cfg.params()})
    self.cfg, self.end, self.contracts = cfg, end, contract_table(fut)
    fut, self.curve = fut[fut.date <= end], curve[curve.date <= end].reset_index(drop=True)
    self.dates = pd.DatetimeIndex(self.curve.date)
    self.settle, self.high = settle_matrix(fut).reindex(self.dates), settle_matrix(fut, "high").reindex(self.dates)
    self.spy = spy.set_index("date").adj_close.reindex(self.dates) if spy is not None else None
    self.inverted = self.curve.inverted.to_numpy()

  # nearest monthly contract with at least min_calendar_days to settlement on the entry date
  def pick_contract(self, entry_date:pd.Timestamp) -> tuple[str, pd.Timestamp]:
    ok = self.contracts[(self.contracts.expiry - entry_date).dt.days >= self.cfg.trade.min_calendar_days]
    if not len(ok): raise DataError(f"no contract with {self.cfg.trade.min_calendar_days} days left on {entry_date.date()}")
    return ok.contract.iloc[0], ok.expiry.iloc[0]

  def fill(self, entry_date:pd.Timestamp, exit_date:pd.Timestamp, round_trip:float|None=None) -> dict:
    t, costs = self.cfg.trade, self.cfg.costs.round_trip if round_trip is None else round_trip
    contract, expiry = self.pick_contract(entry_date)
    a, b = self.dates.get_loc(entry_date), self.dates.get_loc(exit_date)
    assert a < b and exit_date < expiry, f"trade {entry_date.date()}..{exit_date.date()} on {contract} is empty or reaches settlement {expiry.date()}"
    path = self.settle[contract].to_numpy()[a:b+1]
    if np.isnan(path).any():
      raise DataError(f"{contract} has no settle on {self.dates[a:b+1][np.isnan(path)][0].date()} during a trade, refusing to fill")
    highs = self.high[contract].to_numpy()[a+1:b+1]
    seen_high = np.nanmax(np.where(highs > 0, highs, np.nan), initial=path[1:].max())
    worst_settle, worst_high = max(path[1:].max() - path[0], 0.0), max(seen_high - path[0], 0.0)
    gross = t.multiplier*(path[0] - path[-1])
    return {"entry_date": entry_date, "exit_date": exit_date, "contract": contract, "expiry": expiry, "days_to_expiry": (expiry - entry_date).days,
            "sessions_held": b-a, "entry": path[0], "exit": path[-1], "gross": gross, "costs": costs, "net": gross-costs,
            "ret": (gross-costs)/(t.multiplier*path[0]), "worst_settle": worst_settle, "worst_high": worst_high,
            "worst_loss": t.multiplier*worst_high, "spy_ret": float(self.spy.iloc[b]/self.spy.iloc[a] - 1) if self.spy is not None else np.nan,
            "final_settle": float(self.settle[contract].get(expiry, np.nan))}

def fill_trades(market:Market, schedule:pd.DataFrame, round_trip:float|None=None) -> pd.DataFrame:
  done = schedule[schedule.exit_date.notna()]
  assert (done.entry_date > done.signal_date).all(), "a trade fills on its own signal session"
  rows = [{**s._asdict(), **market.fill(s.entry_date, s.exit_date, round_trip)} for s in done.itertuples(index=False)]
  return pd.DataFrame(rows, columns=TRADE_COLS).astype({c:"datetime64[ns]" for c in ("signal_date", "entry_date", "exit_date", "armed_on", "expiry")})

def in_period(trades:pd.DataFrame, start, end) -> pd.DataFrame:
  return trades[(trades.entry_date >= pd.Timestamp(start)) & (trades.entry_date <= pd.Timestamp(end))].reset_index(drop=True)
