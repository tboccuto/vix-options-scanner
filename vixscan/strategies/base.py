from __future__ import annotations
import dataclasses, itertools, json, pathlib, typing
from dataclasses import dataclass
from typing import Any, ClassVar, NamedTuple, TYPE_CHECKING
import numpy as np, pandas as pd, yaml
from vixscan.config import Config, build_section, coerce, check
from vixscan.helpers import sha256
if TYPE_CHECKING: from vixscan.backtest import Market

IDLE, ARMED, PENDING, OPEN = "idle", "armed", "pending", "open"
SCHEDULE_COLS = ["signal_date", "entry_date", "exit_date", "exit_reason", "armed_on"]
DAY_COLS = ["date", "vix", "spike", "upward_run", "state", "signal"]
SPEC_KEYS = {"kind", "title", "params", "grid", "min_positive_grid"}

# the exit of an entry at every session: the settle max_hold sessions later, or the session after the first stop close on or after entry,
# whichever is first. this one is for a stop that depends on the session alone
def exits_for_all(stop:np.ndarray, max_hold:int) -> np.ndarray:
  n = len(stop)
  nxt = np.minimum.accumulate(np.where(stop, np.arange(n), n+max_hold)[::-1])[::-1]
  return np.minimum(np.arange(n)+max_hold, nxt+1)

# the same when the stop depends on the contract held: stop is sessions by contracts, cols the contract an entry at each session would hold
def exits_for_columns(stop:np.ndarray, cols:np.ndarray, max_hold:int) -> np.ndarray:
  n, e = len(cols), np.arange(len(cols))
  out, cols = e+max_hold, np.minimum(cols, stop.shape[1]-1)
  for k in range(max_hold-2, -1, -1): out = np.where((e+k < n) & stop[np.minimum(e+k, n-1), cols], e+k+1, out)
  return out

def run_lengths(go:np.ndarray) -> np.ndarray:
  idx = np.arange(len(go))
  return idx - np.maximum.accumulate(np.where(go, -1, idx))

# trades holds one row per signal: the sessions of the signal, the entry, the exit and the arming, as positions. an entry or exit past the
# data is len(go), a signal that needed no arming has -1
class Machine(NamedTuple): states:np.ndarray; runs:np.ndarray; signals:np.ndarray; arm:np.ndarray; trades:np.ndarray # noqa: E702

# the state machine every strategy shares, stepping from event to event instead of session to session. a signal fires on the first session with
# `need` go closes in a row, once armed when arm is given, and never while a trade is pending or open. exits[e] is the exit of an entry at e.
# what it decides on session i depends on nothing after i
def run_machine(go:np.ndarray, exits:np.ndarray, need:int, arm:np.ndarray|None=None, arm_expiry:int=0) -> Machine:
  n, idx, runs = len(go), np.arange(len(go)), run_lengths(go)
  states, signals, rows = np.full(n, IDLE, dtype=object), np.zeros(n, dtype=bool), list[tuple[int, int, int, int]]()
  if arm is None: cand, arm_idx, last_arm = np.flatnonzero(runs >= need), idx[:0], np.full(n, -1)
  else:
    last_arm = np.maximum.accumulate(np.where(arm, idx, -1))
    armed = (last_arm >= 0) & (idx - last_arm <= arm_expiry)
    cand, arm_idx = np.flatnonzero((runs >= need) & ~arm & armed), np.flatnonzero(arm)
  free = 0
  while free < n:
    lo = free
    if arm is not None:
      if (j:=int(np.searchsorted(arm_idx, free))) == len(arm_idx): break
      lo = int(arm_idx[j])+1
    s = int(cand[k]) if (k:=int(np.searchsorted(cand, lo))) < len(cand) else n
    if arm is not None: states[lo-1:s] = np.where(armed[lo-1:s], ARMED, IDLE)
    if s == n: break
    free = min(int(exits[s+1]), n) if s+1 < n else n
    signals[s], states[s], states[s+1:free] = True, PENDING, OPEN
    rows.append((s, s+1, free, int(last_arm[s])))
  return Machine(states, runs, signals, signals[:0] if arm is None else arm, np.array(rows, dtype=np.int64).reshape(-1, 4))

def schedule_frame(dates:pd.DatetimeIndex, trades:np.ndarray, max_hold:int, stop_reason:str) -> pd.DataFrame:
  stamp, (s, e, x, a) = np.append(dates.values, np.datetime64("NaT", "ns")), trades.T
  reason = np.where(x >= len(dates), "open", np.where(x < e+max_hold, stop_reason, "time")).astype(object)
  return pd.DataFrame({"signal_date": stamp[s], "entry_date": stamp[e], "exit_date": stamp[x], "exit_reason": reason, "armed_on": stamp[a]})

def days_frame(dates:pd.DatetimeIndex, close:np.ndarray, m:Machine, **extra:np.ndarray) -> pd.DataFrame:
  spike = m.arm if len(m.arm) else np.zeros(len(dates), dtype=bool)
  return pd.DataFrame({"date": dates, "vix": close, "spike": spike, "upward_run": m.runs, "state": m.states, "signal": m.signals, **extra})

# short whenever the curve has closed upward `closes` sessions in a row and no trade is open, out on the hold limit or an inversion
def upward_schedule(market:Market, closes:int, max_hold:int) -> pd.DataFrame:
  trades = run_machine(market.upward, exits_for_all(market.inverted, max_hold), closes).trades
  return schedule_frame(market.dates, trades, max_hold, "inversion")

class Strategy:
  kind:ClassVar[str] = ""
  schema:ClassVar[type] = type(None)
  grid_axes:ClassVar[tuple[str, ...]] = ()
  labels:ClassVar[dict[str, str]] = {}
  series:ClassVar[dict[str, str]] = {}
  stop_reason:ClassVar[str] = "stop"
  def validate(self, p:Any, cfg:Config) -> None: pass
  # everything the grid can share. it may read no parameter named in grid_axes
  def prepare(self, p:Any, market:Market) -> Any: return None
  def machine(self, p:Any, market:Market, ctx:Any) -> Machine: raise NotImplementedError
  # the exit of an entry at every session, used to give random entries the strategy's own exits
  def exits(self, p:Any, market:Market, ctx:Any) -> np.ndarray: raise NotImplementedError
  # confirmation closes and hold limit of the upward-curve benchmark this strategy is held against
  def benchmark(self, p:Any) -> tuple[int, int]: raise NotImplementedError
  # the strategy's own per-session series, one for each name in `series`, which gives the chart title
  def columns(self, p:Any, market:Market, ctx:Any) -> dict[str, np.ndarray]: return {}
  def describe(self, p:Any) -> str: return ""
  def info(self, ctx:Any) -> dict[str, Any]: return {}
  def run(self, p:Any, market:Market, ctx:Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = self.machine(p, market, ctx)
    return (days_frame(market.dates, market.close, m, **self.columns(p, market, ctx)),
            schedule_frame(market.dates, m.trades, p.max_hold_sessions, self.stop_reason))

REGISTRY:dict[str, Strategy] = {}

def register(cls:type[Strategy]) -> type[Strategy]:
  assert cls.kind and cls.kind not in REGISTRY, f"strategy kind {cls.kind!r} is empty or already registered"
  assert "max_hold_sessions" in typing.get_type_hints(cls.schema), f"{cls.kind}: params need max_hold_sessions"
  REGISTRY[cls.kind] = cls()
  return cls

@dataclass(frozen=True)
class Spec:
  name:str; kind:str; title:str; params:Any; grid:dict[str, tuple]; min_positive_grid:int; digest:str; path:pathlib.Path|None # noqa: E702
  @property
  def strategy(self) -> Strategy: return REGISTRY[self.kind]
  def grid_points(self) -> list[dict[str, Any]]: return [dict(zip(self.grid, combo)) for combo in itertools.product(*self.grid.values())]
  def primary(self) -> dict[str, Any]: return {k:getattr(self.params, k) for k in self.grid}
  def with_params(self, **changes:Any) -> Spec: return dataclasses.replace(self, params=dataclasses.replace(self.params, **changes))

def parse_spec(name:str, doc:Any, cfg:Config, path:pathlib.Path|None=None) -> Spec:
  where = f"strategies/{name}"
  if not isinstance(doc, dict) or set(doc) != SPEC_KEYS: raise ValueError(f"{where}: keys must be exactly {sorted(SPEC_KEYS)}")
  if (strategy:=REGISTRY.get(doc["kind"])) is None: raise ValueError(f"{where}: unknown kind {doc['kind']!r}, have {sorted(REGISTRY)}")
  if not isinstance(doc["title"], str) or not doc["title"].strip(): raise ValueError(f"{where}: title must be a non-empty string")
  params, hints = build_section(strategy.schema, doc["params"], f"{where}.params"), typing.get_type_hints(strategy.schema)
  if not isinstance(doc["grid"], dict) or not set(doc["grid"]) <= set(strategy.grid_axes):
    raise ValueError(f"{where}.grid: axes must be among {list(strategy.grid_axes)}")
  for k,axis in doc["grid"].items(): check(isinstance(axis, list), f"{where}.grid.{k} must be a list")
  grid = {k:tuple(coerce(hints[k], v, f"{where}.grid.{k}") for v in doc["grid"][k]) for k in strategy.grid_axes if k in doc["grid"]}
  spec = Spec(name, doc["kind"], doc["title"].strip(), params, grid, coerce(int, doc["min_positive_grid"], f"{where}.min_positive_grid"),
              sha256(json.dumps({"config": cfg.digest, "spec": doc}, sort_keys=True, default=str).encode()), path)
  for k,axis in grid.items(): check(len(axis) > 0 and len(set(axis)) == len(axis) and getattr(params, k) in axis,
                                    f"{where}.grid.{k} must be non-empty, without repeats, and contain the primary value")
  check(1 <= spec.min_positive_grid <= len(spec.grid_points()), f"{where}.min_positive_grid must be within the grid size")
  # NOTE: the longest hold must end before the held contract can settle, 7 calendar days per 5 sessions plus slack for holidays
  check(params.max_hold_sessions >= 1 and cfg.trade.min_calendar_days > max(grid.get("max_hold_sessions", (params.max_hold_sessions,)))*7/5 + 4,
        f"{where}: trade.min_calendar_days is too small for the longest hold")
  strategy.validate(params, cfg)
  return spec

def load_spec(cfg:Config, name:str) -> Spec:
  if not (path:=cfg.specs/f"{name}.yaml").exists(): raise ValueError(f"no strategy spec {path}, have {spec_names(cfg)}")
  return parse_spec(name, yaml.safe_load(path.read_text()), cfg, path)

def spec_names(cfg:Config) -> list[str]: return sorted(p.stem for p in cfg.specs.glob("*.yaml"))
