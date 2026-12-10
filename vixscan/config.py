from __future__ import annotations
import dataclasses, datetime, json, pathlib, typing, itertools
from dataclasses import dataclass
from typing import Any
import yaml
from vixscan.helpers import sha256

Date = datetime.date

@dataclass(frozen=True)
class DataCfg:
  futures_start_year:int; required_from:Date; rescale_date:Date; rescale_factor:float; calendar:str # noqa: E702
  futures_only_sessions:tuple[Date, ...]; bad_prints:tuple[str, ...] # noqa: E702
@dataclass(frozen=True)
class CurveCfg: f1_min_sessions:int
@dataclass(frozen=True)
class SignalCfg: vix_level:float; median_mult:float; median_window:int; arm_expiry_sessions:int; upward_closes:int # noqa: E702
@dataclass(frozen=True)
class TradeCfg: min_calendar_days:int; max_hold_sessions:int; multiplier:float; tick:float # noqa: E702
@dataclass(frozen=True)
class CostCfg: round_trip:float; stress_round_trip:float # noqa: E702
@dataclass(frozen=True)
class EvalCfg:
  seed:int; n_random:int; n_bootstrap:int; min_trades:int; bootstrap_pct:float; random_beat_pct:float; min_positive_grid:int # noqa: E702
@dataclass(frozen=True)
class GridCfg: vix_level:tuple[float, ...]; upward_closes:tuple[int, ...]; max_hold_sessions:tuple[int, ...] # noqa: E702
@dataclass(frozen=True)
class OptCfg:
  multiplier:float; account:float; risk_fraction:float; fee_per_contract:float # noqa: E702
  max_spread_frac:float; min_bid:float; min_dte:int; rate:float # noqa: E702
  @property
  def max_debit(self) -> float: return self.account*self.risk_fraction

@dataclass(frozen=True)
class Period:
  name:str; start:Date; end:Date # noqa: E702
  def __contains__(self, d:Any) -> bool: return self.start <= _as_date(d) <= self.end

@dataclass(frozen=True)
class Config:
  periods:tuple[Period, ...]; data:DataCfg; curve:CurveCfg; signal:SignalCfg; trade:TradeCfg; costs:CostCfg # noqa: E702
  evaluate:EvalCfg; grid:GridCfg; options:OptCfg; root:pathlib.Path; digest:str # noqa: E702
  @property
  def raw(self) -> pathlib.Path: return self.root/"data"/"raw"
  @property
  def clean(self) -> pathlib.Path: return self.root/"data"
  @property
  def out(self) -> pathlib.Path: return self.root/"out"
  @property
  def runs(self) -> pathlib.Path: return self.root/"runs"
  def period(self, name:str) -> Period:
    if (ret:=next((p for p in self.periods if p.name == name), None)) is None:
      raise KeyError(f"unknown period {name!r}, have {[p.name for p in self.periods]}")
    return ret
  @property
  def holdout(self) -> Period: return self.period("holdout")
  def with_params(self, vix_level:float|None=None, upward_closes:int|None=None, max_hold_sessions:int|None=None,
      round_trip:float|None=None) -> Config:
    changes:dict[str, Any] = {k:v for k,v in (("vix_level", vix_level), ("upward_closes", upward_closes)) if v is not None}
    sig = dataclasses.replace(self.signal, **changes)
    trade = self.trade if max_hold_sessions is None else dataclasses.replace(self.trade, max_hold_sessions=max_hold_sessions)
    costs = self.costs if round_trip is None else dataclasses.replace(self.costs, round_trip=round_trip)
    return dataclasses.replace(self, signal=sig, trade=trade, costs=costs)
  def grid_points(self) -> list[tuple[float, int, int]]:
    return list(itertools.product(self.grid.vix_level, self.grid.upward_closes, self.grid.max_hold_sessions))
  def params(self) -> dict[str, Any]:
    return {"vix_level": self.signal.vix_level, "upward_closes": self.signal.upward_closes, "max_hold_sessions": self.trade.max_hold_sessions,
            "round_trip": self.costs.round_trip}

def _as_date(d:Any) -> Date: return d.date() if hasattr(d, "date") and callable(d.date) else d

def _coerce(tp:Any, v:Any, where:str) -> Any:
  if typing.get_origin(tp) is tuple:
    if not isinstance(v, list): raise ValueError(f"{where}: expected a list, got {v!r}")
    return tuple(_coerce(typing.get_args(tp)[0], x, where) for x in v)
  if isinstance(v, bool): raise ValueError(f"{where}: expected {tp.__name__}, got bool")
  if tp is float and isinstance(v, (int, float)): return float(v)
  if tp is Date and isinstance(v, datetime.datetime): raise ValueError(f"{where}: expected a date, got a datetime")
  if not isinstance(v, tp): raise ValueError(f"{where}: expected {tp.__name__}, got {v!r}")
  return v

def _build(cls:Any, d:Any, where:str) -> Any:
  if not isinstance(d, dict): raise ValueError(f"{where}: expected a mapping")
  hints = typing.get_type_hints(cls)
  if set(d) != set(hints): raise ValueError(f"{where}: missing keys {sorted(set(hints)-set(d))}, unknown keys {sorted(set(d)-set(hints))}")
  return cls(**{k:_coerce(hints[k], d[k], f"{where}.{k}") for k in hints})

SECTIONS = {"data": DataCfg, "curve": CurveCfg, "signal": SignalCfg, "trade": TradeCfg, "costs": CostCfg, "evaluate": EvalCfg, "grid": GridCfg,
            "options": OptCfg}

def _check(cond:bool, msg:str) -> None:
  if not cond: raise ValueError(f"config: {msg}")

def parse_config(doc:Any, root:pathlib.Path) -> Config:
  if not isinstance(doc, dict): raise ValueError("config: expected a mapping at top level")
  if set(doc) != {"periods", *SECTIONS}: raise ValueError(f"config: sections must be exactly {sorted({'periods', *SECTIONS})}, got {sorted(doc)}")
  _check(isinstance(doc["periods"], dict) and set(doc["periods"]) == {"dev", "holdout"}, "periods must be exactly dev and holdout")
  for k,v in doc["periods"].items(): _check(isinstance(v, list) and len(v) == 2, f"periods.{k} must be [start, end]")
  periods = tuple(Period(k, _coerce(Date, v[0], f"periods.{k}"), _coerce(Date, v[1], f"periods.{k}")) for k,v in doc["periods"].items())
  cfg = Config(periods=periods, **{k:_build(cls, doc[k], k) for k,cls in SECTIONS.items()}, root=root,
               digest=sha256(json.dumps(doc, sort_keys=True, default=str).encode()))
  dev, hold = cfg.period("dev"), cfg.holdout
  _check(dev.start <= dev.end < hold.start <= hold.end, "need dev.start <= dev.end < holdout.start <= holdout.end")
  _check(cfg.data.rescale_factor > 0 and cfg.data.futures_start_year <= cfg.data.required_from.year, "bad data section")
  _check(cfg.curve.f1_min_sessions >= 1, "curve.f1_min_sessions must be >= 1")
  s, t, c, e, o = cfg.signal, cfg.trade, cfg.costs, cfg.evaluate, cfg.options
  _check(s.vix_level > 0 and s.median_mult > 0 and s.median_window >= 2 and s.arm_expiry_sessions >= 1 and s.upward_closes >= 1, "bad signal section")
  _check(t.min_calendar_days >= 1 and t.max_hold_sessions >= 1 and t.multiplier > 0 and t.tick > 0, "bad trade section")
  _check(0 <= c.round_trip <= c.stress_round_trip, "need 0 <= costs.round_trip <= costs.stress_round_trip")
  _check(e.n_random >= 1 and e.n_bootstrap >= 1 and e.min_trades >= 1 and 0 < e.bootstrap_pct < 100 and 0 < e.random_beat_pct < 100,
         "bad evaluate section")
  _check(s.vix_level in cfg.grid.vix_level and s.upward_closes in cfg.grid.upward_closes and t.max_hold_sessions in cfg.grid.max_hold_sessions,
         "every grid axis must contain the primary value")
  _check(all(len(ax) > 0 and len(set(ax)) == len(ax) for ax in dataclasses.astuple(cfg.grid)), "grid axes must be non-empty without repeats")
  _check(1 <= e.min_positive_grid <= len(cfg.grid_points()), "evaluate.min_positive_grid must be within the grid size")
  # NOTE: the longest hold must end before the held contract can settle, 7 calendar days per 5 sessions plus slack for holidays
  _check(t.min_calendar_days > max(cfg.grid.max_hold_sessions)*7/5 + 4, "trade.min_calendar_days too small for the longest grid hold")
  _check(o.multiplier > 0 and o.account > 0 and 0 < o.risk_fraction <= 1 and o.fee_per_contract >= 0 and o.max_spread_frac > 0 and o.min_bid >= 0
         and o.min_dte >= 0 and -0.05 < o.rate < 0.5, "bad options section")
  _check(all(len(b.split("@")) == 2 for b in cfg.data.bad_prints), "data.bad_prints entries must look like FILE@YYYY-MM-DD")
  return cfg

def load_config(path:pathlib.Path|str|None=None) -> Config:
  p = pathlib.Path(path) if path is not None else pathlib.Path(__file__).resolve().parent.parent/"config.yaml"
  return parse_config(yaml.safe_load(p.read_text()), p.resolve().parent)
