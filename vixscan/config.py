from __future__ import annotations
import datetime, json, pathlib, typing
from dataclasses import dataclass
from typing import Any
import yaml
from vixscan.helpers import sha256

Date = datetime.date

@dataclass(frozen=True)
class DataCfg:
  futures_start_year:int; required_from:Date; rescale_date:Date; rescale_factor:float; calendar:str # noqa: E702
  futures_only_sessions:tuple[Date, ...]; bad_prints:tuple[str, ...]; min_vix_history:int; vix_missing_sessions:tuple[Date, ...] # noqa: E702
@dataclass(frozen=True)
class CurveCfg: f1_min_sessions:int
@dataclass(frozen=True)
class TradeCfg: min_calendar_days:int; multiplier:float; tick:float # noqa: E702
@dataclass(frozen=True)
class CostCfg: round_trip:float; stress_round_trip:float # noqa: E702
@dataclass(frozen=True)
class EvalCfg: seed:int; n_random:int; n_bootstrap:int; min_trades:int; bootstrap_pct:float; random_beat_pct:float # noqa: E702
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
  periods:tuple[Period, ...]; data:DataCfg; curve:CurveCfg; trade:TradeCfg; costs:CostCfg; evaluate:EvalCfg; options:OptCfg # noqa: E702
  root:pathlib.Path; digest:str # noqa: E702
  @property
  def raw(self) -> pathlib.Path: return self.root/"data"/"raw"
  @property
  def clean(self) -> pathlib.Path: return self.root/"data"
  @property
  def out(self) -> pathlib.Path: return self.root/"out"
  @property
  def runs(self) -> pathlib.Path: return self.root/"runs"
  @property
  def specs(self) -> pathlib.Path: return self.root/"strategies"
  def period(self, name:str) -> Period:
    if (ret:=next((p for p in self.periods if p.name == name), None)) is None:
      raise KeyError(f"unknown period {name!r}, have {[p.name for p in self.periods]}")
    return ret
  @property
  def holdout(self) -> Period: return self.period("holdout")

def _as_date(d:Any) -> Date: return d.date() if hasattr(d, "date") and callable(d.date) else d

def coerce(tp:Any, v:Any, where:str) -> Any:
  if typing.get_origin(tp) is tuple:
    if not isinstance(v, list): raise ValueError(f"{where}: expected a list, got {v!r}")
    return tuple(coerce(typing.get_args(tp)[0], x, where) for x in v)
  if isinstance(v, bool): raise ValueError(f"{where}: expected {tp.__name__}, got bool")
  if tp is float and isinstance(v, (int, float)): return float(v)
  if tp is Date and isinstance(v, datetime.datetime): raise ValueError(f"{where}: expected a date, got a datetime")
  if not isinstance(v, tp): raise ValueError(f"{where}: expected {tp.__name__}, got {v!r}")
  return v

def build_section(cls:Any, d:Any, where:str) -> Any:
  if not isinstance(d, dict): raise ValueError(f"{where}: expected a mapping")
  hints = typing.get_type_hints(cls)
  if set(d) != set(hints): raise ValueError(f"{where}: missing keys {sorted(set(hints)-set(d))}, unknown keys {sorted(set(d)-set(hints))}")
  return cls(**{k:coerce(hints[k], d[k], f"{where}.{k}") for k in hints})

SECTIONS = {"data": DataCfg, "curve": CurveCfg, "trade": TradeCfg, "costs": CostCfg, "evaluate": EvalCfg, "options": OptCfg}

def check(cond:bool, msg:str) -> None:
  if not cond: raise ValueError(f"config: {msg}")

def parse_config(doc:Any, root:pathlib.Path) -> Config:
  if not isinstance(doc, dict): raise ValueError("config: expected a mapping at top level")
  if set(doc) != {"periods", *SECTIONS}: raise ValueError(f"config: sections must be exactly {sorted({'periods', *SECTIONS})}, got {sorted(doc)}")
  check(isinstance(doc["periods"], dict) and set(doc["periods"]) == {"dev", "holdout"}, "periods must be exactly dev and holdout")
  for k,v in doc["periods"].items(): check(isinstance(v, list) and len(v) == 2, f"periods.{k} must be [start, end]")
  periods = tuple(Period(k, coerce(Date, v[0], f"periods.{k}"), coerce(Date, v[1], f"periods.{k}")) for k,v in doc["periods"].items())
  cfg = Config(periods=periods, **{k:build_section(cls, doc[k], k) for k,cls in SECTIONS.items()}, root=root,
               digest=sha256(json.dumps(doc, sort_keys=True, default=str).encode()))
  dev, hold = cfg.period("dev"), cfg.holdout
  check(dev.start <= dev.end < hold.start <= hold.end, "need dev.start <= dev.end < holdout.start <= holdout.end")
  d = cfg.data
  check(d.rescale_factor > 0 and d.futures_start_year <= d.required_from.year and d.min_vix_history >= 0, "bad data section")
  check(cfg.curve.f1_min_sessions >= 1, "curve.f1_min_sessions must be >= 1")
  t, c, e, o = cfg.trade, cfg.costs, cfg.evaluate, cfg.options
  check(t.min_calendar_days >= 1 and t.multiplier > 0 and t.tick > 0, "bad trade section")
  check(0 <= c.round_trip <= c.stress_round_trip, "need 0 <= costs.round_trip <= costs.stress_round_trip")
  check(e.n_random >= 1 and e.n_bootstrap >= 1 and e.min_trades >= 1 and 0 < e.bootstrap_pct < 100 and 0 < e.random_beat_pct < 100,
        "bad evaluate section")
  check(o.multiplier > 0 and o.account > 0 and 0 < o.risk_fraction <= 1 and o.fee_per_contract >= 0 and o.max_spread_frac > 0 and o.min_bid >= 0
         and o.min_dte >= 0 and -0.05 < o.rate < 0.5, "bad options section")
  check(all(len(b.split("@")) == 2 for b in cfg.data.bad_prints), "data.bad_prints entries must look like FILE@YYYY-MM-DD")
  return cfg

def load_config(path:pathlib.Path|str|None=None) -> Config:
  p = pathlib.Path(path) if path is not None else pathlib.Path(__file__).resolve().parent.parent/"config.yaml"
  return parse_config(yaml.safe_load(p.read_text()), p.resolve().parent)
