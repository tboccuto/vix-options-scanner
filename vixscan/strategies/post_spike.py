from __future__ import annotations
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING
import numpy as np, pandas as pd
from vixscan.config import Config, check
from vixscan.strategies.base import Machine, Strategy, register, run_machine, exits_for_all, days_frame, schedule_frame
if TYPE_CHECKING: from vixscan.backtest import Market

@dataclass(frozen=True)
class Params:
  vix_level:float; median_mult:float; median_window:int; arm_expiry_sessions:int; upward_closes:int; max_hold_sessions:int # noqa: E702

# median of the prior window sessions, today excluded
def prior_median(vix:pd.DataFrame, window:int) -> pd.Series: return vix.set_index("date").close.rolling(window).median().shift(1)

def machine(p:Params, close:np.ndarray, inverted:np.ndarray, upward:np.ndarray, median:np.ndarray) -> Machine:
  spike = (close >= p.vix_level) & (close >= p.median_mult*median) & inverted
  return run_machine(upward, exits_for_all(inverted, p.max_hold_sessions), p.upward_closes, spike, p.arm_expiry_sessions)

# the rule on a bare curve, for callers that hold no market
def run_signal(p:Params, curve:pd.DataFrame, vix:pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
  dates, close = pd.DatetimeIndex(curve.date), curve.vix.to_numpy()
  m = machine(p, close, curve.inverted.to_numpy(), curve.upward.to_numpy(), prior_median(vix, p.median_window).reindex(dates).to_numpy())
  return days_frame(dates, close, m), schedule_frame(dates, m.trades, p.max_hold_sessions, PostSpike.stop_reason)

@register
class PostSpike(Strategy):
  kind, schema, grid_axes, stop_reason = "post_spike", Params, ("vix_level", "upward_closes", "max_hold_sessions"), "inversion"
  labels = {"vix_level": "VIX arming level", "upward_closes": "upward closes required", "max_hold_sessions": "hold limit, sessions"}
  def validate(self, p:Params, cfg:Config) -> None:
    check(p.vix_level > 0 and p.median_mult > 0 and p.arm_expiry_sessions >= 1 and p.upward_closes >= 1, "post_spike: bad params")
    check(2 <= p.median_window <= cfg.data.min_vix_history, "post_spike: median_window must be between 2 and data.min_vix_history")
  def prepare(self, p:Params, market:Market) -> np.ndarray: return prior_median(market.vix, p.median_window).reindex(market.dates).to_numpy()
  def machine(self, p:Params, market:Market, ctx:Any) -> Machine: return machine(p, market.close, market.inverted, market.upward, ctx)
  def exits(self, p:Params, market:Market, ctx:Any) -> np.ndarray: return exits_for_all(market.inverted, p.max_hold_sessions)
  def benchmark(self, p:Params) -> tuple[int, int]: return p.upward_closes, p.max_hold_sessions
  def describe(self, p:Params) -> str:
    return (f"Armed after a close at or above {p.vix_level:g} that is {p.median_mult:g}x the prior-year median with an inverted curve. "
            f"Signal after {p.upward_closes} upward closes in a row.")
