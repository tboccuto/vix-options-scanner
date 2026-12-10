from __future__ import annotations
import datetime
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING
import numpy as np, pandas as pd
from vixscan import arma
from vixscan.config import Config, check
from vixscan.helpers import DataError
from vixscan.strategies.base import Machine, Strategy, register, run_machine, exits_for_columns
if TYPE_CHECKING: from vixscan.backtest import Market

MAX_HORIZON = 260

@dataclass(frozen=True)
class Params:
  fit_start:datetime.date; fit_end:datetime.date; ar:int; ma:int; threshold:float; positive_closes:int; max_hold_sessions:int # noqa: E702

@dataclass(frozen=True)
class Context: model:arma.Arma; premium:np.ndarray; candidate:np.ndarray # noqa: E702

# futures settle minus the forecast of the VIX close on that contract's settlement day, sessions by contracts. the forecast made on a session
# reads VIX closes up to that session and a model fitted on a window that ends before any tested period
def premium_matrix(market:Market, model:arma.Arma) -> np.ndarray:
  rows = pd.DatetimeIndex(market.vix.date).get_indexer(market.dates)
  if (rows < 0).any(): raise DataError(f"VIX index has no row for sessions {list(market.dates[rows < 0].date)[:10]}")
  basis = arma.state(market.vix.close.to_numpy(), model)[rows]
  if np.isnan(basis).any(): raise DataError("the VIX history before the first tested session is too short for the forecast model")
  h = market.expiry_pos[None, :] - market.date_pos[:, None]
  ok = (h >= 1) & (h <= MAX_HORIZON)
  forecast = model.mu + np.einsum("tck,tk->tc", arma.horizon_weights(model, MAX_HORIZON)[np.clip(h, 1, MAX_HORIZON)-1], basis)
  return np.where(ok, market.S - forecast, np.nan)

# short while the premium on the contract the next entry would hold has been positive, out when the held contract's premium is not
@register
class PremiumSign(Strategy):
  kind, schema, grid_axes, stop_reason = "premium_sign", Params, ("positive_closes", "max_hold_sessions"), "premium"
  labels = {"positive_closes": "positive closes required", "max_hold_sessions": "hold limit, sessions"}
  series = {"premium": "Estimated premium on the contract the next entry would hold, in VIX points"}
  def validate(self, p:Params, cfg:Config) -> None:
    first = min(cfg.period("dev").start, cfg.data.required_from)
    check(p.fit_start < p.fit_end < first, "premium_sign: the fit window must end before any tested data")
    check(0 <= p.ar <= 4 and 0 <= p.ma <= 4 and p.ar + p.ma >= 1 and p.positive_closes >= 1, "premium_sign: bad params")
  def prepare(self, p:Params, market:Market) -> Context:
    window = market.vix[(market.vix.date >= pd.Timestamp(p.fit_start)) & (market.vix.date <= pd.Timestamp(p.fit_end))]
    model = arma.fit(window.close.to_numpy(), p.ar, p.ma)
    premium = premium_matrix(market, model)
    cols = np.r_[market.pick[1:], market.pick_column(market.next_session())]
    if (cols >= premium.shape[1]).any(): raise DataError("no contract far enough from settlement for the next entry")
    return Context(model, premium, premium[np.arange(len(cols)), cols])
  def machine(self, p:Params, market:Market, ctx:Context) -> Machine:
    return run_machine(ctx.candidate > p.threshold, self.exits(p, market, ctx), p.positive_closes)
  def columns(self, p:Params, market:Market, ctx:Context) -> dict[str, np.ndarray]: return {"premium": ctx.candidate}
  def exits(self, p:Params, market:Market, ctx:Context) -> np.ndarray:
    return exits_for_columns(ctx.premium <= p.threshold, market.pick, p.max_hold_sessions)
  def benchmark(self, p:Params) -> tuple[int, int]: return p.positive_closes, p.max_hold_sessions
  def describe(self, p:Params) -> str:
    return (f"Premium is the futures settle minus an ARMA({p.ar},{p.ma}) forecast of VIX at settlement, fitted on {p.fit_start} to {p.fit_end}. "
            f"Signal after {p.positive_closes} closes in a row above {p.threshold:g}.")
  def info(self, ctx:Any) -> dict[str, Any]:
    m = ctx.model
    return {"mu": m.mu, "phi": list(m.phi), "theta": list(m.theta), "sigma2": m.sigma2, "loglike": m.loglike, "fit_observations": m.n}
