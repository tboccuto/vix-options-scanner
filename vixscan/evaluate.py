from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Any
import numpy as np, pandas as pd
from scipy import stats as sps
from vixscan.backtest import Market, Unlock, fill_trades, in_period
from vixscan.config import Config, Period
from vixscan.helpers import append_jsonl, now_utc
from vixscan.spike_signal import run_signal, exits_for_all

PASS, FAIL, INCONCLUSIVE = "pass", "fail", "inconclusive"

def trade_stats(trades:pd.DataFrame) -> dict[str, Any]:
  n, r = len(trades), trades.ret.to_numpy(dtype=float)
  if n == 0: return {"n": 0, "mean": math.nan, "ret_per_day": math.nan}
  sd, down, held = (float(r.std(ddof=1)) if n > 1 else math.nan), r[r < 0], int(trades.sessions_held.sum())
  equity = np.cumsum(trades.net.to_numpy(dtype=float))
  return {"n": n, "mean": float(r.mean()), "median": float(np.median(r)), "std": sd,
          "t_stat": float(r.mean()/(sd/math.sqrt(n))) if n > 1 and sd > 0 else math.nan, "win_rate": float((r > 0).mean()),
          "skew": float(sps.skew(r)) if n > 2 else math.nan, "sortino": float(r.mean()/math.sqrt((down**2).sum()/n)) if len(down) else math.nan,
          "ret_per_day": float(r.sum()/held), "sessions_held": held, "net_total": float(trades.net.sum()), "net_mean": float(trades.net.mean()),
          "best": float(r.max()), "worst": float(r.min()), "worst_loss_in_trade": float(trades.worst_loss.max()),
          "max_drawdown": float((np.maximum.accumulate(np.maximum(equity, 0)) - equity).max()),
          "exits_by_inversion": int((trades.exit_reason == "inversion").sum())}

def bootstrap_means(r:np.ndarray, n_boot:int, rng:np.random.Generator) -> np.ndarray:
  return r[rng.integers(0, len(r), size=(n_boot, len(r)))].mean(axis=1) if len(r) else np.full(n_boot, math.nan)

# return of a short opened at every session's settle with the strategy's own exit, contract choice and costs. nan where the trade cannot complete
def all_entry_returns(market:Market) -> tuple[np.ndarray, np.ndarray]:
  exits, n = exits_for_all(market.inverted, market.cfg.trade.max_hold_sessions), len(market.dates)
  rets = np.array([market.fill(market.dates[e], market.dates[x])["ret"] if x < n else math.nan for e,x in enumerate(exits)])
  return rets, exits

# same number of entries in each calendar year as the strategy, no two trades overlapping, everything else identical
def random_entry_means(market:Market, period:Period, per_year:dict[int, int], n_sims:int, rng:np.random.Generator) -> np.ndarray:
  rets, exits = all_entry_returns(market)
  ok, years = ~np.isnan(rets) & np.array([d.date() in period for d in market.dates]), market.dates.year.to_numpy()
  pools = [(np.flatnonzero(ok & (years == y)), k) for y,k in sorted(per_year.items())]
  if (short:=[(y, k) for (y,k),(pool,_) in zip(sorted(per_year.items()), pools) if len(pool) < k]):
    raise ValueError(f"not enough sessions to place trades in {short}")
  out:list[np.ndarray] = []
  while sum(len(x) for x in out) < n_sims:
    picks = np.sort(np.concatenate([rng.permuted(np.tile(pool, (n_sims, 1)), axis=1)[:, :k] for pool,k in pools], axis=1), axis=1)
    valid = (picks[:, 1:] > exits[picks[:, :-1]]).all(axis=1)
    out.append(rets[picks[valid]].mean(axis=1))
  return np.concatenate(out)[:n_sims]

def spy_regression(trades:pd.DataFrame) -> dict[str, float]:
  d = trades[["ret", "spy_ret"]].dropna()
  if len(d) < 3 or d.spy_ret.std() == 0: return {"n": len(d), "alpha": math.nan, "beta": math.nan}
  fit = sps.linregress(d.spy_ret.to_numpy(dtype=float), d.ret.to_numpy(dtype=float))
  return {"n": len(d), "alpha": float(fit.intercept), "beta": float(fit.slope),
          "alpha_t": float(fit.intercept/fit.intercept_stderr) if fit.intercept_stderr else math.nan,
          "beta_t": float(fit.slope/fit.stderr) if fit.stderr else math.nan, "r2": float(fit.rvalue**2)}

@dataclass(frozen=True)
class Run:
  period:Period; trades:pd.DataFrame; days:pd.DataFrame; upward_trades:pd.DataFrame; grid:pd.DataFrame # noqa: E702
  boot:np.ndarray; random:np.ndarray # noqa: E702
  metrics:dict[str, Any]; checks:dict[str, bool]; decision:str; exploratory:bool # noqa: E702

def strategy_trades(cfg:Config, market:Market, vix:pd.DataFrame, period:Period, require_arm:bool=True) -> tuple[pd.DataFrame, pd.DataFrame]:
  days, schedule = run_signal(cfg, market.curve, vix[vix.date <= market.end], require_arm)
  return in_period(fill_trades(market, schedule), period.start, period.end), days

def decide(checks:dict[str, bool], m:dict[str, Any], exploratory:bool) -> str:
  if all(checks.values()) and not exploratory: return PASS
  if m["n"] == 0: return INCONCLUSIVE
  if m["mean"] <= 0 or m["mean"] < m["random_mean"] or m["ret_per_day"] < m["upward_ret_per_day"]: return FAIL
  return INCONCLUSIVE

def evaluate(cfg:Config, fut:pd.DataFrame, curve:pd.DataFrame, vix:pd.DataFrame, spy:pd.DataFrame|None, period_name:str,
    unlock:Unlock|None=None) -> Run:
  period, e = cfg.period(period_name), cfg.evaluate
  end = min(pd.Timestamp(period.end), curve.date.max())
  market = Market(cfg, fut, curve, end, spy, unlock, purpose=f"evaluate {period_name}")
  rng = np.random.default_rng(e.seed)
  trades, days = strategy_trades(cfg, market, vix, period)
  upward, _ = strategy_trades(cfg, market, vix, period, require_arm=False)
  m, r = trade_stats(trades), trades.ret.to_numpy(dtype=float)
  boot = bootstrap_means(r, e.n_bootstrap, rng)
  per_year = trades.entry_date.dt.year.value_counts().to_dict()
  random = random_entry_means(market, period, per_year, e.n_random, rng) if len(trades) else np.full(e.n_random, math.nan)
  stress = (trades.gross - cfg.costs.stress_round_trip)/(cfg.trade.multiplier*trades.entry)

  rows = []
  for level, closes, hold in cfg.grid_points():
    g = cfg.with_params(vix_level=level, upward_closes=closes, max_hold_sessions=hold)
    gt, _ = strategy_trades(g, Market(g, fut, curve, end, spy, unlock, purpose=f"grid {period_name}"), vix, period)
    rows.append({"vix_level": level, "upward_closes": closes, "max_hold_sessions": hold, "n": len(gt),
                 "mean": float(gt.ret.mean()) if len(gt) else math.nan, "net_total": float(gt.net.sum())})
  grid = pd.DataFrame(rows)

  m.update(boot_pct=float(np.percentile(boot, e.bootstrap_pct)) if len(r) else math.nan, random_mean=float(np.mean(random)),
           random_beaten=float(np.mean(random < m["mean"])), upward_n=len(upward), upward_mean=trade_stats(upward)["mean"],
           upward_ret_per_day=trade_stats(upward)["ret_per_day"], spy=spy_regression(trades),
           mean_ex_best=float(np.sort(r)[:-1].mean()) if len(r) > 1 else math.nan, mean_stress=float(stress.mean()) if len(r) else math.nan,
           grid_positive=int((grid["mean"] > 0).sum()), grid_size=len(grid))
  checks = {f"at least {e.min_trades} trades": m["n"] >= e.min_trades,
            f"{e.bootstrap_pct:g}th percentile of bootstrapped mean above zero": m["boot_pct"] > 0,
            f"mean beats {e.random_beat_pct:g}% of random-entry simulations": m["random_beaten"] >= e.random_beat_pct/100,
            "return per day held beats the upward-curve benchmark": m["ret_per_day"] > m["upward_ret_per_day"],
            "regression intercept against SPY is positive": m["spy"]["alpha"] > 0,
            "mean stays positive without the best trade": m["mean_ex_best"] > 0,
            f"mean stays positive at ${cfg.costs.stress_round_trip:g} per round trip": m["mean_stress"] > 0,
            f"at least {e.min_positive_grid} of {len(grid)} grid settings positive": m["grid_positive"] >= e.min_positive_grid}
  checks = {k:bool(v) for k,v in checks.items()}
  # NOTE: without futures back to the start of the dev period nothing was debugged before the holdout, so the result cannot be a pass
  exploratory = curve.date.min().date() > period_start_session(cfg, curve)
  decision = decide(checks, m, exploratory)

  log = {"at": now_utc(), "period": period_name, "config": cfg.digest, "end": end.date(), "exploratory": exploratory}
  for row in rows: append_jsonl(cfg.runs/"log.jsonl", {**log, "kind": "grid", **row})
  append_jsonl(cfg.runs/"log.jsonl", {**log, "kind": "primary", "params": cfg.params(), "decision": decision, "checks": checks,
                                      **{k:v for k,v in m.items() if not isinstance(v, dict)}, "spy_alpha": m["spy"]["alpha"],
                                      "spy_beta": m["spy"]["beta"]})
  return Run(period, trades, days, upward, grid, boot, random, m, checks, decision, exploratory)

def period_start_session(cfg:Config, curve:pd.DataFrame):
  from vixscan.sessions import sessions
  cal = sessions(cfg.data.calendar, f"{cfg.data.futures_start_year}-01-01", f"{curve.date.max().year+1}-12-31")
  return cal[cal.searchsorted(pd.Timestamp(cfg.period("dev").start))].date()
