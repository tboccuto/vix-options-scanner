from __future__ import annotations
import dataclasses, math
from dataclasses import dataclass
from typing import Any
import numpy as np, pandas as pd
from scipy import stats as sps
from vixscan.backtest import Market, Unlock, fill_trades, in_period
from vixscan.config import Config, Period
from vixscan.helpers import append_jsonl, now_utc
from vixscan.sessions import sessions
from vixscan.strategies import Spec
from vixscan.strategies.base import upward_schedule

PASS, FAIL, INCONCLUSIVE = "pass", "fail", "inconclusive"

@dataclass(frozen=True)
class Data: fut:pd.DataFrame; curve:pd.DataFrame; vix:pd.DataFrame; spy:pd.DataFrame|None # noqa: E702

@dataclass(frozen=True)
class Run:
  spec:Spec; period:Period; trades:pd.DataFrame; days:pd.DataFrame; upward_trades:pd.DataFrame; grid:pd.DataFrame # noqa: E702
  boot:np.ndarray; random:np.ndarray; metrics:dict[str, Any]; checks:dict[str, bool]; decision:str; exploratory:bool; info:dict[str, Any] # noqa: E702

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
          "exits_by_stop": int((trades.exit_reason != "time").sum())}

def bootstrap_means(r:np.ndarray, n_boot:int, rng:np.random.Generator) -> np.ndarray:
  return r[rng.integers(0, len(r), size=(n_boot, len(r)))].mean(axis=1) if len(r) else np.full(n_boot, math.nan)

# net return of a short opened at every session's settle and closed at exits[session]. nan where the exit lies beyond the data
def entry_returns(market:Market, exits:np.ndarray) -> np.ndarray:
  rets, ok = np.full(len(exits), math.nan), exits < len(exits)
  rets[ok] = market.fill_many(np.flatnonzero(ok), exits[ok])["ret"]
  return rets

# entry sets drawn uniformly from every way to place per_year[y] entries in year y on eligible sessions with no trade starting before the one
# ahead of it has exited. w[i][j] counts the completions with j entries of the year still to place at session i or later, in exact integers.
# it is its own suffix sum over the year, so each next entry is one inverse-CDF draw: a simulation costs a draw per trade, not per session
def sample_entries(eligible:np.ndarray, exits:np.ndarray, years:np.ndarray, per_year:dict[int, int], n_sims:int,
                   rng:np.random.Generator) -> np.ndarray:
  n, bounds = len(exits), np.flatnonzero(np.r_[True, years[1:] != years[:-1], True])
  blocks = [(int(lo), int(hi), per_year.get(int(years[lo]), 0)) for lo,hi in zip(bounds[:-1], bounds[1:])]
  if (stray:=set(per_year) - {int(y) for y in years}): raise ValueError(f"no sessions in {sorted(stray)} to place trades in")
  # arrive[m]: ways to finish every later year when the next entry may fall on session m or after
  arrive, tables = [1]*(n+1), []
  for lo, hi, k in reversed(blocks):
    w = [[0]*(k+1) for _ in range(hi-lo+1)]
    w[hi-lo][0] = arrive[hi]
    for i in range(hi-1, lo-1, -1):
      row, m = w[i-lo], int(exits[i])+1
      row[0], row[1:] = arrive[hi], w[i-lo+1][1:]
      if eligible[i]:
        for j in range(1, k+1): row[j] += w[m-lo][j-1] if m <= hi else arrive[m] if j == 1 else 0
    if k: arrive[hi:] = [0]*(n+1-hi)
    arrive[lo:hi] = [row[k] for row in w[:-1]]
    tables.append(w)
  if arrive[0] == 0: raise ValueError(f"no way to place {dict(sorted(per_year.items()))} non-overlapping trades in the sessions available")
  picks, pos, col = np.empty((n_sims, sum(k for _,_,k in blocks)), dtype=np.int64), np.zeros(n_sims, dtype=np.int64), 0
  for (lo, hi, k), w in zip(blocks, reversed(tables)):
    pos = np.maximum(pos, lo)
    for j in range(k, 0, -1):
      falling = -np.array([row[j]/w[0][j] for row in w[:-1]])
      t = np.searchsorted(falling, falling[pos-lo]*(1 - rng.random(n_sims)), side="right") - 1 + lo
      picks[:, col], pos, col = t, exits[t]+1, col+1
  return picks

def random_entry_means(rets:np.ndarray, exits:np.ndarray, market:Market, period:Period, per_year:dict[int, int], n_sims:int,
                       rng:np.random.Generator) -> np.ndarray:
  eligible = ~np.isnan(rets) & (market.dates >= pd.Timestamp(period.start)) & (market.dates <= pd.Timestamp(period.end))
  return rets[sample_entries(eligible, exits, market.dates.year.to_numpy(), per_year, n_sims, rng)].mean(axis=1)

def spy_regression(trades:pd.DataFrame) -> dict[str, float]:
  d = trades[["ret", "spy_ret"]].dropna()
  if len(d) < 3 or d.spy_ret.std() == 0: return {"n": len(d), "alpha": math.nan, "beta": math.nan}
  fit = sps.linregress(d.spy_ret.to_numpy(dtype=float), d.ret.to_numpy(dtype=float))
  return {"n": len(d), "alpha": float(fit.intercept), "beta": float(fit.slope),
          "alpha_t": float(fit.intercept/fit.intercept_stderr) if fit.intercept_stderr else math.nan,
          "beta_t": float(fit.slope/fit.stderr) if fit.stderr else math.nan, "r2": float(fit.rvalue**2)}

def decide(checks:dict[str, bool], m:dict[str, Any], exploratory:bool) -> str:
  if all(checks.values()) and not exploratory: return PASS
  if m["n"] == 0: return INCONCLUSIVE
  if m["mean"] <= 0 or m["mean"] < m["random_mean"] or m["ret_per_day"] < m["upward_ret_per_day"]: return FAIL
  return INCONCLUSIVE

def period_start_session(cfg:Config, curve:pd.DataFrame):
  cal = sessions(cfg.data.calendar, f"{cfg.data.futures_start_year}-01-01", f"{curve.date.max().year+1}-12-31")
  return cal[cal.searchsorted(pd.Timestamp(cfg.period("dev").start))].date()

# one market per period serves every strategy evaluated on it
def open_market(cfg:Config, data:Data, period_name:str, unlock:Unlock|None=None) -> Market:
  end = min(pd.Timestamp(cfg.period(period_name).end), data.curve.date.max())
  return Market(cfg, data.fut, data.curve, data.vix, end, data.spy, unlock, purpose=f"evaluate {period_name}")

def evaluate(cfg:Config, spec:Spec, market:Market, period_name:str) -> Run:
  period, e, strategy, p = cfg.period(period_name), cfg.evaluate, spec.strategy, spec.params
  rng, ctx = np.random.default_rng(e.seed), strategy.prepare(p, market)
  days, schedule = strategy.run(p, market, ctx)
  trades = in_period(fill_trades(market, schedule), period.start, period.end)
  upward = in_period(fill_trades(market, upward_schedule(market, *strategy.benchmark(p))), period.start, period.end)
  m, r = trade_stats(trades), trades.ret.to_numpy(dtype=float)
  boot = bootstrap_means(r, e.n_bootstrap, rng)
  random = np.full(e.n_random, math.nan)
  if len(trades):
    exits, per_year = strategy.exits(p, market, ctx), trades.entry_date.dt.year.value_counts().to_dict()
    random = random_entry_means(entry_returns(market, exits), exits, market, period, per_year, e.n_random, rng)
  stress = (trades.gross - cfg.costs.stress_round_trip)/(cfg.trade.multiplier*trades.entry)

  # NOTE: the grid stays in arrays. a frame per setting costs more than the setting's whole backtest
  rows, n = [], len(market.dates)
  lo, hi = market.dates.searchsorted(pd.Timestamp(period.start)), market.dates.searchsorted(pd.Timestamp(period.end), side="right")
  for point in spec.grid_points():
    t = strategy.machine(dataclasses.replace(p, **point), market, ctx).trades
    t = t[(t[:, 2] < n) & (t[:, 1] >= lo) & (t[:, 1] < hi)]
    fills = market.fill_many(t[:, 1], t[:, 2])
    rows.append({**point, "n": len(t), "mean": float(fills["ret"].mean()) if len(t) else math.nan, "net_total": float(fills["net"].sum())})
  grid, up = pd.DataFrame(rows), trade_stats(upward)

  m.update(boot_pct=float(np.percentile(boot, e.bootstrap_pct)) if len(r) else math.nan, random_mean=float(np.mean(random)),
           random_beaten=float(np.mean(random < m["mean"])), upward_n=len(upward), upward_mean=up["mean"], upward_ret_per_day=up["ret_per_day"],
           spy=spy_regression(trades), mean_ex_best=float(np.sort(r)[:-1].mean()) if len(r) > 1 else math.nan,
           mean_stress=float(stress.mean()) if len(r) else math.nan, grid_positive=int((grid["mean"] > 0).sum()), grid_size=len(grid))
  checks = {f"at least {e.min_trades} trades": m["n"] >= e.min_trades,
            f"{e.bootstrap_pct:g}th percentile of bootstrapped mean above zero": m["boot_pct"] > 0,
            f"mean beats {e.random_beat_pct:g}% of random-entry simulations": m["random_beaten"] >= e.random_beat_pct/100,
            "return per day held beats the upward-curve benchmark": m["ret_per_day"] > m["upward_ret_per_day"],
            "regression intercept against SPY is positive": m["spy"]["alpha"] > 0,
            "mean stays positive without the best trade": m["mean_ex_best"] > 0,
            f"mean stays positive at ${cfg.costs.stress_round_trip:g} per round trip": m["mean_stress"] > 0,
            f"at least {spec.min_positive_grid} of {len(grid)} grid settings positive": m["grid_positive"] >= spec.min_positive_grid}
  checks = {k:bool(v) for k,v in checks.items()}
  # NOTE: without futures back to the start of the dev period nothing was debugged before the holdout, so the result cannot be a pass
  exploratory = market.curve.date.min().date() > period_start_session(cfg, market.curve)
  decision, info = decide(checks, m, exploratory), strategy.info(ctx)

  log = {"at": now_utc(), "period": period_name, "strategy": spec.name, "strategy_kind": spec.kind, "config": spec.digest, "end": market.end.date(),
         "exploratory": exploratory}
  primary = {**log, "kind": "primary", "params": dataclasses.asdict(p), "decision": decision, "checks": checks, "info": info,
             **{k:v for k,v in m.items() if not isinstance(v, dict)}, "spy_alpha": m["spy"]["alpha"], "spy_beta": m["spy"]["beta"]}
  append_jsonl(cfg.runs/"log.jsonl", *({**log, "kind": "grid", **row} for row in rows), primary)
  return Run(spec, period, trades, days, upward, grid, boot, random, m, checks, decision, exploratory, info)
