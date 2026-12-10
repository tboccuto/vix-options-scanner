from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np, pandas as pd
from vixscan import black76
from vixscan.config import Config
from vixscan.curve import build_curve, contract_table
from vixscan.helpers import DataError
from vixscan.strategies import Spec
from vixscan.strategies.base import ARMED, PENDING, OPEN
from vixscan.strategies.post_spike import run_signal

FINDING_COLS = ["kind", "root", "expiry", "legs", "edge", "fees", "net", "needs_margin", "note"]
SPREAD_COLS = ["root", "expiry", "k_long", "k_short", "width", "debit", "cost", "fees", "fees_pct", "max_gain", "reward_risk", "breakeven", "iv_long"]
ARB_NOTE, SMILE_NOTE = "arbitrage at the quoted bid and ask if both still stand", "relative value against a fitted smile, not arbitrage"

# quotes that cannot be trusted are kept and marked, never silently dropped. filters follow Park (2015) and Cboe's own VIX methodology
def prepare(chain:pd.DataFrame, cfg:Config, asof:pd.Timestamp) -> pd.DataFrame:
  o, q = cfg.options, chain.copy()
  q["dte"] = (q.expiry - asof).dt.days
  q["t"], q["mid"] = q.dte/365.0, 0.5*(q.bid+q.ask)
  q["df"] = np.exp(-o.rate*q.t)
  with np.errstate(divide="ignore", invalid="ignore"): q["rel_spread"] = np.where(q.mid > 0, (q.ask-q.bid)/q.mid, np.inf)
  q["reject"] = np.select([q.dte < o.min_dte, q.bid < o.min_bid, q.ask <= q.bid, q.rel_spread > o.max_spread_frac],
                          ["near expiry", "bid below minimum", "crossed or locked", "spread too wide"], default="")
  q["usable"] = q.reject == ""
  return q

def _sides(g:pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
  u = g[g.usable]
  strikes = np.sort(u.strike.unique())
  out = {f"{r.lower()}_{side}": u[u.right == r].set_index("strike")[side].reindex(strikes).to_numpy() for r in "CP" for side in ("bid", "ask")}
  return strikes, out

# parity-implied forward per expiry: K + (C - P)/df averaged over the three strikes where calls and puts are closest in price.
# lo and hi are the forward you can sell or buy synthetically at each strike, at the quoted bid and ask
def forwards(q:pd.DataFrame, futures:pd.Series|None=None) -> pd.DataFrame:
  rows = []
  for (root, expiry), g in q.groupby(["root", "expiry"]):
    strikes, s = _sides(g)
    df, c_mid, p_mid = g.df.iloc[0], 0.5*(s["c_bid"]+s["c_ask"]), 0.5*(s["p_bid"]+s["p_ask"])
    pair = ~np.isnan(c_mid) & ~np.isnan(p_mid)
    fut = float(futures.get(expiry, math.nan)) if futures is not None and root == "VIX" else math.nan
    if pair.sum() == 0:
      rows.append({"root": root, "expiry": expiry, "dte": g.dte.iloc[0], "pairs": 0, "forward": fut, "lo": math.nan, "hi": math.nan, "future": fut,
                   "source": "future"})
      continue
    near = np.argsort(np.where(pair, np.abs(c_mid-p_mid), np.inf))[:min(3, int(pair.sum()))]
    lo, hi = strikes + (s["c_bid"]-s["p_ask"])/df, strikes + (s["c_ask"]-s["p_bid"])/df
    rows.append({"root": root, "expiry": expiry, "dte": g.dte.iloc[0], "pairs": int(pair.sum()),
                 "forward": float(np.mean(strikes[near] + (c_mid-p_mid)[near]/df)), "lo": float(np.nanmax(lo)), "hi": float(np.nanmin(hi)),
                 "future": fut, "source": "parity"})
  ret = pd.DataFrame(rows)
  ret["basis"] = ret.forward - ret.future
  return ret[ret.forward.notna()].reset_index(drop=True)

def _finding(cfg:Config, kind:str, root:str, expiry:pd.Timestamp, legs:str, edge:float, n_contracts:int, margin:bool=False,
    note:str=ARB_NOTE) -> dict:
  fees = n_contracts*cfg.options.fee_per_contract
  return {"kind": kind, "root": root, "expiry": expiry, "legs": legs, "edge": edge, "fees": fees, "net": edge*cfg.options.multiplier - fees,
          "needs_margin": margin, "note": note}

# every check buys at the ask and sells at the bid. calendars are never compared: each expiry has its own future, so no bound links them
def arbitrage(q:pd.DataFrame, cfg:Config) -> list[dict]:
  out:list[dict] = []
  for (root, expiry), g in q.groupby(["root", "expiry"]):
    k, s = _sides(g)
    if len(k) < 2: continue
    df, width, upper = g.df.iloc[0], k[None, :] - k[:, None], np.triu(np.ones((len(k), len(k)), dtype=bool), 1)
    def emit(kind:str, edge:np.ndarray, legs, n:int, margin:bool=False):
      for i,j in zip(*np.nonzero(np.where(np.isnan(edge), False, edge > 1e-9))):
        out.append(_finding(cfg, kind, root, expiry, legs(i, j), float(edge[i, j]), n, margin))
    for r, bid, ask in (("C", s["c_bid"], s["c_ask"]), ("P", s["p_bid"], s["p_ask"])):
      # a call must not get dearer as the strike rises, a put must not get cheaper
      cheap, dear = (ask[:, None], bid[None, :]) if r == "C" else (ask[None, :], bid[:, None])
      emit("vertical", np.where(upper, dear - cheap, np.nan),
           (lambda i, j: f"buy {k[i]:g}C, sell {k[j]:g}C") if r == "C" else (lambda i, j: f"buy {k[j]:g}P, sell {k[i]:g}P"), 2)
      # a vertical cannot be worth more than its discounted width
      credit = (bid[:, None] - ask[None, :]) if r == "C" else (bid[None, :] - ask[:, None])
      emit("vertical-width", np.where(upper, credit - df*width, np.nan),
           (lambda i, j: f"sell {k[i]:g}C, buy {k[j]:g}C") if r == "C" else (lambda i, j: f"sell {k[j]:g}P, buy {k[i]:g}P"), 2, margin=True)
      # convexity on equally spaced strikes, the only butterflies a one-lot account can trade
      idx = {float(x): n for n,x in enumerate(k)}
      for i in range(len(k)):
        for j in range(i+2, len(k)):
          if (m:=idx.get(float((k[i]+k[j])/2))) is not None and (edge:=2*bid[m] - ask[i] - ask[j]) > 1e-9:
            out.append(_finding(cfg, "butterfly", root, expiry, f"buy {k[i]:g}{r}, sell 2x {k[m]:g}{r}, buy {k[j]:g}{r}", float(edge), 4))
    # two strikes that disagree on the forward make a box
    lo, hi = k + (s["c_bid"]-s["p_ask"])/df, k + (s["c_ask"]-s["p_bid"])/df
    emit("box", df*(lo[:, None] - hi[None, :]), lambda i, j: f"sell {k[i]:g}C, buy {k[i]:g}P, buy {k[j]:g}C, sell {k[j]:g}P", 4, margin=True)
  return out

# cubic in log-moneyness, refitted once without the quotes furthest from the first fit so a single bad quote cannot bend the curve to itself
def _fit_smile(x:np.ndarray, iv:np.ndarray, w:np.ndarray) -> np.ndarray:
  deg = 3 if len(x) >= 10 else 2
  coef = np.polyfit(x, iv, deg, w=w)
  res = iv - np.polyval(coef, x)
  keep = np.abs(res) <= 2.5*1.4826*np.median(np.abs(res - np.median(res))) + 1e-12
  return np.polyfit(x[keep], iv[keep], deg, w=w[keep]) if deg+2 <= keep.sum() < len(x) else coef

def smile(q:pd.DataFrame, fwd:pd.DataFrame) -> pd.DataFrame:
  parts = []
  for f in fwd.itertuples(index=False):
    g = q[(q.root == f.root) & (q.expiry == f.expiry) & q.usable].copy()
    g = g[np.where(g.right == "C", g.strike >= f.forward, g.strike < f.forward)]
    if len(g) < 6: continue
    sign = np.where(g.right == "C", 1.0, -1.0)
    for side in ("bid", "mid", "ask"): g[f"iv_{side}"] = black76.implied_vol(g[side], f.forward, g.strike, g.t, g.df, sign)
    g = g.dropna(subset=["iv_bid", "iv_mid", "iv_ask"])
    if len(g) < 6: continue
    x = np.log(g.strike.to_numpy()/f.forward)
    g["x"], g["forward"] = x, f.forward
    g["iv_fit"] = np.polyval(_fit_smile(x, g.iv_mid.to_numpy(), 1.0/np.maximum(g.iv_ask - g.iv_bid, 0.01).to_numpy()), x)
    g["fit_price"] = black76.price(f.forward, g.strike, g.t, g.iv_fit, g.df, np.where(g.right == "C", 1.0, -1.0))
    g["fit_rmse"] = float(np.sqrt(np.median((g.iv_mid - g.iv_fit)**2)))
    parts.append(g)
  return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

# a quote is only called cheap or rich when its whole bid-ask band sits beyond the fit by more than its own width and the fit's own error
def smile_findings(sm:pd.DataFrame, cfg:Config, min_vol_edge:float=0.03) -> list[dict]:
  out:list[dict] = []
  if not len(sm): return out
  need = np.maximum(np.maximum(min_vol_edge, sm.iv_ask - sm.iv_bid), 2*sm.fit_rmse)
  for r in sm[sm.iv_ask < sm.iv_fit - need].itertuples(index=False):
    out.append(_finding(cfg, "smile-cheap", r.root, r.expiry, f"buy {r.strike:g}{r.right} at {r.ask:g}, ask vol {r.iv_ask:.0%} vs fit {r.iv_fit:.0%}",
                        r.fit_price-r.ask, 1, note=SMILE_NOTE))
  for r in sm[sm.iv_bid > sm.iv_fit + need].itertuples(index=False):
    out.append(_finding(cfg, "smile-rich", r.root, r.expiry, f"sell {r.strike:g}{r.right} at {r.bid:g}, bid vol {r.iv_bid:.0%} vs fit {r.iv_fit:.0%}",
                        r.bid-r.fit_price, 1, True, SMILE_NOTE))
  return out

# debit put spreads the account can afford: long put near the forward, short put below it, same expiry, bought at the ask and sold at the bid
def put_spreads(q:pd.DataFrame, fwd:pd.DataFrame, cfg:Config, near:float=2.0) -> pd.DataFrame:
  o, rows = cfg.options, []
  for f in fwd.itertuples(index=False):
    p = q[(q.root == f.root) & (q.expiry == f.expiry) & q.usable & (q.right == "P")].sort_values("strike")
    for lg in p[(p.strike - f.forward).abs() <= near].itertuples(index=False):
      for sh in p[p.strike < lg.strike].itertuples(index=False):
        if not 0 < (debit:=lg.ask - sh.bid) <= o.max_debit/o.multiplier + 1e-9: continue
        width, fees = lg.strike - sh.strike, 4*o.fee_per_contract
        rows.append({"root": f.root, "expiry": f.expiry, "k_long": lg.strike, "k_short": sh.strike, "width": width, "debit": debit,
                     "cost": debit*o.multiplier, "fees": fees, "fees_pct": fees/(debit*o.multiplier), "max_gain": (width-debit)*o.multiplier - fees,
                     "reward_risk": (width-debit)/debit, "breakeven": lg.strike-debit,
                     "iv_long": float(black76.implied_vol(lg.ask, f.forward, lg.strike, lg.t, lg.df, -1.0)), "forward": f.forward})
  return pd.DataFrame(rows, columns=[*SPREAD_COLS, "forward"])

# what each past signal says a spread was worth, restated at today's forward by scaling strikes with the entry price. the answer is the most the
# spread could have cost and still broken even on that signal. two exits: sold when the futures trade exits, priced by Black-76 at a volatility
# you supply, and held to the contract's real final settlement, which needs no model
def spread_history(trades:pd.DataFrame, forward:float, k_long:float, k_short:float, vol:float, cfg:Config) -> pd.DataFrame:
  o, scale = cfg.options, trades.entry.to_numpy(dtype=float)/forward
  t = (trades.expiry - trades.exit_date).dt.days.to_numpy()/365.0
  df, f, final = np.exp(-o.rate*t), trades.exit.to_numpy(dtype=float), trades.final_settle.to_numpy(dtype=float)
  model = (black76.price(f, k_long*scale, t, vol, df, -1.0) - black76.price(f, k_short*scale, t, vol, df, -1.0))/scale
  held = np.clip(k_long*scale - final, 0.0, (k_long-k_short)*scale)/scale
  return pd.DataFrame({"signal_date": trades.signal_date.to_numpy(), "entry": trades.entry.to_numpy(), "exit": f, "final_settle": final,
                       "futures_ret": trades.ret.to_numpy(), "breakeven_model": model - 4*o.fee_per_contract/o.multiplier,
                       "breakeven_expiry": held - 2*o.fee_per_contract/o.multiplier})

JUDGE_COLS = ["past_signals", "share_profitable", "mean_pnl", "share_profitable_expiry", "mean_pnl_expiry"]

def judge_spreads(spreads:pd.DataFrame, trades:pd.DataFrame, cfg:Config) -> pd.DataFrame:
  if not len(spreads) or not len(trades): return spreads.assign(**{c:(len(trades) if c == "past_signals" else np.nan) for c in JUDGE_COLS})
  rows = []
  for s in spreads.itertuples(index=False):
    h = spread_history(trades, s.forward, s.k_long, s.k_short, s.iv_long if s.iv_long == s.iv_long else 1.0, cfg)
    pnl, held = (h.breakeven_model - s.debit)*cfg.options.multiplier, ((h.breakeven_expiry - s.debit)*cfg.options.multiplier).dropna()
    rows.append({"past_signals": len(h), "share_profitable": float((pnl > 0).mean()), "mean_pnl": float(pnl.mean()),
                 "share_profitable_expiry": float((held > 0).mean()) if len(held) else np.nan,
                 "mean_pnl_expiry": float(held.mean()) if len(held) else np.nan})
  return pd.concat([spreads.reset_index(drop=True), pd.DataFrame(rows, columns=JUDGE_COLS)], axis=1)

@dataclass(frozen=True)
class Status:
  asof:pd.Timestamp; state:str; vix:float; f1:str; f1_settle:float; f2_settle:float; inverted:bool; upward:bool; upward_run:int # noqa: E702
  armed_on:pd.Timestamp|None; arm_sessions_left:int|None; signal_date:pd.Timestamp|None; entry_date:pd.Timestamp|None # noqa: E702
  contract:str|None; contract_expiry:pd.Timestamp|None; contract_settle:float|None # noqa: E702

# where a post_spike state machine stands on the latest session. it reads settles and the calendar only, no trade P&L, so it needs no unlock
def status(cfg:Config, spec:Spec, fut:pd.DataFrame, vix:pd.DataFrame) -> Status:
  if spec.kind != "post_spike": raise ValueError(f"the option scan follows a post_spike strategy, {spec.name} is {spec.kind}")
  curve = build_curve(cfg, fut, vix)
  days, schedule = run_signal(spec.params, curve, vix)
  last, c, n = days.iloc[-1], curve.iloc[-1], len(days)
  armed_on = left = signal_date = entry_date = contract = expiry = settle = None
  if last.state == ARMED:
    arm_i = int(np.flatnonzero(days.spike.to_numpy())[-1])
    armed_on, left = days.date.iloc[arm_i], spec.params.arm_expiry_sessions - (n-1-arm_i)
  if last.state in (PENDING, OPEN):
    tr = schedule.iloc[-1]
    signal_date, entry_date = tr.signal_date, (tr.entry_date if tr.entry_date == tr.entry_date else None)
    ok = contract_table(fut)
    ok = ok[(ok.expiry - (entry_date if entry_date is not None else curve.date.iloc[-1])).dt.days >= cfg.trade.min_calendar_days]
    if not len(ok): raise DataError("no listed contract is far enough from settlement for the live signal")
    contract, expiry = ok.contract.iloc[0], ok.expiry.iloc[0]
    px = fut[(fut.contract == contract) & (fut.date == curve.date.iloc[-1])].settle
    settle = float(px.iloc[0]) if len(px) else None
  return Status(curve.date.iloc[-1], last.state, float(c.vix), c.f1, float(c.f1_settle), float(c.f2_settle), bool(c.inverted), bool(c.upward),
                int(last.upward_run), armed_on, left, signal_date, entry_date, contract, expiry, settle)

@dataclass(frozen=True)
class Scan:
  asof:pd.Timestamp; quotes:pd.DataFrame; forwards:pd.DataFrame; findings:pd.DataFrame; smile:pd.DataFrame; spreads:pd.DataFrame # noqa: E702
  futures_date:pd.Timestamp|None; warnings:tuple[str, ...] # noqa: E702

def scan(cfg:Config, chain:pd.DataFrame, asof:pd.Timestamp, fut:pd.DataFrame|None=None, trades:pd.DataFrame|None=None,
    expiry:pd.Timestamp|None=None) -> Scan:
  if (chain.expiry < asof).all(): raise DataError(f"every option in the chain expired before {asof.date()}")
  q = prepare(chain[chain.expiry >= asof], cfg, asof)
  futures, fdate = None, None
  if fut is not None:
    fdate = fut.date[fut.date <= asof].max()
    futures = fut[fut.date == fdate].set_index("expiry").settle
  fwd = forwards(q, futures)
  sm = smile(q, fwd)
  findings = pd.DataFrame(arbitrage(q, cfg) + smile_findings(sm, cfg), columns=FINDING_COLS)
  findings = findings[findings.net > 0].sort_values("net", ascending=False).reset_index(drop=True)
  spreads = put_spreads(q, fwd if expiry is None else fwd[fwd.expiry == expiry], cfg)
  spreads = judge_spreads(spreads, trades if trades is not None else pd.DataFrame(), cfg)
  warnings = ["quotes are delayed: every result is a candidate to re-check against live prices, not an order"]
  if q.bid_size.notna().any() and (q.bid_size.fillna(0) == 0).all():
    warnings.append("no quote carries a size, the chain looks like an after-hours snapshot")
  if fdate is not None and fdate != asof:
    warnings.append(f"futures settles are from {fdate.date()} and the chain from {asof.date()}, so the basis column mixes two days")
  if trades is None or not len(trades): warnings.append("no past trades supplied, spreads are not judged against signal history")
  return Scan(asof, q, fwd, findings, sm, spreads, fdate, tuple(warnings))
