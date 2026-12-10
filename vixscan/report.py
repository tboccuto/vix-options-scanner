from __future__ import annotations
import base64, html, io, json, math, pathlib
from typing import Any, Mapping
import pandas as pd
from matplotlib.figure import Figure
from vixscan import viz
from vixscan.config import Config
from vixscan.evaluate import Run
from vixscan.helpers import atomic_write, now_utc
from vixscan.scanner import Scan, Status

CSS = """
body{font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:#191919;background:#f9f9f9;margin:0}
main{max-width:1000px;margin:0 auto;padding:32px 20px 64px}
h1{font-size:24px;margin:0 0 4px} h2{font-size:17px;margin:36px 0 8px} p{margin:8px 0} .sub{color:#666}
.card{background:#fff;border:1px solid rgba(11,11,11,.1);border-radius:8px;padding:16px 18px;margin:12px 0;overflow-x:auto}
.verdict{font-size:30px;font-weight:600;margin:2px 0} .tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.tile .v{font-size:22px;font-weight:600} .tile .l{color:#666;font-size:13px}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{padding:5px 8px;text-align:right;border-bottom:1px solid #e7e7e7;white-space:nowrap}
th{color:#666;font-weight:500} th:first-child,td:first-child{text-align:left} td.l,th.l{text-align:left;white-space:normal}
img{max-width:100%;height:auto;display:block} .warn{border-left:3px solid #fbb315} code{font-size:13px}
"""

EVENTS = (("2008-08-01", "2009-02-27", "Curve through the 2008 crisis"), ("2018-01-02", "2018-04-30", "Curve around February 2018"),
          ("2020-02-03", "2020-07-31", "Curve around March 2020"))
TRADE_FMT = {"signal_date": None, "entry_date": None, "exit_date": None, "exit_reason": None, "contract": None, "sessions_held": "d",
             "entry": ".2f", "exit": ".2f", "net": "$", "ret": "%", "worst_loss": "$", "spy_ret": "%"}
TRADE_NAMES = {"worst_loss": "worst loss open", "ret": "net return", "spy_ret": "SPY return"}
BENCH_FMT = {"strategy": None, "trades": "d", "mean": "%", "per_session": "%"}
FINDING_FMT = {"kind": None, "root": None, "expiry": None, "legs": None, "edge": ".3f", "fees": ".2f", "net": ".2f", "needs_margin": None,
               "note": None}
FORWARD_FMT = {"root": None, "expiry": None, "dte": "d", "pairs": "d", "forward": ".3f", "lo": ".3f", "hi": ".3f", "future": ".3f", "basis": "+.3f"}
FORWARD_NAMES = {"dte": "days", "pairs": "strike pairs", "lo": "sell at", "hi": "buy at", "future": "futures settle", "basis": "forward minus future"}
SPREAD_FMT = {"root": None, "expiry": None, "k_long": "g", "k_short": "g", "debit": ".2f", "cost": "$", "fees": ".2f", "max_gain": ".2f",
              "reward_risk": ".2f", "breakeven": ".2f", "iv_long": ".0%", "past_signals": "d", "share_profitable": ".0%", "mean_pnl": ".2f",
              "share_profitable_expiry": ".0%", "mean_pnl_expiry": ".2f"}
SPREAD_NAMES = {"k_long": "long", "k_short": "short", "max_gain": "max gain $", "reward_risk": "reward / risk", "iv_long": "long-leg vol",
                "past_signals": "past signals", "share_profitable": "profitable, sold at futures exit", "mean_pnl": "mean P&L $",
                "share_profitable_expiry": "profitable, held to expiry", "mean_pnl_expiry": "mean P&L $ to expiry"}

def _img(fig:Figure, path:pathlib.Path|None=None) -> str:
  buf = io.BytesIO()
  fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
  if path is not None: atomic_write(path, buf.getvalue())
  alt, data = html.escape(path.stem if path else "chart"), base64.b64encode(buf.getvalue()).decode()
  return f'<div class="card"><img alt="{alt}" src="data:image/png;base64,{data}"></div>'

def _cell(v:Any, fmt:str|None) -> str:
  if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NaT: return ""
  if isinstance(v, pd.Timestamp): return f"{v:%Y-%m-%d}"
  if fmt == "%": return f"{v*100:+.2f}%"
  if fmt == "$": return f"-${-v:,.0f}" if v < 0 else f"${v:,.0f}"
  if fmt is not None: return format(v, fmt)
  return html.escape(str(v))

def _pct(v:float) -> str: return "n/a" if v != v else f"{v*100:+.2f}%"

def _table(df:pd.DataFrame, fmts:Mapping[str, str|None], names:dict[str, str]|None=None, left:tuple[str, ...]=()) -> str:
  if not len(df): return '<div class="card"><p class="sub">Nothing to show.</p></div>'
  def cls(c:str) -> str: return " class=l" if c in left else ""
  head = "".join(f"<th{cls(c)}>{html.escape((names or {}).get(c, c.replace('_', ' ')))}</th>" for c in fmts)
  def row(r:Any) -> str: return "".join(f"<td{cls(c)}>{_cell(getattr(r, c), f)}</td>" for c,f in fmts.items())
  body = "".join(f"<tr>{row(r)}</tr>" for r in df.itertuples(index=False))
  return f'<div class="card"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'

def _tiles(items:list[tuple[str, str]]) -> str:
  tiles = "".join(f'<div class="tile"><div class="v">{html.escape(v)}</div><div class="l">{html.escape(k)}</div></div>' for k,v in items)
  return f'<div class="card tiles">{tiles}</div>'

def _page(title:str, body:str) -> bytes:
  head = f'<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>'
  return f'<!DOCTYPE html><html lang="en"><head>{head}<style>{CSS}</style></head><body><main>{body}</main></body></html>'.encode()

def _verdict(run:Run) -> str:
  is_holdout = run.period.name == "holdout"
  verdict = run.decision.upper() if is_holdout else f"{run.decision.upper()} on the development period"
  notes = []
  if not is_holdout: notes.append("This is the debugging period. The decision rests only on the holdout run, which stays locked until you unlock it.")
  if run.exploratory: notes.append("Futures history does not reach the start of this period, so the result is exploratory and cannot be a pass.")
  card = f'<div class="card{"" if is_holdout else " warn"}"><div class="sub">Decision rule outcome</div>'
  card += f'<div class="verdict">{html.escape(verdict)}</div>'
  return card + "".join(f"<p>{n}</p>" for n in notes) + "</div>"

def _caveats(quality:dict) -> str:
  qf = quality.get("futures", {})
  span = f"{str(qf.get('first', ''))[:10]} to {str(qf.get('last', ''))[:10]}"
  items = [f"{qf.get('rows', 0):,} futures rows across {qf.get('contracts', 0)} monthly contracts, {span}. "
           f"{qf.get('bad_prints_dropped', 0)} listed bad prints and {qf.get('futures_only_session_rows_dropped', 0)} rows on exchange holidays "
           "were dropped. Nothing is forward-filled.",
           "The short future is a measuring tool. One Mini VIX contract moves $100 per point, and trades before August 2020 are simulated at that "
           "scale from full-size prices.",
           "The daily settle has been taken at 4:00 pm ET since late 2020 and the VIX close at 4:15 pm, so the two sides of the curve test are "
           "15 minutes apart.",
           "The rules were written knowing about 2018 and 2020. Few trades means wide error bars either way."]
  return '<div class="card"><ul>' + "".join(f"<li>{i}</li>" for i in items) + "</ul></div>"

# report=False writes the result files alone, for a sweep over many strategies where the charts would be most of the run time
def write_run(cfg:Config, run:Run, curve:pd.DataFrame, quality:dict, report:bool=True) -> pathlib.Path:
  spec, m, p = run.spec, run.metrics, run.period
  out, strategy = cfg.out/spec.name/p.name, spec.strategy
  figs = out/"figs"
  out.mkdir(parents=True, exist_ok=True)
  run.trades.to_parquet(out/"trades.parquet", index=False)
  run.upward_trades.to_parquet(out/"upward_trades.parquet", index=False)
  run.grid.to_parquet(out/"grid.parquet", index=False)
  results = {"strategy": spec.name, "kind": spec.kind, "period": p.name, "start": p.start, "end": p.end, "config": spec.digest,
             "decision": run.decision, "exploratory": run.exploratory, "checks": run.checks, "metrics": m, "info": run.info, "at": now_utc()}
  atomic_write(out/"results.json", json.dumps(results, indent=1, default=str).encode())
  if not report: return out/"results.json"
  days = run.days[(run.days.date >= pd.Timestamp(p.start)) & (run.days.date <= pd.Timestamp(p.end))]
  tiles = [("trades", str(m["n"])), ("mean net return per trade", _pct(m["mean"])),
           ("net P&L, one mini contract", _cell(m.get("net_total", math.nan), "$")),
           ("win rate", "n/a" if m["n"] == 0 else f"{m['win_rate']*100:.0f}%"),
           ("worst loss while a trade was open", _cell(m.get("worst_loss_in_trade", math.nan), "$")), ("worst trade", _pct(m.get("worst", math.nan)))]
  per_day = f"{_pct(m['ret_per_day'])} vs {_pct(m['upward_ret_per_day'])} per session"
  values = [str(m["n"]), _pct(m["boot_pct"]), f"{m['random_beaten']*100:.1f}% beaten", per_day, _pct(m["spy"]["alpha"]), _pct(m["mean_ex_best"]),
            _pct(m["mean_stress"]), f"{m['grid_positive']} of {m['grid_size']}"]
  checks = pd.DataFrame({"criterion": list(run.checks), "met": ["yes" if v else "no" for v in run.checks.values()], "value": values})
  bench = pd.DataFrame([{"strategy": spec.name, "trades": m["n"], "mean": m["mean"], "per_session": m["ret_per_day"]},
                        {"strategy": "plain upward curve", "trades": m["upward_n"], "mean": m["upward_mean"], "per_session": m["upward_ret_per_day"]},
                        {"strategy": "random entry, average", "trades": m["n"], "mean": m["random_mean"], "per_session": math.nan}])
  random_note = f"{len(run.random):,} simulations with the same trades per calendar year, exits, contract choice and costs."
  boot_note = f"{len(run.boot):,} resamples of the {m['n']} trades with replacement."
  random_marks = {"random average": m["random_mean"]}
  boot_marks = {f"{cfg.evaluate.bootstrap_pct:g}th percentile": m["boot_pct"], "zero": 0.0}
  grid_fmt = {**{k:"g" for k in spec.grid}, "n": "d", "mean": "%", "net_total": "$"}
  parts = [f"<h1>{html.escape(spec.title)}: {html.escape(p.name)} period</h1>",
           f'<p class="sub">{html.escape(spec.name)} · {p.start} to {p.end} · spec {spec.digest[:12]} · generated {now_utc()}</p>', _verdict(run),
           _tiles(tiles),
           "<h2>Pass criteria</h2>", _table(checks, {"criterion": None, "met": None, "value": None}, left=("criterion",)),
           "<h2>Trades</h2>", _img(viz.trade_pnl(run.trades), figs/"trade_pnl.png"),
           _img(viz.equity(run.trades, spec.name, run.upward_trades), figs/"equity.png"),
           _table(run.trades, TRADE_FMT, TRADE_NAMES),
           "<h2>Benchmarks</h2>",
           _img(viz.mean_distribution(run.random, m["mean"], random_marks, "Mean return of randomly timed entries", random_note),
                figs/"random_entry.png"),
           _img(viz.mean_distribution(run.boot, None, boot_marks, "Bootstrapped mean net return per trade", boot_note), figs/"bootstrap.png"),
           _table(bench, BENCH_FMT, {"mean": "mean net return", "per_session": "return per session held"}),
           _img(viz.spy_scatter(run.trades, m["spy"]), figs/"spy.png"),
           "<h2>Sensitivity</h2>", _img(viz.grid_heatmap(run.grid, list(spec.grid), spec.primary(), strategy.labels), figs/"grid.png"),
           _table(run.grid, grid_fmt, {"n": "trades", "mean": "mean net return", **strategy.labels}),
           "<h2>Signals</h2>", _img(viz.signal_timeline(days, strategy.describe(spec.params)), figs/"signals.png")]
  parts += [_img(viz.series_timeline(days, column, title), figs/f"{column}.png") for column, title in strategy.series.items()]
  if run.info:
    parts.append(_table(pd.DataFrame({"fitted": list(run.info), "value": [str(v) for v in run.info.values()]}), {"fitted": None, "value": None}))
  for start, end, title in EVENTS:
    if pd.Timestamp(start) >= pd.Timestamp(p.start) and pd.Timestamp(end) <= pd.Timestamp(p.end):
      parts.append(_img(viz.curve_event(curve, start, end, title, run.trades), figs/f"curve_{start[:4]}.png"))
  parts += ["<h2>Data and caveats</h2>", _caveats(quality)]
  atomic_write(out/"report.html", _page(f"{spec.name} {p.name}", "".join(parts)))
  return out/"report.html"

def _state_tiles(st:Status) -> str:
  tiles = [(f"state on {st.asof:%Y-%m-%d}", st.state), ("VIX close", f"{st.vix:.2f}"), (f"F1 {st.f1}", f"{st.f1_settle:.2f}"),
           ("F2", f"{st.f2_settle:.2f}"), ("curve", "inverted" if st.inverted else "upward" if st.upward else "neither")]
  if st.state in ("pending", "open"):
    tiles += [("signal date", f"{st.signal_date:%Y-%m-%d}"), ("tested contract", f"{st.contract} settles {st.contract_expiry:%Y-%m-%d}")]
  if st.armed_on is not None: tiles += [("armed since", f"{st.armed_on:%Y-%m-%d}"), ("sessions before it lapses", str(st.arm_sessions_left))]
  return _tiles(tiles)

def write_scan(cfg:Config, sc:Scan, st:Status|None, trades_label:str) -> pathlib.Path:
  out = cfg.out/"scan"
  figs = out/"figs"
  out.mkdir(parents=True, exist_ok=True)
  for name, df in (("findings", sc.findings), ("forwards", sc.forwards), ("spreads", sc.spreads)): df.to_csv(out/f"{name}.csv", index=False)
  parts = [f"<h1>VIX option scan, {sc.asof:%d %b %Y}</h1>", f'<p class="sub">config {cfg.digest[:12]} · generated {now_utc()}</p>',
           '<div class="card warn"><ul>' + "".join(f"<li>{html.escape(w)}</li>" for w in sc.warnings) + "</ul></div>"]
  if st is not None: parts += ["<h2>Signal state</h2>", _state_tiles(st)]
  parts += ["<h2>Quotes that break a pricing bound</h2>",
            '<p class="sub">Each row buys at the ask and sells at the bid, with fees. Net is per one-lot structure in dollars.</p>',
            _table(sc.findings, FINDING_FMT, {"edge": "edge, points", "needs_margin": "needs margin"}, left=("legs", "note")),
            "<h2>Forwards</h2>", _img(viz.forward_chart(sc.forwards), figs/"forwards.png"), _table(sc.forwards, FORWARD_FMT, FORWARD_NAMES),
            f"<h2>Put spreads within ${cfg.options.max_debit:g}</h2>",
            f'<p class="sub">Long put within two points of the forward, short put below it. History columns use {html.escape(trades_label)}, with '
            "strikes scaled to each past entry price. Sold at the futures exit is priced by Black-76 at the long leg's implied volatility. Held to "
            "expiry uses each contract's real final settlement.</p>",
            _table(sc.spreads.sort_values(["expiry", "k_long"]), SPREAD_FMT, SPREAD_NAMES)]
  target = st.contract_expiry if st is not None else None
  on_target = sc.forwards[sc.forwards.expiry == target] if target is not None else sc.forwards.head(0)
  shown = on_target if len(on_target) else sc.forwards[sc.forwards.root == "VIX"].head(2)
  parts.append("<h2>Smiles</h2>")
  for f in shown.itertuples(index=False):
    if len(sc.smile) and ((sc.smile.root == f.root) & (sc.smile.expiry == f.expiry)).any():
      parts.append(_img(viz.smile_chart(sc.smile, str(f.root), pd.Timestamp(f.expiry)), figs/f"smile_{f.expiry:%Y%m%d}.png"))
  if len(best:=sc.spreads[sc.spreads.expiry == target] if target is not None else sc.spreads.head(0)):
    b = best.sort_values("reward_risk", ascending=False).iloc[0]
    label = f"{b.root} {b.expiry:%d %b %Y}, debit {b.debit:.2f} at quoted prices"
    parts += ["<h2>Highest reward-to-risk spread on the tested expiry</h2>",
              _img(viz.spread_payoff(b.k_long, b.k_short, b.debit, b.forward, cfg.options.multiplier, b.fees, label), figs/"spread_payoff.png")]
  atomic_write(out/"report.html", _page("VIX option scan", "".join(parts)))
  return out/"report.html"
