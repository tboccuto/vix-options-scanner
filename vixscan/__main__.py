from __future__ import annotations
import argparse, json, sys
import pandas as pd
from vixscan import viz
from vixscan.backtest import Market, unlock_holdout
from vixscan.chain import load_chain
from vixscan.clean import clean, load
from vixscan.config import Config, load_config
from vixscan.curve import build_curve
from vixscan.evaluate import Data, evaluate, open_market
from vixscan.fetch import fetch
from vixscan.helpers import DataError, HoldoutLocked, colored, log, read_jsonl, unwrap
from vixscan.report import write_run, write_scan
from vixscan.scanner import scan, status
from vixscan.strategies import Spec, load_spec, spec_names
from vixscan.strategies.base import OPEN, PENDING

EVENTS = (("2008-08-01", "2009-02-27", "Curve through the 2008 crisis"), ("2018-01-02", "2018-04-30", "Curve around February 2018"),
          ("2020-02-03", "2020-07-31", "Curve around March 2020"))
ALL, DEFAULT = "all", "post_spike"

# everything here is rebuilt from data/raw alone, and no return is computed
def build(cfg:Config) -> None:
  clean(cfg)
  fut, vix = load(cfg, "futures"), load(cfg, "vix")
  curve = build_curve(cfg, fut, vix)
  curve.to_parquet(cfg.clean/"curve.parquet", index=False)
  for start, end, title in EVENTS: viz.save(viz.curve_event(curve, start, end, title), cfg.out/"curve"/f"curve_{start[:4]}.png")
  viz.save(viz.term_structure(fut, ["2008-10-10", "2018-02-05", "2020-03-16", str(curve.date.iloc[-1].date())],
                              "VIX futures term structure on four sessions"), cfg.out/"curve"/"term_structure.png")
  log(f"curve: {len(curve)} sessions {curve.date.iloc[0].date()}..{curve.date.iloc[-1].date()}")

def load_data(cfg:Config) -> Data:
  spy = load(cfg, "spy") if (cfg.clean/"spy.parquet").exists() else None
  if spy is None: log("no SPY data, the regression criterion cannot be met")
  return Data(load(cfg, "futures"), load(cfg, "curve"), load(cfg, "vix"), spy)

def specs_for(cfg:Config, name:str) -> list[Spec]: return [load_spec(cfg, n) for n in (spec_names(cfg) if name == ALL else [name])]

# the development period shares one market across every strategy. a holdout run takes one strategy, its own unlock and its own market
def run(cfg:Config, name:str, period:str, unlock:bool, reason:str, rerun:bool, report:bool=True) -> None:
  specs, data = specs_for(cfg, name), load_data(cfg)
  if period == "holdout" and len(specs) != 1: raise ValueError("a holdout run takes exactly one --strategy")
  market = open_market(cfg, data, period, unlock_holdout(cfg, specs[0], reason, rerun) if unlock and period == "holdout" else None)
  quality = json.loads((cfg.clean/"quality.json").read_text())
  for spec in specs:
    res = evaluate(cfg, spec, market, period)
    path = write_run(cfg, res, data.curve, quality, report)
    for check, ok in res.checks.items(): log(f"  {colored('met    ', 'green') if ok else colored('not met', 'red')} {check}")
    log(f"{spec.name} {period}: {res.metrics['n']} trades, mean net return {res.metrics['mean']*100:+.2f}%, decision rule says "
        f"{res.decision.upper()}" + ("" if period == "holdout" else " (development period, not the decision)"))
    log(f"wrote {path}")

# the latest logged result of each spec as it stands now. a spec edited since its last run shows as not run
def leaderboard(cfg:Config) -> None:
  rows = [r for r in read_jsonl(cfg.runs/"log.jsonl") if r.get("kind") == "primary"]
  holdout_runs = {r.get("config") for r in read_jsonl(cfg.runs/"holdout_log.jsonl")}
  log("| strategy | kind | dev trades | dev mean | per session | upward curve | criteria met | dev rule | holdout |")
  log("|---|---|---|---|---|---|---|---|---|")
  for spec in specs_for(cfg, ALL):
    last = {p: next((r for r in reversed(rows) if r["config"] == spec.digest and r["period"] == p), None) for p in ("dev", "holdout")}
    hold = last["holdout"]["decision"] if last["holdout"] else "run, not logged" if spec.digest in holdout_runs else "locked"
    if (d:=last["dev"]) is None: log(f"| {spec.name} | {spec.kind} | not run | | | | | | {hold} |")
    else: log(f"| {spec.name} | {spec.kind} | {d['n']} | {d['mean']*100:+.2f}% | {d['ret_per_day']*100:+.3f}% | "
              f"{d['upward_ret_per_day']*100:+.3f}% | {sum(d['checks'].values())} of {len(d['checks'])} | {d['decision']} | {hold} |")

# where a strategy's state machine stands on the latest session, from signals alone
def show_status(cfg:Config, spec:Spec) -> None:
  fut, vix = load(cfg, "futures"), load(cfg, "vix")
  market = Market.for_signals(cfg, fut, build_curve(cfg, fut, vix), vix)
  days, schedule = spec.strategy.run(spec.params, market, spec.strategy.prepare(spec.params, market))
  last, c = days.iloc[-1], market.curve.iloc[-1]
  out = {"strategy": spec.name, "asof": last.date.date(), "state": last.state, "vix": c.vix, "f1": f"{c.f1} {c.f1_settle:g}",
         "f2": f"{c.f2} {c.f2_settle:g}", "curve": "inverted" if c.inverted else "upward" if c.upward else "neither"}
  for p in cfg.periods: out[f"signals entered, {p.name}"] = int(schedule.entry_date.between(pd.Timestamp(p.start), pd.Timestamp(p.end)).sum())
  if last.state in (PENDING, OPEN):
    tr = schedule.iloc[-1]
    contract, expiry = market.pick_contract(tr.entry_date if last.state == OPEN else market.next_session())
    out.update(signal_date=tr.signal_date.date(), contract=contract, contract_expiry=expiry.date())
  for k,v in out.items(): log(f"{k:>24}: {v}")

def run_scan(cfg:Config, spec:Spec, chain_path:str, asof:str|None, every:bool) -> None:
  chain, meta = load_chain(chain_path)
  if (when:=pd.Timestamp(asof) if asof else meta["asof"]) is None: raise DataError("the chain file carries no date, pass --asof YYYY-MM-DD")
  fut, vix = load(cfg, "futures"), load(cfg, "vix")
  st = status(cfg, spec, fut, vix)
  have = [p.name for p in cfg.periods if (cfg.out/spec.name/p.name/"trades.parquet").exists()]
  trades = pd.concat([pd.read_parquet(cfg.out/spec.name/n/"trades.parquet") for n in have], ignore_index=True) if have else None
  sc = scan(cfg, chain, when, fut, trades, None if every else st.contract_expiry)
  label = f"the {len(trades) if trades is not None else 0} past {spec.name} trades of the {' and '.join(have) or 'no'} period"
  path = write_scan(cfg, sc, st, label)
  for w in sc.warnings: log(colored(f"note: {w}", "yellow"))
  live = f", signal {st.signal_date.date()} on {st.contract} settling {unwrap(st.contract_expiry).date()}" if st.signal_date is not None else ""
  log(f"state {st.state}{live}")
  log(f"{int(sc.quotes.usable.sum())} of {len(sc.quotes)} quotes usable, {len(sc.findings)} bound breaks after fees, "
      f"{len(sc.spreads)} put spreads within ${cfg.options.max_debit:g}")
  log(f"report: {path}")

def main(argv:list[str]|None=None) -> int:
  ap = argparse.ArgumentParser(prog="vixscan", description="VIX futures strategy backtests and VIX option scanner")
  ap.add_argument("--config", default=None, help="path to config.yaml")
  sub = ap.add_subparsers(dest="cmd", required=True)
  f = sub.add_parser("fetch", help="download raw files into data/raw with hashes")
  f.add_argument("--refresh", action="store_true", help="re-download files that can still change")
  f.add_argument("--no-spy", action="store_true")
  sub.add_parser("build", help="clean raw files and build the curve, no returns")
  r = sub.add_parser("run", help="backtest and evaluate strategies on one period")
  r.add_argument("--strategy", default=ALL, help="a spec name under strategies/, or all")
  r.add_argument("--period", default="dev", choices=["dev", "holdout"])
  r.add_argument("--unlock-holdout", action="store_true", help="allow prices from the holdout, needs --reason and committed config and spec")
  r.add_argument("--reason", default="")
  r.add_argument("--rerun", action="store_true", help="allow a holdout run when one is already logged for this spec")
  r.add_argument("--no-report", action="store_true", help="write results and trades without the HTML report and charts")
  sub.add_parser("all", help="build, then run every strategy on the development period")
  sub.add_parser("strategies", help="every spec with its latest logged result")
  t = sub.add_parser("status", help="where a strategy's state machine stands on the latest session")
  t.add_argument("--strategy", default=DEFAULT)
  s = sub.add_parser("scan", help="scan a saved option chain for bound breaks and affordable put spreads")
  s.add_argument("--chain", required=True, help="Cboe delayed-quote JSON you saved, or a CSV with expiry,right,strike,bid,ask")
  s.add_argument("--asof", default=None, help="quote date, read from the file when it carries one")
  s.add_argument("--all-expiries", action="store_true", help="list put spreads on every expiry, not only the tested contract's")
  s.add_argument("--strategy", default=DEFAULT, help="the post_spike spec whose signal and past trades the scan follows")
  args = ap.parse_args(argv)
  try:
    cfg = load_config(args.config)
    if args.cmd == "fetch": fetch(cfg, refresh=args.refresh, spy=not args.no_spy)
    elif args.cmd == "build": build(cfg)
    elif args.cmd == "run": run(cfg, args.strategy, args.period, args.unlock_holdout, args.reason, args.rerun, not args.no_report)
    elif args.cmd == "all":
      build(cfg)
      run(cfg, ALL, "dev", False, "", False)
    elif args.cmd == "strategies": leaderboard(cfg)
    elif args.cmd == "status": show_status(cfg, load_spec(cfg, args.strategy))
    elif args.cmd == "scan": run_scan(cfg, load_spec(cfg, args.strategy), args.chain, args.asof, args.all_expiries)
  except (DataError, HoldoutLocked, ValueError) as e:
    print(colored(f"{type(e).__name__}: {e}", "red"), file=sys.stderr)
    return 1
  return 0

if __name__ == "__main__": sys.exit(main())
