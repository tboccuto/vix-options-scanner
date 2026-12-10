from __future__ import annotations
import argparse, dataclasses, json, sys
import pandas as pd
from vixscan import viz
from vixscan.backtest import unlock_holdout
from vixscan.chain import load_chain
from vixscan.clean import clean, load
from vixscan.config import Config, load_config
from vixscan.curve import build_curve
from vixscan.evaluate import evaluate
from vixscan.fetch import fetch
from vixscan.helpers import DataError, HoldoutLocked, colored, log, unwrap
from vixscan.report import write_run, write_scan
from vixscan.scanner import scan, status
from vixscan.spike_signal import run_signal

EVENTS = (("2008-08-01", "2009-02-27", "Curve through the 2008 crisis"), ("2018-01-02", "2018-04-30", "Curve around February 2018"),
          ("2020-02-03", "2020-07-31", "Curve around March 2020"))

# everything here is rebuilt from data/raw alone. signals cover the full history, returns are computed nowhere in this step
def build(cfg:Config) -> None:
  clean(cfg)
  fut, vix = load(cfg, "futures"), load(cfg, "vix")
  curve = build_curve(cfg, fut, vix)
  curve.to_parquet(cfg.clean/"curve.parquet", index=False)
  days, schedule = run_signal(cfg, curve, vix)
  days.to_parquet(cfg.clean/"signals.parquet", index=False)
  for start, end, title in EVENTS: viz.save(viz.curve_event(curve, start, end, title, schedule), cfg.out/"curve"/f"curve_{start[:4]}.png")
  viz.save(viz.term_structure(fut, ["2008-10-10", "2018-02-05", "2020-03-16", str(curve.date.iloc[-1].date())],
                              "VIX futures term structure on four sessions"), cfg.out/"curve"/"term_structure.png")
  viz.save(viz.signal_timeline(days, cfg, cfg.holdout.start), cfg.out/"curve"/"signals.png")
  counts = {p.name: int(((schedule.entry_date >= pd.Timestamp(p.start)) & (schedule.entry_date <= pd.Timestamp(p.end))).sum()) for p in cfg.periods}
  log(f"curve: {len(curve)} sessions {curve.date.iloc[0].date()}..{curve.date.iloc[-1].date()}, signals entered per period: {counts}")

def run(cfg:Config, period:str, unlock:bool, reason:str, rerun:bool) -> str:
  token = unlock_holdout(cfg, reason, rerun) if unlock else None
  fut, vix, curve = load(cfg, "futures"), load(cfg, "vix"), load(cfg, "curve")
  spy = load(cfg, "spy") if (cfg.clean/"spy.parquet").exists() else None
  if spy is None: log("no SPY data, the regression criterion cannot be met")
  res = evaluate(cfg, fut, curve, vix, spy, period, token)
  path = write_run(cfg, res, curve, fut, json.loads((cfg.clean/"quality.json").read_text()))
  for name, ok in res.checks.items(): log(f"  {colored('met    ', 'green') if ok else colored('not met', 'red')} {name}")
  log(f"{period}: {res.metrics['n']} trades, mean net return {res.metrics['mean']*100:+.2f}%, decision rule says {res.decision.upper()}"
      + ("" if period == "holdout" else " (development period, not the decision)"))
  log(f"report: {path}")
  return res.decision

def show_status(cfg:Config) -> None:
  st = status(cfg, load(cfg, "futures"), load(cfg, "vix"))
  for k,v in dataclasses.asdict(st).items():
    if v is not None: log(f"{k:>18}: {v.date() if isinstance(v, pd.Timestamp) else v}")

def run_scan(cfg:Config, chain_path:str, asof:str|None, every:bool) -> None:
  chain, meta = load_chain(chain_path)
  if (when:=pd.Timestamp(asof) if asof else meta["asof"]) is None: raise DataError("the chain file carries no date, pass --asof YYYY-MM-DD")
  fut, vix = load(cfg, "futures"), load(cfg, "vix")
  st = status(cfg, fut, vix)
  have = [p.name for p in cfg.periods if (cfg.out/p.name/"trades.parquet").exists()]
  trades = pd.concat([pd.read_parquet(cfg.out/n/"trades.parquet") for n in have], ignore_index=True) if have else None
  sc = scan(cfg, chain, when, fut, trades, None if every else st.contract_expiry)
  path = write_scan(cfg, sc, st, f"the {len(trades) if trades is not None else 0} past trades of the {' and '.join(have) or 'no'} period")
  for w in sc.warnings: log(colored(f"note: {w}", "yellow"))
  live = f", signal {st.signal_date.date()} on {st.contract} settling {unwrap(st.contract_expiry).date()}" if st.signal_date is not None else ""
  log(f"state {st.state}{live}")
  log(f"{int(sc.quotes.usable.sum())} of {len(sc.quotes)} quotes usable, {len(sc.findings)} bound breaks after fees, "
      f"{len(sc.spreads)} put spreads within ${cfg.options.max_debit:g}")
  log(f"report: {path}")

def main(argv:list[str]|None=None) -> int:
  ap = argparse.ArgumentParser(prog="vixscan", description="Post-spike VIX futures signal backtest and VIX option scanner")
  ap.add_argument("--config", default=None, help="path to config.yaml")
  sub = ap.add_subparsers(dest="cmd", required=True)
  f = sub.add_parser("fetch", help="download raw files into data/raw with hashes")
  f.add_argument("--refresh", action="store_true", help="re-download files that can still change")
  f.add_argument("--no-spy", action="store_true")
  sub.add_parser("build", help="clean raw files, build the curve and signals, no returns")
  r = sub.add_parser("run", help="backtest and evaluate one period")
  r.add_argument("--period", default="dev", choices=["dev", "holdout"])
  r.add_argument("--unlock-holdout", action="store_true", help="allow prices from the holdout, needs --reason and a committed config.yaml")
  r.add_argument("--reason", default="")
  r.add_argument("--rerun", action="store_true", help="allow a holdout run when one is already logged for this config")
  sub.add_parser("all", help="build, then run the development period")
  sub.add_parser("status", help="where the signal state machine stands on the latest session")
  s = sub.add_parser("scan", help="scan a saved option chain for bound breaks and affordable put spreads")
  s.add_argument("--chain", required=True, help="Cboe delayed-quote JSON you saved, or a CSV with expiry,right,strike,bid,ask")
  s.add_argument("--asof", default=None, help="quote date, read from the file when it carries one")
  s.add_argument("--all-expiries", action="store_true", help="list put spreads on every expiry, not only the tested contract's")
  args = ap.parse_args(argv)
  try:
    cfg = load_config(args.config)
    if args.cmd == "fetch": fetch(cfg, refresh=args.refresh, spy=not args.no_spy)
    elif args.cmd == "build": build(cfg)
    elif args.cmd == "run": run(cfg, args.period, args.unlock_holdout, args.reason, args.rerun)
    elif args.cmd == "all":
      build(cfg)
      run(cfg, "dev", False, "", False)
    elif args.cmd == "status": show_status(cfg)
    elif args.cmd == "scan": run_scan(cfg, args.chain, args.asof, args.all_expiries)
  except (DataError, HoldoutLocked, ValueError) as e:
    print(colored(f"{type(e).__name__}: {e}", "red"), file=sys.stderr)
    return 1
  return 0

if __name__ == "__main__": sys.exit(main())
