import unittest, tempfile, subprocess, pathlib, shutil
import numpy as np, pandas as pd
from vixscan.backtest import Market, Unlock, fill_trades, unlock_holdout, config_commit, in_period
from vixscan.curve import build_curve
from vixscan.helpers import HoldoutLocked, DataError, read_jsonl
from vixscan.spike_signal import run_signal
from vixscan.__main__ import main
from test.helpers import REPO, make_config, synth, set_price

PERIODS = {"periods__dev": ["2018-01-01", "2018-12-31"], "periods__holdout": ["2019-01-01", "2019-12-31"], "data__required_from": "2018-01-01"}

def cfg_at(root, **kw):
  import datetime
  fix = {k:([datetime.date.fromisoformat(x) for x in v] if isinstance(v, list) else datetime.date.fromisoformat(v)) for k,v in PERIODS.items()}
  return make_config(root, **{**fix, **kw})

class TestPnL(unittest.TestCase):
  def setUp(self):
    self.cfg = cfg_at(tempfile.mkdtemp())
    self.fut, self.vix = synth("2018-01-02", "2018-12-31", 15.0, 1)
  def market(self, end="2018-12-31"): return Market(self.cfg, self.fut, build_curve(self.cfg, self.fut, self.vix), pd.Timestamp(end))

  def test_three_trades_match_hand_calculation_to_the_cent(self):
    # J18 settles 2018-04-18, K18 2018-05-16, N18 2018-07-18
    set_price(self.fut, "J18", "2018-03-01", 20.00)
    set_price(self.fut, "J18", "2018-03-08", 18.50, high=22.40)
    set_price(self.fut, "J18", "2018-03-12", 18.50)
    set_price(self.fut, "K18", "2018-04-02", 25.35)
    set_price(self.fut, "K18", "2018-04-05", 27.10)
    set_price(self.fut, "N18", "2018-06-04", 16.05)
    set_price(self.fut, "N18", "2018-06-11", 16.05)
    m = self.market()
    a = m.fill(pd.Timestamp("2018-03-01"), pd.Timestamp("2018-03-12"))
    self.assertEqual((a["contract"], round(a["gross"], 2), round(a["net"], 2)), ("J18", 150.00, 138.00))
    self.assertAlmostEqual(a["ret"], 138.00/2000.00, places=12)
    self.assertEqual(round(a["worst_loss"], 2), 240.00)
    b = m.fill(pd.Timestamp("2018-04-02"), pd.Timestamp("2018-04-05"))
    self.assertEqual((b["contract"], round(b["gross"], 2), round(b["net"], 2)), ("K18", -175.00, -187.00))
    self.assertAlmostEqual(b["ret"], -187.00/2535.00, places=12)
    self.assertEqual(round(b["worst_loss"], 2), 175.00)
    c = m.fill(pd.Timestamp("2018-06-04"), pd.Timestamp("2018-06-11"))
    self.assertEqual((c["contract"], round(c["gross"], 2), round(c["net"], 2)), ("N18", 0.00, -12.00))
    self.assertAlmostEqual(c["ret"], -12.00/1605.00, places=12)
    self.assertEqual(round(m.fill(pd.Timestamp("2018-03-01"), pd.Timestamp("2018-03-12"), round_trip=24.0)["net"], 2), 126.00)
  def test_worst_loss_is_zero_when_price_only_falls(self):
    set_price(self.fut, "J18", "2018-03-01", 20.00)
    for d, px in (("2018-03-02", 19.5), ("2018-03-05", 19.0)): set_price(self.fut, "J18", d, px)
    f = self.market().fill(pd.Timestamp("2018-03-01"), pd.Timestamp("2018-03-05"))
    self.assertEqual((f["worst_settle"], f["worst_high"], f["sessions_held"]), (0.0, 0.0, 2))
  def test_contract_has_at_least_35_calendar_days(self):
    m = self.market()
    self.assertEqual(m.pick_contract(pd.Timestamp("2018-03-01"))[0], "J18")
    self.assertEqual(m.pick_contract(pd.Timestamp("2018-03-14")), ("J18", pd.Timestamp("2018-04-18")))
    self.assertEqual(m.pick_contract(pd.Timestamp("2018-03-15")), ("K18", pd.Timestamp("2018-05-16")))
  def test_missing_settle_during_trade_fails_loudly(self):
    self.fut = self.fut[~((self.fut.contract == "J18") & (self.fut.date == "2018-03-06"))]
    with self.assertRaises(DataError): self.market().fill(pd.Timestamp("2018-03-01"), pd.Timestamp("2018-03-12"))
  def test_market_holds_nothing_after_its_end(self):
    m = self.market("2018-06-29")
    self.assertEqual(m.dates[-1], pd.Timestamp("2018-06-29"))
    self.assertEqual(m.settle.index[-1], pd.Timestamp("2018-06-29"))
    with self.assertRaises(KeyError): m.fill(pd.Timestamp("2018-06-25"), pd.Timestamp("2018-07-05"))
  def test_fill_trades_keeps_schedule_and_skips_open_trades(self):
    regime = np.ones(251, dtype=int)
    regime[40:45] = -1
    vix = np.full(251, 15.0)
    vix[40:45] = 40.0
    self.fut, self.vix = synth("2018-01-02", "2018-12-31", vix, regime)
    curve = build_curve(self.cfg, self.fut, self.vix)
    _, sched = run_signal(self.cfg, curve, self.vix)
    trades = fill_trades(self.market(), sched)
    self.assertEqual(len(trades), 1)
    self.assertEqual(trades.signal_date[0], curve.date[46])
    self.assertEqual(trades.entry_date[0], curve.date[47])
    self.assertEqual(trades.sessions_held[0], 15)
    self.assertLess(trades.exit_date[0], trades.expiry[0])
    self.assertEqual(len(in_period(trades, "2018-01-01", "2018-02-28")), 0)

class TestHoldoutLock(unittest.TestCase):
  def setUp(self):
    self.root = pathlib.Path(tempfile.mkdtemp())
    self.cfg = cfg_at(self.root)
    self.fut, self.vix = synth("2018-01-02", "2019-12-31", 15.0, 1)
    self.curve = build_curve(self.cfg, self.fut, self.vix)
  def git(self, *args): subprocess.run(["git", "-C", str(self.root), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True,
                                       capture_output=True)

  def test_dev_prices_need_no_unlock(self):
    Market(self.cfg, self.fut, self.curve, pd.Timestamp("2018-12-31"))
    self.assertEqual(read_jsonl(self.cfg.runs/"holdout_log.jsonl"), [])
  def test_holdout_prices_are_refused_without_unlock(self):
    for end in ("2019-01-02", "2019-06-28", "2019-12-31"):
      with self.assertRaises(HoldoutLocked): Market(self.cfg, self.fut, self.curve, pd.Timestamp(end))
    self.assertEqual(read_jsonl(self.cfg.runs/"holdout_log.jsonl"), [])
  def test_each_unlocked_run_is_logged(self):
    for n in (1, 2):
      Market(self.cfg, self.fut, self.curve, pd.Timestamp("2019-12-31"), unlock=Unlock("because", "abc123"), purpose="evaluate holdout")
      log = read_jsonl(self.cfg.runs/"holdout_log.jsonl")
      self.assertEqual(len(log), n)
    self.assertEqual((log[-1]["reason"], log[-1]["commit"], log[-1]["config"], log[-1]["end"]), ("because", "abc123", self.cfg.digest, "2019-12-31"))
  def test_signals_in_the_holdout_need_no_unlock(self):
    days, _ = run_signal(self.cfg, self.curve, self.vix)
    self.assertEqual(days.date.iloc[-1], pd.Timestamp("2019-12-31"))
  def test_unlock_needs_committed_unmodified_config_and_a_reason(self):
    shutil.copy(REPO/"config.yaml", self.root/"config.yaml")
    with self.assertRaises(HoldoutLocked): unlock_holdout(self.cfg, "reason")
    self.git("init", "-q")
    with self.assertRaises(HoldoutLocked): unlock_holdout(self.cfg, "reason")
    self.git("add", "config.yaml")
    self.git("commit", "-q", "-m", "freeze")
    with self.assertRaises(HoldoutLocked): unlock_holdout(self.cfg, "  ")
    token = unlock_holdout(self.cfg, "the one run")
    self.assertEqual(token.commit, config_commit(self.cfg))
    self.assertEqual(len(token.commit), 40)
    with open(self.root/"config.yaml", "a") as f: f.write("\n")
    with self.assertRaises(HoldoutLocked): unlock_holdout(self.cfg, "reason")
  def test_second_holdout_run_is_refused_unless_rerun(self):
    shutil.copy(REPO/"config.yaml", self.root/"config.yaml")
    self.git("init", "-q")
    self.git("add", "config.yaml")
    self.git("commit", "-q", "-m", "freeze")
    Market(self.cfg, self.fut, self.curve, pd.Timestamp("2019-12-31"), unlock=unlock_holdout(self.cfg, "first"), purpose="evaluate holdout")
    with self.assertRaises(HoldoutLocked): unlock_holdout(self.cfg, "second")
    self.assertEqual(unlock_holdout(self.cfg, "second", rerun=True).reason, "second")
  def test_cli_refuses_holdout_without_the_flag(self):
    shutil.copy(REPO/"config.yaml", self.root/"config.yaml")
    real = make_config(self.root)
    fut, vix = synth("2014-06-02", "2015-06-30", 15.0, 1)
    real.clean.mkdir(parents=True)
    for name, df in (("futures", fut), ("vix", vix)): df.to_parquet(real.clean/f"{name}.parquet", index=False)
    import dataclasses
    short = dataclasses.replace(real, data=dataclasses.replace(real.data, required_from=pd.Timestamp("2014-06-01").date()))
    build_curve(short, fut, vix).to_parquet(real.clean/"curve.parquet", index=False)
    (real.clean/"quality.json").write_text("{}")
    self.assertEqual(main(["--config", str(self.root/"config.yaml"), "run", "--period", "holdout"]), 1)
    self.assertEqual(main(["--config", str(self.root/"config.yaml"), "run", "--period", "holdout", "--unlock-holdout", "--reason", "x"]), 1)
    self.assertFalse((real.out/"holdout").exists())
    self.assertEqual(read_jsonl(real.runs/"holdout_log.jsonl"), [])

if __name__ == "__main__":
  unittest.main()
