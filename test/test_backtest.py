import unittest, tempfile, subprocess, pathlib, shutil, dataclasses
import numpy as np, pandas as pd
from vixscan.backtest import Market, Unlock, fill_trades, unlock_holdout, frozen_commit, in_period
from vixscan.curve import build_curve
from vixscan.helpers import HoldoutLocked, DataError, read_jsonl
from vixscan.strategies.post_spike import run_signal
from vixscan.__main__ import main
from test.helpers import REPO, make_config, make_spec, synth, set_price

PERIODS = {"periods__dev": ["2018-01-01", "2018-12-31"], "periods__holdout": ["2019-01-01", "2019-12-31"], "data__required_from": "2018-01-01"}

def cfg_at(root, **kw):
  import datetime
  fix = {k:([datetime.date.fromisoformat(x) for x in v] if isinstance(v, list) else datetime.date.fromisoformat(v)) for k,v in PERIODS.items()}
  return make_config(root, **{**fix, **kw})

class TestPnL(unittest.TestCase):
  def setUp(self):
    self.cfg = cfg_at(tempfile.mkdtemp())
    self.fut, self.vix = synth("2018-01-02", "2018-12-31", 15.0, 1)
  def market(self, end="2018-12-31"): return Market(self.cfg, self.fut, build_curve(self.cfg, self.fut, self.vix), self.vix, pd.Timestamp(end))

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
    at = m.dates.get_indexer(pd.DatetimeIndex(["2018-03-01", "2018-03-12", "2018-04-02", "2018-04-05", "2018-06-04", "2018-06-11"]))
    batch = m.fill_many(at[0::2], at[1::2])
    self.assertEqual(list(batch["contract"]), ["J18", "K18", "N18"])
    self.assertEqual([round(x, 2) for x in batch["net"]], [138.00, -187.00, -12.00])
    self.assertEqual([round(x, 2) for x in batch["worst_loss"][:2]], [240.00, 175.00])
  # the batch path against a plain pandas walk of each trade
  def test_batch_fills_match_a_walk_through_each_trade(self):
    rng = np.random.default_rng(5)
    self.fut["settle"] = (self.fut.settle + rng.normal(0, 0.5, len(self.fut))).round(2)
    self.fut["high"] = np.where(rng.random(len(self.fut)) < 0.1, 0.0, self.fut.settle + rng.random(len(self.fut)).round(2))
    m, by = self.market(), self.fut.set_index(["contract", "date"])
    a = rng.integers(0, len(m.dates)-25, 200)
    b = a + rng.integers(1, 21, 200)
    batch = m.fill_many(a, b)
    for i in range(200):
      contract, expiry = m.pick_contract(m.dates[a[i]])
      path = by.loc[contract].loc[m.dates[a[i]]:m.dates[b[i]]]
      entry, exit_, held = path.settle.iloc[0], path.settle.iloc[-1], path.iloc[1:]
      worst = max(held.settle.max() - entry, held.high[held.high > 0].max() - entry if (held.high > 0).any() else 0.0, 0.0)
      self.assertEqual((batch["contract"][i], batch["expiry"][i], batch["sessions_held"][i]), (contract, expiry, len(path)-1))
      self.assertEqual(batch["days_to_expiry"][i], (expiry - m.dates[a[i]]).days)
      for k, want in (("entry", entry), ("exit", exit_), ("gross", 100*(entry-exit_)), ("net", 100*(entry-exit_)-12), ("worst_high", worst),
                      ("ret", (100*(entry-exit_)-12)/(100*entry)), ("worst_settle", max(held.settle.max()-entry, 0.0)), ("worst_loss", 100*worst),
                      ("final_settle", by.loc[contract].settle.get(expiry, np.nan))):
        np.testing.assert_allclose(batch[k][i], want, rtol=0, atol=1e-9, err_msg=k)
    self.assertEqual(len(m.fill_many(a[:0], b[:0])["net"]), 0)
  def test_a_market_for_signals_fills_nothing(self):
    full = Market.for_signals(self.cfg, self.fut, build_curve(self.cfg, self.fut, self.vix), self.vix)
    with self.assertRaises(HoldoutLocked): full.fill(pd.Timestamp("2018-03-01"), pd.Timestamp("2018-03-12"))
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
    _, sched = run_signal(make_spec(self.cfg).params, curve, self.vix)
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
    self.spec = make_spec(self.cfg)
    self.fut, self.vix = synth("2018-01-02", "2019-12-31", 15.0, 1)
    self.curve = build_curve(self.cfg, self.fut, self.vix)
  def git(self, *args): subprocess.run(["git", "-C", str(self.root), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True,
                                       capture_output=True)
  def freeze(self, *names):
    shutil.copy(REPO/"config.yaml", self.root/"config.yaml")
    shutil.copytree(REPO/"strategies", self.root/"strategies")
    self.git("init", "-q")
    self.git("add", *names)
    self.git("commit", "-q", "-m", "freeze")
  def market(self, end, **kw): return Market(self.cfg, self.fut, self.curve, self.vix, pd.Timestamp(end), **kw)

  def test_dev_prices_need_no_unlock(self):
    self.market("2018-12-31")
    self.assertEqual(read_jsonl(self.cfg.runs/"holdout_log.jsonl"), [])
  def test_holdout_prices_are_refused_without_unlock(self):
    for end in ("2019-01-02", "2019-06-28", "2019-12-31"):
      with self.assertRaises(HoldoutLocked): self.market(end)
    self.assertEqual(read_jsonl(self.cfg.runs/"holdout_log.jsonl"), [])
  def test_each_unlocked_run_is_logged(self):
    for n in (1, 2):
      self.market("2019-12-31", unlock=Unlock("because", "abc123", "post_spike", self.spec.digest), purpose="evaluate holdout")
      log = read_jsonl(self.cfg.runs/"holdout_log.jsonl")
      self.assertEqual(len(log), n)
    self.assertEqual((log[-1]["reason"], log[-1]["commit"], log[-1]["config"], log[-1]["strategy"], log[-1]["end"]),
                     ("because", "abc123", self.spec.digest, "post_spike", "2019-12-31"))
  def test_signals_in_the_holdout_need_no_unlock(self):
    market = Market.for_signals(self.cfg, self.fut, self.curve, self.vix)
    days, _ = self.spec.strategy.run(self.spec.params, market, self.spec.strategy.prepare(self.spec.params, market))
    self.assertEqual(days.date.iloc[-1], pd.Timestamp("2019-12-31"))
    self.assertEqual(read_jsonl(self.cfg.runs/"holdout_log.jsonl"), [])
  def test_unlock_needs_committed_unmodified_config_and_spec_and_a_reason(self):
    with self.assertRaises(HoldoutLocked): unlock_holdout(self.cfg, self.spec, "reason")
    self.freeze("config.yaml")
    with self.assertRaises(HoldoutLocked): unlock_holdout(self.cfg, self.spec, "reason")
    self.git("add", "strategies")
    self.git("commit", "-q", "-m", "freeze the specs")
    with self.assertRaises(HoldoutLocked): unlock_holdout(self.cfg, self.spec, "  ")
    token = unlock_holdout(self.cfg, self.spec, "the one run")
    self.assertEqual(token.commit, frozen_commit(self.cfg, "config.yaml", "strategies/post_spike.yaml"))
    self.assertEqual((len(token.commit), token.strategy, token.digest), (40, "post_spike", self.spec.digest))
    for name in ("strategies/post_spike.yaml", "config.yaml"):
      with open(self.root/name, "a") as f: f.write("\n")
      with self.assertRaises(HoldoutLocked): unlock_holdout(self.cfg, self.spec, "reason")
      self.git("checkout", "--", name)
    with open(self.root/"strategies"/"premium_sign.yaml", "a") as f: f.write("\n")
    unlock_holdout(self.cfg, self.spec, "another strategy's spec is not this one's business")
  def test_second_holdout_run_is_refused_unless_rerun(self):
    self.freeze("config.yaml", "strategies")
    self.market("2019-12-31", unlock=unlock_holdout(self.cfg, self.spec, "first"), purpose="evaluate holdout")
    with self.assertRaises(HoldoutLocked): unlock_holdout(self.cfg, self.spec, "second")
    self.assertEqual(unlock_holdout(self.cfg, self.spec, "second", rerun=True).reason, "second")
    other = self.spec.with_params(upward_closes=3)
    self.assertEqual(unlock_holdout(self.cfg, dataclasses.replace(other, digest="another trial"), "its own one run").digest, "another trial")
  def test_cli_refuses_holdout_without_the_flag(self):
    shutil.copy(REPO/"config.yaml", self.root/"config.yaml")
    shutil.copytree(REPO/"strategies", self.root/"strategies")
    real = make_config(self.root)
    fut, vix = synth("2014-06-02", "2015-06-30", 15.0, 1)
    real.clean.mkdir(parents=True)
    for name, df in (("futures", fut), ("vix", vix)): df.to_parquet(real.clean/f"{name}.parquet", index=False)
    short = dataclasses.replace(real, data=dataclasses.replace(real.data, required_from=pd.Timestamp("2014-06-01").date()))
    build_curve(short, fut, vix).to_parquet(real.clean/"curve.parquet", index=False)
    (real.clean/"quality.json").write_text("{}")
    base = ["--config", str(self.root/"config.yaml"), "run", "--period", "holdout"]
    self.assertEqual(main([*base, "--strategy", "post_spike"]), 1)
    self.assertEqual(main([*base, "--strategy", "post_spike", "--unlock-holdout", "--reason", "x"]), 1)
    self.assertEqual(main([*base, "--strategy", "all", "--unlock-holdout", "--reason", "x"]), 1)
    self.assertEqual(main(base), 1)
    self.assertFalse(real.out.exists())
    self.assertEqual(read_jsonl(real.runs/"holdout_log.jsonl"), [])

if __name__ == "__main__":
  unittest.main()
