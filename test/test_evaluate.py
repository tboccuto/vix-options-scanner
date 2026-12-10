import unittest, tempfile, math, json, itertools, shutil, collections
import numpy as np, pandas as pd
from vixscan.backtest import Market, Unlock
from vixscan.clean import load
from vixscan.config import load_config
from vixscan.curve import build_curve
from vixscan.evaluate import Data, evaluate, open_market, decide, trade_stats, bootstrap_means, sample_entries, random_entry_means, entry_returns
from vixscan.evaluate import spy_regression, PASS, FAIL, INCONCLUSIVE
from vixscan.helpers import HoldoutLocked, read_jsonl
from vixscan.report import write_run
from vixscan.strategies import load_spec, spec_names
from vixscan.strategies.base import exits_for_all
from vixscan.__main__ import main
from test.helpers import REPO, D, make_spec, synth, world, small_cfg

def run_eval(cfg, fut, vix, spy, period, unlock=None, spec=None):
  return evaluate(cfg, spec or make_spec(cfg), open_market(cfg, Data(fut, build_curve(cfg, fut, vix), vix, spy), period, unlock), period)

class TestStats(unittest.TestCase):
  def trades(self, rets, held=None, net=None):
    return pd.DataFrame({"ret": rets, "sessions_held": held or [10]*len(rets), "net": net or [r*2000 for r in rets],
                         "worst_loss": [abs(min(r, 0))*2000+50 for r in rets], "exit_reason": ["time"]*len(rets)})
  def test_trade_stats_by_hand(self):
    s = trade_stats(self.trades([0.10, -0.05, 0.01], held=[10, 5, 15], net=[200.0, -100.0, 20.0]))
    self.assertEqual((s["n"], s["sessions_held"], s["net_total"], s["best"], s["worst"]), (3, 30, 120.0, 0.10, -0.05))
    self.assertAlmostEqual(s["mean"], 0.02)
    self.assertAlmostEqual(s["ret_per_day"], 0.06/30)
    self.assertAlmostEqual(s["win_rate"], 2/3)
    self.assertAlmostEqual(s["std"], np.std([0.10, -0.05, 0.01], ddof=1))
    self.assertAlmostEqual(s["t_stat"], 0.02/(np.std([0.10, -0.05, 0.01], ddof=1)/math.sqrt(3)))
    self.assertAlmostEqual(s["max_drawdown"], 100.0)
    self.assertAlmostEqual(s["worst_loss_in_trade"], 150.0)
  def test_empty_and_single_trade(self):
    self.assertEqual(trade_stats(self.trades([]))["n"], 0)
    self.assertTrue(math.isnan(trade_stats(self.trades([]))["mean"]))
    one = trade_stats(self.trades([0.03]))
    self.assertTrue(math.isnan(one["std"]) and math.isnan(one["t_stat"]))
  def test_bootstrap_is_seeded_and_centred(self):
    r = np.array([0.05, -0.02, 0.01, 0.03, -0.04, 0.02])
    a, b = bootstrap_means(r, 4000, np.random.default_rng(7)), bootstrap_means(r, 4000, np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)
    self.assertAlmostEqual(a.mean(), r.mean(), delta=0.002)
    self.assertTrue(r.min() <= a.min() and a.max() <= r.max())
    self.assertTrue(np.isnan(bootstrap_means(np.array([]), 10, np.random.default_rng(0))).all())
  def test_spy_regression_recovers_a_planted_line(self):
    x = np.linspace(-0.05, 0.05, 12)
    fit = spy_regression(pd.DataFrame({"ret": 0.004 + 2.5*x, "spy_ret": x}))
    self.assertAlmostEqual(fit["alpha"], 0.004, places=10)
    self.assertAlmostEqual(fit["beta"], 2.5, places=10)
    self.assertTrue(math.isnan(spy_regression(pd.DataFrame({"ret": [0.1, 0.2], "spy_ret": [0.01, 0.02]}))["alpha"]))
    self.assertTrue(math.isnan(spy_regression(pd.DataFrame({"ret": [0.1, 0.2, 0.3], "spy_ret": [np.nan]*3}))["alpha"]))

class TestDecision(unittest.TestCase):
  GOOD = {"n": 20, "mean": 0.02, "random_mean": 0.005, "ret_per_day": 0.002, "upward_ret_per_day": 0.001}
  def test_pass_needs_every_check_and_full_history(self):
    self.assertEqual(decide({"a": True, "b": True}, self.GOOD, False), PASS)
    self.assertEqual(decide({"a": True, "b": False}, self.GOOD, False), INCONCLUSIVE)
    self.assertEqual(decide({"a": True, "b": True}, self.GOOD, True), INCONCLUSIVE)
  def test_fail_conditions(self):
    for change in ({"mean": 0.0}, {"mean": -0.01}, {"random_mean": 0.03}, {"upward_ret_per_day": 0.003}):
      self.assertEqual(decide({"a": False}, {**self.GOOD, **change}, False), FAIL)
      self.assertEqual(decide({"a": False}, {**self.GOOD, **change}, True), FAIL)
  def test_no_trades_is_inconclusive(self):
    self.assertEqual(decide({"a": False}, {"n": 0, "mean": math.nan, "random_mean": math.nan, "ret_per_day": math.nan, "upward_ret_per_day": 0.001},
                            False), INCONCLUSIVE)

class TestEvaluate(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.cfg = small_cfg(tempfile.mkdtemp())
    cls.spec = make_spec(cls.cfg)
    cls.fut, cls.vix, cls.spy = world()
    cls.curve = build_curve(cls.cfg, cls.fut, cls.vix)
    cls.res = run_eval(cls.cfg, cls.fut, cls.vix, cls.spy, "dev")

  def test_shape_of_the_result(self):
    r = self.res
    self.assertGreater(len(r.trades), 3)
    self.assertEqual(len(r.checks), 8)
    self.assertIn(r.decision, (PASS, FAIL, INCONCLUSIVE))
    self.assertEqual((len(r.boot), len(r.random), len(r.grid)), (500, 300, 27))
    self.assertTrue(r.trades.entry_date.between("2017-01-01", "2018-12-31").all())
    self.assertTrue((r.trades.exit_date <= pd.Timestamp("2018-12-31")).all())
    self.assertFalse(r.exploratory)
  def test_metrics_agree_with_the_trades(self):
    r, m = self.res, self.res.metrics
    self.assertAlmostEqual(m["mean"], r.trades.ret.mean())
    self.assertAlmostEqual(m["mean_ex_best"], r.trades.ret.sort_values().iloc[:-1].mean())
    self.assertAlmostEqual(m["mean_stress"], ((r.trades.gross - 24.0)/(100*r.trades.entry)).mean())
    self.assertLess(m["mean_stress"], m["mean"])
    self.assertAlmostEqual(m["boot_pct"], np.percentile(r.boot, 5.0))
    self.assertAlmostEqual(m["random_beaten"], (r.random < m["mean"]).mean())
    self.assertEqual((m["grid_positive"], m["grid_size"]), (int((r.grid["mean"] > 0).sum()), 27))
    primary = r.grid[(r.grid.vix_level == 25.0) & (r.grid.upward_closes == 2) & (r.grid.max_hold_sessions == 15)].iloc[0]
    self.assertEqual(primary.n, len(r.trades))
    self.assertAlmostEqual(primary["mean"], m["mean"])
    np.testing.assert_allclose(r.trades.net, 100*(r.trades.entry - r.trades.exit) - 12.0)
    np.testing.assert_allclose(r.trades.ret, r.trades.net/(100*r.trades.entry))
    self.assertTrue((r.trades.worst_loss >= 100*np.maximum(r.trades.exit - r.trades.entry, 0) - 1e-9).all())
  def test_same_seed_same_answer(self):
    again = run_eval(self.cfg, self.fut, self.vix, self.spy, "dev")
    np.testing.assert_array_equal(again.random, self.res.random)
    np.testing.assert_array_equal(again.boot, self.res.boot)
    self.assertEqual(again.decision, self.res.decision)
  def test_benchmark_trades_more_often_with_the_same_exits(self):
    self.assertGreater(len(self.res.upward_trades), len(self.res.trades))
    self.assertTrue((self.res.upward_trades.sessions_held <= 15).all())
  def test_every_run_is_logged(self):
    log = read_jsonl(self.cfg.runs/"log.jsonl")
    self.assertEqual([r["kind"] for r in log[:28]], ["grid"]*27 + ["primary"])
    self.assertEqual(len(log) % 28, 0)
    tags = {(r["strategy"], r["strategy_kind"], r["config"], r["period"]) for r in log}
    self.assertEqual(tags, {("post_spike", "post_spike", self.spec.digest, "dev")})
    self.assertEqual((log[27]["decision"], log[27]["params"]["vix_level"], log[27]["n"]), (self.res.decision, 25.0, len(self.res.trades)))
  def test_holdout_is_locked_and_unlock_is_logged(self):
    with self.assertRaises(HoldoutLocked): run_eval(self.cfg, self.fut, self.vix, self.spy, "holdout")
    self.assertEqual(read_jsonl(self.cfg.runs/"holdout_log.jsonl"), [])
    cfg = small_cfg(tempfile.mkdtemp())
    run = run_eval(cfg, self.fut, self.vix, self.spy, "holdout", Unlock("test", "0"*40, "post_spike", make_spec(cfg).digest))
    self.assertTrue(run.trades.entry_date.between("2019-01-01", "2019-12-31").all())
    log = read_jsonl(cfg.runs/"holdout_log.jsonl")
    self.assertEqual([(r["purpose"], r["strategy"], r["config"]) for r in log], [("evaluate holdout", "post_spike", make_spec(cfg).digest)])
  def test_dev_result_ignores_everything_after_the_dev_period(self):
    fut2, vix2, spy2 = self.fut.copy(), self.vix.copy(), self.spy.copy()
    late = fut2.date > "2018-12-31"
    fut2.loc[late, "settle"] = fut2.settle[late]*1.7
    vix2.loc[vix2.date > "2018-12-31", "close"] *= 1.7
    other = run_eval(self.cfg, fut2, vix2, spy2, "dev")
    pd.testing.assert_frame_equal(other.trades, self.res.trades)
    np.testing.assert_array_equal(other.random, self.res.random)
  def test_short_history_makes_the_result_exploratory(self):
    cfg = small_cfg(tempfile.mkdtemp(), periods__dev=[D(2016, 1, 1), D(2018, 12, 31)], evaluate__n_random=50, evaluate__n_bootstrap=50)
    run = run_eval(cfg, self.fut, self.vix, self.spy, "dev")
    self.assertTrue(run.exploratory)
    self.assertNotEqual(run.decision, PASS)
  def test_no_trades_does_not_crash(self):
    fut, vix = synth("2016-06-01", "2018-12-31", 15.0, 1)
    cfg = small_cfg(tempfile.mkdtemp())
    run = run_eval(cfg, fut, vix, None, "dev")
    self.assertEqual((len(run.trades), run.decision), (0, INCONCLUSIVE))
    self.assertFalse(any(run.checks.values()))
    write_run(cfg, run, build_curve(cfg, fut, vix), {})
  def test_report_is_written_with_every_figure(self):
    path = write_run(self.cfg, self.res, self.curve, {"futures": {"rows": 1, "contracts": 1}})
    html = path.read_text()
    self.assertEqual(path, self.cfg.out/"post_spike"/"dev"/"report.html")
    self.assertIn("development period", html)
    self.assertIn(self.spec.title, html)
    self.assertEqual(html.count("data:image/png;base64,"), 8)
    results = json.loads((path.parent/"results.json").read_text())
    self.assertEqual((results["decision"], results["strategy"], results["config"]), (self.res.decision, "post_spike", self.spec.digest))
    self.assertEqual(len(pd.read_parquet(path.parent/"trades.parquet")), len(self.res.trades))
  def test_one_market_serves_every_strategy_and_the_leaderboard_lists_them(self):
    root = tempfile.mkdtemp()
    cfg = small_cfg(root)
    shutil.copytree(REPO/"strategies", cfg.specs)
    doc = (cfg.specs/"post_spike.yaml").read_text()
    (cfg.specs/"post_spike_strict.yaml").write_text(doc.replace("upward_closes: 2", "upward_closes: 3"))
    (cfg.specs/"premium_sign.yaml").unlink()
    market = open_market(cfg, Data(self.fut, self.curve, self.vix, self.spy), "dev")
    runs = {n:evaluate(cfg, load_spec(cfg, n), market, "dev") for n in spec_names(cfg)}
    self.assertEqual(sorted(runs), ["post_spike", "post_spike_strict"])
    pd.testing.assert_frame_equal(runs["post_spike"].trades, self.res.trades)
    self.assertNotEqual(load_spec(cfg, "post_spike").digest, load_spec(cfg, "post_spike_strict").digest)
    self.assertFalse(runs["post_spike_strict"].trades.equals(self.res.trades))
    self.assertEqual(collections.Counter(r["strategy"] for r in read_jsonl(cfg.runs/"log.jsonl")), {"post_spike": 28, "post_spike_strict": 28})
    shutil.copy(REPO/"config.yaml", cfg.root/"config.yaml")
    self.assertEqual(main(["--config", str(cfg.root/"config.yaml"), "strategies"]), 0)

class TestRandomEntry(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.cfg = small_cfg(tempfile.mkdtemp())
    cls.fut, cls.vix, _ = world(seed=3)
    cls.market = Market(cls.cfg, cls.fut, build_curve(cls.cfg, cls.fut, cls.vix), cls.vix, pd.Timestamp("2018-12-31"))
    cls.exits = exits_for_all(cls.market.inverted, 15)
  def valid_sets(self, eligible, exits, years, per_year):
    n, order = len(exits), [y for y in dict.fromkeys(years.tolist()) for _ in range(per_year.get(y, 0))]
    def ok(picks): return all(eligible[t] and years[t] == y for t,y in zip(picks, order)) and all(b > exits[a] for a,b in zip(picks, picks[1:]))
    return [picks for picks in itertools.combinations(range(n), len(order)) if ok(picks)]

  def test_entry_returns_match_single_fills(self):
    rets = entry_returns(self.market, self.exits)
    for e in (0, 57, 200, 400):
      self.assertAlmostEqual(rets[e], self.market.fill(self.market.dates[e], self.market.dates[self.exits[e]])["ret"])
    self.assertTrue(np.isnan(rets[self.exits >= len(rets)]).all() and not np.isnan(rets[self.exits < len(rets)]).any())
  # every valid placement must come up equally often. checked against a full enumeration on calendars small enough to list
  def test_sampler_is_uniform_over_every_valid_placement(self):
    rng = np.random.default_rng(21)
    for trial in range(12):
      sizes = rng.integers(3, 8, int(rng.integers(1, 4)))
      years = np.repeat(np.arange(2001, 2001+len(sizes)), sizes)
      n = len(years)
      exits, eligible = np.arange(n) + rng.integers(1, 4, n), rng.random(n) < 0.8
      eligible &= exits < n
      per_year = {int(y):int(rng.integers(0, 3)) for y in np.unique(years)}
      valid = self.valid_sets(eligible, exits, years, per_year)
      if not valid:
        with self.assertRaises(ValueError): sample_entries(eligible, exits, years, per_year, 10, rng)
        continue
      draws = 400*len(valid)
      seen = collections.Counter(map(tuple, sample_entries(eligible, exits, years, per_year, draws, rng).tolist()))
      self.assertEqual(set(seen), set(valid))
      sd = math.sqrt(draws*(1/len(valid))*(1 - 1/len(valid)))
      self.assertLess(max(abs(c - 400) for c in seen.values()), 5*sd + 1)
  def test_simulations_keep_yearly_counts_and_never_overlap(self):
    rets = entry_returns(self.market, self.exits)
    years, period = self.market.dates.year.to_numpy(), self.cfg.period("dev")
    eligible = ~np.isnan(rets) & (years >= 2017)
    picks = sample_entries(eligible, self.exits, years, {2017: 9, 2018: 7}, 500, np.random.default_rng(0))
    self.assertEqual(picks.shape, (500, 16))
    self.assertTrue(((years[picks] == 2017).sum(axis=1) == 9).all() and ((years[picks] == 2018).sum(axis=1) == 7).all())
    self.assertTrue((picks[:, 1:] > self.exits[picks[:, :-1]]).all() and eligible[picks].all())
    means = random_entry_means(rets, self.exits, self.market, period, {2017: 9, 2018: 7}, 500, np.random.default_rng(0))
    np.testing.assert_allclose(means, rets[picks].mean(axis=1))
  def test_dense_placements_are_sampled_without_rejection(self):
    n = 2520
    years, exits = np.repeat(np.arange(2001, 2011), 252), np.arange(n) + 15
    picks = sample_entries(exits < n, exits, years, {int(y):15 for y in range(2001, 2011)}, 2000, np.random.default_rng(1))
    self.assertEqual(picks.shape, (2000, 150))
    self.assertGreater(len(np.unique(picks[:, 0])), 5)
    self.assertTrue((np.diff(picks, axis=1) > 15).all())
  def test_too_many_trades_for_a_year_is_an_error(self):
    rets, years = entry_returns(self.market, self.exits), self.market.dates.year.to_numpy()
    for per_year in ({2017: 10_000}, {2017: 126}, {1999: 1}):
      with self.assertRaises(ValueError): sample_entries(~np.isnan(rets), self.exits, years, per_year, 10, np.random.default_rng(0))

@unittest.skipUnless((REPO/"data"/"futures.parquet").exists() and (REPO/"data"/"curve.parquet").exists(),
                     "needs `python -m vixscan build` on real data")
class TestRealData(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.cfg = load_config(REPO/"config.yaml")
    cls.fut, cls.vix, cls.curve = load(cls.cfg, "futures"), load(cls.cfg, "vix"), load(cls.cfg, "curve")
  def test_curve_matches_known_sessions(self):
    at = self.curve.set_index("date")
    self.assertEqual((at.f1["2020-03-16"], at.f2["2020-03-16"], at.vix["2020-03-16"]), ("J20", "K20", 82.69))
    self.assertTrue(at.inverted["2020-03-16"] and at.inverted["2008-10-10"] and at.inverted["2018-02-05"])
    self.assertEqual(at.f1_settle["2018-02-05"], 33.225)
  def test_roll_sessions_on_real_data(self):
    at = self.curve.set_index("date")
    self.assertEqual((at.f1["2020-01-14"], at.f1["2020-01-15"], at.f1["2019-03-12"], at.f1["2019-03-13"]), ("F20", "G20", "H19", "J19"))
    self.assertEqual(int(self.curve.f1_sessions.min()), 5)
  def test_ten_times_scale_was_removed(self):
    early = self.fut[self.fut.date < "2007-03-26"]
    self.assertTrue(early.settle.between(9, 30).all())
    self.assertAlmostEqual(float(self.fut[(self.fut.contract == "J07") & (self.fut.date == "2007-03-23")].settle.iloc[0]), 13.33)
  def test_rebuilt_curve_is_identical(self):
    pd.testing.assert_frame_equal(build_curve(self.cfg, self.fut, self.vix), self.curve)
  # every strategy's signal state on a session must come out the same when the data stops at that session
  def test_no_lookahead_on_real_data(self):
    for name in spec_names(self.cfg):
      spec = load_spec(self.cfg, name)
      def days(curve, vix):
        market = Market.for_signals(self.cfg, self.fut[self.fut.date <= curve.date.iloc[-1]], curve, vix)
        return spec.strategy.run(spec.params, market, spec.strategy.prepare(spec.params, market))[0]
      full = days(self.curve, self.vix)
      for t in (500, 1800, 3300, 4700):
        pd.testing.assert_frame_equal(days(self.curve.iloc[:t+1], self.vix[self.vix.date <= self.curve.date[t]]), full.iloc[:t+1], obj=name)
  def test_real_holdout_stays_locked(self):
    with self.assertRaises(HoldoutLocked): Market(self.cfg, self.fut, self.curve, self.vix, pd.Timestamp(self.cfg.holdout.start))
    with self.assertRaises(HoldoutLocked): open_market(self.cfg, Data(self.fut, self.curve, self.vix, None), "holdout")
  def test_every_spec_in_the_repo_loads(self):
    specs = [load_spec(self.cfg, n) for n in spec_names(self.cfg)]
    self.assertEqual(len({s.digest for s in specs}), len(specs))
    self.assertIn("post_spike", [s.name for s in specs])

if __name__ == "__main__":
  unittest.main()
