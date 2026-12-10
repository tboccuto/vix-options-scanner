import unittest, tempfile, dataclasses
import numpy as np, pandas as pd
from vixscan import arma
from vixscan.backtest import Market, fill_trades, DATE_COLS
from vixscan.curve import build_curve
from vixscan.evaluate import Data, evaluate, open_market, entry_returns
from vixscan.helpers import DataError
from vixscan.report import write_run
from vixscan.strategies import REGISTRY
from vixscan.strategies.base import SCHEDULE_COLS, DAY_COLS, exits_for_columns
from vixscan.strategies.premium_sign import premium_matrix, MAX_HORIZON
from test.helpers import CAL, D, make_spec, small_cfg, world, with_history, loop_machine

# what each kind needs changed in its repo spec to run on the synthetic market, whose VIX history starts in 2012
TEST_PARAMS = {"premium_sign": {"fit_start": D(2012, 1, 3), "fit_end": D(2015, 12, 31)}}

class Fixture(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.cfg = small_cfg(tempfile.mkdtemp())
    cls.fut, vix, cls.spy = world(seed=1)
    cls.vix = with_history(vix, "2012-01-03")
    cls.curve = build_curve(cls.cfg, cls.fut, cls.vix)
  @classmethod
  def market(cls, end="2018-12-31", fut=None, vix=None):
    if fut is None and vix is None: return Market(cls.cfg, cls.fut, cls.curve, cls.vix, pd.Timestamp(end), cls.spy)
    fut, vix = cls.fut if fut is None else fut, cls.vix if vix is None else vix
    return Market(cls.cfg, fut, build_curve(cls.cfg, fut, vix), vix, pd.Timestamp(end), cls.spy)
  @classmethod
  def spec(cls, kind): return make_spec(cls.cfg, kind, **TEST_PARAMS.get(kind, {}))

# what the engine relies on from every registered strategy. a new kind is covered here without a new test
class TestEveryStrategy(Fixture):
  def each(self): return [(strategy, self.spec(kind)) for kind, strategy in sorted(REGISTRY.items())]

  def test_a_spec_in_the_repo_exists_for_every_kind(self):
    for strategy, spec in self.each():
      self.assertEqual(set(strategy.labels), set(strategy.grid_axes))
      self.assertEqual(set(strategy.columns(spec.params, self.market(), strategy.prepare(spec.params, self.market()))), set(strategy.series))
      self.assertTrue(strategy.describe(spec.params))
      self.assertTrue(all(isinstance(x, int) and x >= 1 for x in strategy.benchmark(spec.params)))
  def test_schedule_and_days_have_the_shared_shape(self):
    market = self.market()
    for strategy, spec in self.each():
      days, sched = strategy.run(spec.params, market, strategy.prepare(spec.params, market))
      self.assertEqual(list(sched.columns), SCHEDULE_COLS)
      self.assertEqual(list(days.columns[:len(DAY_COLS)]), DAY_COLS)
      self.assertEqual(len(days), len(market.dates))
      self.assertEqual({str(sched[c].dtype) for c in SCHEDULE_COLS if c != "exit_reason"}, {"datetime64[ns]"})
      self.assertEqual(int(days.signal.sum()), len(sched))
      self.assertGreater(len(sched), 3)
      trades = fill_trades(market, sched)
      self.assertEqual({str(trades[c].dtype) for c in DATE_COLS}, {"datetime64[ns]"})
  def test_entries_follow_signals_and_trades_never_overlap(self):
    market = self.market()
    pos = pd.Series(np.arange(len(market.dates)), index=market.dates)
    for strategy, spec in self.each():
      ctx = strategy.prepare(spec.params, market)
      _, sched = strategy.run(spec.params, market, ctx)
      done = sched[sched.exit_date.notna()]
      s, e, x = (pos[done[c]].to_numpy() for c in ("signal_date", "entry_date", "exit_date"))
      np.testing.assert_array_equal(e, s+1)
      self.assertTrue((x > e).all() and (x <= e + spec.params.max_hold_sessions).all() and (s[1:] >= x[:-1]).all())
      np.testing.assert_array_equal(x, strategy.exits(spec.params, market, ctx)[e])
      self.assertEqual(set(done.exit_reason[x - e == spec.params.max_hold_sessions]) - {"time"}, set())
      self.assertNotIn("time", set(done.exit_reason[x - e < spec.params.max_hold_sessions]))
  def test_no_lookahead(self):
    for strategy, spec in self.each():
      full = strategy.run(spec.params, self.market(), strategy.prepare(spec.params, self.market()))[0]
      for end in ("2017-03-15", "2017-11-06", "2018-06-29"):
        fut, vix = self.fut[self.fut.date <= end], self.vix[self.vix.date <= end]
        cut = Market(self.cfg, fut, self.curve[self.curve.date <= end], vix, pd.Timestamp(end))
        pd.testing.assert_frame_equal(strategy.run(spec.params, cut, strategy.prepare(spec.params, cut))[0], full.iloc[:len(cut.dates)])
  def test_later_prices_change_nothing_earlier(self):
    rng = np.random.default_rng(2)
    for strategy, spec in self.each():
      fut, vix, t = self.fut.copy(), self.vix.copy(), pd.Timestamp("2018-01-31")
      fut.loc[fut.date > t, "settle"] *= rng.uniform(0.5, 2.0, int((fut.date > t).sum()))
      vix.loc[vix.date > t, "close"] *= rng.uniform(0.5, 2.0, int((vix.date > t).sum()))
      a, b = self.market(), self.market(fut=fut, vix=vix)
      da, db = (strategy.run(spec.params, m, strategy.prepare(spec.params, m))[0] for m in (a, b))
      n = int((a.dates <= t).sum())
      pd.testing.assert_frame_equal(da.iloc[:n], db.iloc[:n])
      self.assertFalse(da.equals(db))
  # the grid reuses one prepared context, so nothing in it may depend on a grid parameter
  def test_prepared_context_serves_every_grid_point(self):
    market = self.market()
    for strategy, spec in self.each():
      shared = strategy.prepare(spec.params, market)
      for point in spec.grid_points():
        p = dataclasses.replace(spec.params, **point)
        for got, want in zip(strategy.run(p, market, shared), strategy.run(p, market, strategy.prepare(p, market))):
          pd.testing.assert_frame_equal(got, want)
        np.testing.assert_array_equal(strategy.exits(p, market, shared), strategy.exits(p, market, strategy.prepare(p, market)))
  def test_evaluation_runs_end_to_end(self):
    for strategy, spec in self.each():
      cfg = small_cfg(tempfile.mkdtemp())
      run = evaluate(cfg, spec, open_market(cfg, Data(self.fut, self.curve, self.vix, self.spy), "dev"), "dev")
      self.assertEqual((len(run.checks), len(run.grid), len(run.random)), (8, len(spec.grid_points()), 300))
      self.assertFalse(np.isnan(run.random).any())
      primary = run.grid[(run.grid[list(spec.grid)] == pd.Series(spec.primary())).all(axis=1)].iloc[0]
      self.assertEqual((primary.n, run.metrics["grid_size"]), (len(run.trades), len(spec.grid_points())))
      report = write_run(cfg, run, self.curve, {})
      self.assertEqual(report.read_text().count("data:image/png;base64,"), 8 + len(strategy.series))
      self.assertEqual(write_run(cfg, run, self.curve, {}, report=False).name, "results.json")

class TestPremiumSign(Fixture):
  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    cls.s, cls.m = cls.spec("premium_sign"), cls.market()
    cls.ctx = cls.s.strategy.prepare(cls.s.params, cls.m)

  def test_model_is_fitted_on_the_fit_window_alone(self):
    window = self.vix[(self.vix.date >= "2012-01-03") & (self.vix.date <= "2015-12-31")].close.to_numpy()
    self.assertEqual(self.ctx.model, arma.fit(window, 2, 2))
    vix = self.vix.copy()
    vix.loc[vix.date > "2015-12-31", "close"] += 3.0
    self.assertEqual(self.s.strategy.prepare(self.s.params, self.market(vix=vix)).model, self.ctx.model)
  # the forecast is rebuilt here by running the model forward one session at a time
  def test_premium_is_settle_minus_the_forecast_at_settlement(self):
    model, closes = self.ctx.model, self.m.vix.close.to_numpy()
    v, _ = arma.innovations(closes, model.mu, np.array(model.phi), np.array(model.theta))
    for date, contract in (("2017-03-01", "J17"), ("2017-03-01", "N17"), ("2018-02-06", "H18"), ("2018-12-31", "G19")):
      t, c = self.m.dates.get_loc(pd.Timestamp(date)), list(self.m.names).index(contract)
      row = int(np.flatnonzero(self.m.vix.date == pd.Timestamp(date))[0])
      h = CAL.get_loc(self.m.expiry[c]) - CAL.get_loc(pd.Timestamp(date))
      z, e = list(closes[:row+1] - model.mu), list(v[:row+1])
      for _ in range(h):
        z.append(sum(a*z[-1-k] for k,a in enumerate(model.phi)) + sum(b*e[-1-k] for k,b in enumerate(model.theta)))
        e.append(0.0)
      self.assertAlmostEqual(self.ctx.premium[t, c], self.m.S[t, c] - (model.mu + z[-1]), places=9)
  def test_premium_is_blank_where_there_is_nothing_to_forecast(self):
    h = self.m.expiry_pos[None, :] - self.m.date_pos[:, None]
    self.assertTrue(np.isnan(self.ctx.premium[(h < 1) | (h > MAX_HORIZON)]).all())
    live = (h >= 1) & (h <= MAX_HORIZON) & ~np.isnan(self.m.S)
    self.assertFalse(np.isnan(self.ctx.premium[live]).any())
    self.assertGreater(int(live.sum()), 3000)
  def test_candidate_is_the_contract_the_next_entry_would_hold(self):
    for t in (0, 100, 333, len(self.m.dates)-2):
      contract, _ = self.m.pick_contract(self.m.dates[t+1])
      self.assertEqual(self.ctx.candidate[t], self.ctx.premium[t, list(self.m.names).index(contract)])
    contract, _ = self.m.pick_contract(self.m.next_session())
    self.assertEqual(self.ctx.candidate[-1], self.ctx.premium[-1, list(self.m.names).index(contract)])
  def test_signals_and_exits_match_the_session_by_session_rule(self):
    for closes, hold, threshold in ((2, 15, 0.0), (1, 10, 0.0), (3, 20, 0.0), (2, 15, 0.8)):
      p = dataclasses.replace(self.s.params, positive_closes=closes, max_hold_sessions=hold, threshold=threshold)
      days, sched = self.s.strategy.run(p, self.m, self.ctx)
      go, n = self.ctx.candidate > threshold, len(self.m.dates)
      states, signals, rows = loop_machine(n, go, lambda d, e: self.ctx.premium[d, self.m.pick[e]] <= threshold, closes, hold)
      self.assertEqual((list(days.state), list(days.signal)), (states, signals))
      pos = {d:i for i,d in enumerate(self.m.dates)}
      got = [[pos.get(r.signal_date), pos.get(r.entry_date), pos.get(r.exit_date), r.exit_reason, None] for r in sched.itertuples()]
      self.assertEqual(got, [[*r[:3], {"stop": "premium"}.get(r[3], r[3]), None] for r in rows])
      self.assertTrue(sched.armed_on.isna().all() and not days.spike.any())
      np.testing.assert_array_equal(days.premium, self.ctx.candidate)
    self.assertGreater(len(sched), 0)
    self.assertIn("premium", set(sched.exit_reason))
  def test_every_signal_follows_the_required_run_of_positive_closes(self):
    days, sched = self.s.strategy.run(self.s.params, self.m, self.ctx)
    at = np.flatnonzero(days.signal)
    self.assertTrue((self.ctx.candidate[at] > 0).all() and (self.ctx.candidate[at-1] > 0).all())
    held = fill_trades(self.m, sched)
    self.assertEqual(set(held.exit_reason), {"time", "premium"})
    for r in held[held.exit_reason == "premium"].itertuples():
      c, x = list(self.m.names).index(r.contract), self.m.dates.get_loc(r.exit_date)
      self.assertLessEqual(self.ctx.premium[x-1, c], 0.0)
      self.assertTrue((self.ctx.premium[self.m.dates.get_loc(r.entry_date):x-1, c] > 0).all())
  def test_random_entries_use_the_premium_exits(self):
    exits = self.s.strategy.exits(self.s.params, self.m, self.ctx)
    np.testing.assert_array_equal(exits, exits_for_columns(self.ctx.premium <= 0, self.m.pick, 15))
    rets = entry_returns(self.m, exits)
    for e in (10, 250, 480):
      self.assertAlmostEqual(rets[e], self.m.fill(self.m.dates[e], self.m.dates[exits[e]])["ret"])
  def test_short_vix_history_is_refused(self):
    late = self.vix[self.vix.date >= "2016-05-25"].reset_index(drop=True)
    with self.assertRaises(DataError): self.s.strategy.prepare(self.s.params, self.market(vix=late))
    with self.assertRaises(DataError): premium_matrix(self.market(vix=late), self.ctx.model)
  def test_fitted_model_is_reported(self):
    info = self.s.strategy.info(self.ctx)
    self.assertEqual((info["fit_observations"], len(info["phi"]), len(info["theta"])), (self.ctx.model.n, 2, 2))

if __name__ == "__main__":
  unittest.main()
