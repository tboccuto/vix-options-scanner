import unittest, tempfile
import numpy as np, pandas as pd
from vixscan.spike_signal import run_signal, exit_for, exits_for_all, prior_median
from test.helpers import make_config, pattern_curve

class TestStateMachine(unittest.TestCase):
  @classmethod
  def setUpClass(cls): cls.cfg = make_config(tempfile.mkdtemp())
  def run_pattern(self, pattern, cfg=None, **kw):
    curve, vix = pattern_curve(pattern)
    days, sched = run_signal(cfg or self.cfg, curve, vix, **kw)
    return days, sched, curve
  def idx(self, curve, dates): return [int(curve.index[curve.date == d][0]) for d in dates]

  def test_signal_needs_two_upward_closes_after_arming(self):
    days, sched, curve = self.run_pattern("..SUU" + "."*30)
    self.assertEqual(list(np.flatnonzero(days.signal)), [4])
    self.assertEqual(list(days.state[:6]), ["idle", "idle", "armed", "armed", "pending", "open"])
    self.assertEqual(self.idx(curve, sched.armed_on), [2])
  def test_broken_run_does_not_signal(self):
    days, _, _ = self.run_pattern("SU.U.U" + "."*10)
    self.assertFalse(days.signal.any())
  def test_high_vix_alone_never_arms(self):
    curve, vix = pattern_curve("S" + "U"*10)
    curve.loc[0, "inverted"] = False
    days, _ = run_signal(self.cfg, curve, vix)
    self.assertFalse(days.spike.any())
    self.assertFalse(days.signal.any())
  def test_spike_needs_level_and_multiple_of_median(self):
    curve, vix = pattern_curve("I" + "U"*5)
    for close, expect in ((24.99, False), (25.0, True)):
      curve.loc[0, "vix"], vix.loc[300, "close"] = close, close
      self.assertEqual(bool(run_signal(self.cfg, curve, vix)[0].spike[0]), expect)
    vix.loc[:299, "close"] = 20.0
    for close, expect in ((29.99, False), (30.0, True)):
      curve.loc[0, "vix"], vix.loc[300, "close"] = close, close
      self.assertEqual(bool(run_signal(self.cfg, curve, vix)[0].spike[0]), expect)
  def test_median_excludes_today(self):
    _, vix = pattern_curve("S...")
    self.assertEqual(prior_median(vix, 252).iloc[300], 15.0)
    self.assertTrue(np.isnan(prior_median(vix, 252).iloc[251]))
    self.assertEqual(prior_median(vix, 252).iloc[252], 15.0)

  def test_arming_expires_after_sixty_sessions(self):
    days, _, _ = self.run_pattern("S" + "."*58 + "UU" + "."*5)
    self.assertEqual(list(np.flatnonzero(days.signal)), [60])
    days, _, _ = self.run_pattern("S" + "."*59 + "UU" + "."*5)
    self.assertFalse(days.signal.any())
    self.assertEqual(days.state[60], "armed")
    self.assertEqual(days.state[61], "idle")
  def test_later_spike_refreshes_the_arming_day(self):
    days, sched, curve = self.run_pattern("S" + "."*40 + "S" + "."*40 + "UU" + "."*5)
    self.assertEqual(list(np.flatnonzero(days.signal)), [83])
    self.assertEqual(self.idx(curve, sched.armed_on), [41])

  def test_time_exit(self):
    _, sched, curve = self.run_pattern("SUU" + "U"*30)
    self.assertEqual(self.idx(curve, sched.entry_date), [3])
    self.assertEqual(self.idx(curve, sched.exit_date), [18])
    self.assertEqual(list(sched.exit_reason), ["time"])
  def test_early_exit_the_session_after_inversion(self):
    _, sched, curve = self.run_pattern("SUU" + "UUUI" + "U"*30)
    self.assertEqual(self.idx(curve, sched.exit_date), [7])
    self.assertEqual(list(sched.exit_reason), ["inversion"])
  def test_inversion_on_entry_day_exits_next_session(self):
    _, sched, curve = self.run_pattern("SUUI" + "."*30)
    self.assertEqual(self.idx(curve, sched.entry_date), [3])
    self.assertEqual(self.idx(curve, sched.exit_date), [4])
  def test_inversion_on_last_held_day_is_a_time_exit(self):
    _, sched, curve = self.run_pattern("SUU" + "U"*14 + "I" + "."*10)
    self.assertEqual(self.idx(curve, sched.exit_date), [18])
    self.assertEqual(list(sched.exit_reason), ["time"])

  def test_no_new_signal_without_a_new_spike(self):
    days, sched, _ = self.run_pattern("SUU" + "U"*60)
    self.assertEqual(len(sched), 1)
    self.assertEqual(int(days.signal.sum()), 1)
  def test_spike_during_trade_is_ignored_until_it_closes(self):
    days, sched, curve = self.run_pattern("SUU" + "USS" + "UU" + "."*30)
    self.assertEqual(self.idx(curve, sched.exit_date[:1]), [5])
    self.assertEqual(days.state[4], "open")
    self.assertEqual(days.state[5], "armed")
    self.assertEqual(list(np.flatnonzero(days.signal)), [2, 7])
  def test_rearm_then_second_trade(self):
    _, sched, curve = self.run_pattern("SUU" + "U"*20 + "SUU" + "U"*20)
    self.assertEqual(self.idx(curve, sched.signal_date), [2, 25])
    self.assertEqual(self.idx(curve, sched.exit_date), [18, 41])
  def test_trailing_signal_and_open_trade_are_left_open(self):
    _, sched, _ = self.run_pattern("..SUU")
    self.assertTrue(pd.isna(sched.entry_date[0]))
    _, sched, _ = self.run_pattern("..SUU...")
    self.assertFalse(pd.isna(sched.entry_date[0]))
    self.assertTrue(pd.isna(sched.exit_date[0]))
    self.assertEqual(sched.exit_reason[0], "open")

  def test_upward_closes_setting(self):
    for need, at in ((1, 1), (2, 2), (3, 3)):
      days, _, _ = self.run_pattern("SUUU" + "."*20, self.cfg.with_params(upward_closes=need))
      self.assertEqual(list(np.flatnonzero(days.signal)), [at])
  def test_benchmark_needs_no_spike(self):
    days, sched, curve = self.run_pattern("UU" + "U"*40, require_arm=False)
    self.assertEqual(list(np.flatnonzero(days.signal)), [1, 17, 33])
    self.assertEqual(self.idx(curve, sched.exit_date[:2]), [17, 33])

class TestTiming(unittest.TestCase):
  @classmethod
  def setUpClass(cls): cls.cfg = make_config(tempfile.mkdtemp())
  def random_pattern(self, rng, n): return "".join(rng.choice(list("SIU."), size=n, p=[0.05, 0.1, 0.6, 0.25]))

  def test_no_trade_fills_on_its_signal_session(self):
    rng = np.random.default_rng(0)
    for _ in range(20):
      curve, vix = pattern_curve(self.random_pattern(rng, 400))
      _, sched = run_signal(self.cfg, curve, vix)
      filled = sched[sched.entry_date.notna()]
      self.assertTrue((filled.entry_date > filled.signal_date).all())
      nxt = curve.date.shift(-1).set_axis(curve.date)
      self.assertTrue((filled.entry_date.to_numpy() == nxt[filled.signal_date].to_numpy()).all())
  def test_no_lookahead(self):
    rng = np.random.default_rng(1)
    for _ in range(15):
      base, t = self.random_pattern(rng, 300), int(rng.integers(20, 280))
      a, va = pattern_curve(base)
      b, vb = pattern_curve(base[:t+1] + self.random_pattern(rng, 300-t-1))
      da, db = run_signal(self.cfg, a, va)[0], run_signal(self.cfg, b, vb)[0]
      pd.testing.assert_frame_equal(da.iloc[:t+1], db.iloc[:t+1])
  def test_trades_never_overlap_and_rearm_follows_close(self):
    rng = np.random.default_rng(2)
    for _ in range(20):
      curve, vix = pattern_curve(self.random_pattern(rng, 500))
      _, sched = run_signal(self.cfg, curve, vix)
      done = sched[sched.exit_date.notna()]
      self.assertTrue((done.signal_date.to_numpy()[1:] >= done.exit_date.to_numpy()[:-1]).all())
      self.assertTrue((done.armed_on.to_numpy()[1:] >= done.exit_date.to_numpy()[:-1]).all())
  def test_exit_helpers_agree_with_the_machine(self):
    rng = np.random.default_rng(3)
    for hold in (10, 15, 20):
      cfg = self.cfg.with_params(max_hold_sessions=hold)
      curve, vix = pattern_curve(self.random_pattern(rng, 600))
      _, sched = run_signal(cfg, curve, vix)
      inv, pos = curve.inverted.to_numpy(), {d:i for i,d in enumerate(curve.date)}
      vec = exits_for_all(inv, hold)
      for e in range(len(inv)): self.assertEqual(exit_for(e, inv, hold)[0], vec[e])
      for s in sched[sched.exit_date.notna()].itertuples():
        self.assertEqual((pos[s.exit_date], s.exit_reason), exit_for(pos[s.entry_date], inv, hold))

if __name__ == "__main__":
  unittest.main()
