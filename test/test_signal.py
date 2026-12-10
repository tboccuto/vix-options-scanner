import unittest, tempfile, dataclasses
import numpy as np, pandas as pd
from vixscan.strategies.base import run_machine, schedule_frame, run_lengths, exits_for_all, exits_for_columns
from vixscan.strategies.post_spike import run_signal, prior_median
from test.helpers import make_config, make_spec, pattern_curve, loop_machine

def params(**changes): return dataclasses.replace(make_spec(make_config(tempfile.mkdtemp())).params, **changes)

class TestStateMachine(unittest.TestCase):
  @classmethod
  def setUpClass(cls): cls.p = params()
  def run_pattern(self, pattern, p=None):
    curve, vix = pattern_curve(pattern)
    days, sched = run_signal(p or self.p, curve, vix)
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
    days, _ = run_signal(self.p, curve, vix)
    self.assertFalse(days.spike.any())
    self.assertFalse(days.signal.any())
  def test_spike_needs_level_and_multiple_of_median(self):
    curve, vix = pattern_curve("I" + "U"*5)
    for close, expect in ((24.99, False), (25.0, True)):
      curve.loc[0, "vix"], vix.loc[300, "close"] = close, close
      self.assertEqual(bool(run_signal(self.p, curve, vix)[0].spike[0]), expect)
    vix.loc[:299, "close"] = 20.0
    for close, expect in ((29.99, False), (30.0, True)):
      curve.loc[0, "vix"], vix.loc[300, "close"] = close, close
      self.assertEqual(bool(run_signal(self.p, curve, vix)[0].spike[0]), expect)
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
      days, _, _ = self.run_pattern("SUUU" + "."*20, params(upward_closes=need))
      self.assertEqual(list(np.flatnonzero(days.signal)), [at])
  def test_benchmark_needs_no_spike(self):
    m = run_machine(np.ones(42, dtype=bool), exits_for_all(np.zeros(42, dtype=bool), 15), 2)
    self.assertEqual(list(np.flatnonzero(m.signals)), [1, 17, 33])
    self.assertEqual(m.trades.tolist(), [[1, 2, 17, -1], [17, 18, 33, -1], [33, 34, 42, -1]])
    self.assertEqual(list(m.states[[0, 1, 2, 16, 17, 18]]), ["idle", "pending", "open", "open", "pending", "open"])

class TestTiming(unittest.TestCase):
  @classmethod
  def setUpClass(cls): cls.p = params()
  def random_pattern(self, rng, n): return "".join(rng.choice(list("SIU."), size=n, p=[0.05, 0.1, 0.6, 0.25]))

  def test_no_trade_fills_on_its_signal_session(self):
    rng = np.random.default_rng(0)
    for _ in range(20):
      curve, vix = pattern_curve(self.random_pattern(rng, 400))
      _, sched = run_signal(self.p, curve, vix)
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
      da, db = run_signal(self.p, a, va)[0], run_signal(self.p, b, vb)[0]
      pd.testing.assert_frame_equal(da.iloc[:t+1], db.iloc[:t+1])
  def test_trades_never_overlap_and_rearm_follows_close(self):
    rng = np.random.default_rng(2)
    for _ in range(20):
      curve, vix = pattern_curve(self.random_pattern(rng, 500))
      _, sched = run_signal(self.p, curve, vix)
      done = sched[sched.exit_date.notna()]
      self.assertTrue((done.signal_date.to_numpy()[1:] >= done.exit_date.to_numpy()[:-1]).all())
      self.assertTrue((done.armed_on.to_numpy()[1:] >= done.exit_date.to_numpy()[:-1]).all())

# run_machine jumps from event to event. it must decide exactly what the session-by-session loop decides
class TestMachineAgainstLoop(unittest.TestCase):
  def compare(self, go, stop, need, hold, arm=None, expiry=0, cols=None):
    n = len(go)
    dates = pd.date_range("2000-01-03", periods=n, freq="B")
    exits = exits_for_all(stop, hold) if cols is None else exits_for_columns(stop, cols, hold)
    states, runs, signals, _, trades = run_machine(go, exits, need, arm, expiry)
    sched = schedule_frame(dates, trades, hold, "stop")
    seen = (lambda d, e: stop[d]) if cols is None else (lambda d, e: stop[d, cols[e]])
    want_states, want_signals, want_rows = loop_machine(n, go, seen, need, hold, arm, expiry)
    self.assertEqual(list(states), want_states)
    self.assertEqual(list(signals), want_signals)
    pos = {d:i for i,d in enumerate(dates)}
    got = [[pos.get(r.signal_date), pos.get(r.entry_date), pos.get(r.exit_date), r.exit_reason, pos.get(r.armed_on)] for r in sched.itertuples()]
    self.assertEqual(got, want_rows)
    np.testing.assert_array_equal(runs, [0 if not g else runs[i-1]+1 if i else 1 for i,g in enumerate(go)])

  def test_armed_machine_matches_the_loop(self):
    rng = np.random.default_rng(10)
    for trial in range(300):
      n, p_go, p_arm = int(rng.integers(1, 260)), rng.choice([0.2, 0.6, 0.95]), rng.choice([0.01, 0.05, 0.3])
      go, arm, stop = rng.random(n) < p_go, rng.random(n) < p_arm, rng.random(n) < rng.choice([0.0, 0.05, 0.4])
      go[arm & (rng.random(n) < 0.7)] = False
      self.compare(go, stop, int(rng.integers(1, 4)), int(rng.choice([1, 2, 10, 15, 20])), arm, int(rng.choice([0, 1, 5, 60])))
  def test_unarmed_machine_matches_the_loop(self):
    rng = np.random.default_rng(11)
    for trial in range(300):
      n = int(rng.integers(1, 260))
      go, stop = rng.random(n) < rng.choice([0.1, 0.6, 1.0]), rng.random(n) < rng.choice([0.0, 0.05, 0.4])
      self.compare(go, stop, int(rng.integers(1, 4)), int(rng.choice([1, 2, 10, 15, 20])))
  def test_contract_specific_stops_match_the_loop(self):
    rng = np.random.default_rng(12)
    for trial in range(200):
      n, k = int(rng.integers(1, 200)), int(rng.integers(1, 6))
      go, stop = rng.random(n) < rng.choice([0.3, 0.9]), rng.random((n, k)) < rng.choice([0.0, 0.1, 0.5])
      cols = np.sort(rng.integers(0, k, n))
      self.compare(go, stop, int(rng.integers(1, 4)), int(rng.choice([1, 2, 10, 15])), cols=cols)
  def test_column_exits_reduce_to_session_exits(self):
    rng = np.random.default_rng(13)
    stop = rng.random(300) < 0.1
    for hold in (1, 2, 10, 15, 20):
      np.testing.assert_array_equal(exits_for_columns(stop[:, None], np.zeros(300, dtype=int), hold), exits_for_all(stop, hold))
  def test_run_lengths(self):
    np.testing.assert_array_equal(run_lengths(np.array([1, 1, 0, 1, 1, 1, 0, 0, 1], dtype=bool)), [1, 2, 0, 1, 2, 3, 0, 0, 1])
    self.assertEqual(len(run_lengths(np.zeros(0, dtype=bool))), 0)

if __name__ == "__main__":
  unittest.main()
