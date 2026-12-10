from __future__ import annotations
import numpy as np, pandas as pd
from vixscan.config import Config

IDLE, ARMED, PENDING, OPEN = "idle", "armed", "pending", "open"
SCHEDULE_COLS = ["signal_date", "entry_date", "exit_date", "exit_reason", "armed_on"]

# median of the prior window sessions, today excluded
def prior_median(vix:pd.DataFrame, window:int) -> pd.Series: return vix.set_index("date").close.rolling(window).median().shift(1)

def spike_days(cfg:Config, curve:pd.DataFrame, vix:pd.DataFrame) -> np.ndarray:
  med = prior_median(vix, cfg.signal.median_window).reindex(curve.date).to_numpy()
  return (curve.vix.to_numpy() >= cfg.signal.vix_level) & (curve.vix.to_numpy() >= cfg.signal.median_mult*med) & curve.inverted.to_numpy()

# exit at the settle max_hold sessions after entry, or the session after the first inverted close on or after entry, whichever is first
def exit_for(entry:int, inverted:np.ndarray, max_hold:int) -> tuple[int, str]:
  for d in range(entry, min(entry+max_hold-1, len(inverted))):
    if inverted[d]: return d+1, "inversion"
  return entry+max_hold, "time"

def exits_for_all(inverted:np.ndarray, max_hold:int) -> np.ndarray:
  n = len(inverted)
  nxt = np.where(inverted, np.arange(n), n+max_hold)
  nxt = np.minimum.accumulate(nxt[::-1])[::-1]
  return np.minimum(np.arange(n)+max_hold, nxt+1)

# one pass, day i reads nothing after day i. require_arm=False gives the plain upward-curve benchmark
def run_signal(cfg:Config, curve:pd.DataFrame, vix:pd.DataFrame, require_arm:bool=True) -> tuple[pd.DataFrame, pd.DataFrame]:
  n, dates = len(curve), list(curve.date)
  spike, up, inv = spike_days(cfg, curve, vix), curve.upward.to_numpy(), curve.inverted.to_numpy()
  need, expiry, max_hold = cfg.signal.upward_closes, cfg.signal.arm_expiry_sessions, cfg.trade.max_hold_sessions
  state, arm, run, entry, exit_at, reason = IDLE, -1, 0, -1, -1, ""
  states, runs, signals, trades = [], [], np.zeros(n, dtype=bool), list[dict]()
  for i in range(n):
    run = run+1 if up[i] else 0
    if state == PENDING and i == entry: state, exit_at, reason = OPEN, entry+max_hold, "time"
    if state == OPEN:
      if i == exit_at:
        trades[-1].update(exit_date=dates[i], exit_reason=reason)
        state = IDLE
      elif inv[i] and i+1 < exit_at: exit_at, reason = i+1, "inversion"
    if state == ARMED and i - arm > expiry: state = IDLE
    if state in (IDLE, ARMED) and require_arm and spike[i]: state, arm = ARMED, i
    elif (state == ARMED or (state == IDLE and not require_arm)) and run >= need:
      signals[i], state, entry = True, PENDING, i+1
      trades.append({"signal_date": dates[i], "entry_date": dates[i+1] if i+1 < n else pd.NaT, "exit_date": pd.NaT, "exit_reason": "open",
                     "armed_on": dates[arm] if require_arm else pd.NaT})
    states.append(state)
    runs.append(run)
  days = pd.DataFrame({"date": curve.date.to_numpy(), "vix": curve.vix.to_numpy(), "spike": spike, "upward_run": runs, "state": states,
                       "signal": signals})
  schedule = pd.DataFrame(trades, columns=SCHEDULE_COLS).astype({c:"datetime64[ns]" for c in SCHEDULE_COLS if c != "exit_reason"})
  return days, schedule
