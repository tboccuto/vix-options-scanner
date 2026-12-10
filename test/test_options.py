import unittest, tempfile, json, pathlib
import numpy as np, pandas as pd
from vixscan import black76
from vixscan.chain import parse_symbol, load_cboe_json, load_csv, load_chain
from vixscan.helpers import DataError
from vixscan.scanner import prepare, forwards, arbitrage, smile, smile_findings, put_spreads, spread_history, judge_spreads, scan, status
from test.helpers import make_config, make_spec, synth

ASOF, EXPIRY = pd.Timestamp("2026-12-09"), pd.Timestamp("2027-01-20")

# an arbitrage-free chain: Black-76 prices at one volatility around a known forward, quoted two cents either side
def flat_chain(forward=20.0, vol=0.9, half=0.02, rate=0.04, strikes=None, expiry=EXPIRY, root="VIX") -> pd.DataFrame:
  strikes = np.arange(12.0, 41.0, 1.0) if strikes is None else np.asarray(strikes, dtype=float)
  t = (expiry - ASOF).days/365.0
  rows = []
  for right, sign in (("C", 1.0), ("P", -1.0)):
    px = np.round(black76.price(forward, strikes, t, vol, np.exp(-rate*t), sign), 4)
    rows.append(pd.DataFrame({"symbol": [f"{root}{expiry:%y%m%d}{right}{round(k*1000):08d}" for k in strikes], "root": root, "expiry": expiry,
                              "right": right, "strike": strikes, "bid": np.maximum(px-half, 0.0), "ask": px+half, "bid_size": 10.0, "ask_size": 10.0,
                              "volume": 1.0, "open_interest": 100.0}))
  return pd.concat(rows, ignore_index=True)

def bump(chain, right, strike, bid=None, ask=None):
  hit = (chain.right == right) & (chain.strike == strike)
  assert hit.sum() == 1
  if bid is not None: chain.loc[hit, "bid"] = bid
  if ask is not None: chain.loc[hit, "ask"] = ask
  return chain

class TestBlack76(unittest.TestCase):
  def test_known_value(self):
    self.assertAlmostEqual(float(black76.price(100.0, 100.0, 1.0, 0.2, 1.0, 1.0)), 7.96557, places=4)
    self.assertAlmostEqual(float(black76.price(100.0, 100.0, 1.0, 0.2, 1.0, -1.0)), 7.96557, places=4)
  def test_put_call_parity(self):
    f, k, t, df = 21.3, np.array([10.0, 18.0, 21.3, 30.0, 80.0]), 0.2, 0.99
    for vol in (0.3, 0.9, 2.5):
      np.testing.assert_allclose(black76.price(f, k, t, vol, df, 1.0) - black76.price(f, k, t, vol, df, -1.0), df*(f-k), atol=1e-12)
  def test_degenerate_inputs_give_discounted_intrinsic(self):
    for t, vol in ((0.0, 0.9), (0.5, 0.0)):
      np.testing.assert_allclose(black76.price(20.0, np.array([15.0, 25.0]), t, vol, 0.98, 1.0), [4.9, 0.0])
      np.testing.assert_allclose(black76.price(20.0, np.array([15.0, 25.0]), t, vol, 0.98, -1.0), [0.0, 4.9])
  def test_implied_vol_round_trip(self):
    f, k, t, df = 20.0, np.array([14.0, 18.0, 20.0, 26.0, 45.0]), 0.12, 0.995
    for vol in (0.25, 0.8, 1.9):
      for sign in (1.0, -1.0):
        ok = black76.vega(f, k, t, vol, df) > 1e-6
        np.testing.assert_allclose(black76.implied_vol(black76.price(f, k, t, vol, df, sign), f, k, t, df, sign)[ok], vol, atol=1e-6)
  def test_implied_vol_is_nan_outside_the_bounds(self):
    self.assertTrue(np.isnan(black76.implied_vol(4.0, 20.0, 15.0, 0.1, 1.0, 1.0)))
    self.assertTrue(np.isnan(black76.implied_vol(21.0, 20.0, 15.0, 0.1, 1.0, 1.0)))
    self.assertTrue(np.isnan(black76.implied_vol(1.0, 20.0, 20.0, 0.0, 1.0, 1.0)))
  def test_delta_and_vega_match_finite_differences(self):
    f, k, t, vol, df, h = 20.0, 22.0, 0.3, 0.9, 0.99, 1e-5
    for sign in (1.0, -1.0):
      self.assertAlmostEqual(float(black76.delta(f, k, t, vol, df, sign)),
                             float((black76.price(f+h, k, t, vol, df, sign) - black76.price(f-h, k, t, vol, df, sign))/(2*h)), places=6)
    self.assertAlmostEqual(float(black76.vega(f, k, t, vol, df)),
                           float((black76.price(f, k, t, vol+h, df, 1.0) - black76.price(f, k, t, vol-h, df, 1.0))/(2*h)), places=6)

class TestChain(unittest.TestCase):
  def test_symbol(self):
    self.assertEqual(parse_symbol("VIX261216C00010000"), ("VIX", pd.Timestamp("2026-12-16"), "C", 10.0))
    self.assertEqual(parse_symbol("VIXW270106P00017500"), ("VIXW", pd.Timestamp("2027-01-06"), "P", 17.5))
    for bad in ("VIX261216X00010000", "VIX2612C00010000", ""):
      with self.assertRaises(DataError): parse_symbol(bad)
  def test_cboe_json(self):
    quotes = [{"option": "VIX270120P00019000", "bid": 0.9, "ask": 0.95, "bid_size": 5, "ask_size": 7, "volume": 3, "open_interest": 40},
              {"option": "VIX270120C00019000", "bid": 2.6, "ask": 2.7}]
    doc = {"timestamp": "2026-12-10 01:04:55", "symbol": "_VIX",
           "data": {"current_price": 20.73, "last_trade_time": "2026-12-09T16:15:01", "options": quotes}}
    p = pathlib.Path(tempfile.mkdtemp())/"chain.json"
    p.write_text(json.dumps(doc))
    chain, meta = load_chain(p)
    self.assertEqual((meta["asof"], meta["spot"], len(chain)), (ASOF, 20.73, 2))
    self.assertEqual(list(chain.right), ["C", "P"])
    self.assertTrue(np.isnan(chain.bid_size[0]))
    p.write_text(json.dumps({"data": []}))
    with self.assertRaises(DataError): load_cboe_json(p)
    doc["data"]["options"].append(doc["data"]["options"][0])
    p.write_text(json.dumps(doc))
    with self.assertRaises(DataError): load_cboe_json(p)
  def test_csv(self):
    p = pathlib.Path(tempfile.mkdtemp())/"chain.csv"
    flat_chain()[["expiry", "right", "strike", "bid", "ask"]].assign(right=lambda d: d.right.map({"C": "call", "P": "put"})).to_csv(p, index=False)
    chain, meta = load_csv(p)
    self.assertEqual((len(chain), set(chain.right), set(chain.root), meta["asof"]), (58, {"C", "P"}, {"VIX"}, None))
    self.assertEqual(parse_symbol(chain.symbol[0])[1], EXPIRY)
    pd.DataFrame({"expiry": ["2027-01-20"], "strike": [20]}).to_csv(p, index=False)
    with self.assertRaises(DataError): load_csv(p)

class TestScanner(unittest.TestCase):
  @classmethod
  def setUpClass(cls): cls.cfg = make_config(tempfile.mkdtemp())
  def kinds(self, chain): return sorted({f["kind"] for f in arbitrage(prepare(chain, self.cfg, ASOF), self.cfg) if f["net"] > 0})

  def test_quote_filters(self):
    c = flat_chain()
    bump(c, "C", 20.0, bid=1.0, ask=1.0)
    bump(c, "C", 21.0, bid=0.0)
    bump(c, "C", 22.0, bid=0.5, ask=1.5)
    near = flat_chain(expiry=pd.Timestamp("2026-12-11"))
    q = prepare(pd.concat([c, near], ignore_index=True), self.cfg, ASOF)
    def reason(k): return q[(q.right == "C") & (q.strike == k) & (q.expiry == EXPIRY)].reject.iloc[0]
    self.assertEqual((reason(20.0), reason(21.0), reason(22.0), reason(23.0)), ("crossed or locked", "bid below minimum", "spread too wide", ""))
    self.assertTrue((q[q.expiry != EXPIRY].reject == "near expiry").all())
    self.assertEqual(len(q), len(c)+len(near))
  def test_clean_chain_has_no_findings(self):
    self.assertEqual(self.kinds(flat_chain()), [])
    sc = scan(self.cfg, flat_chain(), ASOF)
    self.assertEqual(len(sc.findings), 0)
  def test_forward_is_recovered_from_parity(self):
    for fwd in (16.3, 20.0, 31.7):
      f = forwards(prepare(flat_chain(forward=fwd), self.cfg, ASOF))
      self.assertAlmostEqual(f.forward[0], fwd, delta=0.01)
      self.assertLess(f.lo[0], fwd)
      self.assertGreater(f.hi[0], fwd)
  def test_futures_settle_is_attached_to_monthly_expiries_only(self):
    chain = pd.concat([flat_chain(), flat_chain(expiry=pd.Timestamp("2026-12-30"), root="VIXW")], ignore_index=True)
    f = forwards(prepare(chain, self.cfg, ASOF), pd.Series({EXPIRY: 20.4, pd.Timestamp("2026-12-30"): 99.0})).set_index("root")
    self.assertAlmostEqual(f.basis["VIX"], f.forward["VIX"] - 20.4)
    self.assertTrue(np.isnan(f.future["VIXW"]))
  def test_planted_vertical(self):
    c = flat_chain()
    ask24 = c[(c.right == "C") & (c.strike == 24.0)].ask.iloc[0]
    found = [f for f in arbitrage(prepare(bump(c, "C", 25.0, bid=ask24+0.10, ask=ask24+0.14), self.cfg, ASOF), self.cfg) if f["kind"] == "vertical"]
    best = max(found, key=lambda f: f["edge"])
    self.assertIn("sell 25C", best["legs"])
    hit = next(f for f in found if f["legs"] == "buy 24C, sell 25C")
    self.assertAlmostEqual(hit["edge"], 0.10, places=6)
    self.assertAlmostEqual(hit["net"], 0.10*100 - 2*0.65, places=6)
    self.assertFalse(hit["needs_margin"])
  def test_planted_put_vertical(self):
    c = flat_chain()
    ask20 = c[(c.right == "P") & (c.strike == 20.0)].ask.iloc[0]
    q = prepare(bump(c, "P", 19.0, bid=ask20+0.05, ask=ask20+0.09), self.cfg, ASOF)
    found = [f["legs"] for f in arbitrage(q, self.cfg) if f["kind"] == "vertical"]
    self.assertIn("buy 20P, sell 19P", found)
  def test_planted_butterfly(self):
    c = flat_chain()
    px = c[c.right == "C"].set_index("strike").ask
    found = [f for f in arbitrage(prepare(bump(c, "C", 26.0, bid=(px[25.0]+px[27.0])/2 + 0.05, ask=(px[25.0]+px[27.0])/2 + 0.09), self.cfg, ASOF),
                                  self.cfg) if f["kind"] == "butterfly"]
    hit = next(f for f in found if f["legs"] == "buy 25C, sell 2x 26C, buy 27C")
    self.assertAlmostEqual(hit["edge"], 0.10, places=6)
    self.assertAlmostEqual(hit["fees"], 4*0.65)
  def test_planted_box(self):
    c = flat_chain()
    p = c[(c.right == "P") & (c.strike == 30.0)]
    self.assertIn("box", self.kinds(bump(c, "P", 30.0, bid=p.bid.iloc[0]-0.30, ask=p.ask.iloc[0]-0.30)))
  def test_planted_vertical_width_break(self):
    c = flat_chain()
    c25 = c[(c.right == "C") & (c.strike == 25.0)]
    q = prepare(bump(c, "C", 24.0, bid=c25.ask.iloc[0]+1.05, ask=c25.ask.iloc[0]+1.09), self.cfg, ASOF)
    found = [f for f in arbitrage(q, self.cfg) if f["kind"] == "vertical-width"]
    self.assertTrue(any(f["legs"] == "sell 24C, buy 25C" and f["needs_margin"] for f in found))
  def test_unusable_quotes_never_make_findings(self):
    c = flat_chain()
    ask24 = c[(c.right == "C") & (c.strike == 24.0)].ask.iloc[0]
    self.assertEqual(self.kinds(bump(c, "C", 25.0, bid=ask24+0.10, ask=ask24+0.10)), [])
  def test_expiries_are_never_compared(self):
    near, far = flat_chain(forward=30.0, expiry=pd.Timestamp("2026-12-30")), flat_chain(forward=18.0, expiry=pd.Timestamp("2027-03-17"))
    self.assertEqual(self.kinds(pd.concat([near, far], ignore_index=True)), [])

  def test_smile_flags_only_quotes_clear_of_the_fit(self):
    q = prepare(flat_chain(), self.cfg, ASOF)
    sm = smile(q, forwards(q))
    self.assertEqual(len(smile_findings(sm, self.cfg)), 0)
    np.testing.assert_allclose(sm.iv_fit.to_numpy(), 0.9, atol=0.02)
    c = flat_chain()
    row = c[(c.right == "C") & (c.strike == 30.0)]
    q = prepare(bump(c, "C", 30.0, bid=row.bid.iloc[0]*0.7, ask=row.bid.iloc[0]*0.7 + 0.04), self.cfg, ASOF)
    found = smile_findings(smile(q, forwards(q)), self.cfg)
    self.assertEqual([(f["kind"], f["legs"].split(" at ")[0]) for f in found], [("smile-cheap", "buy 30C")])
    self.assertFalse(found[0]["needs_margin"])
  def test_put_spreads_respect_the_budget(self):
    q = prepare(flat_chain(strikes=np.arange(12.0, 41.0, 0.5)), self.cfg, ASOF)
    sp = put_spreads(q, forwards(q), self.cfg)
    self.assertGreater(len(sp), 0)
    self.assertTrue((sp.debit > 0).all() and (sp.cost <= 50.0 + 1e-6).all())
    self.assertTrue((sp.k_short < sp.k_long).all() and ((sp.k_long - sp.forward).abs() <= 2.0).all())
    np.testing.assert_allclose(sp.breakeven, sp.k_long - sp.debit)
    np.testing.assert_allclose(sp.fees, 2.60)
    one = sp.iloc[0]
    puts = q[q.right == "P"].set_index("strike")
    self.assertAlmostEqual(one.debit, puts.ask[one.k_long] - puts.bid[one.k_short])
  def test_spread_history_by_hand(self):
    trades = pd.DataFrame({"signal_date": [pd.Timestamp("2018-03-01")]*2, "entry": [40.0, 40.0], "exit": [30.0, 44.0], "ret": [0.25, -0.1],
                           "final_settle": [36.0, np.nan], "expiry": [pd.Timestamp("2018-04-18")]*2, "exit_date": [pd.Timestamp("2018-04-18")]*2})
    h = spread_history(trades, 20.0, 19.0, 18.0, 0.9, self.cfg)
    # strikes scale by 40/20: long 38, short 36. with the future at 30 the spread is worth its full width, 2 points, or 1 point at today's scale
    self.assertAlmostEqual(h.breakeven_model[0], 1.0 - 4*0.65/100)
    self.assertAlmostEqual(h.breakeven_model[1], 0.0 - 4*0.65/100)
    self.assertAlmostEqual(h.breakeven_expiry[0], 1.0 - 2*0.65/100)
    self.assertTrue(np.isnan(h.breakeven_expiry[1]))
    spreads = pd.DataFrame({"forward": [20.0], "k_long": [19.0], "k_short": [18.0], "iv_long": [0.9], "debit": [0.40]})
    j = judge_spreads(spreads, trades, self.cfg)
    self.assertEqual((j.past_signals[0], j.share_profitable[0], j.share_profitable_expiry[0]), (2, 0.5, 1.0))
    self.assertAlmostEqual(j.mean_pnl[0], ((1.0-0.026-0.40) + (-0.026-0.40))/2*100)
    self.assertTrue(np.isnan(judge_spreads(spreads, trades.head(0), self.cfg).share_profitable[0]))
  def test_scan_warns_about_what_it_cannot_know(self):
    c = flat_chain().assign(bid_size=0.0, ask_size=0.0)
    sc = scan(self.cfg, c, ASOF)
    for needle in ("delayed", "no quote carries a size", "no past trades"): self.assertTrue(any(needle in w for w in sc.warnings))
    with self.assertRaises(DataError): scan(self.cfg, c, pd.Timestamp("2027-06-01"))

class TestStatus(unittest.TestCase):
  def test_states(self):
    import datetime
    cfg = make_config(tempfile.mkdtemp(), data__required_from=datetime.date(2018, 6, 1))
    n = 147
    for tail, state in (("U"*10, "idle"), ("S...", "armed"), ("SUU", "pending"), ("SUUU", "open")):
      vix, regime = np.full(n, 15.0), np.ones(n, dtype=int)
      for i, ch in enumerate(tail, n-len(tail)): vix[i], regime[i] = (40.0, -1) if ch == "S" else (15.0, 1 if ch == "U" else 0)
      fut, v = synth("2018-06-01", "2018-12-31", vix, regime)
      st = status(cfg, make_spec(cfg), fut, v)
      self.assertEqual((st.state, st.asof), (state, pd.Timestamp("2018-12-31")))
      if state == "armed": self.assertEqual((st.armed_on, st.arm_sessions_left), (pd.Timestamp("2018-12-26"), 57))
      if state in ("pending", "open"):
        self.assertEqual((st.signal_date, st.contract), (pd.Timestamp("2018-12-31") if state == "pending" else pd.Timestamp("2018-12-28"), "G19"))
        self.assertGreaterEqual((st.contract_expiry - pd.Timestamp("2018-12-31")).days, 35)
    with self.assertRaises(ValueError): status(cfg, make_spec(cfg, "premium_sign"), fut, v)

if __name__ == "__main__":
  unittest.main()
