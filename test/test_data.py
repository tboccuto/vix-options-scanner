import unittest, tempfile, datetime, json
import numpy as np, pandas as pd
from vixscan import fetch as fetch_mod
from vixscan.clean import clean, load, parse_futures_file, find_bad_prints
from vixscan.config import parse_config, load_config
from vixscan.curve import build_curve
from vixscan.fetch import fetch, verify_raw, read_manifest
from vixscan.helpers import DataError, sha256
from vixscan.sessions import vx_expiry, third_friday, sessions_until
from vixscan.strategies import REGISTRY, load_spec, parse_spec, spec_names
from test.helpers import REPO, CAL, make_config, synth, raw_files, write_raw, futures_csv, futures_name

D = datetime.date

class TestExpiryRule(unittest.TestCase):
  def test_third_friday(self):
    self.assertEqual(third_friday(2020, 4), D(2020, 4, 17))
    self.assertEqual(third_friday(2024, 3), D(2024, 3, 15))
    self.assertEqual(third_friday(2019, 2), D(2019, 2, 15))
  def test_regular_wednesdays(self):
    for (y, m), want in {(2020, 3): "2020-03-18", (2008, 11): "2008-11-19", (2018, 2): "2018-02-14", (2026, 12): "2026-12-16",
                         (2013, 12): "2013-12-18"}.items():
      self.assertEqual(vx_expiry(y, m, CAL), pd.Timestamp(want))
  # every one of these was the last row of the matching Cboe contract file
  def test_holiday_shifted_settlements(self):
    for (y, m), want in {(2008, 2): "2008-02-19", (2014, 3): "2014-03-18", (2019, 3): "2019-03-19", (2022, 3): "2022-03-15", (2024, 6): "2024-06-18",
                         (2025, 3): "2025-03-18"}.items():
      self.assertEqual(vx_expiry(y, m, CAL), pd.Timestamp(want))
      self.assertEqual(vx_expiry(y, m, CAL).weekday(), 1)
  def test_sessions_until_skips_holidays(self):
    self.assertEqual(sessions_until(CAL, pd.DatetimeIndex(["2020-01-14", "2020-01-17"]), pd.DatetimeIndex(["2020-01-22", "2020-01-22"])).tolist(),
                     [5, 2])
    with self.assertRaises(ValueError): sessions_until(CAL, pd.DatetimeIndex(["2020-01-18"]), pd.DatetimeIndex(["2020-01-22"]))

class TestCurve(unittest.TestCase):
  def setUp(self): self.cfg = make_config(tempfile.mkdtemp(), data__required_from=D(2018, 6, 1))
  def curve(self, start, end, vix=15.0, regime=1):
    fut, v = synth(start, end, vix, regime)
    return build_curve(self.cfg, fut, v), fut, v

  # MLK day sits inside the last five sessions of F20, so the roll comes a weekday earlier than a plain count of weekdays gives
  def test_roll_around_a_holiday(self):
    c, _, _ = self.curve("2018-06-01", "2020-03-31")
    at = c.set_index("date")
    self.assertEqual((at.f1["2020-01-14"], at.f2["2020-01-14"], at.f1_sessions["2020-01-14"]), ("F20", "G20", 5))
    self.assertEqual((at.f1["2020-01-15"], at.f2["2020-01-15"]), ("G20", "H20"))
  def test_roll_before_a_tuesday_settlement(self):
    c, _, _ = self.curve("2018-06-01", "2019-06-28")
    at = c.set_index("date")
    self.assertEqual(at.f1_expiry["2019-03-12"], pd.Timestamp("2019-03-19"))
    self.assertEqual((at.f1["2019-03-12"], at.f1["2019-03-13"], at.f2["2019-03-13"]), ("H19", "J19", "K19"))
  def test_f1_always_has_five_sessions_and_f2_follows(self):
    c, _, _ = self.curve("2018-06-01", "2020-03-31")
    self.assertGreaterEqual(c.f1_sessions.min(), 5)
    self.assertTrue((c.f2_expiry > c.f1_expiry).all())
    self.assertTrue(((c.f2_expiry - c.f1_expiry).dt.days <= 35).all())
  def test_labels(self):
    up, _, _ = self.curve("2018-06-01", "2018-12-31", regime=1)
    self.assertTrue(up.upward.all() and not up.inverted.any())
    inv, _, _ = self.curve("2018-06-01", "2018-12-31", regime=-1)
    self.assertTrue(inv.inverted.all() and not inv.upward.any())
    flat, _, _ = self.curve("2018-06-01", "2018-12-31", regime=0)
    self.assertTrue(not flat.inverted.any() and not flat.upward.any())
  def test_missing_f1_or_f2_settle_fails_loudly(self):
    fut, v = synth("2018-06-01", "2018-12-31", 15.0, 1)
    for contract in ("V18", "X18"):
      with self.assertRaises(DataError) as e: build_curve(self.cfg, fut[~((fut.contract == contract) & (fut.date == "2018-10-03"))], v)
      self.assertIn("2018-10-03", str(e.exception))
  def test_missing_vix_session_fails_loudly(self):
    fut, v = synth("2018-06-01", "2018-12-31", 15.0, 1)
    with self.assertRaises(DataError): build_curve(self.cfg, fut, v[v.date != "2018-10-03"])
  def test_curve_rows_do_not_depend_on_later_data(self):
    rng = np.random.default_rng(0)
    n = len(CAL[(CAL >= "2018-06-01") & (CAL <= "2019-06-28")])
    vix, regime = 15 + rng.random(n)*20, rng.choice([-1, 0, 1], size=n)
    a, _, _ = self.curve("2018-06-01", "2019-06-28", vix, regime)
    for t in (50, 130, 200):
      vix2, regime2 = vix.copy(), regime.copy()
      vix2[t+1:], regime2[t+1:] = 15 + rng.random(n-t-1)*20, rng.choice([-1, 0, 1], size=n-t-1)
      b, _, _ = self.curve("2018-06-01", "2019-06-28", vix2, regime2)
      pd.testing.assert_frame_equal(a.iloc[:t+1], b.iloc[:t+1])

class TestClean(unittest.TestCase):
  def setUp(self):
    self.cfg = make_config(tempfile.mkdtemp(), data__required_from=D(2018, 6, 1), data__bad_prints=[], data__futures_only_sessions=[])
    self.fut, self.vix = synth("2018-06-01", "2019-03-29", 15.0, 1)
  def run_clean(self, cfg=None, fut=None, vix=None, **kw):
    cfg = cfg or self.cfg
    write_raw(cfg, raw_files(self.fut if fut is None else fut, self.vix if vix is None else vix, **kw))
    return clean(cfg)

  def test_round_trip(self):
    q = self.run_clean()
    got = load(self.cfg, "futures")
    want = self.fut.sort_values(["date", "expiry"]).reset_index(drop=True)
    self.assertEqual(len(got), len(want))
    np.testing.assert_allclose(got.sort_values(["date", "expiry"]).settle.to_numpy(), want.settle.to_numpy(), atol=1e-4)
    self.assertEqual(list(got.sort_values(["date", "expiry"]).contract), list(want.contract))
    self.assertEqual(int(got.is_final.sum()), int(want.is_final.sum()))
    self.assertEqual(q["futures"]["session_gaps"], {})
  def test_modified_raw_file_is_refused(self):
    self.run_clean()
    name = next(p.name for p in self.cfg.raw.glob("VX_*.csv"))
    (self.cfg.raw/name).write_bytes((self.cfg.raw/name).read_bytes().replace(b"16.", b"17.", 1))
    with self.assertRaises(DataError): clean(self.cfg)
  def test_missing_vix_session_fails(self):
    with self.assertRaises(DataError): self.run_clean(vix=self.vix[self.vix.date != "2018-09-04"])
  def test_missing_vix_session_before_the_futures_passes_only_when_listed(self):
    gap, vix = D(2017, 9, 5), self.vix[self.vix.date != "2017-09-05"]
    with self.assertRaises(DataError) as e: self.run_clean(vix=vix)
    self.assertIn("2017, 9, 5", str(e.exception))
    listed = make_config(tempfile.mkdtemp(), data__required_from=D(2018, 6, 1), data__bad_prints=[], data__futures_only_sessions=[],
                         data__vix_missing_sessions=[gap])
    self.assertEqual(self.run_clean(listed, vix=vix)["vix"]["listed_missing_sessions"], 1)
    self.assertNotIn(pd.Timestamp(gap), set(load(listed, "vix").date))
    with self.assertRaises(DataError): self.run_clean(listed)
  def test_too_little_vix_history_fails(self):
    self.assertEqual(self.run_clean()["vix"]["rows"], len(self.vix))
    short = make_config(tempfile.mkdtemp(), data__required_from=D(2018, 6, 1), data__bad_prints=[], data__futures_only_sessions=[],
                        data__min_vix_history=301)
    with self.assertRaises(DataError): self.run_clean(short)
  def test_vix_rows_on_holidays_are_dropped(self):
    extra = pd.DataFrame({"date": [pd.Timestamp("2018-12-25")], "open": [15.0], "high": [15.0], "low": [15.0], "close": [15.0]})
    q = self.run_clean(vix=pd.concat([self.vix, extra]).sort_values("date"))
    self.assertEqual(q["vix"]["off_calendar_rows_dropped"], 1)
    self.assertNotIn(pd.Timestamp("2018-12-25"), set(load(self.cfg, "vix").date))
  def test_futures_row_on_a_closed_day_fails_unless_listed(self):
    holiday = self.fut[self.fut.date == "2018-12-04"].assign(date=pd.Timestamp("2018-12-05"))
    fut = pd.concat([self.fut, holiday]).sort_values(["date", "expiry"])
    with self.assertRaises(DataError): self.run_clean(fut=fut)
    cfg = make_config(tempfile.mkdtemp(), data__required_from=D(2018, 6, 1), data__bad_prints=[], data__futures_only_sessions=[D(2018, 12, 5)])
    self.assertEqual(self.run_clean(cfg, fut=fut)["futures"]["futures_only_session_rows_dropped"], len(holiday))
  def test_spike_and_revert_print_fails_until_listed(self):
    fut = self.fut.copy()
    hit = (fut.contract == "Z18") & (fut.date == "2018-08-15")
    fut.loc[hit, "settle"] = 1.0
    with self.assertRaises(DataError) as e: self.run_clean(fut=fut)
    self.assertIn("Z18", str(e.exception))
    name = futures_name(fut[fut.contract == "Z18"], False)
    cfg = make_config(tempfile.mkdtemp(), data__required_from=D(2018, 6, 1), data__bad_prints=[f"{name}@2018-08-15"], data__futures_only_sessions=[])
    q = self.run_clean(cfg, fut=fut)
    self.assertEqual(q["futures"]["session_gaps"], {"Z18": {"n": 1, "first": "2018-08-15", "last": "2018-08-15"}})
  def test_real_two_day_spike_is_not_called_a_bad_print(self):
    fut = self.fut.copy()
    for d, px in (("2018-08-15", 35.0), ("2018-08-16", 30.0), ("2018-08-17", 24.0)): fut.loc[(fut.contract == "V18") & (fut.date == d), "settle"] = px
    vix = self.vix.set_index("date").close
    self.assertEqual(len(find_bad_prints(fut, vix)), 0)
  def test_wrong_price_scale_is_caught(self):
    fut = self.fut.copy()
    fut.loc[fut.contract == "H19", "settle"] *= 10
    with self.assertRaises(DataError): self.run_clean(fut=fut)
  def test_stale_bad_print_entry_fails(self):
    cfg = make_config(tempfile.mkdtemp(), data__required_from=D(2018, 6, 1), data__bad_prints=["VX_2018-12-19.csv@2018-12-25"],
                      data__futures_only_sessions=[])
    with self.assertRaises(DataError): self.run_clean(cfg)
  def test_missing_contract_month_fails(self):
    with self.assertRaises(DataError) as e: self.run_clean(fut=self.fut[self.fut.contract != "X18"])
    self.assertIn("X18", str(e.exception))
  def test_expired_contract_without_final_row_fails(self):
    with self.assertRaises(DataError): self.run_clean(fut=self.fut[~((self.fut.contract == "X18") & self.fut.is_final)])
  def test_unsettled_rows_are_dropped_not_filled(self):
    fut = self.fut.copy()
    fut.loc[(fut.contract == "M19") & (fut.date == "2018-11-14"), "settle"] = 0.0
    q = self.run_clean(fut=fut)
    self.assertEqual(q["futures"]["unsettled_rows_dropped"], 1)
    self.assertEqual(q["futures"]["session_gaps"]["M19"]["n"], 1)

  def test_archive_format_and_ten_times_scale(self):
    cfg = make_config(tempfile.mkdtemp(), data__bad_prints=[], data__futures_only_sessions=[])
    fut, vix = synth("2007-01-03", "2007-08-31", 15.0, 1)
    write_raw(cfg, raw_files(fut, vix, archive=True, scale=10.0, trailing_comma=True,
                             preamble="CFE data is compiled for the convenience of site visitors"))
    q = clean(cfg)
    got, want = load(cfg, "futures").sort_values(["date", "expiry"]), fut.sort_values(["date", "expiry"])
    np.testing.assert_allclose(got.settle.to_numpy(), want.settle.to_numpy(), atol=1e-3)
    self.assertEqual(q["futures"]["rows_rescaled"], int((fut.date < "2007-03-26").sum()))
  def test_vix_history_too_short_for_the_median_fails(self):
    with self.assertRaises(DataError): self.run_clean(vix=self.vix.iloc[100:])
  def test_archive_rows_before_the_rescale_are_divided(self):
    fut, _ = synth("2007-01-03", "2007-08-31", 15.0, 1)
    g = fut[fut.contract == "M07"]
    df = parse_futures_file("CFE_M07_VX.csv", futures_csv(g, True, scale=10.0, trailing_comma=True, preamble="disclaimer line").decode())
    self.assertEqual((df.year[0], df.month[0], len(df)), (2007, 6, len(g)))
    before = df[df.date < "2007-03-26"]
    np.testing.assert_allclose(before.settle.to_numpy(), 10*g[g.date < "2007-03-26"].settle.to_numpy(), atol=1e-3)
    np.testing.assert_allclose(df[df.date >= "2007-03-26"].settle.to_numpy(), g[g.date >= "2007-03-26"].settle.to_numpy(), atol=1e-3)
  def test_archive_and_listed_files_merge_and_must_agree(self):
    cfg = make_config(tempfile.mkdtemp(), data__required_from=D(2018, 6, 1), data__bad_prints=[], data__futures_only_sessions=[])
    files = raw_files(self.fut, self.vix)
    z = self.fut[self.fut.contract == "Z18"]
    files["CFE_Z18_VX.csv"] = futures_csv(z, True)
    write_raw(cfg, files)
    self.assertEqual(clean(cfg)["futures"]["overlap_rows_agreeing"], len(z))
    files["CFE_Z18_VX.csv"] = futures_csv(z.assign(settle=z.settle + 0.5), True)
    write_raw(cfg, files)
    with self.assertRaises(DataError): clean(cfg)

class TestParser(unittest.TestCase):
  HEAD = "Trade Date,Futures,Open,High,Low,Close,Settle,Change,Total Volume,EFP,Open Interest\n"
  def test_blank_lines_and_mixed_dates(self):
    body = "3/26/2004,K (May 04),212.4,212.5,202.7,202.7,203.2,0,216,0,144\n\n3/29/2004,K (May 04),199,199.9,197.5,197.7,198,0,52,0,113,\n"
    df = parse_futures_file("CFE_K04_VX.csv", self.HEAD + body)
    self.assertEqual(list(df.date), [pd.Timestamp("2004-03-26"), pd.Timestamp("2004-03-29")])
    self.assertEqual(list(df.settle), [203.2, 198.0])
  def test_rejects_wrong_shape(self):
    for body in ("3/26/2004,K (May 04),1,2,3\n", "", "3/26/2004,K (May 04),a,1,1,1,1,0,1,0,1\n", "not a date,K (May 04),1,1,1,1,1,0,1,0,1\n",
                 "3/29/2004,K (May 04),1,1,1,1,1,0,1,0,1\n3/26/2004,K (May 04),1,1,1,1,1,0,1,0,1\n", "3/26/2004,M (Jun 04),1,1,1,1,1,0,1,0,1\n",
                 "3/26/2004,K (Jun 04),1,1,1,1,1,0,1,0,1\n"):
      with self.assertRaises(DataError): parse_futures_file("CFE_K04_VX.csv", self.HEAD + body)
    with self.assertRaises(DataError): parse_futures_file("CFE_K04_VX.csv", "<html>blocked</html>")
    with self.assertRaises(DataError): parse_futures_file("VX_2020-04-15.csv", self.HEAD + "2020-03-02,H (Mar 2020),1,1,1,1,1,0,1,0,1\n")

class TestFetch(unittest.TestCase):
  def setUp(self):
    self.cfg = make_config(tempfile.mkdtemp())
    self.fut, self.vix = synth("2026-06-01", "2026-12-08", 15.0, 1)
    listed = self.fut.groupby("contract").expiry.first()
    rows = [{"futures_root": "VX", "duration_type": "M", "expire_date": f"{e:%Y-%m-%d}", "path": f"data/VX_{e:%Y-%m-%d}.csv"} for e in listed]
    self.listing = {"2026": [r for r in rows if r["expire_date"].startswith("2026")]
                    + [{"futures_root": "VX", "duration_type": "W", "expire_date": "2026-12-09", "path": "data/VX_2026-12-09.csv"}]}
    self.web = {fetch_mod.VIX_URL: b"DATE,OPEN,HIGH,LOW,CLOSE\n01/02/1990,17.24,17.24,17.24,17.24\n",
                fetch_mod.LIST_URL: json.dumps(self.listing).encode()}
    for c, g in self.fut.groupby("contract"):
      if g.expiry.iloc[0].year == 2026: self.web[f"{fetch_mod.CDN}/data/VX_{g.expiry.iloc[0]:%Y-%m-%d}.csv"] = futures_csv(g, False)
    self.calls = []
    self._real = fetch_mod.http_get
    def fake(url, missing=(404,), **kw):
      self.calls.append(url)
      if "archive" in url:
        required = any(f"{y:02d}_VX" in url for y in range(7, 14))
        return fetch_mod.FUTURES_HEADER + b"\n01/03/2007,F (Jan 07),1,1,1,1,1,0,1,0,1\n" if required else None
      return self.web.get(url)
    fetch_mod.http_get = fake
  def tearDown(self): fetch_mod.http_get = self._real
  def run_fetch(self, **kw): return fetch(self.cfg, spy=False, pause=0, today=D(2026, 12, 9), **kw)

  def test_files_are_saved_byte_for_byte_with_hash_and_date(self):
    m = self.run_fetch()
    verify_raw(self.cfg)
    for name, meta in m.items():
      self.assertEqual(meta["sha256"], sha256((self.cfg.raw/name).read_bytes()))
      self.assertTrue(meta["downloaded_at"].endswith("Z"))
    self.assertEqual((self.cfg.raw/"VIX_History.csv").read_bytes(), self.web[fetch_mod.VIX_URL])
    self.assertFalse(any("2026-12-09" in n for n in m), "weekly contracts must not be fetched")
  def test_second_run_downloads_nothing(self):
    self.run_fetch()
    self.calls.clear()
    self.run_fetch()
    self.assertEqual([u for u in self.calls if "archive" not in u], [])
  def test_refresh_keeps_the_old_copy_of_a_changed_file(self):
    old = self.run_fetch()["VIX_History.csv"]
    self.web[fetch_mod.VIX_URL] += b"01/03/1990,18.19,18.19,18.19,18.19\n"
    new = self.run_fetch(refresh=True)["VIX_History.csv"]
    self.assertNotEqual(old["sha256"], new["sha256"])
    self.assertEqual(new["history"], [{"sha256": old["sha256"], "downloaded_at": old["downloaded_at"]}])
    self.assertEqual(sha256((self.cfg.raw/"_superseded"/f"{old['sha256'][:12]}_VIX_History.csv").read_bytes()), old["sha256"])
  def test_block_page_is_not_stored(self):
    self.web[fetch_mod.VIX_URL] = b"<!DOCTYPE html><title>Attention Required! | Cloudflare</title>"
    with self.assertRaises(DataError): self.run_fetch()
    self.assertFalse((self.cfg.raw/"VIX_History.csv").exists())
  def test_missing_required_file_fails(self):
    del self.web[next(u for u in self.web if "VX_2026-09" in u)]
    with self.assertRaises(DataError): self.run_fetch()
  def test_verify_needs_a_manifest(self):
    with self.assertRaises(DataError): verify_raw(self.cfg)
    self.assertEqual(read_manifest(self.cfg), {})

class TestConfig(unittest.TestCase):
  def doc(self):
    import yaml
    return yaml.safe_load((REPO/"config.yaml").read_text())
  def test_repo_config_matches_the_spec(self):
    cfg = load_config(REPO/"config.yaml")
    p = load_spec(cfg, "post_spike").params
    self.assertEqual((p.vix_level, p.median_mult, p.median_window, p.arm_expiry_sessions, p.upward_closes, p.max_hold_sessions),
                     (25.0, 1.5, 252, 60, 2, 15))
    self.assertEqual((cfg.trade.min_calendar_days, cfg.trade.multiplier, cfg.trade.tick, cfg.curve.f1_min_sessions), (35, 100.0, 0.05, 5))
    self.assertEqual((cfg.costs.round_trip, cfg.costs.stress_round_trip), (12.0, 24.0))
    self.assertEqual((cfg.period("dev").start, cfg.period("dev").end, cfg.holdout.start, cfg.holdout.end),
                     (D(2007, 1, 1), D(2014, 12, 31), D(2015, 1, 1), D(2026, 11, 30)))
    spec = load_spec(cfg, "post_spike")
    self.assertEqual((cfg.evaluate.n_random, cfg.evaluate.min_trades, spec.min_positive_grid, len(spec.grid_points())), (10000, 15, 22, 27))
    self.assertEqual(spec.grid_points()[13], {"vix_level": 25.0, "upward_closes": 2, "max_hold_sessions": 15})
    self.assertEqual(spec.grid_points()[13], spec.primary())
    self.assertEqual(cfg.options.max_debit, 50.0)
  def test_digest_tracks_content_not_location(self):
    a, b = parse_config(self.doc(), REPO), parse_config(self.doc(), REPO/"elsewhere")
    self.assertEqual(a.digest, b.digest)
    doc = self.doc()
    doc["costs"]["round_trip"] = 13.0
    self.assertNotEqual(parse_config(doc, REPO).digest, a.digest)
  def test_bad_configs_are_rejected(self):
    def broken(fn):
      doc = self.doc()
      fn(doc)
      with self.assertRaises(ValueError): parse_config(doc, REPO)
    broken(lambda d: d["trade"].pop("tick"))
    broken(lambda d: d["trade"].update(extra=1))
    broken(lambda d: d.update(extra={}))
    broken(lambda d: d.update(signal={"vix_level": 25.0}))
    broken(lambda d: d["evaluate"].update(n_random=2.5))
    broken(lambda d: d["evaluate"].update(n_random=True))
    broken(lambda d: d["costs"].update(round_trip="12"))
    broken(lambda d: d["periods"].update(holdout=[D(2014, 6, 1), D(2026, 11, 30)]))
    broken(lambda d: d["costs"].update(stress_round_trip=6.0))
    broken(lambda d: d["data"].update(bad_prints=["no-date"]))
    broken(lambda d: d["data"].update(min_vix_history=-1))

class TestSpec(unittest.TestCase):
  @classmethod
  def setUpClass(cls): cls.cfg = load_config(REPO/"config.yaml")
  def doc(self, name="post_spike"):
    import yaml
    return yaml.safe_load((REPO/"strategies"/f"{name}.yaml").read_text())
  def test_every_spec_file_names_a_registered_kind(self):
    self.assertEqual(spec_names(self.cfg), sorted(p.stem for p in (REPO/"strategies").glob("*.yaml")))
    for name in spec_names(self.cfg):
      spec = load_spec(self.cfg, name)
      self.assertIs(spec.strategy, REGISTRY[spec.kind])
      self.assertEqual(set(spec.grid) - set(spec.strategy.grid_axes), set())
      self.assertIn(spec.primary(), spec.grid_points())
    with self.assertRaises(ValueError): load_spec(self.cfg, "no_such_strategy")
  def test_digest_tracks_the_spec_and_the_shared_config(self):
    a = parse_spec("post_spike", self.doc(), self.cfg)
    self.assertEqual(a.digest, parse_spec("post_spike", self.doc(), self.cfg).digest)
    self.assertEqual(a.digest, parse_spec("renamed", self.doc(), self.cfg).digest)
    doc = self.doc()
    doc["params"]["median_mult"] = 1.6
    self.assertNotEqual(parse_spec("post_spike", doc, self.cfg).digest, a.digest)
    doc = self.doc()
    doc["grid"]["vix_level"] = [22.0, 25.0, 30.0, 35.0]
    self.assertNotEqual(parse_spec("post_spike", doc, self.cfg).digest, a.digest)
    import yaml
    shared = yaml.safe_load((REPO/"config.yaml").read_text())
    shared["costs"]["round_trip"] = 13.0
    self.assertNotEqual(parse_spec("post_spike", self.doc(), parse_config(shared, REPO)).digest, a.digest)
  def test_with_params_changes_only_what_is_asked(self):
    spec = load_spec(self.cfg, "post_spike")
    g = spec.with_params(vix_level=30.0, max_hold_sessions=20)
    self.assertEqual((g.params.vix_level, g.params.upward_closes, g.params.max_hold_sessions), (30.0, 2, 20))
    self.assertEqual((g.digest, spec.params.vix_level), (spec.digest, 25.0))
  def test_bad_specs_are_rejected(self):
    def broken(fn, name="post_spike"):
      doc = self.doc(name)
      fn(doc)
      with self.assertRaises(ValueError): parse_spec(name, doc, self.cfg)
    broken(lambda d: d.update(kind="no_such_kind"))
    broken(lambda d: d.pop("title"))
    broken(lambda d: d.update(title=" "))
    broken(lambda d: d.update(notes="extra"))
    broken(lambda d: d["params"].pop("vix_level"))
    broken(lambda d: d["params"].update(extra=1))
    broken(lambda d: d["params"].update(upward_closes=2.5))
    broken(lambda d: d["params"].update(upward_closes=True))
    broken(lambda d: d["params"].update(vix_level="25"))
    broken(lambda d: d["params"].update(median_window=253))
    broken(lambda d: d["grid"].update(vix_level=[22.0, 30.0]))
    broken(lambda d: d["grid"].update(vix_level=[22.0, 25.0, 25.0]))
    broken(lambda d: d["grid"].update(vix_level=25.0))
    broken(lambda d: d["grid"].update(median_mult=[1.5]))
    broken(lambda d: d["grid"].update(max_hold_sessions=[10, 15, 40]))
    broken(lambda d: d.update(min_positive_grid=28))
    broken(lambda d: d.update(min_positive_grid=0))
    broken(lambda d: d["params"].update(fit_end=D(2007, 1, 3)), "premium_sign")
    broken(lambda d: d["params"].update(fit_start=D(2004, 1, 2)), "premium_sign")
    broken(lambda d: d["params"].update(ar=0, ma=0), "premium_sign")
    broken(lambda d: d["params"].update(fit_end="2003-12-31"), "premium_sign")

if __name__ == "__main__":
  unittest.main()
