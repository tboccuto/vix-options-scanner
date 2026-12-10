from __future__ import annotations
import json, time, datetime, io
from dataclasses import dataclass
from vixscan.config import Config
from vixscan.helpers import MONTH_CODES, DataError, http_get, sha256, atomic_write, now_utc, log

CDN = "https://cdn.cboe.com"
VIX_URL = f"{CDN}/api/global/us_indices/daily_prices/VIX_History.csv"
LIST_URL = "https://www.cboe.com/us/futures/market_statistics/historical_data/product/list/VX/"
ARCHIVE_URL = CDN + "/resources/futures/archive/volume-and-price/CFE_{code}{yy:02d}_VX.csv"
FUTURES_HEADER = b"Trade Date,Futures,Open,High,Low,Close,Settle,Change,Total Volume,EFP,Open Interest"
# NOTE: per-contract files carry no settle before 2013-05-20, so 2013 expiries need the archive too. it thins out after Aug 2014
ARCHIVE_REQUIRED_TO, ARCHIVE_LAST_YEAR = 2013, 2015

# NOTE: the archive bucket answers 403, not 404, for a contract month that was never listed
@dataclass(frozen=True)
class Source: name:str; url:str; mutable:bool; optional:bool=False; missing:tuple[int, ...]=(404,) # noqa: E702

def read_manifest(cfg:Config) -> dict[str, dict]:
  return json.loads(p.read_text()) if (p:=cfg.raw/"manifest.json").exists() else {}

def _check_body(src:Source, body:bytes) -> None:
  head = body[:4096].lstrip(b"\xef\xbb\xbf")
  if src.name == "VIX_History.csv": ok = head.startswith(b"DATE,OPEN,HIGH,LOW,CLOSE")
  elif src.name == "VX_list.json": ok = head.startswith(b"{")
  else: ok = FUTURES_HEADER in head
  if not ok: raise DataError(f"{src.url} returned an unexpected body starting {head[:80]!r}")

# raw files are stored byte for byte, a changed body keeps the old copy under _superseded and is recorded in the manifest
def _store(cfg:Config, manifest:dict[str, dict], src:Source, body:bytes) -> bool:
  digest, prev = sha256(body), manifest.get(src.name)
  if prev is not None and prev["sha256"] == digest and (cfg.raw/src.name).exists(): return False
  if prev is not None and (old:=cfg.raw/src.name).exists():
    atomic_write(cfg.raw/"_superseded"/f"{prev['sha256'][:12]}_{src.name}", old.read_bytes())
    if not src.mutable: log(f"WARNING: {src.name} changed after expiry, {prev['sha256'][:12]} -> {digest[:12]}")
  atomic_write(cfg.raw/src.name, body)
  history = (prev.get("history", []) + [{k:prev[k] for k in ("sha256", "downloaded_at")}]) if prev is not None else []
  manifest[src.name] = {"url": src.url, "sha256": digest, "bytes": len(body), "downloaded_at": now_utc(), "history": history}
  return True

def _get(cfg:Config, manifest:dict[str, dict], src:Source, refresh:bool, pause:float) -> bool:
  if src.name in manifest and (cfg.raw/src.name).exists() and not (refresh and src.mutable): return True
  time.sleep(pause)
  if (body:=http_get(src.url, missing=src.missing)) is None:
    if src.optional: return False
    raise DataError(f"{src.url} is missing (HTTP 404)")
  _check_body(src, body)
  if _store(cfg, manifest, src, body): log(f"fetched {src.name} ({len(body)} bytes)", level=1)
  return True

def archive_sources(cfg:Config) -> list[Source]:
  return [Source(f"CFE_{c}{y%100:02d}_VX.csv", ARCHIVE_URL.format(code=c, yy=y%100), mutable=False,
                 optional=not cfg.data.required_from.year <= y <= ARCHIVE_REQUIRED_TO, missing=(403, 404))
          for y in range(cfg.data.futures_start_year, ARCHIVE_LAST_YEAR+1) for m,c in enumerate(MONTH_CODES, 1)]

def listed_sources(cfg:Config, today:datetime.date) -> list[Source]:
  listing = json.loads((cfg.raw/"VX_list.json").read_text())
  ret = []
  for year, items in sorted(listing.items()):
    for it in items:
      if it["futures_root"] != "VX" or it["duration_type"] != "M": continue
      exp = datetime.date.fromisoformat(it["expire_date"])
      ret.append(Source(f"VX_{exp.isoformat()}.csv", f"{CDN}/{it['path']}", mutable=exp >= today - datetime.timedelta(days=7), optional=exp > today))
  if not ret: raise DataError("the Cboe product list has no monthly VX contracts")
  return ret

def fetch_spy(cfg:Config, manifest:dict[str, dict], refresh:bool) -> bool:
  src = Source("SPY.csv", "yfinance:SPY", mutable=True)
  if src.name in manifest and (cfg.raw/src.name).exists() and not refresh: return True
  try: import yfinance
  except ImportError:
    log("yfinance is not installed, skipping SPY (pip install vixscan[spy])")
    return False
  df = yfinance.download("SPY", start=f"{cfg.data.futures_start_year}-01-01", auto_adjust=False, progress=False, multi_level_index=False)
  if df is None or len(df) < 1000 or not {"Close", "Adj Close"} <= set(df.columns): raise DataError("yfinance returned no usable SPY history")
  buf = io.StringIO()
  df.to_csv(buf, float_format="%.6f")
  _store(cfg, manifest, src, buf.getvalue().encode())
  return True

def fetch(cfg:Config, refresh:bool=False, spy:bool=True, pause:float=0.05, today:datetime.date|None=None) -> dict[str, dict]:
  today, manifest = today or datetime.date.today(), read_manifest(cfg)
  try:
    for src in (Source("VIX_History.csv", VIX_URL, mutable=True), Source("VX_list.json", LIST_URL, mutable=True)):
      _get(cfg, manifest, src, refresh, pause)
    srcs = archive_sources(cfg) + listed_sources(cfg, today)
    got = [s.name for s in srcs if _get(cfg, manifest, s, refresh, pause)]
    log(f"futures files: {len(got)} present, {len(srcs)-len(got)} not published")
    if spy: fetch_spy(cfg, manifest, refresh)
  finally:
    atomic_write(cfg.raw/"manifest.json", json.dumps(manifest, indent=1, sort_keys=True).encode())
  return manifest

def verify_raw(cfg:Config) -> None:
  manifest = read_manifest(cfg)
  if not manifest: raise DataError(f"no manifest in {cfg.raw}, run `python -m vixscan fetch` first")
  for name, meta in manifest.items():
    if not (p:=cfg.raw/name).exists(): raise DataError(f"raw file {name} is in the manifest but missing on disk")
    if sha256(p.read_bytes()) != meta["sha256"]: raise DataError(f"raw file {name} does not match its manifest hash, it was modified after download")
