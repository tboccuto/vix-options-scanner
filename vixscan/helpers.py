from __future__ import annotations
import os, functools, hashlib, json, pathlib, datetime, tempfile, urllib.request, urllib.error
from typing import Any, Iterable, TypeVar

# NOTE: helpers is not allowed to import from anything else in vixscan

T = TypeVar("T")

@functools.cache
def getenv(key:str, default:Any=0): return type(default)(os.getenv(key, default))

DEBUG = getenv("DEBUG", 0)
USER_AGENT = "Mozilla/5.0 (compatible; vixscan/0.1)"
MONTH_CODES = "FGHJKMNQUVXZ"

class DataError(Exception): pass
class HoldoutLocked(Exception): pass

def unwrap(x:T|None) -> T:
  assert x is not None
  return x
def all_same(items:Iterable[Any]) -> bool: return len(set(items)) <= 1
def sha256(b:bytes) -> str: return hashlib.sha256(b).hexdigest()
def now_utc() -> str: return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
def colored(st:str, color:str|None) -> str:
  if color is None or not getenv("COLOR", 1): return st
  return f"\u001b[{90+['black', 'red', 'green', 'yellow', 'blue', 'magenta', 'cyan', 'white'].index(color)}m{st}\u001b[0m"
def log(*args:Any, level:int=0) -> None:
  if DEBUG >= level: print(*args, flush=True)

def http_get(url:str, timeout:float=30.0, retries:int=3, headers:dict[str, str]|None=None, missing:tuple[int, ...]=(404,)) -> bytes|None:
  for attempt in range(retries):
    try:
      with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})}), timeout=timeout) as r:
        return r.read()
    except urllib.error.HTTPError as e:
      if e.code in missing: return None
      if attempt == retries-1: raise DataError(f"GET {url} failed with HTTP {e.code}") from e
    except (urllib.error.URLError, TimeoutError) as e:
      if attempt == retries-1: raise DataError(f"GET {url} failed: {e}") from e
  raise AssertionError("unreachable")

def atomic_write(path:pathlib.Path, data:bytes) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f: f.write(data)
  pathlib.Path(f.name).replace(path)

def append_jsonl(path:pathlib.Path, *recs:dict[str, Any]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  with open(path, "a") as f: f.write("".join(json.dumps(rec, sort_keys=True, default=str)+"\n" for rec in recs))

def read_jsonl(path:pathlib.Path) -> list[dict[str, Any]]:
  if not path.exists(): return []
  return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
