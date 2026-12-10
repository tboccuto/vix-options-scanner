from __future__ import annotations
import functools, datetime
import numpy as np, pandas as pd
from vixscan.helpers import MONTH_CODES

@functools.cache
def sessions(name:str, start:str, end:str) -> pd.DatetimeIndex:
  import exchange_calendars
  return pd.DatetimeIndex(exchange_calendars.get_calendar(name, start=start, end=end).sessions.tz_localize(None), name="date")

def sessions_between(cal:pd.DatetimeIndex, start:pd.Timestamp, end:pd.Timestamp) -> pd.DatetimeIndex:
  if start < cal[0] or end > cal[-1]: raise ValueError(f"calendar covers {cal[0].date()}..{cal[-1].date()}, asked for {start.date()}..{end.date()}")
  return cal[(cal >= start) & (cal <= end)]

# sessions strictly after each date up to and including target, both must be calendar sessions
def sessions_until(cal:pd.DatetimeIndex, dates:pd.Series|pd.DatetimeIndex, target:pd.Series|pd.DatetimeIndex) -> np.ndarray:
  a, b = cal.get_indexer(pd.DatetimeIndex(dates)), cal.get_indexer(pd.DatetimeIndex(target))
  if (a < 0).any() or (b < 0).any(): raise ValueError("sessions_until needs calendar sessions on both sides")
  return b - a

def third_friday(year:int, month:int) -> datetime.date:
  first = datetime.date(year, month, 1)
  return first + datetime.timedelta(days=(4-first.weekday())%7 + 14)

# CFE rule 1202(b): the Wednesday 30 days before the third Friday of the following month, or the business day before that Wednesday when the
# Wednesday or the Friday is a holiday
def vx_expiry(year:int, month:int, cal:pd.DatetimeIndex) -> pd.Timestamp:
  fri = pd.Timestamp(third_friday(year+(month == 12), month%12+1))
  if not cal[0] < fri <= cal[-1]: raise ValueError(f"calendar {cal[0].date()}..{cal[-1].date()} does not cover {fri.date()}")
  wed = fri - pd.Timedelta(days=30)
  return wed if wed in cal and fri in cal else cal[cal.searchsorted(wed)-1]

def contract_symbol(year:int, month:int) -> str: return f"{MONTH_CODES[month-1]}{year%100:02d}"
