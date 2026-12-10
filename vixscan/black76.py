from __future__ import annotations
import numpy as np
from scipy.special import ndtr # https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.ndtr.html

# Black (1976) on the future that settles with the option. VIX options are European and cash settled, spot VIX is not their underlying
# right is +1 for a call and -1 for a put, df is the discount factor to expiry, everythingggggggg broadcastsssssssss

def _d1(f, k, t, vol):
  with np.errstate(divide="ignore", invalid="ignore"): return (np.log(f/k) + 0.5*vol*vol*t)/(vol*np.sqrt(t))

def price(f, k, t, vol, df, right):
  f, k, t, vol, df, right = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (f, k, t, vol, df, right)))
  intrinsic, live = df*np.maximum(right*(f-k), 0.0), (t > 0) & (vol > 0)
  d1 = _d1(f, k, np.where(live, t, 1.0), np.where(live, vol, 1.0))
  d2 = d1 - np.where(live, vol*np.sqrt(np.where(live, t, 1.0)), 0.0)
  return np.where(live, df*right*(f*ndtr(right*d1) - k*ndtr(right*d2)), intrinsic)

def delta(f, k, t, vol, df, right): return np.asarray(df)*np.asarray(right)*ndtr(np.asarray(right)*_d1(np.asarray(f, dtype=float), k, t, vol))

def vega(f, k, t, vol, df):
  d1 = _d1(np.asarray(f, dtype=float), k, t, vol)
  return np.asarray(df)*np.asarray(f)*np.exp(-0.5*d1*d1)/np.sqrt(2*np.pi)*np.sqrt(t)

# bisection, nan where the price sits outside the no-arbitrage range and no volatility can produce it
def implied_vol(px, f, k, t, df, right, lo:float=1e-4, hi:float=10.0, iters:int=60):
  px, f, k, t, df, right = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (px, f, k, t, df, right)))
  ok = (t > 0) & (px > price(f, k, t, lo, df, right)) & (px < price(f, k, t, hi, df, right))
  a, b = np.full(px.shape, lo), np.full(px.shape, hi)
  for _ in range(iters):
    mid = 0.5*(a+b)
    above = price(f, k, t, mid, df, right) > px
    a, b = np.where(above, a, mid), np.where(above, mid, b)
  return np.where(ok, 0.5*(a+b), np.nan)
