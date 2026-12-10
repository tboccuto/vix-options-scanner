from __future__ import annotations
import functools, math
from dataclasses import dataclass
import numpy as np
from scipy import linalg, optimize, signal
from vixscan.helpers import DataError

STEADY, LONG_AR = 1e-12, 20

# y[t] = mu + sum(phi[i]*(y[t-1-i]-mu)) + e[t] + sum(theta[j]*e[t-1-j]), stationary and invertible
@dataclass(frozen=True)
class Arma: mu:float; phi:tuple[float, ...]; theta:tuple[float, ...]; sigma2:float; loglike:float; n:int # noqa: E702

# partial autocorrelations inside (-1, 1) to the coefficients of a stationary autoregression, and back
def _from_pacf(r:np.ndarray) -> np.ndarray:
  a = np.empty(0)
  for rk in r: a = np.append(a - rk*a[::-1], rk)
  return a

def _to_pacf(a:np.ndarray) -> np.ndarray|None:
  a, out = np.array(a, dtype=float), []
  while len(a):
    if abs(rk:=a[-1]) >= 1: return None
    out.append(rk)
    a = (a[:-1] + rk*a[:-1][::-1])/(1 - rk*rk)
  return np.array(out[::-1])

def _unpack(x:np.ndarray, p:int, q:int) -> tuple[float, np.ndarray, np.ndarray]:
  return float(x[0]), _from_pacf(np.tanh(x[1:1+p])), -_from_pacf(np.tanh(x[1+p:1+p+q]))

# one-step prediction errors v and their variances f in units of sigma2, exact from the first observation. the Kalman recursion runs until its
# covariance reaches the steady state, after which the errors follow the ARMA recursion itself
def innovations(y:np.ndarray, mu:float, phi:np.ndarray, theta:np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  p, q, n, z = len(phi), len(theta), len(y), np.asarray(y, dtype=float) - mu
  r = max(p, q+1)
  T, R = np.zeros((r, r)), np.zeros(r)
  T[:p, 0], T[:-1, 1:], R[0], R[1:q+1] = phi, np.eye(r-1), 1.0, theta
  Q = np.outer(R, R)
  a, P, v, f, t = np.zeros(r), linalg.solve_discrete_lyapunov(T, Q), np.empty(n), np.ones(n), 0
  while t < n:
    v[t], f[t] = z[t] - a[0], P[0, 0]
    K = T @ P[:, 0]/f[t]
    a, P, t = T @ a + K*v[t], T @ P @ T.T + Q - f[t]*np.outer(K, K), t+1
    if np.abs(P - Q).max() < STEADY: break
  if t < n:
    b, c = np.r_[1.0, -phi], np.r_[1.0, theta]
    v[t:] = signal.lfilter(b, c, z[t:], zi=signal.lfiltic(b, c, v[t-1::-1][:q], z[t-1::-1][:p]))[0]
  return v, f

def loglike(y:np.ndarray, mu:float, phi:np.ndarray, theta:np.ndarray) -> tuple[float, float]:
  v, f = innovations(y, mu, phi, theta)
  sigma2 = float(np.mean(v*v/f))
  return -0.5*len(y)*(math.log(2*math.pi*sigma2) + 1) - 0.5*float(np.log(f).sum()), sigma2

# Hannan-Rissanen: a long autoregression for the errors, then least squares on lagged values and lagged errors
def _start(y:np.ndarray, p:int, q:int) -> np.ndarray:
  z, m = y - y.mean(), max(p, q)
  lags = np.column_stack([z[LONG_AR-1-k:len(z)-1-k] for k in range(LONG_AR)])
  e = np.r_[np.zeros(LONG_AR), z[LONG_AR:] - lags @ np.linalg.lstsq(lags, z[LONG_AR:], rcond=None)[0]]
  X = np.column_stack([z[m-1-k:len(z)-1-k] for k in range(p)] + [e[m-1-k:len(z)-1-k] for k in range(q)])
  coef = np.linalg.lstsq(X[LONG_AR:], z[m+LONG_AR:], rcond=None)[0]
  ar, ma = _to_pacf(coef[:p]), _to_pacf(-coef[p:])
  if ar is None or ma is None: return np.r_[y.mean(), np.zeros(p+q)]
  return np.r_[y.mean(), np.arctanh(np.clip(ar, -0.999, 0.999)), np.arctanh(np.clip(ma, -0.999, 0.999))]

# strategies that share a fit window share one fit
@functools.lru_cache(maxsize=32)
def _fit(sample:bytes, p:int, q:int) -> Arma:
  y = np.frombuffer(sample)
  def cost(x:np.ndarray) -> float: return -loglike(y, *_unpack(x, p, q))[0]/len(y)
  starts = [_start(y, p, q), np.r_[y.mean(), np.zeros(p+q)]]
  best = min((optimize.minimize(cost, x0, method="BFGS", options={"gtol": 1e-8}) for x0 in starts), key=lambda res: res.fun)
  mu, phi, theta = _unpack(best.x, p, q)
  ll, sigma2 = loglike(y, mu, phi, theta)
  return Arma(mu, tuple(float(v) for v in phi), tuple(float(v) for v in theta), sigma2, ll, len(y))

# exact Gaussian maximum likelihood with the mean, sigma2 concentrated out
def fit(y:np.ndarray, p:int, q:int) -> Arma:
  y = np.ascontiguousarray(y, dtype=float)
  if len(y) < 10*(p+q+1) + LONG_AR or np.isnan(y).any(): raise DataError(f"ARMA({p},{q}) needs more than {len(y)} clean observations")
  return _fit(y.tobytes(), p, q)

# rows are sessions, columns y[t]-mu, ..., y[t-p+1]-mu, e[t], ..., e[t-q+1]: all a forecast made at t reads. early rows are nan
def state(y:np.ndarray, m:Arma) -> np.ndarray:
  v, f = innovations(y, m.mu, np.array(m.phi), np.array(m.theta))
  z, n, settled = np.asarray(y, dtype=float) - m.mu, len(y), int(np.flatnonzero(np.abs(f - 1) >= 1e-9).max(initial=-1)) + 1
  out = np.full((n, len(m.phi)+len(m.theta)), np.nan)
  for k in range(len(m.phi)): out[k:, k] = z[:n-k]
  for k in range(len(m.theta)): out[k:, len(m.phi)+k] = v[:n-k]
  out[:settled+max(len(m.phi), len(m.theta))] = np.nan
  return out

# row h-1 holds the weights on a state row that give the forecast of y[t+h]-mu
def horizon_weights(m:Arma, horizons:int) -> np.ndarray:
  p, q = len(m.phi), len(m.theta)
  basis, out = np.eye(p+q), np.empty((horizons, p+q))
  recent = [basis[i] for i in range(p)]
  for h in range(1, horizons+1):
    w = sum((m.phi[i]*recent[i] for i in range(p)), np.zeros(p+q)) + sum((m.theta[j-1]*basis[p+j-h] for j in range(h, q+1)), np.zeros(p+q))
    out[h-1], recent = w, [w, *recent[:-1]]
  return out
