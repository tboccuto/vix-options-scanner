import unittest, math
import numpy as np
from scipy import linalg, signal
from vixscan import arma
from vixscan.helpers import DataError

def simulate(mu, phi, theta, sigma, n, seed, burn=500):
  e = np.random.default_rng(seed).normal(0, sigma, n+burn)
  return mu + signal.lfilter(np.r_[1.0, theta], np.r_[1.0, -np.asarray(phi)], e)[burn:], e[burn:]

# the same likelihood from the full covariance matrix of the sample, with no recursion in it
def dense_loglike(y, mu, phi, theta):
  n, z = len(y), np.asarray(y) - mu
  psi = signal.lfilter(np.r_[1.0, theta], np.r_[1.0, -np.asarray(phi)], np.r_[1.0, np.zeros(20_000)])
  gamma = np.array([psi[:len(psi)-k] @ psi[k:] for k in range(n)])
  omega = linalg.toeplitz(gamma)
  sigma2 = z @ np.linalg.solve(omega, z)/n
  return -0.5*n*(math.log(2*math.pi*sigma2) + 1) - np.log(np.diag(linalg.cholesky(omega))).sum(), sigma2

MODELS = (((1.6, -0.65), (-0.7, -0.05)), ((0.9,), (-0.4,)), ((0.5, 0.3), ()), ((), (0.6, 0.2)), ((0.95,), ()), ((-0.4, 0.2), (0.3, -0.6)))

class TestLikelihood(unittest.TestCase):
  def test_exact_likelihood_matches_the_dense_gaussian(self):
    for i, (phi, theta) in enumerate(MODELS):
      for n in (12, 60, 300):
        y, _ = simulate(20.0, phi, theta, 1.3, n, seed=i)
        ll, s2 = arma.loglike(y, 19.5, np.array(phi), np.array(theta))
        want_ll, want_s2 = dense_loglike(y, 19.5, phi, theta)
        self.assertAlmostEqual(ll, want_ll, places=7, msg=f"{phi} {theta} {n}")
        self.assertAlmostEqual(s2, want_s2, places=9)
  def test_fast_path_after_convergence_equals_the_full_recursion(self):
    for i, (phi, theta) in enumerate(MODELS):
      y, _ = simulate(20.0, phi, theta, 1.0, 800, seed=10+i)
      v, f = arma.innovations(y, 20.0, np.array(phi), np.array(theta))
      real, arma.STEADY = arma.STEADY, -1.0
      try: v_full, f_full = arma.innovations(y, 20.0, np.array(phi), np.array(theta))
      finally: arma.STEADY = real
      np.testing.assert_allclose(v, v_full, rtol=0, atol=1e-9)
      np.testing.assert_allclose(f, f_full, rtol=0, atol=1e-9)
      self.assertGreater(f[0], 1.0 - 1e-12)
      self.assertEqual(f[-1], 1.0)
  def test_innovations_approach_the_shocks(self):
    y, e = simulate(20.0, (0.9,), (-0.4,), 1.0, 600, seed=3)
    v, _ = arma.innovations(y, 20.0, np.array([0.9]), np.array([-0.4]))
    np.testing.assert_allclose(v[100:], e[100:], atol=1e-8)

class TestFit(unittest.TestCase):
  def test_recovers_planted_parameters(self):
    y, _ = simulate(20.0, (0.9,), (-0.4,), 1.5, 6000, seed=4)
    m = arma.fit(y, 1, 1)
    self.assertAlmostEqual(m.phi[0], 0.9, delta=0.02)
    self.assertAlmostEqual(m.theta[0], -0.4, delta=0.04)
    self.assertAlmostEqual(m.mu, 20.0, delta=0.3)
    self.assertAlmostEqual(m.sigma2, 2.25, delta=0.12)
    self.assertEqual(m.n, 6000)
    self.assertGreaterEqual(m.loglike, arma.loglike(y, 20.0, np.array([0.9]), np.array([-0.4]))[0])
  def test_fit_is_a_maximum_of_the_likelihood(self):
    y, _ = simulate(20.0, (1.6, -0.65), (-0.7, -0.05), 1.2, 3000, seed=5)
    m = arma.fit(y, 2, 2)
    best, rng = arma.loglike(y, m.mu, np.array(m.phi), np.array(m.theta))[0], np.random.default_rng(0)
    self.assertAlmostEqual(best, m.loglike, places=9)
    self.assertGreaterEqual(best, arma.loglike(y, 20.0, np.array([1.6, -0.65]), np.array([-0.7, -0.05]))[0])
    for _ in range(40):
      phi, theta = np.array(m.phi) + rng.normal(0, 0.003, 2), np.array(m.theta) + rng.normal(0, 0.003, 2)
      if max(abs(np.roots(np.r_[1.0, -phi]))) < 1: self.assertLessEqual(arma.loglike(y, m.mu + rng.normal(0, 0.05), phi, theta)[0], best + 1e-6)
  def test_fitted_models_are_stationary_and_invertible(self):
    rng = np.random.default_rng(6)
    for _ in range(200):
      r = rng.uniform(-0.999, 0.999, int(rng.integers(1, 5)))
      coef = arma._from_pacf(r)
      self.assertLess(max(abs(np.roots(np.r_[1.0, -coef]))), 1.0)
      np.testing.assert_allclose(arma._to_pacf(coef), r, atol=1e-9)
    self.assertIsNone(arma._to_pacf(np.array([1.2, -0.1])))
  def test_bad_samples_are_refused(self):
    y, _ = simulate(20.0, (0.9,), (), 1.0, 400, seed=7)
    with self.assertRaises(DataError): arma.fit(y[:40], 2, 2)
    y[200] = np.nan
    with self.assertRaises(DataError): arma.fit(y, 1, 1)

class TestForecast(unittest.TestCase):
  def model(self, phi, theta): return arma.Arma(20.0, tuple(phi), tuple(theta), 1.0, 0.0, 0)
  # the forecast is the recursion run forward with every future shock at zero
  def test_weights_reproduce_the_recursion(self):
    for i, (phi, theta) in enumerate(MODELS):
      y, _ = simulate(20.0, phi, theta, 1.0, 400, seed=20+i)
      m = self.model(phi, theta)
      v, _ = arma.innovations(y, m.mu, np.array(phi), np.array(theta))
      basis, weights = arma.state(y, m), arma.horizon_weights(m, 90)
      for t in (150, 399):
        z, e = list(y[:t+1] - m.mu), list(v[:t+1])
        for h in range(1, 91):
          z.append(sum(c*z[-1-k] for k,c in enumerate(phi)) + sum(c*e[-1-k] for k,c in enumerate(theta)))
          e.append(0.0)
          self.assertAlmostEqual(weights[h-1] @ basis[t], z[-1], places=9, msg=f"{phi} {theta} t={t} h={h}")
  def test_forecast_decays_to_the_mean(self):
    weights = arma.horizon_weights(self.model((1.6, -0.65), (-0.7, -0.05)), 2000)
    self.assertLess(abs(weights[-1]).max(), 1e-6)
    np.testing.assert_allclose(weights[0], [1.6, -0.65, -0.7, -0.05])
  def test_state_reads_nothing_after_its_session(self):
    y, _ = simulate(20.0, (0.9,), (-0.4,), 1.0, 300, seed=8)
    m = self.model((0.9,), (-0.4,))
    full, cut = arma.state(y, m), arma.state(y[:200], m)
    np.testing.assert_array_equal(full[:200], cut)
    self.assertTrue(np.isnan(full[0]).all() and not np.isnan(full[60:]).any())
    np.testing.assert_allclose(full[60:, 0], y[60:] - 20.0)

if __name__ == "__main__":
  unittest.main()
