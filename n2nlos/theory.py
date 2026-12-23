"""Closed-form predictions used in the report.

Everything here follows from one identity (Theorem 1 in the report).  With an
L2 loss and a target ``y`` whose conditional bias is ``beta = E[y|s,x] - s``:

    f*_N2N(x) = E[s|x] + E[beta|x],      risk = MMSE + E|| E[beta|x] ||^2 .

The functions below evaluate the second term for the violations studied in the
project (correlated pairs, clipping, non-linear target transforms).
"""
import math

import numpy as np
from scipy import stats


# ---------------------------------------------------------------- correlation
def risk_correlated(rho, mmse, noise_var):
    """Risk of an N2N oracle whose target contains a fraction ``rho`` of the input noise."""
    rho = np.asarray(rho, dtype=float)
    return mmse + rho ** 2 * (noise_var - mmse)


def rho_tolerance(loss_db, mmse, noise_var):
    """Largest |rho| that costs at most ``loss_db`` dB of PSNR."""
    return math.sqrt((10 ** (loss_db / 10) - 1) * mmse / (noise_var - mmse))


def debias_correlated(f_rho, x, rho):
    """Invert f_rho = (1-rho) f* + rho x."""
    return (f_rho - rho * x) / (1.0 - rho)


def estimate_rho_poisson(x, y):
    """Estimate the shared-photon fraction from the pair alone (Poisson: var = mean)."""
    return float(1.0 - ((x - y) ** 2).mean() / (x.mean() + y.mean()))


# ------------------------------------------------------------------- clipping
def clip_bias_gaussian(s, sigma, lo=0.0, hi=None):
    """E[clip(s+sigma*eps, lo, hi)] - s."""
    s = np.asarray(s, dtype=float)
    z = (s - lo) / sigma
    bias = sigma * (stats.norm.pdf(z) - z * stats.norm.cdf(-z))
    if hi is not None:
        z1 = (hi - s) / sigma
        bias = bias - sigma * (stats.norm.pdf(z1) - z1 * stats.norm.cdf(-z1))
    return bias


def clip_bias_poisson_background(s, b):
    """E[max(y-b,0)] - s for y ~ Poisson(s+b); equals the shortfall E[(b-y)_+]."""
    s = np.asarray(s, dtype=float)
    k = np.arange(0, int(math.floor(b)) + 1).reshape((-1,) + (1,) * s.ndim)
    return (np.clip(b - k, 0, None) * stats.poisson.pmf(k, s + b)).sum(0)


# ------------------------------------------------------------------ Jensen gap
def jensen_gap_poisson(T, lam, scale=1.0, kmax=None):
    """E[T(y/scale)] - T(lam/scale) for y ~ Poisson(lam)."""
    lam = np.atleast_1d(np.asarray(lam, dtype=float))
    if kmax is None:
        kmax = int(lam.max() + 12 * math.sqrt(lam.max() + 1) + 20)
    k = np.arange(kmax + 1)[:, None]
    return (stats.poisson.pmf(k, lam[None]) * T(k / scale)).sum(0) - T(lam / scale)


# ------------------------------------------------------------ exposure budget
def budget_risk(k, posterior_var, noise_var):
    """Relative excess risk per unit acquisition time when each target is exposed k times.

    ``(tau^2 + v/k) (1+k)``: label noise times the inverse number of scenes that
    fit in the budget.  k=1 is Noise2Noise, k -> infinity is a clean target.
    """
    k = np.asarray(k, dtype=float)
    return (posterior_var + noise_var / k) * (1 + k)


def budget_optimal_k(posterior_var, noise_var):
    return math.sqrt(noise_var / posterior_var)          # >= 1, because the posterior mean beats the noisy input
