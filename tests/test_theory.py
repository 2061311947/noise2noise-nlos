"""Monte-Carlo checks of every closed form quoted in the report (CPU, a few seconds)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from n2nlos import theory as th  # noqa: E402

rng = np.random.default_rng(0)
M = 2_000_000


def close(a, b, tol):
    assert abs(a - b) < tol, f"{a} vs {b}"


def test_correlation_law_gaussian_mixture_prior():
    """Non-Gaussian prior with a known posterior mean: the risk law needs no prior assumption."""
    s = rng.choice([-1.0, 0.3, 1.2], M, p=[0.3, 0.5, 0.2])
    sig = 0.8
    e1, e2 = rng.standard_normal((2, M))
    x = s + sig * e1
    lik = np.stack([p * np.exp(-0.5 * ((x - m) / sig) ** 2) for m, p in ((-1, .3), (.3, .5), (1.2, .2))])
    f0 = (lik * np.array([-1, .3, 1.2])[:, None]).sum(0) / lik.sum(0)
    mmse = ((f0 - s) ** 2).mean()
    for rho in (-0.6, 0.3, 0.8):
        y = s + sig * (rho * e1 + np.sqrt(1 - rho ** 2) * e2)
        f = (1 - rho) * f0 + rho * x
        # f is the regression of y on x: the residual is orthogonal to functions of x
        for g in (x, x ** 2, np.sin(3 * x), f0):
            close(((y - f) * g).mean(), 0, 5e-3)
        close(((f - s) ** 2).mean(), th.risk_correlated(rho, mmse, sig ** 2), 3e-3)
        close(np.abs(th.debias_correlated(f, x, rho) - f0).max(), 0, 1e-9)


def test_shared_photons_follow_the_same_law():
    lam = rng.gamma(2.0, 1.5, M)                          # Gamma prior -> posterior mean (x+2)/(1+1/1.5)
    for rho in (0.25, 0.7):
        c = rng.poisson(rho * lam)
        x, y = c + rng.poisson((1 - rho) * lam), c + rng.poisson((1 - rho) * lam)
        f0 = (x + 2) / (1 + 1 / 1.5)
        f = (1 - rho) * f0 + rho * x
        for g in (x, x ** 2 / 10, np.cos(x)):
            close(((y - f) * g).mean(), 0, 2e-2)
        mmse = ((f0 - lam) ** 2).mean()
        close(((f - lam) ** 2).mean(), th.risk_correlated(rho, mmse, lam.mean()), 2e-2)
        close(th.estimate_rho_poisson(x.astype(float), y.astype(float)), rho, 5e-3)


def test_clipping_formulas():
    for s in (0.0, 0.03, 0.5, 0.95):
        y = np.clip(s + 0.1 * rng.standard_normal(M), 0, 1)
        close(y.mean() - s, float(th.clip_bias_gaussian(s, 0.1, 0, 1)), 3e-4)
    close(float(th.clip_bias_gaussian(0.0, 1.0)), 1 / np.sqrt(2 * np.pi), 1e-12)
    for s, b in ((0.0, 0.4), (1.5, 0.4), (0.5, 3.0)):
        y = np.maximum(rng.poisson(s + b, M) - b, 0)
        close(y.mean() - s, float(th.clip_bias_poisson_background(s, b)), 4e-3)
    close(float(th.clip_bias_poisson_background(0.0, 0.4)), 0.4 * np.exp(-0.4), 1e-12)


def test_jensen_gap():
    for lam in (0.1, 1.0, 5.0):
        k = rng.poisson(lam, M)
        close(np.sqrt(k).mean() - np.sqrt(lam), float(th.jensen_gap_poisson(np.sqrt, lam)[0]), 3e-3)
    lam = np.linspace(0.05, 20, 60)
    assert (th.jensen_gap_poisson(np.sqrt, lam) < 0).all()                       # concave
    assert np.allclose(th.jensen_gap_poisson(np.square, lam), lam)               # convex: exactly Var = lam
    s_shaped = th.jensen_gap_poisson(lambda v: 1 / (1 + np.exp(-12 * (v - 0.4))), 10 * np.linspace(.05, .95, 40), 10)
    assert s_shaped.max() > 0 > s_shaped.min()                                   # neither: the sign changes
    # mid-term slide: s = 5, noise +-4, T = sqrt  ->  (1+3)/2 = 2 < sqrt(5)
    close((np.sqrt(1) + np.sqrt(9)) / 2 - np.sqrt(5), 2 - np.sqrt(5), 1e-12)


def test_poisson_unbiased_polynomial():
    y = rng.poisson(1.7, M)
    close((y * (y - 1.0)).mean(), 1.7 ** 2, 2e-2)


def test_budget_optimum():
    k = np.linspace(1, 60, 20000)
    close(k[th.budget_risk(k, 0.02, 1.0).argmin()], th.budget_optimal_k(0.02, 1.0), 1e-2)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
