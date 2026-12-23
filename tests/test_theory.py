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


def test_constant_bias():
    s, e1, e2 = rng.standard_normal((3, M))
    sig, mu = 0.7, 0.4
    x, y = s + sig * e1, s + sig * e2 + mu
    f0 = x / (1 + sig ** 2)                                                      # posterior mean of a N(0,1) prior
    for g in (np.ones(M), x, np.sin(2 * x)):
        close(((y - f0 - mu) * g).mean(), 0, 3e-3)                               # regression of y on x is f0 + mu
    close(((f0 + mu - s) ** 2).mean(), ((f0 - s) ** 2).mean() + mu ** 2, 2e-3)
    close((y - x).mean(), mu, 3e-3)                                              # visible if only the target has it
    close((y - (x + mu)).mean(), 0, 3e-3)                                        # invisible if both have it


def test_random_shift_blurs_the_denoiser():
    n, d, sig = 400_000, 12, 0.5
    k = np.exp(-0.5 * (np.minimum(np.arange(d), d - np.arange(d)) / 1.2) ** 2)
    A = np.stack([np.roll(k / np.linalg.norm(k), i) for i in range(d)])          # smooth circular signals, unit variance
    s, Cs = rng.standard_normal((n, d)) @ A.T, A @ A.T
    x = s + sig * rng.standard_normal((n, d))
    delta = rng.integers(-1, 2, n)                                               # uniform on {-1, 0, 1}
    y = s[np.arange(n)[:, None], (np.arange(d) - delta[:, None]) % d] + sig * rng.standard_normal((n, d))
    f0 = x @ np.linalg.solve(Cs + sig ** 2 * np.eye(d), Cs)                      # E[s | x]
    blurred = (np.roll(f0, 1, 1) + f0 + np.roll(f0, -1, 1)) / 3
    assert np.abs((y - blurred).T @ x / n).max() < 1e-2                          # residual orthogonal to the input
    assert np.abs((y - f0).T @ x / n).max() > 5e-2                               # the sharp denoiser is not the answer
    close(((blurred - s) ** 2).mean(), ((f0 - s) ** 2).mean() + ((blurred - f0) ** 2).mean(), 2e-3)


def test_second_order_jensen_gap():
    for lam in (50.0, 400.0):
        gap = float(th.jensen_gap_poisson(np.sqrt, lam)[0])
        close(gap * 8 * np.sqrt(lam), -1, 0.05)                                  # T''/2 Var = -1 / (8 sqrt(lam))


def test_least_squares_excess_risk():
    """Proposition 8: label noise (posterior variance + V/k) enters the excess risk as variance * p / N."""
    p, n, tau2, v, reps = 6, 300, 0.2, 1.0, 1500
    for k in (1, 4):
        X = rng.standard_normal((reps, n, p))
        e = np.sqrt(tau2) * rng.standard_normal((reps, n)) + np.sqrt(v / k) * rng.standard_normal((reps, n))
        w = np.linalg.solve(np.einsum("rni,rnj->rij", X, X), np.einsum("rni,rn->ri", X, e)[..., None])[..., 0]
        close((w ** 2).sum(1).mean() / ((tau2 + v / k) * p / n), 1, 0.08)        # design covariance = identity


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
