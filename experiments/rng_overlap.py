"""An accidental case of shared noise: two consecutive torch.poisson calls on the GPU.

The CUDA sampler advances its random stream by 20 numbers per call (``philox_cuda_state(20)`` in
aten/src/ATen/native/cuda/Distributions.cu), but below a rate of 64 it consumes about ``rate`` of them.  Two calls
in a row therefore share random numbers once the rate exceeds roughly 15.  For Noise2Noise this is a correlated pair.

This script (1) measures the correlation on the GPU, (2) reproduces it with a model of overlapping arrival times and
(3) predicts with Theorem 1 how much PSNR a network trained on such pairs loses.  Writes results/rng_overlap.json.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from n2nlos import images                                             # noqa: E402
from n2nlos.render import streams                                     # noqa: E402

RATES, STEP, PEAK = (5, 10, 15, 20, 25, 30, 40, 60, 80), 20, 30.0


def corr(x, y):
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).mean() / (x.std() * y.std()))


def measure(n=2_000_000):
    out = {}
    for r in RATES:
        torch.manual_seed(0)
        lam = torch.full((n,), float(r), device="cuda")
        a, b = streams(0, "cuda", 2)
        out[r] = {"consecutive": corr(torch.poisson(lam), torch.poisson(lam)),
                  "separate": corr(torch.poisson(lam, generator=a), torch.poisson(lam, generator=b))}
    return out


def overlap_model(rate, n=300_000, rng=np.random.default_rng(0)):
    """x counts arrivals in [0, rate], y counts arrivals in a window of the same length after the 20th arrival."""
    t = np.cumsum(rng.exponential(size=(n, int(rate + 8 * rate ** .5 + 50))).astype(np.float32), 1)
    start = t[:, STEP - 1]
    x, y = (t <= rate).sum(1), ((t > start[:, None]) & (t <= (start + rate)[:, None])).sum(1)
    k = np.bincount(x)
    mean_y = np.bincount(x, y) / np.maximum(k, 1)                        # E[y | x, rate]
    return ((x - rate) * (y - rate)).mean() / rate, (k / n * (mean_y - rate) ** 2).sum() / rate


if __name__ == "__main__":
    grid = (5, 10, 15, 18, 20, 22, 25, 28, 30)
    sim = {r: overlap_model(r) for r in sorted(set(grid) | {40, 60})}
    s = images.load()[1].numpy().ravel()
    clean = [json.loads(f.read_text())["test"]["mse"] for f in (ROOT / "results" / "images").glob("poisson30_clean_s*.json")]
    M = float(np.mean(clean))
    V = float(s.mean()) / PEAK                                            # noise variance of the input
    # overlap_model conditions on the true rate, i.e. it gives rho^2 V; Theorem 1 needs E[beta | x]^2 = rho^2 (V - M)
    extra = float(np.mean(np.interp(PEAK * s, (0,) + grid, [0] + [sim[r][1] for r in grid]) * s / PEAK)) * (1 - M / V)
    out = {"gpu": measure() if torch.cuda.is_available() else None, "model_correlation": {r: float(v[0]) for r, v in sim.items()},
           "psnr_clean": -10 * math.log10(M), "psnr_predicted": -10 * math.log10(M + extra), "torch": torch.__version__}
    (ROOT / "results" / "rng_overlap.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
