"""Confocal three-bounce transient rendering and the photon-counting model.

Geometry (metres): relay wall z=0, 2 m x 2 m, 64 x 64 confocal scan points; time is
stored as one-way distance r = c t / 2 in 1 cm bins (66.7 ps of round-trip time).
The detector is gated to r in [0.64, 1.92) m, i.e. 128 of 256 bins.
"""

import torch
import torch.nn.functional as F

from .scenes import EXTENT, GRID

N, WALL = 64, 2.0
T_FULL, BIN = 256, 0.01
GATE0, T = 64, 128
JITTER_BINS = 0.64               # 100 ps FWHM


def wall_axis(device):
    return (torch.arange(N, device=device) + 0.5) / N * WALL - WALL / 2


def render(depth, albedo, device="cuda"):
    """Noise-free transient (T,N,N) of one hidden surface, scaled to one signal photon per scan point."""
    z = torch.as_tensor(depth, device=device, dtype=torch.float32)
    a = torch.as_tensor(albedo, device=device, dtype=torch.float32)
    ax = (torch.arange(GRID, device=device) + 0.5) / GRID * EXTENT - EXTENT / 2
    step = EXTENT / GRID
    ok = a > 0

    def slope(dim):                                  # one-sided at silhouettes
        d1 = torch.roll(z, -1, dim) - z
        d0 = z - torch.roll(z, 1, dim)
        d1 = torch.where(d1.abs() < 0.05, d1, torch.full_like(d1, float("nan")))
        d0 = torch.where(d0.abs() < 0.05, d0, torch.full_like(d0, float("nan")))
        return torch.nan_to_num(torch.nanmean(torch.stack([d0, d1]), 0), nan=0.0) / step

    zv, zu = slope(0), slope(1)
    v, u = torch.meshgrid(ax, ax, indexing="ij")
    p = torch.stack([u[ok], v[ok], z[ok]], -1)                       # P x 3
    nrm = torch.stack([zu[ok], zv[ok], -torch.ones_like(zu[ok])], -1)
    area = nrm.norm(dim=-1)
    nrm = nrm / area[:, None]
    w = wall_axis(device)
    wy, wx = torch.meshgrid(w, w, indexing="ij")
    wall = torch.stack([wx, wy, torch.zeros_like(wx)], -1).view(-1, 1, 3)
    d = wall - p[None]                                               # W x P x 3
    r = d.norm(dim=-1)
    cos_p = ((d * nrm[None]).sum(-1) / r).clamp_min(0)
    cos_w = p[None, :, 2] / r
    e = a[ok][None] * area[None] * (cos_p * cos_w) ** 2 / r ** 4
    pos = r / BIN - 0.5
    i0 = pos.floor()
    frac = pos - i0
    hist = torch.zeros(N * N, T_FULL + 2, device=device)
    i0 = i0.long().clamp(0, T_FULL)
    hist.scatter_add_(1, i0, e * (1 - frac)).scatter_add_(1, i0 + 1, e * frac)
    k = torch.arange(-4, 5, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (k / JITTER_BINS) ** 2)
    hist = F.conv1d(hist[:, None], (k / k.sum())[None, None], padding=4)[:, 0]
    tau = hist[:, GATE0:GATE0 + T].t().reshape(T, N, N)
    return tau / tau.sum(0).mean()


def rate(tau, photons, sbr=2.0):
    """Expected counts per bin: ``photons`` signal photons per scan point + ambient floor."""
    return photons * tau + photons / (sbr * T)


def streams(seed, device="cuda", n=3):
    """Independent random streams for the two halves of a photon-count pair.

    Do not draw both halves with consecutive ``torch.poisson(lam)`` calls on the GPU.  The CUDA sampler advances its
    stream by 20 random numbers per call but consumes about ``lam`` of them for rates below 64, so consecutive draws
    overlap: their correlation is about 1 - 20/lam (0.33 at lam=30, 0.67 at lam=60; measured with PyTorch 2.0.1 and 2.14.1).
    Noise2Noise would then be trained on correlated pairs.  Separate generators avoid the problem.
    """
    return [torch.Generator(device).manual_seed(1_000_003 * (k + 1) + seed) for k in range(n)]


def pair(lam_x, lam_y=None, overlap=0.0, gens=None):
    """Two photon-count histograms; ``overlap`` is the fraction of shared photons."""
    lam_y = lam_x if lam_y is None else lam_y
    gx, gy, gc = gens or streams(int(torch.randint(2 ** 31, ())), lam_x.device)
    if overlap == 0:
        return torch.poisson(lam_x, generator=gx), torch.poisson(lam_y, generator=gy)
    shared = torch.poisson(overlap * lam_x, generator=gc)
    rest = (1 - overlap) * lam_x
    return shared + torch.poisson(rest, generator=gx), shared + torch.poisson(rest, generator=gy)


def estimate_background(x, bins=6):
    """Ambient floor from the early gate (r < 0.70 m), before the first signal photon can arrive."""
    return x[..., :bins, :, :].mean((-3, -2, -1), keepdim=True)
