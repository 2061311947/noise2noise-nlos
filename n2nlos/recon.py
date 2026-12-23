"""Physics-based reconstruction: light-cone transform (linear) and f-k migration (non-linear)."""
import copy
import math

import torch

from .render import BIN, GATE0, N, T, T_FULL, WALL


class LCT:
    """Wiener-regularised light-cone transform (O'Toole et al., 2018).

    In v = r^2 the confocal model is a 3-D convolution with a paraboloid, so the
    inverse is a resampling, an FFT filter and another resampling -- all linear.
    """

    def __init__(self, snr=0.5, device="cuda", m=512):
        self.m, self.device = m, device
        R = T_FULL * BIN
        edge = torch.sqrt(torch.arange(m + 1, dtype=torch.float64) / m) * T_FULL       # in t-bins
        lo, hi = edge[:-1, None], edge[1:, None]
        t = torch.arange(T_FULL, dtype=torch.float64)[None]
        cover = (torch.minimum(hi, t + 1) - torch.maximum(lo, t)).clamp_min(0)
        self.to_v = (cover / (hi - lo)).float().to(device)                             # M x T
        self.to_z = (cover / cover.sum(0, keepdim=True)).t().float().to(device)        # T x M
        off = torch.arange(2 * N, dtype=torch.float64)
        off = torch.where(off < N, off, off - 2 * N) * (WALL / N)
        q = (off[:, None] ** 2 + off[None] ** 2) / R ** 2 * m
        psf = torch.zeros(2 * m, 2 * N, 2 * N, dtype=torch.float64)
        i = q.floor().long()
        f = q - i
        yy, xx = torch.meshgrid(torch.arange(2 * N), torch.arange(2 * N), indexing="ij")
        keep = i < m                                                                   # causal part only
        psf[i[keep], yy[keep], xx[keep]] += 1 - f[keep]
        psf[i[keep] + 1, yy[keep], xx[keep]] += f[keep]
        H = torch.fft.rfftn((psf / psf.sum().sqrt() / math.sqrt(4)).float().to(device), dim=(0, 1, 2))
        H = H / H.abs().max()
        self.H = H
        self.set_snr(snr)
        self.r = ((torch.arange(T_FULL, device=device) + 0.5) / T_FULL).view(-1, 1, 1)

    def set_snr(self, snr):
        self.inv = self.H.conj() / (self.H.abs() ** 2 + 1.0 / snr)
        return self

    def with_snr(self, snr):
        """Same operator with another Wiener parameter (shares the FFT of the kernel)."""
        return copy.copy(self).set_snr(snr)

    def __call__(self, tau):
        """(T,N,N) gated, background-free transient -> (T_FULL,N,N) signed volume."""
        full = torch.zeros(T_FULL, N, N, device=self.device)
        full[GATE0:GATE0 + T] = tau
        d = torch.einsum("mt,thw->mhw", self.to_v, full * self.r ** 3)      # tau r^4 dr/dv
        D = torch.fft.rfftn(d, s=(2 * self.m, 2 * N, 2 * N))
        vol = torch.fft.irfftn(D * self.inv, s=(2 * self.m, 2 * N, 2 * N))[:self.m, :N, :N]
        return torch.einsum("tm,mhw->thw", self.to_z, vol) * self.r


def fk_migration(tau, take_sqrt=True):
    """f-k migration (Lindell et al., 2019).  ``take_sqrt=False`` if tau is already an amplitude."""
    dev = tau.device
    r = (torch.arange(T_FULL, device=dev) + 0.5) / T_FULL
    full = torch.zeros(T_FULL, N, N, device=dev)
    full[GATE0:GATE0 + T] = tau
    amp = torch.sqrt(full.clamp_min(0)) if take_sqrt else full
    psi = amp * r.view(-1, 1, 1)
    M = T_FULL
    D = torch.fft.fftshift(torch.fft.fftn(psi, s=(2 * M, 2 * N, 2 * N)))
    kz = (torch.arange(2 * M, device=dev) - M) / M
    kx = (torch.arange(2 * N, device=dev) - N) / N
    c = (N / (2 * WALL)) / (1 / (2 * BIN)) * 1.0                  # lateral / axial Nyquist
    kr = torch.sqrt(kz.view(-1, 1, 1) ** 2 + c ** 2 * (kx.view(1, -1, 1) ** 2 + kx.view(1, 1, -1) ** 2))
    pos = kr * M + M
    i = pos.floor().long()
    ok = (i < 2 * M - 1) & (kz.view(-1, 1, 1) > 0)
    i = i.clamp(max=2 * M - 2)
    f = pos - i
    S = torch.gather(D, 0, i) * (1 - f) + torch.gather(D, 0, i + 1) * f
    S = S * ok * (kz.view(-1, 1, 1).abs() / kr.clamp_min(1e-8))
    vol = torch.fft.ifftn(torch.fft.ifftshift(S))[:M, :N, :N]
    return vol.abs() ** 2


def front_view(vol):
    """Maximum-intensity projection along depth, normalised to [0,1]."""
    v = vol.clamp_min(0).amax(0)
    return v / v.max().clamp_min(1e-12)


def depth_map(vol):
    return (vol.argmax(0).float() + 0.5) * BIN
