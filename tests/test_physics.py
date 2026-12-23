"""Sanity checks of the transient renderer and of both reconstructions."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from n2nlos import render as rd  # noqa: E402
from n2nlos.recon import LCT, depth_map, fk_migration  # noqa: E402
from n2nlos.scenes import U, V  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def patch(z, cu=0.0, cv=0.0, r=0.06):
    m = np.hypot(U - cu, V - cv) < r
    return np.where(m, z, np.inf).astype(np.float32), m.astype(np.float32)


def test_arrival_time():
    tau = rd.render(*patch(1.0, 0.1, -0.2), device=DEV)
    w = rd.wall_axis(DEV)
    for iy, ix in ((10, 40), (32, 32), (60, 5)):
        r = float(torch.sqrt((w[ix] - 0.1) ** 2 + (w[iy] + 0.2) ** 2 + 1.0))
        t = (torch.arange(rd.T, device=DEV) + 0.5 + rd.GATE0) * rd.BIN
        h = tau[:, iy, ix]
        assert abs(float((h * t).sum() / h.sum()) - r) < 0.006


def test_reconstructions_find_the_patch():
    lct = LCT(1000.0, DEV)
    for z, cu, cv in ((0.9, 0.0, 0.0), (1.1, 0.25, -0.2)):
        tau = rd.render(*patch(z, cu, cv), device=DEV)
        for vol in (lct(tau), fk_migration(tau)):
            i = int(vol.argmax())
            t, y, x = i // rd.N ** 2, i // rd.N % rd.N, i % rd.N
            w = rd.wall_axis("cpu")
            assert abs((t + 0.5) * rd.BIN - z) < 0.03 and abs(w[x] - cu) < 0.05 and abs(w[y] - cv) < 0.05
        assert abs(float(depth_map(lct(tau))[int((cv + 1) * 32), int((cu + 1) * 32)]) - z) < 0.03


def test_lct_is_linear():
    lct = LCT(1000.0, DEV)
    a, b = torch.rand(2, rd.T, rd.N, rd.N, device=DEV)
    d = lct(2 * a - 3 * b) - (2 * lct(a) - 3 * lct(b))
    assert float(d.abs().max()) < 1e-3 * float(lct(a).abs().max())


def test_photon_pairs():
    """Independent pairs must be independent at every rate (consecutive GPU draws are not, see render.streams)."""
    torch.manual_seed(0)
    for rate in (0.7, 30.0, 55.0):
        lam = torch.full((400_000,), rate, device=DEV)
        for rho in (0.0, 0.4):
            x, y = rd.pair(lam, overlap=rho)
            c = float(((x - rate) * (y - rate)).mean()) / rate
            assert abs(float(x.mean()) / rate - 1) < 8e-3 and abs(c - rho) < 1e-2, (rate, rho, c)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
