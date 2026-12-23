"""Controlled study of the four mid-term questions on natural images.

    python experiments/images2d.py all | reproduce corr bias clip jensen align camera

Every run trains the U-Net of the Noise2Noise paper and writes results/images/<name>.json.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from n2nlos import images                                             # noqa: E402
from n2nlos.models import UNet2d                                      # noqa: E402
from n2nlos.render import streams                                     # noqa: E402

DEV, OUT = "cuda", ROOT / "results" / "images"
SIG = 25 / 255
SHOT = 10.0                       # Poisson peak count for the non-linear-transform study

TRANSFORMS = {                    # name: (T, curvature on [0,1])
    "identity": (lambda v: v, "affine"),
    "sqrt": (lambda v: v.clamp_min(0).sqrt(), "concave"),
    "gamma": (lambda v: v.clamp_min(0) ** (1 / 2.2), "concave"),
    "log": (lambda v: torch.log1p(20 * v.clamp_min(0)) / math.log(21), "concave"),
    "square": (lambda v: v ** 2, "convex"),
    "sigmoid": (lambda v: torch.sigmoid(12 * (v - 0.4)), "neither"),
}


def camera_noise(s):
    """Camera-like corruption: shot + read noise, demosaicking-like blur, row noise.  Zero mean, not white."""
    k = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]], device=s.device).view(1, 1, 3, 3) / 16
    n = torch.randn_like(s) * torch.sqrt(0.012 * s + 0.02 ** 2)
    n = F.conv2d(F.pad(n, (1, 1, 1, 1), mode="circular"), k) * 1.6 + 0.4 * n
    return s + n + 0.02 * torch.randn(*s.shape[:-1], 1, device=s.device)


def shift(im, d):
    """Independent integer shift, uniform on {-d..d}^2, for every image of the batch (circular)."""
    out = torch.empty_like(im)
    for i in range(len(im)):
        dy, dx = torch.randint(-d, d + 1, (2,)).tolist()
        out[i] = torch.roll(im[i], (dy, dx), (-2, -1))
    return out


def corrupt(cfg, s, gen=None):
    """Return (network input x, regression target t).  ``gen``: second random stream for Poisson targets."""
    kind, sig = cfg["kind"], cfg.get("sigma", SIG)
    e1, e2 = torch.randn_like(s), torch.randn_like(s)
    if kind == "gauss":
        r = cfg.get("rho", 0.0)
        x, y = s + sig * e1, s + sig * (r * e1 + math.sqrt(1 - r * r) * e2)
        mu = cfg.get("mu", 0.0)
        y = y + mu
        if cfg.get("mu_shared"):
            x = x + mu
        if cfg.get("clip_in"):
            x = x.clamp(0, 1)
        if cfg.get("clip_out"):
            y = y.clamp(0, 1)
    elif kind == "poisson":
        pk = cfg["peak"]
        # without the second generator both draws share random numbers on the GPU (see n2nlos.render.streams)
        x, y = torch.poisson(pk * s) / pk, torch.poisson(pk * s, generator=None if cfg.get("shared_rng") else gen) / pk
        T = TRANSFORMS[cfg.get("T", "identity")][0]
        return x, T(s if cfg.get("clean") else y)
    elif kind == "shift":
        x, y = s + sig * e1, shift(s, cfg["d"]) + sig * e2
    elif kind == "camera":
        x, y = camera_noise(s), camera_noise(s)
    return x, (s if cfg.get("clean") else y)


def train(cfg, patches):
    torch.manual_seed(cfg["seed"])
    gen = streams(cfg["seed"], DEV, 1)[0]
    net = UNet2d().to(DEV)
    opt = torch.optim.Adam(net.parameters(), 1e-3, betas=(0.9, 0.99))
    steps, bs = cfg["steps"], cfg["batch"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, 3.0 * (1 - i / steps)))   # ramp-down, as in the paper
    t0 = time.time()
    for _ in range(steps):
        s = patches[torch.randint(len(patches), (bs,), device=DEV)]
        if torch.rand(()) < 0.5:
            s = s.flip(-1)
        if torch.rand(()) < 0.5:
            s = s.transpose(-1, -2)
        x, t = corrupt(cfg, s, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = net(x)
        loss = F.mse_loss(f.float(), t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.1)      # rare loss spikes derail near-identity fits (rho -> 1)
        opt.step()
        sched.step()
    torch.cuda.synchronize()
    return net.eval(), time.time() - t0


@torch.no_grad()
def predict(net, x):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return net(x).float()


def db(mse):
    return -10 * math.log10(mse)


@torch.no_grad()
def binned(est, ref, value, edges):
    """Mean of (est - ref) in bins of ``value``."""
    e = torch.tensor(edges, device=DEV)
    k = torch.bucketize(value.flatten(), e).clamp(1, len(edges) - 1) - 1
    n = torch.bincount(k, minlength=len(edges) - 1).float()
    m = torch.bincount(k, (est - ref).flatten().double(), minlength=len(edges) - 1) / n
    c = torch.bincount(k, value.flatten().double(), minlength=len(edges) - 1) / n
    return {"s": c.tolist(), "bias": m.tolist(), "n": n.tolist()}


@torch.no_grad()
def evaluate(cfg, net, test, draws=4):
    """MSE against the clean image with common random numbers across runs."""
    T = TRANSFORMS[cfg.get("T", "identity")][0]
    torch.manual_seed(99)
    mse, noise, fs, xs, ys = [], [], [], [], []
    for _ in range(draws):
        tcfg = {**cfg, "clean": False, "clip_out": False}
        if cfg["kind"] == "shift":
            tcfg = {"kind": "gauss"}
        x, y = corrupt(tcfg, test)
        f = predict(net, x)
        mse.append(((f - T(test)) ** 2).mean((1, 2, 3)))
        noise.append(float(((x - test) ** 2).mean()))
        fs.append(f), xs.append(x), ys.append(y)
    m = torch.stack(mse).mean(0)
    out = {"mse": float(m.mean()), "psnr": db(float(m.mean())), "psnr_mean": float((-10 * m.log10()).mean()),
           "noise_var": float(np.mean(noise)), "psnr_noisy": db(float(np.mean(noise)))}
    f, x, y, s = torch.cat(fs), torch.cat(xs), torch.cat(ys), test.repeat(draws, 1, 1, 1)
    edges = np.linspace(0, 1, 21).tolist()
    out["bias_by_s"] = binned(f, T(s), s, edges)
    r = cfg.get("rho", 0.0)
    if cfg["kind"] == "gauss" and r not in (0.0, 1.0):
        out["mse_debiased"] = float((((f - r * x) / (1 - r) - s) ** 2).mean())
    if cfg.get("mu"):
        mu_hat = float((y - x).mean())
        out["mu_hat"], out["mse_mu_corrected"] = mu_hat, float((f - mu_hat - s).pow(2).mean())
    return out, f, x, s


def execute(cfg, data):
    f = OUT / f"{cfg['name']}.json"
    if f.exists():
        return
    net, sec = train(cfg, data["train"])
    res, est, x, s = evaluate(cfg, net, data["test"])
    out = {"cfg": cfg, "train_seconds": round(sec, 1), "test": res}
    if cfg["name"].startswith("corr_0_s"):                       # reference network: predictions derived from it
        pred = {}
        for d in (1, 2, 4):                                # misaligned pairs: f* is blurred by the motion kernel
            k = torch.ones(1, 1, 2 * d + 1, 2 * d + 1, device=DEV) / (2 * d + 1) ** 2
            b = F.conv2d(F.pad(est, (d,) * 4, mode="circular"), k)
            pred[str(d)] = db(float(((b - s) ** 2).mean()))
        out["blur_prediction"] = pred
        out["on_camera_noise"] = cross_test(net, data["test"])
    if cfg["name"].startswith("jensen_identity_s"):              # denoise in the linear domain, transform afterwards
        out["transform_after"] = {n: db(float(((T(est) - T(s)) ** 2).mean())) for n, (T, _) in TRANSFORMS.items()}
    if cfg.get("clip_out"):
        out["mse_calibrated"] = calibrate(est, s, cfg["sigma"])
    if cfg.get("save"):
        save(net, cfg["name"])
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    print(f"{cfg['name']:26s} {sec:5.1f}s  PSNR {res['psnr']:.2f} dB (noisy {res['psnr_noisy']:.2f})", flush=True)


def save(net, name):
    d = ROOT / "cache" / "ckpt"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{name}.pt", "wb") as fh:
        torch.save(net.state_dict(), fh)


@torch.no_grad()
def cross_test(net, test):
    torch.manual_seed(99)
    return db(float(np.mean([float(((predict(net, camera_noise(test)) - test) ** 2).mean()) for _ in range(4)])))


@torch.no_grad()
def calibrate(est, s, sigma):
    """Invert the monotone map m(s) = E[clip(s + sigma eps)] by interpolation."""
    from n2nlos.theory import clip_bias_gaussian
    g = np.linspace(-0.6, 1.6, 4401)
    m = g + clip_bias_gaussian(g, sigma, 0.0, 1.0)
    inv = np.interp(est.cpu().numpy(), m, g).clip(0, 1)
    return float(((torch.tensor(inv, device=DEV) - s) ** 2).mean())


def run_table():
    R = {}

    def add(group, name, seed=0, **kw):
        R[f"{name}_s{seed}"] = {"steps": 6000, "batch": 16, "seed": seed, "group": group, "name": f"{name}_s{seed}", **kw}

    for sd in range(3):
        add("reproduce", "gauss_clean", sd, kind="gauss", clean=True)
        for r in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0, -0.25, -0.5):
            add("corr", f"corr_{r:g}", sd, kind="gauss", rho=r)
    for sd in range(3):
        for c in (True, False):
            add("reproduce", f"poisson30_{'clean' if c else 'noisy'}", sd, kind="poisson", peak=30.0, clean=c)
        add("reproduce", "poisson30_sharedrng", sd, kind="poisson", peak=30.0, shared_rng=True)
        for m in (5, 10, 20, 40):
            add("bias", f"bias_{m}", sd, kind="gauss", mu=m / 255)
        add("bias", "bias_shared_20", sd, kind="gauss", mu=20 / 255, mu_shared=True)
        for sig in (25, 50):
            for a, b in ((0, 0), (1, 0), (0, 1), (1, 1)):
                add("clip", f"clip_{sig}_in{a}_out{b}", sd, kind="gauss", sigma=sig / 255, clip_in=bool(a),
                    clip_out=bool(b))
        for t in TRANSFORMS:
            add("jensen", f"jensen_{t}", sd, kind="poisson", peak=SHOT, T=t)
        for t in TRANSFORMS:
            add("jensen", f"jensen_{t}_clean", sd, kind="poisson", peak=SHOT, T=t, clean=True)
        for d in (1, 2, 4):
            add("align", f"shift_{d}", sd, kind="shift", d=d)
        for c in (True, False):
            add("camera", f"camera_{'clean' if c else 'noisy'}", sd, kind="camera", clean=c)
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="+")
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th job")
    ap.add_argument("--reverse", action="store_true", help="work through the list from the end (extra workers)")
    ap.add_argument("--images", default=None, help="folder with your own images")
    a = ap.parse_args()
    tr, te, n = images.load(a.images)
    print(f"{n} training images -> {len(tr)} patches, {len(te)} test images", flush=True)
    data = {"train": tr.to(DEV), "test": te.to(DEV)}
    i, m = map(int, a.shard.split("/"))
    todo = [c for c in run_table().values()
            if "all" in a.groups or c["group"] in a.groups or c["name"] in a.groups][i::m]
    for c in todo[::-1] if a.reverse else todo:
        execute(c, data)
