"""Main project: Noise2Noise on simulated confocal NLOS transients.

    python experiments/nlos.py main            # one group of runs
    python experiments/nlos.py all             # everything (skips finished runs)

Each run trains one network and writes results/nlos/<name>.json.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from n2nlos import theory                                             # noqa: E402
from n2nlos.losses import LOSSES                                      # noqa: E402
from n2nlos.metrics import psnr, ssim                                 # noqa: E402
from n2nlos.models import TransientUNet                               # noqa: E402
from n2nlos.recon import LCT, depth_map, fk_migration                 # noqa: E402
from n2nlos.render import EXTENT, GRID, N, T, WALL, estimate_background, pair, rate, render, streams  # noqa: E402
from n2nlos.scenes import humanoid, random_scene                      # noqa: E402

DEV = "cuda"
OUT, CACHE, CKPT = ROOT / "results" / "nlos", ROOT / "cache", ROOT / "cache" / "ckpt"
LEVELS = (1, 3, 10, 30, 100)      # signal photons per scan point
SBR = 2.0


# ------------------------------------------------------------------------ data
def save(obj, path):                  # file objects: torch cannot open non-ASCII paths on Windows
    with open(path, "wb") as fh:
        torch.save(obj, fh)


def load(path):
    with open(path, "rb") as fh:
        return torch.load(fh)


def scenes(split, n):
    """Pre-rendered transients.  Splits use disjoint seeds; 'human' is never trained on."""
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"{split}_{n}.pt"
    if not f.exists():
        seed = {"train": 1, "test": 10_001, "human": 20_001}[split]
        rng = np.random.default_rng(seed)
        sc = [(humanoid if split == "human" else random_scene)(rng) for _ in range(n)]
        save({"tau": torch.stack([render(*s).half().cpu() for s in sc]),
              "depth": torch.tensor(np.stack([s[0] for s in sc])),
              "albedo": torch.tensor(np.stack([s[1] for s in sc]))}, f)
    d = load(f)
    d["tau"] = d["tau"].to(DEV)
    return d


def augment(tau, g):
    """The confocal geometry is symmetric under flips and transposition of the wall."""
    if torch.rand((), generator=g) < 0.5:
        tau = tau.flip(-1)
    if torch.rand((), generator=g) < 0.5:
        tau = tau.flip(-2)
    if torch.rand((), generator=g) < 0.5:
        tau = tau.transpose(-1, -2)
    return tau


# -------------------------------------------------------------------- training
def make_target(cfg, lam, y, b):
    """The object the network regresses on.  b: ambient rate (known from the early gate)."""
    kind = cfg["target"]
    return {"noisy": lambda: y, "clean": lambda: lam,
            "sqrt_noisy": lambda: y.sqrt(), "sqrt_clean": lambda: lam.sqrt(),
            "sub_noisy": lambda: y - b, "subclip_noisy": lambda: (y - b).clamp_min(0)}[kind]()


def train(cfg, data):
    torch.manual_seed(cfg["seed"])
    g = torch.Generator().manual_seed(cfg["seed"])
    net = TransientUNet(cfg["base"], signed=cfg["target"].startswith("sub")).to(DEV)
    opt = torch.optim.Adam(net.parameters(), cfg["lr"], betas=(0.9, 0.99))
    steps, bs = cfg["steps"], cfg["batch"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=steps, pct_start=0.05)
    loss_fn = LOSSES[cfg["loss"]]
    lo, hi = cfg["photons"]
    tau_all, gens = data["tau"], streams(cfg["seed"], DEV)

    fixed = single = None
    if cfg.get("split"):                        # one frozen exposure per scene, at twice the input level
        ph = torch.exp(torch.rand(len(tau_all), generator=g) * math.log(hi / lo) + math.log(2 * lo)).to(DEV)
        single = torch.stack([torch.poisson(rate(t.float(), p, SBR)).clamp_(max=255).to(torch.uint8)      # about 1 bin in 10^7 is above 255
                              for t, p in zip(tau_all, ph)])
    if cfg.get("budget"):                       # finite, frozen exposures: N scenes x M exposures
        n, m = cfg["n_scenes"], cfg["exposures"]
        pick = torch.randperm(len(tau_all), generator=g)[:n]
        lam = rate(tau_all[pick.to(DEV)].float(), lo, SBR)
        fixed = torch.stack([torch.poisson(lam, generator=s) for s in streams(cfg["seed"], DEV, m)], 1)
        fixed = fixed.to(torch.uint8)                                                    # n,m,T,H,W

    t0 = time.time()
    for _ in range(steps):
        if fixed is not None:
            i = torch.randint(len(fixed), (bs,), generator=g)
            sel = fixed[i.to(DEV)].float()
            m = sel.shape[1]
            j = int(torch.randint(m, (), generator=g)) if cfg["rotate"] else 0
            x = sel[:, j]
            y = (sel.sum(1) - x) / (m - 1)
            xy = augment(torch.stack([x, y], 1), g)
            x, y, lam, b = xy[:, :1], xy[:, 1:], None, None
        elif single is not None:
            c = augment(single[torch.randint(len(single), (bs,), generator=g).to(DEV)], g)[:, None].float()
            x = torch.binomial(c, torch.full_like(c, 0.5))                  # Poisson splitting:
            y, lam, b = c - x, None, None                                   # x and c-x are independent
        else:
            i = torch.randint(len(tau_all), (bs,), generator=g).to(DEV)
            tau = augment(tau_all[i].float(), g)[:, None]
            ph = torch.exp(torch.rand(bs, generator=g) * math.log(hi / lo) + math.log(lo))
            ph = ph.to(DEV).view(-1, 1, 1, 1, 1)
            lam = rate(tau, ph, SBR)
            x, y = pair(lam, overlap=cfg.get("overlap", 0.0), gens=gens)
            b = ph / (SBR * T)
        t = make_target(cfg, lam, y, b)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = net(x)
        level = x.mean((1, 2, 3, 4), keepdim=True).clamp_min(1e-6)         # depends on x only
        w = level ** -(cfg["wpow"] + (cfg["loss"] == "l2" and not cfg["target"].startswith("sqrt")))   # balances levels
        loss = loss_fn(f, t, w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
    torch.cuda.synchronize()
    return net.eval(), time.time() - t0


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def denoise(net, x):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return net(x[None, None])[0, 0].float()


def gt_on_wall_grid(depth):
    """Ground-truth depth resampled (nearest) to the 64 x 64 reconstruction grid."""
    w = (torch.arange(N) + 0.5) / N * WALL - WALL / 2
    i = torch.floor((w + EXTENT / 2) / EXTENT * GRID).long()
    ok = (i >= 0) & (i < GRID)
    out = torch.full((N, N), float("inf"))
    out[torch.outer(ok, ok)] = depth[i[ok]][:, i[ok]].flatten()
    return out


def score(tau_hat, tau, gt_depth, lct, recon=None):
    """tau_hat: background-free signal estimate in units of tau; reference = LCT of the clean tau."""
    vol, vol_ref = (recon or lct)(tau_hat), lct(tau)
    peak = vol_ref.clamp_min(0).amax()
    fv = (vol.clamp_min(0).amax(0) / peak).clamp(0, 1)
    fr = vol_ref.clamp_min(0).amax(0) / peak
    out = {"nrmse": float((tau_hat - tau).norm() / tau.norm()),
           "psnr_tau": psnr(tau_hat, tau, float(tau.max())),
           "psnr_img": psnr(fv, fr), "ssim_img": ssim(fv, fr)}
    if gt_depth is not None:
        m = torch.isfinite(gt_depth)
        out["depth_cm"] = float((depth_map(vol).cpu()[m] - gt_depth[m]).abs().mean() * 100)
    return out


def average(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


@torch.no_grad()
def evaluate(estimator, data, lct, levels=LEVELS, seed=123, recon=None):
    """Mean scores per photon level; every method sees the same noise draws."""
    res = {}
    for ph in levels:
        torch.manual_seed(seed + int(ph * 10))
        rows = []
        for i, tau in enumerate(data["tau"]):
            tau = tau.float()
            x = torch.poisson(rate(tau, ph, SBR))
            gt = gt_on_wall_grid(data["depth"][i]) if "depth" in data else None
            rows.append(score(estimator(x, ph), tau, gt, lct, recon))
        res[str(ph)] = average(rows)
    return res


def net_estimator(net, cfg):
    def run(x, ph):
        f = denoise(net, x)
        if cfg["target"].startswith("sub"):
            return f / ph
        if cfg["target"].startswith("sqrt"):
            f = f ** 2
        return (f - estimate_background(x)) / ph
    return run


# ----------------------------------------------------------------------- runs
BASE = dict(target="noisy", loss="pnll", photons=(1.0, 100.0), steps=3000, batch=8, lr=1e-3, seed=0,
            overlap=0.0, wpow=1.0, base=32)
SEEDS = 3


def run_table():
    R = {}

    def add(group, name, **kw):
        for s in range(kw.pop("seeds", SEEDS)):
            R[f"{name}_s{s}"] = {**BASE, **kw, "seed": s, "group": group, "name": f"{name}_s{s}"}

    for t in ("noisy", "clean"):
        add("main", f"main_{t}", target=t, steps=10000)
    add("main", "main_split", split=True, steps=10000)
    for l in ("pnll", "l2", "l1"):
        add("loss", f"loss_{l}", loss=l)
    for t in ("sqrt_noisy", "sqrt_clean"):
        add("sqrt", t, target=t, loss="l2")
    for t in ("sub_noisy", "subclip_noisy"):
        add("clip", t, target=t, loss="l2")
    for r in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
        add("overlap", f"overlap_{r:g}", overlap=r, photons=(10.0, 10.0))
    for m in (2, 4, 8, 16, 32):
        for rot in (False, True):
            add("budget", f"budget_m{m}_{'rot' if rot else 'fix'}", budget=128, exposures=m, n_scenes=128 // m,
                rotate=rot, photons=(10.0, 10.0), steps=2000, seeds=4)
    return R


@torch.no_grad()
def overlap_statistics(net, data, rho, ph=10.0):
    """L2 risk in counts of f, of the debiased f, and rho estimated from the pairs alone."""
    torch.manual_seed(7)
    acc = {"mse": [], "mse_debiased": [], "mse_debiased_hat": [], "noise_var": []}
    sx = sy = d2 = 0.0
    pairs = []
    for tau in data["tau"]:
        x, y = pair(rate(tau.float(), ph, SBR), overlap=rho)
        d2, sx, sy = d2 + float(((x - y) ** 2).sum()), sx + float(x.sum()), sy + float(y.sum())
        pairs.append((tau, x))
    rho_hat = 1 - d2 / (sx + sy)
    for tau, x in pairs:
        lam, f = rate(tau.float(), ph, SBR), denoise(net, x)
        acc["mse"].append(float(((f - lam) ** 2).mean()))
        acc["noise_var"].append(float(((x - lam) ** 2).mean()))
        for key, r in (("mse_debiased", rho), ("mse_debiased_hat", rho_hat)):
            if r < 0.98:
                acc[key].append(float(((theory.debias_correlated(f, x, r) - lam) ** 2).mean()))
    return {**{k: float(np.mean(v)) if v else None for k, v in acc.items()}, "rho_hat": rho_hat}


@torch.no_grad()
def rate_calibration(net, cfg, data, ph):
    """Mean network output as a function of the true rate (exposes systematic bias)."""
    edges = torch.logspace(-3, 1.6, 24, device=DEV)
    num, den, true = (torch.zeros(25, device=DEV) for _ in range(3))
    torch.manual_seed(11)
    for tau in data["tau"]:
        lam = rate(tau.float(), ph, SBR)
        f = denoise(net, torch.poisson(lam))
        if cfg["target"].startswith("sub"):
            lam = ph * tau.float()
        k = torch.bucketize(lam.flatten(), edges)
        num.scatter_add_(0, k, f.flatten())
        true.scatter_add_(0, k, lam.flatten())
        den.scatter_add_(0, k, torch.ones_like(f).flatten())
    ok = den > 200
    return {"rate": (true / den)[ok].tolist(), "output": (num / den)[ok].tolist(), "count": den[ok].tolist()}


@torch.no_grad()
def fk_scores(net, cfg, data, levels=(10, 30, 100)):
    """f-k migration consumes amplitudes sqrt(tau): compare the image with that of the clean input."""
    res = {}
    for ph in levels:
        torch.manual_seed(321 + ph)
        rows = []
        for tau in data["tau"]:
            tau = tau.float()
            x = torch.poisson(rate(tau, ph, SBR))
            est = net_estimator(net, cfg)(x, ph)
            a, b = fk_migration(est.clamp_min(0)), fk_migration(tau)
            pk = b.max()
            fa, fb = (a.amax(0) / pk).clamp(0, 1).sqrt(), (b.amax(0) / pk).sqrt()
            rows.append({"psnr_img": psnr(fa, fb), "ssim_img": ssim(fa, fb),
                         "energy_ratio": float(est.clamp_min(0).sum() / tau.sum())})
        res[str(ph)] = average(rows)
    return res


@torch.no_grad()
def bunny(net, cfg, ctx, draws=6):
    """Stanford bunny rendered with an independent OpenGL/CUDA renderer (see assets/README.md)."""
    data = {"tau": ctx["bunny"].expand(draws, -1, -1, -1)}
    return evaluate(net_estimator(net, cfg), data, ctx["lct"])


def raw_estimator(sigma=None):
    """No learning: subtract the ambient floor, optionally after Gaussian smoothing."""
    def run(x, ph):
        b = estimate_background(x)
        if sigma:
            x = torch.from_numpy(gaussian_filter(x.cpu().numpy(), sigma, mode="nearest")).to(DEV)
        return (x - b) / ph
    return run


@torch.no_grad()
def baselines(ctx):
    """Classical pipelines; every free parameter is tuned per photon level on the test set (oracle)."""
    f = OUT / "baselines.json"
    if f.exists():
        return baselines_with_gain(ctx, f)
    out = {"snr": {}, "smooth": {}}
    for snr in (1, 3, 10, 30, 100, 300, 1000):
        r = ctx["lct"].with_snr(float(snr))
        out["snr"][str(snr)] = {k: evaluate(raw_estimator(), ctx[k], ctx["lct"], recon=r) for k in ("test", "human")}
        out["snr"][str(snr)]["bunny"] = evaluate(raw_estimator(), {"tau": ctx["bunny"].expand(6, -1, -1, -1)},
                                                 ctx["lct"], recon=r)
    for sig in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        out["smooth"][str(sig)] = {"test": evaluate(raw_estimator(sig), ctx["test"], ctx["lct"])}
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    print("baselines done", flush=True)
    baselines_with_gain(ctx, f)


@torch.no_grad()
def baselines_with_gain(ctx, f):
    """The same classical pipelines with one free brightness gain per setting and photon level.

    The reference image is an LCT with Wiener parameter 1000, so other parameters lose PSNR through their overall
    amplitude alone.  The gain removes that handicap; like the other parameters it is tuned on the test set.
    """
    out = json.loads(f.read_text())
    if "gain" in out:
        return
    sets = {"test": ctx["test"]["tau"], "human": ctx["human"]["tau"], "bunny": ctx["bunny"].expand(6, -1, -1, -1)}
    gains = torch.logspace(-1, 2, 121, device=DEV)
    settings = [("snr", s, None) for s in (1, 3, 10, 30, 100, 300, 1000)] + [("smooth", 1000, s) for s in (.5, .75, 1., 1.5, 2., 3.)]
    res = {"snr": {}, "smooth": {}}
    for kind, snr, sigma in settings:
        rec, est, table = ctx["lct"].with_snr(float(snr)), raw_estimator(sigma), {}
        for name, taus in sets.items():
            table[name] = {}
            for ph in LEVELS:
                torch.manual_seed(123 + int(ph * 10))                                  # the noise draws of evaluate()
                score_ = []
                for tau in taus:
                    tau = tau.float()
                    ref = ctx["lct"](tau).clamp_min(0)
                    fv, fr = rec(est(torch.poisson(rate(tau, ph, SBR)), ph)).clamp_min(0).amax(0) / ref.amax(), ref.amax(0) / ref.amax()
                    err = ((fv[None] * gains[:, None, None]).clamp(max=1) - fr).square().mean((1, 2))
                    score_.append(-10 * torch.log10(err))
                m = torch.stack(score_).mean(0)
                k = int(m.argmax())
                table[name][str(ph)] = {"psnr_img": float(m[k]), "gain": float(gains[k])}
        res[kind][str(sigma if kind == "smooth" else snr)] = table
    front = lambda t: (lambda v: v.amax(0) / v.amax())(ctx["lct"](t.float()).clamp_min(0))
    out["black_image_psnr"] = float(np.mean([psnr(0 * front(t), front(t)) for t in sets["test"]]))
    f.write_text(json.dumps({**out, "gain": res}, indent=1))
    print("baselines with free gain done", flush=True)


@torch.no_grad()
def export_images(ctx, scenes_=(0, 1, 2, 3, 4, 5), levels=(1, 3, 10)):
    """Reconstructions of a few scenes for the figures of the report."""
    nets = {}
    for t in ("noisy", "clean", "split"):
        net = TransientUNet().to(DEV)
        net.load_state_dict(load(CKPT / f"main_{t}_s0.pt"))
        nets[t] = net.eval()
    lct, out = ctx["lct"], {}
    items = [("test", i, ctx["test"]["tau"][i]) for i in scenes_] + \
            [("human", i, ctx["human"]["tau"][i]) for i in (0, 1, 2)] + [("bunny", 0, ctx["bunny"][0])]
    for split, i, tau in items:
        tau, key = tau.float(), f"{split}{i}"
        vol = lct(tau)
        peak = vol.clamp_min(0).amax()
        view = lambda v: (v.clamp_min(0).amax(0) / peak).clamp(0, 1).cpu().numpy().astype(np.float32)
        out[f"{key}/clean"], out[f"{key}/tau"] = view(vol), tau[:, N // 2].cpu().numpy().astype(np.float32)
        if split != "bunny":
            out[f"{key}/albedo"] = ctx[split]["albedo"][i].numpy()
        for ph in levels:
            torch.manual_seed(5)
            x = torch.poisson(rate(tau, ph, SBR))
            out[f"{key}/{ph}/raw"] = view(lct(raw_estimator()(x, ph)))
            out[f"{key}/{ph}/x"] = x[:, N // 2].cpu().numpy().astype(np.float32)
            for t, net in nets.items():
                est = net_estimator(net, {"target": "noisy"})(x, ph)
                out[f"{key}/{ph}/{t}"] = view(lct(est))
                out[f"{key}/{ph}/{t}_tau"] = est[:, N // 2].cpu().numpy().astype(np.float32)
    np.savez_compressed(OUT / "images.npz", **out)
    print("images exported", flush=True)


def execute(cfg, ctx):
    f = OUT / f"{cfg['name']}.json"
    if f.exists():
        return
    net, sec = train(cfg, ctx["train"])
    est, g = net_estimator(net, cfg), cfg["group"]
    out = {"cfg": cfg, "train_seconds": round(sec, 1)}
    if g in ("budget", "overlap"):
        out["test"] = evaluate(est, ctx["test"], ctx["lct"], (10,))
        if g == "overlap":
            out["overlap"] = overlap_statistics(net, ctx["test"], cfg["overlap"])
    else:
        out["test"] = evaluate(est, ctx["test"], ctx["lct"])
        out["calibration"] = {str(p): rate_calibration(net, cfg, ctx["test"], p) for p in (3, 10, 30)}
        out["fk"] = fk_scores(net, cfg, ctx["test"])
    if g == "main":
        out["human"] = evaluate(est, ctx["human"], ctx["lct"])
        out["bunny"] = bunny(net, cfg, ctx)
    if cfg["seed"] == 0:
        CKPT.mkdir(parents=True, exist_ok=True)
        save(net.state_dict(), CKPT / f"{cfg['name']}.pt")
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    print(f"{cfg['name']:24s} {sec:6.1f}s  10 photons/point: "
          + "  ".join(f"{k}={v:.3f}" for k, v in out["test"]["10"].items()), flush=True)


def context(n_train=2048, n_test=32, n_human=16):
    b = np.load(ROOT / "assets" / "bunny_transient.npz")["tau"]
    return {"train": scenes("train", n_train) if n_train else None, "test": scenes("test", n_test), "human": scenes("human", n_human),
            "bunny": torch.tensor(b, device=DEV, dtype=torch.float32)[None], "lct": LCT(1000.0)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="+", help="baselines main loss sqrt clip overlap budget images | all | a run name")
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th job (several processes on one GPU)")
    a = ap.parse_args()
    i, n = map(int, a.shard.split("/"))
    todo = [c for c in run_table().values()
            if "all" in a.groups or c["group"] in a.groups or c["name"] in a.groups][i::n]
    ctx = context(2048 if todo else 0)
    if i == 0 and ("all" in a.groups or "baselines" in a.groups):
        baselines(ctx)
    for c in todo:
        execute(c, ctx)
    if "images" in a.groups:
        export_images(ctx)
