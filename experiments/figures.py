"""Turn results/*.json into the figures (PDF + PNG) and LaTeX tables of the report.

    python experiments/figures.py [--out DIR]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                       # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from n2nlos import theory as th                                       # noqa: E402

# colour-blind-checked categorical slots; a colour always means the same method
C = {"n2n": "#257de0", "n2c": "#f47230", "raw": "#8a8a8a", "smooth": "#00b894", "split": "#6a4ce2", "theory": "#191919",
     "bad": "#ec4647", "fix": "#008a17"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#b5b5b5", "axes.linewidth": .8, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": .7, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK, "legend.frameon": False,
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "figure.dpi": 160, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans", "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "pdf.fonttype": 42})
MK = dict(marker="o", ms=6, mec="white", mew=1.2)


def db(m):
    return -10 * np.log10(m)


class Results:
    def __init__(self, sub):
        self.d = {f.stem: json.loads(f.read_text()) for f in sorted((ROOT / "results" / sub).glob("*.json"))}

    def seeds(self, name):
        r = [v for k, v in self.d.items() if k.rsplit("_s", 1)[0] == name]
        if not r:
            raise KeyError(name)
        return r

    def get(self, name, fn):
        """mean and standard deviation over seeds of fn(result)"""
        v = np.array([fn(r) for r in self.seeds(name)], float)
        return v.mean(0), v.std(0, ddof=1) if len(v) > 1 else np.zeros_like(v.mean(0))


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print("figure", name)


def table(out, name, text):
    (out / f"{name}.tex").write_text(text, encoding="utf-8")
    print("table ", name)


def num(v, n=2):
    """Fixed-point number with a typographic minus and without a negative zero."""
    t = f"{v:.{n}f}"
    return t if float(t) >= 0 and not t.startswith("-") else (t[1:] if float(t) == 0 else f"$-${t[1:]}")


def pm(m, s, n=2, bold=False):
    t = num(m, n)
    t = f"\\textbf{{{t}}}" if bold else t
    return t + f"{{\\scriptsize\\,$\\pm${s:.{n}f}}}"


LV = ("1", "3", "10", "30", "100")


# ------------------------------------------------------------------- NLOS main
def best_classical(b, split, metric):
    """Oracle choice of the filter width or Wiener parameter (images: plus one gain) at each photon level."""
    if metric == "psnr_img":
        return {l: max(t[split][l][metric] for k in ("snr", "smooth") for t in b["gain"][k].values()) for l in LV}
    if metric == "psnr_tau":                                             # a transient has no Wiener parameter
        return {l: max(t[split][l][metric] for t in b["smooth"].values() if split in t) for l in LV}
    return {l: min(t[split][l][metric] for k in ("snr", "smooth") for t in b[k].values() if split in t) for l in LV}


def fig_main(R, out):
    b = R.d["baselines"]
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.1))
    x = np.array([float(l) for l in LV])
    for a, (m, lab) in zip(ax, (("psnr_tau", "Transient PSNR (dB)"), ("psnr_img", "Reconstruction PSNR (dB)"),
                                ("depth_cm", "Depth error (cm)"))):
        raw = [b["snr"]["1000"]["test"][l][m] for l in LV]
        a.plot(x, raw, color=C["raw"], label="No denoising", **MK)
        a.plot(x, list(best_classical(b, "test", m).values()), color=C["smooth"], label="Best classical (tuned per level)", **MK)
        for n, c, lab2 in (("main_clean", "n2c", "Clean targets"), ("main_noisy", "n2n", "Noisy targets (Noise2Noise)")):
            mu, sd = R.get(n, lambda r: [r["test"][l][m] for l in LV])
            a.fill_between(x, mu - sd, mu + sd, color=C[c], alpha=.12, lw=0)
            a.plot(x, mu, color=C[c], label=lab2, ls="-" if c == "n2c" else (0, (4, 2)), **MK)
        a.set_xscale("log"), a.set_xticks(x), a.set_xticklabels([f"{int(v)}" for v in x]), a.minorticks_off()
        a.set_xlabel("Signal photons per scan point"), a.set_title(lab)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(.5, -.09))
    fig.tight_layout()
    save(fig, out, "nlos_main")


def tab_main(R, out):
    b, rows = R.d["baselines"], []
    ms = (("psnr_tau", 1), ("psnr_img", 1), ("depth_cm", 2))
    show = ("1", "3", "10", "30", "100")

    def line(label, vals):
        rows.append(label + " & " + " & ".join(vals) + r" \\")
    for m, nd in ms:
        head = {"psnr_tau": "Transient PSNR (dB) $\\uparrow$", "psnr_img": "Reconstruction PSNR (dB) $\\uparrow$",
                "depth_cm": "Depth error (cm) $\\downarrow$"}[m]
        rows.append(r"\multicolumn{6}{@{}l}{\textit{" + head + r"}} \\")
        line("\\quad No denoising", [f"{b['snr']['1000']['test'][l][m]:.{nd}f}" for l in show])
        line("\\quad Best classical, tuned per level", [f"{best_classical(b, 'test', m)[l]:.{nd}f}" for l in show])
        for n, lab in (("main_clean", "\\quad U-Net, clean targets"), ("main_noisy", "\\quad U-Net, noisy targets (N2N)"),
                       ("main_split", "\\quad U-Net, one scan per scene, split")):
            mu, sd = R.get(n, lambda r: [r["test"][l][m] for l in show])
            line(lab, [pm(a, s, nd if m == "depth_cm" else 1) for a, s in zip(mu, sd)])
        if m != "depth_cm":
            rows.append(r"\addlinespace")
    table(out, "tab_nlos_main", "\\begin{tabular}{@{}l" + "c" * 5 + "@{}}\n\\toprule\nSignal photons per scan point & "
          + " & ".join(show) + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def tab_ood(R, out):
    b, rows = R.d["baselines"], []
    for split, lab in (("test", "Unseen scenes"), ("human", "Human figures"),
                       ("bunny", "Bunny, other renderer")):
        for i, l in enumerate(("1", "3", "10")):
            raw = b["snr"]["1000"][split][l]["psnr_img"]
            tuned = best_classical(b, split, "psnr_img")[l]
            vals = [R.get(n, lambda r: r[split][l]["psnr_img"]) for n in ("main_clean", "main_noisy")]
            rows.append((lab if i == 0 else "") + f" & {l} & {raw:.1f} & {tuned:.1f} & "
                        + " & ".join(pm(m, s, 1) for m, s in vals) + r" \\")
        if split != "bunny":
            rows.append(r"\addlinespace")
    table(out, "tab_ood", "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\nTest data & Photons & No denoising & Best classical & "
          "Clean targets & Noisy targets \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def fig_gallery(out, ph="1"):
    z = np.load(ROOT / "results" / "nlos" / "images.npz")
    keys = [k for k in ("test2", "test3", "test0", "human0", "human1", "bunny0") if f"{k}/clean" in z]
    cols = [("albedo", "Hidden object"), (f"{ph}/raw", "No denoising"), (f"{ph}/noisy", "Noise2Noise"),
            (f"{ph}/clean", "Clean targets"), ("clean", "Noise-free input")]
    fig, ax = plt.subplots(len(cols), len(keys), figsize=(1.35 * len(keys), 1.38 * len(cols)))
    for j, k in enumerate(keys):
        for i, (c, lab) in enumerate(cols):
            a = ax[i, j]
            a.set_xticks([]), a.set_yticks([]), a.grid(False)
            for s in a.spines.values():
                s.set_visible(False)
            if f"{k}/{c}" in z:
                im = z[f"{k}/{c}"]
                if c == "albedo":                                    # 1 m patch shown inside the 2 m wall frame
                    im = np.pad(im, 40)
                n = im.shape[0]
                im = im[n * 5 // 32: n * 27 // 32, n * 5 // 32: n * 27 // 32]
                a.imshow(im, cmap="gray", vmin=0, vmax=1)
            else:
                a.text(.5, .5, "mesh from my\nown renderer", ha="center", va="center", fontsize=6.5, color=MUTED,
                       transform=a.transAxes)
            if j == 0:
                a.set_ylabel(lab, fontsize=8, rotation=0, ha="right", va="center", labelpad=6)
    fig.subplots_adjust(wspace=.04, hspace=.04)
    save(fig, out, "nlos_gallery")


# ----------------------------------------------------------------- correlation
def overlap_curve(R, names, pick):
    rho = np.array([n[0] for n in names])
    mu, sd = zip(*[R.get(n[1], pick) for n in names])
    return rho, np.array(mu), np.array(sd)


def fig_corr(R2, R3, out):
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.5))
    g = np.linspace(-.55, 1, 200)
    names = [(r, f"corr_{r:g}") for r in (-.5, -.25, 0, .1, .25, .5, .75, .9, 1)]
    M, V = R2.get("corr_0", lambda r: r["test"]["mse"])[0], R2.get("corr_0", lambda r: r["test"]["noise_var"])[0]
    r, m, s = overlap_curve(R2, names, lambda q: q["test"]["psnr"])
    a = ax[0]
    a.plot(g, db(th.risk_correlated(g, M, V)), color=C["theory"], lw=1.5, ls=(0, (6, 3)), label="Theory (no free parameter)")
    a.errorbar(r, m, s, color=C["n2n"], ls="", label="Trained network", capsize=2, **MK)
    rd = [n for n in names if n[0] not in (0, 1)]
    r, m, s = overlap_curve(R2, rd, lambda q: db(q["test"]["mse_debiased"]))
    a.errorbar(r, m, s, color=C["fix"], ls="", marker="D", ms=5.5, mec="white", mew=1, capsize=2, label="After correction")
    a.set_title("(a) Natural images, Gaussian noise"), a.set_xlabel(r"Noise correlation $\rho$"), a.set_ylabel("PSNR (dB)")
    a.legend(loc="lower left", fontsize=8)
    a = ax[1]
    names = [(r, f"overlap_{r:g}") for r in (0, .1, .25, .5, .75, .9, 1)]
    M, V = (R3.get("overlap_0", lambda r: r["overlap"][k])[0] for k in ("mse", "noise_var"))
    g = np.linspace(0, 1, 200)
    f = lambda e: 10 * np.log10(V / e)
    a.plot(g, f(th.risk_correlated(g, M, V)), color=C["theory"], lw=1.5, ls=(0, (6, 3)), label="Theory (no free parameter)")
    r, m, s = overlap_curve(R3, names, lambda q: f(q["overlap"]["mse"]))
    a.errorbar(r, m, s, color=C["n2n"], ls="", capsize=2, label="Trained network", **MK)
    rd = [n for n in names if 0 < n[0] < .95]
    r, m, s = overlap_curve(R3, rd, lambda q: f(q["overlap"]["mse_debiased_hat"]))
    a.errorbar(r, m, s, color=C["fix"], ls="", marker="D", ms=5.5, mec="white", mew=1, capsize=2,
               label=r"After correction with estimated $\hat\rho$")
    a.set_title("(b) NLOS transients, shared photons"), a.set_xlabel(r"Fraction of shared photons $\rho$")
    a.set_ylabel("Noise reduction (dB)")
    a.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    save(fig, out, "correlation")


def tab_corr(R2, R3, out):
    M, V = R2.get("corr_0", lambda r: r["test"]["mse"])[0], R2.get("corr_0", lambda r: r["test"]["noise_var"])[0]
    rows = []
    for r in (-.5, -.25, 0, .1, .25, .5, .75, .9, 1):
        m, s = R2.get(f"corr_{r:g}", lambda q: q["test"]["psnr"])
        d = "--" if r in (0, 1) else pm(*R2.get(f"corr_{r:g}", lambda q: db(q["test"]["mse_debiased"])))
        rows.append(f"${r:g}$ & {db(th.risk_correlated(r, M, V)):.2f} & {pm(m, s)} & {d} \\\\")
    table(out, "tab_corr", "\\begin{tabular}{@{}rccc@{}}\n\\toprule\n$\\rho$ & Predicted & Measured & Corrected \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    M, V = (R3.get("overlap_0", lambda r: r["overlap"][k])[0] for k in ("mse", "noise_var"))
    f, rows = lambda e: 10 * np.log10(V / e), []
    for r in (0, .1, .25, .5, .75, .9, 1):
        n = f"overlap_{r:g}"
        m, s = R3.get(n, lambda q: f(q["overlap"]["mse"]))
        d = "--" if r in (0, 1) else pm(*R3.get(n, lambda q: f(q["overlap"]["mse_debiased_hat"])))
        img, si = R3.get(n, lambda q: q["test"]["10"]["psnr_img"])
        rows.append(f"${r:g}$ & {num(R3.get(n, lambda q: q['overlap']['rho_hat'])[0], 3)} & "
                    f"{num(f(th.risk_correlated(r, M, V)))} & {pm(m, s)} & {d} & {pm(img, si, 1)} \\\\")
    table(out, "tab_overlap", "\\begin{tabular}{@{}rccccc@{}}\n\\toprule\n & & \\multicolumn{3}{c}{Noise reduction (dB)} & "
          "Image PSNR \\\\\n\\cmidrule(lr){3-5}\n$\\rho$ & $\\hat\\rho$ & Predicted & Measured & Corrected & (dB) \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


# --------------------------------------------------------------------- budget
def fig_budget(R, out):
    ms = np.array([2, 4, 8, 16, 32])
    M, V = (R.get("overlap_0", lambda r: r["overlap"][k])[0] for k in ("mse", "noise_var"))
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.3))
    for a, (k, lab) in zip(ax, (("psnr_tau", "Transient PSNR (dB)"), ("psnr_img", "Reconstruction PSNR (dB)"))):
        for rot, c, l in (("fix", "n2n", "Fixed roles: 1 input, rest averaged as target"),
                          ("rot", "split", "Rotating roles: every exposure is an input")):
            m, s = zip(*[R.get(f"budget_m{q}_{rot}", lambda r: r["test"]["10"][k]) for q in ms])
            a.errorbar(ms, m, s, color=C[c], capsize=2, label=l, **MK)
        a.set_xscale("log", base=2), a.set_xticks(ms)
        a.set_xticklabels([f"{q}\n({128 // q})" for q in ms]), a.minorticks_off()
        a.set_xlabel("Exposures per scene (number of scenes)"), a.set_title(lab)
    ax[0].axvline(1 + th.budget_optimal_k(M, V), color=MUTED, lw=1.5, ls=(0, (6, 4)))
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(.5, -.08))
    fig.tight_layout()
    save(fig, out, "budget")
    rows = []
    risk = th.budget_risk(ms - 1.0, M, V)
    for q, rk in zip(ms, risk):
        vals = [R.get(f"budget_m{q}_{rot}", lambda r: r["test"]["10"][k]) for rot in ("fix", "rot") for k in ("psnr_tau", "psnr_img")]
        rows.append(f"{q} & {128 // q} & {rk / risk.min():.2f} & " + " & ".join(pm(*v) for v in vals) + r" \\")
    table(out, "tab_budget", "\\begin{tabular}{@{}ccccccc@{}}\n\\toprule\nExposures & & Predicted & \\multicolumn{2}{c}{Fixed roles} & "
          "\\multicolumn{2}{c}{Rotating roles} \\\\\n\\cmidrule(lr){4-5}\\cmidrule(l){6-7}\nper scene & Scenes & excess risk & "
          "Transient & Image & Transient & Image \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


# --------------------------------------------------------------- stress tests
def fig_calibration(R, out, ph="10"):
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.2), sharey=False)

    def curve(a, name, c, lab, sq=False, **k):
        rs = R.seeds(name)
        x = np.array(rs[0]["calibration"][ph]["rate"])
        ys = np.array([np.interp(x, r["calibration"][ph]["rate"], r["calibration"][ph]["output"]) for r in rs])
        ys = ys ** 2 if sq else ys
        a.plot(x, ys.mean(0), color=C[c], label=lab, **{**dict(marker="o", ms=4.5, mec="white", mew=.8), **k})
        return x
    a = ax[0]
    x = curve(a, "loss_pnll", "n2n", "Poisson likelihood")
    curve(a, "loss_l2", "smooth", "$L_2$"), curve(a, "loss_l1", "bad", "$L_1$")
    a.axvline(math.log(2), color=MUTED, lw=1.2, ls=(0, (6, 4)))
    a.set_title("(a) Loss function")
    a = ax[1]
    curve(a, "loss_pnll", "n2n", "Target $y$"), curve(a, "sqrt_clean", "n2c", r"Target $\sqrt{\lambda}$ (clean)", True)
    x = curve(a, "sqrt_noisy", "bad", r"Target $\sqrt{y}$", True)
    g = np.geomspace(x.min(), x.max(), 60)
    a.plot(g, (th.jensen_gap_poisson(np.sqrt, g) + np.sqrt(g)) ** 2, color=C["theory"], lw=1.4, ls=(0, (6, 3)), label="Theory")
    a.set_title("(b) Square-root target")
    for a, low in zip(ax[:2], (2e-6, 5e-4)):
        lim = (x.min() * .8, x.max() * 1.3)
        a.plot(lim, lim, color=MUTED, lw=1, zorder=0)
        a.set_xscale("log"), a.set_yscale("log"), a.set_xlim(lim), a.set_ylim(low, lim[1] * 1.5)
        a.set_xlabel("True rate (counts per bin)"), a.set_ylabel("Mean network output")
    ax[0].legend(fontsize=7.5, loc="center left", bbox_to_anchor=(.0, .42)), ax[1].legend(fontsize=7.5, loc="lower right")
    ax[0].text(math.log(2) * 1.12, 6e-5, r"$\ln 2$", fontsize=8, color=MUTED)
    a = ax[2]
    b = float(ph) / (2 * 128)                                # difference of the two networks: isolates the clipping bias
    c0, c1 = ([r["calibration"][ph] for r in R.seeds(n)] for n in ("sub_noisy", "subclip_noisy"))
    x = np.array(c0[0]["rate"])
    f = lambda cs: np.mean([np.interp(x, c["rate"], c["output"]) for c in cs], 0)
    share = c0[0]["count"][0] / sum(c0[0]["count"])
    show = np.maximum(x, 4e-4)                               # the lowest class (rate below 1e-3) sits at the left edge
    g = np.geomspace(show.min(), x.max(), 80)
    a.plot(g, th.clip_bias_poisson_background(g, b), color=C["theory"], lw=1.4, ls=(0, (6, 3)), label=r"Theory $b\,e^{-(s+b)}$")
    a.plot(show, f(c1) - f(c0), color=C["bad"], ls="", label="Networks", **MK)
    a.annotate(f"{100 * share:.0f}% of all bins", (show[0], (f(c1) - f(c0))[0]), (show[0], .0265), fontsize=7.5, color=MUTED,
               arrowprops=dict(arrowstyle="-", color=MUTED, lw=.8, shrinkB=5))
    a.axhline(0, color=MUTED, lw=1, zorder=0)
    a.set_xscale("log"), a.set_title("(c) Clipping after ambient subtraction")
    a.set_xlabel("True signal rate (counts per bin)"), a.set_ylabel("Output added by clipping"), a.legend(fontsize=7.5)
    fig.tight_layout()
    save(fig, out, "calibration")


def tab_stress(R, out):
    rows = []
    items = [("loss_pnll", "Target $y$, Poisson likelihood"), ("loss_l2", "Target $y$, $L_2$ loss"), ("loss_l1", "Target $y$, $L_1$ loss"),
             ("sqrt_noisy", "Target $\\sqrt{y}$"), ("sqrt_clean", "Target $\\sqrt{\\lambda}$ (clean)"),
             ("sub_noisy", "Target $y-b$"), ("subclip_noisy", "Target $\\max(y-b,0)$")]
    for n, lab in items:
        v = [pm(*R.get(n, lambda r: r["test"][l][m]), 1) for m in ("psnr_tau", "psnr_img") for l in ("3", "10")]
        e = R.get(n, lambda r: r["fk"]["10"]["energy_ratio"])[0]
        fk = pm(*R.get(n, lambda r: r["fk"]["10"]["psnr_img"]), 1)
        rows.append(f"{lab} & " + " & ".join(v) + f" & {fk} & {100 * e:.0f}\\% \\\\")
    table(out, "tab_stress", "\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n & \\multicolumn{2}{c}{Transient PSNR} & "
          "\\multicolumn{2}{c}{LCT image PSNR} & $f$--$k$ image & Signal \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
          "Training variant & 3 ph. & 10 ph. & 3 ph. & 10 ph. & 10 ph. & kept \\\\\n\\midrule\n" + "\n".join(rows)
          + "\n\\bottomrule\n\\end{tabular}\n")


# --------------------------------------------------------- four mid-term questions
def bias_curve(R, name, ref):
    """Mean output per brightness bin, relative to the same network trained without the violation.

    The difference removes the ordinary shrinkage towards the mean, which clean-target networks show as well.
    """
    f = lambda n: np.mean([r["test"]["bias_by_s"]["bias"] for r in R.seeds(n)], 0)
    return np.array(R.seeds(name)[0]["test"]["bias_by_s"]["s"]), f(name) - f(ref)


def fig_bias2d(R, out):
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.2))
    s0 = np.linspace(.02, .98, 97)
    T = {"sqrt": (np.sqrt, r"$\sqrt{\cdot}$ (concave)", "n2n"), "square": (np.square, "square (convex)", "n2c"),
         "sigmoid": (lambda v: 1 / (1 + np.exp(-12 * (v - .4))), "S-shaped (neither)", "split")}
    a = ax[0]
    for k, (f, lab, c) in T.items():
        s, m = bias_curve(R, f"jensen_{k}", f"jensen_{k}_clean")
        a.plot(s0, th.jensen_gap_poisson(f, 10 * s0, 10), color=C[c], lw=1.4, ls=(0, (6, 3)))
        a.plot(s, m, color=C[c], ls="", label=lab, **MK)
    a.axhline(0, color=MUTED, lw=1, zorder=0)
    a.set_title("(a) Non-linear target (Q3)"), a.set_xlabel("Clean intensity $s$"), a.set_ylabel("Bias caused by the target")
    a.legend(fontsize=7.5)
    a = ax[1]
    for sg, c in ((25, "n2n"), (50, "n2c")):
        s, m = bias_curve(R, f"clip_{sg}_in0_out1", f"clip_{sg}_in0_out0")
        a.plot(s0, th.clip_bias_gaussian(s0, sg / 255, 0, 1), color=C[c], lw=1.4, ls=(0, (6, 3)))
        a.plot(s, m, color=C[c], ls="", label=rf"$\sigma={sg}/255$", **MK)
    a.axhline(0, color=MUTED, lw=1, zorder=0)
    a.set_title("(b) Clipped target (Q4)"), a.set_xlabel("Clean intensity $s$"), a.legend(fontsize=7.5)
    a = ax[2]
    M = R.get("corr_0", lambda r: r["test"]["mse"])[0]
    mu = np.linspace(0, 42, 100)
    a.plot(mu, db(M + (mu / 255) ** 2), color=C["theory"], lw=1.4, ls=(0, (6, 3)), label=r"Theory $M+\mu^2$")
    q = (5, 10, 20, 40)
    m, s = zip(*[R.get(f"bias_{k}", lambda r: r["test"]["psnr"]) for k in q])
    a.errorbar(q, m, s, color=C["n2n"], ls="", capsize=2, label="Trained network", **MK)
    m, s = zip(*[R.get(f"bias_{k}", lambda r: db(r["test"]["mse_mu_corrected"])) for k in q])
    a.errorbar(q, m, s, color=C["fix"], ls="", marker="D", ms=5.5, mec="white", mew=1, label=r"After subtracting $\hat\mu$")
    a.set_title("(c) Constant target bias (Q4)"), a.set_xlabel(r"Bias $\mu$ (grey levels of 255)"), a.set_ylabel("PSNR (dB)")
    a.legend(fontsize=7.5)
    fig.tight_layout()
    save(fig, out, "bias2d")


def tab_rng(out):
    r = json.loads((ROOT / "results" / "rng_overlap.json").read_text())
    ks = ("15", "20", "25", "30", "40", "60", "80")
    f = lambda v: "--" if v is None else f"{v + 0.0:.2f}".replace("-0.00", "0.00")
    rows = ["Consecutive draws & " + " & ".join(f(r["gpu"][k]["consecutive"]) for k in ks),
            "Model of overlapping streams & " + " & ".join(f(r["model_correlation"].get(k)) for k in ks),   # valid below 64
            "Separate generators & " + " & ".join(f(r["gpu"][k]["separate"]) for k in ks)]
    table(out, "tab_rng", "\\begin{tabular}{@{}lccccccc@{}}\n\\toprule\nMean count $\\lambda$ & " + " & ".join(ks)
          + " \\\\\n\\midrule\n" + " \\\\\n".join(rows) + " \\\\\n\\bottomrule\n\\end{tabular}\n")


def tabs_2d(R, out):
    g = lambda n, k="psnr": R.get(n, lambda r: r["test"][k])
    # reproduction
    rows = [f"Gaussian, $\\sigma=25$ & {g('gauss_clean', 'psnr_noisy')[0]:.2f} & {pm(*g('gauss_clean'))} & {pm(*g('corr_0'))} & 31.63 / 31.61 \\\\",
            f"Poisson, peak 30 & {g('poisson30_clean', 'psnr_noisy')[0]:.2f} & {pm(*g('poisson30_clean'))} & {pm(*g('poisson30_noisy'))} & 30.59 / 30.57 \\\\",
            f"Camera-like noise & {g('camera_clean', 'psnr_noisy')[0]:.2f} & {pm(*g('camera_clean'))} & {pm(*g('camera_noisy'))} & -- \\\\"]
    table(out, "tab_repro", "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\nCorruption & Noisy input & Clean targets & Noisy targets & "
          "Paper (clean / noisy) \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    # Q1
    pred = lambda d: R.get("corr_0", lambda r: r["blur_prediction"][str(d)])[0]
    rows = [f"$\\pm{d}$ pixel{'s' if d > 1 else ''} & {pred(d):.2f} & {pm(*g(f'shift_{d}'))} \\\\" for d in (1, 2, 4)]
    table(out, "tab_shift", "\\begin{tabular}{@{}lcc@{}}\n\\toprule\nMotion & Predicted & Measured \\\\\n\\midrule\n"
          + f"none & -- & {pm(*g('corr_0'))} \\\\\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    # Q3
    rows = []
    nice = {"identity": "identity", "sqrt": "$\\sqrt v$", "gamma": "$v^{1/2.2}$", "log": "$\\log(1+20v)/\\log 21$", "square": "$v^2$",
            "sigmoid": "$1/(1+e^{-12(v-0.4)})$"}
    curv = {"identity": "affine", "sqrt": "concave", "gamma": "concave", "log": "concave", "square": "convex", "sigmoid": "neither"}
    for t in ("identity", "sqrt", "gamma", "log", "square", "sigmoid"):
        b = bias_curve(R, f"jensen_{t}", f"jensen_{t}_clean")[1]
        after = R.get("jensen_identity", lambda r: r["transform_after"][t])
        rows.append(f"{nice[t]} & {curv[t]} & ${b.min():+.3f}$ \\dots\\ ${b.max():+.3f}$ & {pm(*g(f'jensen_{t}'))} & {pm(*after)} & {pm(*g(f'jensen_{t}_clean'))} \\\\")
    table(out, "tab_jensen", "\\begin{tabular}{@{}llcccc@{}}\n\\toprule\n & & Bias from the target & \\multicolumn{3}{c}{PSNR in the domain of $T$ (dB)} \\\\\n"
          "\\cmidrule(l){4-6}\n$T$ & Shape & (min \\dots\\ max over $s$) & train on $T(y)$ & denoise, then $T$ & clean $T(s)$ \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    # Q4 clipping
    rows = []
    for sg in (25, 50):
        for a, b, lab in ((0, 0, "nothing clipped"), (1, 0, "input clipped"), (0, 1, "target clipped"), (1, 1, "both clipped")):
            n = f"clip_{sg}_in{a}_out{b}"
            dark = R.get(n, lambda r: r["test"]["bias_by_s"]["bias"][0] * 255)
            cal = pm(*R.get(n, lambda r: db(r["mse_calibrated"]))) if b else "--"
            rows.append((f"${sg}$" if (a, b) == (0, 0) else "") + f" & {lab} & {pm(*g(n))} & ${dark[0]:+.1f}$ & {cal} \\\\")
        if sg == 25:
            rows.append("\\addlinespace")
    table(out, "tab_clip", "\\begin{tabular}{@{}clccc@{}}\n\\toprule\n$\\sigma$ & Variant & PSNR (dB) & Bias, darkest bin & "
          "After inverting $s+\\beta(s)$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    # Q4 constant bias
    rows, M = [], g("corr_0", "mse")[0]
    for k in (5, 10, 20, 40):
        rows.append(f"{k} & target only & {db(M + (k / 255) ** 2):.2f} & {pm(*g(f'bias_{k}'))} & "
                    f"{num(255 * g(f'bias_{k}', 'mu_hat')[0])} & {pm(*R.get(f'bias_{k}', lambda r: db(r['test']['mse_mu_corrected'])))} \\\\")
    n = "bias_shared_20"
    rows.append(f"20 & input and target & {db(M + (20 / 255) ** 2):.2f} & {pm(*g(n))} & {num(255 * g(n, 'mu_hat')[0])} & "
                f"{pm(*R.get(n, lambda r: db(r['test']['mse_mu_corrected'])))} \\\\")
    table(out, "tab_mu", "\\begin{tabular}{@{}clcccc@{}}\n\\toprule\n$\\mu$ & Bias present in & Predicted & Measured & $\\hat\\mu$ from pairs & "
          "Corrected \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "figures"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R2, R3 = Results("images"), Results("nlos")
    jobs = [lambda: fig_main(R3, out), lambda: tab_main(R3, out), lambda: tab_ood(R3, out), lambda: fig_gallery(out),
            lambda: fig_corr(R2, R3, out), lambda: tab_corr(R2, R3, out), lambda: fig_budget(R3, out),
            lambda: fig_calibration(R3, out), lambda: tab_stress(R3, out), lambda: fig_bias2d(R2, out), lambda: tabs_2d(R2, out), lambda: tab_rng(out)]
    for j in jobs:
        try:
            j()
        except (KeyError, FileNotFoundError) as e:
            print("skipped (missing result):", e)
