# Noise2Noise around the corner

**When can a second noisy exposure replace a clean target in photon-starved non-line-of-sight (NLOS) imaging?**

Final project for *Machine Learning Theory* (Fall 2026), based on
[Noise2Noise](https://proceedings.mlr.press/v80/lehtinen18a.html) (Lehtinen et al., ICML 2018).

![Reconstructions at one signal photon per scan point](docs/gallery.png)

NLOS cameras see around corners by timing single photons that bounced three times. Few photons return, so clean
training data cost hours of laser time, while a second noisy exposure is almost free. This repository asks when that
second exposure is enough, and what a network learns when the pair is *not* independent, unbiased and linear.

## The idea in one formula

For a target `y` with conditional bias `beta = E[y | s, x] - s`, training with squared loss gives

```
f_N2N(x) = E[s | x] + E[beta | x]          risk = best possible + E || E[beta | x] ||^2
```

| Imperfect pair | What the network learns | Can it be undone? |
|---|---|---|
| target shares a fraction `rho` of the input noise | `(1 - rho) f* + rho x`, risk `(1 - rho^2) M + rho^2 V` | `(f - rho x) / (1 - rho)`: works well on images, in NLOS only for small `rho` |
| target transformed by `T` (e.g. square root) | off by the Jensen gap; sign = curvature of `T` | better avoided: denoise first, transform later |
| target clipped after subtracting ambient light `b < 1` | off by `b exp(-(s + b))` | approximately: invert a monotone map |
| constant bias `mu` | off by `mu`, risk `M + mu^2` | only if input and target do not share it |
| scene moved between the exposures | ideal output blurred by the motion | no |

All predictions are free of fitted parameters and are tested against trained networks.

## Earlier work

Using Noise2Noise for NLOS is not new. [Pei et al. (Optics Express 2021)](https://doi.org/10.1364/OE.439372) train a 3-D
Noise2Noise network on adjacent frames of a SPAD array, and Virtual Scanning (Cui et al., NeurIPS 2024) trains without
paired data. That a saturated or tone-mapped target is biased is noted in the Noise2Noise paper itself (Sections 3.2 and
3.3), and [Tinits and Mann (SIGGRAPH Asia 2025)](https://arxiv.org/abs/2512.24794) bound this bias for rendering.

What this repository adds is an analysis of when a noisy pair is valid for photon counts: closed forms for shared photons
and clipping, whether each error can be repaired, and tests of the predictions against trained networks.

## Main results

**Noisy targets match clean targets.** Reconstruction PSNR in dB on 32 unseen scenes, mean of three seeds:

| Signal photons per scan point | 1 | 3 | 10 | 30 | 100 |
|---|---|---|---|---|---|
| No denoising | 13.0 | 18.6 | 24.9 | 30.8 | 37.7 |
| Best classical filter, width and gain tuned per level | 24.2 | 27.5 | 31.3 | 35.1 | 39.4 |
| U-Net, clean targets | 35.1 | 38.5 | 41.2 | 43.8 | 45.7 |
| U-Net, noisy targets (Noise2Noise) | 34.9 | 38.2 | 41.1 | 43.5 | 45.5 |
| U-Net, one scan per scene, photons split at random | 34.9 | 38.1 | 41.0 | 43.7 | 45.6 |

The first two networks see fresh noise at every step; the last row is the realistic case, one stored scan per training scene.
Depth accuracy is a different story: from ten photons per point on, the raw data are slightly better than the denoised data (1.40 against 1.45 cm), because the light-cone transform already averages over 4096 scan points.

**Correlated pairs follow the formula.** Nothing is fitted; only the `rho = 0` end point is measured:

| `rho` | 0 | 0.1 | 0.25 | 0.5 | 0.75 | 0.9 | 1 |
|---|---|---|---|---|---|---|---|
| Images, predicted PSNR | 30.69 | 30.27 | 28.54 | 25.17 | 22.38 | 20.99 | 20.17 |
| Images, measured | 30.69 | 30.26 | 28.52 | 25.15 | 22.35 | 20.96 | 20.17 |
| NLOS, predicted noise reduction (dB) | 19.6 | 16.8 | 11.4 | 5.9 | 2.5 | 0.9 | 0.0 |
| NLOS, measured | 19.6 | 16.6 | 11.4 | 6.3 | 3.0 | 1.5 | -0.1 |

The sign does not matter: `rho = -0.5` gives 25.12 dB, `rho = +0.5` gives 25.15 dB.

![Theory and experiment for correlated pairs](docs/correlation.png)

**Touching the target is what hurts.** At 10 photons per point: square-root targets 25.2 dB (clean square root: 38.5), clipping after ambient subtraction 36.2 dB (without clipping: 39.0), and L1 loss returns an empty scene (16.9 dB).

![Bias of the learned photon rate](docs/calibration.png)

**Two surprises.**

- *Consecutive `torch.poisson` calls on the GPU are correlated.* Each call advances the random stream by 20 numbers but uses about `rate` of them (for rates below 64), so for rates above roughly 15 two draws in a row share random numbers; the measured correlation is 0.34 at rate 30 and 0.67 at rate 60 (PyTorch 2.14.1). Used as a Noise2Noise pair, this cost 1.9 dB: the theory predicts 27.9 dB, the network reached 27.9 dB, and with separate generators it reaches 29.8 dB (clean targets: 29.9). See `experiments/rng_overlap.py`.
- *A hypothesis that failed.* A linear model suggests about 10 exposures per scene for a fixed budget of 128 exposures. The networks prefer two exposures and more scenes (transient PSNR 44.7 dB with 64 x 2 against 43.8 dB with 16 x 8, image PSNR 39.1 against 37.5 dB), in line with what the Noise2Noise paper found for photographs.

Every number comes from a JSON file in [`results/`](results), one file per trained network.

## Layout

```
n2nlos/        library: theory.py (closed forms), scenes.py + render.py (simulator), recon.py (LCT, f-k migration),
               models.py, losses.py, metrics.py, images.py
experiments/   nlos.py (main project), images2d.py (controlled study), figures.py (all figures and tables)
tests/         Monte-Carlo checks of every formula, checks of the renderer and of both reconstructions
results/       raw result files and figures
assets/        one transient from an independent renderer (Stanford bunny)
```

## Reproduce

```bash
pip install -r requirements.txt          # Python 3.9+, a CUDA GPU with 6 GB or more
python tests/test_theory.py              # seconds, CPU
python tests/test_physics.py
python experiments/nlos.py all images    # renders 2048 scenes on first use, trains 91 small networks
python experiments/images2d.py all       # 129 networks; add --images DIR to use your own pictures
python experiments/rng_overlap.py        # the random-number finding described above
python experiments/figures.py
```

`--shard i/n` splits the work over several processes; finished runs are skipped, so an interrupted job can be restarted.
The image study uses sample pictures that ship with scikit-image and MATLAB. They are not redistributed here; set
`MATLAB_IMDATA` or pass `--images DIR` (for example Kodak or BSD300).

Notes on the stored results. The overlap and budget runs were made before the pairs were given separate random
generators. They use 10 photons per scan point, where 99.99 % of all bins have a rate below 7 and consecutive draws are
uncorrelated, so they were not repeated; every other run that draws its pair with two Poisson calls was. In the split runs
about one stored count in 10^7 exceeded 255 and wrapped around; the code now clips such counts. The classical baselines
with a free gain and the prediction in `rng_overlap.json` were computed after the trainings.

## Limits

All photons are simulated. The renderer ignores occlusion inside the hidden scene, higher-order bounces, detector dead
time and pile-up. The baselines are tuned classical filters, not the best published NLOS networks.

## Credits

The light-cone transform follows O'Toole et al. (Nature 2018) and the f-k migration follows Lindell et al. (ACM TOG
2019); both were re-implemented from the papers. The 2-D network is the U-Net of the Noise2Noise paper. MIT licence.
