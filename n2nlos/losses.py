"""Training losses.

L2 and the Poisson negative log-likelihood are Bregman divergences, so both are
minimised by the conditional mean E[y|x] (Banerjee et al., 2005) and are safe with
zero-mean noisy targets.  L1 is minimised by the conditional median and is not.
``weight`` may depend on the input x, never on the noisy target y.
"""
import torch


def l2(f, y, weight=1.0):
    return (weight * (f - y) ** 2).mean()


def l1(f, y, weight=1.0):
    return (weight * (f - y).abs()).mean()


def poisson_nll(f, y, weight=1.0):
    return (weight * (f - y * torch.log(f))).mean()


LOSSES = {"l2": l2, "l1": l1, "pnll": poisson_nll}
