import numpy as np
import torch
from skimage.metrics import structural_similarity


def psnr(est, ref, peak=1.0):
    return float(10 * torch.log10(peak ** 2 / ((est - ref) ** 2).mean()))


def ssim(est, ref):
    return float(structural_similarity(ref.cpu().numpy().astype(np.float64),
                                       est.cpu().numpy().astype(np.float64), data_range=1.0))
