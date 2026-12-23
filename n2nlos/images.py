"""Natural images for the controlled 2-D study.

The images are the samples that ship with scikit-image and with MATLAB's Image
Processing Toolbox; nothing is redistributed here.  To use your own data pass
``--images DIR`` (e.g. Kodak or BSD300): every 5th file becomes a test image.
"""
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MATLAB = os.environ.get("MATLAB_IMDATA", "")          # e.g. <matlabroot>/toolbox/images/imdata

# name -> integer down-sampling factor (large JPEGs are reduced to suppress their own noise)
TEST = {"sk": {"astronaut.png": 1, "camera.png": 1, "coffee.png": 1, "chelsea.png": 1, "rocket.jpg": 1,
               "motorcycle_left.png": 1},
        "ml": {"lighthouse.png": 1, "pears.png": 1, "llama.jpg": 2, "sherlock.jpg": 2, "yellowlily.jpg": 4,
               "parkavenue.jpg": 4}}
TRAIN = {"sk": {"brick.png": 1, "grass.png": 1, "gravel.png": 1, "moon.png": 1, "hubble_deep_field.jpg": 2,
                "ihc.png": 1},
         "ml": {"autumn.tif": 1, "baby.jpg": 6, "board.tif": 1, "car1.jpg": 6, "car2.jpg": 6, "car_1.jpg": 1,
                "car_2.jpg": 1, "car_3.jpg": 1, "car_4.jpg": 1, "concordaerial.png": 4,
                "concordorthophoto.png": 4, "fabric.png": 1, "flamingos.jpg": 2, "foosball.jpg": 6,
                "football.jpg": 1, "foggyroad.jpg": 4, "gantrycrane.png": 1, "greens.jpg": 1, "hallway.jpg": 6,
                "hands1.jpg": 1, "hestain.png": 1, "indiancorn.jpg": 2, "kobi.png": 3, "liftingbody.png": 1,
                "mandi.tif": 4, "micromarket.jpg": 6, "office_1.jpg": 2, "office_3.jpg": 2, "office_5.jpg": 2,
                "onion.png": 1, "peacock.jpg": 2, "pillsetc.png": 1, "pout.tif": 1, "saturn.png": 3,
                "sevilla.jpg": 3, "strawberries.jpg": 2, "tape.png": 1, "threads.png": 1, "tire.tif": 1,
                "tissue.png": 1, "toyobjects.png": 1, "toysnoflash.png": 2, "trailer.jpg": 2, "wagon.jpg": 2,
                "westconcordaerial.png": 1}}


def _gray(path, k=1):
    im = Image.open(path).convert("RGB")
    if k > 1:
        im = im.resize((im.width // k, im.height // k), Image.BOX)
    return np.asarray(im.convert("L"), np.float32) / 255


def _collect(table):
    import skimage
    root = {"sk": Path(skimage.__file__).parent / "data", "ml": Path(MATLAB)}
    return [_gray(root[src] / f, k) for src, files in table.items() for f, k in files.items()
            if (root[src] / f).exists()]


def load(images_dir=None, patch=64, n_patches=16000, crop=256, seed=0):
    """-> (training patches (P,1,64,64), test images (K,1,256,256)), values in [0,1]."""
    cached = Path(__file__).resolve().parents[1] / "cache" / "images2d.npz"
    if images_dir is None and cached.exists():
        z = np.load(cached)
        return tuple(torch.from_numpy(z[k].astype(np.float32) / 255) for k in ("train", "test")) + (int(z["n"]),)
    if images_dir:
        files = sorted(p for p in Path(images_dir).rglob("*") if p.suffix.lower() in (".png", ".jpg", ".tif", ".bmp"))
        test, train = [_gray(p) for p in files[::5]], [_gray(p) for i, p in enumerate(files) if i % 5]
    else:
        test, train = _collect(TEST), _collect(TRAIN)
    rng = np.random.default_rng(seed)
    area = np.array([im.size for im in train], float)
    out = np.empty((n_patches, 1, patch, patch), np.float32)
    for i, j in enumerate(rng.choice(len(train), n_patches, p=area / area.sum())):
        im = train[j]
        r, c = rng.integers(im.shape[0] - patch + 1), rng.integers(im.shape[1] - patch + 1)
        out[i, 0] = im[r:r + patch, c:c + patch]
    crops = []
    for im in test:
        r, c = (im.shape[0] - crop) // 2, (im.shape[1] - crop) // 2
        crops.append(im[r:r + crop, c:c + crop])
    crops = np.stack(crops)[:, None]
    if images_dir is None:
        cached.parent.mkdir(exist_ok=True)
        np.savez_compressed(cached, train=np.uint8(np.round(out * 255)), test=np.uint8(np.round(crops * 255)), n=len(train))
    return torch.from_numpy(out), torch.from_numpy(crops), len(train)
