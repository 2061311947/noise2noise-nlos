"""Procedural hidden scenes: depth and albedo maps on a grid facing the relay wall."""
import io
import math
import os
import string

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

GRID, EXTENT = 80, 1.0           # 80 x 80 surfels over 1 m x 1 m
_AX = (np.arange(GRID) + 0.5) / GRID * EXTENT - EXTENT / 2
V, U = np.meshgrid(_AX, _AX, indexing="ij")
# fonts bundled with matplotlib, so the scenes are the same on every platform
_FONT_DIR = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
_FONTS = ("DejaVuSans-Bold.ttf", "DejaVuSansMono-Bold.ttf", "DejaVuSerif-Bold.ttf", "DejaVuSerif-BoldItalic.ttf",
          "STIXGeneralBol.ttf")


def _font(rng, size):
    with open(os.path.join(_FONT_DIR, _FONTS[rng.integers(len(_FONTS))]), "rb") as fh:
        return ImageFont.truetype(io.BytesIO(fh.read()), size)


def _local(rng, spread=0.18, angle=math.pi):
    cu, cv = rng.uniform(-spread, spread, 2)
    a = rng.uniform(-angle, angle)
    du, dv = U - cu, V - cv
    return du * math.cos(a) + dv * math.sin(a), -du * math.sin(a) + dv * math.cos(a)


def _glyph(rng):
    im = Image.new("L", (GRID * 4, GRID * 4))
    ch = rng.choice(list(string.ascii_uppercase + string.digits))
    font = _font(rng, int(rng.uniform(0.45, 0.95) * GRID * 4))
    ImageDraw.Draw(im).text((GRID * 2, GRID * 2), str(ch), 255, font=font, anchor="mm")
    im = im.rotate(rng.uniform(-30, 30), resample=Image.BILINEAR,
                   translate=tuple(int(t) for t in rng.integers(-40, 41, 2)))
    mask = np.asarray(im.resize((GRID, GRID), Image.BOX), np.float32) / 255 > 0.5
    return mask, rng.uniform(-0.4, 0.4) * U + rng.uniform(-0.4, 0.4) * V


def _ellipsoid(rng):
    p, q = _local(rng)
    a, b = rng.uniform(0.1, 0.32, 2)
    d2 = (p / a) ** 2 + (q / b) ** 2
    return d2 < 1, -min(a, b) * np.sqrt(np.clip(1 - d2, 0, None))


def _slab(rng):
    p, q = _local(rng)
    a, b = rng.uniform(0.06, 0.32, 2)
    return (abs(p) < a) & (abs(q) < b), rng.uniform(-0.7, 0.7) * p + rng.uniform(-0.7, 0.7) * q


def _cylinder(rng):
    p, q = _local(rng)
    a, r = rng.uniform(0.15, 0.4), rng.uniform(0.04, 0.12)
    return (abs(p) < a) & (abs(q) < r), -np.sqrt(np.clip(r * r - q * q, 0, None)) + rng.uniform(-.4, .4) * p


def _torus(rng):
    p, q = _local(rng, 0.12)
    R, r = rng.uniform(0.16, 0.3), rng.uniform(0.04, 0.08)
    d = np.hypot(p, q * rng.uniform(1.0, 1.5)) - R
    return abs(d) < r, -np.sqrt(np.clip(r * r - d * d, 0, None))


def _blob(rng):
    f = gaussian_filter(rng.standard_normal((GRID, GRID)), rng.uniform(6, 11))
    f = f / f.std() - 6 * (U ** 2 + V ** 2)
    g = gaussian_filter(rng.standard_normal((GRID, GRID)), 10)
    return f > rng.uniform(0.2, 0.7), 0.07 * g / g.std()


PRIMITIVES = (_glyph, _glyph, _ellipsoid, _slab, _cylinder, _torus, _blob)


def _compose(parts):
    depth = np.full((GRID, GRID), np.inf, np.float32)
    albedo = np.zeros((GRID, GRID), np.float32)
    for mask, z, a in parts:
        front = mask & (z < depth)
        depth[front], albedo[front] = z[front], a
    return depth, albedo


def random_scene(rng):
    """1-3 random primitives centred at 0.85-1.2 m; returns (depth, albedo), depth=inf where empty."""
    while True:
        parts = []
        for _ in range(rng.integers(1, 4)):
            mask, z = PRIMITIVES[rng.integers(len(PRIMITIVES))](rng)
            parts.append((mask, z + rng.uniform(0.85, 1.2), rng.uniform(0.35, 1.0)))
        depth, albedo = _compose(parts)
        if (albedo > 0).sum() > 120:
            return np.clip(depth, 0.72, None), albedo


def _capsule(p0, p1, r):
    d = np.subtract(p1, p0)
    t = np.clip(((U - p0[0]) * d[0] + (V - p0[1]) * d[1]) / (d @ d), 0, 1)
    e = np.hypot(U - p0[0] - t * d[0], V - p0[1] - t * d[1])
    return e < r, -np.sqrt(np.clip(r * r - e * e, 0, None))


def humanoid(rng):
    """Posed figure made of capsules -- never used for training (shape-shift test)."""
    a = lambda lo, hi: math.radians(rng.uniform(lo, hi))
    step = lambda p, ang, l: (p[0] + l * math.sin(ang), p[1] + l * math.cos(ang))
    s = rng.uniform(0.85, 1.0)
    neck, hip = (0.0, -0.24 * s), (rng.uniform(-.03, .03), 0.08 * s)
    z0, segs = rng.uniform(0.9, 1.15), [((0, -0.36 * s), (0, -0.33 * s), 0.075 * s, 0.0), (neck, hip, 0.085 * s, 0.0)]
    for side in (-1, 1):
        ang = side * a(15, 140)
        elbow = step((side * 0.09 * s, neck[1] + 0.03), ang, 0.17 * s)
        segs += [((side * 0.09 * s, neck[1] + 0.03), elbow, 0.035 * s, rng.uniform(-.06, .06)),
                 (elbow, step(elbow, ang + side * a(-60, 80), 0.16 * s), 0.03 * s, rng.uniform(-.1, .05))]
        ang = side * a(2, 35)
        knee = step((hip[0] + side * 0.045 * s, hip[1]), ang, 0.2 * s)
        segs += [((hip[0] + side * 0.045 * s, hip[1]), knee, 0.045 * s, rng.uniform(-.04, .04)),
                 (knee, step(knee, ang - side * a(0, 30), 0.19 * s), 0.036 * s, rng.uniform(-.02, .08))]
    return _compose([(m, z + z0 + dz, 0.8) for (m, z), dz in
                     ((_capsule(np.array(p), np.array(q), r), dz) for p, q, r, dz in segs)])
