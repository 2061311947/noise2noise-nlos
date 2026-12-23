"""Networks: the U-Net of Lehtinen et al. (2018, Table 2) and a light 3-D U-Net for transients."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv(cin, cout, dim=2, stride=1):
    layer = (nn.Conv2d if dim == 2 else nn.Conv3d)(cin, cout, 3, stride=stride, padding=1)
    nn.init.kaiming_normal_(layer.weight, a=0.1)
    nn.init.zeros_(layer.bias)
    return nn.Sequential(layer, nn.LeakyReLU(0.1, inplace=True))


class UNet2d(nn.Module):
    """Same layer table as the Noise2Noise appendix (no normalisation layers)."""

    def __init__(self, channels=1):
        super().__init__()
        c = 48
        self.e0, self.e1 = _conv(channels, c), _conv(c, c)
        self.enc = nn.ModuleList([_conv(c, c) for _ in range(4)])
        self.mid = _conv(c, c)
        self.dec = nn.ModuleList(
            [nn.Sequential(_conv(2 * c, 2 * c), _conv(2 * c, 2 * c))]
            + [nn.Sequential(_conv(3 * c, 2 * c), _conv(2 * c, 2 * c)) for _ in range(3)])
        self.out = nn.Sequential(_conv(2 * c + channels, 64), _conv(64, 32),
                                 nn.Conv2d(32, channels, 3, padding=1))

    def forward(self, x):
        skips = [x]
        h = F.max_pool2d(self.e1(self.e0(x)), 2)
        for conv in self.enc:
            skips.append(h)
            h = F.max_pool2d(conv(h), 2)
        h = self.mid(h)
        for conv in self.dec:
            h = conv(torch.cat([F.interpolate(h, scale_factor=2), skips.pop()], 1))
        return self.out(torch.cat([F.interpolate(h, scale_factor=2), skips.pop()], 1))


def _unshuffle(x):
    b, _, t, h, w = x.shape
    x = x.view(b, t // 2, 2, h // 2, 2, w // 2, 2)
    return x.permute(0, 2, 4, 6, 1, 3, 5).reshape(b, 8, t // 2, h // 2, w // 2)


def _shuffle(x):
    b, _, t, h, w = x.shape
    x = x.view(b, 2, 2, 2, t, h, w).permute(0, 4, 1, 5, 2, 6, 3)
    return x.reshape(b, 1, 2 * t, 2 * h, 2 * w)


class TransientUNet(nn.Module):
    """Photon counts (B,1,T,H,W) -> estimated photon rate of the same shape.

    The *input* is passed through sqrt(x+3/8): transforming the input is harmless,
    because E[y|x] = E[y|g(x)] for any invertible g.  The *output* stays in linear
    photon counts, because transforming the target is what breaks Noise2Noise.
    ``signed=True`` allows negative outputs (needed for background-subtracted targets).
    """

    def __init__(self, base=32, signed=False):
        super().__init__()
        a, b, c = base, base * 3 // 2, base * 2
        self.signed = signed
        self.e1 = nn.Sequential(_conv(9, a, 3), _conv(a, a, 3))
        self.e2 = nn.Sequential(_conv(a, b, 3, 2), _conv(b, b, 3))
        self.e3 = nn.Sequential(_conv(b, c, 3, 2), _conv(c, c, 3), _conv(c, c, 3))
        self.d2 = nn.Sequential(_conv(b + c, b, 3), _conv(b, b, 3))
        self.d1 = nn.Sequential(_conv(a + b + 9, a, 3), _conv(a, a, 3))
        self.out = nn.Conv3d(a, 8, 3, padding=1)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        level = x.mean((1, 2, 3, 4), keepdim=True).clamp_min(1e-6)
        g = _unshuffle(torch.sqrt(x.clamp_min(0) + 0.375))
        g = torch.cat([g, torch.log10(level).expand(-1, 1, *g.shape[2:])], 1)
        h1 = self.e1(g)
        h2 = self.e2(h1)
        h3 = self.e3(h2)
        h2 = self.d2(torch.cat([F.interpolate(h3, scale_factor=2), h2], 1))
        h1 = self.d1(torch.cat([F.interpolate(h2, scale_factor=2), h1, g], 1))
        u = _shuffle(self.out(h1)).float()
        return level * (u if self.signed else F.softplus(u) + 1e-4)
