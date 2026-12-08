"""Plug-in attention modules shared by YOLOv8 and Faster R-CNN.

Every attention module takes the number of channels ``c1`` as first argument
(SimAM ignores it) and returns a tensor with the same shape as its input.

    SE, ECA, CBAM, CoordAtt, SimAM   attention modules (``ATTENTION``)
    <name>Id                         identity at initialisation: y = x + g * (A(x) - x), g = 0 at start
    WConcat                          fast-normalised weighted concatenation (BiFPN-style YOLO neck)
    DeformConvFromConv               deformable convolution initialised from a pretrained 3x3 conv
    BiFPN                            bidirectional weighted FPN for torchvision Faster R-CNN
"""
import math
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F


# Squeeze-and-Excitation
class SE(nn.Module):
    def __init__(self, c1, reduction=16):
        super().__init__()
        hidden = max(c1 // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(c1, hidden, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, c1, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(self.pool(x))


# Efficient Channel Attention
class ECA(nn.Module):
    def __init__(self, c1, gamma=2, b=1):
        super().__init__()
        t = int(abs((math.log2(c1) + b) / gamma))
        k = t if t % 2 else t + 1
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2))
        y = self.sigmoid(y.transpose(-1, -2).unsqueeze(-1))
        return x * y


# CBAM
class _CBAMChannel(nn.Module):
    def __init__(self, c1, reduction=16):
        super().__init__()
        hidden = max(c1 // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(c1, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, c1, 1, bias=False),
        )

    def forward(self, x):
        avg = self.mlp(F.adaptive_avg_pool2d(x, 1))
        mx = self.mlp(F.adaptive_max_pool2d(x, 1))
        return x * torch.sigmoid(avg + mx)


class _CBAMSpatial(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        s = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
        self.last_map = torch.sigmoid(self.conv(s))
        return x * self.last_map


class CBAM(nn.Module):
    def __init__(self, c1, reduction=16, kernel_size=7):
        super().__init__()
        self.ca = _CBAMChannel(c1, reduction)
        self.sa = _CBAMSpatial(kernel_size)

    def forward(self, x):
        return self.sa(self.ca(x))


# Coordinate Attention
class CoordAtt(nn.Module):
    def __init__(self, c1, reduction=32):
        super().__init__()
        mip = max(8, c1 // reduction)
        self.conv1 = nn.Conv2d(c1, mip, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.Hardswish()
        self.conv_h = nn.Conv2d(mip, c1, 1)
        self.conv_w = nn.Conv2d(mip, c1, 1)

    def forward(self, x):
        _, _, h, w = x.shape
        x_h = x.mean(3, keepdim=True)
        x_w = x.mean(2, keepdim=True).permute(0, 1, 3, 2)
        y = self.act(self.bn1(self.conv1(torch.cat([x_h, x_w], 2))))
        y_h, y_w = torch.split(y, [h, w], 2)
        a_h = torch.sigmoid(self.conv_h(y_h))
        a_w = torch.sigmoid(self.conv_w(y_w.permute(0, 1, 3, 2)))
        return x * a_h * a_w


# SimAM (parameter-free)
class SimAM(nn.Module):
    def __init__(self, c1=None, e_lambda=1e-4):
        super().__init__()
        self.e_lambda = e_lambda

    def forward(self, x):
        n = x.shape[2] * x.shape[3] - 1
        d = (x - x.mean(dim=(2, 3), keepdim=True)).pow(2)
        v = d.sum(dim=(2, 3), keepdim=True) / n
        e_inv = d / (4 * (v + self.e_lambda)) + 0.5
        return x * torch.sigmoid(e_inv)


ATTENTION = {"SE": SE, "ECA": ECA, "CBAM": CBAM, "CoordAtt": CoordAtt, "SimAM": SimAM}


# Identity-preserving versions
class ResGate(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x + self.gate * (self.inner(x) - x)


def _make_identity_version(name, cls):
    def __init__(self, c1=None, *args, **kwargs):
        ResGate.__init__(self, cls(c1, *args, **kwargs))
    new = type(name + "Id", (ResGate,), {"__init__": __init__, "__module__": __name__})
    new.__qualname__ = name + "Id"
    globals()[name + "Id"] = new
    return new


ATTENTION_ID = {n + "Id": _make_identity_version(n, c) for n, c in ATTENTION.items()}


# Weighted concatenation for the BiFPN-style YOLO neck
class WConcat(nn.Module):
    def __init__(self, dimension=1, n=0, eps=1e-4):
        super().__init__()
        self.d, self.n, self.eps = dimension, n, eps
        if n:
            self.w = nn.Parameter(torch.ones(n, dtype=torch.float32))

    def forward(self, x):
        if not self.n:
            return torch.cat(x, self.d)
        w = F.relu(self.w)
        w = w / (w.sum() + self.eps)
        return torch.cat([w[i] * t for i, t in enumerate(x)], self.d)


# Deformable convolution (v1) initialised from a pretrained 3x3 conv
class DeformConvFromConv(nn.Module):
    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        from torchvision.ops import DeformConv2d
        k = conv.kernel_size[0]
        self.offset = nn.Conv2d(conv.in_channels, 2 * k * k, k, stride=conv.stride,
                                padding=conv.padding, dilation=conv.dilation, bias=True)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self.dcn = DeformConv2d(conv.in_channels, conv.out_channels, k, stride=conv.stride,
                                padding=conv.padding, dilation=conv.dilation,
                                groups=conv.groups, bias=conv.bias is not None)
        with torch.no_grad():
            self.dcn.weight.copy_(conv.weight)
            if conv.bias is not None:
                self.dcn.bias.copy_(conv.bias)

    def forward(self, x):
        return self.dcn(x, self.offset(x))


# BiFPN neck for torchvision Faster R-CNN (one bidirectional layer)
class _Fuse(nn.Module):
    def __init__(self, n, ch, eps=1e-4):
        super().__init__()
        self.w = nn.Parameter(torch.ones(n))
        self.eps = eps
        self.conv = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False),
            nn.Conv2d(ch, ch, 1, bias=False),
            nn.BatchNorm2d(ch), nn.SiLU(inplace=True))

    def forward(self, xs):
        w = F.relu(self.w)
        w = w / (w.sum() + self.eps)
        return self.conv(sum(w[i] * x for i, x in enumerate(xs)))


class BiFPN(nn.Module):
    def __init__(self, in_channels_list=(256, 512, 1024, 2048), out_channels=256):
        super().__init__()
        self.lateral = nn.ModuleList(nn.Conv2d(c, out_channels, 1) for c in in_channels_list)
        L = len(in_channels_list)
        self.td = nn.ModuleList(_Fuse(2, out_channels) for _ in range(L - 1))
        self.bu = nn.ModuleList(_Fuse(3, out_channels) for _ in range(L - 2))
        self.bu_last = _Fuse(2, out_channels)
        self.out_channels = out_channels

    def forward(self, x):
        names = list(x.keys())
        p = [lat(f) for lat, f in zip(self.lateral, x.values())]
        L = len(p)
        td = [None] * L
        td[-1] = p[-1]
        for i in range(L - 2, -1, -1):
            up = F.interpolate(td[i + 1], size=p[i].shape[-2:], mode="nearest")
            td[i] = self.td[i]([p[i], up])
        out = [None] * L
        out[0] = td[0]
        for i in range(1, L):
            down = F.max_pool2d(out[i - 1], 2, ceil_mode=True)
            down = F.interpolate(down, size=p[i].shape[-2:], mode="nearest") if down.shape[-2:] != p[i].shape[-2:] else down
            out[i] = self.bu[i - 1]([p[i], td[i], down]) if i < L - 1 else self.bu_last([p[i], down])
        res = OrderedDict((k, v) for k, v in zip(names, out))
        res["pool"] = F.max_pool2d(out[-1], 1, 2, 0)
        return res