"""Parameters, GFLOPs and latency."""
import time

import torch

from . import modules as am


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def gflops(fn, *args):
    """GFLOPs counted by torch.utils.flop_counter (convolutions and matrix products only;
    pooling, sigmoid and element-wise operations are not counted)."""
    from torch.utils.flop_counter import FlopCounterMode
    fc = FlopCounterMode(display=False)
    with fc, torch.no_grad():
        fn(*args)
    return fc.get_total_flops() / 1e9


def gflops_frcnn(model, imgsz=640, device="cpu"):
    """GFLOPs of backbone + neck + RPN head on a 3 x imgsz x imgsz input (RoI head excluded).
    Deformable convolutions are added analytically."""
    extra, hooks = [0], []

    def hook(m, i, o):
        c = m.dcn
        extra[0] += 2 * (c.in_channels // c.groups) * c.kernel_size[0] * c.kernel_size[1] * o.numel()

    for m in model.modules():
        if isinstance(m, am.DeformConvFromConv):
            hooks.append(m.register_forward_hook(hook))
    model = model.eval().to(device)
    x = torch.zeros(1, 3, imgsz, imgsz, device=device)

    def f(t):
        feats = model.backbone(t)
        model.rpn.head(list(feats.values()))

    g = gflops(f, x)
    for h in hooks:
        h.remove()
    return g + extra[0] / 1e9


def yolo_end2end(model, conf=0.25, iou=0.7):
    """Forward pass + NMS for an Ultralytics DetectionModel."""
    from ultralytics.utils.nms import non_max_suppression

    def f(x):
        y = model(x)
        return non_max_suppression(y[0] if isinstance(y, (list, tuple)) else y, conf, iou)
    return f


@torch.no_grad()
def latency_ms(fn, x, warmup=20, iters=100):
    for _ in range(warmup):
        fn(x)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn(x)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1000
