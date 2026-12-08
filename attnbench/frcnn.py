"""Faster R-CNN (ResNet-50-FPN, torchvision) variants with the same attention modules as YOLOv8.

Insertion points mirror the YOLO variants:
    ResNet layer2 = C3 (stride 8)  <->  YOLO P3
    ResNet layer3 = C4 (stride 16) <->  YOLO P4
    ResNet layer4 = C5 (stride 32) <->  YOLO P5
"""
import torch.nn as nn
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from . import modules as am

RESNET_CH = {"layer1": 256, "layer2": 512, "layer3": 1024, "layer4": 2048}
POSITIONS = {
    "none": [],
    "backbone": ["layer2", "layer3", "layer4"],
    "p3": ["layer2"],
    "p4p5": ["layer3", "layer4"],
    "all": ["layer1", "layer2", "layer3", "layer4"],
}
# Fewer proposals and sampled RoIs during training only (test-time settings unchanged).
FAST_KW = dict(rpn_pre_nms_top_n_train=1000, rpn_post_nms_top_n_train=1000,
               rpn_batch_size_per_image=256, box_batch_size_per_image=256)


def variant_name(attention=None, position="backbone", dcn=False, bifpn=False):
    s = "frcnn_r50_" + (attention or ("DCN" if dcn else "base"))
    if attention and dcn:
        s += "_DCN"
    if attention and position != "backbone":
        s += f"_{position}"
    return s + ("_bifpn" if bifpn else "")


def build_frcnn(num_classes, attention=None, position="backbone", dcn=False, bifpn=False,
                pretrained=True, imgsz=640, trainable_layers=3, fast=False):
    """``num_classes`` includes the background class."""
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT" if pretrained else None, weights_backbone=None,
                                    trainable_backbone_layers=trainable_layers,
                                    min_size=imgsz, max_size=imgsz, **(FAST_KW if fast else {}))
    in_f = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_f, num_classes)
    body = model.backbone.body
    if dcn:
        for lname in ["layer3", "layer4"]:
            for blk in getattr(body, lname):
                blk.conv2 = am.DeformConvFromConv(blk.conv2)
    if attention:
        cls = {**am.ATTENTION, **am.ATTENTION_ID}[attention]
        for lname in POSITIONS[position]:
            setattr(body, lname, nn.Sequential(getattr(body, lname), cls(RESNET_CH[lname])))
    if bifpn:
        model.backbone.fpn = am.BiFPN(tuple(RESNET_CH.values()), 256)
    return model


def count_params(model):
    return sum(p.numel() for p in model.parameters())
