"""Controlled benchmark of attention modules in YOLOv8 and Faster R-CNN."""
from .modules import ATTENTION, ATTENTION_ID
from .data import prepare_dataset
from .train import Benchmark, DEFAULT_CFG, merge_cfg

__version__ = "1.0.0"
__all__ = ["ATTENTION", "ATTENTION_ID", "prepare_dataset", "Benchmark", "DEFAULT_CFG", "merge_cfg"]
