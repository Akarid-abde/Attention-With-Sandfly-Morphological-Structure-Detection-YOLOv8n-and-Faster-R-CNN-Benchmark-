# Attention-With-Sandfly-Morphological-Structure-Detection-YOLOv8n-and-Faster-R-CNN-Benchmark-
Controlled benchmark of attention modules (SE, ECA, CBAM, CoordAtt, SimAM) in YOLOv8 and Faster R-CNN on your own YOLO-format dataset: same weights, recipe and evaluation, multiple seeds, paired bootstrap intervals.
# Attention Detection Benchmark

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/attention-detection-benchmark/blob/main/notebooks/attention_benchmark_colab.ipynb)

A controlled benchmark to test whether an attention module really improves an object detector on **your own dataset**.

The baseline and every attention variant are trained with the same data split, the same pretrained weights, the same training recipe and the same evaluation code, so that any difference can be attributed to the module. Every configuration is trained with several seeds, and each variant is compared with the baseline of the **same seed** on the **same test images**, with a 95% interval that accounts for both run-to-run variation and the finite test set.

## What is included

| Component | Details |
|---|---|
| Attention modules | SE, ECA, CBAM, Coordinate Attention (CoordAtt), SimAM, and identity-at-initialisation versions (`SEId`, `ECAId`, ...) |
| Detectors | YOLOv8 (Ultralytics, scales n/s/m/l/x) and Faster R-CNN ResNet-50-FPN (torchvision) |
| Other variants | BiFPN-style weighted neck for YOLOv8; deformable convolution and BiFPN neck for Faster R-CNN |
| Insertion | after the three backbone outputs (P3, P4, P5 / C3, C4, C5) by default; other positions available |
| Pretrained weights | COCO weights are re-indexed so that every variant receives the same pretrained tensors as the baseline |
| Evaluation | one protocol for both detectors: predictions exported in COCO format and scored with pycocotools (mAP50-95, mAP50, mAP75, AP by object size, AR100, AP per class) |
| Statistics | mean and standard deviation over seeds; paired change from the baseline with a two-level bootstrap (seeds and test images); decision against a practical margin |
| Cost | parameters, GFLOPs, latency and FPS (batch 1, including NMS) |
| Robustness | runs can be interrupted and resumed; finished runs are skipped |

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/attention-detection-benchmark.git
cd attention-detection-benchmark
pip install -r requirements.txt
```

A GPU is strongly recommended. In Google Colab, open the notebook with the badge above.

## Dataset format

Use the standard **YOLO format** with a `data.yaml` that defines `train`, `val`, `test` and `names`:

```
my_dataset/
├── data.yaml
├── train/images/   train/labels/
├── valid/images/   valid/labels/
└── test/images/    test/labels/
```

```yaml
path: .
train: train/images
val: valid/images
test: test/images
names: [class_a, class_b, class_c]
```

Labels can be boxes (`class xc yc w h`) or polygons (converted to their enclosing box). A YOLOv8 export from Roboflow or CVAT works directly.

The first run writes a COCO annotation file (`_annotations.coco.json`) next to each `images` folder. Faster R-CNN and the evaluation use these files, so both detectors see exactly the same images and boxes.

```bash
python scripts/prepare_dataset.py --data my_dataset/data.yaml
```

## Quick start

Check that everything works on a tiny synthetic dataset:

```bash
python scripts/make_toy_dataset.py --out toy_data
python scripts/run_benchmark.py --data toy_data/data.yaml --out runs_toy --config configs/quick_test.yaml
python scripts/summarize.py --out runs_toy
```

Run the full benchmark on your data:

```bash
python scripts/run_benchmark.py --data my_dataset/data.yaml --out runs_benchmark
python scripts/summarize.py --out runs_benchmark --margin 1.0
```

Only one detector, or other seeds:

```bash
python scripts/run_benchmark.py --data my_dataset/data.yaml --detectors yolo --seeds 0 1 2 3 4
```

From Python:

```python
from attnbench import Benchmark
bench = Benchmark("my_dataset/data.yaml", "runs_benchmark", {"modules": ["SE", "CBAM"], "seeds": [0, 1, 2]})
bench.run(detectors=["yolo", "frcnn"])
```

## Configuration

All settings are in [`configs/default.yaml`](configs/default.yaml); any key you leave out keeps its default.

| Key | Default | Meaning |
|---|---|---|
| `seeds` | `[0, 1, 2]` | every configuration is trained once per seed |
| `modules` | all five | attention modules to test |
| `position` | `backbone` | where the modules are inserted |
| `match_head_init` | `true` | all YOLO variants of one seed start from the same random detection head |
| `yolo.scale` | `n` | YOLOv8 size |
| `yolo.epochs`, `batch`, `patience`, `lr0` | 100, 16, 30, 0.01 | YOLOv8 recipe (SGD) |
| `yolo.bifpn_variant` | `true` | also train the BiFPN-style neck |
| `yolo.ultralytics_val` | `true` | also report the Ultralytics validator, for comparison only |
| `frcnn.modules` | same as `modules` | e.g. `[SE]` to test one module in Faster R-CNN |
| `frcnn.epochs`, `batch`, `lr`, `patience` | 50, 4, 0.01, 15 | Faster R-CNN recipe (SGD, warm-up, cosine decay) |

## Outputs

```
runs_benchmark/
├── data_abs.yaml
├── weights/                      variant checkpoints before training (+ .init.json)
├── runs/yolo/<variant>_s<seed>/  Ultralytics run, best.pt, test_dets_coco.json
├── runs/frcnn/<variant>_s<seed>/ best.pth, train_log.json, test_dets_coco.json
└── results/
    ├── config.json
    ├── runs.csv                  one row per run: metrics, AP per class, cost
    ├── summary_mean_std.csv      mean and standard deviation over seeds
    ├── paired_differences.csv    change from the baseline with 95% interval and decision
    └── paired_differences.png
```

`paired_differences.csv` classifies each variant against the practical margin `--margin` (in mAP50-95 points). Fix the margin **before** looking at the results:

| Decision | 95% interval |
|---|---|
| better / worse beyond margin | entirely above +margin / below −margin |
| equivalent within margin | entirely between −margin and +margin |
| higher / lower | excludes zero, but not shown beyond the margin |
| inconclusive | contains zero and extends beyond the margin |

## Adding your own module

Any `nn.Module` whose first argument is the number of channels and which returns a tensor of the same shape can be added:

```python
import torch.nn as nn
from attnbench import modules as am
import attnbench.yolo  # registers the modules in Ultralytics

class MyAttention(nn.Module):
    def __init__(self, c1):
        super().__init__()
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c1, c1, 1), nn.Sigmoid())
    def forward(self, x):
        return x * self.gate(x)

am.ATTENTION["MyAttention"] = MyAttention
import ultralytics.nn.tasks as t; setattr(t, "MyAttention", MyAttention)
```

Then add `"MyAttention"` to `modules` in the configuration.

## Tests

```bash
python -m pytest -q tests
```

The tests check that every module preserves the tensor shape, that the YOLOv8 baseline has exactly the parameters of the official model, and that submitting the ground truth as predictions gives an mAP of 1.0.

## Citation

If you use this code, please cite:

```bibtex
@article{akarid2026attention,
  title   = {Backbone Attention Modules Did Not Improve Sandfly Morphological Structure Detection
             in a Controlled YOLOv8n and Faster R-CNN Benchmark},
  author  = {Akarid, Abderrahim and Ait El Asri, Smail and El Adib, Samir and Raissouni, Naoufal},
  journal = {International Journal of Intelligent Engineering and Systems},
  year    = {2026},
  note    = {Under review}
}
```

## License

MIT, see [LICENSE](LICENSE). YOLOv8 is distributed by Ultralytics under the AGPL-3.0 licence; check its terms before commercial use.
