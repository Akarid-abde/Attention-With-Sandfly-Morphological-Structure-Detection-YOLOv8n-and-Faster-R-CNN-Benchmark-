import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attnbench import modules as am  # noqa: E402


@pytest.mark.parametrize("name", list(am.ATTENTION))
def test_shape_is_preserved(name):
    x = torch.randn(2, 64, 20, 24)
    assert am.ATTENTION[name](64)(x).shape == x.shape


@pytest.mark.parametrize("name", list(am.ATTENTION_ID))
def test_identity_versions_start_as_identity(name):
    x = torch.randn(2, 64, 16, 16)
    assert torch.allclose(am.ATTENTION_ID[name](64).eval()(x), x)


def test_simam_has_no_parameters():
    assert sum(p.numel() for p in am.SimAM().parameters()) == 0


def test_wconcat_default_is_plain_concat():
    a, b = torch.randn(1, 3, 4, 4), torch.randn(1, 5, 4, 4)
    assert torch.equal(am.WConcat()([a, b]), torch.cat([a, b], 1))


def test_yolo_baseline_matches_official_yolov8():
    pytest.importorskip("ultralytics")
    from ultralytics.nn.tasks import DetectionModel
    from attnbench import yolo as yb
    ours = DetectionModel(yb.build_yaml(80, "n")[0], verbose=False)
    official = DetectionModel("yolov8n.yaml", verbose=False)
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(ours) == count(official)


@pytest.mark.parametrize("att", list(am.ATTENTION))
def test_yolo_variants_build(att):
    pytest.importorskip("ultralytics")
    from ultralytics.nn.tasks import DetectionModel
    from attnbench import yolo as yb
    m = DetectionModel(yb.build_yaml(3, "n", att)[0], verbose=False)
    out = m.eval()(torch.zeros(1, 3, 64, 64))
    assert out is not None


def test_ground_truth_scores_one(tmp_path):
    pytest.importorskip("pycocotools")
    from attnbench.evaluate import coco_eval
    gt = {"images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 100}],
          "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 40, 40], "area": 1600, "iscrowd": 0}],
          "categories": [{"id": 1, "name": "obj"}]}
    f = tmp_path / "gt.json"
    f.write_text(json.dumps(gt))
    dets = [dict(image_id=1, category_id=1, bbox=[10, 10, 40, 40], score=1.0)]
    assert coco_eval(f, dets, ["obj"])["mAP50-95"] == pytest.approx(1.0)
