from __future__ import annotations

import pytest
import torch

from ai_image_detector.models.hybrid_detector import HybridDetector
from ai_image_detector.models.univfd import UnivFD, load_partial_state

from .conftest import TINY_CLIP


@pytest.fixture
def model():
    torch.manual_seed(0)
    return UnivFD(None, clip_config=TINY_CLIP).eval()


def test_forward_shape_and_feature_dim(model):
    x = torch.randn(2, 3, 224, 224)
    assert model(x).shape == (2,)
    assert model.encode(x).shape == (2, 768)


def test_official_head_loads_strictly(model, head_file, tmp_path):
    model.load_official_head(head_file, expected_sha256=None)
    assert torch.equal(model.fc.weight, torch.load(head_file)["weight"])
    with pytest.raises(ValueError, match="SHA-256"):
        model.load_official_head(head_file, expected_sha256="0" * 64)
    bad = tmp_path / "bad.pth"
    torch.save({"weight": torch.zeros(1, 512), "bias": torch.zeros(1)}, bad)
    with pytest.raises(ValueError, match="shapes"):
        model.load_official_head(bad, expected_sha256=None)


def test_staged_freezing(model):
    model.set_trainable_blocks(0)
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    assert names == {"fc.weight", "fc.bias"}
    model.set_trainable_blocks(2)
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    assert any(".encoder.layers.3." in n for n in names) and any(".encoder.layers.2." in n for n in names)
    assert not any(".encoder.layers.1." in n for n in names)
    assert "backbone.visual_projection.weight" in names
    model.set_trainable_blocks(-1)
    assert all(p.requires_grad for p in model.parameters())


def test_layer_decay_orders_learning_rates(model):
    model.set_trainable_blocks(2)
    groups = model.param_groups(head_lr=1e-3, backbone_lr=1e-4, layer_decay=0.5, weight_decay=0.05)
    lr_of = {id(p): g["lr"] for g in groups for p in g["params"]}
    params = dict(model.named_parameters())
    top = lr_of[id(params["backbone.vision_model.encoder.layers.3.mlp.fc1.weight"])]
    lower = lr_of[id(params["backbone.vision_model.encoder.layers.2.mlp.fc1.weight"])]
    assert lr_of[id(params["fc.weight"])] == 1e-3
    assert top > lower and abs(lower / top - 0.5) < 1e-9


def test_partial_state_rejects_unknown_keys(model):
    with pytest.raises(RuntimeError, match="unexpected"):
        load_partial_state(model, {"fc.weight": model.fc.weight.detach(), "nope": torch.zeros(1)}, full=False)
    with pytest.raises(RuntimeError, match="shape"):
        load_partial_state(model, {"fc.weight": torch.zeros(1, 5)}, full=False)
    model.set_trainable_blocks(1)
    load_partial_state(model, model.trainable_state_dict(), full=False)


def test_hybrid_starts_exactly_at_univfd(model):
    hybrid = HybridDetector(model).eval()
    x = torch.randn(2, 3, 224, 224)
    assert torch.allclose(hybrid(x), model(x))
