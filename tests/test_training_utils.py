"""
NOTE: This was written with the help of Claude Opus 
"""
from __future__ import annotations

import torch

from training.schedulers import build_update_scheduler


def test_update_scheduler_warmup_and_poly():
    p = torch.nn.Parameter(torch.tensor(1.0))
    opt = torch.optim.AdamW([{"params": [p], "lr": 1e-3}], weight_decay=0.0)
    sched = build_update_scheduler(
        opt,
        scheduler_name="poly",
        total_updates=100,
        warmup_updates=10,
        warmup_start_factor=0.01,
        poly_power=1.0,
    )

    # LambdaLR applies factor(0) immediately: the first optimizer update uses
    # 1% of the base LR.
    assert abs(opt.param_groups[0]["lr"] - 1e-5) < 1e-12

    for _ in range(10):
        opt.step()
        sched.step()
    assert abs(opt.param_groups[0]["lr"] - 1e-3) < 1e-10

    for _ in range(90):
        opt.step()
        sched.step()
    assert abs(opt.param_groups[0]["lr"]) < 1e-12


def test_update_scheduler_none_with_warmup():
    p = torch.nn.Parameter(torch.tensor(1.0))
    opt = torch.optim.AdamW([{"params": [p], "lr": 2e-4}], weight_decay=0.0)
    sched = build_update_scheduler(
        opt,
        scheduler_name="none",
        total_updates=20,
        warmup_updates=2,
        warmup_start_factor=0.1,
    )
    assert abs(opt.param_groups[0]["lr"] - 2e-5) < 1e-12
    for _ in range(2):
        opt.step(); sched.step()
    assert abs(opt.param_groups[0]["lr"] - 2e-4) < 1e-12
    for _ in range(5):
        opt.step(); sched.step()
    assert abs(opt.param_groups[0]["lr"] - 2e-4) < 1e-12


class _DummyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, 3, bias=True)
        self.norm = torch.nn.LayerNorm(4)
        self.special = torch.nn.Parameter(torch.ones(2, 2))

    def no_weight_decay(self):
        return {"special"}


class _DummyBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._encoder = _DummyEncoder()


class _DummySeg(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = _DummyBackbone()
        self.decoder = torch.nn.Conv2d(4, 3, 1, bias=True)

    def get_backbone_params(self):
        return self.backbone._encoder.parameters()

    def get_decoder_params(self):
        return self.decoder.parameters()


def test_optimizer_decay_groups():
    from training.optim import build_segmentation_adamw

    model = _DummySeg()
    opt, summary = build_segmentation_adamw(
        model, lr=1e-4, backbone_lr_scale=0.5, weight_decay=0.05
    )
    by_name = {g["group_name"]: g for g in opt.param_groups}
    assert by_name["backbone_decay"]["weight_decay"] == 0.05
    assert by_name["backbone_no_decay"]["weight_decay"] == 0.0
    assert by_name["decoder_decay"]["weight_decay"] == 0.05
    assert by_name["decoder_no_decay"]["weight_decay"] == 0.0
    assert by_name["backbone_decay"]["lr"] == 5e-5
    assert by_name["decoder_decay"]["lr"] == 1e-4

    no_decay_ids = {id(p) for g in opt.param_groups if g["weight_decay"] == 0.0 for p in g["params"]}
    assert id(model.backbone._encoder.conv.bias) in no_decay_ids
    assert id(model.backbone._encoder.norm.weight) in no_decay_ids
    assert id(model.backbone._encoder.norm.bias) in no_decay_ids
    assert id(model.backbone._encoder.special) in no_decay_ids
    assert id(model.decoder.bias) in no_decay_ids



if __name__ == "__main__":
    test_update_scheduler_warmup_and_poly()
    test_update_scheduler_none_with_warmup()
    test_optimizer_decay_groups()
    print("training utils: OK")
