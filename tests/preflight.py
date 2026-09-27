"""
NOTE: This was written with the help of Claude Opus 5
"""

from __future__ import annotations

import argparse
import gc

import torch

from augmentations.rocaille import IMAGENET_MEAN, IMAGENET_STD
from evaluation.metrics import ConfusionMatrix
from evaluation.tiling import tiled_logits
from models.ddpm_model import DDPMModel
from models.factory import build_segmentation_model
from models.film_backbone import FilmBackbone, Init, TimeMode, check_equiv
from models.gaussian_diffusion import GaussianDiffusionLoss


def normalized_grayscale_batch(batch: int, size: int, device: torch.device) -> torch.Tensor:
    """Synthetic input in the same space used by both DDPM and segmentation."""
    gray = torch.rand(batch, 1, size, size, device=device).repeat(1, 3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    return (gray - mean) / std


class PointwiseModel(torch.nn.Module):
    """Tiling sanity model: each output pixel depends only on that input pixel."""

    def forward(self, x):
        return x


def test_metrics():
    pred = torch.tensor([[0, 1], [2, 2]])
    target = torch.tensor([[0, 1], [1, 2]])
    cm = ConfusionMatrix(3)
    cm.update(pred, target)
    assert cm.matrix.tolist() == [[1, 0, 0], [0, 1, 1], [0, 0, 1]]
    m = cm.metrics().as_dict()
    assert abs(m["iou"][1] - 0.5) < 1e-12
    assert abs(m["iou"][2] - 0.5) < 1e-12
    assert abs(m["foreground_miou"] - 0.5) < 1e-12


def test_tiling(device):
    x = torch.randn(3, 1537, 1793)
    got = tiled_logits(
        PointwiseModel().to(device),
        x,
        device=device,
        num_classes=3,
        tile_size=512,
        overlap=0.5,
        amp=False,
    )
    assert torch.allclose(got, x, atol=2e-6, rtol=1e-6), (got - x).abs().max()


def test_backbone_and_transfer(
    backbone: str,
    ddpm_size: int,
    seg_size: int,
    transfer_steps: int,
    device: torch.device,
):
    # Prove that adding zero-initialized FiLM does not alter the official
    # ImageNet encoder at the actual segmentation resolution.
    diff = check_equiv(backbone, seg_size, device=device)
    print(f"FiLM identity @ {seg_size}: max abs diff={diff:.3e}")
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Exercise the *actual diffusion objective* for a few optimizer steps, then
    # serialize only the canonical encoder and strict-load it into a fresh
    # segmentation backbone. This is the transfer path the experiment relies on.
    ddpm_model = DDPMModel(backbone_name=backbone, image_size=ddpm_size).to(device)
    diffusion = GaussianDiffusionLoss(ddpm_model, objective="pred_v").to(device)
    opt = torch.optim.AdamW(diffusion.parameters(), lr=1e-5)
    diffusion.train()
    for _ in range(transfer_steps):
        images = normalized_grayscale_batch(1, ddpm_size, device)
        loss = diffusion(images)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    state = {k: v.detach().cpu().clone() for k, v in ddpm_model.encoder_state_dict().items()}

    target = FilmBackbone.for_segmentation(
        backbone, init=Init.RANDOM, img_size=seg_size
    ).to(device)
    target.load_encoder_state_dict(state)  # strict=True: no missing/unexpected keys

    # State is tensor-for-tensor identical after the cross-task transfer.
    target_state = target.encoder_state_dict()
    assert state.keys() == target_state.keys()
    for key in state:
        assert torch.equal(state[key], target_state[key].detach().cpu()), key

    # When resolutions match, also prove feature-level equality on the same input.
    if ddpm_size == seg_size:
        ddpm_model.backbone.set_default_mode(TimeMode.DISABLED)
        ddpm_model.backbone.eval()
        target.eval()
        x = torch.randn(1, 3, seg_size, seg_size, device=device)
        with torch.no_grad():
            a = ddpm_model.backbone.encoder_features(x)
            b = target.encoder_features(x)
        for aa, bb in zip(a, b):
            assert torch.allclose(aa, bb, atol=1e-6, rtol=1e-5)

    # Finally strict-load the same encoder into the complete UPerNet model and
    # verify the main segmentation output size.
    seg = build_segmentation_model(
        backbone_name=backbone,
        init="random",
        image_size=seg_size,
        fpn_channels=128,
        auxiliary=True,
    ).to(device)
    seg.backbone.load_encoder_state_dict(state)
    seg.eval()
    with torch.no_grad():
        x = torch.randn(1, 3, seg_size, seg_size, device=device)
        y = seg(x)
    assert y.shape == (1, 3, seg_size, seg_size)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", action="append", default=[])
    p.add_argument("--ddpm-size", type=int, default=512)
    p.add_argument("--seg-size", type=int, default=1024)
    p.add_argument("--transfer-steps", type=int, default=10)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    test_metrics()
    test_tiling(device)
    print("metrics + tiling: OK")

    for backbone in args.backbone:
        test_backbone_and_transfer(
            backbone, args.ddpm_size, args.seg_size, args.transfer_steps, device
        )
        print(f"{backbone}: model/transfer preflight OK")
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
