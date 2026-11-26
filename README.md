# Rocaille Technical Validation Framework

This is code written and used for the technical validation part of the paper:
*A Multimodal Dataset of 18th-Century Prints for Segmentation and Analysis of Rocaille Ornaments" (Hudcovic et al.)*:

>We present a multimodal dataset for the computational study of 18th-century Rococo ornamental prints. Rocaille, a characteristic ornament of the period, exhibits a continuously transforming morphology that has historically resisted systematic formal description. The dataset comprises 1,611 high-resolution digitizations from major German collections, accompanied by expert-curated bilingual metadata and commentary describing iconography and ornamental morphology. A subset of 229 images includes pixel-accurate segmentation masks distinguishing the structural volutes and comb-like extensions of the Rocaille. The images, structured metadata, textual descriptions, and segmentation annotations together support computational analyses ranging from visual multimodal retrieval and semantic segmentation to morphological analysis. As technical validation, we train two standard vision backbones for segmentation, showing that the annotations provide a learnable segmentation signal and that pre-training on both external and on our dataset can support downstream learning. Code, data splits, trained model weights, and evaluation outputs are provided to facilitate reproducible use of the resource. The dataset provides a foundation for cross-disciplinary research at the intersection of art history, digital humanities, and computer vision.

The dataset can be found at: https://doi.org/10.5281/zenodo.22978082

The experiment artifacts, including the model checkpoints, produced using this code can be found here: https://doi.org/10.5281/zenodo.22978360

The paper can be found here: [TODO]

## Installation

It is recommended to create a new isolated Python environment:
```bash
python -m venv .venv
source .venv/bin/activate
```

### Recommended: using the pyproject.toml:

```bash
pip install .
```

### Using the requirements.txt
Note that when just using the requirements.txt to install the project dependencies,
the path visibility of the scripts in the `utils` directory and other subdirectories are not project-wide.
```bash
pip install -r requirements.txt
```

## Experiment Description

Two commonly used vision backbones (via TIMM library):

- ConvNeXtV2
- Swin Transformer V2 

We use them in their tiny variants mostly to prevent overfitting on the small dataset. However, a nice side effect is that they have around the same amount of parameters: ~28M.

Each is evaluated under three **encoder initialization** conditions:

1. `random`
2. `imagenet`: TIMM loads the official checkpoint directly
3. `ddpm`: strict transfer of the encoder from leakage-free diffusion-based pre-training on the unlabeled image data + training set split images. This does not include the images in the validation set split and test set split.

The segmentation decoder is the same UPerNet-style decoder in every condition:
128 FPN channels, GroupNorm, an auxiliary stride-16 FCN head, and three output classes (0 background, 1 volute, 2 comb-like).

## NOTES:

- ImageNet weights are never loaded with permissive `strict=False` logic.
- DDPM to segmentation transfer is `strict=True` and encoder-only.
- DDPM splits must exclude every validation and test sheet.
- The final test set is never used for checkpoint/hyperparameter selection.
- Final test evaluation uses complete sheets with 1024x1024 overlapping tiles
  and merges logits before argmax. Training-time validation uses complete sheets
  with zero overlap by default to reduce model-selection cost.
- The independent evaluation unit remains the original sheet, not the tile.
- Reported foreground mIoU is `(IoU_volute + IoU_comb) / 2`; background is not
  folded into the headline number.

## Data layout

The code expects one image directory and one mask directory. splits contain
one image filename or stem per line. Masks are matched by stem (or `--mask-suffix`).

```text
/images/
/masks/
splits/train.txt
splits/val.txt
splits/test.txt
splits/ddpm_train.txt
```

## 1. Pre-flight Test

After installing TIMM and the final PyTorch environment:

```bash
python tests/preflight.py \
  --backbone convnextv2_tiny.fcmae_ft_in1k \
  --backbone swinv2_tiny_window8_256.ms_in1k \
  --ddpm-size 512 \
  --seg-size 1024
```

## 2. Diffusion-based Pre-Training

Look at the `ddpm_`-prefixed running scripts in the directory `running_scripts`.

`image-size=512` is a compute-friendly default for the pretext task. The
segmentation model may still use 1024x1024 patches. The pre-flight strict-load
check must pass for the exact timm version before adopting a cross-resolution
DDPM setup. If you want the most conservative protocol, use 1024 for both.

The final DDPM checkpoint contains an `encoder_state` entry. There is no
sampling-quality evaluation and no checkpoint sweep.

## 3. Segmentation Fine-Tuning

The segmentation optimizer is AdamW with four logical parameter groups:

- backbone weights with weight decay;
- backbone biases / 1-D normalization-scale parameters / TIMM-declared no-decay parameters with zero weight decay;
- decoder weights with weight decay;
- decoder biases / 1-D normalization-scale parameters with zero weight decay.

Look at the `convnextv2_` and `swinv2_` prefixed running scripts in the directory `running_scripts` to see the
training parameters and how the training script is called in detail.

NOTE: Warm-up and LR decay are stepped **per optimizer update**, not per epoch. E.g., with
183 image-mask pairs in the training set split, and batch size 1 and accumulation 4 there are about 46 optimizer
updates per epoch. The default 3-epoch warm-up is therefore about 138 updates.
The default scheduler is polynomial with power 1.0 (linear decay after warm-up).

### General Structure:
Random:

```bash
python train_segmentation.py \
  --backbone convnextv2_tiny.fcmae_ft_in1k \
  --init random \
  --images-dir /dataset/images --masks-dir /dataset/masks \
  --train-split splits/train.txt --val-split splits/val.txt \
  --checkpoint-dir runs/convnextv2/random/seed1337
```

ImageNet:

```bash
python train_segmentation.py ... --init imagenet
```

DDPM:

```bash
python train_segmentation.py ... --init ddpm \
  --ddpm-encoder-checkpoint runs/convnextv2/ddpm/step_100000.pt
```

The model-name suffix does not itself force ImageNet weights to load. `--init imagenet` causes timm to construct the named model with `pretrained=True`;
`random` and `ddpm` construct it with `pretrained=False`, and `ddpm` then
strict-loads only the stored canonical encoder state.

The training loss is:

```text
main = CrossEntropy + dice_weight * foreground_soft_Dice(classes 1 and 2 only)
aux  = same loss on the stride-16 auxiliary head
total = main + 0.4 * aux
```

The final incomplete gradient-accumulation group is normalized by its actual
number of microbatches rather than the nominal accumulation factor.

Validation is full-imaged tiled inference with zero overlap by default and is run every N epochs. 
`best.pt` checkpoint is chosen only by globally pooled validation foreground mIoU. 

### Augmentation and preprocessing

All augmentation is implemented as torchvision `transforms.v2` pipelines under
`augmentations/`. The dataset classes perform file I/O only.

Segmentation training uses deterministic grayscale-to-3-channel conversion,
moderate relative scale jitter (0.8-1.25), 75% foreground-aware / 25% uniform
1024x1024 crops, horizontal flip (p=0.5), small rotations (+/-7.5 degrees,
p=0.5), and mild brightness/contrast jitter (p=0.25).

DDPM pre-training uses the simpler subset: grayscale-to-3-channel conversion,
scale jitter (0.8-1.25), uniform random crop, and horizontal flip (p=0.5). It
does not use CutMix, grid distortion, CLAHE, rotation, photometric jitter, or
extra image-noise augmentation.

Both pipelines then convert to float and apply the same ImageNet mean/std
normalization. 

## 4. Final test evaluation

Look at the `convnextv2_` and `swinv2_` prefixed running scripts in the directory `running_scripts` to see the evaluation parameters and how the evaluation script is called in detail.

# Citation:
```bibtex
@article{hudcovic2026multimodal,
  title={A multimodal dataset of 18th-century prints for segmentation and analysis of rocaille ornaments},
  author={Hudcovic, Thomas and R{\"o}ckl, Ines and Jachmann, Julian and Zachmann, Gabriel},
  journal={Scientific Data},
  volume={13},
  number={1},
  pages={1671},
  year={2026},
  publisher={Nature Publishing Group UK, London}
}
```

