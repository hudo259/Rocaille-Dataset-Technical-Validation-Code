from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


CLASS_NAMES = {
    0: "background",
    1: "volute",
    2: "comb",
}


def parse_args():
    p = argparse.ArgumentParser(
        description="Audit segmentation-class distributions across dataset splits."
    )

    p.add_argument(
        "--masks",
        type=Path,
        required=True,
        help="Directory containing segmentation masks.",
    )

    p.add_argument(
        "--splits-dir",
        type=Path,
        required=True,
        help="Directory containing train_set.txt, val_set.txt, test_set.txt.",
    )

    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("distribution_audit"),
        help="Directory for CSV/JSON output.",
    )

    p.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        help="Splits to inspect. Default: train val test",
    )

    return p.parse_args()


def read_manifest(path: Path) -> list[str]:
    entries = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            entries.append(line)

    return entries


def resolve_mask(mask_dir: Path, manifest_entry: str) -> Path:
    """
    Handles entries such as:

        ADD5000
        ADD5000.png
        ADD5000.jpg
        some/path/ADD5000.tif

    Masks are assumed to be PNG files.
    """

    name = Path(manifest_entry).name
    stem = Path(name).stem

    candidates = [
        mask_dir / name,
        mask_dir / f"{stem}.png",
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Could not find mask for manifest entry {manifest_entry!r}. "
        f"Tried: {candidates}"
    )


def describe(values: list[float]) -> dict:
    a = np.asarray(values, dtype=np.float64)

    if len(a) == 0:
        return {
            "mean": None,
            "std": None,
            "min": None,
            "q25": None,
            "median": None,
            "q75": None,
            "max": None,
        }

    return {
        "mean": float(np.mean(a)),
        "std": float(np.std(a)),
        "min": float(np.min(a)),
        "q25": float(np.percentile(a, 25)),
        "median": float(np.median(a)),
        "q75": float(np.percentile(a, 75)),
        "max": float(np.max(a)),
    }


def analyse_split(split: str, manifest: Path, mask_dir: Path):
    entries = read_manifest(manifest)

    total_counts = np.zeros(3, dtype=np.int64)
    sheets_with_class = np.zeros(3, dtype=np.int64)

    per_sheet = []

    print(f"\nProcessing {split}: {len(entries)} masks")

    for i, entry in enumerate(entries, start=1):
        path = resolve_mask(mask_dir, entry)

        with Image.open(path) as im:
            mask = np.array(
                im.convert("L"),
                dtype=np.uint8,
                copy=True,
            )

        if mask.ndim != 2:
            raise RuntimeError(
                f"{path}: expected a 2-D mask after grayscale conversion, "
                f"got shape {mask.shape}"
            )

        unique = np.unique(mask)
        unexpected = unique[~np.isin(unique, [0, 1, 2])]

        if len(unexpected):
            raise RuntimeError(
                f"{path}: unexpected mask values "
                f"{unexpected.tolist()}; expected subset of {{0,1,2}}"
            )

        counts = np.bincount(
            mask.reshape(-1),
            minlength=3,
        ).astype(np.int64)

        n_pixels = int(counts.sum())
        percentages = counts / n_pixels * 100.0

        foreground_pixels = int(counts[1] + counts[2])
        foreground_pct = foreground_pixels / n_pixels * 100.0

        if foreground_pixels > 0:
            volute_fg_pct = counts[1] / foreground_pixels * 100.0
            comb_fg_pct = counts[2] / foreground_pixels * 100.0
        else:
            volute_fg_pct = 0.0
            comb_fg_pct = 0.0

        total_counts += counts
        sheets_with_class += counts > 0

        per_sheet.append(
            {
                "split": split,
                "sheet": path.stem,
                "width": int(mask.shape[1]),
                "height": int(mask.shape[0]),
                "total_pixels": n_pixels,

                "background_pixels": int(counts[0]),
                "volute_pixels": int(counts[1]),
                "comb_pixels": int(counts[2]),

                "background_pct": float(percentages[0]),
                "volute_pct": float(percentages[1]),
                "comb_pct": float(percentages[2]),

                "foreground_pixels": foreground_pixels,
                "foreground_pct": float(foreground_pct),

                "volute_pct_of_foreground": float(volute_fg_pct),
                "comb_pct_of_foreground": float(comb_fg_pct),

                "has_volute": bool(counts[1] > 0),
                "has_comb": bool(counts[2] > 0),
            }
        )

        if i % 25 == 0 or i == len(entries):
            print(f"  {i}/{len(entries)}")

    total_pixels = int(total_counts.sum())
    total_pct = total_counts / total_pixels * 100.0

    foreground_total = int(total_counts[1] + total_counts[2])
    foreground_pct = foreground_total / total_pixels * 100.0

    summary = {
        "split": split,
        "n_sheets": len(entries),
        "total_pixels": total_pixels,

        "pixel_distribution": {
            CLASS_NAMES[c]: {
                "pixels": int(total_counts[c]),
                "percentage": float(total_pct[c]),
            }
            for c in range(3)
        },

        "foreground": {
            "pixels": foreground_total,
            "percentage": float(foreground_pct),
            "volute_percentage_of_foreground": (
                float(total_counts[1] / foreground_total * 100.0)
                if foreground_total else 0.0
            ),
            "comb_percentage_of_foreground": (
                float(total_counts[2] / foreground_total * 100.0)
                if foreground_total else 0.0
            ),
        },

        "sheet_presence": {
            CLASS_NAMES[c]: {
                "sheets": int(sheets_with_class[c]),
                "percentage": float(
                    sheets_with_class[c] / len(entries) * 100.0
                ),
            }
            for c in range(3)
        },

        "per_sheet_percentage_statistics": {
            "background": describe(
                [x["background_pct"] for x in per_sheet]
            ),
            "volute": describe(
                [x["volute_pct"] for x in per_sheet]
            ),
            "comb": describe(
                [x["comb_pct"] for x in per_sheet]
            ),
            "foreground": describe(
                [x["foreground_pct"] for x in per_sheet]
            ),
        },
    }

    return summary, per_sheet


def print_summary(summary: dict):
    print()
    print("=" * 72)
    print(summary["split"].upper())
    print("=" * 72)

    print(
        f"Sheets: {summary['n_sheets']}"
    )
    print(
        f"Total pixels: {summary['total_pixels']:,}"
    )

    print("\nGlobal pixel distribution:")

    for name, d in summary["pixel_distribution"].items():
        print(
            f"{name:12s} "
            f"{d['pixels']:15,d} "
            f"{d['percentage']:8.3f}%"
        )

    fg = summary["foreground"]

    print(
        f"\n{'foreground':12s} "
        f"{fg['pixels']:15,d}  "
        f"{fg['percentage']:8.3f}%"
    )

    print("\nForeground composition:")

    print(
        f"volute: {fg['volute_percentage_of_foreground']:8.3f}%"
    )
    print(
        f"comb: {fg['comb_percentage_of_foreground']:8.3f}%"
    )

    print("\nSheet-level class presence:")

    for name, d in summary["sheet_presence"].items():
        print(
            f"{name:12s} "
            f"{d['sheets']:4d}/{summary['n_sheets']:4d}  "
            f"{d['percentage']:7.2f}%"
        )

    print("\nPer-sheet area percentages:")

    print(
        f"{'class':12s} "
        f"{'mean':>9s} "
        f"{'std':>9s} "
        f"{'q25':>9s} "
        f"{'median':>9s} "
        f"{'q75':>9s} "
        f"{'min':>9s} "
        f"{'max':>9s}"
    )

    stats = summary["per_sheet_percentage_statistics"]

    for name, d in stats.items():
        print(
            f"{name:12s} "
            f"{d['mean']:9.3f} "
            f"{d['std']:9.3f} "
            f"{d['q25']:9.3f} "
            f"{d['median']:9.3f} "
            f"{d['q75']:9.3f} "
            f"{d['min']:9.3f} "
            f"{d['max']:9.3f}"
        )


def write_per_sheet_csv(rows: list[dict], path: Path):
    if not rows:
        return

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()

    if not args.masks.is_dir():
        raise FileNotFoundError(
            f"Mask directory does not exist: {args.masks}"
        )

    if not args.splits_dir.is_dir():
        raise FileNotFoundError(
            f"Split directory does not exist: {args.splits_dir}"
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_summaries = {}
    all_rows = []

    for split in args.splits:
        manifest = args.splits_dir / f"{split}_set.txt"

        if not manifest.exists():
            raise FileNotFoundError(
                f"Missing split manifest: {manifest}"
            )

        summary, rows = analyse_split(
            split=split,
            manifest=manifest,
            mask_dir=args.masks,
        )

        all_summaries[split] = summary
        all_rows.extend(rows)

        print_summary(summary)

    json_path = args.output_dir / "class_distribution_summary.json"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(
            all_summaries,
            f,
            indent=2,
        )

    csv_path = args.output_dir / "class_distribution_per_sheet.csv"

    write_per_sheet_csv(
        all_rows,
        csv_path,
    )

    print()
    print("=" * 72)
    print("Saved:")
    print(f"  {json_path}")
    print(f"  {csv_path}")


if __name__ == "__main__":
    main()
