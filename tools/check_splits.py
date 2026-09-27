#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from data.rocaille import read_split


def stems(path):
    return {Path(x).stem for x in read_split(path)}


def main():
    p = argparse.ArgumentParser(description="Assert split and DDPM-split disjointness")
    p.add_argument("--train", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--ddpm", required=True)
    args = p.parse_args()

    train, val, test, ddpm = map(stems, [args.train, args.val, args.test, args.ddpm])
    checks = {
        "train/val": train & val,
        "train/test": train & test,
        "val/test": val & test,
        "ddpm/val": ddpm & val,
        "ddpm/test": ddpm & test,
    }
    bad = False
    for name, overlap in checks.items():
        print(f"{name}: {len(overlap)} overlapping IDs")
        if overlap:
            bad = True
            print("  ", sorted(overlap)[:20])
    if bad:
        raise SystemExit("split leakage detected")
    print("All split-overlap checks passed.")


if __name__ == "__main__":
    main()
