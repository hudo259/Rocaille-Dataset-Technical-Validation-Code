import argparse
import json
import csv
import os
from pathlib import Path

import numpy as np

def parse_args():
    p = argparse.ArgumentParser(
            description = "Tool to generate tables from evaluation.py data"
    )

    p.add_argument("--metrics", nargs="+", required=True, help="List of paths to each metrics.json of each seed")
    p.add_argument("--split-file", type=Path, required=True, help="Path to the split file containing the sheets over which was evaluated (test set)")
    p.add_argument("--output-dir", type=Path, default="./", help="Output directory")

    return p.parse_args()

def _global_metrics(metric_paths: list[str] | list[Path], output_dir: str | Path) -> None:
    metrics = ["iou", "dice", "precision", "recall", "accuracy"]
    class_ids = ["background", "volute", "comb", "binary_foreground"]
    summary_ids = ["foreground_miou", "foreground_mdice", "pixel_accuracy"]

    num_seeds = len(metric_paths)

    #[metric, class, seed]
    values = np.zeros(shape=(len(metrics), len(class_ids), num_seeds), dtype=np.float64)

    #[summary_metric, seed]
    summaries = np.zeros(shape=(len(summary_ids), num_seeds), dtype=np.float64)

    for seed_idx, metric_json in enumerate(metric_paths):
        path = Path(metric_json)
        if not path.is_file():
            raise FileNotFoundError(f"{path} does not exist!")

        print(f"[Global metrics]  processing {path}")

        with path.open("r") as f:
            data = json.load(f)

        gdata = data["global"]
        for metric_idx, metric in enumerate(metrics):
            values[metric_idx, 0:3, seed_idx] = gdata[metric]
            values[metric_idx, 3, seed_idx] = gdata[f"binary_foreground_{metric}"]

        for summary_idx, metric in enumerate(summary_ids):
            summaries[summary_idx, seed_idx] = gdata[metric]

    means = np.mean(values, axis=2)

    # sample SD across training seeds
    stds = np.std(values, axis=2, ddof=1)

    # combine everything in one CSV
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    with (output_path / "global_metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "class", "mean", "std"])

        for metric_idx, metric in enumerate(metrics):
            for class_idx, class_name in enumerate(class_ids):
                writer.writerow([metric, class_name, means[metric_idx, class_idx], stds[metric_idx, class_idx]])

    summary_means = np.mean(summaries, axis=1)
    summary_stds = np.std(summaries, axis=1, ddof=1)

    with (output_path / "global_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "mean", "std"])

        for metric, mean, std in zip(summary_ids, summary_means, summary_stds):
            writer.writerow([metric, mean, std])

    
def _distribution_metrics(metric_paths: list[str] | list[Path], sheets: list[str], output_dir: str | Path) -> None:
    #Like global_metrics but we need to average the metrics per_sheet
    metrics = ["iou", "dice", "precision", "recall", "accuracy"]
    class_ids = ["background", "volute", "comb", "binary_foreground"]
    summary_ids = ["foreground_miou", "foreground_mdice", "pixel_accuracy"]

    num_seeds = len(metric_paths)
    num_sheets = len(sheets)

    #The following two numpy arrays are nan-initialized because sheets could be missing. The nanmean, nanstd, etc. later handle that
    #then correctly.
    #[metric, class, sheet, seed]
    values = np.full(shape=(len(metrics), len(class_ids), num_sheets, num_seeds), fill_value=np.nan, dtype=np.float64)

    #[summary_metric, sheet, seed]
    summaries = np.full(shape=(len(summary_ids), num_sheets, num_seeds), fill_value=np.nan, dtype=np.float64)

    #There is no guarantee that the ordering of the sheets is the same across json files.
    #Therefore, we are computing a mapping from the current sheet index we are at in the json file
    #to the corresponding sheet in our list and therefore in our numpy arrays
    positions = list(range(0, num_sheets))
    sheet_map = dict(zip(sheets, positions))

    for seed_idx, metric_json in enumerate(metric_paths):
        path = Path(metric_json)
        if not path.is_file():
            raise FileNotFoundError(f"{path} does not exist!")

        print(f"[Distribution metrics]  processing {path}")

        with path.open("r") as f:
            data = json.load(f)

        gdata = data["per_sheet"]
        
        #Check if sheets in json are what we expect in our list
        json_sheet_ids = [sheet_data["sheet"] for sheet_data in gdata]
        if len(json_sheet_ids) != len(set(json_sheet_ids)):
            raise ValueError(f"Duplicate sheet IDs in {path}")

        missing = set(sheets) - set(json_sheet_ids)
        unexpected = set(json_sheet_ids) - set(sheets)
        if missing or unexpected:
            raise ValueError(
                f"Sheet mismatch in {path}: "
                f"missing={sorted(missing)}, "
                f"unexpected={sorted(unexpected)}"
            )

        for sheet_data in gdata:
            sheet_id = sheet_data["sheet"]

            actual_sheet_idx = sheet_map[sheet_id]
            print(f'[Distribution metrics]  processing sheet {sheet_id}')

            for metric_idx, metric in enumerate(metrics):
                values[metric_idx, 0:3, actual_sheet_idx, seed_idx] = sheet_data[metric]
                values[metric_idx, 3, actual_sheet_idx, seed_idx] = sheet_data[f"binary_foreground_{metric}"]

            for summary_idx, metric in enumerate(summary_ids):
                summaries[summary_idx, actual_sheet_idx, seed_idx] = sheet_data[metric]

    # first mean over the seeds
    means_seed = np.nanmean(values, axis=3)
    # then mean, std, median, min, max, n_valid over the sheets
    means_sheet = np.nanmean(means_seed, axis=2)
    std_sheet = np.nanstd(means_seed, axis=2, ddof=0)
    median_sheet = np.nanmedian(means_seed, axis=2)
    min_sheet = np.nanmin(means_seed, axis=2)
    max_sheet = np.nanmax(means_seed, axis=2)
    n_valid_sheet = np.sum(~np.isnan(means_seed), axis=2)

    # combine everything in one CSV
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    with (output_path / "distribution_metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "class", "n_valid", "mean", "std", "median", "min", "max"])

        for metric_idx, metric in enumerate(metrics):
            for class_idx, class_name in enumerate(class_ids):
                writer.writerow([metric, 
                                 class_name,
                                 n_valid_sheet[metric_idx, class_idx],
                                 means_sheet[metric_idx, class_idx], 
                                 std_sheet[metric_idx, class_idx], 
                                 median_sheet[metric_idx, class_idx], 
                                 min_sheet[metric_idx, class_idx], 
                                 max_sheet[metric_idx, class_idx]])


    # Record the per-sheet foreground miou averaged over the seed and sort from best to worst
    # We use summaries for this, since it has already been populated with the foreground_miou data
    fg_miou_per_sheet = summaries[summary_ids.index("foreground_miou")]
    mean_per_sheet_scores = np.nanmean(fg_miou_per_sheet, axis=1)
    per_sheet_scores = [[sheet_id, *seed_scores.tolist(), mean_score] for sheet_id, seed_scores, mean_score in zip(sheets, fg_miou_per_sheet, mean_per_sheet_scores)]
    ordered_per_sheet_scores = sorted(per_sheet_scores, key=lambda x: x[-1], reverse=True)

    with (output_path / "per_sheet_scores.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sheet id", *[f"seed {i + 1}" for i in range(num_seeds)], "mean foreground miou"])
        writer.writerows(ordered_per_sheet_scores)

    # first mean over the seeds
    summary_means_seed = np.nanmean(summaries, axis=2)

    # then mean, std, median, min, max over the sheets
    summary_means_sheet = np.nanmean(summary_means_seed, axis=1)
    summary_stds_sheet = np.nanstd(summary_means_seed, axis=1, ddof=0)
    summary_medians_sheet = np.nanmedian(summary_means_seed, axis=1)
    summary_mins_sheet = np.nanmin(summary_means_seed, axis=1)
    summary_maxs_sheet = np.nanmax(summary_means_seed, axis=1)

    with (output_path / "distribution_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "mean", "std", "median", "min", "max"])

        for metric, mean, std, median, _min, _max in zip(summary_ids, 
                                                         summary_means_sheet, 
                                                         summary_stds_sheet, 
                                                         summary_medians_sheet, 
                                                         summary_mins_sheet, 
                                                         summary_maxs_sheet):
            writer.writerow([metric, mean, std, median, _min, _max])


def _load_sheets(split_file: str) -> list[str]:
    if not Path(split_file).is_file():
        raise FileNotFoundError(f"{split_file} (split file) does not exist!")

    with open(split_file, 'r') as f:
        # Stripping it of trailing white space and \n
        sheets = [line.strip() for line in f if line.strip()]        
        print(f"Eval sheets to process: {sheets}")

        return sheets

def main():
    args = parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _global_metrics(args.metrics, args.output_dir)

    #We load the split file to get the sheets before calling _distribution_metrics
    sheets = _load_sheets(args.split_file)
    _distribution_metrics(args.metrics, sheets, args.output_dir)

if __name__ == "__main__":
    main()
