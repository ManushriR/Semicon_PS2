"""
Runs the classical matcher (inference.match) over every sample in a
generated dataset and reports aggregate accuracy/runtime metrics.

Writes:
  results/predictions.csv -- per-sample prediction, error, runtime
  results/summary.json    -- aggregate metrics (mean/median error, etc.)
"""

import argparse
import math
import time
import json
from pathlib import Path

import numpy as np
import pandas as pd

from inference import match


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    dataset_dir = Path(args.dataset)
    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)

    metadata = pd.read_csv(dataset_dir / "metadata.csv")
    rows = []

    for i, row in metadata.iterrows():
        start = time.perf_counter()
        prediction = match(dataset_dir / row["reference_image"], dataset_dir / row["search_image"])
        runtime_ms = (time.perf_counter() - start) * 1000

        error_px = math.hypot(prediction["x"] - row["center_x"], prediction["y"] - row["center_y"])

        rows.append({
            "sample_id": int(row["sample_id"]),
            "gt_x": row["center_x"],
            "gt_y": row["center_y"],
            "pred_x": prediction["x"],
            "pred_y": prediction["y"],
            "error_px": error_px,
            "runtime_ms": runtime_ms,
            "score": prediction["score"],
            "scale": prediction["scale"],
            "angle": prediction["angle"],
        })

        if (i + 1) % 10 == 0:
            print("evaluated", i + 1)

    predictions = pd.DataFrame(rows)
    predictions.to_csv(out_dir / "predictions.csv", index=False)

    errors = predictions.error_px.to_numpy()
    summary = {
        "samples": len(predictions),
        "mean_error_px": float(errors.mean()),
        "median_error_px": float(np.median(errors)),
        "rmse_px": float(np.sqrt(np.mean(errors * errors))),
        "p90_px": float(np.percentile(errors, 90)),
        "p95_px": float(np.percentile(errors, 95)),
        "within_1px": float(np.mean(errors <= 1)),
        "within_2px": float(np.mean(errors <= 2)),
        "within_5px": float(np.mean(errors <= 5)),
        "within_10px": float(np.mean(errors <= 10)),
        "mean_runtime_ms": float(predictions.runtime_ms.mean()),
        "p95_runtime_ms": float(predictions.runtime_ms.quantile(.95)),
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
