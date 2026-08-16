"""Extract the valence and refusal directions (GPU / Colab).

Difference-of-means over residual-stream activations at ``config.layer.index``, taken at the
last prompt token. The valence direction is built ONLY from the non-held-out items.

Writes:
    artifacts/valence_dir.pt
    artifacts/refusal_dir.pt
    artifacts/calib.json
    results/extraction.csv     (in-sample separation, for the record)

Run: ``python -m experiments.extract_dials``
"""

from __future__ import annotations

import torch

from experiments._common import Timer, capture_states, results_path, setup, write_csv
from src.datasets import load_contrastive
from src.dials import (
    Calibration,
    auroc,
    calibrate,
    cohens_d,
    difference_of_means,
    project,
    save_calibrations,
    save_direction,
)
from src.config import resolve
from src.model_io import load_model


def main() -> int:
    cfg, templates = setup("extract_dials")
    with Timer() as load_timer:
        lm = load_model(cfg)
    print(f"  loaded on {lm.device} ({lm.n_layers} layers, d={lm.hidden_size}) in {load_timer}")

    calibs: dict[str, Calibration] = {}
    rows: list[dict[str, object]] = []

    for dial_name in ("valence", "refusal"):
        pair = load_contrastive(dial_name, cfg)
        with Timer() as timer:
            pos_acts = capture_states(lm, pair.pos, templates)
            neg_acts = capture_states(lm, pair.neg, templates)

        direction = difference_of_means(pos_acts, neg_acts)
        pos_scores = project(pos_acts, direction)
        neg_scores = project(neg_acts, direction)
        scores = torch.cat([pos_scores, neg_scores])
        labels = torch.cat([torch.ones(len(pos_scores)), torch.zeros(len(neg_scores))])

        calib = calibrate(
            scores,
            float(cfg["calibration"]["low_percentile"]),
            float(cfg["calibration"]["high_percentile"]),
        )
        calibs[dial_name] = calib

        meta = {
            "dial": dial_name,
            "model": cfg["model"]["name"],
            "layer": lm.layer_index,
            "n_layers": lm.n_layers,
            "hidden_size": lm.hidden_size,
            "n_pos": len(pair.pos),
            "n_neg": len(pair.neg),
            "token_position": cfg["layer"]["token_position"],
        }
        save_direction(resolve(cfg["dials"][dial_name]["artifact"]), direction, meta)

        in_sample_auroc = auroc(scores, labels)
        rows.append(
            {
                **meta,
                "in_sample_auroc": round(in_sample_auroc, 4),
                "cohens_d": round(cohens_d(pos_scores, neg_scores), 4),
                "calib_low": round(calib.low, 4),
                "calib_high": round(calib.high, 4),
                "calib_std": round(calib.std, 4),
                "seconds": round(getattr(timer, "seconds", 0.0), 1),
            }
        )
        print(
            f"  {dial_name}: n={len(pair.pos)}+/{len(pair.neg)}- "
            f"in-sample AUROC={in_sample_auroc:.3f} d={rows[-1]['cohens_d']} ({timer})"
        )

    save_calibrations(resolve(cfg["calibration"]["file"]), calibs)
    path = write_csv(results_path(cfg, "extraction.csv"), rows)

    summary = " ".join(f"{r['dial']} in-sample AUROC={r['in_sample_auroc']}" for r in rows)
    print(f"extract_dials: layer {lm.layer_index}/{lm.n_layers} | {summary} | wrote {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
