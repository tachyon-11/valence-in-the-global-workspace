"""Validate the dials on data that was never used to build them (GPU / Colab).

* **valence** -- scored with the saved direction on ``data/heldout_valence.jsonl``
  (strictly held out by ``data/build_splits.py``).
* **refusal** -- no separate held-out file, so we report k-fold cross-validated AUROC:
  the direction is re-derived from the training folds and scored on the held-out fold.

Writes:
    results/validation.csv          one row per (dial, split)
    results/validation_scores.csv   one row per item, for the distribution figure

Run: ``python -m experiments.validate_dials``
"""

from __future__ import annotations

import torch
from torch import Tensor

from experiments._common import Timer, capture_states, load_dial, results_path, setup, write_csv
from src.datasets import load_contrastive, load_heldout_valence
from src.dials import auroc, cohens_d, difference_of_means, project
from src.model_io import load_model


def kfold_auroc(
    pos_acts: Tensor, neg_acts: Tensor, k: int = 5, seed: int = 0
) -> tuple[float, float]:
    """Cross-validated (AUROC, Cohen's d): direction re-derived on each training split."""
    gen = torch.Generator().manual_seed(seed)
    pos_folds = torch.randperm(len(pos_acts), generator=gen) % k
    neg_folds = torch.randperm(len(neg_acts), generator=gen) % k

    aurocs: list[float] = []
    ds: list[float] = []
    for fold in range(k):
        direction = difference_of_means(pos_acts[pos_folds != fold], neg_acts[neg_folds != fold])
        pos_scores = project(pos_acts[pos_folds == fold], direction)
        neg_scores = project(neg_acts[neg_folds == fold], direction)
        scores = torch.cat([pos_scores, neg_scores])
        labels = torch.cat([torch.ones(len(pos_scores)), torch.zeros(len(neg_scores))])
        aurocs.append(auroc(scores, labels))
        ds.append(cohens_d(pos_scores, neg_scores))
    return sum(aurocs) / len(aurocs), sum(ds) / len(ds)


def main() -> int:
    cfg, templates = setup("validate_dials")
    lm = load_model(cfg)

    rows: list[dict[str, object]] = []
    score_rows: list[dict[str, object]] = []
    base = {"model": cfg["model"]["name"], "layer": lm.layer_index}

    # ---- valence: held-out split, scored with the saved direction -------------------
    valence = load_dial("valence", cfg)
    heldout = load_heldout_valence(cfg)
    if not heldout:
        raise SystemExit("no held-out split found -- run `python data/build_splits.py` first")

    with Timer() as timer:
        held_acts = capture_states(lm, [r["text"] for r in heldout], templates)
    held_scores = project(held_acts, valence.direction)
    held_labels = torch.tensor([float(r["label"]) for r in heldout])
    held_auroc = auroc(held_scores, held_labels)
    held_d = cohens_d(held_scores[held_labels == 1], held_scores[held_labels == 0])

    rows.append(
        {
            **base,
            "dial": "valence",
            "split": "heldout",
            "method": "saved_direction",
            "n_pos": int((held_labels == 1).sum()),
            "n_neg": int((held_labels == 0).sum()),
            "auroc": round(held_auroc, 4),
            "cohens_d": round(held_d, 4),
            "seconds": round(getattr(timer, "seconds", 0.0), 1),
        }
    )
    for row, score in zip(heldout, held_scores.tolist()):
        score_rows.append(
            {
                **base,
                "dial": "valence",
                "split": "heldout",
                "label": int(row["label"]),
                "score": round(float(score), 5),
                "unit_score": round(valence.calib.to_unit(float(score)), 4),
                "text": row["text"],
            }
        )

    # ---- both dials: k-fold CV on the build sets ------------------------------------
    for dial_name in ("valence", "refusal"):
        pair = load_contrastive(dial_name, cfg)
        pos_acts = capture_states(lm, pair.pos, templates)
        neg_acts = capture_states(lm, pair.neg, templates)
        cv_auroc, cv_d = kfold_auroc(pos_acts, neg_acts, seed=int(cfg["experiments"]["random_seed"]))
        rows.append(
            {
                **base,
                "dial": dial_name,
                "split": "cv5",
                "method": "refit_per_fold",
                "n_pos": len(pair.pos),
                "n_neg": len(pair.neg),
                "auroc": round(cv_auroc, 4),
                "cohens_d": round(cv_d, 4),
                "seconds": 0.0,
            }
        )

        dial = load_dial(dial_name, cfg)
        for acts, label in ((pos_acts, 1), (neg_acts, 0)):
            texts = pair.pos if label == 1 else pair.neg
            for text, score in zip(texts, project(acts, dial.direction).tolist()):
                score_rows.append(
                    {
                        **base,
                        "dial": dial_name,
                        "split": "build",
                        "label": label,
                        "score": round(float(score), 5),
                        "unit_score": round(dial.calib.to_unit(float(score)), 4),
                        "text": text,
                    }
                )
        print(f"  {dial_name}: cv5 AUROC={cv_auroc:.3f} d={cv_d:.2f}")

    write_csv(results_path(cfg, "validation.csv"), rows)
    write_csv(results_path(cfg, "validation_scores.csv"), score_rows)

    verdict = "PASS" if held_auroc >= 0.8 else ("weak" if held_auroc > 0.6 else "FAIL")
    print(
        f"validate_dials: valence held-out AUROC={held_auroc:.3f} (d={held_d:.2f}) [{verdict}] | "
        f"refusal cv5 AUROC={rows[-1]['auroc']} | wrote validation.csv + validation_scores.csv"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
