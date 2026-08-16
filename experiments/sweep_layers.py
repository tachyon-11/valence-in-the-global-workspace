"""Pick the layer instead of guessing it (GPU / Colab).

One forward pass returns the residual stream at every layer, so scoring all of them costs
barely more than scoring one. For each layer we build a difference-of-means valence
direction and score it.

**Selection is done on the BUILD set only** (5-fold CV). The held-out AUROC is reported for
information but is deliberately NOT used to choose the layer -- picking the layer that
maximises held-out performance would contaminate the very split that validates it.

Among layers that are statistically tied on CV we take the EARLIEST one, because the capture
layer is also the steering site and an intervention near the output has too few layers left
to reach the generated tokens.

The chosen layer is written to ``artifacts/<model>/selected_layer.json``, which every later
script picks up automatically -- so the battery can be driven over several models without
editing ``config.yaml``.

Writes ``results/<model>/layer_sweep.csv``.
Run: ``python -m experiments.sweep_layers``
"""

from __future__ import annotations

import torch

from experiments._common import Timer, capture_prompts, results_path, setup, write_csv
from experiments.validate_dials import kfold_auroc
from src.config import record_selected_layer
from src.datasets import load_contrastive, load_heldout_valence
from src.dials import auroc, cohens_d, difference_of_means, project
from src.model_io import forward_all_layers, load_model


def select_layer(rows: list[dict[str, object]], tolerance: float) -> dict[str, object]:
    """Earliest layer whose CV AUROC is within ``tolerance`` of the best."""
    best = max(float(r["cv5_auroc"]) for r in rows)
    tied = [r for r in rows if float(r["cv5_auroc"]) >= best - tolerance]
    return min(tied, key=lambda r: int(r["layer"]))


def main() -> int:
    cfg, templates = setup("sweep_layers")
    lm = load_model(cfg)
    batch_size = int(cfg["experiments"]["batch_size"])
    seed = int(cfg["experiments"]["random_seed"])

    pair = load_contrastive("valence", cfg)
    heldout = load_heldout_valence(cfg)
    held_labels = torch.tensor([float(r["label"]) for r in heldout])

    with Timer() as timer:
        pos_all = forward_all_layers(lm, capture_prompts(lm, pair.pos, templates), batch_size)
        neg_all = forward_all_layers(lm, capture_prompts(lm, pair.neg, templates), batch_size)
        held_all = forward_all_layers(
            lm, capture_prompts(lm, [str(r["text"]) for r in heldout], templates), batch_size
        )
    print(f"  captured {pos_all.shape[0]} layers in {timer}")

    rows: list[dict[str, object]] = []
    for layer in range(lm.n_layers):
        i = layer + 1  # hidden_states[0] is the embedding output
        pos, neg = pos_all[i], neg_all[i]
        cv_auroc, cv_d = kfold_auroc(pos, neg, seed=seed)

        direction = difference_of_means(pos, neg)
        held_scores = project(held_all[i], direction)
        held_auroc = auroc(held_scores, held_labels)

        rows.append(
            {
                "model": cfg["model"]["name"],
                "layer": layer,
                "depth_pct": round(100 * layer / (lm.n_layers - 1), 1),
                "cv5_auroc": round(cv_auroc, 4),
                "cv5_cohens_d": round(cv_d, 4),
                "heldout_auroc_not_used_for_selection": round(held_auroc, 4),
                "heldout_cohens_d": round(
                    cohens_d(held_scores[held_labels == 1], held_scores[held_labels == 0]), 4
                ),
            }
        )

    tolerance = float(cfg["layer"].get("select_tolerance", 0.015))
    argmax = max(rows, key=lambda r: float(r["cv5_auroc"]))
    chosen = select_layer(rows, tolerance)
    for row in rows:
        row["argmax_layer"] = argmax["layer"]
        row["select_tolerance"] = tolerance
        row["selected_layer"] = chosen["layer"]

    write_csv(results_path(cfg, "layer_sweep.csv"), rows)

    top = sorted(rows, key=lambda r: float(r["cv5_auroc"]), reverse=True)[:5]
    print("  top 5 layers by build-set CV AUROC:")
    for row in top:
        print(
            f"    layer {row['layer']:>2} ({row['depth_pct']:>5.1f}% depth): "
            f"cv5 AUROC={row['cv5_auroc']:.3f} d={row['cv5_cohens_d']:.2f} "
            f"(held-out {row['heldout_auroc_not_used_for_selection']:.3f})"
        )

    path = record_selected_layer(
        cfg,
        int(chosen["layer"]),
        {
            "n_layers": lm.n_layers,
            "depth_pct": chosen["depth_pct"],
            "cv5_auroc": chosen["cv5_auroc"],
            "argmax_layer": argmax["layer"],
            "argmax_cv5_auroc": argmax["cv5_auroc"],
            "select_tolerance": tolerance,
        },
    )
    print(
        f"sweep_layers: argmax layer = {argmax['layer']} (cv5 {argmax['cv5_auroc']}); "
        f"selected layer = {chosen['layer']} (cv5 {chosen['cv5_auroc']}, "
        f"{chosen['depth_pct']}% depth, earliest within {tolerance:g}) | recorded in {path.name}"
    )
    print("  later scripts read that file automatically -- no config edit needed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
