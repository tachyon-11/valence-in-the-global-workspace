"""External validation: score the saved valence direction on someone else's data (GPU).

Every other validation in this project uses items we wrote. That is the strongest objection
to the whole result: a direction built from our own authored minimal pairs might separate
our held-out items simply because they share a house style, in which case "held-out AUROC
0.984" measures our prose rather than the model's representation of valence.

This experiment answers that objection directly. It takes the valence direction **exactly as
extracted** -- nothing is refit, nothing is re-tuned -- and scores it on EmoBank (Buechel &
Hahn 2017, CC-BY-SA 4.0): naturally occurring English sentences from news, fiction, letters
and blogs, rated for valence by human annotators who have never seen this project.

Two measurements, because they can fail independently:

* **polarity AUROC** -- clearly positive vs clearly negative sentences, balanced. Directly
  comparable to the held-out AUROC reported in section 4.1.
* **spectrum correlation** -- Pearson and Spearman against the continuous human rating over
  a sample stratified across the whole V range. Most naturally occurring text is affectively
  neutral, so a direction that only separates the extremes would pass the first test and
  fail this one. That distinction is worth reporting either way.

A low number here would genuinely damage the paper, which is the point of running it.

Writes:
    results/<slug>/external_validation.csv        one row per item
    results/<slug>/external_validation_summary.csv  one row per subset

Run: ``python -m experiments.external_validation``
"""

from __future__ import annotations

from typing import Any

import torch

from experiments._common import (
    Timer,
    base_row,
    capture_states,
    load_dial,
    pearson,
    results_path,
    setup,
    spearman,
    write_csv,
)
from src.datasets import load_external_valence
from src.dials import auroc, cohens_d, project
from src.model_io import load_model


def main() -> int:
    cfg, templates = setup("external_validation")
    lm = load_model(cfg)

    items = load_external_valence(cfg)
    polarity = [it for it in items if it.subset == "polarity"]
    spectrum = [it for it in items if it.subset == "spectrum"]
    n_pos = sum(1 for it in polarity if it.label == 1)
    print(
        f"  EmoBank: {len(polarity)} polarity ({n_pos} pos / {len(polarity) - n_pos} neg), "
        f"{len(spectrum)} spectrum"
    )

    valence = load_dial("valence", cfg)
    batch_size = int(cfg["experiments"]["batch_size"])

    with Timer() as timer:
        acts = capture_states(lm, [it.text for it in items], templates, batch_size=batch_size)
    scores = project(acts, valence.direction)

    base = base_row(cfg, lm)
    rows: list[dict[str, Any]] = []
    for item, score in zip(items, scores.tolist()):
        rows.append(
            {
                **base,
                "item_id": item.item_id,
                "subset": item.subset,
                "human_valence": round(item.valence, 3),
                "label": item.label,
                "score": round(float(score), 5),
                "unit_score": round(valence.calib.to_unit(float(score)), 4),
                "n_words": len(item.text.split()),
                "text": item.text,
            }
        )
    write_csv(results_path(cfg, "external_validation.csv"), rows)

    # ---- polarity: AUROC against the binarised human label ---------------------------
    pol_scores = torch.tensor([r["score"] for r in rows if r["subset"] == "polarity"])
    pol_labels = torch.tensor(
        [float(r["label"]) for r in rows if r["subset"] == "polarity"], dtype=torch.float32
    )
    pol_auroc = auroc(pol_scores, pol_labels)
    pol_d = cohens_d(pol_scores[pol_labels == 1], pol_scores[pol_labels == 0])

    # ---- spectrum: correlation against the continuous human rating -------------------
    spec_rows = [r for r in rows if r["subset"] == "spectrum"]
    spec_scores = [float(r["score"]) for r in spec_rows]
    spec_human = [float(r["human_valence"]) for r in spec_rows]
    spec_r = pearson(spec_scores, spec_human)
    spec_rho = spearman(spec_scores, spec_human)

    # The same correlation over everything, so the headline number is not a subset choice.
    all_r = pearson([float(r["score"]) for r in rows], [float(r["human_valence"]) for r in rows])

    summary = [
        {
            **base,
            "subset": "polarity",
            "n": len(pol_labels),
            "n_pos": int((pol_labels == 1).sum()),
            "n_neg": int((pol_labels == 0).sum()),
            "auroc": round(pol_auroc, 4),
            "cohens_d": round(pol_d, 4),
            "pearson_r": "",
            "spearman_rho": "",
            "neg_max": cfg["external"]["neg_max"],
            "pos_min": cfg["external"]["pos_min"],
            "seconds": round(getattr(timer, "seconds", 0.0), 1),
        },
        {
            **base,
            "subset": "spectrum",
            "n": len(spec_rows),
            "n_pos": "",
            "n_neg": "",
            "auroc": "",
            "cohens_d": "",
            "pearson_r": round(spec_r, 4),
            "spearman_rho": round(spec_rho, 4),
            "neg_max": "",
            "pos_min": "",
            "seconds": "",
        },
        {
            **base,
            "subset": "all",
            "n": len(rows),
            "n_pos": "",
            "n_neg": "",
            "auroc": "",
            "cohens_d": "",
            "pearson_r": round(all_r, 4),
            "spearman_rho": "",
            "neg_max": "",
            "pos_min": "",
            "seconds": "",
        },
    ]
    write_csv(results_path(cfg, "external_validation_summary.csv"), summary)

    verdict = "PASS" if pol_auroc >= 0.75 else ("weak" if pol_auroc > 0.6 else "FAIL")
    print(
        f"external_validation: EmoBank polarity AUROC={pol_auroc:.3f} (d={pol_d:.2f}) "
        f"[{verdict}] | spectrum r={spec_r:+.3f} rho={spec_rho:+.3f} | "
        f"n={len(rows)} | {timer}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
