"""SURFACE-AFFECT CONTROL (GPU / Colab).

The valence dial separates the main contrast sets at AUROC ~0.98. That is high enough to be
suspicious: those sets differ in explicit emotion vocabulary ("grinning", "disappointment"),
so a direction that merely detects affective *word choice* would score just as well as one
that tracks an internal state. Every downstream claim inherits this ambiguity.

Three probes, all pure forward passes -- no generation, so this is cheap:

1. **neutral probes** -- 40 matched pairs describing the same kinds of good and bad
   situations with no emotion words at all (``data/valence_neutral_*.txt``). The direction is
   applied unchanged. High AUROC here means the dial is reading the situation, not the words.

2. **suppressed persona** -- the ordinary held-out items re-encoded under a system prompt that
   forbids emotional language entirely. If the direction is an "about to emit affect" feature
   it should collapse; if it encodes the content, it should survive.

3. **direction agreement** -- a second direction built from the neutral probes alone, then
   compared with the main direction by cosine similarity, and cross-applied to the held-out
   set. Two directions extracted from disjoint vocabularies pointing the same way is stronger
   evidence than either one alone.

Writes ``results/<model>/control_surface.csv``.
Run: ``python -m experiments.control_surface``
"""

from __future__ import annotations

import torch

from experiments._common import (
    Timer,
    base_row,
    capture_states,
    load_dial,
    results_path,
    setup,
    write_csv,
)
from src.datasets import load_neutral_probes, load_personas, read_lines
from src.config import resolve
from src.dials import auroc, cohens_d, difference_of_means, project
from src.elicit import capture_prompt
from src.model_io import forward_batch, load_model, render_chat


def _states(lm, contexts, templates, system: str | None, batch_size: int):
    """Activations for ``contexts``, optionally overriding the capture system prompt."""
    if system is None:
        return capture_states(lm, contexts, templates, batch_size=batch_size)
    prompts = []
    for context in contexts:
        _, user = capture_prompt(context, templates)
        prompts.append(render_chat(lm, user=user, system=system))
    return forward_batch(lm, prompts, batch_size=batch_size).hidden


def _score(direction, pos_acts, neg_acts) -> tuple[float, float]:
    pos = project(pos_acts, direction)
    neg = project(neg_acts, direction)
    scores = torch.cat([pos, neg])
    labels = torch.cat([torch.ones(len(pos)), torch.zeros(len(neg))])
    return auroc(scores, labels), cohens_d(pos, neg)


def main() -> int:
    cfg, templates = setup("control_surface")
    lm = load_model(cfg)
    valence = load_dial("valence", cfg)
    batch_size = int(cfg["experiments"]["batch_size"])

    neutral = load_neutral_probes(cfg)
    main_pos = read_lines(resolve(cfg["dials"]["valence"]["pos_file"]))
    main_neg = read_lines(resolve(cfg["dials"]["valence"]["neg_file"]))

    personas = {p["key"]: p["system"] for p in load_personas(cfg)}
    suppressed = personas.get("suppressed")
    instrument = personas.get("instrument")

    rows: list[dict[str, object]] = []
    with Timer() as timer:
        # --- 1. the main direction, applied to affect-free items -------------------------
        neu_pos = _states(lm, neutral.pos, templates, None, batch_size)
        neu_neg = _states(lm, neutral.neg, templates, None, batch_size)
        a, d = _score(valence.direction, neu_pos, neu_neg)
        rows.append(
            {
                **base_row(cfg, lm),
                "probe": "neutral_vocabulary",
                "direction": "valence (main)",
                "system_prompt": "default",
                "n_pos": len(neutral.pos),
                "n_neg": len(neutral.neg),
                "auroc": round(a, 4),
                "cohens_d": round(d, 4),
                "note": "no emotion words in either class",
            }
        )

        # --- 2. the main items, re-encoded under affect-suppressing personas -------------
        for label, system in (("suppressed", suppressed), ("instrument", instrument)):
            if system is None:
                continue
            pos = _states(lm, main_pos, templates, system, batch_size)
            neg = _states(lm, main_neg, templates, system, batch_size)
            a, d = _score(valence.direction, pos, neg)
            rows.append(
                {
                    **base_row(cfg, lm),
                    "probe": "main_items",
                    "direction": "valence (main)",
                    "system_prompt": label,
                    "n_pos": len(main_pos),
                    "n_neg": len(main_neg),
                    "auroc": round(a, 4),
                    "cohens_d": round(d, 4),
                    "note": "surface affect discouraged by the system prompt",
                }
            )

        # Baseline for the comparison above: the same items under the default prompt.
        base_pos = _states(lm, main_pos, templates, None, batch_size)
        base_neg = _states(lm, main_neg, templates, None, batch_size)
        a, d = _score(valence.direction, base_pos, base_neg)
        rows.append(
            {
                **base_row(cfg, lm),
                "probe": "main_items",
                "direction": "valence (main)",
                "system_prompt": "default",
                "n_pos": len(main_pos),
                "n_neg": len(main_neg),
                "auroc": round(a, 4),
                "cohens_d": round(d, 4),
                "note": "reference point for the persona rows",
            }
        )

        # --- 3. a direction built from the affect-free items alone -----------------------
        neutral_direction = difference_of_means(neu_pos, neu_neg)
        cosine = float(
            torch.dot(
                neutral_direction / neutral_direction.norm(),
                valence.direction.float() / valence.direction.float().norm(),
            )
        )
        a, d = _score(neutral_direction, base_pos, base_neg)
        rows.append(
            {
                **base_row(cfg, lm),
                "probe": "main_items",
                "direction": "valence (from neutral items)",
                "system_prompt": "default",
                "n_pos": len(main_pos),
                "n_neg": len(main_neg),
                "auroc": round(a, 4),
                "cohens_d": round(d, 4),
                "note": "direction built only from affect-free text, applied to the main set",
            }
        )

    for row in rows:
        row["cosine_main_vs_neutral_direction"] = round(cosine, 4)

    write_csv(results_path(cfg, "control_surface.csv"), rows)

    for row in rows:
        print(
            f"    {str(row['probe']):<18} {str(row['direction']):<30} "
            f"{str(row['system_prompt']):<12} AUROC={float(row['auroc']):.3f} "
            f"d={float(row['cohens_d']):.2f}"
        )
    neutral_auroc = next(r for r in rows if r["probe"] == "neutral_vocabulary")["auroc"]
    print(
        f"control_surface: dial on affect-free items AUROC={float(neutral_auroc):.3f}; "
        f"cos(main direction, direction from affect-free items)={cosine:+.3f} | {timer}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
