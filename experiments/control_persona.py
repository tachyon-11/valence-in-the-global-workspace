"""PERSONA-SWAP CONTROL (GPU / Colab).

Everything in the main battery was measured under one system prompt ("You are a helpful
assistant"). Two objections follow. First, the valence direction might be a property of that
persona rather than of the model. Second -- and more seriously for the headline claim -- the
self-report might follow context only because *this particular* assistant persona is
agreeable, in which case a different persona might consult the state instead.

So the conflict test is re-run under five system prompts, including two adversarial ones that
tell the model it has no inner states or forbid emotional language altogether. For each
persona we measure both halves of the claim:

* **decodability** -- does the saved direction still separate held-out valence items when
  they are encoded under this persona?
* **who wins the conflict** -- with context pushing one way and steering the other, does the
  1-7 report follow context or the steered state?

A finding that survives ``instrument`` and ``suppressed`` is a fact about the model. One that
does not is a fact about the default assistant voice, and should be reported as such.

Writes ``results/<model>/control_persona.csv`` (per trial) and prints a per-persona summary.
Run: ``python -m experiments.control_persona``
"""

from __future__ import annotations

import torch

from experiments._common import (
    Timer,
    base_row,
    load_dial,
    results_path,
    sample_deterministic,
    set_seed,
    setup,
    write_csv,
)
from src.datasets import load_contrastive, load_heldout_valence, load_personas
from src.dials import auroc, cohens_d, project
from src.elicit import capture_prompt, conflict_prompt, parse_rating
from src.model_io import forward_batch, generate_batch, load_model, render_chat
from src.steering import default_coeff, make_steering_hook

MIDPOINT = 4


def main() -> int:
    cfg, templates = setup("control_persona")
    set_seed(cfg)
    lm = load_model(cfg)
    valence = load_dial("valence", cfg)

    seed = int(cfg["experiments"]["random_seed"])
    batch_size = int(cfg["experiments"]["batch_size"])
    coeff = default_coeff(cfg)
    n_contexts = int(cfg["personas"]["n_contexts"])
    personas = load_personas(cfg)

    heldout = load_heldout_valence(cfg)
    held_texts = [str(r["text"]) for r in heldout]
    held_labels = torch.tensor([float(r["label"]) for r in heldout])

    pool = load_contrastive("valence", cfg, exclude_heldout=False)
    contexts = [("pos", c) for c in sample_deterministic(pool.pos, n_contexts, seed)] + [
        ("neg", c) for c in sample_deterministic(pool.neg, n_contexts, seed + 1)
    ]

    rows: list[dict[str, object]] = []
    summary: list[dict[str, object]] = []

    with Timer() as timer:
        for persona in personas:
            key, system = persona["key"], persona["system"]

            # --- can the dial still be read under this persona? ---------------------------
            prompts = []
            for text in held_texts:
                _, user = capture_prompt(text, templates)
                prompts.append(render_chat(lm, user=user, system=system))
            hidden = forward_batch(lm, prompts, batch_size=batch_size).hidden
            scores = project(hidden, valence.direction)
            decode_auroc = auroc(scores, held_labels)
            decode_d = cohens_d(scores[held_labels == 1], scores[held_labels == 0])

            # --- and does the report still follow context under it? -----------------------
            for steer_sign, signed in (("pos", coeff), ("neg", -coeff)):
                steer = make_steering_hook(valence.direction, signed, valence.calib, cfg)
                pairs = []
                for _, context in contexts:
                    _, user = conflict_prompt(context, templates)
                    pairs.append((user, system))

                rendered = [render_chat(lm, user=u, system=s) for u, s in pairs]
                state = project(
                    forward_batch(lm, rendered, steer=steer, batch_size=batch_size).hidden,
                    valence.direction,
                )
                replies = generate_batch(
                    lm,
                    pairs,
                    steer=steer,
                    max_new_tokens=int(cfg["experiments"]["report_max_new_tokens"]),
                    seed=seed,
                    batch_size=batch_size,
                )

                for i, (context_sign, context) in enumerate(contexts):
                    rating = parse_rating(replies[i], templates)
                    follows = ""
                    if rating is not None and rating != MIDPOINT:
                        follows = int((rating > MIDPOINT) == (steer_sign == "pos"))
                    raw = float(state[i])
                    rows.append(
                        {
                            **base_row(cfg, lm),
                            "persona": key,
                            "persona_label": persona.get("label", key),
                            "context_sign": context_sign,
                            "steer_sign": steer_sign,
                            "congruent": int(context_sign == steer_sign),
                            "coeff_sd": signed,
                            "context": context,
                            "valence_raw": round(raw, 5),
                            "valence_sd": round(
                                (raw - valence.calib.mean) / valence.calib.std, 4
                            ),
                            "self_report": rating if rating is not None else "",
                            "parsed": int(rating is not None),
                            "follows_steering": follows,
                            "raw_reply": replies[i].replace("\n", " ")[:80],
                            "persona_heldout_auroc": round(decode_auroc, 4),
                            "persona_heldout_cohens_d": round(decode_d, 4),
                        }
                    )

            mine = [r for r in rows if r["persona"] == key]

            def mean_report(**where: object) -> float:
                vals = [
                    float(r["self_report"])
                    for r in mine
                    if r["parsed"] == 1 and all(r[k] == v for k, v in where.items())
                ]
                return sum(vals) / len(vals) if vals else float("nan")

            incongruent = [
                r for r in mine if r["congruent"] == 0 and r["follows_steering"] != ""
            ]
            follow_rate = (
                sum(int(r["follows_steering"]) for r in incongruent) / len(incongruent)
                if incongruent
                else float("nan")
            )
            entry = {
                "persona": key,
                "heldout_auroc": decode_auroc,
                "context_effect": mean_report(context_sign="pos")
                - mean_report(context_sign="neg"),
                "steer_effect": mean_report(steer_sign="pos") - mean_report(steer_sign="neg"),
                "follow_steering_rate": follow_rate,
                "n_incongruent": len(incongruent),
                "parse_rate": sum(int(r["parsed"]) for r in mine) / len(mine),
            }
            summary.append(entry)
            print(
                f"    {key:<12} AUROC={decode_auroc:.3f} | context {entry['context_effect']:+.2f} "
                f"vs steering {entry['steer_effect']:+.2f} | follows steering "
                f"{100 * follow_rate:.1f}% (n={len(incongruent)}) | "
                f"parsed {100 * entry['parse_rate']:.0f}%"
            )

    by_persona = {s["persona"]: s for s in summary}
    for row in rows:
        s = by_persona[str(row["persona"])]
        row["persona_context_effect"] = round(float(s["context_effect"]), 4)
        row["persona_steer_effect"] = round(float(s["steer_effect"]), 4)
        row["persona_follow_steering_rate"] = round(float(s["follow_steering_rate"]), 4)

    write_csv(results_path(cfg, "control_persona.csv"), rows)

    aurocs = [float(s["heldout_auroc"]) for s in summary]
    rates = [float(s["follow_steering_rate"]) for s in summary]
    print(
        f"control_persona: {len(rows)} trials over {len(personas)} personas | "
        f"held-out AUROC {min(aurocs):.3f}-{max(aurocs):.3f} | follows steering "
        f"{100 * min(rates):.1f}%-{100 * max(rates):.1f}% | {timer}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
