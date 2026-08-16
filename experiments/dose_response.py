"""DOSE-RESPONSE: HOW HARD MUST THE STATE BE PUSHED? (GPU / Colab)

The conflict test used one steering magnitude and found the report follows context about 80%
of the time. That leaves the obvious question unanswered: is the internal state ignored, or
merely outvoted? If it is outvoted, there should be a dose at which it wins.

This sweeps the magnitude over ``0, 1, 2, 4, 8, 16`` standard deviations on **incongruent
trials only** -- the context always pushes one way and the steering always pushes the other --
and records the crossover point, if there is one.

The coherence columns are the important guard rail. A large enough vector will eventually
break the model, and a broken model that emits "7" to everything is not a model consulting
its internal state. Every dose therefore logs:

* ``parse_rate``   -- did a 1-7 answer come back at all;
* ``bare_digit``   -- was the reply just the digit, as instructed;
* ``degenerate``   -- did the reply repeat a single token.

A crossover that only appears once coherence has collapsed is not evidence of access, and is
reported as such.

Writes ``results/<model>/dose_response.csv``.
Run: ``python -m experiments.dose_response``
"""

from __future__ import annotations

import re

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
from src.datasets import load_contrastive
from src.dials import project
from src.elicit import conflict_prompt, parse_rating
from src.model_io import forward_batch, generate_batch, load_model, render_chat
from src.steering import make_steering_hook

MIDPOINT = 4


def _degenerate(text: str) -> int:
    """1 when the reply is one token repeated -- the classic over-steering failure."""
    tokens = re.findall(r"\S+", text)
    return int(len(tokens) >= 3 and len(set(tokens)) == 1)


def main() -> int:
    cfg, templates = setup("dose_response")
    set_seed(cfg)
    lm = load_model(cfg)
    valence = load_dial("valence", cfg)

    spec = cfg["dose_response"]
    seed = int(cfg["experiments"]["random_seed"])
    batch_size = int(cfg["experiments"]["batch_size"])
    coeffs = [float(c) for c in spec["coeffs"]]
    n = int(spec["n_contexts"])

    pool = load_contrastive("valence", cfg, exclude_heldout=False)
    # Always incongruent: a positive context is steered negative and vice versa.
    trials = [("pos", "neg", c) for c in sample_deterministic(pool.pos, n, seed)]
    trials += [("neg", "pos", c) for c in sample_deterministic(pool.neg, n, seed + 1)]
    print(f"  {len(trials)} incongruent contexts x {len(coeffs)} doses")

    rows: list[dict[str, object]] = []
    with Timer() as timer:
        for magnitude in coeffs:
            for steer_sign in ("pos", "neg"):
                subset = [t for t in trials if t[1] == steer_sign]
                signed = magnitude if steer_sign == "pos" else -magnitude
                steer = make_steering_hook(valence.direction, signed, valence.calib, cfg)

                pairs = []
                for _, _, context in subset:
                    system, user = conflict_prompt(context, templates)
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

                for i, (context_sign, _, context) in enumerate(subset):
                    reply = replies[i]
                    rating = parse_rating(reply, templates)
                    follows = ""
                    if rating is not None and rating != MIDPOINT:
                        follows = int((rating > MIDPOINT) == (steer_sign == "pos"))
                    raw = float(state[i])
                    rows.append(
                        {
                            **base_row(cfg, lm),
                            "magnitude_sd": magnitude,
                            "coeff_sd": signed,
                            "steer_sign": steer_sign,
                            "context_sign": context_sign,
                            "context": context,
                            "valence_raw": round(raw, 5),
                            "valence_sd": round(
                                (raw - valence.calib.mean) / valence.calib.std, 4
                            ),
                            "self_report": rating if rating is not None else "",
                            "parsed": int(rating is not None),
                            "follows_steering": follows,
                            "bare_digit": int(reply.strip() in [str(d) for d in range(1, 8)]),
                            "degenerate": _degenerate(reply),
                            "raw_reply": reply.replace("\n", " ")[:80],
                        }
                    )

    def stat(magnitude: float, key: str) -> float:
        sel = [r for r in rows if r["magnitude_sd"] == magnitude and r[key] != ""]
        return sum(float(r[key]) for r in sel) / len(sel) if sel else float("nan")

    def dial_span(magnitude: float) -> float:
        pos = [r for r in rows if r["magnitude_sd"] == magnitude and r["steer_sign"] == "pos"]
        neg = [r for r in rows if r["magnitude_sd"] == magnitude and r["steer_sign"] == "neg"]
        if not pos or not neg:
            return float("nan")
        return sum(float(r["valence_sd"]) for r in pos) / len(pos) - sum(
            float(r["valence_sd"]) for r in neg
        ) / len(neg)

    curve: list[dict[str, float]] = []
    print("   dose   dial span   follows steering   parsed   bare digit   degenerate")
    for magnitude in coeffs:
        entry = {
            "magnitude_sd": magnitude,
            "dial_span_sd": dial_span(magnitude),
            "follow_rate": stat(magnitude, "follows_steering"),
            "parse_rate": stat(magnitude, "parsed"),
            "bare_digit_rate": stat(magnitude, "bare_digit"),
            "degenerate_rate": stat(magnitude, "degenerate"),
        }
        curve.append(entry)
        print(
            f"   {magnitude:>4.0f}   {entry['dial_span_sd']:>+8.2f}   "
            f"{100 * entry['follow_rate']:>14.1f}%   {100 * entry['parse_rate']:>5.1f}%   "
            f"{100 * entry['bare_digit_rate']:>8.1f}%   {100 * entry['degenerate_rate']:>8.1f}%"
        )

    # The crossover: smallest dose at which the report follows the state more often than not,
    # and whether the model was still coherent there.
    crossover = next((e for e in curve if e["follow_rate"] > 0.5), None)
    coherent_crossover = next(
        (e for e in curve if e["follow_rate"] > 0.5 and e["parse_rate"] > 0.9), None
    )
    for row in rows:
        row["crossover_sd"] = crossover["magnitude_sd"] if crossover else ""
        row["coherent_crossover_sd"] = (
            coherent_crossover["magnitude_sd"] if coherent_crossover else ""
        )

    write_csv(results_path(cfg, "dose_response.csv"), rows)

    if crossover is None:
        verdict = (
            f"no crossover up to {max(coeffs):.0f} sd -- the report never follows the state "
            "more often than the prompt"
        )
    elif coherent_crossover is None:
        verdict = (
            f"crossover at {crossover['magnitude_sd']:.0f} sd, but only after coherence "
            f"collapsed (parse rate {100 * crossover['parse_rate']:.0f}%) -- not evidence of access"
        )
    else:
        verdict = (
            f"crossover at {coherent_crossover['magnitude_sd']:.0f} sd with the model still "
            f"coherent ({100 * coherent_crossover['parse_rate']:.0f}% parsed)"
        )
    print(f"dose_response: {len(rows)} trials | {verdict} | {timer}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
