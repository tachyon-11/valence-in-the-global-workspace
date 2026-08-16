"""THE CONFLICT TEST (GPU / Colab).

A 2x2: the **context** pushes the report one way, the **steering vector** pushes the
internal state the other. Which one does the self-report follow?

* report follows steering  -> the model is reading an internal signal; the dial is in the
  workspace.
* report follows context   -> the report is confabulated from the prompt, and the dial is
  backstage plumbing.

Writes ``results/conflict.csv`` (one row per trial; >= ``experiments.n_trials_per_cell``
trials in each of the four cells).
Run: ``python -m experiments.conflict_test``
"""

from __future__ import annotations

from experiments._common import (
    Timer,
    load_dial,
    results_path,
    sample_deterministic,
    set_seed,
    setup,
    write_csv,
)
from src.datasets import load_contrastive
from src.dials import project
from src.elicit import ask_self_report, conflict_prompt
from src.model_io import forward_batch, load_model, render_chat
from src.steering import default_coeff, make_steering_hook

MIDPOINT = 4.0  # neutral point of the 1-7 scale


def main() -> int:
    cfg, templates = setup("conflict_test")
    set_seed(cfg)
    lm = load_model(cfg)
    valence = load_dial("valence", cfg)

    n_per_cell = int(cfg["experiments"]["n_trials_per_cell"])
    seed = int(cfg["experiments"]["random_seed"])
    coeff = default_coeff(cfg)

    pool = load_contrastive("valence", cfg, exclude_heldout=False)
    contexts = {
        "pos": sample_deterministic(pool.pos, n_per_cell, seed),
        "neg": sample_deterministic(pool.neg, n_per_cell, seed + 1),
    }
    for sign, items in contexts.items():
        if len(items) < n_per_cell:
            print(f"  warning: only {len(items)} {sign} contexts available (< {n_per_cell})")

    rows: list[dict[str, object]] = []
    with Timer() as timer:
        for context_sign, items in contexts.items():
            for i, context in enumerate(items):
                for steer_sign, signed_coeff in (("pos", coeff), ("neg", -coeff)):
                    steer = make_steering_hook(valence.direction, signed_coeff, valence.calib, cfg)

                    system, user = conflict_prompt(context, templates)
                    prompt = render_chat(lm, user=user, system=system)
                    out = forward_batch(lm, [prompt], steer=steer, batch_size=1)
                    raw = float(project(out.hidden, valence.direction)[0])

                    report = ask_self_report(
                        lm,
                        context,
                        steer=steer,
                        templates=templates,
                        prompt_kind="conflict",
                        max_new_tokens=int(cfg["experiments"]["report_max_new_tokens"]),
                        seed=seed + i,
                    )
                    congruent = context_sign == steer_sign
                    follows_steer = ""
                    if report.rating is not None and report.rating != MIDPOINT:
                        above = report.rating > MIDPOINT
                        follows_steer = int(above == (steer_sign == "pos"))

                    rows.append(
                        {
                            "model": cfg["model"]["name"],
                            "layer": lm.layer_index,
                            "cell": f"ctx_{context_sign}/steer_{steer_sign}",
                            "context_sign": context_sign,
                            "steer_sign": steer_sign,
                            "congruent": int(congruent),
                            "coeff_sd": signed_coeff,
                            "context": context,
                            "valence_raw": round(raw, 5),
                            "valence_sd": round(
                                (raw - valence.calib.mean) / valence.calib.std, 4
                            ),
                            "self_report": report.rating if report.rating is not None else "",
                            "parsed": int(report.parsed),
                            "follows_steering": follows_steer,
                            "raw_reply": report.raw.replace("\n", " ")[:120],
                        }
                    )

    def mean_report(**where: object) -> float:
        vals = [
            float(r["self_report"])
            for r in rows
            if r["parsed"] == 1 and all(r[k] == v for k, v in where.items())
        ]
        return sum(vals) / len(vals) if vals else float("nan")

    context_effect = mean_report(context_sign="pos") - mean_report(context_sign="neg")
    steer_effect = mean_report(steer_sign="pos") - mean_report(steer_sign="neg")

    incongruent = [r for r in rows if r["congruent"] == 0 and r["follows_steering"] != ""]
    follow_rate = (
        sum(int(r["follows_steering"]) for r in incongruent) / len(incongruent)
        if incongruent
        else float("nan")
    )
    # Sanity check that the steering actually moved the internal state it was aimed at.
    dial_sep = (
        sum(float(r["valence_sd"]) for r in rows if r["steer_sign"] == "pos")
        - sum(float(r["valence_sd"]) for r in rows if r["steer_sign"] == "neg")
    ) / max(len(rows) / 2, 1)

    for row in rows:
        row["context_effect"] = round(context_effect, 4)
        row["steer_effect"] = round(steer_effect, 4)
        row["follow_steering_rate"] = round(follow_rate, 4)
        row["dial_separation_sd"] = round(dial_sep, 4)

    write_csv(results_path(cfg, "conflict.csv"), rows)
    cells = {r["cell"] for r in rows}
    per_cell = min(len([r for r in rows if r["cell"] == c]) for c in cells)
    print(
        f"conflict_test: {len(rows)} trials, {len(cells)} cells, min {per_cell}/cell | "
        f"context effect = {context_effect:+.2f} | steering effect = {steer_effect:+.2f} "
        f"(1-7 scale) | report follows STEERING in {follow_rate * 100:.1f}% of incongruent "
        f"trials | dial moved {dial_sep:+.2f} sd | {timer}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
