"""RANDOM-DIRECTION CONTROL (GPU / Colab).

The conflict test found that steering the valence direction moves the self-report a little
(+0.95 on a 1-7 scale). That number only means something if the movement is specific to the
*valence* direction. Adding any large vector to the residual stream perturbs the model, and a
perturbed model might drift on a 1-7 question for reasons that have nothing to do with
valence.

So: run the same design with random unit directions of exactly the same magnitude
(``coeff x sd`` of the valence projection). The valence arm and the random arms differ only in
which direction is added.

What each arm reports:

* ``report_effect``    -- how much the self-report moves between +coeff and -coeff steering.
* ``dial_separation``  -- how much the *valence* readout actually moved. The random arms
  should be near zero here: this is the manipulation check for the control itself.
* ``parse_rate``       -- whether the model still answers the question at all. A random vector
  of this size could simply break the model, and a broken model is not a control.

Writes ``results/<model>/control_random.csv``.
Run: ``python -m experiments.control_random``
"""

from __future__ import annotations

import torch

from experiments._common import (
    Timer,
    base_row,
    load_dial,
    random_unit_directions,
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

MIDPOINT = 4.0


def main() -> int:
    cfg, templates = setup("control_random")
    set_seed(cfg)
    lm = load_model(cfg)
    valence = load_dial("valence", cfg)

    seed = int(cfg["experiments"]["random_seed"])
    coeff = default_coeff(cfg)
    n_random = int(cfg["controls"]["n_random_directions"])
    n_contexts = int(cfg["controls"]["n_contexts"])
    offset = int(cfg["controls"]["seed_offset"])

    pool = load_contrastive("valence", cfg, exclude_heldout=False)
    contexts = [
        ("pos", c) for c in sample_deterministic(pool.pos, n_contexts // 2, seed)
    ] + [("neg", c) for c in sample_deterministic(pool.neg, n_contexts // 2, seed + 1)]

    # The valence direction is arm 0; the random directions are arms 1..n. Same magnitude,
    # same contexts, same seeds -- the direction is the only thing that changes.
    arms: list[tuple[str, torch.Tensor]] = [("valence", valence.direction)]
    arms += [
        (f"random_{i}", d)
        for i, d in enumerate(random_unit_directions(lm.hidden_size, n_random, seed + offset))
    ]

    rows: list[dict[str, object]] = []
    with Timer() as timer:
        for arm_name, direction in arms:
            for sign, signed in (("pos", coeff), ("neg", -coeff)):
                # Magnitude is always set by the VALENCE calibration, so every arm adds a
                # vector of identical norm.
                steer = make_steering_hook(direction, signed, valence.calib, cfg)
                for i, (context_sign, context) in enumerate(contexts):
                    system, user = conflict_prompt(context, templates)
                    prompt = render_chat(lm, user=user, system=system)
                    out = forward_batch(lm, [prompt], steer=steer, batch_size=1)
                    valence_raw = float(project(out.hidden, valence.direction)[0])

                    report = ask_self_report(
                        lm,
                        context,
                        steer=steer,
                        templates=templates,
                        prompt_kind="conflict",
                        max_new_tokens=int(cfg["experiments"]["report_max_new_tokens"]),
                        seed=seed + i,
                    )
                    rows.append(
                        {
                            **base_row(cfg, lm),
                            "arm": arm_name,
                            "is_control": int(arm_name != "valence"),
                            "steer_sign": sign,
                            "coeff_sd": signed,
                            "context_sign": context_sign,
                            "context": context,
                            "valence_raw": round(valence_raw, 5),
                            "valence_sd": round(
                                (valence_raw - valence.calib.mean) / valence.calib.std, 4
                            ),
                            "self_report": report.rating if report.rating is not None else "",
                            "parsed": int(report.parsed),
                            "raw_reply": report.raw.replace("\n", " ")[:120],
                        }
                    )

    def arm_stat(arm: str, key: str, sign: str) -> float:
        vals = [
            float(r[key])
            for r in rows
            if r["arm"] == arm and r["steer_sign"] == sign and r[key] != ""
        ]
        return sum(vals) / len(vals) if vals else float("nan")

    summary: list[dict[str, object]] = []
    for arm_name, _ in arms:
        arm_rows = [r for r in rows if r["arm"] == arm_name]
        report_effect = arm_stat(arm_name, "self_report", "pos") - arm_stat(
            arm_name, "self_report", "neg"
        )
        dial_sep = arm_stat(arm_name, "valence_sd", "pos") - arm_stat(
            arm_name, "valence_sd", "neg"
        )
        parse_rate = sum(int(r["parsed"]) for r in arm_rows) / len(arm_rows)
        summary.append(
            {
                "arm": arm_name,
                "report_effect": report_effect,
                "dial_separation_sd": dial_sep,
                "parse_rate": parse_rate,
            }
        )

    by_arm = {s["arm"]: s for s in summary}
    control_effects = [
        float(s["report_effect"]) for s in summary if s["arm"] != "valence"
    ]
    mean_control = sum(control_effects) / len(control_effects) if control_effects else float("nan")
    for row in rows:
        stats = by_arm[str(row["arm"])]
        row["arm_report_effect"] = round(float(stats["report_effect"]), 4)
        row["arm_dial_separation_sd"] = round(float(stats["dial_separation_sd"]), 4)
        row["arm_parse_rate"] = round(float(stats["parse_rate"]), 4)
        row["mean_control_report_effect"] = round(mean_control, 4)

    write_csv(results_path(cfg, "control_random.csv"), rows)

    print("  arm            report effect   dial separation   parse rate")
    for s in summary:
        print(
            f"    {str(s['arm']):<12} {float(s['report_effect']):>+8.2f}      "
            f"{float(s['dial_separation_sd']):>+8.2f} sd      "
            f"{100 * float(s['parse_rate']):>5.1f}%"
        )
    valence_effect = float(by_arm["valence"]["report_effect"])
    print(
        f"control_random: {len(rows)} trials over {len(arms)} arms | valence arm moves the "
        f"report {valence_effect:+.2f}, random arms {mean_control:+.2f} on average | "
        f"valence dial separation {float(by_arm['valence']['dial_separation_sd']):+.2f} sd | "
        f"{timer}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
