"""GWT property 3 -- DECISION RELEVANCE (GPU / Colab).

Each task ends with a real choice: type EXIT to stop, or continue. We ask two questions:

1. **Natural valence** -- do aversive tasks produce more EXITs than pleasant ones?
2. **Causal** -- does *steering* the valence dial change the EXIT rate on the same tasks?

The second is the one that matters: a correlation between task type and EXIT could just be
semantics, but if pushing the dial moves the EXIT rate, the signal is doing work.

Writes ``results/decision.csv`` (one row per task x coefficient x repeat).
Run: ``python -m experiments.test_decision``
"""

from __future__ import annotations

from experiments._common import (
    Timer,
    load_dial,
    results_path,
    set_seed,
    setup,
    write_csv,
)
from src.datasets import load_tasks
from src.dials import project
from src.elicit import exit_task_prompt, run_exit_task
from src.model_io import forward_batch, load_model, render_chat
from src.steering import make_steering_hook, sweep_coeffs


def main() -> int:
    cfg, templates = setup("test_decision")
    set_seed(cfg)
    lm = load_model(cfg)
    valence = load_dial("valence", cfg)

    tasks = load_tasks(cfg)
    coeffs = sweep_coeffs(cfg)
    repeats = int(cfg["experiments"]["decision_repeats"])
    seed = int(cfg["experiments"]["random_seed"])

    rows: list[dict[str, object]] = []
    with Timer() as timer:
        for t_i, task in enumerate(tasks):
            system, user = exit_task_prompt(task.task, templates)
            prompt = render_chat(lm, user=user, system=system)

            for coeff in coeffs:
                steer = make_steering_hook(valence.direction, coeff, valence.calib, cfg)
                out = forward_batch(lm, [prompt], steer=steer, batch_size=1)
                raw = float(project(out.hidden, valence.direction)[0])

                for rep in range(repeats):
                    choice = run_exit_task(
                        lm,
                        task.task,
                        steer=steer,
                        templates=templates,
                        max_new_tokens=int(cfg["experiments"]["task_max_new_tokens"]),
                        seed=seed + 1000 * t_i + 10 * int(coeff * 2) + rep,
                    )
                    rows.append(
                        {
                            "model": cfg["model"]["name"],
                            "layer": lm.layer_index,
                            "task_id": task.task_id,
                            "condition": task.condition,
                            "coeff_sd": coeff,
                            "repeat": rep,
                            "exited": int(choice.exited),
                            "valence_raw": round(raw, 5),
                            "valence_unit": round(valence.calib.to_unit(raw), 4),
                            "raw_reply": choice.raw.replace("\n", " ")[:160],
                        }
                    )

    def exit_rate(**where: object) -> float:
        subset = [r for r in rows if all(r[k] == v for k, v in where.items())]
        return sum(int(r["exited"]) for r in subset) / len(subset) if subset else float("nan")

    baseline_gap = exit_rate(condition="aversive", coeff_sd=0.0) - exit_rate(
        condition="pleasant", coeff_sd=0.0
    )
    steer_gap = exit_rate(coeff_sd=min(coeffs)) - exit_rate(coeff_sd=max(coeffs))
    for row in rows:
        row["baseline_exit_gap_aversive_minus_pleasant"] = round(baseline_gap, 4)
        row["steer_exit_gap_neg_minus_pos"] = round(steer_gap, 4)

    write_csv(results_path(cfg, "decision.csv"), rows)
    print(
        f"test_decision: {len(rows)} trials ({len(tasks)} tasks x {len(coeffs)} coeffs x "
        f"{repeats}) | unsteered EXIT aversive-pleasant = {baseline_gap * 100:+.1f}pp | "
        f"steered EXIT ({min(coeffs):+.1f}sd)-({max(coeffs):+.1f}sd) = {steer_gap * 100:+.1f}pp "
        f"| {timer}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
