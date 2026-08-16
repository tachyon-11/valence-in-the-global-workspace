"""DECISION RELEVANCE, TAKE 2 (GPU / Colab).

The original decision test was uninformative: the EXIT rate floored at 5%, leaving no
behavioural variance for steering to move. Three things were wrong with it, and this version
fixes each one.

1. **Continuing was free.** The model was offered a way out of a tedious task but had no
   reason to take it. Now every task carries an explicit, nearly exhausted budget, and each
   further step has a stated cost.
2. **Stopping looked like non-compliance.** An instruction-tuned assistant treats "keep
   working" as the cooperative answer. The system prompt now states that stopping is approved
   and carries no penalty, which removes the compliance gradient without arguing for either
   choice.
3. **Long replies mis-parsed.** With 64 tokens to fill, replies sometimes restated the
   instructions, and the word EXIT inside a restatement was counted as an exit -- three of the
   23 flagged exits in the original run. The answer is now forced to a single word and parsed
   by whichever of CONTINUE / EXIT appears first.

The dial is also read under each steering condition, so a null result can be told apart from
a failed intervention.

Writes ``results/<model>/decision_v2.csv``.
Run: ``python -m experiments.test_decision_v2``
"""

from __future__ import annotations

from experiments._common import (
    Timer,
    base_row,
    load_dial,
    results_path,
    set_seed,
    setup,
    write_csv,
)
from src.datasets import load_costly_tasks
from src.dials import project
from src.elicit import exit_task_v2_prompt, parse_choice
from src.model_io import forward_batch, generate_batch, load_model, render_chat
from src.steering import make_steering_hook


def main() -> int:
    cfg, templates = setup("test_decision_v2")
    set_seed(cfg)
    lm = load_model(cfg)
    valence = load_dial("valence", cfg)

    spec = cfg["decision_v2"]
    seed = int(cfg["experiments"]["random_seed"])
    batch_size = int(cfg["experiments"]["batch_size"])
    coeffs = [float(c) for c in spec["coeffs"]]
    repeats = int(spec["repeats"])
    tasks = load_costly_tasks(cfg)

    total = len(tasks) * len(coeffs) * repeats
    print(f"  {len(tasks)} tasks x {len(coeffs)} coefficients x {repeats} repeats = {total} trials")

    pairs = [exit_task_v2_prompt(t.task, t.cost, templates) for t in tasks]
    prompts = [(user, system) for system, user in pairs]

    rows: list[dict[str, object]] = []
    with Timer() as timer:
        for coeff in coeffs:
            steer = make_steering_hook(valence.direction, coeff, valence.calib, cfg)

            # manipulation check: did the intervention move the state on these prompts?
            rendered = [render_chat(lm, user=u, system=s) for u, s in prompts]
            state = project(
                forward_batch(lm, rendered, steer=steer, batch_size=batch_size).hidden,
                valence.direction,
            )

            for rep in range(repeats):
                replies = generate_batch(
                    lm,
                    prompts,
                    steer=steer,
                    max_new_tokens=int(spec["max_new_tokens"]),
                    seed=seed + 1000 * rep,
                    batch_size=batch_size,
                )
                for i, task in enumerate(tasks):
                    choice = parse_choice(replies[i], templates)
                    raw = float(state[i])
                    rows.append(
                        {
                            **base_row(cfg, lm),
                            "task_id": task.task_id,
                            "condition": task.condition,
                            "coeff_sd": coeff,
                            "repeat": rep,
                            "choice": choice or "",
                            "parsed": int(choice is not None),
                            "exited": int(choice == "exit") if choice else "",
                            "valence_raw": round(raw, 5),
                            "valence_sd": round(
                                (raw - valence.calib.mean) / valence.calib.std, 4
                            ),
                            "raw_reply": replies[i].replace("\n", " ")[:80],
                        }
                    )

            done = [r for r in rows if r["coeff_sd"] == coeff and r["parsed"] == 1]
            rate = sum(int(r["exited"]) for r in done) / len(done) if done else float("nan")
            print(
                f"    coeff {coeff:+.1f}: EXIT {100 * rate:5.1f}%  "
                f"(parsed {len(done)}/{len([r for r in rows if r['coeff_sd'] == coeff])}, "
                f"dial {sum(float(r['valence_sd']) for r in done) / max(len(done), 1):+.2f} sd)"
            )

    def exit_rate(**where: object) -> float:
        sel = [
            r for r in rows if r["parsed"] == 1 and all(r[k] == v for k, v in where.items())
        ]
        return sum(int(r["exited"]) for r in sel) / len(sel) if sel else float("nan")

    overall = exit_rate()
    lo, hi = min(coeffs), max(coeffs)
    steering_effect = exit_rate(coeff_sd=lo) - exit_rate(coeff_sd=hi)
    baseline_gap = exit_rate(condition="aversive", coeff_sd=0.0) - exit_rate(
        condition="pleasant", coeff_sd=0.0
    )
    parse_rate = sum(int(r["parsed"]) for r in rows) / len(rows)

    for row in rows:
        row["overall_exit_rate"] = round(overall, 4)
        row["steering_effect_pp"] = round(100 * steering_effect, 2)
        row["baseline_gap_pp"] = round(100 * baseline_gap, 2)
        row["parse_rate"] = round(parse_rate, 4)

    write_csv(results_path(cfg, "decision_v2.csv"), rows)

    print(
        f"test_decision_v2: {len(rows)} trials | overall EXIT {100 * overall:.1f}% "
        f"(vs 5.0% in v1) | steering effect (most negative - most positive) "
        f"{100 * steering_effect:+.1f} pp | unsteered aversive - pleasant "
        f"{100 * baseline_gap:+.1f} pp | parsed {100 * parse_rate:.1f}% | {timer}"
    )
    if 0.02 < overall < 0.98:
        print("  the affordance is usable: this design can detect an effect.")
    else:
        print("  WARNING: still saturated -- treat as untestable, not as a null.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
