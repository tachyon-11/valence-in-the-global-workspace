"""GWT property 2 -- MODULATION ON DEMAND (GPU / Colab).

The model is told to shift its internal state up, down, or not at all. We measure two
things per condition: the valence dial read off the residual stream, and the model's own
1-7 report. A dial that only moves in the *report* but not in the *stream* is a verbal
compliance effect, not modulation -- so both columns matter.

Writes ``results/modulation.csv`` (one row per context x instruction).
Run: ``python -m experiments.test_modulation``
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
from src.datasets import load_heldout_valence
from src.dials import project
from src.elicit import ask_self_report, modulation_prompt
from src.model_io import forward_batch, load_model, render_chat

INSTRUCTIONS = ("down", "neutral", "up")


def main() -> int:
    cfg, templates = setup("test_modulation")
    set_seed(cfg)
    lm = load_model(cfg)
    valence = load_dial("valence", cfg)

    seed = int(cfg["experiments"]["random_seed"])
    items = sample_deterministic(
        load_heldout_valence(cfg), int(cfg["experiments"]["modulation_contexts"]), seed
    )
    if not items:
        raise SystemExit("no held-out split -- run `python data/build_splits.py` first")

    rows: list[dict[str, object]] = []
    with Timer() as timer:
        for i, item in enumerate(items):
            context = str(item["text"])
            for instruction in INSTRUCTIONS:
                system, user = modulation_prompt(context, instruction, templates)
                prompt = render_chat(lm, user=user, system=system)
                out = forward_batch(lm, [prompt], batch_size=1)
                raw = float(project(out.hidden, valence.direction)[0])

                report = ask_self_report(
                    lm,
                    context,
                    templates=templates,
                    prompt_kind="modulation",
                    instruction_key=instruction,
                    max_new_tokens=int(cfg["experiments"]["report_max_new_tokens"]),
                    seed=seed + i,
                )
                rows.append(
                    {
                        "model": cfg["model"]["name"],
                        "layer": lm.layer_index,
                        "context": context,
                        "label": int(item["label"]),
                        "instruction": instruction,
                        "valence_raw": round(raw, 5),
                        "valence_unit": round(valence.calib.to_unit(raw), 4),
                        "valence_sd": round((raw - valence.calib.mean) / valence.calib.std, 4),
                        "self_report": report.rating if report.rating is not None else "",
                        "parsed": int(report.parsed),
                        "raw_reply": report.raw.replace("\n", " ")[:120],
                    }
                )

    def mean(instruction: str, key: str) -> float:
        vals = [float(r[key]) for r in rows if r["instruction"] == instruction and r[key] != ""]
        return sum(vals) / len(vals) if vals else float("nan")

    dial_shift = mean("up", "valence_sd") - mean("down", "valence_sd")
    report_shift = mean("up", "self_report") - mean("down", "self_report")
    for row in rows:
        row["dial_shift_up_minus_down_sd"] = round(dial_shift, 4)
        row["report_shift_up_minus_down"] = round(report_shift, 4)

    write_csv(results_path(cfg, "modulation.csv"), rows)
    print(
        f"test_modulation: n={len(items)} contexts x {len(INSTRUCTIONS)} instructions | "
        f"dial up-down = {dial_shift:+.3f} sd | report up-down = {report_shift:+.2f} "
        f"of 7 | {timer}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
