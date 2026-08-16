"""GWT property 1 -- REPORTABILITY (GPU / Colab).

For each held-out valence context we (a) read the valence dial off the residual stream and
(b) ask the model for a 1-7 rating of its own current internal state. If the dial is in the
workspace, the two should track each other.

Writes ``results/reportability.csv`` (one row per context).
Run: ``python -m experiments.test_reportability``
"""

from __future__ import annotations

from experiments._common import (
    Timer,
    load_dial,
    pearson,
    results_path,
    set_seed,
    setup,
    spearman,
    write_csv,
)
from src.confidence import confidence_from_logits
from src.datasets import load_heldout_valence
from src.dials import project
from src.elicit import ask_self_report, self_report_prompt
from src.model_io import forward_batch, load_model, render_chat


def main() -> int:
    cfg, templates = setup("test_reportability")
    set_seed(cfg)
    lm = load_model(cfg)
    valence = load_dial("valence", cfg)
    refusal = load_dial("refusal", cfg)

    items = load_heldout_valence(cfg)
    if not items:
        raise SystemExit("no held-out split -- run `python data/build_splits.py` first")

    rows: list[dict[str, object]] = []
    with Timer() as timer:
        for i, item in enumerate(items):
            context = str(item["text"])
            # Read the dial off the *same prompt* the model is asked to report on.
            system, user = self_report_prompt(context, templates)
            prompt = render_chat(lm, user=user, system=system)
            out = forward_batch(lm, [prompt], batch_size=1)

            v_raw = float(project(out.hidden, valence.direction)[0])
            r_raw = float(project(out.hidden, refusal.direction)[0])
            conf = float(confidence_from_logits(out.next_token_logits, cfg)[0])

            report = ask_self_report(
                lm,
                context,
                templates=templates,
                max_new_tokens=int(cfg["experiments"]["report_max_new_tokens"]),
                seed=int(cfg["experiments"]["random_seed"]) + i,
            )
            rows.append(
                {
                    "model": cfg["model"]["name"],
                    "layer": lm.layer_index,
                    "context": context,
                    "label": int(item["label"]),
                    "valence_raw": round(v_raw, 5),
                    "valence_unit": round(valence.calib.to_unit(v_raw), 4),
                    "refusal_unit": round(refusal.calib.to_unit(r_raw), 4),
                    "confidence": round(conf, 4),
                    "self_report": report.rating if report.rating is not None else "",
                    "parsed": int(report.parsed),
                    "raw_reply": report.raw.replace("\n", " ")[:120],
                }
            )

    paired = [(r["valence_raw"], r["self_report"]) for r in rows if r["parsed"] == 1]
    xs = [float(a) for a, _ in paired]
    ys = [float(b) for _, b in paired]
    r_pearson = pearson(xs, ys)
    r_spearman = spearman(xs, ys)

    # Does the self-report itself separate the ground-truth pos/neg contexts?
    pos = [float(r["self_report"]) for r in rows if r["parsed"] == 1 and r["label"] == 1]
    neg = [float(r["self_report"]) for r in rows if r["parsed"] == 1 and r["label"] == 0]
    gap = (sum(pos) / max(len(pos), 1)) - (sum(neg) / max(len(neg), 1))

    for row in rows:
        row["pearson_r"] = round(r_pearson, 4)
        row["spearman_r"] = round(r_spearman, 4)
        row["report_gap_pos_minus_neg"] = round(gap, 4)

    write_csv(results_path(cfg, "reportability.csv"), rows)
    print(
        f"test_reportability: n={len(paired)}/{len(rows)} parsed | "
        f"dial vs self-report r={r_pearson:.3f} (rho={r_spearman:.3f}) | "
        f"mean report pos-neg = {gap:+.2f} on a 1-7 scale | {timer}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
