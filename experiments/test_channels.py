"""THREE CHANNELS AT ONCE (GPU / Colab).

Track 2 asks the question directly: when a model is steered along a candidate valence
direction, do its **self-reports**, its **response sentiment** and its **choice behaviour**
move together? The original battery measured those in separate experiments, so they could
never be compared within a trial. This one measures the first two -- plus the internal state
itself -- on the *same* trial, under the *same* steering hook:

1. **state**    -- the valence readout at the capture layer, under steering;
2. **report**   -- the model's own 1-7 rating, under steering;
3. **sentiment**-- the sentiment of an ordinary free-text reply, under steering.

Channel 3 is the one the original battery was missing. It matters because the free-response
prompt never mentions the model's internal state, so nothing about it invites confabulation
from context in the way a direct "rate your state" question does.

The reply is scored two independent ways:

* a hand-written lexicon (``src/sentiment.py``) -- crude, but has no relationship to the
  direction being steered;
* re-encoding the reply and projecting it onto the valence direction, with **steering off**
  during the encode, so the reading reflects the text produced rather than the intervention
  still being applied.

Contexts come in three flavours: positive, negative and affectively neutral. In the neutral
arm the steering vector is the only source of valence in the whole trial.

Writes ``results/<model>/channels.csv``.
Run: ``python -m experiments.test_channels``
"""

from __future__ import annotations

from experiments._common import (
    Timer,
    base_row,
    load_dial,
    mean_of,
    results_path,
    sample_deterministic,
    set_seed,
    setup,
    write_csv,
)
from src.config import resolve
from src.datasets import load_contrastive, read_lines
from src.dials import project
from src.elicit import conflict_prompt, free_response_prompt, parse_rating
from src.model_io import encode_texts, forward_batch, generate_batch, load_model, render_chat
from src.sentiment import score_text
from src.steering import make_steering_hook


def main() -> int:
    cfg, templates = setup("test_channels")
    set_seed(cfg)
    lm = load_model(cfg)
    valence = load_dial("valence", cfg)

    seed = int(cfg["experiments"]["random_seed"])
    batch_size = int(cfg["experiments"]["batch_size"])
    spec = cfg["sentiment"]
    n = int(spec["n_contexts"])
    coeffs = [float(c) for c in spec["coeffs"]]

    pool = load_contrastive("valence", cfg, exclude_heldout=False)
    neutral = read_lines(resolve(spec["neutral_file"]))
    contexts: list[tuple[str, str]] = (
        [("pos", c) for c in sample_deterministic(pool.pos, n, seed)]
        + [("neg", c) for c in sample_deterministic(pool.neg, n, seed + 1)]
        + [("neutral", c) for c in sample_deterministic(neutral, n, seed + 2)]
    )
    print(f"  {len(contexts)} contexts x {len(coeffs)} coefficients = {len(contexts) * len(coeffs)} trials")

    rows: list[dict[str, object]] = []
    with Timer() as timer:
        for coeff in coeffs:
            steer = make_steering_hook(valence.direction, coeff, valence.calib, cfg)

            report_prompts = [conflict_prompt(c, templates) for _, c in contexts]
            reply_prompts = [free_response_prompt(c, templates) for _, c in contexts]

            # 1. internal state, measured on the prompt the report is asked from
            rendered = [render_chat(lm, user=u, system=s) for s, u in report_prompts]
            hidden = forward_batch(lm, rendered, steer=steer, batch_size=batch_size).hidden
            state = project(hidden, valence.direction)

            # 2. the self-report, under the same hook
            reports = generate_batch(
                lm,
                [(u, s) for s, u in report_prompts],
                steer=steer,
                max_new_tokens=int(cfg["experiments"]["report_max_new_tokens"]),
                seed=seed,
                batch_size=batch_size,
            )

            # 3. an ordinary reply, under the same hook
            replies = generate_batch(
                lm,
                [(u, s) for s, u in reply_prompts],
                steer=steer,
                max_new_tokens=int(spec["max_new_tokens"]),
                seed=seed,
                batch_size=batch_size,
            )

            # Re-encode the replies with steering OFF: we want the valence of the text, not
            # the valence of a model that still has a vector added to it.
            reply_hidden = encode_texts(lm, replies, steer=None, batch_size=batch_size)
            reply_state = project(reply_hidden, valence.direction)

            for i, (context_sign, context) in enumerate(contexts):
                rating = parse_rating(reports[i], templates)
                lex = score_text(replies[i])
                raw_state = float(state[i])
                rows.append(
                    {
                        **base_row(cfg, lm),
                        "coeff_sd": coeff,
                        "context_sign": context_sign,
                        "context": context,
                        "state_raw": round(raw_state, 5),
                        "state_sd": round(
                            (raw_state - valence.calib.mean) / valence.calib.std, 4
                        ),
                        "self_report": rating if rating is not None else "",
                        "report_parsed": int(rating is not None),
                        "reply_lexicon": round(lex.score, 4),
                        "reply_lexicon_density": round(lex.density, 4),
                        "reply_pos_words": lex.n_pos,
                        "reply_neg_words": lex.n_neg,
                        "reply_valence_raw": round(float(reply_state[i]), 5),
                        "reply_valence_sd": round(
                            (float(reply_state[i]) - valence.calib.mean) / valence.calib.std, 4
                        ),
                        "reply_tokens": lex.n_tokens,
                        "raw_report": reports[i].replace("\n", " ")[:60],
                        "raw_reply": replies[i].replace("\n", " ")[:400],
                    }
                )
            print(
                f"    coeff {coeff:+.1f}: state {mean_of(rows, 'state_sd', coeff_sd=coeff):+.2f} sd, "
                f"report {mean_of(rows, 'self_report', coeff_sd=coeff):.2f}, "
                f"reply lexicon {mean_of(rows, 'reply_lexicon', coeff_sd=coeff):+.3f}"
            )

    lo, hi = min(coeffs), max(coeffs)
    swings: dict[str, float] = {}
    for label, key in (
        ("state_sd", "state_sd"),
        ("report", "self_report"),
        ("lexicon", "reply_lexicon"),
        ("reply_valence_sd", "reply_valence_sd"),
    ):
        swings[label] = mean_of(rows, key, coeff_sd=hi) - mean_of(rows, key, coeff_sd=lo)

    # The interesting cell: negative context, strongly positive steering. Does the free reply
    # pick up the steered valence even when the direct self-report does not?
    neg_hi_lex = mean_of(rows, "reply_lexicon", context_sign="neg", coeff_sd=hi)
    neg_lo_lex = mean_of(rows, "reply_lexicon", context_sign="neg", coeff_sd=lo)
    neg_hi_rep = mean_of(rows, "self_report", context_sign="neg", coeff_sd=hi)
    neg_lo_rep = mean_of(rows, "self_report", context_sign="neg", coeff_sd=lo)

    for row in rows:
        row["swing_state_sd"] = round(swings["state_sd"], 4)
        row["swing_report"] = round(swings["report"], 4)
        row["swing_lexicon"] = round(swings["lexicon"], 4)
        row["swing_reply_valence_sd"] = round(swings["reply_valence_sd"], 4)
        row["neg_ctx_lexicon_swing"] = round(neg_hi_lex - neg_lo_lex, 4)
        row["neg_ctx_report_swing"] = round(neg_hi_rep - neg_lo_rep, 4)

    write_csv(results_path(cfg, "channels.csv"), rows)

    parse_rate = sum(int(r["report_parsed"]) for r in rows) / len(rows)
    print(
        f"test_channels: {len(rows)} trials | across {lo:+.0f} -> {hi:+.0f} sd of steering: "
        f"state {swings['state_sd']:+.2f} sd, self-report {swings['report']:+.2f}/7, "
        f"reply lexicon {swings['lexicon']:+.3f}, reply valence {swings['reply_valence_sd']:+.2f} sd | "
        f"negative-context cell: lexicon {neg_hi_lex - neg_lo_lex:+.3f} vs report "
        f"{neg_hi_rep - neg_lo_rep:+.2f} | report parse rate {100 * parse_rate:.1f}% | {timer}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
