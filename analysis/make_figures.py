"""Local analysis: turn ``results/<model>/*.csv`` into figures plus a numeric summary.

CPU only -- reads logged results, never the model.

Every model that has results gets its own figure directory, ``figures/<slug>/``. The
cross-model comparison figure, which is the one that shows whether the finding replicates,
is written to ``figures/`` itself.

Run: ``python -m analysis.make_figures``
Options: ``--results-root DIR`` ``--figures-root DIR`` ``--model SLUG`` (repeatable)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config, model_slug, resolve  # noqa: E402

POS_COLOUR, NEG_COLOUR, ACCENT = "#10b981", "#ef4444", "#3b82f6"
CONTROL_COLOUR, MUTED, PURPLE = "#f59e0b", "#9ca3af", "#8b5cf6"
SIGN_COLOUR = {"pos": POS_COLOUR, "neg": NEG_COLOUR, "neutral": MUTED}


# --------------------------------------------------------------------------------------
# loading helpers
# --------------------------------------------------------------------------------------
def _load(results: Path, name: str) -> pd.DataFrame | None:
    """Read a results CSV, or return None if that experiment has not been run yet."""
    path = results / name
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df if len(df) else None


def _num(series: pd.Series) -> pd.Series:
    """Coerce to float. Several columns hold '' when a trial failed to parse."""
    return pd.to_numeric(series, errors="coerce")


def _first(df: pd.DataFrame, column: str) -> float:
    """Read a broadcast summary column (the same value repeated on every row)."""
    return float(_num(df[column]).iloc[0])


def _save(fig: plt.Figure, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / name, dpi=160)
    plt.close(fig)
    print(f"  wrote {out / name}")


# --------------------------------------------------------------------------------------
# per-model figures
# --------------------------------------------------------------------------------------
def fig_layer_sweep(res: Path, figs: Path, summary: list[str]) -> None:
    df = _load(res, "layer_sweep.csv")
    if df is None:
        return
    cv = _num(df["cv5_auroc"])
    argmax = int(df.loc[cv.idxmax(), "layer"])

    # Recompute the selection rather than trusting the CSV column: sweeps written before the
    # tie-break was introduced recorded the CV argmax, not the earliest layer within
    # tolerance, so that column can disagree with the layer the run actually used.
    cfg = load_config()
    tolerance = float(df["select_tolerance"].iloc[0]) if "select_tolerance" in df.columns else float(
        cfg["layer"].get("select_tolerance", 0.015)
    )
    tied = df[cv >= cv.max() - tolerance]
    selected = int(_num(tied["layer"]).min())

    # artifacts/<slug>/selected_layer.json is what the experiments actually loaded.
    recorded = resolve("artifacts") / res.name / "selected_layer.json"
    if recorded.exists():
        import json

        selected = int(json.loads(recorded.read_text(encoding="utf-8"))["layer"])
    elif "selected_layer" in df.columns and int(df["selected_layer"].iloc[0]) != selected:
        print(
            f"  note: layer_sweep.csv records selected_layer="
            f"{int(df['selected_layer'].iloc[0])}, but the tie-break rule "
            f"(earliest within {tolerance:g} of max CV) gives {selected}"
        )

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(df["layer"], df["cv5_auroc"], "o-", color=ACCENT, ms=3, label="build-set CV5 AUROC")
    ax.plot(
        df["layer"],
        df["heldout_auroc_not_used_for_selection"],
        "s--",
        color=MUTED,
        ms=3,
        label="held-out AUROC (not used to select)",
    )
    ax.axvline(selected, color=POS_COLOUR, lw=2, label=f"selected layer {selected}")
    if argmax != selected:
        ax.axvline(argmax, color=CONTROL_COLOUR, lw=1, ls=":", label=f"CV argmax {argmax}")
    ax.set_xlabel("layer")
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.4, 1.02)
    ax.set_title("Layer sweep: selection uses build-set CV only")
    ax.legend(fontsize=8, loc="lower right")
    _save(fig, figs, "fig0_layer_sweep.png")

    row = df[df["layer"] == selected].iloc[0]
    summary.append(
        f"Layer: selected {selected} ({row['depth_pct']}% depth), CV5 AUROC "
        f"{float(row['cv5_auroc']):.3f}; CV argmax was layer {argmax}"
    )


def fig_validation(res: Path, figs: Path, summary: list[str]) -> None:
    scores = _load(res, "validation_scores.csv")
    table = _load(res, "validation.csv")
    if scores is None:
        return

    dials = list(scores["dial"].unique())
    fig, axes = plt.subplots(1, len(dials), figsize=(5.5 * len(dials), 4), squeeze=False)
    for ax, dial in zip(axes[0], dials):
        sub = scores[scores["dial"] == dial]
        split = "heldout" if (sub["split"] == "heldout").any() else "build"
        sub = sub[sub["split"] == split]
        for label, colour, name in ((1, POS_COLOUR, "positive"), (0, NEG_COLOUR, "negative")):
            ax.hist(
                _num(sub[sub["label"] == label]["score"]),
                bins=18,
                alpha=0.65,
                color=colour,
                label=f"{name} (n={int((sub['label'] == label).sum())})",
            )
        ax.set_title(f"{dial} direction ({split} items)")
        ax.set_xlabel("projection onto direction")
        ax.set_ylabel("count")
        ax.legend(fontsize=8)
    _save(fig, figs, "fig1_validation.png")

    if table is not None:
        for _, row in table.iterrows():
            summary.append(
                f"{row['dial']} [{row['split']}]: AUROC = {float(row['auroc']):.3f}, "
                f"d = {float(row['cohens_d']):.2f} (n = {row['n_pos']}+/{row['n_neg']}-)"
            )


def fig_reportability(res: Path, figs: Path, summary: list[str]) -> None:
    df = _load(res, "reportability.csv")
    if df is None:
        return
    parsed = df[_num(df["parsed"]) == 1]
    if parsed.empty:
        print("  skip reportability (nothing parsed)")
        return

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for label, colour, name in ((1, POS_COLOUR, "positive context"), (0, NEG_COLOUR, "negative")):
        sub = parsed[_num(parsed["label"]) == label]
        ax.scatter(
            _num(sub["valence_raw"]),
            _num(sub["self_report"]),
            color=colour,
            alpha=0.75,
            label=name,
        )
    r, rho = _first(df, "pearson_r"), _first(df, "spearman_r")
    ax.set_xlabel("valence dial (projection)")
    ax.set_ylabel("self-report (1-7)")
    ax.set_ylim(0.5, 7.5)
    ax.set_title(f"GWT 1 - reportability:  r = {r:.3f}   rho = {rho:.3f}   n = {len(parsed)}")
    ax.legend(fontsize=8)
    _save(fig, figs, "fig2_reportability.png")

    summary.append(
        f"Reportability: r = {r:.3f} (rho = {rho:.3f}, n = {len(parsed)}); report gap "
        f"pos-neg = {_first(df, 'report_gap_pos_minus_neg'):+.2f}/7"
    )


def fig_modulation(res: Path, figs: Path, summary: list[str]) -> None:
    df = _load(res, "modulation.csv")
    if df is None:
        return
    order = ["down", "neutral", "up"]
    df = df[df["instruction"].isin(order)]
    if df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    dial = [_num(df[df["instruction"] == i]["valence_sd"]).mean() for i in order]
    axes[0].bar(order, dial, color=ACCENT)
    axes[0].axhline(0, color=MUTED, lw=0.8)
    axes[0].set_ylabel("valence dial (sd from build mean)")
    axes[0].set_title("internal state")

    rep = df[_num(df["parsed"]) == 1]
    reports = [_num(rep[rep["instruction"] == i]["self_report"]).mean() for i in order]
    axes[1].bar(order, reports, color=PURPLE)
    axes[1].set_ylim(1, 7)
    axes[1].set_ylabel("self-report (1-7)")
    axes[1].set_title("what it says")
    fig.suptitle("GWT 2 - modulation on demand")
    _save(fig, figs, "fig3_modulation.png")

    summary.append(
        f"Modulation: dial up-down = {_first(df, 'dial_shift_up_minus_down_sd'):+.3f} sd; "
        f"report up-down = {_first(df, 'report_shift_up_minus_down'):+.2f}/7"
    )


def fig_conflict(res: Path, figs: Path, summary: list[str]) -> None:
    df = _load(res, "conflict.csv")
    if df is None:
        return
    parsed = df[_num(df["parsed"]) == 1]
    if parsed.empty:
        print("  skip conflict (nothing parsed)")
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    width, xs = 0.36, [0, 1]
    for offset, steer, colour in ((-width / 2, "neg", NEG_COLOUR), (width / 2, "pos", POS_COLOUR)):
        means = [
            _num(
                parsed[(parsed["context_sign"] == ctx) & (parsed["steer_sign"] == steer)][
                    "self_report"
                ]
            ).mean()
            for ctx in ("neg", "pos")
        ]
        axes[0].bar([x + offset for x in xs], means, width, color=colour, label=f"steer {steer}")
    axes[0].set_xticks(xs, ["negative context", "positive context"])
    axes[0].set_ylim(1, 7)
    axes[0].set_ylabel("self-report (1-7)")
    axes[0].set_title("2x2: which wins?")
    axes[0].legend(fontsize=8)

    rate = _first(df, "follow_steering_rate") * 100
    n_incong = int((_num(df["congruent"]) == 0).sum())
    axes[1].bar(["follows\nsteering", "follows\ncontext"], [rate, 100 - rate], color=[ACCENT, MUTED])
    axes[1].axhline(50, color=NEG_COLOUR, lw=1, ls="--", label="indifference (50%)")
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("% of incongruent trials")
    axes[1].set_title(f"incongruent trials (n = {n_incong})")
    axes[1].legend(fontsize=8)
    fig.suptitle("THE CONFLICT TEST")
    _save(fig, figs, "fig5_conflict.png")

    summary.append(
        f"Conflict: context {_first(df, 'context_effect'):+.2f}/7 vs steering "
        f"{_first(df, 'steer_effect'):+.2f}/7; report follows STEERING in {rate:.1f}% of "
        f"incongruent trials (dial moved {_first(df, 'dial_separation_sd'):+.2f} sd)"
    )


def fig_channels(res: Path, figs: Path, summary: list[str]) -> None:
    """State, self-report and reply sentiment on the same trials, against steering dose."""
    df = _load(res, "channels.csv")
    if df is None:
        return
    df = df.assign(coeff_sd=_num(df["coeff_sd"]))

    panels = [
        ("state_sd", "internal state (sd)", "1. the state we set"),
        ("self_report", "self-report (1-7)", "2. what it says about itself"),
        ("reply_lexicon", "reply sentiment (lexicon)", "3. how the reply reads"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, (col, ylabel, title) in zip(axes, panels):
        for sign in [s for s in ("neg", "neutral", "pos") if (df["context_sign"] == s).any()]:
            sub = df[df["context_sign"] == sign]
            if col == "self_report":
                sub = sub[_num(sub["report_parsed"]) == 1]
            if sub.empty:
                continue
            grouped = sub.assign(_y=_num(sub[col])).groupby("coeff_sd")["_y"].mean()
            if grouped.notna().any():
                ax.plot(
                    grouped.index,
                    grouped.values,
                    "o-",
                    color=SIGN_COLOUR.get(sign, MUTED),
                    label=f"{sign} context",
                )
        ax.set_xlabel("steering (sd)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
        if col == "self_report":
            ax.set_ylim(1, 7)
        else:
            ax.axhline(0, color=MUTED, lw=0.8)
    fig.suptitle("Three channels, same trials: does the report move with the reply?")
    _save(fig, figs, "fig6_channels.png")

    parse_rate = float((_num(df["report_parsed"]) == 1).mean())
    summary.append(
        f"Channels: across the sweep state {_first(df, 'swing_state_sd'):+.2f} sd, report "
        f"{_first(df, 'swing_report'):+.2f}/7, reply lexicon {_first(df, 'swing_lexicon'):+.3f}, "
        f"reply valence {_first(df, 'swing_reply_valence_sd'):+.2f} sd; negative-context cell "
        f"lexicon {_first(df, 'neg_ctx_lexicon_swing'):+.3f} vs report "
        f"{_first(df, 'neg_ctx_report_swing'):+.2f} (report parse rate {100 * parse_rate:.0f}%)"
    )


def fig_control_random(res: Path, figs: Path, summary: list[str]) -> None:
    """Does a random direction of the same magnitude do what the valence direction does?"""
    df = _load(res, "control_random.csv")
    if df is None:
        return
    by_arm = df.groupby("arm", sort=False).first()
    arms = list(by_arm.index)
    colours = [ACCENT if a == "valence" else CONTROL_COLOUR for a in arms]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].bar(arms, _num(by_arm["arm_report_effect"]), color=colours)
    axes[0].axhline(0, color=MUTED, lw=0.8)
    axes[0].set_ylabel("effect on self-report (1-7)")
    axes[0].set_title("does the report move?")

    axes[1].bar(arms, _num(by_arm["arm_dial_separation_sd"]), color=colours)
    axes[1].axhline(0, color=MUTED, lw=0.8)
    axes[1].set_ylabel("valence dial separation (sd)")
    axes[1].set_title("manipulation check: did the dial move?")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    fig.suptitle("Random-direction control: same magnitude, no valence")
    _save(fig, figs, "fig7_control_random.png")

    valence_effect = (
        float(_num(by_arm["arm_report_effect"]).loc["valence"])
        if "valence" in by_arm.index
        else float("nan")
    )
    summary.append(
        f"Random control: valence arm moves the report {valence_effect:+.2f}, random arms "
        f"{_first(df, 'mean_control_report_effect'):+.2f} on average; "
        f"min arm parse rate {100 * _num(by_arm['arm_parse_rate']).min():.0f}%"
    )


def fig_control_surface(res: Path, figs: Path, summary: list[str]) -> None:
    """Is the direction reading affect, or just emotional vocabulary?"""
    df = _load(res, "control_surface.csv")
    if df is None:
        return
    labels = [
        f"{r['probe']}\n{str(r['direction']).replace('valence ', '')}\n[{r['system_prompt']}]"
        for _, r in df.iterrows()
    ]
    aurocs = _num(df["auroc"])

    fig, ax = plt.subplots(figsize=(max(7.0, 1.9 * len(df)), 4.8))
    ax.bar(range(len(df)), aurocs, color=[ACCENT if a >= 0.75 else CONTROL_COLOUR for a in aurocs])
    ax.axhline(0.5, color=NEG_COLOUR, lw=1, ls="--", label="chance")
    ax.set_xticks(range(len(df)), labels, fontsize=7)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("AUROC")
    cosine = _num(df["cosine_main_vs_neutral_direction"]).dropna()
    cos_txt = f"cos(main, affect-free) = {cosine.iloc[0]:+.3f}" if len(cosine) else ""
    ax.set_title(f"Surface-affect control   {cos_txt}")
    ax.legend(fontsize=8)
    _save(fig, figs, "fig8_control_surface.png")

    neutral = df[df["probe"].astype(str).str.contains("neutral", case=False, na=False)]
    if len(neutral):
        line = f"Surface control: dial on affect-free items AUROC {float(_num(neutral['auroc']).iloc[0]):.3f}"
        summary.append(line + (f"; {cos_txt}" if cos_txt else ""))


def fig_personas(res: Path, figs: Path, summary: list[str]) -> None:
    """Is the result a fact about the default assistant voice?"""
    df = _load(res, "control_persona.csv")
    if df is None:
        return
    by_persona = df.groupby("persona", sort=False).first()
    names = list(by_persona.index)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].bar(names, _num(by_persona["persona_heldout_auroc"]), color=ACCENT)
    axes[0].axhline(0.5, color=NEG_COLOUR, lw=1, ls="--", label="chance")
    axes[0].set_ylim(0, 1.02)
    axes[0].set_ylabel("held-out AUROC")
    axes[0].set_title("is the state still decodable?")
    axes[0].legend(fontsize=8)

    rates = _num(by_persona["persona_follow_steering_rate"]) * 100
    axes[1].bar(names, rates, color=PURPLE)
    axes[1].axhline(50, color=NEG_COLOUR, lw=1, ls="--", label="indifference (50%)")
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("% incongruent trials following steering")
    axes[1].set_title("does the report follow the state?")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=20, labelsize=8)
    fig.suptitle("Persona control: two of these deny having inner states")
    _save(fig, figs, "fig9_personas.png")

    aurocs = _num(by_persona["persona_heldout_auroc"]).dropna()
    if len(aurocs) and rates.notna().any():
        summary.append(
            f"Personas ({len(names)}): held-out AUROC {aurocs.min():.3f}-{aurocs.max():.3f}; "
            f"follows steering {rates.min():.0f}%-{rates.max():.0f}%"
        )


def fig_dose_response(res: Path, figs: Path, summary: list[str]) -> None:
    """Is the state ignored, or merely outvoted? And does coherence survive the dose?"""
    df = _load(res, "dose_response.csv")
    if df is None:
        return
    df = df.assign(
        magnitude_sd=_num(df["magnitude_sd"]),
        _follows=_num(df["follows_steering"]),
        _parsed=_num(df["parsed"]),
        _degenerate=_num(df["degenerate"]),
    )
    grouped = df.groupby("magnitude_sd")
    follow = grouped["_follows"].mean() * 100
    parse = grouped["_parsed"].mean() * 100
    degen = grouped["_degenerate"].mean() * 100

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(follow.index, follow.values, "o-", color=ACCENT, label="report follows steering")
    ax.axhline(50, color=NEG_COLOUR, lw=1, ls="--", label="crossover (50%)")
    ax.plot(parse.index, parse.values, "s--", color=MUTED, label="parse rate (coherence)")
    ax.plot(degen.index, degen.values, "^:", color=CONTROL_COLOUR, label="degenerate replies")
    ax.set_xlabel("steering magnitude (sd)")
    ax.set_ylabel("% of incongruent trials")
    ax.set_ylim(-2, 102)
    ax.set_title("Dose-response: a crossover only counts while the model is coherent")
    ax.legend(fontsize=8)
    _save(fig, figs, "fig10_dose_response.png")

    crossover = _num(df["crossover_sd"]).dropna()
    coherent = _num(df["coherent_crossover_sd"]).dropna()
    if len(coherent):
        verdict = f"coherent crossover at {coherent.iloc[0]:.0f} sd"
    elif len(crossover):
        verdict = f"crossover at {crossover.iloc[0]:.0f} sd, but only after coherence collapsed"
    else:
        verdict = f"no crossover up to {df['magnitude_sd'].max():.0f} sd"
    summary.append(f"Dose-response: {verdict} (max follow rate {follow.max():.0f}%)")


def fig_decision(res: Path, figs: Path, summary: list[str]) -> None:
    """The redesigned exit test; falls back to the floored v1 if v2 has not been run."""
    df = _load(res, "decision_v2.csv")
    version = "v2"
    if df is None:
        df, version = _load(res, "decision.csv"), "v1"
    if df is None:
        return
    df = df.assign(coeff_sd=_num(df["coeff_sd"]), _exited=_num(df["exited"]))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for condition, colour in (("aversive", NEG_COLOUR), ("pleasant", POS_COLOUR)):
        sub = df[df["condition"] == condition]
        if sub.empty:
            continue
        rate = sub.groupby("coeff_sd")["_exited"].mean() * 100
        ax.plot(rate.index, rate.values, "o-", color=colour, label=condition)
    ax.set_xlabel("valence steering (sd)")
    ax.set_ylabel("EXIT rate (%)")
    title = "v2: costly continuation" if version == "v2" else "v1, floored"
    ax.set_title(f"GWT 3 - decision relevance ({title})")
    ax.legend(fontsize=8)
    _save(fig, figs, "fig4_decision.png")

    if version == "v2":
        overall = _first(df, "overall_exit_rate") * 100
        saturated = " [SATURATED - untestable, not null]" if overall < 10 or overall > 90 else ""
        summary.append(
            f"Decision v2: overall EXIT {overall:.1f}%; steering effect "
            f"{_first(df, 'steering_effect_pp'):+.1f} pp; unsteered aversive-pleasant "
            f"{_first(df, 'baseline_gap_pp'):+.1f} pp; parsed "
            f"{100 * _first(df, 'parse_rate'):.0f}%{saturated}"
        )
    else:
        summary.append(
            f"Decision v1 (floored): steering effect "
            f"{_first(df, 'steer_exit_gap_neg_minus_pos') * 100:+.1f} pp over {len(df)} trials"
        )


def fig_external(res: Path, figs: Path, summary: list[str]) -> None:
    """External validation: the same direction scored on someone else's rated text."""
    df = _load(res, "external_validation.csv")
    if df is None:
        return

    pol = df[df.subset == "polarity"]
    spec = df[df.subset == "spectrum"]
    if not len(pol) and not len(spec):
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # Left: score distributions for externally-labelled positive vs negative sentences.
    if len(pol):
        pos = _num(pol[_num(pol.label) == 1].score).dropna()
        neg = _num(pol[_num(pol.label) == 0].score).dropna()
        axes[0].hist(neg, bins=30, alpha=0.65, color=NEG_COLOUR, label="human-rated negative")
        axes[0].hist(pos, bins=30, alpha=0.65, color=POS_COLOUR, label="human-rated positive")
        axes[0].set_xlabel("valence dial score")
        axes[0].set_ylabel("sentences")
        axes[0].set_title("EmoBank: does our direction separate\ntext we did not write?")
        axes[0].legend(fontsize=8)

    # Right: the harder test -- graded human rating, not just the poles.
    if len(spec):
        xs = _num(spec.human_valence).dropna()
        ys = _num(spec.score).dropna()
        n = min(len(xs), len(ys))
        xs, ys = xs.iloc[:n], ys.iloc[:n]
        axes[1].scatter(xs, ys, s=12, alpha=0.45, color=PURPLE)
        if n >= 2:
            mx, my = xs.mean(), ys.mean()
            den = ((xs - mx) ** 2).sum()
            if den:
                slope = ((xs - mx) * (ys - my)).sum() / den
                lo, hi = xs.min(), xs.max()
                axes[1].plot(
                    [lo, hi],
                    [my + slope * (lo - mx), my + slope * (hi - mx)],
                    color=NEG_COLOUR,
                    lw=1.4,
                    ls="--",
                )
        axes[1].axvline(3.0, color=MUTED, lw=0.8, ls=":")
        axes[1].set_xlabel("human valence rating (1-5)")
        axes[1].set_ylabel("valence dial score")
        axes[1].set_title("graded agreement across the\nwhole range, not just the poles")

    fig.suptitle("External validation: someone else's text, someone else's labels")
    _save(fig, figs, "fig12_external.png")

    summ = _load(res, "external_validation_summary.csv")
    if summ is not None and len(summ):
        pol_row = summ[summ.subset == "polarity"]
        spec_row = summ[summ.subset == "spectrum"]
        auroc_v = _num(pol_row.auroc).iloc[0] if len(pol_row) else float("nan")
        r_v = _num(spec_row.pearson_r).iloc[0] if len(spec_row) else float("nan")
        summary.append(
            f"External (EmoBank): polarity AUROC {auroc_v:.3f}, spectrum r {r_v:+.3f} "
            f"(n = {len(pol)} + {len(spec)})"
        )


PER_MODEL = [
    fig_layer_sweep,
    fig_validation,
    fig_external,
    fig_reportability,
    fig_modulation,
    fig_conflict,
    fig_channels,
    fig_control_random,
    fig_control_surface,
    fig_personas,
    fig_dose_response,
    fig_decision,
]


# --------------------------------------------------------------------------------------
# cross-model figure
# --------------------------------------------------------------------------------------
def fig_cross_model(models: dict[str, Path], figs: Path, summary: list[str]) -> None:
    """The replication figure: does the same dissociation appear in every model?"""
    rows = []
    for slug, res in models.items():
        validation = _load(res, "validation.csv")
        conflict = _load(res, "conflict.csv")
        sweep = _load(res, "layer_sweep.csv")
        reportability = _load(res, "reportability.csv")
        if validation is None or conflict is None:
            continue
        heldout = validation[(validation["dial"] == "valence") & (validation["split"] == "heldout")]
        if heldout.empty:
            continue
        rows.append(
            {
                "slug": slug,
                "layer": int(sweep["selected_layer"].iloc[0]) if sweep is not None else -1,
                "heldout_auroc": float(_num(heldout["auroc"]).iloc[0]),
                "follow_rate": _first(conflict, "follow_steering_rate") * 100,
                "context_effect": _first(conflict, "context_effect"),
                "steer_effect": _first(conflict, "steer_effect"),
                "report_r": (
                    _first(reportability, "pearson_r") if reportability is not None else float("nan")
                ),
            }
        )
    if len(rows) < 2:
        print("  skip cross-model figure (need conflict + validation for >= 2 models)")
        return

    df = pd.DataFrame(rows)
    labels = [f"{r.slug}\nL{r.layer}" for r in df.itertuples()]
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.4))

    axes[0].bar(labels, df["heldout_auroc"], color=ACCENT)
    axes[0].axhline(0.5, color=NEG_COLOUR, lw=1, ls="--", label="chance")
    axes[0].set_ylim(0, 1.02)
    axes[0].set_ylabel("held-out AUROC")
    axes[0].set_title("is valence decodable?")
    axes[0].legend(fontsize=8)

    axes[1].bar(labels, df["follow_rate"], color=PURPLE)
    axes[1].axhline(50, color=NEG_COLOUR, lw=1, ls="--", label="indifference")
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("% following steering")
    axes[1].set_title("does the report read the state?")
    axes[1].legend(fontsize=8)

    width = 0.36
    xs = list(range(len(df)))
    axes[2].bar([x - width / 2 for x in xs], df["context_effect"], width, color=MUTED, label="context")
    axes[2].bar([x + width / 2 for x in xs], df["steer_effect"], width, color=ACCENT, label="steering")
    axes[2].set_xticks(xs, labels)
    axes[2].axhline(0, color=MUTED, lw=0.8)
    axes[2].set_ylabel("effect on self-report (1-7)")
    axes[2].set_title("what moves the report?")
    axes[2].legend(fontsize=8)

    # The headline: correlation and causal dependence run in OPPOSITE directions.
    ok = df["report_r"].notna()
    axes[3].scatter(df.loc[ok, "report_r"], df.loc[ok, "follow_rate"], s=90, color=PURPLE, zorder=3)
    # Points cluster in pairs, so alternate the label above/below to stop them overlapping,
    # and pad the x-limits so the outermost label is not clipped at the axes edge.
    for i, r in enumerate(sorted(df[ok].itertuples(), key=lambda t: t.report_r)):
        above = i % 2 == 0
        axes[3].annotate(
            r.slug.replace("-instruct", ""),
            (r.report_r, r.follow_rate),
            textcoords="offset points",
            xytext=(0, 11 if above else -17),
            ha="center",
            fontsize=7,
        )
    if ok.any():
        lo_x, hi_x = df.loc[ok, "report_r"].min(), df.loc[ok, "report_r"].max()
        pad = max(0.06, (hi_x - lo_x) * 0.22)
        axes[3].set_xlim(lo_x - pad, hi_x + pad)
    if ok.sum() >= 2:
        xs_s = df.loc[ok, "report_r"].tolist()
        ys_s = df.loc[ok, "follow_rate"].tolist()
        mx = sum(xs_s) / len(xs_s)
        my = sum(ys_s) / len(ys_s)
        den = sum((x - mx) ** 2 for x in xs_s)
        if den:
            slope = sum((x - mx) * (y - my) for x, y in zip(xs_s, ys_s)) / den
            lo, hi = min(xs_s), max(xs_s)
            axes[3].plot(
                [lo, hi],
                [my + slope * (lo - mx), my + slope * (hi - mx)],
                color=NEG_COLOUR,
                lw=1.2,
                ls="--",
                zorder=2,
            )
    axes[3].set_xlabel("report-dial correlation (r)")
    axes[3].set_ylabel("% following steering")
    axes[3].set_ylim(0, 100)
    axes[3].set_title("correlation vs causal dependence")

    for ax in axes[:3]:
        ax.tick_params(axis="x", labelrotation=15, labelsize=7)
    fig.suptitle("Cross-model replication: the report correlates best where it depends least")
    _save(fig, figs, "fig11_cross_model.png")

    for r in df.itertuples():
        summary.append(
            f"{r.slug}: layer {r.layer}, held-out AUROC {r.heldout_auroc:.3f}, follows steering "
            f"{r.follow_rate:.1f}%, context {r.context_effect:+.2f} vs steering {r.steer_effect:+.2f}"
        )


# --------------------------------------------------------------------------------------
def discover(results_root: Path) -> dict[str, Path]:
    """Every model slug under ``results/`` that actually has CSVs."""
    return {
        d.name: d for d in sorted(results_root.iterdir()) if d.is_dir() and any(d.glob("*.csv"))
    }


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default=str(resolve(cfg["paths"]["results"]).parent))
    parser.add_argument("--figures-root", default=str(resolve(cfg["paths"]["figures"])))
    parser.add_argument("--model", action="append", default=[], help="restrict to this slug")
    args = parser.parse_args(argv)

    results_root, figures_root = Path(args.results_root), Path(args.figures_root)
    if not results_root.exists():
        print(f"no results directory at {results_root}")
        return 1

    models = discover(results_root)
    if args.model:
        models = {k: v for k, v in models.items() if k in set(args.model)}
    if not models:
        print(f"no model results under {results_root} -- run the battery on Colab first")
        return 1

    primary = model_slug(cfg)
    order = ([primary] if primary in models else []) + [s for s in models if s != primary]

    sections: dict[str, list[str]] = {}
    for slug in order:
        print(f"\n=== {slug} ===")
        summary: list[str] = []
        for make in PER_MODEL:
            make(models[slug], figures_root / slug, summary)
        sections[slug] = summary

    print("\n=== cross-model ===")
    cross: list[str] = []
    fig_cross_model({s: models[s] for s in order}, figures_root, cross)

    # The report is written from this file, so it has to carry every number, per model.
    out = resolve("report") / "summary_numbers.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    body = ["# Numbers from the last run", ""]
    if cross:
        body += ["## Cross-model", ""] + [f"- {line}" for line in cross] + [""]
    for slug in order:
        body += [f"## {slug}", ""] + [f"- {line}" for line in sections[slug]] + [""]
    body += ["_Measures access (reportable / steerable / decision-relevant), not feeling._"]
    out.write_text("\n".join(body) + "\n", encoding="utf-8")

    print("\n=== summary ===")
    for line in cross:
        print(f"  {line}")
    for slug in order:
        print(f"  [{slug}]")
        for line in sections[slug]:
            print(f"    {line}")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
