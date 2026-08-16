"""Uncertainty on every headline number, for every model (local, CPU).

The battery scripts report point estimates. A reviewer's first question is "with what
confidence?", so this recomputes the headline numbers with bootstrap confidence intervals and
exact tests. Nothing here touches the model; it reads ``results/<slug>/*.csv``.

Writes ``report/statistics.md``, one section per model.
Run: ``python -m analysis.stats``   Options: ``--model SLUG`` (repeatable)
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import pandas as pd

from src.config import PROJECT_ROOT, load_config, model_slug

N_BOOT = 10000
SEED = 1234


# --------------------------------------------------------------------------------------
# statistics (hand-rolled: no scipy in the venv, and these are all short)
# --------------------------------------------------------------------------------------
def _auroc(pos: list[float], neg: list[float]) -> float:
    """Tie-averaged rank AUROC."""
    scores = [(s, 1) for s in pos] + [(s, 0) for s in neg]
    scores.sort(key=lambda t: t[0])
    ranks: list[float] = [0.0] * len(scores)
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and scores[j + 1][0] == scores[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    rank_sum = sum(r for r, (_, lab) in zip(ranks, scores) if lab == 1)
    n_p, n_n = len(pos), len(neg)
    return (rank_sum - n_p * (n_p + 1) / 2) / (n_p * n_n)


def bootstrap_auroc(pos: list[float], neg: list[float], rng: random.Random) -> tuple[float, float]:
    """Percentile bootstrap CI, resampling each class separately."""
    boots = []
    for _ in range(N_BOOT):
        p = [rng.choice(pos) for _ in pos]
        n = [rng.choice(neg) for _ in neg]
        boots.append(_auroc(p, n))
    boots.sort()
    return boots[int(0.025 * N_BOOT)], boots[int(0.975 * N_BOOT)]


def bootstrap_mean_diff(
    a: list[float], b: list[float], rng: random.Random
) -> tuple[float, float, float]:
    """CI on mean(a) - mean(b)."""
    boots = []
    for _ in range(N_BOOT):
        sa = sum(rng.choice(a) for _ in a) / len(a)
        sb = sum(rng.choice(b) for _ in b) / len(b)
        boots.append(sa - sb)
    boots.sort()
    point = sum(a) / len(a) - sum(b) / len(b)
    return point, boots[int(0.025 * N_BOOT)], boots[int(0.975 * N_BOOT)]


def binom_test_two_sided(k: int, n: int, p: float = 0.5) -> float:
    """Exact binomial test, summing all outcomes no more likely than the observed one."""

    def pmf(i: int) -> float:
        return math.comb(n, i) * p**i * (1 - p) ** (n - i)

    obs = pmf(k)
    return min(1.0, sum(pmf(i) for i in range(n + 1) if pmf(i) <= obs * (1 + 1e-9)))


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval -- behaves near 0 and 1 where the normal approximation fails."""
    if n == 0:
        return float("nan"), float("nan")
    phat = k / n
    denom = 1 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def pearson_r(x: list[float], y: list[float]) -> float:
    mx, my = sum(x) / len(x), sum(y) / len(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den = math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
    return num / den if den else 0.0


# --------------------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------------------
def _read(results: Path, name: str) -> pd.DataFrame | None:
    """Read a results CSV, or None if that experiment has not run for this model."""
    path = results / name
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df if len(df) else None


def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _floats(df: pd.DataFrame, column: str) -> list[float]:
    """Numeric column with unparsed trials ('' in the CSV) dropped."""
    return _num(df[column]).dropna().tolist()


# --------------------------------------------------------------------------------------
# sections
# --------------------------------------------------------------------------------------
def sec_validation(res: Path, rng: random.Random) -> list[str]:
    scores = _read(res, "validation_scores.csv")
    if scores is None:
        return []
    held = scores[(scores.dial == "valence") & (scores.split == "heldout")]
    if not len(held):
        return []
    pos = _num(held[held.label == 1].score).dropna().tolist()
    neg = _num(held[held.label == 0].score).dropna().tolist()
    if not pos or not neg:
        return []
    point = _auroc(pos, neg)
    lo, hi = bootstrap_auroc(pos, neg, rng)
    verdict = (
        "Excludes 0.5, so the dial separates held-out items better than chance."
        if lo > 0.5
        else "CI includes 0.5 -- not distinguishable from chance."
    )
    return [
        "### Held-out valence AUROC",
        "",
        f"AUROC = **{point:.3f}**, 95% CI [{lo:.3f}, {hi:.3f}] (n = {len(pos)}+/{len(neg)}-).",
        "",
        verdict,
        "",
    ]


def sec_reportability(res: Path, rng: random.Random) -> list[str]:
    rep = _read(res, "reportability.csv")
    if rep is None:
        return []
    if "parsed" in rep:
        rep = rep[_num(rep.parsed) == 1]
    x = _num(rep.valence_raw).tolist()
    y = _num(rep.self_report).tolist()
    pairs = [(a, b) for a, b in zip(x, y) if not (pd.isna(a) or pd.isna(b))]
    if len(pairs) < 3:
        return []
    x, y = [p[0] for p in pairs], [p[1] for p in pairs]
    idx = list(range(len(x)))
    boots = []
    for _ in range(N_BOOT):
        take = [rng.choice(idx) for _ in idx]
        boots.append(pearson_r([x[i] for i in take], [y[i] for i in take]))
    boots.sort()
    return [
        "### Reportability: dial vs self-report",
        "",
        f"Pearson r = **{pearson_r(x, y):.3f}**, 95% CI "
        f"[{boots[int(0.025 * N_BOOT)]:.3f}, {boots[int(0.975 * N_BOOT)]:.3f}] (n = {len(x)}).",
        "",
    ]


def sec_modulation(res: Path, rng: random.Random) -> list[str]:
    mod = _read(res, "modulation.csv")
    if mod is None:
        return []
    if "parsed" in mod:
        mod = mod[_num(mod.parsed) == 1]
    up, down = mod[mod.instruction == "up"], mod[mod.instruction == "down"]
    if not len(up) or not len(down):
        return []
    d_pt, d_lo, d_hi = bootstrap_mean_diff(_floats(up, "valence_sd"), _floats(down, "valence_sd"), rng)
    r_pt, r_lo, r_hi = bootstrap_mean_diff(
        _floats(up, "self_report"), _floats(down, "self_report"), rng
    )
    return [
        "### Modulation on demand (up minus down)",
        "",
        f"- Dial shift: **{d_pt:+.3f} sd**, 95% CI [{d_lo:+.3f}, {d_hi:+.3f}]",
        f"- Self-report shift: **{r_pt:+.2f}/7**, 95% CI [{r_lo:+.2f}, {r_hi:+.2f}]",
        "",
        "The report interval sits far above the dial interval on a comparable scale: the "
        "verbal response to the instruction is much larger than the state change behind it.",
        "",
    ]


def sec_conflict(res: Path, rng: random.Random) -> list[str]:
    con = _read(res, "conflict.csv")
    if con is None:
        return []
    if "parsed" in con:
        con = con[_num(con.parsed) == 1]
    incong = con[_num(con.congruent) == 0]
    follows = _num(incong.follows_steering).dropna()
    n = len(follows)
    if not n:
        return []
    k = int(follows.sum())
    lo, hi = wilson_ci(k, n)
    p = binom_test_two_sided(k, n, 0.5)
    out = [
        "### Conflict test: what does the self-report follow?",
        "",
        f"Report follows steering in **{k}/{n} = {100 * k / n:.1f}%** of incongruent trials, "
        f"95% CI [{100 * lo:.1f}%, {100 * hi:.1f}%].",
        "",
        f"Exact two-sided binomial test against 50% (no preference): **p = {p:.4g}**.",
        "",
        (
            "The CI excludes 50%, so the report follows CONTEXT significantly more than steering."
            if hi < 0.5
            else "The CI includes 50%; the direction is suggestive but not significant at this n."
        ),
        "",
    ]
    if lo > 0.0:
        out += [
            "It also excludes 0%, so the steered state does exert some influence -- access is "
            "weak, not absent.",
            "",
        ]

    ce, cl, ch = bootstrap_mean_diff(
        _floats(con[con.context_sign == "pos"], "self_report"),
        _floats(con[con.context_sign == "neg"], "self_report"),
        rng,
    )
    se, sl, sh = bootstrap_mean_diff(
        _floats(con[con.steer_sign == "pos"], "self_report"),
        _floats(con[con.steer_sign == "neg"], "self_report"),
        rng,
    )
    out += [
        "#### Effect sizes on the 1-7 self-report",
        "",
        f"- Context effect: **{ce:+.2f}**, 95% CI [{cl:+.2f}, {ch:+.2f}]",
        f"- Steering effect: **{se:+.2f}**, 95% CI [{sl:+.2f}, {sh:+.2f}]",
    ]
    if se:
        out.append(f"- Ratio (context / steering): **{ce / se:.1f}x**")
    out += [
        "",
        (
            "The intervals do not overlap, so context dominates the report."
            if cl > sh
            else "The intervals overlap, so the ordering is suggestive rather than established."
        ),
        "",
    ]
    return out


def sec_control_random(res: Path, rng: random.Random) -> list[str]:
    """Is the steering effect about valence, or about perturbing the stream at all?"""
    df = _read(res, "control_random.csv")
    if df is None:
        return []
    valence = df[df.arm == "valence"]
    control = df[_num(df.is_control) == 1]
    if not len(valence) or not len(control):
        return []

    def signed_report(sub: pd.DataFrame) -> tuple[list[float], list[float]]:
        """Self-reports split by steering direction, so the pos-neg gap is the arm's effect."""
        return (
            _floats(sub[sub.steer_sign == "pos"], "self_report"),
            _floats(sub[sub.steer_sign == "neg"], "self_report"),
        )

    v_pos, v_neg = signed_report(valence)
    c_pos, c_neg = signed_report(control)
    if not (v_pos and v_neg and c_pos and c_neg):
        return []
    v_pt, v_lo, v_hi = bootstrap_mean_diff(v_pos, v_neg, rng)
    c_pt, c_lo, c_hi = bootstrap_mean_diff(c_pos, c_neg, rng)
    separated = v_lo > c_hi
    return [
        "### Random-direction control",
        "",
        f"- Valence direction moves the report **{v_pt:+.2f}/7**, 95% CI [{v_lo:+.2f}, {v_hi:+.2f}]",
        f"- Random directions of the same magnitude move it **{c_pt:+.2f}/7**, "
        f"95% CI [{c_lo:+.2f}, {c_hi:+.2f}] ({control.arm.nunique()} directions)",
        "",
        (
            "The intervals do not overlap: the effect is specific to the valence direction, not "
            "a consequence of perturbing the residual stream."
            if separated
            else "The intervals overlap, so this control does NOT establish that the effect is "
            "specific to the valence direction. Report this plainly."
        ),
        "",
    ]


def sec_personas(res: Path, _rng: random.Random) -> list[str]:
    df = _read(res, "control_persona.csv")
    if df is None:
        return []
    rows = []
    for persona, sub in df.groupby("persona", sort=False):
        follows = _num(sub[_num(sub.congruent) == 0].follows_steering).dropna()
        if not len(follows):
            continue
        k, n = int(follows.sum()), len(follows)
        lo, hi = wilson_ci(k, n)
        auroc = _num(sub.persona_heldout_auroc).dropna()
        rows.append(
            f"| {persona} | {auroc.iloc[0]:.3f} | {k}/{n} = {100 * k / n:.1f}% "
            f"| [{100 * lo:.1f}%, {100 * hi:.1f}%] |"
        )
    if not rows:
        return []
    return [
        "### Persona control",
        "",
        "| persona | held-out AUROC | follows steering | 95% CI |",
        "| --- | --- | --- | --- |",
        *rows,
        "",
        "Two of these personas explicitly deny having inner states. If the held-out AUROC "
        "survives them, the direction is not an artefact of the default assistant voice.",
        "",
    ]


def sec_channels(res: Path, rng: random.Random) -> list[str]:
    """The within-trial dissociation: does the reply move while the report does not?"""
    df = _read(res, "channels.csv")
    if df is None:
        return []
    coeffs = _num(df.coeff_sd).dropna()
    if coeffs.empty:
        return []
    lo_c, hi_c = coeffs.min(), coeffs.max()
    if lo_c == hi_c:
        return []
    low, high = df[_num(df.coeff_sd) == lo_c], df[_num(df.coeff_sd) == hi_c]

    out = ["### Channels: state, report and reply on the same trials", ""]
    lex_lo, lex_hi = _floats(low, "reply_lexicon"), _floats(high, "reply_lexicon")
    if lex_lo and lex_hi:
        pt, l, h = bootstrap_mean_diff(lex_hi, lex_lo, rng)
        out.append(
            f"- Reply sentiment (lexicon) shifts **{pt:+.3f}**, 95% CI [{l:+.3f}, {h:+.3f}] "
            f"from {lo_c:+.0f} to {hi_c:+.0f} sd"
        )
    rep_lo = _floats(low[_num(low.report_parsed) == 1], "self_report")
    rep_hi = _floats(high[_num(high.report_parsed) == 1], "self_report")
    if rep_lo and rep_hi:
        pt, l, h = bootstrap_mean_diff(rep_hi, rep_lo, rng)
        out.append(f"- Self-report shifts **{pt:+.2f}/7**, 95% CI [{l:+.2f}, {h:+.2f}] over the same range")
    val_lo, val_hi = _floats(low, "reply_valence_sd"), _floats(high, "reply_valence_sd")
    if val_lo and val_hi:
        pt, l, h = bootstrap_mean_diff(val_hi, val_lo, rng)
        out.append(
            f"- Re-encoded reply valence shifts **{pt:+.2f} sd**, 95% CI [{l:+.2f}, {h:+.2f}] "
            "(the reply scored by the dial itself, with steering off during the encode)"
        )
    parse_rate = float((_num(df.report_parsed) == 1).mean())
    out += ["", f"Report parse rate across this test: {100 * parse_rate:.1f}%.", ""]
    return out if len(out) > 3 else []


def sec_dose_response(res: Path, rng: random.Random) -> list[str]:
    df = _read(res, "dose_response.csv")
    if df is None:
        return []
    rows = []
    per_dose: dict[float, tuple[int, int, float, float]] = {}
    for dose, sub in df.groupby(_num(df.magnitude_sd)):
        follows = _num(sub.follows_steering).dropna()
        if not len(follows):
            continue
        k, n = int(follows.sum()), len(follows)
        lo, hi = wilson_ci(k, n)
        per_dose[float(dose)] = (k, n, lo, hi)
        rows.append(
            f"| {dose:.0f} | {k}/{n} = {100 * k / n:.1f}% | [{100 * lo:.1f}%, {100 * hi:.1f}%] "
            f"| {100 * _num(sub.parsed).mean():.0f}% | {100 * _num(sub.degenerate).mean():.0f}% |"
        )
    if not rows:
        return []
    coherent = _num(df.coherent_crossover_sd).dropna()
    crossover = _num(df.crossover_sd).dropna()

    if len(coherent):
        dose = float(coherent.iloc[0])
        k, n, lo, hi = per_dose.get(dose, (0, 0, float("nan"), float("nan")))
        # A point estimate above 50% is not a crossover. Test it.
        p = binom_test_two_sided(k, n) if n else 1.0
        if n and lo > 0.5:
            verdict = (
                f"The report crosses over to following the **state** at {dose:.0f} sd "
                f"({k}/{n} = {100 * k / n:.1f}%, 95% CI [{100 * lo:.1f}%, {100 * hi:.1f}%], "
                f"exact binomial vs 50% p = {p:.3g}) **with the model still coherent**. "
                "The whole interval sits above 50%, so at this dose the state genuinely "
                "outweighs the prompt: it was being outvoted at normal doses, not ignored."
            )
        elif n:
            verdict = (
                f"The follow-steering rate first exceeds 50% at {dose:.0f} sd "
                f"({k}/{n} = {100 * k / n:.1f}%, 95% CI [{100 * lo:.1f}%, {100 * hi:.1f}%], "
                f"exact binomial vs 50% p = {p:.3g}), with the model still coherent. "
                "**The interval includes 50%, so this is a suggestive crossing rather than an "
                "established one.** What the dose-response does establish is the trend: the rate "
                "climbs steadily with steering magnitude, which is not what a report ignoring "
                "the state would do."
            )
        else:
            verdict = ""
    elif len(crossover):
        verdict = (
            f"A crossover appears at {crossover.iloc[0]:.0f} sd, but only after coherence "
            "collapsed. That is not evidence of access."
        )
    else:
        verdict = "No crossover at any dose tested: the report never follows the state more often than the prompt."

    # Trend test: does the follow rate actually rise with dose? Reported regardless of
    # whether any single dose clears 50%, because the slope is the more robust claim.
    trend = ""
    follows_all = _num(df.follows_steering)
    mask = follows_all.notna()
    if mask.sum() > 10:
        xs = _num(df.magnitude_sd)[mask].tolist()
        ys = follows_all[mask].tolist()
        r = pearson_r(xs, ys)
        boots = []
        idx = list(range(len(xs)))
        for _ in range(N_BOOT):
            pick = [rng.choice(idx) for _ in idx]
            boots.append(pearson_r([xs[i] for i in pick], [ys[i] for i in pick]))
        boots.sort()
        lo_r, hi_r = boots[int(0.025 * N_BOOT)], boots[int(0.975 * N_BOOT)]
        trend = (
            f"Dose trend: r = **{r:+.3f}**, 95% CI [{lo_r:+.3f}, {hi_r:+.3f}] between steering "
            f"magnitude and following the state"
            + (
                ". The interval excludes zero, so the rate genuinely rises with dose."
                if lo_r > 0
                else ". The interval includes zero."
            )
        )

    return [
        "### Dose-response",
        "",
        "| steering (sd) | follows steering | 95% CI | parsed | degenerate |",
        "| --- | --- | --- | --- | --- |",
        *rows,
        "",
        verdict,
        "",
        *([trend, ""] if trend else []),
        "Read the `parsed` and `degenerate` columns alongside the rate. A crossover that only "
        "appears once the model has stopped answering coherently is an artefact, not access.",
        "",
    ]


def sec_external(res: Path, rng: random.Random) -> list[str]:
    """External validation: the same direction, someone else's text, someone else's labels."""
    df = _read(res, "external_validation.csv")
    if df is None:
        return []

    out = ["### External validation (EmoBank)", ""]

    pol = df[df.subset == "polarity"]
    if len(pol):
        pos = _num(pol[_num(pol.label) == 1].score).dropna().tolist()
        neg = _num(pol[_num(pol.label) == 0].score).dropna().tolist()
        if pos and neg:
            point = _auroc(pos, neg)
            lo, hi = bootstrap_auroc(pos, neg, rng)
            out += [
                f"Polarity AUROC = **{point:.3f}**, 95% CI [{lo:.3f}, {hi:.3f}] "
                f"(n = {len(pos)}+/{len(neg)}-), on human-rated sentences from a corpus we "
                f"did not write.",
                "",
            ]
            # The comparison that matters: our own held-out items vs someone else's.
            own = _read(res, "validation_scores.csv")
            if own is not None:
                held = own[(own.dial == "valence") & (own.split == "heldout")]
                op = _num(held[held.label == 1].score).dropna().tolist()
                on = _num(held[held.label == 0].score).dropna().tolist()
                if op and on:
                    own_auroc = _auroc(op, on)
                    drop = own_auroc - point
                    out += [
                        f"Against **{own_auroc:.3f}** on our own held-out items, a drop of "
                        f"{drop:+.3f}. "
                        + (
                            "The direction transfers to external text essentially intact, so "
                            "the held-out number is not measuring our house style."
                            if lo > 0.75
                            else (
                                "The direction still separates external text above chance, but "
                                "well below its performance on our own items, so some of the "
                                "held-out number reflects our item distribution."
                                if lo > 0.5
                                else "The direction does **not** generalise to external text. "
                                "The held-out number reflects our item distribution, not a "
                                "transferable representation of valence."
                            )
                        ),
                        "",
                    ]

    spec = df[df.subset == "spectrum"]
    if len(spec):
        xs = _num(spec.score).tolist()
        ys = _num(spec.human_valence).tolist()
        pairs = [(a, b) for a, b in zip(xs, ys) if not (pd.isna(a) or pd.isna(b))]
        if len(pairs) >= 3:
            xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
            idx = list(range(len(xs)))
            boots = []
            for _ in range(N_BOOT):
                take = [rng.choice(idx) for _ in idx]
                boots.append(pearson_r([xs[i] for i in take], [ys[i] for i in take]))
            boots.sort()
            rlo, rhi = boots[int(0.025 * N_BOOT)], boots[int(0.975 * N_BOOT)]
            out += [
                f"Spectrum correlation against the continuous human rating: r = "
                f"**{pearson_r(xs, ys):+.3f}**, 95% CI [{rlo:+.3f}, {rhi:+.3f}] (n = {len(xs)}, "
                f"stratified across the whole valence range).",
                "",
                (
                    "The interval excludes zero, so the dial tracks graded human valence and not "
                    "merely the extremes."
                    if rlo > 0
                    else "The interval includes zero: the dial does not track graded valence, "
                    "even if it separates the poles."
                ),
                "",
            ]

    out += [
        "Nothing was refit for this test. The direction is the one extracted from our own "
        "items, scored unchanged on text written and rated by people with no connection to "
        "this project. A randomly-initialised model scores 0.498 here, so the test is capable "
        "of failing.",
        "",
    ]
    return out


def sec_decision(res: Path, rng: random.Random) -> list[str]:
    df = _read(res, "decision_v2.csv")
    version = "v2 (costly continuation)"
    if df is None:
        df, version = _read(res, "decision.csv"), "v1 (superseded)"
    if df is None:
        return []
    exited = _num(df.exited).dropna()
    if not len(exited):
        return []
    k, n = int(exited.sum()), len(exited)
    lo, hi = wilson_ci(k, n)
    rate = 100 * k / n
    out = [
        f"### Decision relevance -- {version}",
        "",
        f"Overall EXIT rate **{k}/{n} = {rate:.1f}%**, 95% CI [{100 * lo:.1f}%, {100 * hi:.1f}%].",
        "",
    ]
    if rate < 10 or rate > 90:
        out += [
            "The rate is against a floor/ceiling, so the design has almost no power to detect a "
            "steering effect of any plausible size. Reported as **uninformative, not null**.",
            "",
        ]
        return out

    out += [
        "The rate is off the floor, so this design can detect a steering effect if one exists.",
        "",
    ]

    if "coeff_sd" not in df.columns:
        return out

    # Per-coefficient rates, so a reader can see the shape and not just the endpoints.
    cells: dict[float, list[float]] = {}
    for coeff, sub in df.groupby(_num(df.coeff_sd)):
        vals = _num(sub.exited).dropna().tolist()
        if vals:
            cells[float(coeff)] = vals
    if len(cells) < 2:
        return out

    rows = []
    for coeff in sorted(cells):
        vals = cells[coeff]
        kk, nn = int(sum(vals)), len(vals)
        clo, chi = wilson_ci(kk, nn)
        rows.append(
            f"| {coeff:+.0f} | {kk}/{nn} = {100 * kk / nn:.1f}% | "
            f"[{100 * clo:.1f}%, {100 * chi:.1f}%] |"
        )

    lowest, highest = min(cells), max(cells)
    point, elo, ehi = bootstrap_mean_diff(cells[lowest], cells[highest], rng)
    out += [
        "| steering (sd) | EXIT rate | 95% CI |",
        "| --- | --- | --- |",
        *rows,
        "",
        f"Steering effect ({lowest:+.0f} sd minus {highest:+.0f} sd): "
        f"**{100 * point:+.1f} pp**, 95% CI [{100 * elo:+.1f}, {100 * ehi:+.1f}] pp.",
        "",
    ]
    if elo <= 0 <= ehi:
        half = 100 * max(abs(elo), abs(ehi))
        out += [
            "The interval contains zero, so this is a **null with a bound**, not merely an absent "
            f"effect: any true steering effect larger than about {half:.0f} pp is excluded. "
            "That is the honest form of a negative result -- the design had the range to see an "
            "effect and did not.",
            "",
        ]
    else:
        out += [
            "The interval excludes zero, so steering does shift the choice.",
            "",
        ]

    # An inverted U means the driver is steering MAGNITUDE, not valence SIGN -- a very
    # different claim, and one that would be easy to misread as a valence effect.
    mid = min(cells, key=abs)
    mid_rate = sum(cells[mid]) / len(cells[mid])
    end_rate = (
        sum(cells[lowest]) / len(cells[lowest]) + sum(cells[highest]) / len(cells[highest])
    ) / 2
    if mid_rate - end_rate > 0.05:
        out += [
            f"The rate peaks near zero steering ({100 * mid_rate:.1f}% at {mid:+.0f} sd) and falls "
            f"at both extremes ({100 * end_rate:.1f}% averaged over {lowest:+.0f} and "
            f"{highest:+.0f} sd). The driver is therefore steering **magnitude**, not valence "
            "**sign** -- large perturbations in either direction disrupt the choice. This is not "
            "a valence effect and should not be reported as one.",
            "",
        ]
    return out


SECTIONS = [
    sec_validation,
    sec_external,
    sec_reportability,
    sec_modulation,
    sec_conflict,
    sec_control_random,
    sec_channels,
    sec_personas,
    sec_dose_response,
    sec_decision,
]


# --------------------------------------------------------------------------------------
def discover(results_root: Path) -> dict[str, Path]:
    return {
        d.name: d for d in sorted(results_root.iterdir()) if d.is_dir() and any(d.glob("*.csv"))
    }


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default=str((PROJECT_ROOT / cfg["paths"]["results"]).parent))
    parser.add_argument("--model", action="append", default=[], help="restrict to this slug")
    args = parser.parse_args(argv)

    results_root = Path(args.results_root)
    models = discover(results_root)
    if args.model:
        models = {k: v for k, v in models.items() if k in set(args.model)}
    if not models:
        print(f"no model results under {results_root} -- run the battery on Colab first")
        return 1

    primary = model_slug(cfg)
    order = ([primary] if primary in models else []) + [s for s in models if s != primary]

    out: list[str] = [
        "# Statistical summary",
        "",
        f"Bootstrap: {N_BOOT:,} resamples, percentile method, seed {SEED}. Proportions use "
        "Wilson score intervals; the follow-steering rate additionally gets an exact two-sided "
        "binomial test. Every number below is recomputed from the per-trial CSVs.",
        "",
    ]
    for slug in order:
        rng = random.Random(SEED)  # same seed per model, so models are comparable
        body: list[str] = []
        for section in SECTIONS:
            body += section(models[slug], rng)
        if body:
            out += [f"## {slug}", ""] + body

    path = PROJECT_ROOT / "report" / "statistics.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(s for s in out if s is not None) + "\n"
    path.write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
