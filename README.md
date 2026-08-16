# Is Valence in the Global Workspace?

**Correlation and causal dependence in language-model self-reports.**
Apart Research — Digital Minds Research Sprint, August 2026.

> **Scope.** Everything here measures **access** — whether an internal signal is reportable,
> steerable on demand, and decision-relevant. **Nothing in this repository shows that any model
> *feels* anything.** Access is a necessary-condition question, not a sufficient one.

---

## The result

A linear direction separating pleasant from unpleasant contexts is easy to find in a language
model. Whether the model's self-report actually *reads* that direction is a different question,
and only intervention can answer it.

We extract a valence direction in four open-weights models, then drive the represented state and
the prompt in **opposite directions** while holding the probe fixed.

**The models whose self-reports correlate best with the internal state are the models whose
self-reports depend on it least.**

| model | layer | held-out AUROC | report *r* | follows steering | decision effect |
| --- | --- | ---: | ---: | ---: | ---: |
| Phi-3-mini-4k | 24/32 (77.4%) | 0.969 | **0.930** | **5.6%** [1.9, 15.1] | **+57.0 pp** [+46.3, +67.5] |
| Qwen2.5-3B | 28/36 (80.0%) | 0.984 | 0.855 | 20.4% [11.5, 33.6] | −3.1 pp [−15.6, +9.4] (null) |
| SmolLM2-1.7B | 18/24 (78.3%) | 0.992 | 0.578 | **62.0%** [48.2, 74.1] | +15.7 pp [+3.4, +27.7] |
| Qwen2.5-1.5B | 21/28 (77.8%) | 0.984 | 0.557 | 57.4% [44.2, 69.7] | −24.7 pp [−37.1, −12.4] |

Phi-3-mini correlates at *r* = 0.930 yet follows the steered state in only 5.6% of conflict
trials. SmolLM2 correlates at 0.578 and follows it 62.0% of the time. The intervals at both
extremes do not overlap.

**Why this matters.** Correlating a model's self-report with a decoded internal state is the
standard evidence offered for introspective access. Across this roster that correlation is
*anti-predictive* of the causal fact it is used to certify. Introspection and welfare evaluations
should validate self-reports against an **intervention** on the state, not a correlation with it.

Every figure above is recomputed from the CSVs in [`results/`](results) by the scripts in
[`analysis/`](analysis) — see [Reproducibility](#reproducibility).

---

## The two regimes (read this before interpreting any number)

This is the distinction the whole result turns on, and the one most often misread:

| | reportability | conflict test |
| --- | --- | --- |
| regime | **observational** | **interventional** |
| steering | none | ±2 sd, forward hook active |
| what varies | the item | **the hook only** — prompt is byte-identical |
| question | do the dial and the report covary? | does the report *depend* on the dial? |

Because reportability applies no intervention, it measures natural covariation. If context drives
*both* the internal state and the stated rating, the two correlate tightly **without either
reading the other**. A high correlation alongside a low causal dependence is therefore the
finding, not a contradiction.

## Method in one paragraph

The valence direction is a unit vector built by difference-of-means over residual-stream
activations at a mid-late layer (`d = normalize(mean(act_pos) − mean(act_neg))`, 64 positive / 64
negative contexts, last prompt token). The reported quantity is the scalar projection `a · d`,
expressed in standard deviations of the build-set distribution. Steering adds
`d × (coeff × sd_build)` at the same layer via a forward hook, so a coefficient reads directly as
"shift this dial by *k* standard deviations". The layer is chosen by **build-set cross-validation
only** — selecting on the held-out split would contaminate the split that validates the result.

The conflict test is a 2×2: context sign × steering sign, 30 contexts per cell. The prompt is
identical across steering conditions and only the hook differs, which is what makes it causal
rather than correlational. The state separation is **measured on every trial**, not assumed — it
comes out at +4.00 sd in all four models (`valence_sd` in `results/<model>/conflict.csv`).

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-local.txt

python -m tests.e2e_cpu          # whole battery vs a tiny random model, CPU only, ~3 min
python -m analysis.make_figures  # regenerate every figure from results/
python -m analysis.stats         # regenerate every confidence interval
python -m analysis.transfer      # cross-model transfer (needs artifacts/, see below)
```

On a GPU (Colab T4, ~6.3 min per model):

```bash
pip install -r requirements-colab.txt
VW_MODEL=qwen2.5-3b-instruct python -m experiments.run_battery          # all 13 experiments
VW_MODEL=qwen2.5-3b-instruct python -m experiments.run_battery --only conflict_test
python app/dashboard.py                                                 # live 3-dial monitor
```

Model slugs: `qwen2.5-3b-instruct`, `phi-3-mini-4k-instruct`, `smollm2-1.7b-instruct`,
`qwen2.5-1.5b-instruct`. Switching models requires no file edits — `sweep_layers` records its
choice in `artifacts/<model>/selected_layer.json` and everything downstream reads it.

`notebooks/run_on_colab.ipynb` drives the whole thing end to end on a fresh runtime.

## Repository map

```
src/           model loading, forward passes, steering hooks, direction extraction,
               calibration, prompt construction
experiments/   one file per experiment, plus run_battery.py (loads weights once for all 13)
analysis/      make_figures.py · stats.py (hand-rolled bootstrap, no scipy) · transfer.py
data/          all stimuli, templates.yaml (every prompt verbatim), personas.yaml
app/           dashboard.py — the live three-dial monitor
tests/         e2e_cpu.py — the whole battery against a tiny random model
notebooks/     run_on_colab.ipynb
results/       per-trial CSVs, 14 per model — the evidence behind every number
```

**Not in this repo:** generated artifacts (direction tensors, figures, the PDF report and demo
media) are omitted to keep it a code repository. Everything except the report regenerates from
`results/` and the scripts here; the direction tensors regenerate from `extract_dials`.

## The experiments

| experiment | establishes |
| --- | --- |
| `sweep_layers` | layer choice, by build-set CV only |
| `extract_dials` | valence + refusal directions, calibration |
| `validate_dials` | held-out AUROC |
| `test_reportability` | dial vs the model's own 1–7 rating (**observational**) |
| `test_modulation` | can the state be shifted on demand |
| `conflict_test` | **the central experiment** (**interventional**) |
| `control_random` | 5 random directions at identical magnitude |
| `control_surface` | affect-free matched items — is it just vocabulary? |
| `control_persona` | 5 personas, 2 adversarial |
| `test_channels` | state / self-report / reply sentiment on the same trials |
| `test_decision_v2` | costly-continuation choice |
| `dose_response` | follow-rate vs steering magnitude, with coherence logged |
| `save_shared_acts` | activations for cross-model transfer |
| `external_validation` | scores the direction on an external corpus — **written, never run** |

## Reproducibility

No number is typed by hand. The chain is:

```
results/<model>/*.csv ──▶ analysis/make_figures.py ──▶ figures + summary_numbers.md
                      ──▶ analysis/stats.py        ──▶ statistics.md
                      ──▶ analysis/transfer.py     ──▶ transfer.md
```

Every claim traces to a CSV in `results/`. The full battery also runs on CPU against a tiny
randomly initialised model (`tests/e2e_cpu.py`, 13/13 passing) so the plumbing can be verified
without a GPU — and that model scores **chance** on the validation tests, which is how we know
they are capable of failing.

## Three retractions

Each was wrong in a draft and is reported rather than quietly dropped:

1. **Echo mis-parse.** Free-text replies let the model echo `EXIT` back. 3 of 23 flagged exits
   were echoes, and 2 of those accounted for the *entire* nominal +5.0 pp baseline gap — 0.0 pp
   under strict parsing.
2. **Decision floor.** The first decision design produced a 5% EXIT rate over 400 trials: no
   variance to move. Reported at the time as *uninformative rather than negative*, then redesigned
   (`test_decision_v2`).
3. **Transfer degeneracy.** Fitting the cross-model map on the *build* rows made the test vacuous —
   the mapped direction algebraically reconstructs the target's own. Caught by feeding the analysis
   a pure-noise source model, which returned cosine +1.0000 and perfect AUROC: the test could only
   ever succeed. Fixed by fitting on disjoint rows, with the cosine kept permanently as a guard.

## Limitations

- **Stimuli are author-written.** Absolute numbers are against our own item distribution. The
  held-out split is held-out *items*, not a held-out *distribution*. The cross-model *comparison*
  carrying the main claim is immune — a constant author bias cannot produce a between-model
  inversion — but absolute magnitudes carry the caveat.
- **Four models.** The inversion is an ordering with non-overlapping intervals at the extremes,
  not a scaling law. Parameter count and instruction-tuning are confounded in this roster.
- **One layer, one linear direction.** If valence is distributed non-linearly or across layers, the
  intervention moves only part of it.
- **Transfer is suggestive, not settled** — ~80 rows across 1536–3072 dimensions.
- **External validation was not run.** `experiments/external_validation.py` scores the direction,
  unchanged, against [EmoBank](https://github.com/JULIELab/EmoBank) (10,062 human-rated
  sentences). It is implemented, wired into the battery and passing on CPU, but never ran on GPU.
  **No numbers are claimed from it.** This is the single highest-value next step.

## Citing

> *Is Valence in the Global Workspace? Correlation and Causal Dependence in Model Self-Reports.*
> Independent Researcher, with Apart Research — Digital Minds Research Sprint, August 2026.

## Licence

Code and stimuli released under the MIT Licence (see `LICENSE`). EmoBank is **not** redistributed
here — `src.datasets.fetch_external` downloads it on demand under its own CC-BY-SA 4.0 terms. All
models used are open-weights, used within their respective licences.
