# watermark-edfl-toolkit

Three scripts for information-theoretic analysis of logits-based text
watermarks (SynthID, KGW-family, etc.). Independent of each other; each reads
and writes JSONL.

## Install

    pip install -r requirements.txt

CUDA required for reasonable throughput.

## Scripts

### `pregeneration_certificate.py`
Runs at generation time. Hooks `SynthIDLogitsProcessor.watermarked_call`,
records per-token `KL(P_w || P)` and model entropy `H_P`. Emits one JSONL
record per generation with `B_gen = sum_t KL(P_w,t || P_t)`, per-token
arrays, and committed-token counts.

    python pregeneration_certificate.py \
        --backbone google/gemma-2b \
        --prompts-jsonl prompts.jsonl \
        --out-jsonl certs.jsonl \
        --n 40 --max-new-tokens 256

### `correlate_bgen_dwm.py`
Fits the detector response curve `d_wm` as a function of `B_gen`. Trains the
SynthID Bayesian detector on a reference corpus, scores a set of generations
at mixed lengths, writes per-record `(B_gen, q_pi, d_wm)` and reports
Pearson(B_gen, d_wm). Does not assume linearity; fit a sigmoid or
non-parametric curve downstream.

    python correlate_bgen_dwm.py \
        --backbone google/gemma-2b \
        --corpus-wm-glob 'corpus/wm_shard_*.jsonl' \
        --corpus-uwm-glob 'corpus/uwm_shard_*.jsonl' \
        --pregen-jsonl certs.jsonl

### `certify_watermark.py`
Post-attack empirical margin. Takes attack records
`{src, para, q_pi}`, applies a semantic-equivalence filter (BERTScore F1 and
bidirectional NLI entailment across two MNLI models), reports

    M(tau, p, q_bar) = B2T(p, q_bar) - max{ d_wm(para) : para passes filter tau }

for each filter and operating point.

    python certify_watermark.py attacks.jsonl --out cert.json

Input line format:

    {"src": "...", "para": "...", "q_pi": 0.003}

## Quantities

- `B_gen(T) = sum_t KL(P_w,t || P_t)` — watermark information invested per
  generation, in nats. Computed from the watermark logits processor at
  generation time.
- `d_wm(T) = KL(Ber(q_pi) || Ber(p_baseline))` — information the detector
  recovers. `p_baseline` is the detector's mean score on unwatermarked text.
- `B2T(p, q_bar) = KL(Ber(p) || Ber(q_bar))` — budget-to-target, the KL to
  distinguish `p` from base rate `q_bar` at the claimed reliability.
- `d_wm` is a monotone, saturating (sigmoidal) function of `B_gen`, not
  linear. Fit the curve per scheme; do not assume a constant ratio.

## Detector path

Two paths produce `d_wm`:

1. Trained Bayesian detector (`synthid_text.detector_bayesian`). Needs paired
   watermarked and unwatermarked corpora. `p_baseline` is a learned scalar,
   tunable with corpus size.
2. Unsupervised mean-g-scorer (`synthid_text.detector_mean`), the production
   SynthID path. `p_baseline` is set by the chosen Type-I FPR, not trained.

This toolkit calibrates against the Bayesian path. The sigmoidal
`d_wm(B_gen)` and `B_gen` measurements transfer to the mean-g-scorer path;
`p_baseline` does not. Recalibrate ceiling against the FPR threshold if
using the production detector.

## Ship decision

A generation `T` is shippable at deployment operating point `(p, q_bar)` iff

1. `B2T(p, q_bar) <= -log(p_baseline)`. Structural. If false the detector
   cannot produce enough evidence regardless of watermark strength. Fix by
   lowering `p_baseline` (more uwm training data for the Bayesian path, or
   tighter FPR for the mean-scorer path).
2. `d_wm(B_gen(T)) >= B2T(p, q_bar)`. Per-generation. Requires the fitted
   `d_wm(B_gen)` curve from step 2.

## Certificate semantics

`M > 0` on the `certify_watermark.py` output means: no paraphrase in the
tested attack set defeats the detector at that operating point under the
chosen semantic filter. It does not mean no such paraphrase exists. A
skilled adversarial paraphraser constrained on BERTScore or NLI can produce
higher `max d_wm` than this toolkit's typical attack sets.

`M <= 0` is a falsification: an attack already exists in the data.

## Known limitations

- Calibration is empirical over the attack distribution you supply. The
  certificate is strong on failure and conditional on pass.
- BERTScore is a cosine proxy and varies with the embedding model. Prefer
  bidirectional NLI (`--filter nli`) for model-invariant semantic filtering.
- The sigmoid fit for `d_wm(B_gen)` needs samples spread across the
  sub-saturated range. Long generations saturate `q_pi` to 1.0 and carry no
  calibration information beyond the ceiling.
- Short generations where `q_pi` is high variance may require a Bernoulli
  uncertainty model (Clopper-Pearson) rather than a point estimate of
  `d_wm`.
