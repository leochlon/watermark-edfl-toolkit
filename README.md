# watermark-edfl-toolkit

Information-theoretic analysis of logits-based text watermarks (SynthID, KGW-family).
Three independent scripts, JSONL in and out.

## Install

```
pip install -r requirements.txt
pip install jax==0.4.35 jaxlib==0.4.35 flax==0.10.2 accelerate
```

The second line is not optional. `synthid-text` resolves jax to 0.2.22, whose jaxlib has
no `pocketfft`, and `transformers` imports jax whenever flax is present — so the stock
install dies in `tokenizer.decode`. `accelerate` is needed by `device_map=` and is
missing from `requirements.txt`.

CUDA is optional. Backbones are `google/gemma-2b` (gated) and `gpt2` (ungated); gpt2 on
CPU does 8x96 tokens in 46 s.

## Scripts

**`pregeneration_certificate.py`** — hooks `SynthIDLogitsProcessor.watermarked_call`,
records per-token `KL(P_w||P)` and entropy `H_P` over the top-k support. One record per
prompt: `B_gen_nats`, per-token arrays, and counts of tokens under `--committed-threshold`.

```
python pregeneration_certificate.py --backbone gpt2 \
    --prompts-jsonl prompts.jsonl --out-jsonl certs.jsonl --n 40 --max-new-tokens 256
```

Only `--temperature 1.0` is trustworthy: `watermarked_call` returns base scores already
divided by temperature and watermarked scores already in log-prob space, and the capture
hook divides both again — tempering the first twice, raising the second to a spurious
`1/T` power.

**`correlate_bgen_dwm.py`** — trains the SynthID Bayesian detector on paired corpora,
scores the pregeneration records, prints per-record `(B_gen, q_pi, d_wm, eta)` and
`Pearson(B_gen, d_wm)`. The curve saturates; fit it, don't assume a constant ratio.

```
python correlate_bgen_dwm.py --backbone gpt2 --pregen-jsonl certs.jsonl \
    --corpus-wm-glob 'corpus/wm_*.jsonl' --corpus-uwm-glob 'corpus/uwm_*.jsonl'
```

Corpus records need `token_ids` and `text`. Truncation is 100 (wm) / 50 (uwm) and
`detector_bayesian` masks out anything shorter, so generate above those lengths.

**`certify_watermark.py`** — post-attack margin over paraphrases, filtered for semantic
equivalence by rescaled BERTScore F1 or bidirectional entailment under two MNLI models.
Input is `{"src":…, "para":…, "q_pi": <detector posterior on para>}` per line.

```
python certify_watermark.py attacks.jsonl --out cert.json
```

## Quantities

| | | |
|---|---|---|
| `B_gen(T)` | `sum_t KL(P_w,t \|\| P_t)` | watermark information invested, nats |
| `B2T(p, q_bar)` | `KL(Ber(p) \|\| Ber(q_bar))` | evidence needed to separate `p` from base rate, nats |
| `d_wm(T)` | defined twice, inconsistently — see below | nats |

`B_gen` is per-realisation. SynthID's non-distortion claim holds in expectation over
keys, not per draw: on gpt2 at the depth-30 default, `KL/token` averages 1.77 against
`H_P` 2.24, exceeding `H_P` on 25% of tokens.

## Known defect: two definitions of `d_wm`

`correlate_bgen_dwm.py:169` uses `kl_bernoulli(q_pi, p_baseline)`;
`certify_watermark.py:110` uses `kl_bernoulli(1.0, q_pi)`, i.e. `-log q_pi`. These are
monotone in opposite directions, so they rank attacks in opposite order:

| `q_pi` | outcome | `certify_watermark` | `correlate_bgen_dwm` (`p_baseline=0.3`) |
|---|---|---|---|
| 0.99 | watermark survives | 0.010 | 1.139 |
| 0.02 | attack succeeds | **3.912** | 0.276 |

So `max{d_wm}` in the certificate selects the *most successful* attack, on a scale
unrelated to the `d_wm(B_gen)` curve fitted by `correlate_bgen_dwm.py`. Don't compare
the two. And `ship = B2T > max_d_wm` (`certify_watermark.py:121`) then gets *easier* as
`q_bar` tightens — at `p=0.95` the records above give NO-GO at `q_bar=0.5` and SHIP at
`q_bar=0.001`. Treat `certify_watermark.py` output as uncalibrated until reconciled.

## Limits

- The certificate is empirical over the attack set supplied. `M <= 0` falsifies; `M > 0`
  bounds nothing outside that set.
- BERTScore is a cosine proxy that moves with the embedding model. Prefer `--filter nli`.
- Long generations saturate `q_pi` and carry no calibration signal above the ceiling.
- Short generations need an interval on `q_pi` (Clopper-Pearson), not a point estimate.
- `d_wm` transfers to the production mean-g-scorer path; `p_baseline` does not, and must
  be recalibrated against the chosen FPR threshold.
