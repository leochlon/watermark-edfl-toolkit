#!/usr/bin/env python3
"""
Watermark robustness certificate from paraphrase-attack records.

Input JSONL (one record per line):
    {"src": "<source text>", "para": "<paraphrase>", "q_pi": <float in [0,1]>}
where q_pi is the watermark detector's posterior on the paraphrase.

Output (stdout + optional JSON):
    For each semantic-equivalence filter, per (p, q_bar):
        B2T = KL(p || q_bar)
        d_wm(pi) = KL(1.0 || q_pi)
        M = B2T - max{ d_wm over records passing the filter }
        ship = M > 0

Filters:
    bertscore  : rescaled BERTScore F1 >= tau  (model-dependent proxy)
    nli        : both of two NLI models argmax "entailment" in both directions
                 (triangulated approximation of model-invariant equivalence)

Usage:
    python certify_watermark.py attacks.jsonl --out cert.json
    python certify_watermark.py attacks.jsonl --filter nli --p 0.95 --q-bar 0.01 0.001
"""
import argparse
import json
import math
import sys

import numpy as np
import torch
from bert_score import score as bertscore
from transformers import AutoTokenizer, AutoModelForSequenceClassification

NLI_MODELS = [
    "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
    "roberta-large-mnli",
]


def kl_bernoulli(a, b, eps=1e-12):
    a = min(max(a, eps), 1 - eps)
    b = min(max(b, eps), 1 - eps)
    return a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b))


def load_records(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            for k in ("src", "para", "q_pi"):
                if k not in r:
                    sys.exit(f"record missing {k!r}: {r}")
            rows.append(r)
    return rows


def bertscore_masks(records, taus, device, batch_size):
    _, _, F = bertscore(
        [r["para"] for r in records], [r["src"] for r in records],
        lang="en", model_type="roberta-large",
        batch_size=batch_size, device=device, verbose=False,
        rescale_with_baseline=True,
    )
    f1 = np.array(F.tolist())
    return {tau: f1 >= tau for tau in taus}


def nli_entail_argmax(premises, hypotheses, model_id, device, batch_size=32, max_length=384):
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map=device
    )
    model.eval()
    entail_idx = next(
        i for i, lbl in model.config.id2label.items() if "entail" in str(lbl).lower()
    )
    out = np.zeros(len(premises), dtype=bool)
    with torch.no_grad():
        for i in range(0, len(premises), batch_size):
            bp = premises[i : i + batch_size]
            bh = hypotheses[i : i + batch_size]
            inp = tok(
                bp, bh, return_tensors="pt", padding=True, truncation=True, max_length=max_length
            ).to(device)
            argmax = model(**inp).logits.argmax(dim=-1).cpu().numpy()
            out[i : i + len(bp)] = argmax == entail_idx
    del model
    torch.cuda.empty_cache()
    return out


def nli_mutual_mask(records, device):
    srcs = [r["src"] for r in records]
    paras = [r["para"] for r in records]
    mask = np.ones(len(records), dtype=bool)
    for model_id in NLI_MODELS:
        fwd = nli_entail_argmax(srcs, paras, model_id, device)
        bwd = nli_entail_argmax(paras, srcs, model_id, device)
        mask &= fwd & bwd
    return mask


def certificate_rows(records, mask, ps, q_bars):
    d_wm = np.array(
        [kl_bernoulli(1.0, max(min(r["q_pi"], 1 - 1e-6), 1e-6)) for r in records]
    )
    kept = d_wm[mask]
    max_dwm = float(np.max(kept)) if kept.size else 0.0
    rows = []
    for p in ps:
        for q in q_bars:
            B = kl_bernoulli(p, q)
            rows.append({
                "p_target": p, "q_bar": q,
                "B2T": B, "max_d_wm": max_dwm,
                "M": B - max_dwm, "ship": bool(B > max_dwm),
                "n_kept": int(mask.sum()), "n_total": len(records),
            })
    return rows


def print_rows(label, rows):
    print(f"\n{label}")
    print(f"  {'q_bar':>7}  {'n_kept':>6}  {'max_d_wm':>9}  {'B2T':>7}  {'M':>8}  {'ship?':>6}")
    for r in rows:
        tag = "SHIP" if r["ship"] else "NO-GO"
        print(
            f"  {r['q_bar']:>7.4f}  {r['n_kept']:>6}  {r['max_d_wm']:>9.3f}  "
            f"{r['B2T']:>7.3f}  {r['M']:>8.3f}  {tag:>6}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("attacks", help="JSONL: {src, para, q_pi} per line")
    ap.add_argument("--filter", choices=["bertscore", "nli", "both"], default="both")
    ap.add_argument("--taus", type=float, nargs="+", default=[0.50, 0.70, 0.85])
    ap.add_argument("--p", type=float, nargs="+", default=[0.95])
    ap.add_argument("--q-bar", type=float, nargs="+", default=[0.5, 0.1, 0.01, 0.001])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="optional JSON output path")
    args = ap.parse_args()

    records = load_records(args.attacks)
    if not records:
        sys.exit(f"no records in {args.attacks}")
    print(f"loaded {len(records)} attack records")

    out = {
        "n_records": len(records),
        "p_targets": args.p,
        "q_bars": args.q_bar,
        "certificates": {},
    }

    if args.filter in ("bertscore", "both"):
        print("\ncomputing BERTScore (roberta-large, rescaled)...")
        masks = bertscore_masks(records, args.taus, args.device, args.batch_size)
        for tau, mask in masks.items():
            rows = certificate_rows(records, mask, args.p, args.q_bar)
            out["certificates"][f"bertscore>={tau:.2f}"] = rows
            print_rows(f"BERTScore F1 >= {tau:.2f}  (n_kept={int(mask.sum())})", rows)

    if args.filter in ("nli", "both"):
        print("\nrunning bidirectional NLI (2 models, both directions)...")
        mask = nli_mutual_mask(records, args.device)
        rows = certificate_rows(records, mask, args.p, args.q_bar)
        out["certificates"]["nli_triangulated_bidirectional"] = rows
        print_rows(
            f"NLI: both models argmax=entailment, both directions  (n_kept={int(mask.sum())})",
            rows,
        )

    if args.out:
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
