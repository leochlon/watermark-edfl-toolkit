#!/usr/bin/env python3
"""
Calibrate eta = d_wm / B_gen for a scheme by correlating per-generation
watermark investment (B_gen from pregeneration_certificate.py) with detector
output d_wm on the same texts.

Inputs:
    --corpus-wm-glob   : glob of JSONL with {"token_ids": [...], "text": "..."} for watermarked corpus
    --corpus-uwm-glob  : same for unwatermarked (negative class)
    --pregen-jsonl     : output of pregeneration_certificate.py
    --backbone         : SynthID backbone (google/gemma-2b or gpt2-large)

Emits per-record {q_pi, d_wm, eta} + scheme-level (mean eta, Pearson r, B2T thresholds).

Workaround for synthid-text's inverted device check in train_best_detector
(train_best_detector_given_g_values works fine; we call the two underlying
steps directly).
"""
import argparse
import glob
import json
import math
import sys
import time

import numpy as np
import torch
from transformers import AutoTokenizer
from synthid_text.logits_processing import SynthIDLogitsProcessor
from synthid_text.detector_bayesian import BayesianDetector
from synthid_text.synthid_mixin import DEFAULT_WATERMARKING_CONFIG


def kl_bernoulli(a, b, eps=1e-12):
    a = min(max(a, eps), 1 - eps); b = min(max(b, eps), 1 - eps)
    return a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b))


def pearson(xs, ys):
    n = len(xs); mx = sum(xs)/n; my = sum(ys)/n
    num = sum((x-mx)*(y-my) for x,y in zip(xs,ys))
    dx = (sum((x-mx)**2 for x in xs))**0.5
    dy = (sum((y-my)**2 for y in ys))**0.5
    return num / (dx*dy + 1e-12) if dx*dy > 0 else 0.0


def make_processor(device, temperature=1.0, top_k=40):
    cfg = DEFAULT_WATERMARKING_CONFIG
    return SynthIDLogitsProcessor(
        ngram_len=int(cfg["ngram_len"]),
        keys=list(cfg["keys"]),
        sampling_table_size=int(cfg["sampling_table_size"]),
        sampling_table_seed=int(cfg["sampling_table_seed"]),
        context_history_size=int(cfg["context_history_size"]),
        temperature=float(temperature), top_k=int(top_k),
        device=torch.device(device),
    )


def train_detector(backbone, wm_token_arrays, uwm_token_arrays, device="cuda:0", n_epochs=5):
    tok = AutoTokenizer.from_pretrained(backbone)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    lp = make_processor(device)
    wm_2d = [a.reshape(1, -1) for a in wm_token_arrays]
    uwm_2d = [a.reshape(1, -1) for a in uwm_token_arrays]
    g = BayesianDetector.process_raw_model_outputs(
        tokenized_wm_outputs=wm_2d, tokenized_uwm_outputs=uwm_2d,
        logits_processor=lp, tokenizer=tok,
        torch_device=torch.device(device),
        test_size=0.3, pos_truncation_length=100, neg_truncation_length=50,
        max_padded_length=300,
    )
    tg, tm, tl, cg, cm, cl = g
    det, val = BayesianDetector.train_best_detector_given_g_values(
        train_g_values=tg, train_masks=tm, train_labels=tl,
        cv_g_values=cg, cv_masks=cm, cv_labels=cl,
        logits_processor=lp, tokenizer=tok, n_epochs=n_epochs,
    )
    return det, float(val)


def score_texts(detector, backbone, texts, device="cuda:0", batch_size=64, fixed_len=300):
    tok = AutoTokenizer.from_pretrained(backbone, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    eos = int(tok.eos_token_id)
    pieces = []
    keep = []
    for i, t in enumerate(texts):
        ids = tok(t, return_tensors="np", truncation=True, max_length=fixed_len)["input_ids"][0]
        if ids.size < 6:
            continue
        pieces.append(ids.astype(np.int64))
        keep.append(i)
    out = [0.5] * len(texts)
    if not pieces:
        return out
    for start in range(0, len(pieces), batch_size):
        chunk = pieces[start : start + batch_size]
        L = fixed_len
        bat = np.full((len(chunk), L), eos, dtype=np.int64)
        for j, p in enumerate(chunk):
            n = min(len(p), L)
            bat[j, :n] = p[:n]
        ids_t = torch.as_tensor(bat, dtype=torch.long, device=device)
        scores = detector.score(ids_t)
        for j, s in enumerate(np.asarray(scores).reshape(-1)):
            out[keep[start + j]] = float(s)
    return out


def load_corpus(wm_glob, uwm_glob):
    wm = []; uwm = []
    for f in sorted(glob.glob(wm_glob)):
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    wm.append(json.loads(line))
    for f in sorted(glob.glob(uwm_glob)):
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    uwm.append(json.loads(line))
    return wm, uwm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="google/gemma-2b")
    ap.add_argument("--corpus-wm-glob", required=True,
                    help="glob for watermarked corpus JSONL files with token_ids + text")
    ap.add_argument("--corpus-uwm-glob", required=True)
    ap.add_argument("--pregen-jsonl", required=True,
                    help="output of pregeneration_certificate.py")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-epochs", type=int, default=5)
    args = ap.parse_args()

    print(f"loading corpus...", flush=True)
    wm, uwm = load_corpus(args.corpus_wm_glob, args.corpus_uwm_glob)
    print(f"  |wm|={len(wm)}  |uwm|={len(uwm)}", flush=True)
    wm_ids = [np.asarray(r["token_ids"], dtype=np.int64) for r in wm]
    uwm_ids = [np.asarray(r["token_ids"], dtype=np.int64) for r in uwm]

    print(f"training detector...", flush=True)
    t0 = time.time()
    detector, val = train_detector(args.backbone, wm_ids, uwm_ids,
                                    device=args.device, n_epochs=args.n_epochs)
    print(f"  trained in {time.time()-t0:.1f}s  val_metric={val:.4f}", flush=True)

    print(f"scoring uwm baseline...", flush=True)
    uwm_scores = score_texts(detector, args.backbone, [r["text"] for r in uwm],
                              device=args.device)
    p_baseline = float(np.mean(uwm_scores))
    print(f"  p_baseline = {p_baseline:.4f}", flush=True)
    print(f"  d_wm_ceiling = -log(p_baseline) = {-math.log(p_baseline):.3f} nats", flush=True)

    with open(args.pregen_jsonl) as fh:
        pregen = [json.loads(l) for l in fh if l.strip()]
    print(f"loaded {len(pregen)} pregen records", flush=True)

    q_pi = score_texts(detector, args.backbone, [r["text"] for r in pregen],
                        device=args.device, batch_size=32)
    for r, q in zip(pregen, q_pi):
        r["q_pi"] = float(q)
        r["d_wm"] = kl_bernoulli(q, p_baseline)

    print(f"\n{'idx':>3}  {'n_tok':>5}  {'B_gen':>8}  {'q_pi':>6}  {'d_wm':>6}  {'eta':>6}")
    for r in pregen:
        eta = r["d_wm"] / r["B_gen_nats"] if r["B_gen_nats"] > 0 else float("nan")
        print(f"{r['idx']:>3}  {r['n_tokens']:>5}  {r['B_gen_nats']:>8.2f}  "
              f"{r['q_pi']:>6.3f}  {r['d_wm']:>6.3f}  {eta:>6.4f}")

    B = [r["B_gen_nats"] for r in pregen]
    D = [r["d_wm"] for r in pregen]
    r = pearson(B, D)
    etas = [d/b for b, d in zip(B, D) if b > 0]
    mean_eta = float(np.mean(etas)); median_eta = float(np.median(etas)); std_eta = float(np.std(etas))
    print(f"\nPearson(B_gen, d_wm) = {r:+.3f}")
    print(f"mean eta   = {mean_eta:.4f}")
    print(f"median eta = {median_eta:.4f}")
    print(f"std eta    = {std_eta:.4f}")

    print(f"\nCertificate thresholds (need B_gen > B2T/eta):")
    for p in [0.95]:
        for q in [0.5, 0.1, 0.01, 0.001]:
            B2T = kl_bernoulli(p, q)
            ceiling_ok = B2T <= -math.log(p_baseline)
            need = B2T / mean_eta if mean_eta > 0 else float("inf")
            tag = "STRUCTURAL_FAIL" if not ceiling_ok else f"need B_gen >= {need:.0f} nats"
            print(f"  p={p}, q_bar={q:>7.4f}  B2T={B2T:>6.3f}  {tag}")


if __name__ == "__main__":
    main()
