#!/usr/bin/env python3
"""
Pre-generation watermark certificate. Captures per-token KL(P_w || P) during
SynthID generation, sums to B_gen (watermark information budget in nats), and
emits a per-generation JSONL with everything needed for downstream certification.

No paraphrase generation required. Run at generation time.

Input JSONL (one record per line):
    {"prompt": "<prompt text>"}   (or fields "text" / "src" also accepted)

Output JSONL (one record per input prompt):
    {
      "idx": ..., "prompt": ..., "text": "<generation>",
      "token_ids": [...],
      "n_tokens": ..., "B_gen_nats": ..., "B_gen_committed": ...,
      "n_committed": ..., "frac_committed": ...,
      "mean_kl_per_token": ..., "max_kl_per_token": ..., "mean_H_per_token": ...,
      "per_token_kl": [...], "per_token_H": [...]
    }

Usage:
    python pregeneration_certificate.py \\
        --backbone google/gemma-2b \\
        --prompts-jsonl prompts.jsonl \\
        --out-jsonl certificates.jsonl \\
        --n 40 --max-new-tokens 256
"""
import argparse
import json
import sys
import time

import numpy as np
import torch
from transformers import AutoTokenizer

from synthid_text.synthid_mixin import (
    SynthIDGPT2LMHeadModel,
    SynthIDGemmaForCausalLM,
    DEFAULT_WATERMARKING_CONFIG,
)


_TELEMETRY = []


def _reset_telemetry():
    _TELEMETRY.clear()


def _patch_processor_for_capture(processor, temperature):
    original = processor.watermarked_call

    def wrapped(input_ids, scores):
        ret = original(input_ids, scores)
        wm_scores_topk, top_k_indices, base_scores_topk = ret
        P = torch.softmax(base_scores_topk.float() / max(temperature, 1e-6), dim=-1)
        P_w = torch.softmax(wm_scores_topk.float() / max(temperature, 1e-6), dim=-1)
        eps = 1e-12
        kl = (P_w * (torch.log(P_w + eps) - torch.log(P + eps))).sum(dim=-1)
        H_P = -(P * torch.log(P + eps)).sum(dim=-1)
        H_Pw = -(P_w * torch.log(P_w + eps)).sum(dim=-1)
        _TELEMETRY.append({
            "kl_wm_to_base": kl.detach().float().cpu().numpy().tolist(),
            "H_P": H_P.detach().float().cpu().numpy().tolist(),
            "H_Pw": H_Pw.detach().float().cpu().numpy().tolist(),
        })
        return ret

    processor.watermarked_call = wrapped
    return original


def load_wm_model(backbone, device):
    if "gemma" in backbone.lower():
        cls = SynthIDGemmaForCausalLM
    elif "gpt2" in backbone.lower():
        cls = SynthIDGPT2LMHeadModel
    else:
        sys.exit(f"no SynthID mixin for {backbone}")
    model = cls.from_pretrained(backbone, torch_dtype=torch.bfloat16, device_map=device)
    model.eval()
    return model


def generate_and_capture(model, tok, prompt, max_new_tokens, temperature, top_k, seed, device):
    _reset_telemetry()
    torch.manual_seed(int(seed))
    ids = tok(prompt, return_tensors="pt", truncation=True, max_length=256).to(device)

    from synthid_text import logits_processing as _lp
    proc = _lp.SynthIDLogitsProcessor(
        ngram_len=int(DEFAULT_WATERMARKING_CONFIG["ngram_len"]),
        keys=list(DEFAULT_WATERMARKING_CONFIG["keys"]),
        sampling_table_size=int(DEFAULT_WATERMARKING_CONFIG["sampling_table_size"]),
        sampling_table_seed=int(DEFAULT_WATERMARKING_CONFIG["sampling_table_seed"]),
        context_history_size=int(DEFAULT_WATERMARKING_CONFIG["context_history_size"]),
        temperature=float(temperature), top_k=int(top_k), device=torch.device(device),
    )
    _patch_processor_for_capture(proc, temperature=temperature)

    original_construct = model._construct_warper_list

    def _patched_construct(extra_params):
        from transformers import LogitsProcessorList
        wl = LogitsProcessorList()
        wl.append(proc)
        return wl

    model._construct_warper_list = _patched_construct
    try:
        with torch.no_grad():
            out = model.generate(
                **ids, max_new_tokens=max_new_tokens, do_sample=True,
                temperature=temperature, top_k=top_k,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
                eos_token_id=tok.eos_token_id,
            )
    finally:
        model._construct_warper_list = original_construct

    gen = out[0, ids["input_ids"].shape[1] :].detach().cpu().numpy().tolist()
    text = tok.decode(gen, skip_special_tokens=True)
    return text, gen, list(_TELEMETRY)


def summarise(per_token, committed_threshold=0.5):
    kl = np.array([t["kl_wm_to_base"][0] for t in per_token]) if per_token else np.array([])
    H = np.array([t["H_P"][0] for t in per_token]) if per_token else np.array([])
    committed = H < committed_threshold
    return {
        "n_tokens": int(kl.size),
        "B_gen_nats": float(kl.sum()),
        "mean_kl_per_token": float(kl.mean()) if kl.size else 0.0,
        "max_kl_per_token": float(kl.max()) if kl.size else 0.0,
        "mean_H_per_token": float(H.mean()) if H.size else 0.0,
        "n_committed": int(committed.sum()),
        "frac_committed": float(committed.mean()) if kl.size else 0.0,
        "B_gen_committed": float(kl[committed].sum()) if kl.size else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="google/gemma-2b")
    ap.add_argument("--prompts-jsonl", required=True, help="JSONL with 'prompt' field per line")
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--committed-threshold", type=float, default=0.5,
                    help="entropy (nats) below which a token is 'committed'")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.backbone, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    print(f"loading {args.backbone}...", flush=True)
    model = load_wm_model(args.backbone, args.device)

    prompts = []
    with open(args.prompts_jsonl) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            prompts.append(r.get("prompt") or r.get("text") or r.get("src"))
    prompts = prompts[: args.n]
    print(f"certifying {len(prompts)} generations", flush=True)

    t0 = time.time()
    with open(args.out_jsonl, "w") as fh:
        for i, p in enumerate(prompts):
            text, gen_ids, per_token = generate_and_capture(
                model, tok, p, args.max_new_tokens, args.temperature, args.top_k,
                seed=100 + i, device=args.device,
            )
            summary = summarise(per_token, args.committed_threshold)
            record = {
                "idx": i, "prompt": p, "text": text, "token_ids": gen_ids,
                **summary,
                "per_token_kl": [t["kl_wm_to_base"][0] for t in per_token],
                "per_token_H": [t["H_P"][0] for t in per_token],
            }
            fh.write(json.dumps(record) + "\n")
            fh.flush()
            print(
                f"  [{i+1}/{len(prompts)}] n={summary['n_tokens']} "
                f"B_gen={summary['B_gen_nats']:.2f} "
                f"frac_commit={summary['frac_committed']:.2f}",
                flush=True,
            )

    print(f"done in {time.time()-t0:.0f}s; wrote {args.out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
