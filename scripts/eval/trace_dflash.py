"""Trace per-proposal details of a DFlash speculative-decoding run.

For a given (target, draft, dataset, sample indices), runs the DFlash
spec-decoding loop and prints one line per verify step showing:
  - draft-proposed tokens (id + decoded string)
  - acceptance length
  - the target model's top-k tokens at the first mismatch position

Only the DFlashDraftModel architecture is supported (its verify is exact-match
on a target posterior sample, which is what makes "mismatch position" a
well-defined concept). DSpark/Eagle3 use rejection sampling and don't fit
this trace shape.

Usage:
    python scripts/eval/trace_dflash.py \
        --target_name_or_path Qwen/Qwen3-1.7B \
        --draft_name_or_path dflash_ckpt/dflash_epoch_5_step_500000/dflash_epoch_5_step_500000 \
        --dataset gsm8k \
        --sample_indices 0,1,2 \
        --top_k 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# Allow running as `python scripts/eval/trace_dflash.py` from repo root
# without installing the package.
_REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
)
from transformers.cache_utils import DynamicCache

from deepspec.data.parser import encode_chat_messages
from deepspec.eval.base_evaluator import (
    load_and_process_dataset,
    resolve_stop_token_ids,
)


def _sample(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature < 1e-5:
        return torch.argmax(logits, dim=-1)
    bsz, seq_len, vocab_size = logits.shape
    logits = (logits / temperature).view(-1, vocab_size)
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).view(bsz, seq_len)


def _extract_context_feature(
    hidden_states: list[torch.Tensor],
    layer_ids: list[int],
) -> torch.Tensor:
    offset = 1
    selected = [hidden_states[layer_id + offset] for layer_id in layer_ids]
    return torch.cat(selected, dim=-1)


@torch.no_grad()
def compute_per_position_metrics(
    draft_logits: torch.Tensor,
    target_logits: torch.Tensor,
    temperature: float,
) -> dict[str, list[float]]:
    """Compute 7 per-position divergence metrics between draft and target.

    Both `draft_logits` and `target_logits` should cover the same set of
    proposal positions (shape [B, P, V]). They're softmaxed with the same
    temperature used at sampling time, so the metrics reflect the actual
    verify-time distributions rather than a temperature-free idealization.
    """
    T = max(float(temperature), 1e-8)
    q = torch.softmax(draft_logits / T, dim=-1).squeeze(0)  # [P, V]
    p = torch.softmax(target_logits / T, dim=-1).squeeze(0)

    eps = 1e-12
    p_safe = p.clamp_min(eps)
    q_safe = q.clamp_min(eps)

    p_dot_q = (p * q).sum(-1)                                # Σ p·q
    p_min_q = torch.minimum(p, q).sum(-1)                    # Σ min(p, q)
    top1_agree = (p.argmax(-1) == q.argmax(-1)).float()
    target_top1_idx = p.argmax(-1, keepdim=True)
    target_top1_in_q = q.gather(-1, target_top1_idx).squeeze(-1)
    target_top1_prob = p.max(-1).values
    draft_top1_prob = q.max(-1).values
    kl_reverse = (p * (p_safe.log() - q_safe.log())).sum(-1)  # KL(p‖q)
    kl_forward = (q * (q_safe.log() - p_safe.log())).sum(-1)  # KL(q‖p)

    return {
        "p_dot_q": p_dot_q.tolist(),
        "p_min_q": p_min_q.tolist(),
        "top1_agree": top1_agree.tolist(),
        "target_top1_in_q": target_top1_in_q.tolist(),
        "target_top1_prob": target_top1_prob.tolist(),
        "draft_top1_prob": draft_top1_prob.tolist(),
        "kl_reverse": kl_reverse.tolist(),
        "kl_forward": kl_forward.tolist(),
    }


def summarize_metrics(per_pos: dict[str, list[float]]) -> dict[str, float]:
    """Mean / min / max of each metric across positions (for compact human output)."""
    import statistics
    out = {}
    for key, vals in per_pos.items():
        if not vals:
            continue
        out[f"{key}_mean"] = sum(vals) / len(vals)
        out[f"{key}_min"] = min(vals)
        out[f"{key}_max"] = max(vals)
    return out


def bucket_metrics(
    per_pos: dict[str, list[float]],
    accept_len: int,
    proposal_len: int,
) -> dict[str, dict[str, Any]]:
    """Group per-position metrics into accepted / mismatch / trailing buckets.

    For each bucket returns the position count `n` and per-metric mean over
    positions in that bucket. Empty buckets keep `n=0` and `*_mean=None`.

      accepted : positions 0..accept_len-1 (draft tokens that matched target sample)
      mismatch : position accept_len (first rejected; absent when all accepted)
      trailing : positions accept_len+1..proposal_len-1 (ignored at runtime but
                 still computed for diagnostics)
    """
    metric_keys = list(per_pos.keys())
    out = {
        name: {"n": 0, **{f"{m}_mean": None for m in metric_keys}}
        for name in ("accepted", "mismatch", "trailing")
    }
    for pos in range(proposal_len):
        if pos < accept_len:
            bucket = "accepted"
        elif pos == accept_len:
            bucket = "mismatch"
        else:
            bucket = "trailing"
        out[bucket]["n"] += 1
        for m in metric_keys:
            key = f"{m}_mean"
            cur = out[bucket][key]
            out[bucket][key] = per_pos[m][pos] if cur is None else cur + per_pos[m][pos]
    for name, b in out.items():
        if b["n"] > 0:
            for m in metric_keys:
                key = f"{m}_mean"
                if b[key] is not None:
                    b[key] /= b["n"]
    return out


def parse_indices(spec: str) -> list[int]:
    """Parse "0", "0,1,2", "0-4", or "0-2,5,7-9" into a sorted unique list."""
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    return sorted(out)


def decode_token(tokenizer, token_id: int) -> str:
    s = tokenizer.decode([token_id])
    return s.replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")


def format_proposal_line(
    *,
    sample_idx: int,
    step: int,
    block_size: int,
    draft_token_ids: list[int],
    acceptance_length: int,
    mismatch_token_id: int | None,
    target_topk: list[tuple[int, float]],
    tokenizer,
    stop_hit: bool,
    per_pos_metrics: dict[str, list[float]] | None = None,
) -> str:
    """One-line human-readable trace per proposal, with optional metrics summary."""
    proposal_len = block_size - 1
    draft_repr = "[" + ", ".join(
        f"{tid}:'{decode_token(tokenizer, tid)}'" for tid in draft_token_ids
    ) + "]"
    if acceptance_length >= proposal_len:
        mismatch_repr = "all_accepted"
    else:
        mis_str = (
            f"{mismatch_token_id}:'{decode_token(tokenizer, mismatch_token_id)}'"
            if mismatch_token_id is not None
            else "-"
        )
        topk_str = "[" + ", ".join(
            f"({tid}:'{decode_token(tokenizer, tid)}', {p:.4f})"
            for tid, p in target_topk
        ) + "]"
        mismatch_repr = f"pos={acceptance_length} draft={mis_str} target_topk={topk_str}"
    stop_tag = " <STOP>" if stop_hit else ""

    main_line = (
        f"[sample={sample_idx} step={step}] "
        f"accept={acceptance_length}/{proposal_len}{stop_tag} "
        f"draft={draft_repr} "
        f"mismatch: {mismatch_repr}"
    )

    if per_pos_metrics is None:
        return main_line

    summary = summarize_metrics(per_pos_metrics)
    # Compact summary: mean of each metric, plus extremes for the "story" metrics.
    metrics_line = (
        f"  per-pos mean: "
        f"p_dot_q={summary['p_dot_q_mean']:.3f} "
        f"p_min_q={summary['p_min_q_mean']:.3f} "
        f"top1_agree={summary['top1_agree_mean']:.2f} "
        f"tgt_top1_in_q={summary['target_top1_in_q_mean']:.3f} "
        f"tgt_top1_prob={summary['target_top1_prob_mean']:.3f} "
        f"draft_top1_prob={summary['draft_top1_prob_mean']:.3f} "
        f"KL_rev={summary['kl_reverse_mean']:.3f} "
        f"KL_fwd={summary['kl_forward_mean']:.3f}"
    )
    extreme_line = (
        f"  per-pos worst: "
        f"p_dot_q[min]={summary['p_dot_q_min']:.3f} "
        f"KL_rev[max]={summary['kl_reverse_max']:.3f} "
        f"KL_fwd[max]={summary['kl_forward_max']:.3f}"
    )

    buckets = bucket_metrics(per_pos_metrics, acceptance_length, proposal_len)
    bucket_lines = []
    for name in ("accepted", "mismatch", "trailing"):
        b = buckets[name]
        if b["n"] == 0:
            continue
        bucket_lines.append(
            f"  {name:<9}[n={b['n']:<3}]: "
            f"p_dot_q={b['p_dot_q_mean']:.3f} "
            f"p_min_q={b['p_min_q_mean']:.3f} "
            f"top1_agree={b['top1_agree_mean']:.2f} "
            f"tgt_top1={b['target_top1_prob_mean']:.3f} "
            f"draft_top1={b['draft_top1_prob_mean']:.3f} "
            f"KL_rev={b['kl_reverse_mean']:.3f} "
            f"KL_fwd={b['kl_forward_mean']:.3f}"
        )

    return "\n".join([main_line, metrics_line, extreme_line, *bucket_lines])


def trace_one_sample(
    *,
    target_model,
    draft_model,
    tokenizer,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    stop_token_ids: list[int] | None,
    sample_idx: int,
    block_size: int,
    output_format: str,
    out_stream,
) -> None:
    """Run the DFlash spec-decoding loop, emitting one trace line per proposal."""
    device = next(target_model.parameters()).device
    input_ids = input_ids.to(device)
    num_input_tokens = input_ids.shape[1]
    max_length = num_input_tokens + max_new_tokens

    output_ids = torch.full(
        (1, max_length + block_size),
        draft_model.mask_token_id,
        dtype=torch.long,
        device=device,
    )
    position_ids = torch.arange(output_ids.shape[1], device=device).unsqueeze(0)

    past_kv_target = DynamicCache()
    past_kv_draft = DynamicCache()

    prefill = target_model(
        input_ids,
        position_ids=position_ids[:, :num_input_tokens],
        past_key_values=past_kv_target,
        use_cache=True,
        logits_to_keep=1,
        output_hidden_states=True,
    )
    output_ids[:, :num_input_tokens] = input_ids
    output_ids[:, num_input_tokens : num_input_tokens + 1] = _sample(
        prefill.logits, temperature
    )
    target_hidden = _extract_context_feature(
        prefill.hidden_states, draft_model.target_layer_ids
    )

    proposal_len = block_size - 1
    start = num_input_tokens
    step = 0

    while start < max_length:
        block_output_ids = output_ids[:, start : start + block_size].clone()
        block_position_ids = position_ids[:, start : start + block_size]
        noise_embedding = target_model.model.embed_tokens(block_output_ids)
        draft_hidden = draft_model(
            target_hidden=target_hidden,
            noise_embedding=noise_embedding,
            position_ids=position_ids[
                :,
                past_kv_draft.get_seq_length() : start + block_size,
            ],
            past_key_values=past_kv_draft,
            use_cache=True,
            is_causal=False,
        )[:, -block_size + 1 :, :]
        draft_logits = target_model.lm_head(draft_hidden)
        past_kv_draft.crop(start)
        block_output_ids[:, 1:] = _sample(draft_logits, temperature)

        verify = target_model(
            block_output_ids,
            position_ids=block_position_ids,
            past_key_values=past_kv_target,
            use_cache=True,
            output_hidden_states=True,
        )
        posterior = _sample(verify.logits, temperature)
        match_mask = block_output_ids[:, 1:] == posterior[:, :-1]
        acceptance_length = int(
            match_mask.cumprod(dim=1).sum(dim=1)[0].item()
        )

        # Per-position divergence between draft and target distributions.
        # Both logits cover the 15 draft-proposed positions (block[1..15]):
        #   draft_logits[j]    : draft's prediction for block[j+1]
        #   verify.logits[j-1] : target's prediction for block[j] given block[:j]
        # The [j-1] vs [j+1] offset cancels because we slice verify.logits[:, :-1, :]
        # to length proposal_len, so position j in both tensors refers to block[j+1].
        per_pos_metrics = compute_per_position_metrics(
            draft_logits=draft_logits,
            target_logits=verify.logits[:, :-1, :],
            temperature=temperature,
        )

        # First mismatch position (only meaningful when acceptance < proposal_len).
        if acceptance_length < proposal_len:
            mis_pos = acceptance_length
            mismatch_token_id = int(block_output_ids[0, mis_pos + 1].item())
            target_logits_at_mis = verify.logits[0, mis_pos, :]
            target_probs = torch.softmax(
                target_logits_at_mis / max(temperature, 1e-8), dim=-1
            )
            topk_vals, topk_ids = torch.topk(target_probs, k=top_k)
            target_topk = [
                (int(tid), float(p))
                for tid, p in zip(topk_ids.tolist(), topk_vals.tolist())
            ]
        else:
            mismatch_token_id = None
            target_topk = []

        output_ids[:, start : start + acceptance_length + 1] = block_output_ids[
            :, : acceptance_length + 1
        ]
        output_ids[:, start + acceptance_length + 1] = posterior[
            :, acceptance_length
        ]
        start += acceptance_length + 1
        past_kv_target.crop(start)
        target_hidden = _extract_context_feature(
            verify.hidden_states, draft_model.target_layer_ids
        )[:, : acceptance_length + 1, :]

        draft_token_ids = block_output_ids[0, 1:].tolist()

        stop_hit = False
        if stop_token_ids is not None and any(
            int(t) in stop_token_ids
            for t in output_ids[0, num_input_tokens:start].tolist()
        ):
            stop_hit = True

        if output_format == "jsonl":
            record: dict[str, Any] = {
                "sample": sample_idx,
                "step": step,
                "accept_len": acceptance_length,
                "proposal_len": proposal_len,
                "draft_tokens": [
                    {"id": int(t), "str": decode_token(tokenizer, int(t))}
                    for t in draft_token_ids
                ],
                "mismatch_pos": (
                    acceptance_length
                    if acceptance_length < proposal_len
                    else None
                ),
                "target_topk_at_mismatch": [
                    {"id": tid, "str": decode_token(tokenizer, tid), "prob": p}
                    for tid, p in target_topk
                ],
                "per_position": per_pos_metrics,
                "buckets": bucket_metrics(
                    per_pos_metrics, acceptance_length, proposal_len
                ),
                "stop": stop_hit,
            }
            print(json.dumps(record, ensure_ascii=False), file=out_stream)
        else:
            line = format_proposal_line(
                sample_idx=sample_idx,
                step=step,
                block_size=block_size,
                draft_token_ids=draft_token_ids,
                acceptance_length=acceptance_length,
                mismatch_token_id=mismatch_token_id,
                target_topk=target_topk,
                tokenizer=tokenizer,
                stop_hit=stop_hit,
                per_pos_metrics=per_pos_metrics,
            )
            print(line, file=out_stream)

        step += 1
        if stop_hit:
            break


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--target_name_or_path", type=str, required=True)
    parser.add_argument("--draft_name_or_path", type=str, required=True)
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Dataset name (matches eval_datasets/<name>.jsonl).",
    )
    parser.add_argument(
        "--sample_indices",
        type=str,
        required=True,
        help='Indices into the dataset, e.g. "0", "0,1,2", "0-4", "0-2,5".',
    )
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument(
        "--max_new_tokens", type=int, default=256,
        help="Per-sample generation budget (smaller = faster trace).",
    )
    parser.add_argument(
        "--temperature", type=float, default=1.0,
        help="Verify/draft sampling temperature. Use 0 for greedy verify.",
    )
    parser.add_argument(
        "--format", choices=["human", "jsonl"], default="human",
        help="Output format. 'jsonl' is one JSON object per proposal.",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Write to file instead of stdout.",
    )
    parser.add_argument(
        "--dataset_root", type=str, default="./eval_datasets",
    )
    args = parser.parse_args()

    out_stream = open(args.output, "w") if args.output else sys.stdout

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    print(f"# Loading target: {args.target_name_or_path}", file=sys.stderr)
    target_model = AutoModelForCausalLM.from_pretrained(
        args.target_name_or_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device).eval()

    print(f"# Loading draft: {args.draft_name_or_path}", file=sys.stderr)
    draft_config = AutoConfig.from_pretrained(
        args.draft_name_or_path, trust_remote_code=True,
    )
    if draft_config.architectures != ["DFlashDraftModel"]:
        raise SystemExit(
            f"This script only supports DFlashDraftModel, got "
            f"{draft_config.architectures}. DSpark/Eagle3 use rejection "
            f"sampling and don't have a clean 'mismatch position' concept."
        )
    draft_model = AutoModel.from_pretrained(
        args.draft_name_or_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(device).eval()
    draft_model.target_layer_ids = [
        int(x) for x in draft_model.target_layer_ids
    ]
    block_size = int(draft_model.config.block_size)

    tokenizer = AutoTokenizer.from_pretrained(args.target_name_or_path)
    stop_token_ids = resolve_stop_token_ids(target_model, tokenizer)

    indices = parse_indices(args.sample_indices)
    dataset = load_and_process_dataset(args.dataset, args.dataset_root)
    for idx in indices:
        if idx < 0 or idx >= len(dataset):
            print(
                f"# skip sample {idx}: out of range (dataset size = {len(dataset)})",
                file=sys.stderr,
            )
            continue
        record = dataset[idx]
        messages = [{"role": "user", "content": record["turns"][0]}]
        input_ids = encode_chat_messages(
            tokenizer,
            messages,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        print(
            f"# sample={idx} prompt_tokens={input_ids.shape[1]}",
            file=sys.stderr,
        )
        with torch.inference_mode():
            trace_one_sample(
                target_model=target_model,
                draft_model=draft_model,
                tokenizer=tokenizer,
                input_ids=input_ids,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                stop_token_ids=stop_token_ids,
                sample_idx=idx,
                block_size=block_size,
                output_format=args.format,
                out_stream=out_stream,
            )

    if args.output:
        out_stream.close()


if __name__ == "__main__":
    main()
