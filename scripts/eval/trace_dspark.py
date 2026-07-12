"""Trace per-proposal details of a DSpark speculative-decoding run.

Mirrors trace_dflash.py but for the Qwen3DSparkModel / Gemma4DSparkModel
architectures. DSpark uses rejection sampling rather than exact-match verify,
so "mismatch position" becomes "first rejected position" — a probabilistic
per-token decision rather than a global block match.

Each verify step emits one record showing:
  - draft-proposed tokens (id + decoded string)
  - accepted length (via rejection sampling on target probabilities)
  - the target model's top-k tokens at the first rejected position
  - 7 per-position divergence metrics between draft and target distributions
  - per-bucket (accepted / rejected / trailing) metric summaries

Usage:
    python scripts/eval/trace_dspark.py \\
        --target_name_or_path Qwen/Qwen3-4B \\
        --draft_name_or_path dspark_official_ckpt \\
        --dataset gsm8k \\
        --sample_indices 0 \\
        --top_k 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

# Allow running as `python scripts/eval/trace_dspark.py` from repo root
# without installing the package.
_REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from deepspec.data.parser import encode_chat_messages
from deepspec.eval.base_evaluator import (
    load_and_process_dataset,
    resolve_stop_token_ids,
    verify_draft_tokens,
)
from deepspec.eval.dspark.draft_ops import (
    build_dspark_proposal,
    forward_dspark_draft_block,
)
from deepspec.modeling.dspark.common import extract_context_feature
from deepspec.modeling.dspark.gemma4 import Gemma4DSparkModel
from deepspec.modeling.dspark.qwen3 import Qwen3DSparkModel
from deepspec.utils.sampling import logits_to_probs, sample_from_probs


DRAFT_CLS_BY_ARCH = {
    "Qwen3DSparkModel": Qwen3DSparkModel,
    "Gemma4DSparkModel": Gemma4DSparkModel,
}


def _sample_first_token(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Sample the first post-prefill token, matching BaseEvaluator's behavior."""
    if temperature < 1e-5:
        return logits.argmax(dim=-1)
    probs = logits_to_probs(logits, float(temperature))
    return sample_from_probs(probs)


@torch.no_grad()
def compute_per_position_metrics(
    draft_probs: torch.Tensor,    # [P, V]
    target_probs: torch.Tensor,   # [P, V]
) -> dict[str, list[float]]:
    """7 per-position divergence metrics between draft (q) and target (p).

    Same metric set as trace_dflash.py so the two scripts' outputs are
    directly comparable. Inputs here are pre-softmaxed distributions:
    DSpark's build_dspark_proposal already applies temperature softmax via
    logits_to_probs, and verify_draft_tokens returns target_probs the same way.
    """
    p = target_probs
    q = draft_probs
    eps = 1e-12
    p_safe = p.clamp_min(eps)
    q_safe = q.clamp_min(eps)

    p_dot_q = (p * q).sum(-1)
    p_min_q = torch.minimum(p, q).sum(-1)
    top1_agree = (p.argmax(-1) == q.argmax(-1)).float()
    target_top1_idx = p.argmax(-1, keepdim=True)
    target_top1_in_q = q.gather(-1, target_top1_idx).squeeze(-1)
    target_top1_prob = p.max(-1).values
    draft_top1_prob = q.max(-1).values
    kl_reverse = (p * (p_safe.log() - q_safe.log())).sum(-1)
    kl_forward = (q * (q_safe.log() - p_safe.log())).sum(-1)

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
    accepted_count: int,
    proposal_len: int,
) -> dict[str, dict[str, Any]]:
    """Group per-position metrics into accepted / rejected / trailing buckets.

    For DSpark, buckets are defined by the rejection-sampling outcome:
      accepted : positions 0..accepted_count-1 (draft tokens that were accepted)
      rejected : position accepted_count (first rejection; absent when all accepted)
      trailing : positions accepted_count+1..proposal_len-1 (proposed but unused)
    """
    metric_keys = list(per_pos.keys())
    out = {
        name: {"n": 0, **{f"{m}_mean": None for m in metric_keys}}
        for name in ("accepted", "rejected", "trailing")
    }
    for pos in range(proposal_len):
        if pos < accepted_count:
            bucket = "accepted"
        elif pos == accepted_count:
            bucket = "rejected"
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
    accepted_count: int,
    rejected_token_id: int | None,
    target_topk: list[tuple[int, float]],
    tokenizer,
    stop_hit: bool,
    per_pos_metrics: dict[str, list[float]] | None = None,
) -> str:
    proposal_len = block_size
    draft_repr = "[" + ", ".join(
        f"{tid}:'{decode_token(tokenizer, tid)}'" for tid in draft_token_ids
    ) + "]"
    if accepted_count >= proposal_len:
        reject_repr = "all_accepted"
    else:
        rej_str = (
            f"{rejected_token_id}:'{decode_token(tokenizer, rejected_token_id)}'"
            if rejected_token_id is not None
            else "-"
        )
        topk_str = "[" + ", ".join(
            f"({tid}:'{decode_token(tokenizer, tid)}', {p:.4f})"
            for tid, p in target_topk
        ) + "]"
        reject_repr = f"pos={accepted_count} draft={rej_str} target_topk={topk_str}"
    stop_tag = " <STOP>" if stop_hit else ""

    main_line = (
        f"[sample={sample_idx} step={step}] "
        f"accept={accepted_count}/{proposal_len}{stop_tag} "
        f"draft={draft_repr} "
        f"rejected: {reject_repr}"
    )

    if per_pos_metrics is None:
        return main_line

    summary = summarize_metrics(per_pos_metrics)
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

    buckets = bucket_metrics(per_pos_metrics, accepted_count, proposal_len)
    bucket_lines = []
    for name in ("accepted", "rejected", "trailing"):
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
    confidence_threshold: float,
    stop_token_ids: list[int] | None,
    sample_idx: int,
    block_size: int,
    output_format: str,
    out_stream,
) -> None:
    """Run the DSpark spec-decoding loop, emitting one trace per proposal."""
    device = next(target_model.parameters()).device
    input_ids = input_ids.to(device)
    num_input_tokens = input_ids.shape[1]
    max_length = num_input_tokens + max_new_tokens

    # +2 to leave room for the anchor + a full block of draft tokens at the tail.
    output_ids = torch.empty(
        (1, max_length + block_size + 2),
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
    output_ids[:, num_input_tokens : num_input_tokens + 1] = _sample_first_token(
        prefill.logits[:, -1:, :], temperature
    )
    target_hidden = extract_context_feature(
        prefill.hidden_states, draft_model.target_layer_ids
    )

    start = num_input_tokens
    step = 0

    while start < max_length:
        draft_input_ids = torch.full(
            (1, block_size),
            int(draft_model.mask_token_id),
            dtype=torch.long,
            device=device,
        )
        draft_input_ids[:, 0] = output_ids[:, start]
        block_hidden = forward_dspark_draft_block(
            draft_model,
            draft_input_ids=draft_input_ids,
            position_ids=position_ids,
            past_key_values_draft=past_kv_draft,
            target_hidden_states=target_hidden,
            start=start,
            block_size=block_size,
        )
        proposal = build_dspark_proposal(
            draft_model,
            draft_input_ids=draft_input_ids,
            block_hidden=block_hidden,
            block_size=block_size,
            temperature=temperature,
            confidence_threshold=confidence_threshold,
        )

        if proposal.draft_token_count == 0:
            # Confidence head stopped at position 0; nothing to verify this round.
            # Advance by one target token and continue.
            single_input = output_ids[:, start : start + 1]
            single_out = target_model(
                single_input,
                position_ids=position_ids[:, start : start + 1],
                past_key_values=past_kv_target,
                use_cache=True,
                output_hidden_states=True,
            )
            next_tok = _sample_first_token(single_out.logits, temperature)
            output_ids[:, start + 1] = next_tok[:, 0]
            start += 1
            past_kv_target.crop(start)
            target_hidden = extract_context_feature(
                single_out.hidden_states, draft_model.target_layer_ids
            )
            if output_format == "jsonl":
                print(json.dumps({
                    "sample": sample_idx, "step": step,
                    "skipped": "confidence_head_zero_length_proposal",
                }, ensure_ascii=False), file=out_stream)
            step += 1
            continue

        verification = verify_draft_tokens(
            target_model=target_model,
            proposal=proposal,
            position_ids=position_ids,
            start=start,
            past_key_values_target=past_kv_target,
            temperature=temperature,
            max_proposal_tokens=block_size,
            current_token_ids=output_ids[:, start : start + 1],
            stop_token_ids=stop_token_ids,
        )

        P = int(proposal.draft_token_count)
        draft_probs_P = proposal.draft_probs[:, :P, :].squeeze(0)          # [P, V]
        target_probs_P = verification.target_probs[:, :P, :].squeeze(0)    # [P, V]
        per_pos_metrics = compute_per_position_metrics(
            draft_probs=draft_probs_P,
            target_probs=target_probs_P,
        )

        accepted_count = int(verification.accepted_draft_tokens)
        proposed_token_ids = proposal.verify_input_ids[0, 1:].tolist()

        if accepted_count < P:
            rejected_token_id = int(proposal.verify_input_ids[0, accepted_count + 1].item())
            target_probs_at_rej = verification.target_probs[0, accepted_count, :]
            topk_vals, topk_ids = torch.topk(target_probs_at_rej, k=top_k)
            target_topk = [
                (int(tid), float(p))
                for tid, p in zip(topk_ids.tolist(), topk_vals.tolist())
            ]
        else:
            rejected_token_id = None
            target_topk = []

        committed = verification.committed_tokens  # [1, accepted_count+1]: [accepted_draft..., next_token]
        committed_len = int(committed.shape[1])
        # Match BaseEvaluator.generate_decoding_sample's output_ids update: write
        # verify_input_ids[:, :accept+1] (which includes the anchor at position 0)
        # followed by next_token at position accept+1. Without this, the slot at
        # start+accept+1 stays uninitialized (torch.empty) and the next proposal
        # reads garbage as its anchor.
        output_ids[:, start : start + accepted_count + 1] = proposal.verify_input_ids[
            :, : accepted_count + 1
        ]
        output_ids[:, start + accepted_count + 1] = verification.next_token
        start += committed_len  # = accepted_count + 1
        past_kv_target.crop(start)
        target_hidden = extract_context_feature(
            verification.target_output.hidden_states,
            draft_model.target_layer_ids,
        )[:, : accepted_count + 1, :]

        stop_hit = bool(verification.terminated_by_stop_token)
        if not stop_hit and stop_token_ids is not None:
            new_tokens = output_ids[0, num_input_tokens:start].tolist()
            stop_hit = any(int(t) in stop_token_ids for t in new_tokens)

        if output_format == "jsonl":
            record: dict[str, Any] = {
                "sample": sample_idx,
                "step": step,
                "accept_len": accepted_count,
                "proposal_len": P,
                "draft_tokens": [
                    {"id": int(t), "str": decode_token(tokenizer, int(t))}
                    for t in proposed_token_ids
                ],
                "rejected_pos": (accepted_count if accepted_count < P else None),
                "target_topk_at_rejected": [
                    {"id": tid, "str": decode_token(tokenizer, tid), "prob": p}
                    for tid, p in target_topk
                ],
                "per_position": per_pos_metrics,
                "buckets": bucket_metrics(per_pos_metrics, accepted_count, P),
                "stop": stop_hit,
            }
            print(json.dumps(record, ensure_ascii=False), file=out_stream)
        else:
            line = format_proposal_line(
                sample_idx=sample_idx,
                step=step,
                block_size=block_size,
                draft_token_ids=proposed_token_ids,
                accepted_count=accepted_count,
                rejected_token_id=rejected_token_id,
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
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--sample_indices", type=str, required=True)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--confidence_threshold", type=float, default=0.0,
        help="Draft confidence-head early-stop threshold (0 = no early stop).",
    )
    parser.add_argument("--format", choices=["human", "jsonl"], default="human")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--dataset_root", type=str, default="./eval_datasets")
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
    from transformers import AutoConfig
    draft_config = AutoConfig.from_pretrained(
        args.draft_name_or_path, trust_remote_code=True,
    )
    arch = draft_config.architectures[0] if draft_config.architectures else None
    if arch not in DRAFT_CLS_BY_ARCH:
        raise SystemExit(
            f"This script only supports {list(DRAFT_CLS_BY_ARCH)}, got "
            f"{draft_config.architectures}."
        )
    draft_model = DRAFT_CLS_BY_ARCH[arch].from_pretrained(
        args.draft_name_or_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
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
            print(f"# skip sample {idx}: out of range", file=sys.stderr)
            continue
        record = dataset[idx]
        messages = [{"role": "user", "content": record["turns"][0]}]
        input_ids = encode_chat_messages(
            tokenizer, messages,
            add_generation_prompt=True, enable_thinking=False,
        )
        print(f"# sample={idx} prompt_tokens={input_ids.shape[1]}", file=sys.stderr)
        with torch.inference_mode():
            trace_one_sample(
                target_model=target_model,
                draft_model=draft_model,
                tokenizer=tokenizer,
                input_ids=input_ids,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                confidence_threshold=args.confidence_threshold,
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
