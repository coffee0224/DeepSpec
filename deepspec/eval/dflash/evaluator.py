from __future__ import annotations

from types import SimpleNamespace

import torch
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from deepspec.eval.base_evaluator import BaseEvaluator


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


class DFlashEvaluator(BaseEvaluator):
    """Evaluator for DFlash draft checkpoints.

    The DFlash spec-decoding loop interleaves target hidden-state extraction
    with draft forward passes (see ``dflash.py`` shipped with the ckpt), and
    does not fit ``BaseEvaluator.generate_decoding_sample``'s propose/verify
    closure contract. We inline the loop here, reusing ``BaseEvaluator``'s
    dataset / metrics / distributed machinery, and only adapt
    ``generate_one_sample`` to return the SimpleNamespace fields that
    ``allreduce_response_metrics`` consumes.
    """

    def __init__(self, local_rank: int, args):
        super().__init__(local_rank, args)
        block_size = int(self.draft_model.config.block_size)
        assert block_size >= 2, f"block_size must be >= 2, got {block_size}"
        self.block_size = block_size

    @property
    def max_proposal_tokens(self) -> int:
        # Block slot 0 is the anchor token accepted in the previous step;
        # only the remaining block_size-1 positions are draft proposals.
        return self.block_size - 1

    def build_models(self):
        target_model = AutoModelForCausalLM.from_pretrained(
            self.args.target_name_or_path,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(device=self.device).eval()

        draft_config = AutoConfig.from_pretrained(
            self.args.draft_name_or_path,
            trust_remote_code=True,
        )
        assert draft_config.architectures == ["DFlashDraftModel"], (
            f"Unexpected draft architectures: {draft_config.architectures}"
        )
        draft_model = AutoModel.from_pretrained(
            self.args.draft_name_or_path,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=True,
        ).to(self.device).eval()
        draft_model.target_layer_ids = [
            int(x) for x in draft_model.target_layer_ids
        ]

        tokenizer = AutoTokenizer.from_pretrained(self.args.target_name_or_path)
        return target_model, draft_model, tokenizer

    @torch.inference_mode()
    def generate_one_sample(
        self,
        *,
        input_ids: torch.Tensor,
        stop_token_ids: list[int] | None,
    ) -> SimpleNamespace:
        target = self.target_model
        draft = self.draft_model
        block_size = self.block_size
        max_new_tokens = int(self.args.max_new_tokens)
        temperature = float(self.args.temperature)

        num_input_tokens = input_ids.shape[1]
        max_length = num_input_tokens + max_new_tokens
        device = input_ids.device

        output_ids = torch.full(
            (1, max_length + block_size),
            draft.mask_token_id,
            dtype=torch.long,
            device=device,
        )
        position_ids = torch.arange(output_ids.shape[1], device=device).unsqueeze(0)

        past_kv_target = DynamicCache()
        past_kv_draft = DynamicCache()

        # Prefill target; sample first token and grab context hidden states.
        prefill = target(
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
            prefill.hidden_states, draft.target_layer_ids
        )

        acceptance_lengths: list[int] = []
        proposal_lengths: list[int] = []
        accepted_draft_lengths: list[int] = []
        verify_count = 0

        start = num_input_tokens
        while start < max_length:
            block_output_ids = output_ids[:, start : start + block_size].clone()
            block_position_ids = position_ids[:, start : start + block_size]
            noise_embedding = target.model.embed_tokens(block_output_ids)
            draft_hidden = draft(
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
            draft_logits = target.lm_head(draft_hidden)
            past_kv_draft.crop(start)
            block_output_ids[:, 1:] = _sample(draft_logits, temperature)

            verify = target(
                block_output_ids,
                position_ids=block_position_ids,
                past_key_values=past_kv_target,
                use_cache=True,
                output_hidden_states=True,
            )
            posterior = _sample(verify.logits, temperature)
            acceptance_length = int(
                (block_output_ids[:, 1:] == posterior[:, :-1])
                .cumprod(dim=1)
                .sum(dim=1)[0]
                .item()
            )

            output_ids[:, start : start + acceptance_length + 1] = block_output_ids[
                :, : acceptance_length + 1
            ]
            output_ids[:, start + acceptance_length + 1] = posterior[
                :, acceptance_length
            ]
            start += acceptance_length + 1
            past_kv_target.crop(start)
            target_hidden = _extract_context_feature(
                verify.hidden_states, draft.target_layer_ids
            )[:, : acceptance_length + 1, :]

            # Metrics: align field semantics with BaseEvaluator:
            #   acceptance_lengths[i]    = total advance = accepted_draft + 1
            #   accepted_draft_lengths[i]= pure accepted draft tokens
            #   proposal_lengths[i]      = proposed draft tokens (block_size-1)
            accepted_draft_lengths.append(acceptance_length)
            acceptance_lengths.append(acceptance_length + 1)
            proposal_lengths.append(block_size - 1)
            verify_count += 1

            if stop_token_ids is not None and any(
                stop_token_id in output_ids[0, num_input_tokens:].tolist()
                for stop_token_id in stop_token_ids
            ):
                break

        output_ids = output_ids[:, :max_length]
        output_ids = output_ids[:, output_ids[0] != draft.mask_token_id]
        if stop_token_ids is not None:
            stop_tensor = torch.tensor(stop_token_ids, device=output_ids.device)
            stop_indices = torch.isin(
                output_ids[0][num_input_tokens:], stop_tensor
            ).nonzero(as_tuple=True)[0]
            if stop_indices.numel() > 0:
                output_ids = output_ids[
                    :, : num_input_tokens + int(stop_indices[0].item()) + 1
                ]

        return SimpleNamespace(
            output_ids=output_ids,
            num_input_tokens=num_input_tokens,
            num_output_tokens=output_ids.shape[1] - num_input_tokens,
            acceptance_lengths=acceptance_lengths,
            proposal_lengths=proposal_lengths,
            accepted_draft_lengths=accepted_draft_lengths,
            verify_count=verify_count,
        )


__all__ = ["DFlashEvaluator"]
