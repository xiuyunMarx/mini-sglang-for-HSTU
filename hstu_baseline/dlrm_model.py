from __future__ import annotations

from typing import Dict, List

import torch
from minisgl.attention import create_attention_backend
from minisgl.core import Batch, Context, Req, SamplingParams, reset_global_ctx, set_global_ctx
from minisgl.kvcache import create_kvcache_pool
from minisgl.kvcache.naive_cache import NaiveCacheHandle
from minisgl.models.hstu_model import HSTUForCausalLM

from minisgl.models.config import ModelConfig
from dlrm_config import DLRMDatasetConfig

class DLRMModel:
    """DLRM-style user KV-cache manager on top of HSTUForCausalLM.

    Cache layout is fixed by dataset cardinality:
      - one row per user id in [0, num_users)
      - each row has max_seqlen + 1 slots (history + one decode token)
    """

    def __init__(
        self,
        model_config: ModelConfig,
        dlrm_config: DLRMDatasetConfig,
        *,
        attn_backend: str = "hstu",
        dtype: torch.dtype = torch.float16,
    ):
        self.config = model_config
        self.dlrm_config = dlrm_config
        self.attn_backend_name = attn_backend
        self.dtype = dtype
        self.device = torch.device("cuda")

        self.num_users = int(dlrm_config.num_users)
        self.max_seqlen = int(dlrm_config.max_seqlen)
        assert self.num_users > 0, "num_users must be > 0"
        assert self.max_seqlen > 0, "max_seqlen must be > 0"

        # Track per-user cached history length currently in KV cache.
        self.user_cached_len: Dict[int, int] = {}

        reset_global_ctx()
        ctx = Context(page_size=1)
        set_global_ctx(ctx)

        # +1 room for one decode token after max_seqlen history.
        self.max_kv_len = self.max_seqlen + 1
        self.num_pages = self.num_users * self.max_kv_len + 1
        ctx.kv_cache = create_kvcache_pool(
            model_config=model_config,
            num_pages=self.num_pages,
            page_size=1,
            dtype=dtype,
            device=self.device,
        )

        # Non-aliased mapping: page_table[user_id, pos] = user_id * max_kv_len + pos.
        ctx.page_table = (
            torch.arange(self.num_users, dtype=torch.int32, device=self.device).unsqueeze(1)
            * self.max_kv_len
            + torch.arange(self.max_kv_len, dtype=torch.int32, device=self.device).unsqueeze(0)
        )  # [num_users, max_kv_len]
        ctx.attn_backend = create_attention_backend(attn_backend, model_config)

        self.ctx = ctx
        self.model = HSTUForCausalLM(model_config)

    def _validate_user_ids(self, user_ids: List[int]) -> None:
        for uid in user_ids:
            assert 0 <= uid < self.num_users, (
                f"user_id {uid} out of range [0, {self.num_users})"
            )

    def _normalize_user_ids(self, user_ids: List[int] | torch.Tensor) -> List[int]:
        if isinstance(user_ids, torch.Tensor):
            assert user_ids.dim() == 1, "user_ids tensor must be 1D"
            return [int(uid) for uid in user_ids.detach().cpu().tolist()]
        return [int(uid) for uid in user_ids]

    @torch.inference_mode()
    def prefill_users(self, user_ids: List[int] | torch.Tensor, prompt_ids: torch.Tensor) -> torch.Tensor:
        """Prefill KV cache from user histories.

        Args:
            user_ids:  List of user ids, length B.
            prompt_ids: Tensor [B, T] or [T] if B=1.
        Returns:
            Last-token logits for each user, shape [B, vocab_size].
        """
        assert prompt_ids.dim() in (1, 2), "prompt_ids must be [T] or [B, T]"
        user_ids = self._normalize_user_ids(user_ids)
        if prompt_ids.dim() == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        bs, seq_len = int(prompt_ids.size(0)), int(prompt_ids.size(1))
        assert len(user_ids) == bs, "user_ids length must match batch size"
        assert seq_len <= self.max_seqlen, (
            f"seq_len={seq_len} exceeds max_seqlen={self.max_seqlen}"
        )
        self._validate_user_ids(user_ids)

        if not prompt_ids.is_cuda:
            prompt_ids = prompt_ids.to(self.device)
        prompt_ids = prompt_ids.to(torch.int32)

        reqs = [
            Req(
                input_ids=prompt_ids[i].to("cpu", non_blocking=False),
                table_idx=int(user_ids[i]),
                cached_len=0,
                output_len=1,
                uid=int(user_ids[i]),
                sampling_params=SamplingParams(max_tokens=1),
                cache_handle=NaiveCacheHandle(),
            )
            for i in range(bs)
        ]

        batch = Batch(reqs=reqs, phase="prefill")
        batch.padded_reqs = batch.reqs
        batch.input_ids = prompt_ids.reshape(-1)
        batch.positions = torch.arange(0, seq_len, dtype=torch.int32, device=self.device).repeat(bs)
        req_mapping = torch.tensor(user_ids, dtype=torch.int64, device=self.device).repeat_interleave(seq_len)
        batch.out_loc = self.ctx.page_table[req_mapping, batch.positions.to(torch.int64)]
        self.ctx.attn_backend.prepare_metadata(batch)

        with self.ctx.forward_batch(batch):
            logits = self.model.forward()

        for uid in user_ids:
            self.user_cached_len[int(uid)] = seq_len
        return logits

    @torch.inference_mode()
    def decode_with_user_ids(self, user_ids: List[int] | torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        """Decode exactly one token per user from already-prefilled KV cache.

        Args:
            user_ids:  List of user ids, length B.
            input_ids: Tensor [B] with the decode query token for each user.
        Returns:
            Logits tensor [B, vocab_size].
        """
        assert input_ids.dim() == 1, "input_ids must be [B]"
        user_ids = self._normalize_user_ids(user_ids)
        bs = int(input_ids.size(0))
        assert len(user_ids) == bs, "user_ids length must match batch size"
        self._validate_user_ids(user_ids)

        if not input_ids.is_cuda:
            input_ids = input_ids.to(self.device)
        input_ids = input_ids.to(torch.int32)

        cached_lens = [int(self.user_cached_len.get(uid, 0)) for uid in user_ids]
        for cached_len in cached_lens:
            assert cached_len > 0, (
                "decode_with_user_ids requires prefill_users first for all users"
            )
            assert cached_len < self.max_kv_len, (
                f"cached_len={cached_len} exceeds max_kv_len={self.max_kv_len}"
            )

        # Req.input_ids length controls device_len in metadata. For decode, we only
        # need a placeholder sequence of length cached_len + 1 (tail token is query).
        reqs = []
        for i, uid in enumerate(user_ids):
            cached_len = cached_lens[i]
            host_ids = torch.zeros(cached_len + 1, dtype=torch.int32)
            host_ids[-1] = input_ids[i].to("cpu", non_blocking=False)
            reqs.append(
                Req(
                    input_ids=host_ids,
                    table_idx=int(uid),
                    cached_len=cached_len,
                    output_len=1,
                    uid=int(uid),
                    sampling_params=SamplingParams(max_tokens=1),
                    cache_handle=NaiveCacheHandle(),
                )
            )

        batch = Batch(reqs=reqs, phase="decode")
        batch.padded_reqs = batch.reqs
        batch.input_ids = input_ids
        batch.positions = torch.tensor(cached_lens, dtype=torch.int32, device=self.device)
        batch.out_loc = self.ctx.page_table[
            torch.tensor(user_ids, dtype=torch.int64, device=self.device),
            batch.positions.to(torch.int64),
        ]
        self.ctx.attn_backend.prepare_metadata(batch)

        with self.ctx.forward_batch(batch):
            logits = self.model.forward()

        for uid in user_ids:
            self.user_cached_len[int(uid)] = self.user_cached_len[int(uid)] + 1
        return logits

    @torch.inference_mode()
    def score_users_once(self, user_ids: List[int] | torch.Tensor, histories: torch.Tensor) -> torch.Tensor:
        """Convenience path: return next-item ranking scores from history."""
        return self.rank_next_items_prefill(user_ids, histories)

    @torch.inference_mode()
    def rank_next_items_prefill(
        self,
        user_ids: List[int] | torch.Tensor,
        histories: torch.Tensor,
        candidate_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return next-item ranking scores directly from prefill logits.

        Args:
            user_ids: List/tensor of user ids with length B.
            histories: Tensor [B, T] (or [T] for B=1) with user histories.
            candidate_ids: Optional candidate ids used for ranking.
                - [K]: shared candidate set for all users
                - [B, K]: per-user candidate set
        Returns:
            Ranking scores tensor:
                - [B, vocab_size] when candidate_ids is None
                - [B, K] when candidate_ids is provided
        """
        logits = self.prefill_users(user_ids, histories)
        if candidate_ids is None:
            return logits

        if candidate_ids.dim() == 1:
            candidate_ids = candidate_ids.unsqueeze(0).expand(logits.size(0), -1)
        assert candidate_ids.dim() == 2, "candidate_ids must be [K] or [B, K]"
        assert candidate_ids.size(0) == logits.size(0), (
            "candidate_ids batch dimension must match histories batch size"
        )

        if not candidate_ids.is_cuda:
            candidate_ids = candidate_ids.to(self.device)
        candidate_ids = candidate_ids.to(torch.int64)
        return torch.gather(logits, dim=1, index=candidate_ids)