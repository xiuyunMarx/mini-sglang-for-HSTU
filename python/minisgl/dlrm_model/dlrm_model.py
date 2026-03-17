from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, List, cast

import torch

from minisgl.attention import create_attention_backend
from minisgl.core import Batch, Context, Req, SamplingParams, reset_global_ctx, set_global_ctx
from minisgl.kvcache import create_kvcache_pool, create_prefix_cache
from minisgl.models.dlrm import HSTUForCausalLM

from minisgl.models.config import ModelConfig
from .dlrm_config import DLRMDatasetConfig

if TYPE_CHECKING:
    from minisgl.hicache import HiCacheController
    from minisgl.scheduler.config import SchedulerConfig


class DLRMModel:
    """DLRM-style KV-cache manager on top of HSTUForCausalLM using RadixCache.
    """

    def __init__(
        self,
        model_config: ModelConfig,
        dlrm_config: DLRMDatasetConfig,
        *,
        attn_backend: str = "hstu",
        cache_type: str = "radix",
        hicache_ratio: float = 2.0,
        host_mem_layout: str = "layer_first",
        dtype: torch.dtype = torch.float16,
    ):
        self.config = model_config
        self.dlrm_config = dlrm_config
        self.attn_backend_name = attn_backend
        self.cache_type = cache_type
        self.enable_hicache = cache_type == "hiradix"
        assert self.enable_hicache is True
        self.dtype = dtype
        self.device = torch.device("cuda")

        self.max_seqlen = int(dlrm_config.max_seqlen)
        assert self.max_seqlen > 0, "max_seqlen must be > 0"
        self.max_batch_size = int(dlrm_config.max_batch_size)
        self.num_total_users = int(dlrm_config.num_users)
        
        reset_global_ctx()
        ctx = Context(page_size=1)
        set_global_ctx(ctx)

        # +1 room for one decode token after max_seqlen history.
        self.max_kv_len = self.max_seqlen + 1
        self.num_pages = self.max_batch_size * self.max_kv_len + 1
        # self.num_pages = self.num_total_users * self.max_kv_len // 2 + 1
        ctx.kv_cache = create_kvcache_pool(
            model_config=model_config,
            num_pages=self.num_pages,
            page_size=1,
            dtype=dtype,
            device=self.device,
            layout="page_first",
        )

        ctx.page_table = torch.arange(self.num_pages, dtype=torch.int32, device=self.device).unsqueeze(0)
        ctx.attn_backend = create_attention_backend(attn_backend, model_config)

        self.ctx = ctx
        self.model = HSTUForCausalLM(model_config)

        self.prefix_cache = create_prefix_cache(self.device, cache_type)
        self.free_slots = torch.arange(self.num_pages, dtype=torch.int32, device=self.device)
        self.hicache_controller: HiCacheController | None = None
        if self.enable_hicache:
            from minisgl.hicache import HiCacheController

            hicache_config = cast(
                "SchedulerConfig",
                SimpleNamespace(
                    page_size=1,
                    hicache_ratio=hicache_ratio,
                    host_mem_layout=host_mem_layout,
                ),
            )
            self.hicache_controller = HiCacheController(self.prefix_cache, self.num_pages, hicache_config)

    def _allocate(self, num: int) -> torch.Tensor:
        if num > len(self.free_slots):
            needed = num - len(self.free_slots)
            if (
                self.hicache_controller is not None
                and needed > self.prefix_cache.size_info.evictable_size
            ):
                self.hicache_controller.write_stream.synchronize()
                self.hicache_controller.refresh(None)
            evicted = self.prefix_cache.evict(num - len(self.free_slots))
            self.free_slots = torch.cat([self.free_slots, evicted])
        assert len(self.free_slots) >= num, "Not enough KV cache pages even after eviction"
        res = self.free_slots[:num]
        self.free_slots = self.free_slots[num:]
        return res

    @torch.inference_mode()
    def prefill_users(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        """Prefill KV cache from user histories using RadixCache.

        Args:
            prompt_ids: Tensor [B, T] or [T] if B=1.
        Returns:
            Last-token logits for each user, shape [B, vocab_size].
        """
        assert prompt_ids.dim() in (1, 2), "prompt_ids must be [T] or [B, T]"
        if prompt_ids.dim() == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        bs, seq_len = int(prompt_ids.size(0)), int(prompt_ids.size(1))
        assert seq_len <= self.max_seqlen, (
            f"seq_len={seq_len} exceeds max_seqlen={self.max_seqlen}"
        )

        if not prompt_ids.is_cuda:
            prompt_ids = prompt_ids.to(self.device)
        prompt_ids = prompt_ids.to(torch.int32)
        
        reqs = []
        input_ids_1d = []
        positions = []
        out_locs = []
        handles = []

        for i in range(bs):
            ids = prompt_ids[i].to("cpu", non_blocking=False)
            
            # Match prefix up to seq_len - 1 to guarantee at least 1 token is evaluated
            match_res = self.prefix_cache.match_prefix(ids[:-1])
            handle = match_res.cuda_handle
            cached_len = handle.cached_len

            if self.enable_hicache:
                host_handle = match_res.host_handle
                assert host_handle is not None
                if host_handle.cached_len > handle.cached_len:
                    load_len = host_handle.cached_len - handle.cached_len
                    load_indices = self._allocate(load_len)
                    assert self.hicache_controller is not None
                    self.hicache_controller.prepare_load(host_handle, handle, load_indices)
                    handle = host_handle
                    cached_len = handle.cached_len

            matched_indices = (
                handle.get_matched_indices()
                if cached_len > 0
                else torch.empty(0, dtype=torch.int32, device=self.device)
            )

            extend_len = seq_len - cached_len
            new_indices = self._allocate(extend_len)
            all_indices = torch.cat([matched_indices.to(self.device), new_indices])
            
            insert_res = self.prefix_cache.insert_prefix(ids, all_indices)
            handle = insert_res.handle
            
            self.prefix_cache.lock_handle(handle)
            handles.append(handle)
            if self.enable_hicache:
                assert self.hicache_controller is not None
                self.hicache_controller.prepare_write(handle)

            reqs.append(
                Req(
                    input_ids=ids,
                    table_idx=0,
                    cached_len=cached_len,
                    output_len=1,
                    uid=i,
                    sampling_params=SamplingParams(max_tokens=1),
                    cache_handle=handle,
                )
            )

            input_ids_1d.append(prompt_ids[i, cached_len:])
            positions.append(torch.arange(cached_len, seq_len, dtype=torch.int32, device=self.device))
            out_locs.append(new_indices)

        batch = Batch(reqs=reqs, phase="prefill")
        batch.padded_reqs = batch.reqs
        batch.input_ids = torch.cat(input_ids_1d)
        batch.positions = torch.cat(positions)
        batch.out_loc = torch.cat(out_locs)
        self.ctx.attn_backend.prepare_metadata(batch)
        self._start_hicache_loads()

        with self.ctx.forward_batch(batch):
            logits = self.model.forward()

        for handle in handles:
            self.prefix_cache.lock_handle(handle, unlock=True)
        self._refresh_hicache()

        return logits

    @torch.inference_mode()
    def decode_next(self, histories: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        """Decode exactly one token per row using RadixCache context.

        Args:
            histories: Tensor [B, T] with prefilled histories ensuring they are already in cache.
            input_ids: Tensor [B] with one decode query token per row.
        Returns:
            Logits tensor [B, vocab_size].
        """
        assert input_ids.dim() == 1, "input_ids must be [B]"
        bs = int(input_ids.size(0))

        if not input_ids.is_cuda:
            input_ids = input_ids.to(self.device)
        input_ids = input_ids.to(torch.int32)
        
        if not histories.is_cuda:
            histories = histories.to(self.device)
        histories = histories.to(torch.int32)

        reqs = []
        handles = []
        cached_lens = []

        for i in range(bs):
            history_ids = histories[i].to("cpu", non_blocking=False)
            match_res = self.prefix_cache.match_prefix(history_ids)
            handle = match_res.cuda_handle
            cached_len = handle.cached_len

            if self.enable_hicache:
                host_handle = match_res.host_handle
                assert host_handle is not None
                if host_handle.cached_len > handle.cached_len:
                    load_len = host_handle.cached_len - handle.cached_len
                    load_indices = self._allocate(load_len)
                    assert self.hicache_controller is not None
                    self.hicache_controller.prepare_load(host_handle, handle, load_indices)
                    handle = host_handle
                    cached_len = handle.cached_len
            
            assert cached_len == len(history_ids), (
                "decode requires histories to be fully prefilled in cache first"
            )

            self.prefix_cache.lock_handle(handle)
            handles.append(handle)
            cached_lens.append(cached_len)

            host_ids = torch.zeros(cached_len + 1, dtype=torch.int32)
            host_ids[-1] = input_ids[i].to("cpu", non_blocking=False)
            reqs.append(
                Req(
                    input_ids=host_ids,
                    table_idx=0,
                    cached_len=cached_len,
                    output_len=1,
                    uid=i,
                    sampling_params=SamplingParams(max_tokens=1),
                    cache_handle=handle,
                )
            )

        batch = Batch(reqs=reqs, phase="decode")
        batch.padded_reqs = batch.reqs
        batch.input_ids = input_ids
        batch.positions = torch.tensor(cached_lens, dtype=torch.int32, device=self.device)
        batch.out_loc = self._allocate(bs)
        
        # Insert new sequence (history + input_id) to cache
        for i in range(bs):
            history_ids = histories[i].to("cpu", non_blocking=False)
            new_ids = torch.cat([history_ids, input_ids[i].unsqueeze(0).to("cpu", non_blocking=False)])
            matched_indices = handles[i].get_matched_indices().to(self.device)
            new_indices = torch.cat([matched_indices, batch.out_loc[i].unsqueeze(0)])
            insert_res = self.prefix_cache.insert_prefix(new_ids, new_indices)
            if self.enable_hicache:
                assert self.hicache_controller is not None
                self.hicache_controller.prepare_write(insert_res.handle)

        self.ctx.attn_backend.prepare_metadata(batch)
        self._start_hicache_loads()

        with self.ctx.forward_batch(batch):
            logits = self.model.forward()

        for handle in handles:
            self.prefix_cache.lock_handle(handle, unlock=True)
        self._refresh_hicache()

        return logits

    def _start_hicache_loads(self) -> None:
        if self.hicache_controller is not None:
            self.hicache_controller.start_load()

    def _refresh_hicache(self) -> None:
        if self.hicache_controller is not None:
            self.hicache_controller.refresh(None)

    def cache_stats(self) -> dict[str, str | int | float | bool]:
        stats: dict[str, str | int | float | bool] = {
            "cache_type": self.cache_type,
            "enable_hicache": self.enable_hicache,
            "gpu_free_slots": int(self.free_slots.numel()),
            "evictable_tokens": int(self.prefix_cache.size_info.evictable_size),
            "protected_tokens": int(self.prefix_cache.size_info.protected_size),
        }
        if self.hicache_controller is not None:
            stats["host_free_slots"] = int(self.hicache_controller.free_slots.numel())
            stats["pending_loads"] = len(self.hicache_controller.ack_load_queue)
            stats["pending_writes"] = len(self.hicache_controller.ack_write_queue)
        return stats

    @torch.inference_mode()
    def decode_with_user_ids(self, histories: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        """Backward-compatible alias for decode_next."""
        return self.decode_next(histories=histories, input_ids=input_ids)

    @torch.inference_mode()
    def score_users_once(self, histories: torch.Tensor) -> torch.Tensor:
        """Convenience path: return next-item ranking scores from history."""
        return self.rank_next_items_prefill(histories)

    @torch.inference_mode()
    def rank_next_items_prefill(
        self,
        histories: torch.Tensor,
        candidate_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return next-item ranking scores directly from prefill logits.

        Args:
            histories: Tensor [B, T] (or [T] for B=1) with user histories.
            candidate_ids: Optional candidate ids used for ranking.
                - [K]: shared candidate set for all users
                - [B, K]: per-user candidate set
        Returns:
            Ranking scores tensor:
                - [B, vocab_size] when candidate_ids is None
                - [B, K] when candidate_ids is provided
        """
        logits = self.prefill_users(histories)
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
