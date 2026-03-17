from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import torch
from minisgl.core import Batch, get_global_ctx

from .base import BaseAttnBackend, BaseAttnMetadata
from .utils import BaseCaptureData

if TYPE_CHECKING:
    from minisgl.models import ModelConfig


@dataclass
class HSTUCaptureData(BaseCaptureData):
    pass


@dataclass
class HSTUMetadata(BaseAttnMetadata):
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    cache_seqlens: torch.Tensor

    def get_last_indices(self, bs: int) -> torch.Tensor:
        return self.cu_seqlens_q[1 : 1 + bs] - 1


class HSTUAttentionBackend(BaseAttnBackend):
    """Backend that runs hierarchical HSTU attention in ctx.attn_backend.forward.

    This backend is correctness-oriented and reconstructs per-request sequences from
    KV cache before applying HSTU attention. It is not optimized for throughput.
    """

    def __init__(self, config: ModelConfig):
        from minisgl.attention.HSTUAttnModule import HSTUAttnModule
        ctx = get_global_ctx()
        self.config = config
        self.kvcache = ctx.kv_cache
        self.device = self.kvcache.device
        self.page_table = ctx.page_table
        self.num_heads = config.num_qo_heads
        self.head_dim = config.head_dim
        self.layer_attn = [
            HSTUAttnModule(self.num_heads, self.head_dim).to(self.device)
            for _ in range(config.num_layers)
        ]
        max_slots = self.kvcache.k_cache(0).view(-1, self.num_heads, self.head_dim).size(0)
        self.q_cache = torch.zeros(
            (config.num_layers, max_slots, self.num_heads, self.head_dim),
            device=self.device,
            dtype=self.kvcache.dtype,
        )
        self.capture: HSTUCaptureData | None = None
        self.max_graph_bs = 0
        self.capture_bs: List[int] = []

    def _gather_cache(
        self, layer_id: int, req_table_idx: int, req_device_len: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        loc = self.page_table[req_table_idx, :req_device_len].to(torch.int64)
        q_cache = self.q_cache[layer_id]
        k_cache = self.kvcache.k_cache(layer_id).view(-1, self.num_heads, self.head_dim)
        v_cache = self.kvcache.v_cache(layer_id).view(-1, self.num_heads, self.head_dim)
        return q_cache[loc], k_cache[loc], v_cache[loc]

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, batch: Batch
    ) -> torch.Tensor:
        metadata = batch.attn_metadata
        assert isinstance(metadata, HSTUMetadata)

        self.q_cache[layer_id][batch.out_loc.to(torch.int64)] = q
        # Persist incoming K/V first so full sequence can be reconstructed from cache.
        self.kvcache.store_kv(
            k.reshape(k.size(0), -1),
            v.reshape(v.size(0), -1),
            batch.out_loc,
            layer_id,
        )

        reqs = batch.padded_reqs
        out_chunks: List[torch.Tensor] = []
        cursor = 0

        for req in reqs:
            ext_len = req.extend_len
            cursor += ext_len

            q_full, k_full, v_full = self._gather_cache(layer_id, req.table_idx, req.device_len)

            # Run hierarchical attention over full context and return outputs for
            # newly-extended query tokens (tail segment).
            o_full = self.layer_attn[layer_id].forward(q=q_full, k=k_full, v=v_full, causal=True)
            out_chunks.append(o_full[-ext_len:])

        return torch.cat(out_chunks, dim=0)

    def prepare_metadata(self, batch: Batch) -> None:
        reqs = batch.padded_reqs
        seqlens_q = [req.extend_len for req in reqs]
        seqlens_k = [req.device_len for req in reqs]
        CPU_KWARGS = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}

        cu_seqlens_q = torch.tensor([0] + seqlens_q, **CPU_KWARGS).cumsum_(dim=0)
        cu_seqlens_k = torch.tensor([0] + seqlens_k, **CPU_KWARGS).cumsum_(dim=0)
        cache_seqlens = torch.tensor(seqlens_k, **CPU_KWARGS)

        batch.attn_metadata = HSTUMetadata(
            cu_seqlens_q=cu_seqlens_q.to(self.device, non_blocking=True),
            cu_seqlens_k=cu_seqlens_k.to(self.device, non_blocking=True),
            cache_seqlens=cache_seqlens.to(self.device, non_blocking=True),
        )

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        # This backend currently does not provide custom cuda-graph buffers.
        self.max_graph_bs = max(bs_list) if bs_list else 0
        self.capture_bs = sorted(bs_list)

    def prepare_for_capture(self, batch: Batch) -> None:
        self.prepare_metadata(batch)

    def prepare_for_replay(self, batch: Batch) -> None:
        # Metadata is lightweight; rebuild it for replay.
        self.prepare_metadata(batch)
