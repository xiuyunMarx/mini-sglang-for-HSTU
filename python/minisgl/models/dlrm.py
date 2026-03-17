from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch
from minisgl.attention import create_attention_backend
from minisgl.core import Batch, Context, Req, SamplingParams, get_global_ctx, reset_global_ctx, set_global_ctx
from minisgl.kvcache import create_kvcache_pool
from minisgl.kvcache.naive_cache import NaiveCacheHandle
from minisgl.layers import BaseOP, OPList, ParallelLMHead, RMSNormFused, VocabParallelEmbedding
from minisgl.utils import nvtx_annotate

from .base import BaseLLMModel
from .utils import HSTUAttn

if TYPE_CHECKING:
    from .config import ModelConfig


class HSTUDecoderLayer(BaseOP):
    def __init__(self, config: ModelConfig, layer_id: int):
        self.self_attn = HSTUAttn(config, layer_id)
        
        self.input_layernorm = RMSNormFused(
            size=config.hidden_size,
            eps=config.rms_norm_eps,
        )
        
        self._layer_id = layer_id

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x, residual = self.input_layernorm.forward(x, residual)
        x = self.self_attn.forward(x)
        return x, residual


class HSTUModel(BaseOP):
    def __init__(self, config: ModelConfig):
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
        )
        self.layers = OPList(
            [HSTUDecoderLayer(config, layer_id) for layer_id in range(config.num_layers)]
        )
        self.norm = RMSNormFused(
            size=config.hidden_size,
            eps=config.rms_norm_eps,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens.forward(input_ids)
        residual: torch.Tensor | None = None
        for layer in self.layers.op_list:
            x, residual = layer.forward(x, residual)
        return self.norm.forward(x, residual)[0]


class HSTUForCausalLM(BaseLLMModel):
    def __init__(self, config: ModelConfig):
        self.model = HSTUModel(config)
        self.lm_head = ParallelLMHead(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            tie_word_embeddings=config.tie_word_embeddings,
            tied_embedding=self.model.embed_tokens if config.tie_word_embeddings else None,
        )
        super().__init__()

    def forward(self) -> torch.Tensor:
        output = self.model.forward(get_global_ctx().batch.input_ids)
        logits = self.lm_head.forward(output)
        return logits


@torch.inference_mode()
def forward_with_kvcache_no_server(
    config: ModelConfig,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int = 1,
    attn_backend: str = "fi",
    dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Explicit no-server forward pass with minisgl KV cache.

    Returns:
        tuple[prefill_logits, decode_logits]
        - prefill_logits: logits for all prompt tokens
        - decode_logits: logits for the first decode token
    """
    assert prompt_ids.dim() in (1, 2), "prompt_ids must be [T] or [B, T]"
    assert max_new_tokens >= 1, "max_new_tokens must be >= 1"
    device = torch.device("cuda")

    if not prompt_ids.is_cuda:
        prompt_ids = prompt_ids.to(device)
    prompt_ids = prompt_ids.to(torch.int32)
    if prompt_ids.dim() == 1:
        prompt_ids = prompt_ids.unsqueeze(0)

    bs, seq_len = int(prompt_ids.size(0)), int(prompt_ids.size(1))

    # Build a minimal runtime context (same objects used by the scheduler/engine).
    max_seq_len = int(seq_len + max_new_tokens + 1)
    reset_global_ctx()
    ctx = Context(page_size=1)
    set_global_ctx(ctx)
    ctx.kv_cache = create_kvcache_pool(
        model_config=config,
        num_pages=bs * (max_seq_len + 1),
        page_size=1,
        dtype=dtype,
        device=device,
        layout="layer_first"
    )
    # Non-aliased: user i owns KV slots [i*(max_seq_len+1) .. (i+1)*(max_seq_len+1)-1]
    ctx.page_table = (
        torch.arange(bs, dtype=torch.int32, device=device).unsqueeze(1) * (max_seq_len + 1)
        + torch.arange(max_seq_len + 1, dtype=torch.int32, device=device).unsqueeze(0)
    )  # [bs, max_seq_len+1]
    ctx.attn_backend = create_attention_backend(attn_backend, config)

    model = HSTUForCausalLM(config)

    reqs = [
        Req(
            input_ids=prompt_ids[i].to("cpu", non_blocking=False),
            table_idx=i,
            cached_len=0,
            output_len=max_new_tokens,
            uid=i,
            sampling_params=SamplingParams(max_tokens=max_new_tokens),
            cache_handle=NaiveCacheHandle(),
        )
        for i in range(bs)
    ]

    # ----------------------------- Prefill -----------------------------
    prefill_batch = Batch(reqs=reqs, phase="prefill")
    prefill_batch.padded_reqs = prefill_batch.reqs
    prefill_batch.input_ids = prompt_ids.reshape(-1)
    prefill_batch.positions = torch.arange(0, seq_len, dtype=torch.int32, device=device).repeat(bs)
    req_mapping = torch.arange(bs, dtype=torch.int64, device=device).repeat_interleave(seq_len)
    prefill_batch.out_loc = ctx.page_table[req_mapping, prefill_batch.positions.to(torch.int64)]
    ctx.attn_backend.prepare_metadata(prefill_batch)

    with ctx.forward_batch(prefill_batch):
        prefill_logits = model.forward()

    # Mimic scheduler progression: cache all prompt tokens, then append sampled token.
    next_tokens = prefill_logits.argmax(dim=-1).to(torch.int32)
    for i, req in enumerate(reqs):
        req.complete_one()
        req.append_host(next_tokens[i : i + 1].to("cpu", non_blocking=False))

    # ----------------------------- Decode (1 token) -----------------------------
    decode_batch = Batch(reqs=reqs, phase="decode")
    decode_batch.padded_reqs = decode_batch.reqs
    decode_batch.input_ids = next_tokens
    decode_batch.positions = torch.tensor(
        [req.device_len - 1 for req in reqs], dtype=torch.int32, device=device
    )
    decode_batch.out_loc = ctx.page_table[
        torch.arange(bs, dtype=torch.int64, device=device),
        decode_batch.positions.to(torch.int64),
    ]
    ctx.attn_backend.prepare_metadata(decode_batch)

    with ctx.forward_batch(decode_batch):
        decode_logits = model.forward()

    return prefill_logits, decode_logits


@torch.inference_mode()
def forward_decode_only(
    config: "ModelConfig",
    prompt_ids: torch.Tensor,
    user_ids: list[int] | None = None,
    *,
    attn_backend: str = "fi",
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """
    Decode-only forward pass for a batch of users. No autoregressive loop.

    Populates the KV cache from each user's history (prefill), then runs a
    single decode step per user to produce next-item logits. Returns
    [B, vocab_size] — one score vector per user, with no token sampling or
    generation loop.

    Args:
        prompt_ids:  Shape [B, T] or [T] for B=1. User interaction sequences.
        user_ids:    Optional list of user identifiers (length B). Used as the
                     uid field in each Req for labeling; does not affect the
                     computation.
    Returns:
        Tensor of shape [B, vocab_size].
    """
    assert prompt_ids.dim() in (1, 2), "prompt_ids must be [T] or [B, T]"
    device = torch.device("cuda")

    if not prompt_ids.is_cuda:
        prompt_ids = prompt_ids.to(device)
    prompt_ids = prompt_ids.to(torch.int32)
    if prompt_ids.dim() == 1:
        prompt_ids = prompt_ids.unsqueeze(0)

    bs, seq_len = int(prompt_ids.size(0)), int(prompt_ids.size(1))
    if user_ids is None:
        user_ids = list(range(bs))
    assert len(user_ids) == bs, "user_ids length must match batch size"

    # Each user i owns consecutive KV cache positions 0..seq_len (prefill + 1 decode).
    max_kv_len = seq_len + 1
    num_pages = bs * max_kv_len + 1  # +1 dummy
    reset_global_ctx()
    ctx = Context(page_size=1)
    set_global_ctx(ctx)
    ctx.kv_cache = create_kvcache_pool(
        model_config=config,
        num_pages=num_pages,
        page_size=1,
        dtype=dtype,
        device=device,
        layout="page_first"
        #layout="layer_first"
    )
    # Non-aliased page table: page_table[i, j] = i * max_kv_len + j
    ctx.page_table = (
        torch.arange(bs, dtype=torch.int32, device=device).unsqueeze(1) * max_kv_len
        + torch.arange(max_kv_len, dtype=torch.int32, device=device).unsqueeze(0)
    )  # [bs, max_kv_len]
    ctx.attn_backend = create_attention_backend(attn_backend, config)

    model = HSTUForCausalLM(config)

    reqs = [
        Req(
            input_ids=prompt_ids[i].to("cpu"),
            table_idx=i,
            cached_len=0,
            output_len=1,
            uid=user_ids[i],
            sampling_params=SamplingParams(max_tokens=1),
            cache_handle=NaiveCacheHandle(),
        )
        for i in range(bs)
    ]

    # ---- Prefill: fill KV cache with each user's history ----
    prefill_batch = Batch(reqs=reqs, phase="prefill")
    prefill_batch.padded_reqs = prefill_batch.reqs
    prefill_batch.input_ids = prompt_ids.reshape(-1)  # [B * T]
    prefill_batch.positions = (
        torch.arange(0, seq_len, dtype=torch.int32, device=device).repeat(bs)
    )
    req_idx = torch.arange(bs, dtype=torch.int64, device=device).repeat_interleave(seq_len)
    prefill_batch.out_loc = ctx.page_table[req_idx, prefill_batch.positions.to(torch.int64)]
    ctx.attn_backend.prepare_metadata(prefill_batch)

    with ctx.forward_batch(prefill_batch):
        prefill_logits = model.forward()  # [B, vocab_size] last-token logits

    # Greedy next-token prediction becomes the single decode query per user.
    next_tokens = prefill_logits.argmax(dim=-1).to(torch.int32)  # [B]
    for i, req in enumerate(reqs):
        req.complete_one()  # cached_len = seq_len, device_len = seq_len + 1
        req.append_host(next_tokens[i : i + 1].to("cpu"))

    # ---- Decode: one step, no loop, no sampling ----
    decode_batch = Batch(reqs=reqs, phase="decode")
    decode_batch.padded_reqs = decode_batch.reqs
    decode_batch.input_ids = next_tokens  # [B]
    decode_batch.positions = torch.tensor(
        [seq_len] * bs, dtype=torch.int32, device=device
    )
    decode_batch.out_loc = ctx.page_table[
        torch.arange(bs, dtype=torch.int64, device=device),
        decode_batch.positions.to(torch.int64),
    ]
    ctx.attn_backend.prepare_metadata(decode_batch)

    with ctx.forward_batch(decode_batch):
        logits = model.forward()  # [B, vocab_size]

    return logits


if __name__ == "__main__":
    from .config import ModelConfig, RotaryConfig
    from minisgl.distributed import set_tp_info
    from minisgl.core import get_global_ctx
    from minisgl.engine.config import EngineConfig
    import torch
    
    set_tp_info(rank=0, size=1)
    
    # Initialize a dummy global context
    # init_global_ctx(EngineConfig(model_path="dummy"))

    rotary_config = RotaryConfig(
        head_dim=64,
        rotary_dim=64,
        max_position=4096,
        base=10000.0,
        scaling=None,
    )

    config = ModelConfig(
        num_layers=24,
        num_qo_heads=12,
        num_kv_heads=12,
        head_dim=64,
        hidden_size=768,
        vocab_size=30522,
        intermediate_size=3072,
        rms_norm_eps=1e-6,
        rotary_config=rotary_config,
        hidden_act="silu",
        tie_word_embeddings=False,
        num_experts=0,
        num_experts_per_tok=0,
        moe_intermediate_size=0,
        norm_topk_prob=False,
        model_type="hstu",
        architectures=["HSTUForCausalLM"]
    )
    
    # Test the core model (which takes input_ids as argument)
    torch.set_default_dtype(torch.float16)
    model = HSTUModel(config)
    input_ids = torch.randint(0, config.vocab_size, (4, 16), device="cuda")
    # input_ids.squeeze_(0)  # Shape: (16,)
    output = model.forward(input_ids)
    print("HSTU model output shape:", output.shape)
    assert output.shape == (4, 16, config.hidden_size), "Output shape mismatch!"
    print("HSTU model simple test passed!")

    # Explicit no-server KV-cache forward path (prefill + one decode step).
    prompt_ids = torch.randint(0, config.vocab_size, (16,), device="cuda", dtype=torch.int32)
    prefill_logits, decode_logits = forward_with_kvcache_no_server(
        config,
        prompt_ids,
        max_new_tokens=1,
        attn_backend="fi",
        dtype=torch.float16,
    )
    print("Prefill logits shape:", prefill_logits.shape)
    print("Decode logits shape:", decode_logits.shape)

__all__ = ["HSTUForCausalLM", "forward_with_kvcache_no_server", "forward_decode_only"]
