from __future__ import annotations

from typing import TYPE_CHECKING

from minisgl.layers import (
    AttentionLayer,
    BaseOP,
    LinearColParallelMerged,
    LinearOProj,
    LinearQKVMerged,
    LinearReplicated,
    LinearRowParallel,
    MoELayer,
    RMSNorm,
    gelu_and_mul,
    silu_and_mul,
)
from minisgl.core import get_global_ctx
from minisgl.models import ModelConfig
from minisgl.utils import nvtx_annotate
from .hstu_attn import HSTUAttnModule
if TYPE_CHECKING:
    import torch
import torch

class GatedMLP(BaseOP):
    def __init__(self, config: ModelConfig):
        self.gate_up_proj = LinearColParallelMerged(
            config.hidden_size,
            [config.intermediate_size, config.intermediate_size],
            has_bias=False,
        )

        FN_MAP = {"silu": silu_and_mul, "gelu": gelu_and_mul}
        act_fn = FN_MAP.get(config.hidden_act, None)
        if act_fn is None:
            raise ValueError(f"Unsupported activation function: {config.hidden_act}")
        self.act_fn = act_fn
        self.down_proj = LinearRowParallel(
            config.intermediate_size,
            config.hidden_size,
            has_bias=False,
        )

    @nvtx_annotate("MLP")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up_proj.forward(x)
        del x
        y = self.act_fn(gate_up)
        del gate_up
        return self.down_proj.forward(y)


class MoEMLP(BaseOP):
    def __init__(self, config: ModelConfig):
        self.experts = MoELayer(
            num_experts=config.num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
        )
        self.gate = LinearReplicated(
            config.hidden_size,
            config.num_experts,
            has_bias=False,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        router_logits = self.gate.forward(hidden_states)
        final_hidden_states = self.experts.forward(
            hidden_states=hidden_states, router_logits=router_logits
        )
        final_hidden_states = final_hidden_states.view(num_tokens, hidden_dim)
        return final_hidden_states


class RopeAttn(BaseOP):
    def __init__(
        self,
        config: ModelConfig,
        layer_id: int,
        *,
        has_attn_bias: bool = False,
        has_qk_norm: bool = False,
    ):
        head_dim = config.head_dim
        self.qkv_proj = LinearQKVMerged(
            hidden_size=config.hidden_size,
            head_dim=config.head_dim,
            num_qo_heads=config.num_qo_heads,
            num_kv_heads=config.num_kv_heads,
            has_bias=has_attn_bias,
        )
        self.has_qk_norm = has_qk_norm
        if has_qk_norm:
            self.q_norm = RMSNorm(head_dim, eps=config.rms_norm_eps)
            self.k_norm = RMSNorm(head_dim, eps=config.rms_norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None
        self.attn = AttentionLayer(
            layer_id=layer_id,
            head_dim=head_dim,
            num_qo_heads=config.num_qo_heads,
            num_kv_heads=config.num_kv_heads,
            rotary_config=config.rotary_config,
            q_norm=self.q_norm,
            k_norm=self.k_norm,
        )
        self.o_proj = LinearOProj(
            head_dim * config.num_qo_heads,
            config.hidden_size,
            has_bias=False,
        )

    @nvtx_annotate("MHA")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv_proj.forward(x)
        del x
        o = self.attn.forward(qkv)
        return self.o_proj.forward(o)

class HSTUAttn(BaseOP):
    def __init__(
        self,
        config: ModelConfig,
        layer_id: int,
        *,
        has_attn_bias: bool = False,
        has_qk_norm: bool = False,
    ):  
        dtype = torch.float16
        self.dtype = dtype
        device = torch.device("cuda")
        
        self._embedding_dim = config.hidden_size
        self._num_heads = self._embedding_dim // config.head_dim
        self._linear_dim_per_head = config.head_dim
        self._attention_dim_per_head = config.head_dim
        self._split_arg_list = [
            self._linear_dim_per_head * self._num_heads,
            self._linear_dim_per_head * self._num_heads,
            self._attention_dim_per_head * self._num_heads,
            self._attention_dim_per_head * self._num_heads,
        ]
        self.hstu_attn = HSTUAttnModule(config.num_qo_heads, config.head_dim)
        self.o_proj = LinearOProj(
            config.head_dim * config.num_qo_heads,
            config.hidden_size,
            has_bias=False,
        )
        self._input_layernorm_weight = torch.nn.Parameter(
            torch.ones(self._embedding_dim, dtype=dtype, device=device),
            requires_grad=False,
        )
        self.layer_id = layer_id
        self._input_layernorm_bias = torch.nn.Parameter(
            torch.zeros(self._embedding_dim, dtype=dtype, device=device),
            requires_grad=False,
        )
        self._eps:float = config.rms_norm_eps
        # linear_uvqk
        self._linear_uvqk = torch.nn.Linear(
            self._embedding_dim,
            (self._linear_dim_per_head * 2 + self._attention_dim_per_head * 2) * self._num_heads,
            bias=True,
            dtype=dtype,
            device=device,
        )
        for param in self._linear_uvqk.parameters():
            param.requires_grad = False
            param.copy_(torch.empty_like(param).uniform_(-0.5, 0.5))
        self._linear_uvqk_weight = self._linear_uvqk.weight.T.contiguous()
        
    def uvqk_addmm_impl(self, input_data):
        silu_output_data = self._linear_uvqk(input_data)
        torch.nn.functional.silu(silu_output_data, inplace=True)
        return silu_output_data
    
    @nvtx_annotate("HSTU_MHA")
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        layer_input = x
        normed_input = torch.nn.functional.layer_norm(
            x,
            normalized_shape=[self._embedding_dim],
            weight=self._input_layernorm_weight,
            bias=self._input_layernorm_bias,
            eps=self._eps,
        )
        mixed_uvqk = self.uvqk_addmm_impl(normed_input)
        (user, value, query, key) = torch.split(
            mixed_uvqk,
            self._split_arg_list,
            dim=-1,
        )

        del x

        can_use_backend = False
        try:
            ctx = get_global_ctx()
            _ = ctx.batch
            _ = ctx.attn_backend
            can_use_backend = True
        except AssertionError:
            can_use_backend = False

        if can_use_backend:
            if layer_input.dim() == 3:
                B, T, _ = layer_input.shape
                query = query.view(-1, self._num_heads, self._attention_dim_per_head)
                key = key.view(-1, self._num_heads, self._attention_dim_per_head)
                value = value.view(-1, self._num_heads, self._linear_dim_per_head)
                o = ctx.attn_backend.forward(query, key, value, self.layer_id, ctx.batch)
                o = o.reshape(B, T, self._num_heads * self._attention_dim_per_head)
            else:
                query = query.view(-1, self._num_heads, self._attention_dim_per_head)
                key = key.view(-1, self._num_heads, self._attention_dim_per_head)
                value = value.view(-1, self._num_heads, self._linear_dim_per_head)
                o = ctx.attn_backend.forward(query, key, value, self.layer_id, ctx.batch)
                o = o.reshape(-1, self._num_heads * self._attention_dim_per_head)
        elif layer_input.dim() == 3:
            B, T, _ = layer_input.shape
            value = value.view(B, T, self._num_heads, self._linear_dim_per_head)
            query = query.view(B, T, self._num_heads, self._attention_dim_per_head)
            key = key.view(B, T, self._num_heads, self._attention_dim_per_head)

            o = self.hstu_attn.forward(query, key, value)

            o = o.reshape(B, T, self._num_heads * self._attention_dim_per_head)
        else:
            bs = 1
            try:
                bs = int(get_global_ctx().batch.size)
            except AssertionError:
                bs = 1

            num_tokens = query.size(0)
            if bs > 1 and num_tokens % bs == 0:
                T = num_tokens // bs
                value = value.view(bs, T, self._num_heads, self._linear_dim_per_head)
                query = query.view(bs, T, self._num_heads, self._attention_dim_per_head)
                key = key.view(bs, T, self._num_heads, self._attention_dim_per_head)
                o = self.hstu_attn.forward(query, key, value)

                o = o.reshape(-1, self._num_heads * self._attention_dim_per_head)
            else:
                value = value.view(-1, self._num_heads, self._linear_dim_per_head)
                query = query.view(-1, self._num_heads, self._attention_dim_per_head)
                key = key.view(-1, self._num_heads, self._attention_dim_per_head)

                o = self.hstu_attn.forward(query, key, value)
                o = o.reshape(-1, self._num_heads * self._attention_dim_per_head)

        o = o * user
        return self.o_proj.forward(o)
 

__all__ = ["GatedMLP", "RopeAttn", "MoEMLP", "HSTUAttn"]
