from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch
from minisgl.core import get_global_ctx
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

__all__ = ["HSTUForCausalLM"]
