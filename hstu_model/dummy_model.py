import torch
import torch.nn as nn
from dataclasses import dataclass

# Import mini-sglang core and kvcache components
from minisgl.core import Context, Batch, Req, set_global_ctx, get_global_ctx, SamplingParams
from minisgl.kvcache import create_kvcache_pool
from minisgl.attention import create_attention_backend
from minisgl.models import ModelConfig
# from minisgl.distributed import init_distributed

class DirectQKVAttention(nn.Module):
    def __init__(self, config: ModelConfig, num_pages: int, page_size: int, device: torch.device):
        super().__init__()
        self.config = config
        self.device = device
        
        # 1. Initialize KV Cache Pool
        self.kv_cache = create_kvcache_pool(
            model_config=config,
            num_pages=num_pages,
            page_size=page_size,
            dtype=torch.float16,
            device=device,
        )
        
        # 2. Setup Global Context (required by minisgl operations)
        ctx = Context(page_size=page_size)
        ctx.kv_cache = self.kv_cache
        ctx.page_table = torch.zeros((1024, config.rotary_config.max_position // page_size), dtype=torch.int32, device=device)
        set_global_ctx(ctx)
        
        # 3. Initialize Attention Backend (using flashinfer or trtllm)
        # Assuming flashinfer is installed and supported
        self.attn_backend = create_attention_backend("fi", config)
        ctx.attn_backend = self.attn_backend
        
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, batch: Batch):
        """
        Directly process Q, K, V
        q, k, v shapes should match the backend expectations (usually [num_tokens, num_heads, head_dim])
        """
        # Call the backend directly; it handles KV cache storage and attention computation
        output = self.attn_backend.forward(q, k, v, layer_id, batch)
        return output

# --- TEST CODE ---
def test_direct_qkv():
    # Setup dummy distributed environment if not already initialized
    import os
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29500"
    # init_distributed()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("CUDA is required for FlashInfer/KV Cache.")
        return

    # Define a dummy model config based on Llama/Qwen shape
    @dataclass
    class DummyRotary:
        max_position: int = 4096
        rotary_dim: int = 128
        base: int = 10000
        scaling: dict = None

    @dataclass
    class DummyConfig(ModelConfig):
        num_qo_heads: int = 8
        num_kv_heads: int = 2
        head_dim: int = 128
        num_layers: int = 1
        rotary_config: DummyRotary = DummyRotary()
    
    config = DummyConfig()
    
    # Initialize our custom model
    model = DirectQKVAttention(config, num_pages=16, page_size=1, device=device)
    
    # --- Create a Dummy Batch for Prefill ---
    seq_len = 10
    
    # We mock a request
    from minisgl.kvcache.naive_cache import NaiveCacheHandle
    req = Req(
        input_ids=torch.zeros(seq_len, dtype=torch.int32, device="cpu"),
        table_idx=0,
        cached_len=0,
        output_len=5,
        uid=1,
        sampling_params=SamplingParams(),
        cache_handle=NaiveCacheHandle()
    )
    req.device_len = seq_len
    
    batch = Batch(reqs=[req], phase="prefill")
    batch.padded_reqs = [req]
    batch.size = 1
    batch.out_loc = torch.arange(seq_len, dtype=torch.int32, device=device) # Map to page 0~9
    
    # Create fake AttnMetadata (this structure depends heavily on the backend, e.g., FlashInfer)
    from minisgl.attention.fi import FIMetadata
    batch.attn_metadata = FIMetadata(
        cu_seqlens_q_cpu=torch.tensor([0, seq_len], dtype=torch.int32),
        cu_seqlens_k_cpu=torch.tensor([0, seq_len], dtype=torch.int32),
        cu_seqlens_q_gpu=torch.tensor([0, seq_len], dtype=torch.int32, device=device),
        indices=torch.arange(seq_len, dtype=torch.int32, device=device),
        last_page_len_cpu=torch.tensor([1], dtype=torch.int32),
        num_qo_heads=config.num_qo_heads,
        num_kv_heads=config.num_kv_heads,
        head_dim=config.head_dim,
        page_size=1,
        pos_encoding_mode="NONE", # Assumes RoPE is already applied to Q and K beforehand
        seq_lens_cpu=torch.tensor([seq_len], dtype=torch.int32),
        dtype=torch.float16,
        wrapper=model.attn_backend.prefill_wrapper
    )
    
    model.attn_backend.prepare_metadata(batch)
    
    # --- Generate Fake Q, K, V Inputs ---
    # Shape: [total_tokens, num_heads, head_dim]
    q = torch.randn((seq_len, config.num_qo_heads, config.head_dim), dtype=torch.float16, device=device)
    k = torch.randn((seq_len, config.num_kv_heads, config.head_dim), dtype=torch.float16, device=device)
    v = torch.randn((seq_len, config.num_kv_heads, config.head_dim), dtype=torch.float16, device=device)
    
    # --- Forward Pass ---
    layer_id = 0
    output = model(q, k, v, layer_id, batch)
    
    print("Successfully ran direct Q,K,V attention!")
    print("Output shape:", output.shape) # Should be [seq_len, num_qo_heads, head_dim]

if __name__ == "__main__":
    test_direct_qkv()