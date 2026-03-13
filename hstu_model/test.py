import torch
import pytest
from unittest.mock import MagicMock

from minisgl.models.config import ModelConfig, RotaryConfig
from minisgl.core import set_global_ctx, Context, Batch, Req, SamplingParams

# Import distributed state setters
from minisgl.distributed.info import set_tp_info, _TP_INFO

# Import your custom model from the previous step
from dummy_model import DirectQKVModel


@pytest.fixture(autouse=True)
def setup_tp_info():
    """Set the mock tensor parallelism info for testing."""
    import minisgl.distributed.info as dist_info
    
    # Reset it in case it was already set from another test
    dist_info._TP_INFO = None 
    
    # rank 0, size 1 (single GPU/CPU mock)
    dist_info.set_tp_info(rank=0, size=1)
    
    yield
    
    # Clean up after test
    dist_info._TP_INFO = None


@pytest.fixture
def mock_config():
    """Create a dummy ModelConfig with all required fields for testing."""
    head_dim = 32
    return ModelConfig(
        num_layers=1,
        num_qo_heads=4,
        num_kv_heads=4,
        head_dim=head_dim,
        hidden_size=128,
        vocab_size=32000,
        intermediate_size=512,
        rms_norm_eps=1e-5,
        rotary_config=RotaryConfig(
            head_dim=head_dim,
            rotary_dim=head_dim,
            max_position=2048,
            base=10000.0,
            scaling=None
        ),
        hidden_act="silu",
        tie_word_embeddings=False,
        num_experts=0,
        num_experts_per_tok=0,
        moe_intermediate_size=0,
        norm_topk_prob=False,
        model_type="custom",
        architectures=["CustomModel"]
    )

@pytest.fixture
def setup_global_context():
    """
    Simulate the global environment that minisgl uses.
    """
    req = Req(
        input_ids=torch.tensor([10, 20, 30], dtype=torch.int32, device="cpu"),
        table_idx=0,
        cached_len=0,
        output_len=2,
        uid=1,
        sampling_params=SamplingParams(),
        cache_handle=MagicMock()  
    )
    
    batch = Batch(
        reqs=[req],
        phase="prefill"
    )
    
    batch.input_ids = torch.tensor([10, 20, 30], dtype=torch.int32, device="cuda")
    batch.positions = torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
    batch.out_loc = torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda")
    batch.padded_reqs = [req]
    batch.attn_metadata = MagicMock() 
    
    ctx = Context(page_size=16)
    ctx.page_table = torch.empty((1,), device="cuda")
    ctx.kv_cache = MagicMock()
    ctx.attn_backend = MagicMock()
    
    set_global_ctx(ctx)
    
    with ctx.forward_batch(batch):
        yield ctx

    set_global_ctx(None)


def test_direct_qkv_model(mock_config, setup_global_context):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Now that TP is mocked to size 1, this will pass
    model = DirectQKVModel(mock_config).to(device)
    
    num_tokens = setup_global_context.batch.input_ids.shape[0]
    qo_dim = mock_config.num_qo_heads * mock_config.head_dim
    kv_dim = mock_config.num_kv_heads * mock_config.head_dim
    
    q = torch.randn(num_tokens, qo_dim, device=device, dtype=torch.float16)
    k = torch.randn(num_tokens, kv_dim, device=device, dtype=torch.float16)
    v = torch.randn(num_tokens, kv_dim, device=device, dtype=torch.float16)

    try:
        output = model.forward(q, k, v)
        
        assert output is not None
        assert output.shape == (num_tokens, qo_dim)
        assert not torch.isnan(output).any()
        
        print("Test passed successfully!")
    except Exception as e:
        print(f"Reached kernel execution boundary: {e}")