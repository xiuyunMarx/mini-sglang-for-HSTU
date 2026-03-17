import torch
from minisgl.distributed import set_tp_info
from minisgl.models.config import ModelConfig, RotaryConfig
from minisgl.dlrm_model.dlrm_model import DLRMModel
from minisgl.dlrm_model.dlrm_config import DLRMDatasetConfig

import time
import os

def get_DLRM_model(num_users:int,
    num_layers:int,
                    hidden_dim:int, 
                   num_head:int,
                   vocab_size:int,
                   max_seqlen:int,
                   cache_type: str = "radix",
                   hicache_ratio: float = 2.0,):
    set_tp_info(rank=0, size=1)
    torch.set_default_dtype(torch.float16)
    head_dim = hidden_dim // num_head
    rotary_config = RotaryConfig(
        head_dim=head_dim,
        rotary_dim=head_dim,
        max_position=max_seqlen,
        base=10000.0,
        scaling=None,
    )
    
    config = ModelConfig(
        num_layers= num_layers,
        num_qo_heads=num_head,
        num_kv_heads=num_head,
        head_dim=head_dim,
        hidden_size=hidden_dim,
        vocab_size=vocab_size,
        intermediate_size=hidden_dim * 4,
        rms_norm_eps=1e-6,
        rotary_config=rotary_config,
        hidden_act="silu",
        tie_word_embeddings=False,
        num_experts=0,
        num_experts_per_tok=0,
        moe_intermediate_size=0,
        norm_topk_prob=False,
        model_type="hstu",
        architectures=["HSTUForCausalLM"],
    )
    
    dlrm_config = DLRMDatasetConfig(
        num_users= num_users,
        max_seqlen=max_seqlen,
        max_batch_size= 4,
    )
    
    return DLRMModel(
        model_config=config,
        dlrm_config=dlrm_config,
        cache_type=cache_type,
        hicache_ratio=hicache_ratio,
    )

def test_DLRM_model():
    max_num_users = 36
    max_seqlen = 2048
    initial_history_len = 0
    incremental_length = 2560
    hidden_dim=1024
    num_head=4
    vocab_size=1024000
    num_layers=24
    cache_type = os.getenv("MINISGL_CACHE_TYPE", "radix")
    hicache_ratio = float(os.getenv("MINISGL_HICACHE_RATIO", "2.0"))
    assert torch.cuda.is_available(), "CUDA is required for this test"

    model = get_DLRM_model(
        num_users=max_num_users,
        num_layers=num_layers,
        hidden_dim=hidden_dim,
        num_head=num_head,
        vocab_size=vocab_size,
        max_seqlen=max_seqlen,
        cache_type=cache_type,
        hicache_ratio=hicache_ratio,
    )
    print(f"cache_type={cache_type}, hicache_ratio={hicache_ratio}, initial_stats={model.cache_stats()}")
    
    batch_size = model.dlrm_config.max_batch_size
    user_batches = []
    for i in range(0, max_num_users, batch_size):
        user_batches.append(torch.arange(i, min(i + batch_size, max_num_users), dtype=torch.int32))
        
    user_histories = {
        # uid: torch.randint(
        #     0,
        #     model.config.vocab_size,
        #     (initial_history_len,),
        #     dtype=torch.int32,
        # )
        uid:torch.ones((initial_history_len,), dtype=torch.int32, device="cuda")
        for uid in range(max_num_users)
    }
    start_time = time.perf_counter_ns()
    num_iters = 32
    for idx in range(num_iters):
        batch_user_indices = user_batches[idx % len(user_batches)]

        batch_histories = []
        for uid in batch_user_indices.tolist():
            # new_tokens = torch.randint(
            #     0,
            #     model.config.vocab_size,
            #     (incremental_length,),
            #     dtype=torch.int32,
            # )
            new_tokens = torch.ones((incremental_length,), dtype=torch.int32, device="cuda")
            user_histories[uid] = torch.cat([user_histories[uid], new_tokens], dim=0)

            # Keep only the latest max_seqlen tokens to stay within KV allocation.
            if user_histories[uid].numel() > model.dlrm_config.max_seqlen:
                user_histories[uid] = user_histories[uid][-model.dlrm_config.max_seqlen :]
            batch_histories.append(user_histories[uid])

        batch_lens = {hist.numel() for hist in batch_histories}
        assert len(batch_lens) == 1, "All users in the same batch must have equal history length"
        input_ids = torch.stack(batch_histories, dim=0)

        # Full-vocab next-item ranking scores: [B, vocab_size].
        logits = model.rank_next_items_prefill(histories=input_ids, candidate_ids=None)
        breakpoint()
        print(
            f"Iteration {idx + 1}/{num_iters}, batch_users: {batch_user_indices.tolist()}, "
            f"input_ids shape: {input_ids.shape}, logits shape: {logits.shape}, "
            f"cache_stats: {model.cache_stats()}"
        )
        torch.cuda.synchronize()
    end_time = time.perf_counter_ns()
    total_time_ms = (end_time - start_time) / 1e6
    print(f"Total time for {num_iters} iterations: {total_time_ms:.2f} ms")
    
test_DLRM_model()