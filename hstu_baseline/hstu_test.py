import torch
from minisgl.distributed import set_tp_info
from minisgl.models.config import ModelConfig, RotaryConfig
from minisgl.models.hstu_model import forward_with_kvcache_no_server, forward_decode_only
from dlrm_model import DLRMModel
from dlrm_config import DLRMDatasetConfig

import time
def get_DLRM_model():
    set_tp_info(rank=0, size=1)
    torch.set_default_dtype(torch.float16)
    rotary_config = RotaryConfig(
        head_dim=64,
        rotary_dim=64,
        max_position=4096,
        base=10000.0,
        scaling=None,
    )

    config = ModelConfig(
        num_layers=24,
        num_qo_heads=4,
        num_kv_heads=4,
        head_dim=256,
        hidden_size=1024,
        vocab_size=1000000,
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
        architectures=["HSTUForCausalLM"],
    )
    
    dlrm_config = DLRMDatasetConfig(
        num_users=36,
        max_seqlen=15000,
        max_batch_size=4,
    )
    
    return DLRMModel(model_config=config, dlrm_config=dlrm_config)

def test_DLRM_model():
    model:DLRMModel = get_DLRM_model()
    max_num_users = model.dlrm_config.num_users
    batch_size = model.dlrm_config.max_batch_size
    initial_history_len = 0
    growth_len_per_iter = 2560

    # Keep a per-user history on CPU. Each iteration appends growth_len_per_iter tokens.
    user_histories = {
        uid: torch.randint(
            0,
            model.config.vocab_size,
            (initial_history_len,),
            dtype=torch.int32,
        )
        for uid in range(max_num_users)
    }
    
    user_batches = []
    for i in range(0, max_num_users, batch_size):
        user_batches.append(torch.arange(i, min(i + batch_size, max_num_users), dtype=torch.int32))

    # Optional shared candidate set for candidate-only ranking.
    candidate_k = 1000
    shared_candidate_ids = torch.randint(
        0,
        model.config.vocab_size,
        (candidate_k,),
        dtype=torch.int64,
    )

    start_time = time.perf_counter_ns()
    for idx in range(0, 64):
        user_ids = user_batches[(idx) % len(user_batches)]

        batch_histories = []
        for uid in user_ids.tolist():
            new_tokens = torch.randint(
                0,
                model.config.vocab_size,
                (growth_len_per_iter,),
                dtype=torch.int32,
            )
            user_histories[uid] = torch.cat([user_histories[uid], new_tokens], dim=0)

            # Keep only the latest max_seqlen tokens to stay within KV allocation.
            if user_histories[uid].numel() > model.dlrm_config.max_seqlen:
                user_histories[uid] = user_histories[uid][-model.dlrm_config.max_seqlen :]

            batch_histories.append(user_histories[uid])

        batch_lens = {hist.numel() for hist in batch_histories}
        assert len(batch_lens) == 1, "All users in the same batch must have equal history length"
        input_ids = torch.stack(batch_histories, dim=0)

        # Full-vocab next-item ranking scores: [B, vocab_size].
        logits = model.rank_next_items_prefill(user_ids, input_ids)

        # Candidate-only ranking scores: [B, candidate_k].
        candidate_scores = model.rank_next_items_prefill(
            user_ids,
            input_ids,
            candidate_ids=shared_candidate_ids,
        )

        # Extract top-k from full-vocab ranking.
        topk = 10
        rank_scores, rank_item_ids = torch.topk(logits, k=topk, dim=-1)

        # Extract top-k from candidate-only ranking and map back to item ids.
        cand_rank_scores, cand_rank_pos = torch.topk(candidate_scores, k=topk, dim=-1)
        cand_rank_pos = cand_rank_pos.cpu()
        cand_rank_item_ids = shared_candidate_ids[cand_rank_pos]

        current_len = input_ids.size(1)
        if idx % 16 == 0:
            print(
                f"Iter {idx:02d} | users={user_ids.tolist()} | history_len={current_len} "
                f"| full_top1={rank_item_ids[:, 0].tolist()} | cand_top1={cand_rank_item_ids[:, 0].tolist()}"
            )
        
        torch.cuda.synchronize()
    end_time = time.perf_counter_ns()
    total_time_ms = (end_time - start_time) / 1e6
    print(f"Total time for 64 iterations: {total_time_ms:.2f} ms")
    
test_DLRM_model()