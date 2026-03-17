import torch
from minisgl.distributed import set_tp_info
from minisgl.models.config import ModelConfig, RotaryConfig
from minisgl.dlrm_model.dlrm_model import DLRMModel
from minisgl.dlrm_model.dlrm_config import DLRMDatasetConfig

import time
import os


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
        num_layers=int(os.getenv("MINISGL_TEST_NUM_LAYERS", "4")),
        num_qo_heads=int(os.getenv("MINISGL_TEST_NUM_QO_HEADS", "4")),
        num_kv_heads=int(os.getenv("MINISGL_TEST_NUM_KV_HEADS", "4")),
        head_dim=int(os.getenv("MINISGL_TEST_HEAD_DIM", "64")),
        hidden_size=int(os.getenv("MINISGL_TEST_HIDDEN_SIZE", "256")),
        vocab_size=int(os.getenv("MINISGL_TEST_VOCAB_SIZE", "32768")),
        intermediate_size=int(os.getenv("MINISGL_TEST_INTERMEDIATE_SIZE", "1024")),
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
        num_users=int(os.getenv("MINISGL_TEST_NUM_USERS", "8")),
        max_seqlen=int(os.getenv("MINISGL_TEST_MAX_SEQLEN", "2048")),
        max_batch_size=int(os.getenv("MINISGL_TEST_MAX_BATCH_SIZE", "4")),
    )
    
    return DLRMModel(model_config=config, dlrm_config=dlrm_config)

def test_DLRM_model():
    assert torch.cuda.is_available(), "CUDA is required for this test"
    model:DLRMModel = get_DLRM_model()
    max_num_users = model.dlrm_config.num_users
    batch_size = model.dlrm_config.max_batch_size

    incremental_length = int(os.getenv("MINISGL_TEST_GROWTH_LEN", "128"))
    num_iters = int(os.getenv("MINISGL_TEST_ITERS", "8"))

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

    start_time = time.perf_counter_ns()
    for idx in range(num_iters):
        batch_user_indices = user_batches[idx % len(user_batches)]

        batch_histories = []
        for uid in batch_user_indices.tolist():
            new_tokens = torch.randint(
                0,
                model.config.vocab_size,
                (incremental_length,),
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
        logits = model.rank_next_items_prefill(histories=input_ids, candidate_ids=None)

        print(
            f"Iteration {idx + 1}/{num_iters}, batch_users: {batch_user_indices.tolist()}, "
            f"input_ids shape: {input_ids.shape}, logits shape: {logits.shape}"
        )
        torch.cuda.synchronize()
    end_time = time.perf_counter_ns()
    total_time_ms = (end_time - start_time) / 1e6
    print(f"Total time for {num_iters} iterations: {total_time_ms:.2f} ms")
    
if __name__ == "__main__":
    test_DLRM_model()