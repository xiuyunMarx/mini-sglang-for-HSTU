import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class HSTUAttnModule(nn.Module):
    """
    q,k,v: [T, H, D] (no batch)
    Returns: out [T, H, D]
    Note: implements intra-block local attention and block-summary global attention.
    Does NOT add block-level causal masking (only per-block causal if causal=True).
    """
    def __init__(self, num_heads: int, head_dim: int):
        super().__init__()
        self.H = num_heads
        self.D = head_dim
        self.scale = 1.0 / math.sqrt(head_dim)
        # per-head scalar gate (learned)
        self.gate_logit = nn.Parameter(torch.zeros(num_heads))

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                block_size: int = 64, causal: bool = False) -> torch.Tensor:
        T, H, D = q.shape
        assert H == self.H and D == self.D, "shape mismatch"
        device = q.device

        # pad to whole number of blocks
        n_blocks = (T + block_size - 1) // block_size
        Tpad = n_blocks * block_size
        if Tpad != T:
            pad = torch.zeros((Tpad - T, H, D), device=device, dtype=q.dtype)
            q = torch.cat([q, pad], dim=0)
            k = torch.cat([k, pad], dim=0)
            v = torch.cat([v, pad], dim=0)

        # reshape -> [B, H, S, D] where B=n_blocks, S=block_size
        B = n_blocks
        q_b = q.view(B, block_size, H, D).permute(0,2,1,3)  # [B, H, S, D]
        k_b = k.view(B, block_size, H, D).permute(0,2,1,3)
        v_b = v.view(B, block_size, H, D).permute(0,2,1,3)

        # local attention per (block, head)
        Ql = q_b.reshape(B*H, block_size, D)           # [B*H, S, D]
        Kl = k_b.reshape(B*H, block_size, D)
        Vl = v_b.reshape(B*H, block_size, D)
        scores_local = (Ql @ Kl.transpose(-2,-1)) * self.scale  # [B*H, S, S]
        if causal:
            tri = torch.triu(torch.ones(block_size, block_size, device=device, dtype=torch.bool), 1)
            scores_local = scores_local.masked_fill(tri.unsqueeze(0), float('-inf'))
        probs_local = F.softmax(scores_local, dim=-1)
        local_out = (probs_local @ Vl).view(B, H, block_size, D)  # [B, H, S, D]

        # block summaries (mean pooling)
        K_blk = k_b.mean(dim=2)   # [B, H, D]
        V_blk = v_b.mean(dim=2)   # [B, H, D]

        # global/coarse attention: for each query token (block bq, pos t) attend to all block keys (bk)
        # scores_global[bq, h, t, bk] = q_b[bq,h,t] · K_blk[bk,h]
        scores_global = torch.einsum('b h t d, k h d -> b h t k', q_b, K_blk) * self.scale  # [B, H, S, B]
        probs_global = F.softmax(scores_global, dim=-1)
        # context_global[bq, h, t, d] = sum_bk probs_global[bq,h,t,bk] * V_blk[bk,h,d]
        global_ctx = torch.einsum('b h t k, k h d -> b h t d', probs_global, V_blk)  # [B, H, S, D]

        # fuse local and global with learned per-head gate (scalar per head)
        gate = torch.sigmoid(self.gate_logit).to(device).view(1, H, 1, 1)  # broadcastable [1,H,1,1]
        fused = gate * local_out + (1.0 - gate) * global_ctx    # [B, H, S, D]

        # flatten back to [Tpad, H, D], remove padding, return [T, H, D]
        out = fused.reshape(B * block_size, H, D)
        if Tpad != T:
            out = out[:T]
        return out