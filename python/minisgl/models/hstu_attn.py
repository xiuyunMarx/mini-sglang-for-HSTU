import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class HSTUAttnModule(nn.Module):
    """
    q,k,v: [T, H, D] (no batch)
    Returns: out [T, H, D]
    Note: implements intra-block local attention and block-summary global attention.
    When causal=True, applies both per-block causal masking and block-level
    causal masking for the global path.
    """
    def __init__(self, num_heads: int, head_dim: int):
        super().__init__()
        self.H = num_heads
        self.D = head_dim
        self.scale = 1.0 / math.sqrt(head_dim)
        # per-head scalar gate (learned)
        self.gate_logit = nn.Parameter(torch.zeros(num_heads))

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                block_size: int = 64, causal: bool = True) -> torch.Tensor:
        has_batch = q.dim() == 4
        if not has_batch:
            q = q.unsqueeze(0)
            k = k.unsqueeze(0)
            v = v.unsqueeze(0)
            
        B_batch, T, H, D = q.shape
        assert H == self.H and D == self.D, "shape mismatch"
        device = q.device

        # pad to whole number of blocks
        n_blocks = (T + block_size - 1) // block_size
        Tpad = n_blocks * block_size
        if Tpad != T:
            pad = torch.zeros((B_batch, Tpad - T, H, D), device=device, dtype=q.dtype)
            q = torch.cat([q, pad], dim=1)
            k = torch.cat([k, pad], dim=1)
            v = torch.cat([v, pad], dim=1)

        # reshape -> [B_batch, B, H, S, D] where B=n_blocks, S=block_size
        B = n_blocks
        q_b = q.view(B_batch, B, block_size, H, D).permute(0, 1, 3, 2, 4)  # [B_batch, B, H, S, D]
        k_b = k.view(B_batch, B, block_size, H, D).permute(0, 1, 3, 2, 4)
        v_b = v.view(B_batch, B, block_size, H, D).permute(0, 1, 3, 2, 4)

        # local attention per (block, head)
        Ql = q_b.reshape(B_batch * B * H, block_size, D)           # [B_batch*B*H, S, D]
        Kl = k_b.reshape(B_batch * B * H, block_size, D)
        Vl = v_b.reshape(B_batch * B * H, block_size, D)
        scores_local = (Ql @ Kl.transpose(-2,-1)) * self.scale  # [B_batch*B*H, S, S]
        if causal:
            tri = torch.triu(torch.ones(block_size, block_size, device=device, dtype=torch.bool), 1)
            scores_local = scores_local.masked_fill(tri.unsqueeze(0), float('-inf'))
        probs_local = F.softmax(scores_local, dim=-1)
        local_out = (probs_local @ Vl).view(B_batch, B, H, block_size, D)  # [B_batch, B, H, S, D]

        # block summaries (mean pooling)
        K_blk = k_b.mean(dim=3)   # [B_batch, B, H, D]
        V_blk = v_b.mean(dim=3)   # [B_batch, B, H, D]

        # global/coarse attention: for each query token (block bq, pos t) attend to all block keys (bk)
        # scores_global[bb, bq, h, t, bk] = q_b[bb,bq,h,t] · K_blk[bb,bk,h]
        scores_global = torch.einsum('b n h t d, b k h d -> b n h t k', q_b, K_blk) * self.scale  # [B_batch, B, H, S, B]
        if causal:
            # Block-level causality: block b_q can only attend blocks <= b_q.
            q_block_ids = torch.arange(B, device=device).view(1, B, 1, 1, 1)
            k_block_ids = torch.arange(B, device=device).view(1, 1, 1, 1, B)
            global_future_mask = k_block_ids > q_block_ids
            scores_global = scores_global.masked_fill(global_future_mask, float('-inf'))

        probs_global = F.softmax(scores_global, dim=-1)
        # context_global[bb, bq, h, t, d] = sum_bk probs_global[bb,bq,h,t,bk] * V_blk[bb,bk,h,d]
        global_ctx = torch.einsum('b n h t k, b k h d -> b n h t d', probs_global, V_blk)  # [B_batch, B, H, S, D]

        # fuse local and global with learned per-head gate (scalar per head)
        gate = torch.sigmoid(self.gate_logit).to(device).view(1, 1, H, 1, 1)  # broadcastable [1,1,H,1,1]
        fused = gate * local_out + (1.0 - gate) * global_ctx    # [B_batch, B, H, S, D]

        # flatten back to [B_batch, Tpad, H, D], remove padding, return [B_batch, T, H, D]
        # fused is [B_batch, B, H, S, D], we want [B_batch, B, S, H, D] -> [B_batch, B*S, H, D]
        out = fused.permute(0, 1, 3, 2, 4).reshape(B_batch, B * block_size, H, D)
        if Tpad != T:
            out = out[:, :T]
            
        if not has_batch:
            out = out.squeeze(0)
            
        return out