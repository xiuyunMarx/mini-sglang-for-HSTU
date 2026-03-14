from typing import Tuple

import torch

from .base import BaseOP


class RMSNorm(BaseOP):
    def __init__(self, size: int, eps: float) -> None:
        from flashinfer import rmsnorm

        self.eps = eps
        self.weight = torch.empty(size, device="cuda", dtype=torch.float16)
        self.rmsnorm = rmsnorm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rmsnorm(x, self.weight, self.eps)

    def forward_inplace(self, x: torch.Tensor) -> None:
        self.rmsnorm(x, self.weight, self.eps, out=x)


class RMSNormFused(BaseOP):
    def __init__(self, size: int, eps: float) -> None:
        from flashinfer import fused_add_rmsnorm, rmsnorm

        self.eps = eps
        self.weight = torch.empty(size, device="cuda", dtype=torch.float16)
        self.rmsnorm = rmsnorm
        self.fused_add_rmsnorm = fused_add_rmsnorm

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            original_shape = x.shape
            x_2d = x.view(-1, x.shape[-1])
            out = self.rmsnorm(x_2d, self.weight, self.eps)
            return out.view(original_shape), x
        
        original_shape = x.shape
        x_2d = x.view(-1, x.shape[-1])
        residual_2d = residual.view(-1, residual.shape[-1])
        self.fused_add_rmsnorm(x_2d, residual_2d, self.weight, self.eps)
        return x_2d.view(original_shape), residual_2d.view(original_shape)
