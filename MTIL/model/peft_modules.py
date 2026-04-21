import math
from operator import mul
from functools import reduce

import torch
import torch.nn as nn
import torch.nn.functional as F


class TrajLoRAModule(nn.Module):
    """
    Dual-LoRA module for TrajLoRA (Trajectory-aware Residual Subspace LoRA).

    Computes: delta_W = alpha * (A_s @ B_s) + (1 - alpha) * (A_t @ B_t)

    - A_s (lora_A_shared):   frozen, initialized in pretrained subspace W_p
    - B_s (lora_B_shared):   trainable, shared across tasks
    - A_t (lora_A_specific): frozen, initialized in residual subspace (orthogonal to W_p + M_list)
    - B_t (lora_B_specific): trainable, reset each task
    - alpha: parameter-free routing scalar, set at runtime from trajectory embedding
    """

    def __init__(self, in_dim: int, out_dim: int, r_shared: int = 8, r_specific: int = 8,
                 lora_alpha: int = 1, dtype=None):
        super().__init__()

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.r_shared = r_shared
        self.r_specific = r_specific
        self.scaling = lora_alpha / r_shared
        self.dtype = dtype
        self.alpha = 0.5  # updated at runtime by routing

        # Shared LoRA (A_s frozen, B_s trainable)
        self.lora_A_shared = torch.zeros(in_dim, r_shared, dtype=dtype)
        self.lora_B_shared = nn.Parameter(torch.zeros(r_shared, out_dim, dtype=dtype))

        # Specific LoRA (A_t frozen, B_t trainable, reset each task)
        self.lora_A_specific = torch.zeros(in_dim, r_specific, dtype=dtype)
        self.lora_B_specific = nn.Parameter(torch.zeros(r_specific, out_dim, dtype=dtype))

        # Hidden state accumulator for trajectory subspace
        self.register_buffer('accumulated_hidden', None)
        self.register_buffer('num_accumulated_hidden', torch.tensor(0, dtype=torch.long))

    def to(self, *args, **kwargs):
        module = super().to(*args, **kwargs)
        module.lora_A_shared = module.lora_A_shared.to(*args, **kwargs)
        module.lora_A_specific = module.lora_A_specific.to(*args, **kwargs)
        return module

    def set_alpha(self, alpha: float):
        """Set routing coefficient (called each forward pass from trajectory embedding)."""
        self.alpha = float(alpha)

    def reset_specific(self, device=None):
        """Reset specific LoRA (A_t, B_t) at the start of each new task."""
        if device is None:
            device = self.lora_A_specific.device
        self.lora_A_specific = torch.zeros(self.in_dim, self.r_specific, dtype=self.dtype, device=device)
        nn.init.zeros_(self.lora_B_specific)

    def reset_hidden_buffer(self, device=None):
        """Release hidden state accumulation buffer."""
        if device is None:
            device = self.lora_A_specific.device
        self.accumulated_hidden = None
        self.num_accumulated_hidden = torch.tensor(0, dtype=torch.long, device=device)

    def accumulate_hidden(self, x: torch.Tensor):
        """
        Accumulate input hidden states for trajectory subspace construction.
        Mirrors KeepLoRA.accumulate_features() but stores x.T for SVD.
        x: (B, L, d) or (B*L, d)
        """
        x = x.detach().clone()
        if x.dim() == 3:
            x = x.reshape(-1, x.size(-1))
        elif x.dim() != 2:
            raise ValueError(f"Expected 2 or 3 dims, got {x.shape}")

        num_in_batch = x.size(0)
        if self.accumulated_hidden is None:
            self.accumulated_hidden = torch.zeros(
                x.size(1), x.size(0), dtype=self.dtype, device=x.device
            )

        n = self.num_accumulated_hidden
        self.accumulated_hidden = (
            (n / (n + num_in_batch)) * self.accumulated_hidden
            + (1 / (n + num_in_batch)) * x.T.to(dtype=self.dtype)
        )
        self.num_accumulated_hidden = n + num_in_batch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_shared = x @ self.lora_A_shared @ self.lora_B_shared
        out_specific = x @ self.lora_A_specific @ self.lora_B_specific
        return self.scaling * (self.alpha * out_shared + (1.0 - self.alpha) * out_specific)

    def get_delta_weight(self) -> torch.Tensor:
        """Return merged weight delta: scaling * (alpha*A_s@B_s + (1-alpha)*A_t@B_t).T"""
        A_s = self.lora_A_shared.to(self.dtype)
        B_s = self.lora_B_shared.to(self.dtype)
        A_t = self.lora_A_specific.to(self.dtype)
        B_t = self.lora_B_specific.to(self.dtype)
        delta = self.alpha * (A_s @ B_s) + (1.0 - self.alpha) * (A_t @ B_t)
        return self.scaling * delta.T


class KeepLoRA(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, r: int = 8, lora_alpha: int = 8, use_rslora: bool = False, dtype=None):
        super().__init__()

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = r
        self.scaling = lora_alpha / math.sqrt(r) if use_rslora else lora_alpha / r
        self.dtype = dtype

        self.reset_parameters()

    def reset_parameters(self, device=None):
        self.lora_A = torch.zeros(self.in_dim, self.rank, dtype=self.dtype, device=device)
        self.lora_B = nn.Parameter(torch.zeros(self.rank, self.out_dim, dtype=self.dtype, device=device))

        # Feature accumulator for SVD
        self.register_buffer('accumulated_feature_matrix', None)
        self.register_buffer('num_accumulated_samples', torch.tensor(0, dtype=torch.long, device=device))

    def to(self, *args, **kwargs):
        module = super().to(*args, **kwargs)
        module.lora_A = module.lora_A.to(*args, **kwargs)
        return module

    def release_buffer(self):
        """
        Releases the buffers used for accumulating feature statistics.
        """
        if self.accumulated_feature_matrix is not None:
            del self.accumulated_feature_matrix
        if self.num_accumulated_samples is not None:
            del self.num_accumulated_samples

    def accumulate_features(self, x: torch.Tensor):
        x = x.detach().clone()
        if x.dim() == 3:
            _emb_dim = x.size(-1)
            x = x.reshape(-1, _emb_dim)
            num_samples_in_batch = x.size(0)
        elif x.dim() == 2:
            _emb_dim = x.size(-1)
            num_samples_in_batch = x.size(0)
        else:
            raise ValueError(f"Input tensor must have 2 or 3 dimensions, but got shape {x.shape}")
        if _emb_dim != self.in_dim:
            raise ValueError(f"Input feature dimension {_emb_dim} does not match module in_dim {self.in_dim}")

        if self.accumulated_feature_matrix is None:
            self.accumulated_feature_matrix = torch.zeros(x.size(1), x.size(0), dtype=self.dtype, device=x.device)

        current_batch_sum_outer_prod = x.T

        self.accumulated_feature_matrix = (self.num_accumulated_samples / (self.num_accumulated_samples + num_samples_in_batch)) * self.accumulated_feature_matrix + (1 / (self.num_accumulated_samples + num_samples_in_batch)) * current_batch_sum_outer_prod
        self.accumulated_feature_matrix = self.accumulated_feature_matrix.to(dtype=self.dtype)
        self.num_accumulated_samples += num_samples_in_batch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x @ self.lora_A
        x = x @ self.lora_B
        x = self.scaling * x
        return x

    def get_delta_weight(self) -> torch.Tensor:
        lora_A_param = self.lora_A.to(self.dtype)
        lora_B_param = self.lora_B.to(self.dtype)

        delta_W = lora_A_param @ lora_B_param

        return self.scaling * delta_W.T