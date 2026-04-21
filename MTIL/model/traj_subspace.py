"""
TrajSubspace: Trajectory-aware subspace manager for TrajLoRA.

Manages two types of subspaces:
  1. W_p (pretrained subspace): top-k left singular vectors of pretrained weights W0,
     fixed across all tasks. Captures general navigation skills.
  2. M_list (trajectory subspace list): per-task subspaces extracted from
     H_specific = H - W_p W_p^T H via SVD. Accumulated incrementally.

Gradient projection formula:
  G_proj = G - W_p W_p^T G - sum_{i=1}^{t-1} M_i M_i^T G_proj
"""

import torch
from typing import Dict, List, Optional


class TrajSubspace:
    def __init__(self, layer_names: List[str], log_txt=None, max_rank: int = 128):
        """
        Args:
            layer_names: e.g. ['vit_q', 'vit_k', 'vit_v', 'vit_o',
                                'text_q', 'text_k', 'text_v', 'text_o']
            log_txt: optional logging callable
            max_rank: maximum total rank for M_list (memory control)
        """
        self.layer_names = layer_names
        self.log_txt = log_txt or (lambda s: None)
        self.max_rank = max_rank

        # W_p[layer_name][layer_idx] = Tensor (d, k_p)
        self.Wp_dict: Dict[str, List[torch.Tensor]] = {name: [] for name in layer_names}

        # M_list[layer_name][layer_idx] = Tensor (d, k_m)  (grows across tasks)
        self.M_list: Dict[str, List[torch.Tensor]] = {name: [] for name in layer_names}

    # -------------------------------------------------------------------------
    # W_p initialization (called once before task 1)
    # -------------------------------------------------------------------------

    def init_pretrained_subspace(
        self,
        weight_dict: Dict[str, List[torch.Tensor]],
        rank_ratio: float = 0.5,
    ):
        """
        Extract W_p from pretrained weights W0 via SVD top-k columns.

        Args:
            weight_dict: {layer_name: [W_layer0, W_layer1, ...]}
                         Each W is a 2D tensor (d_out, d_in) or (d_in, d_out).
                         We always SVD on W.float() and take left singular vectors.
            rank_ratio: fraction of singular values to keep (0 < rank_ratio <= 1)
        """
        for layer_name in self.layer_names:
            if layer_name not in weight_dict:
                continue
            self.Wp_dict[layer_name] = []
            for W in weight_dict[layer_name]:
                W_f = W.clone().detach().float()
                # Ensure W is (d_out, d_in); SVD left vectors are (d_out, *)
                U, S, Vh = torch.linalg.svd(W_f, full_matrices=False)
                k = max(1, int(rank_ratio * S.shape[0]))
                self.Wp_dict[layer_name].append(U[:, :k].cpu())
                self.log_txt(f"[TrajSubspace] W_p init {layer_name} layer {len(self.Wp_dict[layer_name])}: rank={k}/{S.shape[0]}")

    # -------------------------------------------------------------------------
    # M_list update (called after each task)
    # -------------------------------------------------------------------------

    def update_traj_subspace(
        self,
        hidden_matrix_dict: Dict[str, List[torch.Tensor]],
        threshold: float = 0.85,
    ):
        """
        Extract current-task trajectory subspace M_t from H_specific and
        incrementally update M_list with orthogonalization.

        Args:
            hidden_matrix_dict: {layer_name: [H_layer0, H_layer1, ...]}
                                 H is accumulated hidden state matrix (d_in, B*L)
            threshold: variance explained threshold for rank selection
        """
        for layer_name in self.layer_names:
            if layer_name not in hidden_matrix_dict:
                continue

            hidden_list = hidden_matrix_dict[layer_name]

            # Ensure M_list has enough slots
            while len(self.M_list[layer_name]) < len(hidden_list):
                self.M_list[layer_name].append(None)

            for i, H in enumerate(hidden_list):
                if H is None:
                    continue

                H_f = H.clone().detach().float()

                # Remove W_p direction: H_specific = H - W_p W_p^T H
                if len(self.Wp_dict[layer_name]) > i:
                    Wp = self.Wp_dict[layer_name][i].to(H_f.device)
                    H_specific = H_f - Wp @ (Wp.T @ H_f)
                else:
                    H_specific = H_f

                # SVD of H_specific
                U, S, Vh = torch.linalg.svd(H_specific, full_matrices=False)
                sval_total = (S ** 2).sum()
                if sval_total < 1e-10:
                    self.log_txt(f"[TrajSubspace] Skip {layer_name} layer {i+1}: zero activation")
                    continue

                sval_ratio = (S ** 2) / sval_total
                k = int(torch.sum(torch.cumsum(sval_ratio, dim=0) < threshold).item())
                k = max(1, k)
                M_new = U[:, :k].cpu()

                # Incremental orthogonalization
                M_old = self.M_list[layer_name][i]
                if M_old is None:
                    self.M_list[layer_name][i] = M_new
                else:
                    M_old_dev = M_old.to(M_new.device)
                    # Remove already-captured directions
                    M_res = M_new - M_old_dev @ (M_old_dev.T @ M_new)
                    res_norm = M_res.norm()
                    if res_norm > 1e-6:
                        U2, _, _ = torch.linalg.svd(M_res, full_matrices=False)
                        M_combined = torch.cat([M_old_dev, U2[:, :k]], dim=1)
                        # Memory control: cap at max_rank
                        if M_combined.shape[1] > self.max_rank:
                            M_combined = M_combined[:, :self.max_rank]
                        self.M_list[layer_name][i] = M_combined.cpu()
                    else:
                        self.log_txt(f"[TrajSubspace] Skip update {layer_name} layer {i+1}: residual too small")

                cur_rank = self.M_list[layer_name][i].shape[1]
                d = self.M_list[layer_name][i].shape[0]
                self.log_txt(f"[TrajSubspace] M_list {layer_name} layer {i+1}: rank={cur_rank}/{d}")

    # -------------------------------------------------------------------------
    # Gradient projection
    # -------------------------------------------------------------------------

    def project_gradient(
        self,
        G: torch.Tensor,
        layer_name: str,
        layer_idx: int,
    ) -> torch.Tensor:
        """
        Project gradient G to residual subspace:
          G_proj = G - W_p W_p^T G - sum_i M_i M_i^T G_proj

        Args:
            G: gradient tensor (d_in, d_out) — same shape as lora_A^T @ lora_B^T
            layer_name: e.g. 'vit_q'
            layer_idx: block index

        Returns:
            G_proj: projected gradient, same shape as G
        """
        G_proj = G.clone()

        # 1. Remove pretrained subspace W_p
        if (layer_name in self.Wp_dict
                and layer_idx < len(self.Wp_dict[layer_name])):
            Wp = self.Wp_dict[layer_name][layer_idx].to(G.device, dtype=G.dtype)
            G_proj = G_proj - Wp @ (Wp.T @ G_proj)

        # 2. Remove accumulated trajectory subspaces M_list
        if layer_name in self.M_list:
            for M in self.M_list[layer_name]:
                if M is None:
                    continue
                M = M.to(G.device, dtype=G.dtype)
                G_proj = G_proj - M @ (M.T @ G_proj)

        return G_proj

    # -------------------------------------------------------------------------
    # Accessors
    # -------------------------------------------------------------------------

    def get_Wp(self, layer_name: str, layer_idx: int) -> Optional[torch.Tensor]:
        """Return W_p for a given layer, or None if not initialized."""
        if (layer_name in self.Wp_dict
                and layer_idx < len(self.Wp_dict[layer_name])):
            return self.Wp_dict[layer_name][layer_idx]
        return None

    def get_Wp_list(self, layer_name: str) -> List[torch.Tensor]:
        """Return all W_p tensors for a layer."""
        return self.Wp_dict.get(layer_name, [])

    def get_projection_matrix(self, layer_name: str, layer_idx: int) -> Optional[torch.Tensor]:
        """Return W_p @ W_p^T for a given layer (used in shared LoRA init)."""
        Wp = self.get_Wp(layer_name, layer_idx)
        if Wp is None:
            return None
        return Wp @ Wp.T
