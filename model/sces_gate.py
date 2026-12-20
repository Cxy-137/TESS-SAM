"""Spatial--Channel Enhancement--Suppression (SCES) Gate."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SCESGate(nn.Module):
    """
    Text-conditioned signed spatial--channel modulation (paper: SCES Gate).

    Spatial gate g_s from cosine relevance; channel gate g_c from an MLP.
    Signed residual coefficient R_sc = 2(g_s ⊗ g_c) - 1; features are modulated as
    X̃ = X ⊙ (1 + γ R_sc) with γ = gate_scale (default 0.5).
    """

    def __init__(
        self,
        image_dim: int,
        text_dim: int,
        proj_dim: int = 256,
        tau: float = 1.0,
        alpha: float = 1.0,
        beta: float = 0.0,
        gate_scale: float = 0.5,
        channel_mlp_hidden: Optional[int] = None,
        use_spatial_gate: bool = True,
        use_channel_gate: bool = True,
    ):
        super().__init__()
        self.use_spatial_gate = bool(use_spatial_gate)
        self.use_channel_gate = bool(use_channel_gate)

        self.image_proj = nn.Conv2d(image_dim, proj_dim, kernel_size=1, bias=False)
        self.text_proj = nn.Linear(text_dim, proj_dim, bias=False)

        hidden = channel_mlp_hidden if channel_mlp_hidden is not None else max(text_dim, image_dim)
        self.text_channel_mlp = nn.Sequential(
            nn.Linear(text_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, image_dim),
        )

        self.tau = tau
        self.alpha = alpha
        self.beta = beta
        self.gate_scale = gate_scale

        if not self.use_spatial_gate:
            for p in self.image_proj.parameters():
                p.requires_grad = False
            for p in self.text_proj.parameters():
                p.requires_grad = False
        if not self.use_channel_gate:
            for p in self.text_channel_mlp.parameters():
                p.requires_grad = False

    def forward(self, image_embeddings: torch.Tensor, text_embeddings: torch.Tensor) -> torch.Tensor:
        if text_embeddings.dim() == 3:
            text_embeddings = text_embeddings[:, 0, :]

        b, c, h, w = image_embeddings.shape
        device = image_embeddings.device
        dtype = image_embeddings.dtype

        if self.use_spatial_gate:
            v = self.image_proj(image_embeddings)
            q = self.text_proj(text_embeddings)
            v = F.normalize(v, dim=1)
            q = F.normalize(q, dim=-1).unsqueeze(-1).unsqueeze(-1)
            cosine_map = (v * q).sum(dim=1, keepdim=True)
            g_s = torch.sigmoid((cosine_map / self.tau) * self.alpha + self.beta)
        else:
            g_s = None

        if self.use_channel_gate:
            g_c = self.text_channel_mlp(text_embeddings)
            g_c = torch.sigmoid(g_c).unsqueeze(-1).unsqueeze(-1)
        else:
            g_c = None

        if g_s is not None and g_c is not None:
            g = g_s * g_c
        elif g_s is not None:
            g = g_s
        elif g_c is not None:
            g = g_c
        else:
            g = torch.full((b, 1, h, w), 0.5, device=device, dtype=dtype)

        m = 1.0 + self.gate_scale * (2.0 * g - 1.0)
        return image_embeddings * m
