"""
Multi-Scale Slot Competition (MSC) for object-aware visual prompting.

Builds coarse / mid / fine views of calibrated SAM features, runs text-conditioned
slot competition at each scale, fuses the reconstructed maps, and returns
enhanced features used by the coarse mask head.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

# Multi-scale fusion: weighted sum, or channel concat + 1x1 conv.
MSC_MS_FUSE_WEIGHTED = "weighted"
MSC_MS_FUSE_CONCAT_CONV = "concat_conv"
MSC_MS_FUSE_CHOICES = (MSC_MS_FUSE_WEIGHTED, MSC_MS_FUSE_CONCAT_CONV)


def _build_grid(h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """
    返回 [1, H, W, 4]，内容为 (y, x, 1-y, 1-x) 的软坐标网格。
    这里不使用绝对像素坐标，而是用 [0,1] 归一化坐标，方便模型在不同分辨率下迁移。
    """
    ys = torch.linspace(0.0, 1.0, steps=h, device=device, dtype=dtype)
    xs = torch.linspace(0.0, 1.0, steps=w, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")  # [H,W]
    grid = torch.stack([yy, xx, 1.0 - yy, 1.0 - xx], dim=-1)  # [H,W,4]
    return grid.unsqueeze(0)  # [1,H,W,4]


class SoftPositionEmbed(nn.Module):
    """
    Soft position embedding（与 SAM_GA/Networks/Slot.py 同源，但做成动态分辨率版）。
    核心思想：将每个空间位置的 4 维坐标特征线性投影到 C 维后，直接加到原特征上。
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.proj = nn.Linear(4, hidden_size)

    def forward(self, x_hw_c: torch.Tensor) -> torch.Tensor:
        """
        x_hw_c: [B, H, W, C]
        """
        b, h, w, c = x_hw_c.shape
        grid = _build_grid(h, w, device=x_hw_c.device, dtype=x_hw_c.dtype)  # [1,H,W,4]
        return x_hw_c + self.proj(grid)  # broadcast to [B,H,W,C]


def spatial_flatten(x_hw_c: torch.Tensor) -> torch.Tensor:
    """
    [B, H, W, C] -> [B, HW, C]
    将二维空间 token 化，便于送入 Slot Attention（其输入按 token 序列组织）。
    """
    b, h, w, c = x_hw_c.shape
    return x_hw_c.view(b, h * w, c)


def spatial_broadcast(slots_bkc: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """
    [B, K, C] -> [B*K, H, W, C]
    将每个 slot 向量复制到整张 HxW 网格，作为“每个 slot 的空间特征图”初始值。
    """
    b, k, c = slots_bkc.shape
    x = slots_bkc.view(b * k, 1, 1, c)
    return x.expand(b * k, h, w, c)


@dataclass
class SlotAttentionOutput:
    slots: torch.Tensor  # [B,K,C]
    attn: torch.Tensor   # [B,K,N]


class SlotAttention(nn.Module):
    """
    Slot Attention core (iterative). 基本实现与 SAM_GA/Networks/Slot.py 一致，
    但额外返回最后一轮的 attention 分配矩阵，便于可视化/监督。
    """

    def __init__(
        self,
        num_slots: int,
        dim: int,
        iters: int = 3,
        mlp_hidden_dim: Optional[int] = None,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.num_slots = int(num_slots)
        self.dim = int(dim)
        self.iters = int(iters)
        self.eps = float(eps)
        self.scale = dim ** -0.5

        self.norm_inputs = nn.LayerNorm(dim)
        self.norm_slots = nn.LayerNorm(dim)
        self.norm_pre_ff = nn.LayerNorm(dim)

        # learnable initialization (same as SAM_GA)
        self.slots_embedding = nn.Embedding(self.num_slots, dim)

        self.project_q = nn.Linear(dim, dim)
        self.project_k = nn.Linear(dim, dim)
        self.project_v = nn.Linear(dim, dim)

        self.gru = nn.GRUCell(dim, dim)

        hidden = max(dim, int(mlp_hidden_dim or dim))
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim),
        )

    def forward(
        self,
        inputs_bnc: torch.Tensor,
        num_slots: Optional[int] = None,
        slot_init: Optional[torch.Tensor] = None,
    ) -> SlotAttentionOutput:
        """
        inputs_bnc: [B, N, C]
        """
        # ---------------------------
        # B: batch size
        # ---------------------------
        b, n, c = inputs_bnc.shape
        k_slots = int(num_slots or self.num_slots)

        x = self.norm_inputs(inputs_bnc)
        k = self.project_k(x)  # [B,N,C]
        v = self.project_v(x)  # [B,N,C]

        # init slots: [B,K,C]
        if slot_init is not None:
            if slot_init.dim() != 3:
                raise ValueError(f"slot_init must be [B,K,C], got shape={tuple(slot_init.shape)}")
            if slot_init.shape[0] != b or slot_init.shape[1] != k_slots or slot_init.shape[2] != c:
                raise ValueError(
                    f"slot_init shape mismatch, expect [{b},{k_slots},{c}], got {tuple(slot_init.shape)}"
                )
            slots = slot_init
        else:
            slot_idx = torch.arange(k_slots, device=inputs_bnc.device)
            # self.slots_embedding(slot_idx): [K,C]
            # unsqueeze(0): [1,K,C]
            slots = self.slots_embedding(slot_idx).unsqueeze(0).expand(b, k_slots, c).contiguous()

        attn = None
        for _ in range(self.iters):
            slots_prev = slots
            slots = self.norm_slots(slots)

            q = self.project_q(slots)  # [B,K,C]
            # dots: [B,K,N]
            dots = torch.einsum("bkc,bnc->bkn", q, k) * self.scale
            # softmax over slots dimension (same as SAM_GA)
            attn = F.softmax(dots, dim=1) + self.eps  # [B,K,N]
            # normalize across tokens for weighted mean (same as SAM_GA)
            attn = attn / attn.sum(dim=-1, keepdim=True)  # [B,K,N]

            # updates[b,k,:] = sum_n attn[b,k,n] * v[b,n,:]
            updates = torch.einsum("bnc,bkn->bkc", v, attn)  # [B,K,C]

            slots = self.gru(
                updates.reshape(b * k_slots, c),
                slots_prev.reshape(b * k_slots, c),
            ).view(b, k_slots, c)
            slots = slots + self.mlp(self.norm_pre_ff(slots))

        assert attn is not None
        return SlotAttentionOutput(slots=slots, attn=attn)


class SlotAttention2D(nn.Module):
    """
    2D feature map wrapper:
      x [B,C,H,W]
        -> add pos emb in HW space
        -> flatten to tokens
        -> SlotAttention (get slots + attn)
        -> broadcast slots to HxW and fuse back to [B,C,H,W]
    """

    def __init__(
        self,
        in_channels: int,
        num_slots: int = 4,
        iters: int = 3,
        mlp_hidden_dim: Optional[int] = None,
        fuse: str = "conv1x1",
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_slots = int(num_slots)
        self.iters = int(iters)

        self.encoder_pos = SoftPositionEmbed(in_channels)
        self.token_mlp = nn.Sequential(
            nn.LayerNorm(in_channels),
            nn.Linear(in_channels, in_channels),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels, in_channels),
        )
        self.slot_attention = SlotAttention(
            num_slots=num_slots,
            dim=in_channels,
            iters=iters,
            mlp_hidden_dim=mlp_hidden_dim,
        )
        self.decoder_pos = SoftPositionEmbed(in_channels)

        if fuse not in ("conv1x1", "sum"):
            raise ValueError(f"Unsupported fuse={fuse}. Use 'conv1x1' or 'sum'.")
        self.fuse = fuse
        if fuse == "conv1x1":
            self.fuse_conv = nn.Conv2d(in_channels * num_slots, in_channels, kernel_size=1, stride=1, padding=0)
        else:
            self.fuse_conv = None

    def forward(
        self,
        x_bchw: torch.Tensor,
        slot_init: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Returns:
          out_bchw: [B,C,H,W]
          extra: dict with slots/attn
        """
        # b: batch size
        b, c, h, w = x_bchw.shape
        assert c == self.in_channels

        # [B,C,H,W] -> [B,H,W,C]
        x = x_bchw.permute(0, 2, 3, 1).contiguous()
        x = self.encoder_pos(x)
        # [B,H,W,C] -> [B,HW,C]
        x = spatial_flatten(x)  # [B,HW,C]
        x = self.token_mlp(x)   # [B,HW,C]

        sa_out = self.slot_attention(x, slot_init=slot_init)  # slots [B,K,C], attn [B,K,HW]
        slots = sa_out.slots
        attn = sa_out.attn

        # attn: [B,K,HW] -> [B,HW,K]
        # slots: [B,K,C]
        # out_tokens[b,hw,:] = sum_k attn[b,k,hw] * slots[b,k,:]
        # => [B,HW,C]
        out_tokens = torch.einsum("bkh,bkc->bhc", attn, slots)  # [B,HW,C]
        # [B,HW,C] -> [B,H,W,C]
        out_hw_c = out_tokens.view(b, h, w, c)
        out_hw_c = self.decoder_pos(out_hw_c)
        fused = out_hw_c.permute(0, 3, 1, 2).contiguous()  # [B,C,H,W]

        extra = {
            "slots": slots,  # [B,K,C]
            "attn": attn,    # [B,K,HW]
        }
        # fused: [B,C,H,W]
        return fused, extra


class FeatureDownsample2x(nn.Module):
    """stride-2 3x3 conv，将特征图空间尺寸减半（如 64→32）。"""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(
            int(channels),
            int(channels),
            kernel_size=3,
            stride=2,
            padding=1,
        )

    def forward(self, x_bchw: torch.Tensor) -> torch.Tensor:
        return self.conv(x_bchw)


class FeatureUpsample2x(nn.Module):
    """双线性 2x 上采样 + 3x3 conv（如 64→128）。"""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(
            int(channels),
            int(channels),
            kernel_size=3,
            stride=1,
            padding=1,
        )

    def forward(self, x_bchw: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(
            x_bchw,
            scale_factor=2,
            mode="bilinear",
            align_corners=False,
        )
        return self.conv(x)


def align_scale_features_to(
    feats: List[torch.Tensor],
    size: Tuple[int, int],
) -> torch.Tensor:
    """
    将各尺度 Slot 输出对齐到同一 (H,W)，堆叠为 [S,B,C,H,W]。
    粗尺度双线性上采样；细尺度 avg_pool 2x 下采样（假定恰为 2 倍关系）。
    """
    if len(feats) != 3:
        raise ValueError(f"Expected 3 scale features, got {len(feats)}")
    h, w = size
    f_coarse, f_mid, f_fine = feats
    f_coarse_up = F.interpolate(
        f_coarse,
        size=(h, w),
        mode="bilinear",
        align_corners=False,
    )
    if f_mid.shape[-2:] != (h, w):
        f_mid = F.interpolate(
            f_mid,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
    fh, fw = f_fine.shape[-2], f_fine.shape[-1]
    if fh == h * 2 and fw == w * 2:
        f_fine_down = F.avg_pool2d(f_fine, kernel_size=2, stride=2)
    else:
        f_fine_down = F.interpolate(
            f_fine,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
    return torch.stack([f_coarse_up, f_mid, f_fine_down], dim=0)


class MultiScaleWeightedFusion(nn.Module):
    """做法 A：各尺度特征已对齐 [S,B,C,H,W] → 加权求和 → [B,C,H,W]。"""

    def __init__(
        self,
        num_scales: int,
        text_dim: Optional[int] = None,
    ):
        super().__init__()
        self.num_scales = int(num_scales)
        if text_dim is not None:
            self.logits = None
            self.text_proj = nn.Linear(int(text_dim), self.num_scales)
        else:
            self.text_proj = None
            self.logits = nn.Parameter(torch.zeros(self.num_scales))

    def forward(
        self,
        feats_sbchw: torch.Tensor,
        text_vec: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            fused [B,C,H,W], weights [B,S]（softmax 后）
        """
        s, b, c, h, w = feats_sbchw.shape
        if self.text_proj is not None and text_vec is not None:
            if text_vec.shape[0] != b:
                raise ValueError(
                    f"text_vec batch {text_vec.shape[0]} != pyramid batch {b}"
                )
            weights = F.softmax(self.text_proj(text_vec), dim=-1)  # [B,S]
            alpha = weights.permute(1, 0).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        else:
            weights = F.softmax(self.logits, dim=0)  # [S]
            alpha = weights.view(s, 1, 1, 1, 1)
        fused = (feats_sbchw * alpha).sum(dim=0)
        if self.text_proj is None:
            weights = weights.unsqueeze(0).expand(b, -1)
        return fused, weights


class MultiScaleConcatConvFusion(nn.Module):
    """做法 B：concat 通道维 → 1x1 conv 压回 C。"""

    def __init__(self, num_scales: int, channels: int):
        super().__init__()
        self.num_scales = int(num_scales)
        self.channels = int(channels)
        self.fuse_conv = nn.Conv2d(
            self.num_scales * self.channels,
            self.channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )

    def forward(self, feats_sbchw: torch.Tensor) -> torch.Tensor:
        s, b, c, h, w = feats_sbchw.shape
        x = feats_sbchw.permute(1, 0, 2, 3, 4).reshape(b, s * c, h, w)
        return self.fuse_conv(x)


class MultiScaleSlotCompetition(nn.Module):
    """
    MSC block: out = x + fused multi-scale slot reconstructions.

    With multi_scale=True (paper default): down / identity / up views, independent
    SlotAttention2D per scale, then weighted or concat_conv fusion.
    """

    def __init__(
        self,
        channels: int,
        num_slots: int = 4,
        iters: int = 3,
        mlp_hidden_dim: Optional[int] = None,
        fuse: str = "conv1x1",
        residual_scale: float = 1.0,
        multi_scale: bool = False,
        ms_num_scales: int = 3,
        ms_fuse: str = MSC_MS_FUSE_WEIGHTED,
        ms_text_weighted: bool = True,
        text_dim: Optional[int] = None,
    ):
        super().__init__()
        self.channels = int(channels)
        self.num_slots = int(num_slots)
        self.multi_scale = bool(multi_scale)
        self.ms_num_scales = int(ms_num_scales)
        if self.multi_scale and self.ms_num_scales != 3:
            raise ValueError(
                f"multi_scale mode requires ms_num_scales=3 (coarse/mid/fine), got {self.ms_num_scales}"
            )
        if ms_fuse not in MSC_MS_FUSE_CHOICES:
            raise ValueError(
                f"ms_fuse must be one of {MSC_MS_FUSE_CHOICES}, got {ms_fuse!r}"
            )
        self.ms_fuse = ms_fuse
        self.ms_text_weighted = bool(ms_text_weighted)
        self.residual_scale = float(residual_scale)

        sa2d_kwargs = dict(
            in_channels=channels,
            num_slots=num_slots,
            iters=iters,
            mlp_hidden_dim=mlp_hidden_dim,
            fuse=fuse,
        )
        if self.multi_scale:
            self.down2 = FeatureDownsample2x(channels)
            self.up2 = FeatureUpsample2x(channels)
            self.sa2d_coarse = SlotAttention2D(**sa2d_kwargs)
            self.sa2d_mid = SlotAttention2D(**sa2d_kwargs)
            self.sa2d_fine = SlotAttention2D(**sa2d_kwargs)
            self.sa2d = None
            td = int(text_dim) if (ms_text_weighted and text_dim is not None) else None
            if self.ms_fuse == MSC_MS_FUSE_WEIGHTED:
                self.ms_fusion: Optional[Union[MultiScaleWeightedFusion, MultiScaleConcatConvFusion]] = (
                    MultiScaleWeightedFusion(
                        num_scales=3,
                        text_dim=td,
                    )
                )
            else:
                self.ms_fusion = MultiScaleConcatConvFusion(
                    num_scales=3,
                    channels=self.channels,
                )
        else:
            self.sa2d = SlotAttention2D(**sa2d_kwargs)
            self.down2 = None
            self.up2 = None
            self.sa2d_coarse = None
            self.sa2d_mid = None
            self.sa2d_fine = None
            self.ms_fusion = None

    def _forward_single_scale(
        self,
        x_bchw: torch.Tensor,
        slot_init: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        assert self.sa2d is not None
        f, extra = self.sa2d(x_bchw, slot_init=slot_init)
        out = x_bchw + self.residual_scale * f
        return out, extra

    def _forward_multi_scale(
        self,
        x_bchw: torch.Tensor,
        slot_init: Optional[torch.Tensor],
        text_vec: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        assert (
            self.down2 is not None
            and self.up2 is not None
            and self.sa2d_coarse is not None
            and self.sa2d_mid is not None
            and self.sa2d_fine is not None
        )
        b, c, h, w = x_bchw.shape

        x_32 = self.down2(x_bchw)
        x_64 = x_bchw
        x_128 = self.up2(x_bchw)

        f_32, extra_32 = self.sa2d_coarse(x_32, slot_init=slot_init)
        f_64, extra_64 = self.sa2d_mid(x_64, slot_init=slot_init)
        f_128, extra_128 = self.sa2d_fine(x_128, slot_init=slot_init)

        f_scale = align_scale_features_to([f_32, f_64, f_128], size=(h, w))

        ms_weights: Optional[torch.Tensor] = None
        if self.ms_fuse == MSC_MS_FUSE_WEIGHTED:
            assert isinstance(self.ms_fusion, MultiScaleWeightedFusion)
            tv = text_vec if self.ms_text_weighted else None
            f, ms_weights = self.ms_fusion(f_scale, text_vec=tv)
        else:
            assert isinstance(self.ms_fusion, MultiScaleConcatConvFusion)
            f = self.ms_fusion(f_scale)

        out = x_bchw + self.residual_scale * f

        slots_all = torch.stack(
            [extra_32["slots"], extra_64["slots"], extra_128["slots"]],
            dim=0,
        )  # [3,B,K,C]
        extra: Dict[str, torch.Tensor] = {
            "slots": extra_64["slots"],
            "attn": extra_64["attn"],
            "slots_all": slots_all,
            "attn_coarse": extra_32["attn"],
            "attn_mid": extra_64["attn"],
            "attn_fine": extra_128["attn"],
            "ms_num_scales": torch.tensor(3, device=x_bchw.device),
        }
        if ms_weights is not None:
            extra["ms_fuse_weights"] = ms_weights
        return out, extra

    def forward(
        self,
        x_bchw: torch.Tensor,
        slot_init: Optional[torch.Tensor] = None,
        text_vec: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if not self.multi_scale:
            return self._forward_single_scale(x_bchw, slot_init=slot_init)
        return self._forward_multi_scale(
            x_bchw, slot_init=slot_init, text_vec=text_vec
        )

