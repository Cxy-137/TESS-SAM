"""TESS-SAM: TESCC (SCES + HNRCL) and MSC on top of EVF-SAM / BEiT-3 + SAM."""
from typing import List, Optional
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel, AutoConfig, AutoModelForCausalLM
from .segment_anything import build_sam_vit_h
from .unilm.beit3.modeling_utils import BEiT3Wrapper, _get_base_config, _get_large_config
from .configuration_tess import TessConfig
from .sces_gate import SCESGate
from .msc import (
    MSC_MS_FUSE_CHOICES,
    MSC_MS_FUSE_CONCAT_CONV,
    MSC_MS_FUSE_WEIGHTED,
    MultiScaleSlotCompetition,
)


def pool_text_tail_sequence(
    encoder_seq: torch.Tensor,
    attention_masks: torch.Tensor,
) -> torch.Tensor:
    """
    Take the last L_text positions of encoder_out (text segment in BEiT-3) and pool to one vector per row.

    Same convention as evfsam/EVF-SAM: encoder_out[:, -L_text:, :] aligns with attention_masks.
    attention_masks: [B, L_text] with 1 (or True) = valid token, 0 = pad.
    Returns: [B, H]
    """
    L_text = attention_masks.shape[1]
    text_seq = encoder_seq[:, -L_text:, :]
    mask = attention_masks.unsqueeze(-1).to(dtype=text_seq.dtype)
    denom = mask.sum(dim=1).clamp(min=1e-6)
    return (text_seq * mask).sum(dim=1) / denom


def masked_mean_text_tokens(
    text_seq: torch.Tensor,
    attention_masks: torch.Tensor,
) -> torch.Tensor:
    """text_seq [B,L,H]，与 attention_masks [B,L] 对齐；mask 为 1（或 True）表示有效 token。"""
    mask = attention_masks.unsqueeze(-1).to(dtype=text_seq.dtype)
    denom = mask.sum(dim=1).clamp(min=1e-6)
    return (text_seq * mask).sum(dim=1) / denom


class TextTailAttentionPooler(nn.Module):
    """
    Attention mask: [B,L,1]从0/1变成分数
    Attention pooling：a_i = score(h_i)，alpha = softmax(a)（padding 处掩码），t = sum alpha_i * h_i。
    mode=fuse 时：t = Linear([mean(h), attn_pool(h)])，更稳。
    """

    def __init__(self, hidden_size: int, mode: str):
        super().__init__()
        assert mode in ("attn", "fuse")
        self.mode = mode
        self.score_net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )
        if mode == "fuse":
            self.fuse = nn.Linear(hidden_size * 2, hidden_size)

    def forward(self, encoder_seq: torch.Tensor, attention_masks: torch.Tensor) -> torch.Tensor:
        L_text = attention_masks.shape[1]
        text_seq = encoder_seq[:, -L_text:, :]
        if attention_masks.dtype == torch.bool:
            mask_bool = attention_masks
        else:
            mask_bool = attention_masks > 0

        scores = self.score_net(text_seq)
        scores = scores.masked_fill(~mask_bool.unsqueeze(-1), -1e4)
        alpha = torch.softmax(scores, dim=1)
        text_attn = (alpha * text_seq).sum(dim=1)

        if self.mode == "attn":
            return text_attn

        text_mean = masked_mean_text_tokens(text_seq, attention_masks)
        return self.fuse(torch.cat([text_mean, text_attn], dim=-1))


def dice_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_masks: float,
    scale=1000,  # 与 logits 量级对齐，避免数值问题（原注释曾写 100000.0）
    eps=1e-6,
):
    """
    Compute the DICE loss, similar to generalized IOU for masks
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    """
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1, 2)
    targets = targets.flatten(1, 2)
    numerator = 2 * (inputs / scale * targets).sum(-1)
    denominator = (inputs / scale).sum(-1) + (targets / scale).sum(-1)
    loss = 1 - (numerator + eps) / (denominator + eps)
    loss = loss.sum() / (num_masks + 1e-8)
    return loss


def sigmoid_ce_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_masks: float,
):
    """
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    Returns:
        Loss tensor
    """
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    loss = loss.flatten(1, 2).mean(1).sum() / (num_masks + 1e-8)
    return loss


class TessSamModel(PreTrainedModel):
    """TESS-SAM referring segmentation model (BEiT-3 multimodal encoder + SAM)."""

    config_class = TessConfig

    def __init__(
        self,
        config,
        **kwargs
    ):
        super(TessSamModel, self).__init__(config)

        self.config = config
        self.vision_pretrained = kwargs.get("vision_pretrained", None)
        self.encoder_pretrained = kwargs.get("encoder_pretrained", None)
        self.dice_loss_weight = kwargs.get("dice_loss_weight", 1.0)
        self.bce_loss_weight = kwargs.get("bce_loss_weight", 1.0)
        self.train_mask_decoder = kwargs.get("train_mask_decoder", False)
        self.train_prompt_encoder = kwargs.get("train_prompt_encoder", False)
        self.freeze_mm_extractor = kwargs.get("freeze_mm_extractor", False)
        self.train_full_beit_encoder = kwargs.get("train_full_beit_encoder", False)
        self.unfreeze_beit_last_n = int(kwargs.get("unfreeze_beit_last_n", 0))
        self.unfreeze_sam_last_n = int(kwargs.get("unfreeze_sam_last_n", 0))
        self.sam_batch_image_encoder = kwargs.get("sam_batch_image_encoder", False)
        self.sam_disable_empty_cache = kwargs.get("sam_disable_empty_cache", False)
        self.hnrcl_loss_weight = kwargs.get(
            "hnrcl_loss_weight", getattr(config, "hnrcl_loss_weight", 0.0)
        )
        self.hnrcl_dim = kwargs.get("hnrcl_dim", getattr(config, "hnrcl_dim", 256))
        self.hnrcl_dynamic_reweight = kwargs.get(
            "hnrcl_dynamic_reweight", getattr(config, "hnrcl_dynamic_reweight", True)
        )
        self.hnrcl_weight_detach = kwargs.get(
            "hnrcl_weight_detach", getattr(config, "hnrcl_weight_detach", True)
        )
        self.hnrcl_weight_smooth = kwargs.get(
            "hnrcl_weight_smooth", getattr(config, "hnrcl_weight_smooth", 0.0)
        )
        self.hnrcl_hard_warmup_epochs = kwargs.get(
            "hnrcl_hard_warmup_epochs", getattr(config, "hnrcl_hard_warmup_epochs", 0.0)
        )
        self.hnrcl_tau_start = kwargs.get(
            "hnrcl_tau_start", getattr(config, "hnrcl_tau_start", 2.0)
        )
        self.hnrcl_tau_end = kwargs.get(
            "hnrcl_tau_end", getattr(config, "hnrcl_tau_end", 10.0)
        )
        self.hnrcl_tau_warmup_epochs = kwargs.get(
            "hnrcl_tau_warmup_epochs", getattr(config, "hnrcl_tau_warmup_epochs", 0.0)
        )
        self.prompt_use_hnrcl_text = kwargs.get("prompt_use_hnrcl_text", True)
        self.prompt_hnrcl_detach = kwargs.get("prompt_hnrcl_detach", False)
        self.use_msc_mask_prompt = kwargs.get("use_msc_mask_prompt", False)
        self.use_msc_loss = kwargs.get("use_msc_loss", False)
        self.msc_loss_weight = kwargs.get("msc_loss_weight", 1.0)
        self.msc_use_text_slot_init = kwargs.get("msc_use_text_slot_init", True)
        self.msc_multi_scale = bool(kwargs.get("msc_multi_scale", False))
        self.msc_ms_num_scales = int(kwargs.get("msc_ms_num_scales", 3))
        self.msc_ms_fuse = kwargs.get("msc_ms_fuse", MSC_MS_FUSE_WEIGHTED)
        self.msc_ms_text_weighted = bool(kwargs.get("msc_ms_text_weighted", True))
        self.msc_num_slots = int(
            kwargs.get("msc_num_slots", getattr(config, "msc_num_slots", 4))
        )
        if self.msc_num_slots < 1:
            raise ValueError(f"msc_num_slots must be >= 1, got {self.msc_num_slots}")
        self.sces_use_spatial = bool(
            kwargs.get(
                "sces_use_spatial",
                getattr(config, "sces_use_spatial", True),
            )
        )
        self.sces_use_channel = bool(
            kwargs.get(
                "sces_use_channel",
                getattr(config, "sces_use_channel", True),
            )
        )
        self.text_tail_pooling = kwargs.get(
            "text_tail_pooling",
            getattr(config, "text_tail_pooling", "mean"),
        )
        if self.unfreeze_beit_last_n < 0:
            raise ValueError("unfreeze_beit_last_n must be >= 0")
        if self.train_full_beit_encoder and self.unfreeze_beit_last_n > 0:
            raise ValueError(
                "train_full_beit_encoder and unfreeze_beit_last_n are mutually exclusive; "
                "use only --train-full-beit-encoder for full BEiT-3 pathway training."
            )
        if self.train_full_beit_encoder and not self.freeze_mm_extractor:
            print(
                "[FreezeCtrl] Warning: --train-full-beit-encoder is set; "
                "--no-freeze-mm-extractor is redundant and ignored for BEiT-3."
            )
        if self.unfreeze_sam_last_n < 0:
            raise ValueError("unfreeze_sam_last_n must be >= 0")
        self.train_sam_image_encoder = self.unfreeze_sam_last_n > 0
        self.train_beit_encoder = (
            self.train_full_beit_encoder
            or self.unfreeze_beit_last_n > 0
            or (not self.freeze_mm_extractor)
        )
        self.initialize_evf_modules(config)


    def _get_beit_encoder_layers(self):
        encoder = self.mm_extractor.beit3.encoder
        for attr in ("layers", "blocks"):
            maybe_layers = getattr(encoder, attr, None)
            if isinstance(maybe_layers, (nn.ModuleList, list, tuple)):
                return list(maybe_layers)
        raise AttributeError("Cannot locate BEiT-3 encoder layers (expected encoder.layers or encoder.blocks).")

    def _unfreeze_beit_last_n_layers(self, n: int):
        if n <= 0:
            return 0, 0
        layers = self._get_beit_encoder_layers()
        total = len(layers)
        keep = min(n, total)
        for layer in layers[-keep:]:
            for p in layer.parameters():
                p.requires_grad = True
        return keep, total

    def _unfreeze_full_beit_encoder(self):
        """Unfreeze vision_embed, text_embed, and the full encoder submodule."""
        beit3 = self.mm_extractor.beit3
        parts = (
            ("vision_embed", beit3.vision_embed),
            ("text_embed", beit3.text_embed),
            ("encoder", beit3.encoder),
        )
        trainable, total = 0, 0
        for name, module in parts:
            n_mod = sum(p.numel() for p in module.parameters())
            for p in module.parameters():
                p.requires_grad = True
            total += n_mod
            trainable += n_mod
            print(f"[FreezeCtrl] BEiT-3 {name}: unfroze {n_mod / 1e6:.2f}M params")
        enc_layers = len(self._get_beit_encoder_layers())
        return trainable, total, enc_layers

    def _unfreeze_sam_last_n_blocks(self, n: int):
        if n <= 0:
            return 0, 0
        blocks = list(self.visual_model.image_encoder.blocks)
        total = len(blocks)
        keep = min(n, total)
        for block in blocks[-keep:]:
            for p in block.parameters():
                p.requires_grad = True
        return keep, total

    def _forward_sam_image_encoder_last_n_grad(self, pixel_values: torch.FloatTensor) -> torch.Tensor:
        """
        仅让 SAM image_encoder 最后 N 个 block 建图并参与反传。
        前面 block 在 no_grad 下运行以节省显存。
        """
        enc = self.visual_model.image_encoder
        n = int(self.unfreeze_sam_last_n)
        blocks = list(enc.blocks)
        total = len(blocks)
        if n <= 0:
            with torch.no_grad():
                return enc(pixel_values)
        keep = min(n, total)
        split = total - keep

        x = enc.patch_embed(pixel_values)
        if enc.pos_embed is not None:
            x = x + enc.pos_embed

        if split > 0:
            with torch.no_grad():
                for blk in blocks[:split]:
                    x = blk(x)
            x = x.detach()

        for blk in blocks[split:]:
            x = blk(x)

        dtype = x.dtype
        if dtype == torch.float16:
            with torch.autocast(device_type="cuda", dtype=torch.float32):
                x = enc.neck(x.permute(0, 3, 1, 2))
            x = x.to(dtype)
        else:
            x = enc.neck(x.permute(0, 3, 1, 2))
        return x

    def initialize_evf_modules(self, config):
        if config.sam_scale=="huge":
            self.visual_model = build_sam_vit_h(self.vision_pretrained)
        else:
            raise NotImplementedError

        for param in self.visual_model.parameters():
            param.requires_grad = False
        if self.train_mask_decoder:
            self.visual_model.mask_decoder.train()
            for param in self.visual_model.mask_decoder.parameters():
                param.requires_grad = True
        if self.train_prompt_encoder:
            self.visual_model.prompt_encoder.train()
            for param in self.visual_model.prompt_encoder.parameters():
                param.requires_grad = True
        sam_unfrozen, sam_total = self._unfreeze_sam_last_n_blocks(self.unfreeze_sam_last_n)
        if sam_unfrozen > 0:
            print(f"[FreezeCtrl] SAM image_encoder: unfroze last {sam_unfrozen}/{sam_total} blocks")
        print(f"[FreezeCtrl] SAM image_encoder grad_enabled={self.train_sam_image_encoder}")

        if self.config.mm_extractor_scale == "base":
            beit_config = _get_base_config()
        elif self.config.mm_extractor_scale == "large":
            beit_config = _get_large_config()
        else:
            raise AttributeError(f"model config should contain key 'mm_extractor_scale', with value 'base' or 'large'.")

        self.mm_extractor = BEiT3Wrapper(beit_config)
        if self.encoder_pretrained is not None:
            beit_state_dict = torch.load(self.encoder_pretrained)["model"]
            self.mm_extractor.load_state_dict(
                beit_state_dict,
                strict=False
            )

        if self.train_full_beit_encoder:
            for param in self.mm_extractor.parameters():
                param.requires_grad = False
            _, _, enc_layers = self._unfreeze_full_beit_encoder()
            print(
                f"[FreezeCtrl] BEiT-3 full pathway: vision_embed + text_embed + "
                f"encoder (layers={enc_layers}, embed_positions, layer_norm, ...)"
            )
        elif self.unfreeze_beit_last_n > 0:
            for param in self.mm_extractor.parameters():
                param.requires_grad = False
            beit_unfrozen, beit_total = self._unfreeze_beit_last_n_layers(self.unfreeze_beit_last_n)
            print(f"[FreezeCtrl] BEiT-3 encoder: unfroze last {beit_unfrozen}/{beit_total} layers")
        else:
            for param in self.mm_extractor.parameters():
                param.requires_grad = not self.freeze_mm_extractor
            beit_unfrozen, beit_total = 0, self.mm_extractor.get_num_layers()
        print(f"[FreezeCtrl] BEiT-3 grad_enabled={self.train_beit_encoder}")

        in_dim = config.hidden_size
        assert in_dim==beit_config.encoder_embed_dim, \
            f"projection layer dim {in_dim} mismatch with mm_extractor dim {beit_config.encoder_embed_dim}"
        out_dim = config.out_dim

        tp_mode = self.text_tail_pooling
        if tp_mode not in ("mean", "attn", "fuse"):
            raise ValueError(
                f"text_tail_pooling must be one of mean|attn|fuse, got {tp_mode!r}"
            )
        if tp_mode == "mean":
            self.text_tail_pooler = None
        else:
            self.text_tail_pooler = TextTailAttentionPooler(in_dim, tp_mode)
            for p in self.text_tail_pooler.parameters():
                p.requires_grad = True

        prompt_in_dim = in_dim * 2
        text_fc = [
            nn.Linear(prompt_in_dim, in_dim),
            nn.ReLU(),
            nn.Linear(in_dim, out_dim)
        ]
        self.text_hidden_fcs = nn.ModuleList([nn.Sequential(*text_fc)])
        self.text_hidden_fcs.train()
        for param in self.text_hidden_fcs.parameters():
            param.requires_grad = True

        self.sces_gate = SCESGate(
            image_dim=self.visual_model.prompt_encoder.embed_dim,
            text_dim=in_dim,
            proj_dim=config.out_dim,
            tau=1.0,
            alpha=1.0,
            beta=0.0,
            gate_scale=0.5,
            use_spatial_gate=self.sces_use_spatial,
            use_channel_gate=self.sces_use_channel,
        )
        for param in self.sces_gate.parameters():
            if not param.requires_grad:
                continue
            param.requires_grad = True
        print(
            f"[SCESGate] spatial={self.sces_use_spatial} "
            f"channel={self.sces_use_channel}"
        )
        d_sam = self.visual_model.prompt_encoder.embed_dim
        msc_slots = self.msc_num_slots
        msc_iters = int(getattr(config, "msc_iters", 3))
        msc_fuse = getattr(config, "msc_fuse", "conv1x1")
        msc_residual_scale = float(getattr(config, "msc_residual_scale", 1.0))
        if self.msc_ms_fuse not in MSC_MS_FUSE_CHOICES:
            raise ValueError(
                f"msc_ms_fuse must be one of {MSC_MS_FUSE_CHOICES}, got {self.msc_ms_fuse!r}"
            )
        ms_text_dim = (
            in_dim if (self.msc_multi_scale and self.msc_ms_text_weighted) else None
        )
        self.msc = MultiScaleSlotCompetition(
            channels=d_sam,
            num_slots=msc_slots,
            iters=msc_iters,
            fuse=msc_fuse,
            residual_scale=msc_residual_scale,
            multi_scale=self.msc_multi_scale,
            ms_num_scales=self.msc_ms_num_scales,
            ms_fuse=self.msc_ms_fuse,
            ms_text_weighted=self.msc_ms_text_weighted,
            text_dim=ms_text_dim,
        )
        self.msc_text_to_slot_center = nn.Sequential(
            nn.Linear(in_dim, d_sam),
            nn.GELU(),
            nn.Linear(d_sam, d_sam),
        )
        self.msc_slot_offsets = nn.Parameter(torch.zeros(msc_slots, d_sam))
        nn.init.trunc_normal_(self.msc_slot_offsets, std=0.02)
        self.msc_slot_init_norm = nn.LayerNorm(d_sam)
        self.coarse_mask_head = nn.Conv2d(
            self.visual_model.prompt_encoder.embed_dim,
            1,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        for p in self.msc.parameters():
            p.requires_grad = True
        for p in self.msc_text_to_slot_center.parameters():
            p.requires_grad = True
        self.msc_slot_offsets.requires_grad = True
        for p in self.msc_slot_init_norm.parameters():
            p.requires_grad = True
        for p in self.coarse_mask_head.parameters():
            p.requires_grad = True

        d_txt = in_dim
        td = self.hnrcl_dim
        self.hnrcl_proj_v = nn.Sequential(
            nn.Linear(d_sam, td),
            nn.ReLU(inplace=True),
            nn.Linear(td, td),
        )
        self.hnrcl_proj_t = nn.Sequential(
            nn.Linear(d_txt, td),
            nn.ReLU(inplace=True),
            nn.Linear(td, td),
        )
        self.prompt_text_from_hnrcl = nn.Sequential(
            nn.Linear(td, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, in_dim),
        )
        self.hnrcl_logit_scale = nn.Parameter(torch.ones([]) * math.log(1.0 / 0.07))
        for m in (self.hnrcl_proj_v, self.hnrcl_proj_t, self.prompt_text_from_hnrcl):
            for p in m.parameters():
                p.requires_grad = True

    def get_visual_embs(self, pixel_values: torch.FloatTensor):
        """用 SAM 看图，得到一张「低分辨率特征图」（训练里默认不算梯度，省显存）。"""
        def _encode_images():
            if self.sam_batch_image_encoder:
                try:
                    return self._forward_sam_image_encoder_last_n_grad(pixel_values)
                except RuntimeError as e:
                    if "out of memory" not in str(e).lower():
                        raise
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            image_embeddings_list = []
            for i in range(pixel_values.shape[0]):
                if (not self.sam_disable_empty_cache) and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                image_embeddings = self._forward_sam_image_encoder_last_n_grad(
                    pixel_values[i].unsqueeze(0)
                )
                image_embeddings_list.append(image_embeddings)
            if (not self.sam_disable_empty_cache) and torch.cuda.is_available():
                torch.cuda.empty_cache()
            return torch.cat(image_embeddings_list, 0)

        return _encode_images()

    def _compute_hnrcl_loss(
        self,
        gated_image_embeddings_per_expr: torch.Tensor,
        text_vec_per_expr: torch.Tensor,
        off: torch.Tensor,
        hnrcl_epoch_progress: float = -1.0,
        annotation_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Contrast only against different instances within each image.

        Same-instance expressions are excluded, not added as positives.
        Anchors without valid negatives are excluded from the loss mean.
        """
        if annotation_ids is None:
            raise ValueError("HNRCL requires annotation_ids to exclude same-instance expressions")
        if annotation_ids.ndim != 1 or annotation_ids.numel() != text_vec_per_expr.shape[0]:
            raise ValueError("annotation_ids must contain one ID per expression")
        if annotation_ids.dtype != torch.long:
            raise ValueError("annotation_ids must be a torch.long tensor")
        annotation_ids = annotation_ids.to(text_vec_per_expr.device)

        # [N_txt, C_sam, H_sam, W_sam] -> [N_txt, C_sam]
        v_vec = gated_image_embeddings_per_expr.mean(dim=(-1, -2))

        fv = F.normalize(self.hnrcl_proj_v(v_vec), dim=-1)             # [N_txt, D]
        ft = F.normalize(self.hnrcl_proj_t(text_vec_per_expr), dim=-1) # [N_txt, D]
        scale = self.hnrcl_logit_scale.exp().clamp(max=100.0)

        per_expr_losses = []
        n_img = off.numel() - 1  # 图像数量
        for i in range(n_img):
            start = int(off[i].item())       # 含
            end = int(off[i + 1].item())     # 不含
            if end <= start:
                continue

            fv_group = fv[start:end]  # [m, D]
            ft_group = ft[start:end]  # [m, D]

            #    logits_group[r, c] = sim(v_r, t_c)
            m = end - start
            if m <= 1:
                continue

            logits_group = scale * (fv_group @ ft_group.T)  # [m, m]
            group_ids = annotation_ids[start:end]
            negative_mask = group_ids[:, None] != group_ids[None, :]
            valid_rows = negative_mask.any(dim=1)
            if not valid_rows.any():
                continue
            pos_logits = torch.diagonal(logits_group, 0)[valid_rows]
            if not self.hnrcl_dynamic_reweight:
                #   log_denom[r] = log( exp(pos_r) + sum_{neg} exp(neg_rk) )
                eligible = negative_mask | torch.eye(m, device=logits_group.device, dtype=torch.bool)
                log_denom = torch.logsumexp(logits_group.masked_fill(~eligible, -torch.inf)[valid_rows], dim=1)
                per_expr_losses.append(-(pos_logits - log_denom))  # [m]
                continue

            negative_mask = negative_mask[valid_rows]
            neg_logits = logits_group[valid_rows].masked_fill(~negative_mask, -torch.inf)
            txt_sim = (ft_group @ ft_group.T)[valid_rows].masked_fill(~negative_mask, -torch.inf)
            if self.hnrcl_weight_detach:
                txt_sim = txt_sim.detach()

            tau = float(self.hnrcl_tau_end)
            if self.hnrcl_tau_warmup_epochs > 0 and hnrcl_epoch_progress >= 0:
                tau_ratio = min(max(hnrcl_epoch_progress / self.hnrcl_tau_warmup_epochs, 0.0), 1.0)
                tau = self.hnrcl_tau_start + (self.hnrcl_tau_end - self.hnrcl_tau_start) * tau_ratio
            # tau = max(1e-6, float(tau))

            # hard_weights = F.softmax(tau * txt_sim, dim=1)
            # uniform_weights = negative_mask.to(hard_weights.dtype) / negative_mask.sum(dim=1, keepdim=True)
            uniform_weights = negative_mask.to(txt_sim.dtype) / negative_mask.sum(dim=1, keepdim=True)

            if tau == 0.0:
                hard_weights = uniform_weights
            else:
                hard_weights = F.softmax(tau * txt_sim, dim=1)

            alpha = 1.0
            if self.hnrcl_hard_warmup_epochs > 0 and hnrcl_epoch_progress >= 0:
                alpha = min(max(hnrcl_epoch_progress / self.hnrcl_hard_warmup_epochs, 0.0), 1.0)
            weights = (1.0 - alpha) * uniform_weights + alpha * hard_weights

            # 0.05
            beta = float(self.hnrcl_weight_smooth)
            if beta > 0:
                beta = min(max(beta, 0.0), 1.0)
                weights = (1.0 - beta) * weights + beta * uniform_weights

            if self.hnrcl_weight_detach:
                weights = weights.detach()

            max_neg = neg_logits.max(dim=1).values
            row_max = torch.maximum(pos_logits, max_neg)
            weighted_neg = weights * torch.exp(neg_logits - row_max.unsqueeze(1))
            denom = torch.exp(pos_logits - row_max) + weighted_neg.sum(dim=1)
            log_denom = row_max + torch.log(denom + 1e-12)
            per_expr_losses.append(-(pos_logits - log_denom))  # [m]

        if len(per_expr_losses) == 0:
            return (fv.sum() + ft.sum() + scale) * 0.0
        return torch.cat(per_expr_losses, dim=0).mean()

    def _build_prompt_text_embeds(
        self,
        encoder_seq: torch.Tensor,
        text_vec: torch.Tensor,
    ) -> torch.Tensor:
        """
        Prompt输入统一走：先拼接 [cls_token, text_side_vec]，再过 projector。
        - encoder_seq[:, 0, :] 作为 cls_token（序列第0位）
        - text_vec 来自文本尾部 token 的掩码池化（与 cosine gate / HNRCL 一致）
        - 若 prompt_use_hnrcl_text: text_side_vec = prompt_text_from_hnrcl(hnrcl_proj_t(text_vec))
          - 可选 prompt_hnrcl_detach: 在 prompt 支路 detach hnrcl_proj_t 输出
        - 否则：text_side_vec = text_vec
        """
        cls_token = encoder_seq[:, 0, :]  # [N_txt, H_mm]
        if self.prompt_use_hnrcl_text:
            hnrcl_t = self.hnrcl_proj_t(text_vec)  # [N_txt, td]
            if self.prompt_hnrcl_detach:
                hnrcl_t = hnrcl_t.detach()
            text_side_vec = self.prompt_text_from_hnrcl(hnrcl_t)  # [N_txt, H_mm]
        else:
            text_side_vec = text_vec  # [N_txt, H_mm]

        prompt_input = torch.cat([cls_token, text_side_vec], dim=-1).unsqueeze(1)  # [N_txt, 1, 2*H_mm]
        return self.text_hidden_fcs[0](prompt_input)  # [N_txt, 1, D_out]

    def _build_msc_slot_init(self, text_vec: torch.Tensor) -> torch.Tensor:
        """
        用 BEiT-3 文本句向量初始化 MSC slots。
        - 先得到每条文本的共享语义中心 slot_center: [B, C_sam]
        - 再加 K 个可学习 slot 偏移（每个 slot 不同），形成 [B, K, C_sam]
        - 最后做 LayerNorm 稳定分布，避免初始化幅值过大
        """
        slot_center = self.msc_text_to_slot_center(text_vec)  # [B, C_sam]
        slot_init = slot_center.unsqueeze(1) + self.msc_slot_offsets.unsqueeze(0)  # [B,K,C_sam]
        return self.msc_slot_init_norm(slot_init)

    def _pool_text_tail(
        self,
        encoder_seq: torch.Tensor,
        attention_masks: torch.Tensor,
    ) -> torch.Tensor:
        """BEiT-3 序列末尾 L_text 个 token → 句向量 [B, H_mm]（与 sces_gate / HNRCL / prompt 一致）。"""
        if self.text_tail_pooler is None:
            return pool_text_tail_sequence(encoder_seq, attention_masks)
        return self.text_tail_pooler(encoder_seq, attention_masks)

    def forward(
        self,
        images: torch.FloatTensor,
        images_evf: torch.FloatTensor,
        input_ids: torch.LongTensor,
        attention_masks: torch.LongTensor,
        offset: torch.LongTensor,
        masks_list: List[torch.FloatTensor],
        label_list: List[torch.Tensor],
        resize_list: List[tuple],
        inference: bool = False,
        annotation_ids: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        """
        训练或验证时的一次前向。

        维度符号约定（本函数内统一使用）：
        - N_img: 一次前向中的图像张数（原始图像 batch）
        - m_i: 第 i 张图对应的 annotation 条数（文本条数）
        - N_txt: 所有图的 annotation 总数，N_txt = sum_i m_i
        - C_sam, H_sam, W_sam: SAM image encoder 输出通道/高/宽
        - L_total: BEiT-3 encoder 输出序列总长度（视觉token+文本token）
        - L_text: 文本 token 长度（input_ids 的长度）
        - H_mm: BEiT-3 hidden size（config.hidden_size）
        - D_out: 文本提示投影维度（config.out_dim）

        为什么要 offset？
        一张图可能配好几句不同的描述（好几行 input_ids）。数据里把「所有描述」叠成一个大 batch，
        offset 告诉你：第 0～几行属于第 1 张图，第几～几行属于第 2 张图……

        举例：2 张图，第 1 张有 2 句描述、第 2 张有 1 句 → offset = [0, 2, 3]
        即：全局第 0、1 行文字对应图 0；第 2 行对应图 1。

        HNRCL（可选，hnrcl_loss_weight>0）：同一图内 InfoNCE；句向量 = 末尾 L_text 经 _pool_text_tail（mean / attn / fuse，与门控一致）；
        图向量 = SAM image_encoder 特征图空间平均（与分割支路同源，不经 BEiT-3仅视觉分支）。
        """
        images_evf_per_img = images_evf  # [N_img, 3, H_evf, W_evf]

        image_embeddings = self.get_visual_embs(images)  # [N_img, C_sam, H_sam, W_sam]
        batch_size = image_embeddings.shape[0]
        assert batch_size == len(offset) - 1

        images_evf_list = []
        for i in range(len(offset) - 1):
            start_i, end_i = offset[i], offset[i + 1]
            images_evf_i = (
                images_evf_per_img[i]
                .unsqueeze(0)
                .expand(end_i - start_i, -1, -1, -1)
                .contiguous()
            )  # [m_i, 3, H_evf, W_evf]
            images_evf_list.append(images_evf_i)
        images_evf_flat = torch.cat(images_evf_list, dim=0)  # [N_txt, 3, H_evf, W_evf]

        multimask_output = False
        if self.train_beit_encoder:
            output = self.mm_extractor.beit3(
                visual_tokens=images_evf_flat,   # [N_txt, 3, H_evf, W_evf]
                textual_tokens=input_ids,        # [N_txt, L_text]
                text_padding_position=~attention_masks,
            )
        else:
            with torch.no_grad():
                output = self.mm_extractor.beit3(
                    visual_tokens=images_evf_flat,   # [N_txt, 3, H_evf, W_evf]
                    textual_tokens=input_ids,        # [N_txt, L_text]
                    text_padding_position=~attention_masks,
                )

        encoder_seq = output["encoder_out"]  # [N_txt, L_total, H_mm]
        text_vec_per_expr = self._pool_text_tail(encoder_seq, attention_masks)  # [N_txt, H_mm]

        t_rows = text_vec_per_expr.shape[0]
        device = text_vec_per_expr.device
        off = offset.to(device=device, dtype=torch.long)  # [N_img+1]
        boundaries = off[1:-1]  # [N_img-1]

        js = torch.arange(t_rows, device=device)  # [N_txt]
        if boundaries.numel() == 0:
            img_idx = torch.zeros(t_rows, dtype=torch.long, device=device)  # [N_txt]
        else:
            img_idx = (js.unsqueeze(1) >= boundaries.unsqueeze(0)).sum(dim=1).long()  # [N_txt]，值域[0, N_img-1]

        #    image_embeddings: [N_img, C, H, W]
        img_stack = image_embeddings[img_idx]  # [N_txt, C_sam, H_sam, W_sam]

        gated_per_expr = self.sces_gate(img_stack, text_vec_per_expr)  # [N_txt, C_sam, H_sam, W_sam]
        return_slot_debug = bool(kwargs.get("return_slot_debug", False))
        msc_debug = None
        coarse_mask_prompt = None
        if self.use_msc_mask_prompt:
            slot_init = (
                self._build_msc_slot_init(text_vec_per_expr)
                if self.msc_use_text_slot_init
                else None
            )  # [N_txt,K,C_sam] or None
            msc_per_expr, msc_extra = self.msc(
                gated_per_expr,
                slot_init=slot_init,
                text_vec=text_vec_per_expr if self.msc_multi_scale else None,
            )  # [N_txt, C_sam, H_sam, W_sam]
            if return_slot_debug:
                n_txt, _, h_sam, w_sam = msc_per_expr.shape
                msc_debug = {
                    "slot_init": slot_init,  # [N_txt,K,C]
                    "slots": msc_extra["slots"],  # [N_txt,K,C]
                    "slot_attn": msc_extra["attn"].view(
                        n_txt, msc_extra["attn"].shape[1], h_sam, w_sam
                    ),  # [N_txt,K,H,W]
                }
            coarse_mask_logits = self.coarse_mask_head(msc_per_expr)  # [N_txt, 1, H_sam, W_sam]
            coarse_mask_prompt = F.interpolate(
                coarse_mask_logits,
                size=self.visual_model.prompt_encoder.mask_input_size,
                mode="bilinear",
                align_corners=False,
            )

        feat = self._build_prompt_text_embeds(
            encoder_seq=encoder_seq,
            text_vec=text_vec_per_expr,
        )
        (
            sparse_embeddings,
            dense_embeddings,
        ) = self.visual_model.prompt_encoder(
            points=None,
            boxes=None,
            masks=coarse_mask_prompt,
            text_embeds=feat,
        )
        sparse_embeddings = sparse_embeddings.to(feat.dtype)
        low_res_masks, iou_predictions = self.visual_model.mask_decoder(
            image_embeddings=gated_per_expr,  # 保留主干：sces_gate 后特征送入 mask_decoder
            image_pe=self.visual_model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=multimask_output,
        )  # [N_txt, 1(or3), H_low, W_low]
        if multimask_output:
            sorted_ids = torch.argsort(iou_predictions, dim=-1, descending=True)
            low_res_masks = torch.take_along_dim(low_res_masks, sorted_ids[..., None, None], dim=1)[:, :1]

        split_sizes = [int(offset[i + 1] - offset[i]) for i in range(len(offset) - 1)]
        low_res_masks_split = torch.split(low_res_masks, split_sizes, dim=0)
        pred_masks = []
        for i, low_res_masks_i in enumerate(low_res_masks_split):
            pred_mask = self.visual_model.postprocess_masks(
                low_res_masks_i,
                input_size=resize_list[i],
                original_size=label_list[i].shape,
            )  # [m_i, 1, H_orig_i, W_orig_i]
            pred_masks.append(pred_mask[:, 0])  # 每项: [m_i, H_orig_i, W_orig_i]

        gt_masks = masks_list

        if inference:
            out = {
                "pred_masks": pred_masks,
                "gt_masks": gt_masks,
            }
            if return_slot_debug:
                out["msc_debug"] = msc_debug
            if self.use_msc_mask_prompt and coarse_mask_prompt is not None:
                coarse_masks = []
                coarse_mask_logits_split = torch.split(coarse_mask_logits, split_sizes, dim=0)
                for i, coarse_logits_i in enumerate(coarse_mask_logits_split):
                    coarse_pred_i = self.visual_model.postprocess_masks(
                        coarse_logits_i,
                        input_size=resize_list[i],
                        original_size=label_list[i].shape,
                    )
                    coarse_masks.append(coarse_pred_i[:, 0])
                out["coarse_masks"] = coarse_masks
            return out

        mask_bce_loss = 0
        mask_dice_loss = 0
        msc_bce_loss = 0
        msc_dice_loss = 0
        num_masks = 0
        coarse_masks_for_loss = None
        if self.use_msc_loss and coarse_mask_prompt is not None:
            coarse_masks_for_loss = []
            coarse_mask_logits_split = torch.split(coarse_mask_logits, split_sizes, dim=0)
            for i, coarse_logits_i in enumerate(coarse_mask_logits_split):
                coarse_pred_i = self.visual_model.postprocess_masks(
                    coarse_logits_i,
                    input_size=resize_list[i],
                    original_size=label_list[i].shape,
                )  # [m_i,1,H_orig_i,W_orig_i]
                coarse_masks_for_loss.append(coarse_pred_i[:, 0])  # 每项: [m_i,H_orig_i,W_orig_i]
        for batch_idx in range(len(pred_masks)):
            gt_mask = gt_masks[batch_idx]
            pred_mask = pred_masks[batch_idx]

            assert (
                gt_mask.shape[0] == pred_mask.shape[0]
            ), "gt_mask.shape: {}, pred_mask.shape: {}".format(
                gt_mask.shape, pred_mask.shape
            )
            mask_bce_loss += (
                sigmoid_ce_loss(pred_mask, gt_mask, num_masks=gt_mask.shape[0])
                * gt_mask.shape[0]
            )
            mask_dice_loss += (
                dice_loss(pred_mask, gt_mask, num_masks=gt_mask.shape[0])
                * gt_mask.shape[0]
            )
            if coarse_masks_for_loss is not None:
                coarse_pred = coarse_masks_for_loss[batch_idx]
                msc_bce_loss += (
                    sigmoid_ce_loss(coarse_pred, gt_mask, num_masks=gt_mask.shape[0])
                    * gt_mask.shape[0]
                )
                msc_dice_loss += (
                    dice_loss(coarse_pred, gt_mask, num_masks=gt_mask.shape[0])
                    * gt_mask.shape[0]
                )
            num_masks += gt_mask.shape[0]

        mask_bce_loss = self.bce_loss_weight * mask_bce_loss / (num_masks + 1e-8)
        mask_dice_loss = self.dice_loss_weight * mask_dice_loss / (num_masks + 1e-8)
        mask_loss = mask_bce_loss + mask_dice_loss
        if coarse_masks_for_loss is not None:
            msc_bce_loss = self.bce_loss_weight * msc_bce_loss / (num_masks + 1e-8)
            msc_dice_loss = self.dice_loss_weight * msc_dice_loss / (num_masks + 1e-8)
            msc_loss = msc_bce_loss + msc_dice_loss
        else:
            msc_bce_loss = torch.zeros((), device=mask_loss.device, dtype=mask_loss.dtype)
            msc_dice_loss = torch.zeros((), device=mask_loss.device, dtype=mask_loss.dtype)
            msc_loss = torch.zeros((), device=mask_loss.device, dtype=mask_loss.dtype)

        hnrcl_loss = torch.zeros((), device=mask_loss.device, dtype=mask_loss.dtype)
        if self.training and self.hnrcl_loss_weight > 0:
            hnrcl_epoch_progress = float(kwargs.get("hnrcl_epoch_progress", -1.0))
            hnrcl_loss = self._compute_hnrcl_loss(
                gated_per_expr,
                text_vec_per_expr,
                off,
                hnrcl_epoch_progress=hnrcl_epoch_progress,
                annotation_ids=annotation_ids,
            )
        loss = (
            mask_loss
            + self.hnrcl_loss_weight * hnrcl_loss
            + self.msc_loss_weight * msc_loss
        )

        out = {
            "loss": loss,
            "mask_bce_loss": mask_bce_loss,
            "mask_dice_loss": mask_dice_loss,
            "mask_loss": mask_loss,
            "hnrcl_loss": hnrcl_loss,
            "msc_bce_loss": msc_bce_loss,
            "msc_dice_loss": msc_dice_loss,
            "msc_loss": msc_loss,
        }
        if return_slot_debug:
            out["msc_debug"] = msc_debug
        return out

    def inference(
            self,
            images,
            images_evf,
            input_ids,
            resize_list,
            original_size_list,
            multimask_output=False,
            return_slot_debug: bool = False,
        ):
        """简单推理：batch 里一张图、一句话，没有「一图多句」的 offset；句子没有 padding 就全当有效。"""
        with torch.no_grad():
            image_embeddings = self.visual_model.image_encoder(images)
        multimask_output = multimask_output

        output = self.mm_extractor.beit3(
            visual_tokens=images_evf,
            textual_tokens=input_ids,
            text_padding_position=torch.zeros_like(input_ids),
        )

        encoder_seq = output["encoder_out"]
        L_text = input_ids.shape[1]
        attn_all_valid = torch.ones(
            (input_ids.shape[0], L_text),
            dtype=encoder_seq.dtype,
            device=encoder_seq.device,
        )
        text_vec = self._pool_text_tail(encoder_seq, attn_all_valid)
        gated_image_embeddings = self.sces_gate(image_embeddings, text_vec)
        msc_debug = None
        coarse_mask_prompt = None
        coarse_mask_logits = None
        if self.use_msc_mask_prompt or return_slot_debug:
            slot_init = (
                self._build_msc_slot_init(text_vec)
                if self.msc_use_text_slot_init
                else None
            )  # [B,K,C_sam] or None
            msc_embeddings, msc_extra = self.msc(
                gated_image_embeddings,
                slot_init=slot_init,
                text_vec=text_vec if self.msc_multi_scale else None,
            )
            bsz, _, h_sam, w_sam = msc_embeddings.shape
            if return_slot_debug:
                slot_attn = msc_extra["attn"].view(
                    bsz, msc_extra["attn"].shape[1], h_sam, w_sam
                )
                msc_debug = {
                    "slot_init": slot_init,  # [B,K,C]
                    "slots": msc_extra["slots"],  # [B,K,C]
                    "slot_attn": slot_attn,  # [B,K,H,W]
                }
                by_scale = {}
                for scale_name, key in (
                    ("coarse", "attn_coarse"),
                    ("mid", "attn_mid"),
                    ("fine", "attn_fine"),
                ):
                    if key not in msc_extra:
                        continue
                    attn_flat = msc_extra[key]
                    k = attn_flat.shape[1]
                    hw = int(attn_flat.shape[2])
                    side = int(round(hw ** 0.5))
                    if side * side != hw:
                        continue
                    by_scale[scale_name] = {
                        "attn": attn_flat.view(bsz, k, side, side),
                    }
                if by_scale:
                    msc_debug["slot_attn_by_scale"] = by_scale
            if self.use_msc_mask_prompt or return_slot_debug:
                coarse_mask_logits = self.coarse_mask_head(msc_embeddings)
            if self.use_msc_mask_prompt and coarse_mask_logits is not None:
                coarse_mask_prompt = F.interpolate(
                    coarse_mask_logits,
                    size=self.visual_model.prompt_encoder.mask_input_size,
                    mode="bilinear",
                    align_corners=False,
                )

        feat = self._build_prompt_text_embeds(
            encoder_seq=encoder_seq,
            text_vec=text_vec,
        )
        (
            sparse_embeddings,
            dense_embeddings,
        ) = self.visual_model.prompt_encoder(
            points=None,
            boxes=None,
            masks=coarse_mask_prompt,
            text_embeds=feat,
        )
        sparse_embeddings = sparse_embeddings.to(feat.dtype)
        low_res_masks, iou_predictions = self.visual_model.mask_decoder(
            image_embeddings=gated_image_embeddings,  # 保留主干：sces_gate 后特征送入 mask_decoder
            image_pe=self.visual_model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=multimask_output,
        )
        if multimask_output:
            sorted_ids = torch.argsort(iou_predictions, dim=-1, descending=True)
            low_res_masks = torch.take_along_dim(low_res_masks, sorted_ids[..., None, None], dim=1)[:, :1]

        pred_mask = self.visual_model.postprocess_masks(
            low_res_masks,
            input_size=resize_list[0],
            original_size=original_size_list[0],
        )

        if return_slot_debug:
            return {
                "pred_mask": pred_mask[:, 0],
                "msc_debug": msc_debug,
                "coarse_mask_prompt": coarse_mask_prompt,
                "coarse_mask_logits": coarse_mask_logits,
            }
        return pred_mask[:, 0]

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path,
        torch_dtype=None,
        device=None,
        msc_num_slots=None,
        **override_kwargs,
    ):
        """Load a paper-aligned TESS-SAM checkpoint directory.

        ``msc_num_slots`` is selectable (config / weight shape / explicit override)
        so checkpoints trained with different K (e.g. 3 or 4) can be loaded.
        """
        import os
        from transformers import AutoTokenizer

        checkpoint_path = os.path.abspath(checkpoint_path)
        weight_path = os.path.join(checkpoint_path, "pytorch_model.bin")
        if not os.path.isfile(os.path.join(checkpoint_path, "config.json")):
            # The public weights share the same inference configuration and tokenizer.
            checkpoint_path = os.path.join(os.path.dirname(__file__), "..", "assets", "inference")
        config = TessConfig.from_pretrained(checkpoint_path)
        state_dict = torch.load(weight_path, map_location="cpu", weights_only=True, mmap=True)
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]

        arch_keys = (
            "prompt_use_hnrcl_text",
            "prompt_hnrcl_detach",
            "use_msc_mask_prompt",
            "use_msc_loss",
            "msc_loss_weight",
            "msc_use_text_slot_init",
            "msc_multi_scale",
            "msc_ms_num_scales",
            "msc_ms_fuse",
            "msc_ms_text_weighted",
            "msc_num_slots",
            "sces_use_spatial",
            "sces_use_channel",
            "text_tail_pooling",
            "hnrcl_dim",
            "hnrcl_loss_weight",
            "hnrcl_dynamic_reweight",
            "hnrcl_weight_detach",
            "hnrcl_weight_smooth",
            "hnrcl_hard_warmup_epochs",
            "hnrcl_tau_start",
            "hnrcl_tau_end",
            "hnrcl_tau_warmup_epochs",
        )
        arch_kwargs = {
            k: getattr(config, k)
            for k in arch_keys
            if hasattr(config, k) and getattr(config, k) is not None
        }
        # Prefer weight shape when present so slot=K checkpoints stay loadable.
        for key in ("msc_slot_offsets", "msc.slots_embedding.weight"):
            if key in state_dict:
                arch_kwargs["msc_num_slots"] = int(state_dict[key].shape[0])
                break
        else:
            for key, tensor in state_dict.items():
                if key.endswith("slots_embedding.weight") or key.endswith(
                    "msc_slot_offsets"
                ):
                    arch_kwargs["msc_num_slots"] = int(tensor.shape[0])
                    break
        if msc_num_slots is not None:
            arch_kwargs["msc_num_slots"] = int(msc_num_slots)
        arch_kwargs.update(override_kwargs)

        model = cls(config, **arch_kwargs)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            print(f"[Load] missing={len(missing)} unexpected={len(unexpected)}")

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if torch_dtype is not None:
            model = model.to(dtype=torch_dtype)
        model = model.to(device).eval()
        # Older paper checkpoints omitted these switches. Keep their historical
        # defaults, but honor explicit config/overrides in new training outputs.
        model.sces_gate.use_spatial_gate = arch_kwargs.get("sces_use_spatial", True)
        model.sces_gate.use_channel_gate = arch_kwargs.get("sces_use_channel", True)
        model.prompt_use_hnrcl_text = arch_kwargs.get("prompt_use_hnrcl_text", True)
        model.use_msc_mask_prompt = arch_kwargs.get("use_msc_mask_prompt", True)

        tokenizer = AutoTokenizer.from_pretrained(
            checkpoint_path, padding_side="right", use_fast=False
        )
        return tokenizer, model


AutoConfig.register("tess", TessConfig)
AutoModelForCausalLM.register(TessConfig, TessSamModel)
