# coding=utf-8
"""TESS-SAM model configuration."""

from transformers.configuration_utils import PretrainedConfig
from transformers.utils import logging

logger = logging.get_logger(__name__)

TESS_PRETRAINED_CONFIG_ARCHIVE_MAP = {}


class TessConfig(PretrainedConfig):
    """Configuration for [`TessSamModel`]."""

    model_type = "tess"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        hidden_size=768,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
        pretraining_tp=1,
        tie_word_embeddings=False,
        rope_scaling=None,
        out_dim=256,
        hnrcl_dim=256,
        hnrcl_loss_weight=0.0,
        hnrcl_dynamic_reweight=True,
        hnrcl_weight_detach=True,
        hnrcl_weight_smooth=0.0,
        hnrcl_hard_warmup_epochs=0.0,
        hnrcl_tau_start=2.0,
        hnrcl_tau_end=10.0,
        hnrcl_tau_warmup_epochs=0.0,
        text_tail_pooling="mean",
        msc_num_slots=4,
        sces_use_spatial=True,
        sces_use_channel=True,
        **kwargs,
    ):
        self.hidden_size = hidden_size
        self.out_dim = out_dim
        # HNRCL: same-image hard-negative reweighted contrastive learning
        self.hnrcl_dim = hnrcl_dim
        self.hnrcl_loss_weight = hnrcl_loss_weight
        self.hnrcl_dynamic_reweight = hnrcl_dynamic_reweight
        self.hnrcl_weight_detach = hnrcl_weight_detach
        self.hnrcl_weight_smooth = hnrcl_weight_smooth
        self.hnrcl_hard_warmup_epochs = hnrcl_hard_warmup_epochs
        self.hnrcl_tau_start = hnrcl_tau_start
        self.hnrcl_tau_end = hnrcl_tau_end
        self.hnrcl_tau_warmup_epochs = hnrcl_tau_warmup_epochs
        self.text_tail_pooling = text_tail_pooling
        self.msc_num_slots = msc_num_slots
        self.sces_use_spatial = sces_use_spatial
        self.sces_use_channel = sces_use_channel

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
