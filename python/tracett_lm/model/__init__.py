"""TraceTT neural model, optimizer, and checkpoint I/O."""

from tracett_lm.model.checkpoint import load_checkpoint, save_checkpoint
from tracett_lm.model.decode import (
    amp_context,
    apply_turn0_mask_guards,
    batched_decode_one_turn,
    measure_cuda_run,
    pack_bool_mask,
    sample_masked_token,
)
from tracett_lm.model.jepa import (
    ActionConditionedJEPA,
    EMATargetAdapter,
    JEPAConfig,
    jepa_transition_loss,
    pool_command_embeddings,
    vicreg_loss,
)
from tracett_lm.model.optim import FastMuon, split_muon_and_adamw_params, wsd_lr_scale
from tracett_lm.model.value_head import (
    ProcessValueHead,
    SnapshotAdapter,
    ValueHeadConfig,
    extract_backbone_final_hidden,
    load_value_head,
    save_value_head,
)
from tracett_lm.model.transformer import (
    KVCache,
    KVCacheLayer,
    MUDDConnection,
    ModelConfig,
    MultiHeadAttention,
    RMSNorm,
    RotaryEmbedding,
    SwiGLUFFNBlock,
    TraceTTLM,
    TransformerBlock,
    build_doc_positions_and_mask,
)

__all__ = [
    "FastMuon",
    "KVCache",
    "KVCacheLayer",
    "MUDDConnection",
    "ModelConfig",
    "MultiHeadAttention",
    "RMSNorm",
    "RotaryEmbedding",
    "SwiGLUFFNBlock",
    "TraceTTLM",
    "TransformerBlock",
    "amp_context",
    "apply_turn0_mask_guards",
    "batched_decode_one_turn",
    "build_doc_positions_and_mask",
    "load_checkpoint",
    "measure_cuda_run",
    "pack_bool_mask",
    "sample_masked_token",
    "save_checkpoint",
    "split_muon_and_adamw_params",
    "wsd_lr_scale",
]
