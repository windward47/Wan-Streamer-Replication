"""Wan-Streamer v0.1 model configuration.

Based on the paper and inferred from Qwen2.5 + Wan2.1 architectures.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class WanStreamerConfig:
    # ========== Transformer backbone (based on Qwen2.5-7B) ==========
    hidden_size: int = 3584
    num_hidden_layers: int = 28
    num_attention_heads: int = 28
    num_key_value_heads: int = 4  # GQA
    intermediate_size: int = 18944
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    attention_dropout: float = 0.0
    use_sliding_window: bool = False

    # ========== Text tokenizer ==========
    vocab_size: int = 152064  # Qwen tokenizer
    pad_token_id: int = 151643

    # ========== Audio VAE / Codec (Mimi) ==========
    audio_sample_rate: int = 24000
    audio_frame_rate: float = 12.5  # Hz
    audio_frame_duration_ms: float = 80.0  # ms
    audio_latent_dim: int = 512  # Mimi codebook dim
    audio_num_codebooks: int = 8  # RVQ layers
    audio_tokens_per_frame: int = 8
    audio_input_proj_dim: int = 3584  # projection to hidden_size

    # ========== Video VAE (Wan-VAE) ==========
    video_fps: int = 25
    video_input_size: Tuple[int, int] = (192, 192)  # v0.1 192p
    video_latent_dim: int = 16  # Wan-VAE z_dim
    video_temporal_stride: int = 4
    video_spatial_stride: int = 8
    video_tokens_per_frame: int = 576  # (192/8)^2
    video_input_proj_dim: int = 3584

    # ========== Streaming units ==========
    streaming_unit_ms: int = 160
    frames_per_unit: int = 4  # 25fps * 0.16s
    audio_tokens_per_unit: int = 2  # 12.5Hz * 0.16s
    video_tokens_per_unit: int = 2304  # 576 * 4

    # ========== Modal types ==========
    modal_types: Tuple[str, ...] = (
        "text_input", "audio_input", "video_input",
        "text_output", "audio_output", "video_output",
    )

    # ========== Flow matching ==========
    flow_solver_steps: int = 4  # after distillation
    flow_solver_order: int = 2
    flow_shift: float = 3.0
    teacher_solver_steps: int = 50
    teacher_cfg_scale: float = 7.5

    # ========== Training ==========
    stage1_learning_rate: float = 1e-4
    stage2_learning_rate: float = 5e-5
    stage3_learning_rate: float = 2e-5
    text_loss_weight: float = 1.0
    audio_loss_weight: float = 1.0
    video_loss_weight: float = 1.0


@dataclass
class SmallConfig(WanStreamerConfig):
    """Small variant for development/testing (based on Qwen2.5-0.5B)."""
    hidden_size: int = 896
    num_hidden_layers: int = 24
    num_attention_heads: int = 14
    num_key_value_heads: int = 2
    intermediate_size: int = 4864
    vocab_size: int = 152064


@dataclass
class MediumConfig(WanStreamerConfig):
    """Medium variant (based on Qwen2.5-1.5B)."""
    hidden_size: int = 1536
    num_hidden_layers: int = 28
    num_attention_heads: int = 12
    num_key_value_heads: int = 2
    intermediate_size: int = 8960


# Default config
DefaultConfig = WanStreamerConfig
