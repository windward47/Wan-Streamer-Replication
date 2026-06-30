"""Unified Transformer with block-causal attention for multimodal streaming.

This is the core model — a single Transformer that handles interleaved
text, audio, and video tokens for both input and output sides.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.model_config import WanStreamerConfig


# ---------------------------------------------------------------------------
# Modal embedding — distinguishes different token sources
# ---------------------------------------------------------------------------

class ModalEmbedding(nn.Module):
    """Learnable embeddings per modal type (text_in, audio_in, video_in, etc.)."""

    def __init__(self, config: WanStreamerConfig):
        super().__init__()
        self.embedding = nn.Embedding(len(config.modal_types), config.hidden_size)
        self.modal_to_id = {m: i for i, m in enumerate(config.modal_types)}

    def forward(self, modal_types: List[str]) -> torch.Tensor:
        ids = torch.tensor(
            [self.modal_to_id[m] for m in modal_types],
            device=self.embedding.weight.device,
        )
        return self.embedding(ids)


# ---------------------------------------------------------------------------
# Block-causal attention mask
# ---------------------------------------------------------------------------

@dataclass
class BlockInfo:
    """Metadata for one block in the sequence."""
    start: int          # start position in sequence
    end: int            # end position (exclusive)
    modal: str          # modal type
    is_user: bool       # True for user input, False for agent output
    unit_idx: int       # which streaming unit this belongs to


def build_block_info(
    sequence_layout: List[Tuple[int, str]],
) -> List[BlockInfo]:
    """Parse a sequence layout into block info.

    sequence_layout: list of (length, modal_type) pairs
    Example: [(576, "video_input"), (2, "audio_input"), (10, "text_input"),
              (5, "text_output"), (2, "audio_output"), (576, "video_output")]
    """
    blocks = []
    offset = 0
    unit_idx = 0
    for length, modal in sequence_layout:
        is_user = "input" in modal
        blocks.append(BlockInfo(
            start=offset, end=offset + length,
            modal=modal, is_user=is_user, unit_idx=unit_idx,
        ))
        offset += length
    return blocks


def create_block_causal_mask(
    seq_len: int,
    blocks: List[BlockInfo],
    device: torch.device,
    dtype: torch.dtype = torch.bool,
) -> torch.Tensor:
    """Create a block-causal attention mask.

    Mask rules (from the paper):
    - Same-block user tokens can attend to each other
    - Same-block agent tokens can attend to each other
    - Agent text can see all user tokens + all prior agent tokens
    - Agent audio/video can see all (joint denoising)
    - Cross-unit: strict causal (only current and prior units)
    """
    mask = torch.zeros(seq_len, seq_len, dtype=dtype, device=device)

    for block_i in blocks:
        for block_j in blocks:
            # Future units blocked
            if block_j.unit_idx > block_i.unit_idx:
                continue

            same_unit = block_j.unit_idx == block_i.unit_idx
            same_block = block_i.start == block_j.start

            if same_unit:
                if same_block:
                    # Within same block — allow (bidirectional)
                    mask[block_i.start:block_i.end, block_j.start:block_j.end] = True
                elif block_i.is_user and block_j.is_user:
                    # User blocks within same unit can cross-attend
                    mask[block_i.start:block_i.end, block_j.start:block_j.end] = True
                elif not block_i.is_user and not block_j.is_user:
                    # Agent blocks within same unit can cross-attend (joint denoising)
                    mask[block_i.start:block_i.end, block_j.start:block_j.end] = True
                elif not block_i.is_user and block_j.is_user:
                    # Agent tokens can see user tokens
                    mask[block_i.start:block_i.end, block_j.start:block_j.end] = True
                # user tokens cannot see agent tokens within same unit
            else:
                # Past units — allow
                mask[block_i.start:block_i.end, block_j.start:block_j.end] = True

    return mask


# ---------------------------------------------------------------------------
# Unified Transformer
# ---------------------------------------------------------------------------

class WanStreamerTransformer(nn.Module):
    """Unified multimodal streaming Transformer.

    Handles interleaved text (discrete), audio (continuous latent),
    and video (continuous latent) tokens. Text: next-token prediction (CE).
    Audio/Video: conditional flow matching (MSE velocity prediction).
    """

    def __init__(self, config: WanStreamerConfig):
        super().__init__()
        self.config = config

        # Text embedding (from Qwen)
        self.text_embed = nn.Embedding(config.vocab_size, config.hidden_size)

        # Multimodal input projections
        self.audio_input_proj = nn.Linear(config.audio_latent_dim, config.hidden_size)
        self.video_input_proj = nn.Linear(config.video_latent_dim, config.hidden_size)

        # Modal type embeddings
        self.modal_embed = ModalEmbedding(config)

        # Transformer layers (placeholder — will use Qwen2.5 layers)
        # In practice, load from HuggingFace Qwen2.5 and extend
        self.layers = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.num_hidden_layers)
        ])

        # Output heads
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.audio_output_head = nn.Linear(config.hidden_size, config.audio_latent_dim)
        self.video_output_head = nn.Linear(config.hidden_size, config.video_latent_dim)

        # Final norm
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def embed_tokens(
        self,
        text_tokens: Optional[torch.Tensor],
        audio_latents: Optional[torch.Tensor],
        video_latents: Optional[torch.Tensor],
        sequence_layout: List[Tuple[int, str]],
    ) -> Tuple[torch.Tensor, List[str]]:
        """Build the full embedded sequence from modality-specific tokens/latents.

        Returns: (embedded sequence, list of modal types per token)
        """
        embeddings = []
        modal_types = []
        offset_t = offset_a = offset_v = 0

        for length, modal in sequence_layout:
            if modal in ("text_input", "text_output"):
                tok = text_tokens[:, offset_t:offset_t + length]
                emb = self.text_embed(tok)
                offset_t += length
            elif modal in ("audio_input", "audio_output"):
                lat = audio_latents[:, offset_a:offset_a + length]
                emb = self.audio_input_proj(lat)
                offset_a += length
            elif modal in ("video_input", "video_output"):
                lat = video_latents[:, offset_v:offset_v + length]
                emb = self.video_input_proj(lat)
                offset_v += length
            else:
                raise ValueError(f"Unknown modal type: {modal}")

            embeddings.append(emb)
            modal_types.extend([modal] * length)

        x = torch.cat(embeddings, dim=1)
        x = x + self.modal_embed(modal_types)
        return x, modal_types

    def forward(
        self,
        text_tokens: torch.Tensor,
        audio_latents: torch.Tensor,
        video_latents: torch.Tensor,
        sequence_layout: List[Tuple[int, str]],
        flow_time: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List] = None,
    ) -> dict:
        """Forward pass.

        Args:
            text_tokens: (B, T_text) discrete text tokens
            audio_latents: (B, T_audio, audio_latent_dim) continuous audio latents
            video_latents: (B, T_video, video_latent_dim) continuous video latents
            sequence_layout: list of (length, modal_type) defining token order
            flow_time: (B,) flow time τ ∈ [0,1] for conditioning
            attention_mask: optional custom mask override
            past_key_values: optional KV cache

        Returns:
            dict with text_logits, audio_velocities, video_velocities, new_kv
        """
        # Embed
        x, modal_types = self.embed_tokens(
            text_tokens, audio_latents, video_latents, sequence_layout,
        )

        # Build default block-causal mask if none provided
        if attention_mask is None:
            blocks = build_block_info(sequence_layout)
            attention_mask = create_block_causal_mask(
                x.shape[1], blocks, x.device,
            )

        # TODO: Incorporate flow_time conditioning into transformer
        # (typically via AdaLN modulation like Wan2.1)

        # Transformer layers
        new_kv = []
        for i, layer in enumerate(self.layers):
            past_kv = past_key_values[i] if past_key_values is not None else None
            x, kv = layer(x, attention_mask, past_kv)
            new_kv.append(kv)

        x = self.norm(x)

        # Collect outputs per modal type
        offset = 0
        text_logits_list = []
        audio_vel_list = []
        video_vel_list = []

        for length, modal in sequence_layout:
            seg = x[:, offset:offset + length]
            if modal == "text_output":
                text_logits_list.append(self.lm_head(seg))
            elif modal == "audio_output":
                audio_vel_list.append(self.audio_output_head(seg))
            elif modal == "video_output":
                video_vel_list.append(self.video_output_head(seg))
            offset += length

        return {
            "text_logits": torch.cat(text_logits_list, dim=1) if text_logits_list else None,
            "audio_velocities": torch.cat(audio_vel_list, dim=1) if audio_vel_list else None,
            "video_velocities": torch.cat(video_vel_list, dim=1) if video_vel_list else None,
            "past_key_values": new_kv,
            "hidden_states": x,
        }


# ---------------------------------------------------------------------------
# Placeholder Transformer block (to be replaced with Qwen2.5 RoPE + GQA)
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    """Single transformer block placeholder."""

    def __init__(self, config: WanStreamerConfig):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            config.hidden_size,
            config.num_attention_heads,
            dropout=config.attention_dropout,
            batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.Linear(config.hidden_size, config.intermediate_size),
            nn.GELU(),
            nn.Linear(config.intermediate_size, config.hidden_size),
        )
        self.norm1 = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm2 = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, x, mask, past_kv=None):
        # Self-attention (to be upgraded to FlashAttention + RoPE)
        attn_out, _ = self.self_attn(
            self.norm1(x), self.norm1(x), self.norm1(x),
            attn_mask=mask,
        )
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, None  # kv placeholder
