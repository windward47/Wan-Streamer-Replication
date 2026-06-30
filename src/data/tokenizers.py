"""Unified multimodal tokenizer.

Combines:
- Qwen tokenizer for discrete text tokens
- StreamingAudioVAE (Mimi) for audio → latent tokens
- StreamingVideoVAE (Wan-VAE) for video → latent tokens

Produces interleaved token sequences with modal type annotations.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from configs.model_config import WanStreamerConfig


@dataclass
class TokenizedUnit:
    """One streaming unit's tokenized data."""
    unit_idx: int
    text_tokens: torch.Tensor         # (B, T_text) — discrete
    audio_latents: torch.Tensor       # (B, T_audio, d_audio) — continuous
    video_latents: torch.Tensor       # (B, T_video, d_video) — continuous
    layout: List[Tuple[int, str]]     # (length, modal_type) pairs


class UnifiedTokenizer(nn.Module):
    """Unified tokenizer for Wan-Streamer's multimodal streaming data."""

    def __init__(
        self,
        config: WanStreamerConfig,
        audio_vae: nn.Module,
        video_vae: nn.Module,
    ):
        super().__init__()
        self.config = config
        self.audio_vae = audio_vae
        self.video_vae = video_vae

        # Text tokenizer (Qwen)
        try:
            from transformers import AutoTokenizer
            self.text_tokenizer = AutoTokenizer.from_pretrained(
                "Qwen/Qwen2.5-0.5B", trust_remote_code=True,
            )
        except Exception:
            self.text_tokenizer = None  # will be set later

    def set_text_tokenizer(self, tokenizer):
        """Set or replace the text tokenizer."""
        self.text_tokenizer = tokenizer

    def tokenize_text(
        self,
        texts: List[str],
        max_length: int = 512,
    ) -> torch.Tensor:
        """Tokenize text strings to discrete token IDs."""
        if self.text_tokenizer is None:
            raise RuntimeError("Text tokenizer not set.")
        enc = self.text_tokenizer(
            texts, return_tensors="pt", padding=True,
            truncation=True, max_length=max_length,
        )
        return enc.input_ids

    def detokenize_text(self, token_ids: torch.Tensor) -> List[str]:
        """Convert discrete token IDs back to text."""
        if self.text_tokenizer is None:
            raise RuntimeError("Text tokenizer not set.")
        return self.text_tokenizer.batch_decode(token_ids, skip_special_tokens=True)

    def tokenize_audio(
        self,
        audio: torch.Tensor,
    ) -> torch.Tensor:
        """Encode audio waveform to latent tokens.

        Args:
            audio: (B, T_samples) waveform

        Returns:
            codes: (B, n_frames, n_codebooks) discrete codes
        """
        return self.audio_vae.encode_streaming_chunk(audio)

    def detokenize_audio(self, codes: torch.Tensor) -> torch.Tensor:
        """Decode audio latent tokens to waveform."""
        return self.audio_vae.decode_streaming_chunk(codes)

    def tokenize_video(
        self,
        frames: torch.Tensor,
        cache: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode video frames to latent tokens.

        Args:
            frames: (B, C, T, H, W)
            cache: optional feature cache

        Returns:
            latents: (B, z_dim, T', H', W')
            new_cache: updated cache
        """
        return self.video_vae.encode_streaming_chunk(frames, cache)

    def detokenize_video(
        self,
        latents: torch.Tensor,
        cache: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode video latent tokens to frames."""
        return self.video_vae.decode_streaming_chunk(latents, cache)

    def build_streaming_layout(
        self,
        has_user_text: bool = True,
        has_user_audio: bool = True,
        has_user_video: bool = True,
        has_agent_text: bool = True,
        has_agent_audio: bool = True,
        has_agent_video: bool = True,
    ) -> List[Tuple[int, str]]:
        """Build the token sequence layout for one streaming unit.

        Returns list of (token_count, modal_type).
        """
        layout = []
        if has_user_video:
            layout.append((self.video_vae.get_tokens_per_chunk(), "video_input"))
        if has_user_audio:
            layout.append((self.audio_vae.get_streaming_chunk_frames(), "audio_input"))
        if has_user_text:
            layout.append((0, "text_input"))  # dynamic length

        if has_agent_text:
            layout.append((0, "text_output"))  # dynamic length
        if has_agent_audio:
            layout.append((self.audio_vae.get_streaming_chunk_frames(), "audio_output"))
        if has_agent_video:
            layout.append((self.video_vae.get_tokens_per_chunk(), "video_output"))

        return layout
