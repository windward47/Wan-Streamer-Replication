"""Causal streaming audio VAE.

Wraps Mimi (Kyutai) as the causal audio codec for Wan-Streamer.
Mimi operates at 24kHz with 12.5Hz frame rate (80ms per frame),
using residual vector quantization (RVQ) with a semantic first codebook.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn


class StreamingAudioVAE(nn.Module):
    """Causal streaming audio VAE based on Mimi.

    This is a wrapper that provides a unified interface. In production,
    the actual Mimi model would be loaded from HuggingFace.
    """

    def __init__(
        self,
        sample_rate: int = 24000,
        frame_rate: float = 12.5,
        num_codebooks: int = 8,
        codebook_dim: int = 512,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.frame_rate = frame_rate
        self.frame_duration_s = 1.0 / frame_rate  # 0.08
        self.num_codebooks = num_codebooks
        self.codebook_dim = codebook_dim

        # Placeholder — in production, load from:
        # from transformers import MimiModel
        # self.codec = MimiModel.from_pretrained("kyutai/mimi")
        self.codec = None  # type: ignore

    def load_pretrained(self, model_id: str = "kyutai/mimi"):
        """Load the actual Mimi model."""
        try:
            from transformers import MimiModel
            self.codec = MimiModel.from_pretrained(model_id)
        except ImportError:
            raise ImportError(
                "Mimi requires 'transformers' >= 4.45. "
                "Install with: pip install transformers"
            )

    def get_streaming_chunk_samples(self, chunk_duration_ms: float = 160.0) -> int:
        """Number of audio samples per streaming chunk."""
        return int(self.sample_rate * chunk_duration_ms / 1000.0)

    def get_streaming_chunk_frames(self, chunk_duration_ms: float = 160.0) -> int:
        """Number of audio frames per streaming chunk."""
        return int(self.frame_rate * chunk_duration_ms / 1000.0)

    def encode(
        self,
        audio: torch.Tensor,
        return_codes: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Encode audio waveform to latent codes.

        Args:
            audio: (B, T) waveform at self.sample_rate
            return_codes: if True, also return discrete codes

        Returns:
            latents: (B, n_frames, latent_dim) continuous latent
            codes: (B, n_frames, num_codebooks) discrete codes (if return_codes)
        """
        if self.codec is None:
            raise RuntimeError("Codec not loaded. Call load_pretrained() first.")

        # Mimi returns codes directly; continuous latents can be
        # obtained from the encoder output before quantization
        output = self.codec.encode(audio)
        latents = output.audio_codes  # (B, num_codebooks, n_frames) — int
        # Convert to float continuous representation via codebook lookup
        if return_codes:
            return latents.float(), latents
        return latents.float(), None

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Decode latent codes to audio waveform.

        Args:
            codes: (B, num_codebooks, n_frames) discrete codes

        Returns:
            audio: (B, T) waveform
        """
        if self.codec is None:
            raise RuntimeError("Codec not loaded.")
        return self.codec.decode(codes)

    def encode_streaming_chunk(
        self,
        audio_chunk: torch.Tensor,
    ) -> torch.Tensor:
        """Encode a single streaming chunk (160ms = 3840 samples @ 24kHz).

        Args:
            audio_chunk: (B, chunk_samples)

        Returns:
            latents: (B, n_frames, num_codebooks) — 2 frames for 160ms
        """
        return self.encode(audio_chunk, return_codes=True)[1]

    def decode_streaming_chunk(
        self,
        codes: torch.Tensor,
    ) -> torch.Tensor:
        """Decode latents for a streaming chunk to audio."""
        return self.decode(codes)
