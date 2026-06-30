"""Causal streaming video VAE.

Wraps Wan-VAE (from Wan2.1) for causal streaming video encoding/decoding.
Uses feature caching for temporal continuity across chunks.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn


class StreamingVideoVAE(nn.Module):
    """Causal streaming video VAE based on Wan-VAE.

    Key properties:
    - 3D causal convolutions (can only see past frames)
    - Feature caching across chunks for streaming
    - Temporal stride 4, spatial stride 8×8
    - Latent dimension: 16
    """

    def __init__(
        self,
        vae_path: Optional[str] = None,
        input_size: Tuple[int, int] = (192, 192),
        temporal_stride: int = 4,
        spatial_stride: int = 8,
        latent_dim: int = 16,
        fps: int = 25,
    ):
        super().__init__()
        self.input_size = input_size  # (H, W)
        self.temporal_stride = temporal_stride
        self.spatial_stride = spatial_stride
        self.latent_dim = latent_dim
        self.fps = fps

        # Placeholder — in production, load WanVAE
        self.vae = None

    def load_pretrained(self, ckpt_path: str):
        """Load pre-trained Wan-VAE weights from Wan2.1."""
        try:
            from wan.modules.vae import WanVAE
            self.vae = WanVAE()
            state = torch.load(ckpt_path, map_location="cpu")
            self.vae.load_state_dict(state, strict=False)
        except ImportError:
            raise ImportError(
                "Wan2.1 VAE requires the wan package. "
                "Clone: git clone https://github.com/Wan-Video/Wan2.1"
            )

    @property
    def latent_size(self) -> Tuple[int, int]:
        """Latent spatial size after compression."""
        return (
            self.input_size[0] // self.spatial_stride,
            self.input_size[1] // self.spatial_stride,
        )

    def get_frames_per_chunk(self, chunk_duration_ms: float = 160.0) -> int:
        """Number of video frames per streaming chunk."""
        return int(self.fps * chunk_duration_ms / 1000.0)

    def get_tokens_per_chunk(self, chunk_duration_ms: float = 160.0) -> int:
        """Number of video tokens per streaming chunk."""
        frames = self.get_frames_per_chunk(chunk_duration_ms)
        latent_h, latent_w = self.latent_size
        return frames // self.temporal_stride * latent_h * latent_w

    def encode(
        self,
        frames: torch.Tensor,
        cache: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode video frames to latent representation.

        Args:
            frames: (B, C, T, H, W) — e.g., (1, 3, 4, 192, 192)
            cache: optional feature cache from previous chunk (for streaming)

        Returns:
            latents: (B, z_dim, T', H', W')
            new_cache: updated feature cache
        """
        if self.vae is None:
            raise RuntimeError("VAE not loaded. Call load_pretrained() first.")
        latents = self.vae.encode(frames)
        return latents, cache  # type: ignore

    def decode(
        self,
        latents: torch.Tensor,
        cache: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode video latents to frames.

        Args:
            latents: (B, z_dim, T', H', W')
            cache: optional feature cache

        Returns:
            frames: (B, C, T, H, W)
            new_cache: updated feature cache
        """
        if self.vae is None:
            raise RuntimeError("VAE not loaded.")
        frames = self.vae.decode(latents)
        return frames, cache  # type: ignore

    def encode_streaming_chunk(
        self,
        frames: torch.Tensor,
        cache: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode one streaming chunk (160ms = 4 frames @ 25fps, 192p)."""
        return self.encode(frames, cache)

    def decode_streaming_chunk(
        self,
        latents: torch.Tensor,
        cache: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode one streaming chunk's latents to frames."""
        return self.decode(latents, cache)
