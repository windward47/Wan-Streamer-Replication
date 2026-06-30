"""Performer process for Wan-Streamer inference.

The performer runs on GPU 1 and handles:
1. Receiving KV-cache slices from the thinker
2. Running the flow-matching solver for audio-visual latent generation
3. Sending generated latents back to the thinker
"""

import logging
from typing import Optional

import torch

from configs.model_config import WanStreamerConfig
from src.models.transformer import WanStreamerTransformer
from src.models.flow_matching import FlowODESolver

logger = logging.getLogger(__name__)


class Performer:
    """The "generation" side of the streaming pipeline.

    Only runs the flow-matching solver — never runs encoders or decoders.
    """

    def __init__(
        self,
        config: WanStreamerConfig,
        model: WanStreamerTransformer,
        solver: Optional[FlowODESolver] = None,
        device: torch.device = torch.device("cuda:1"),
    ):
        self.config = config
        self.model = model
        self.device = device

        # Flow matching solver
        self.solver = solver or FlowODESolver(
            num_steps=config.flow_solver_steps,
            method="euler",
        )

        # Received state from thinker
        self.full_kv: Optional[list] = None
        self.context: dict = {}

    @torch.inference_mode()
    def step(self, kv_slice: list) -> dict:
        """Run flow-matching latent generation.

        Args:
            kv_slice: KV-cache slice from thinker (latest streaming step)

        Returns:
            {"audio_latents": ..., "video_latents": ...}
        """
        # Update full KV cache with new slice
        if self.full_kv is None:
            self.full_kv = kv_slice
        else:
            # Append new KV slice to existing cache
            for i, (old_k, old_v) in enumerate(self.full_kv):
                if kv_slice[i] is not None:
                    new_k, new_v = kv_slice[i]
                    self.full_kv[i] = (
                        torch.cat([old_k, new_k], dim=2),
                        torch.cat([old_v, new_v], dim=2),
                    )

        # Run flow matching solver
        audio_shape, video_shape = self._get_latent_shapes()

        z0_audio, z0_video = self.solver.solve(
            model_fn=self._model_wrapper,
            z_shape_audio=audio_shape,
            z_shape_video=video_shape,
            context={"kv": self.full_kv, **self.context},
            device=self.device,
        )

        return {
            "audio_latents": z0_audio,
            "video_latents": z0_video,
        }

    def _model_wrapper(
        self,
        zt_a: torch.Tensor,
        zt_v: torch.Tensor,
        t: torch.Tensor,
        context: dict,
    ):
        """Wrap the model's flow head for the solver.

        Returns (v_a, v_v) velocity predictions.
        """
        # Run only the flow head of the model
        # In production, this does NOT run the full transformer
        # — it uses the KV cache context directly
        kv = context["kv"]

        # Placeholder: compute velocity from flow head conditioned on KV
        # v_a = model.flow_audio_head(zt_a, kv, t)
        # v_v = model.flow_video_head(zt_v, kv, t)
        v_a = torch.zeros_like(zt_a)
        v_v = torch.zeros_like(zt_v)

        return v_a, v_v

    def _get_latent_shapes(self):
        """Get target latent shapes for current streaming unit."""
        batch_size = 1
        audio_tokens = self.config.audio_tokens_per_unit
        video_tokens = self.config.video_tokens_per_unit
        audio_dim = self.config.audio_latent_dim
        video_dim = self.config.video_latent_dim

        return (
            (batch_size, audio_tokens, audio_dim),
            (batch_size, video_tokens, video_dim),
        )

    def reset(self):
        """Reset state for a new conversation."""
        self.full_kv = None
        self.context = {}
