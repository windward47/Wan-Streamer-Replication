"""Conditional flow matching for joint audio-visual generation.

Implements the Flow Matching training objective and ODE solver
for Wan-Streamer's audio+video latent generation.
"""

from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Noise schedule & interpolation
# ---------------------------------------------------------------------------

class LinearFlowScheduler:
    """Linear interpolation path: x_t = (1-t) * x_0 + t * ε."""

    def __init__(self, shift: float = 3.0):
        self.shift = shift

    def sample_time(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Sample flow times t ~ U[0, 1]."""
        return torch.rand(batch_size, device=device)

    def sample_noise(
        self, shape: Tuple[int, ...], device: torch.device
    ) -> torch.Tensor:
        """Sample Gaussian noise."""
        return torch.randn(shape, device=device)

    def interpolate(
        self, x0: torch.Tensor, eps: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """x_t = (1-t)*x_0 + t*eps."""
        t = self._reshape_t(t, x0)
        return (1 - t) * x0 + t * eps

    def velocity(self, x0: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        """Target velocity: v = eps - x_0."""
        return eps - x0

    def _reshape_t(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Reshape t to broadcast with x."""
        return t.reshape(-1, *([1] * (x.ndim - 1)))


# ---------------------------------------------------------------------------
# Flow Matching Loss
# ---------------------------------------------------------------------------

class FlowMatchingLoss(nn.Module):
    """Flow matching training loss for audio-visual generation.

    L_FM = E_ε || v_θ(z_t, c, t) - (ε - z_0) ||²
    """

    def __init__(
        self,
        scheduler: Optional[LinearFlowScheduler] = None,
        audio_weight: float = 1.0,
        video_weight: float = 1.0,
    ):
        super().__init__()
        self.scheduler = scheduler or LinearFlowScheduler()
        self.audio_weight = audio_weight
        self.video_weight = video_weight

    def forward(
        self,
        model_output: dict,
        z0_audio: torch.Tensor,
        z0_video: torch.Tensor,
        t: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """Compute flow matching loss.

        Args:
            model_output: dict with 'audio_velocities', 'video_velocities'
            z0_audio: (B, N_a, d_a) clean audio latents
            z0_video: (B, N_v, d_v) clean video latents
            t: (B,) flow times

        Returns:
            total_loss: scalar
            losses: dict with per-modality losses
        """
        # Target velocities
        eps_a = self.scheduler.sample_noise(z0_audio.shape, z0_audio.device)
        eps_v = self.scheduler.sample_noise(z0_video.shape, z0_video.device)

        v_target_a = self.scheduler.velocity(z0_audio, eps_a)
        v_target_v = self.scheduler.velocity(z0_video, eps_v)

        # Predicted velocities
        v_pred_a = model_output.get("audio_velocities")
        v_pred_v = model_output.get("video_velocities")

        losses = {}
        total = 0.0

        if v_pred_a is not None and v_target_a is not None:
            loss_a = F.mse_loss(v_pred_a, v_target_a)
            losses["audio_fm"] = loss_a
            total += self.audio_weight * loss_a

        if v_pred_v is not None and v_target_v is not None:
            loss_v = F.mse_loss(v_pred_v, v_target_v)
            losses["video_fm"] = loss_v
            total += self.video_weight * loss_v

        return total, losses


# ---------------------------------------------------------------------------
# Flow ODE Solver (inference)
# ---------------------------------------------------------------------------

class FlowODESolver:
    """Multi-step ODE solver for flow matching inference.

    Uses a simple Euler or Heun method. For production, use the
    DPM-Solver from Wan2.1's fm_solvers.py.
    """

    def __init__(
        self,
        num_steps: int = 4,
        method: str = "euler",
    ):
        self.num_steps = num_steps
        self.method = method

    def solve(
        self,
        model_fn: Callable,
        z_shape_audio: Tuple[int, ...],
        z_shape_video: Tuple[int, ...],
        context: dict,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Solve the flow ODE from noise to data.

        Args:
            model_fn: (zt_a, zt_v, t, context) → (v_a, v_v)
            z_shape_audio: shape of audio latent
            z_shape_video: shape of video latent
            context: conditioning context (KV-cache, etc.)
            device, dtype: tensor properties

        Returns:
            z0_audio, z0_video: estimated clean latents
        """
        dt = 1.0 / self.num_steps

        # Start from noise at t=1
        zt_a = torch.randn(z_shape_audio, device=device, dtype=dtype)
        zt_v = torch.randn(z_shape_video, device=device, dtype=dtype)

        for step in range(self.num_steps):
            t = 1.0 - step * dt  # Current time (1 → 0)
            t_tensor = torch.full((z_shape_audio[0],), t, device=device)

            v_a, v_v = model_fn(zt_a, zt_v, t_tensor, context)

            if self.method == "euler":
                # dx/dt = v  →  x_{t-dt} = x_t - v * dt
                zt_a = zt_a - v_a * dt
                zt_v = zt_v - v_v * dt
            elif self.method == "heun":
                # Heun's 2nd order
                t_next = t - dt
                t_next_tensor = torch.full_like(t_tensor, t_next)

                zt_a_pred = zt_a - v_a * dt
                zt_v_pred = zt_v - v_v * dt

                v_a_next, v_v_next = model_fn(zt_a_pred, zt_v_pred, t_next_tensor, context)

                zt_a = zt_a - 0.5 * (v_a + v_a_next) * dt
                zt_v = zt_v - 0.5 * (v_v + v_v_next) * dt

        return zt_a, zt_v  # ≈ z0_a, z0_v


# ---------------------------------------------------------------------------
# Teacher-student distillation
# ---------------------------------------------------------------------------

class FlowDistillationLoss(nn.Module):
    """Distillation loss: match student velocity predictions to teacher's."""

    def __init__(self):
        super().__init__()

    def forward(
        self,
        student_velocity: torch.Tensor,
        teacher_velocity: torch.Tensor,
    ) -> torch.Tensor:
        """L2 distance between student and teacher velocity predictions."""
        return F.mse_loss(student_velocity, teacher_velocity)
