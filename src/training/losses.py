"""Combined loss functions for Wan-Streamer.

- Text: Cross-entropy (next-token prediction)
- Audio: Flow matching MSE (velocity prediction)
- Video: Flow matching MSE (velocity prediction)
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class CombinedLoss(nn.Module):
    """Combined loss for text (CE) + audio (FM) + video (FM)."""

    def __init__(
        self,
        text_weight: float = 1.0,
        flow_loss: Optional[nn.Module] = None,
        pad_token_id: int = 151643,
    ):
        super().__init__()
        self.text_weight = text_weight
        self.flow_loss = flow_loss
        self.pad_token_id = pad_token_id

    def forward(
        self,
        model_output: dict,
        target_text: Optional[torch.Tensor],
        target_audio: Optional[torch.Tensor],
        target_video: Optional[torch.Tensor],
        flow_time: Optional[torch.Tensor] = None,
    ) -> tuple:
        """Compute combined loss.

        Args:
            model_output: dict with text_logits, audio_velocities, video_velocities
            target_text: (B, T) token IDs for CE loss
            target_audio: (B, N_a, d_a) clean audio latents
            target_video: (B, N_v, d_v) clean video latents
            flow_time: (B,) flow time for FM loss

        Returns:
            total_loss, loss_dict
        """
        losses = {}
        total = 0.0

        # Text CE loss
        logits = model_output.get("text_logits")
        if logits is not None and target_text is not None:
            text_loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                target_text.view(-1),
                ignore_index=self.pad_token_id,
            )
            losses["text_ce"] = text_loss.item()
            total += self.text_weight * text_loss

        # Audio + Video flow matching loss
        if self.flow_loss is not None:
            audio_vel = model_output.get("audio_velocities")
            video_vel = model_output.get("video_velocities")
            if (audio_vel is not None or video_vel is not None) and flow_time is not None:
                fm_loss, fm_dict = self.flow_loss(
                    model_output, target_audio, target_video, flow_time,
                )
                losses.update({k: v.item() if isinstance(v, torch.Tensor) else v
                               for k, v in fm_dict.items()})
                total += fm_loss

        return total, losses
