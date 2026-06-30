"""Three-stage trainer for Wan-Streamer.

Stage 1: Independent-task pretraining (understanding + generation)
Stage 2: End-to-end interaction training (full-duplex)
Stage 3: Distillation for low-latency streaming
"""

import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from configs.model_config import WanStreamerConfig
from src.models.transformer import WanStreamerTransformer
from src.models.flow_matching import FlowMatchingLoss, LinearFlowScheduler
from src.training.losses import CombinedLoss

logger = logging.getLogger(__name__)


class WanStreamerTrainer:
    """Orchestrates the three-stage training process."""

    def __init__(
        self,
        config: WanStreamerConfig,
        model: WanStreamerTransformer,
        output_dir: str = "./checkpoints",
    ):
        self.config = config
        self.model = model
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Flow matching components
        self.flow_scheduler = LinearFlowScheduler(shift=config.flow_shift)
        self.flow_loss = FlowMatchingLoss(
            scheduler=self.flow_scheduler,
            audio_weight=config.audio_loss_weight,
            video_weight=config.video_loss_weight,
        )

        # Combined loss
        self.combined_loss = CombinedLoss(
            text_weight=config.text_loss_weight,
            flow_loss=self.flow_loss,
        )

        # Optimizer
        self.optimizer = AdamW(
            model.parameters(),
            lr=config.stage1_learning_rate,
            betas=(0.9, 0.95),
            weight_decay=0.1,
        )

    def train_stage1(
        self,
        train_loader,
        val_loader=None,
        num_epochs: int = 10,
        gradient_accumulation_steps: int = 8,
        log_interval: int = 100,
    ):
        """Stage 1: Independent-task pretraining.

        Trains on mixed understanding (text CE) and generation (flow matching) tasks.
        """
        logger.info("=== Stage 1: Independent-task pretraining ===")
        self.optimizer.param_groups[0]["lr"] = self.config.stage1_learning_rate
        scheduler = CosineAnnealingLR(self.optimizer, T_max=num_epochs)

        self.model.train()
        global_step = 0

        for epoch in range(num_epochs):
            for batch_idx, batch in enumerate(train_loader):
                loss, loss_dict = self._training_step(batch)
                loss = loss / gradient_accumulation_steps
                loss.backward()

                if (batch_idx + 1) % gradient_accumulation_steps == 0:
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    global_step += 1

                if global_step % log_interval == 0:
                    logger.info(
                        f"Stage1 Epoch {epoch} Step {global_step}: "
                        f"loss={loss_dict}"
                    )

            scheduler.step()

            if val_loader:
                val_metrics = self._validate(val_loader)
                logger.info(f"Stage1 Epoch {epoch} Validation: {val_metrics}")

            self._save_checkpoint(f"stage1_epoch{epoch}.pt")

    def train_stage2(
        self,
        interaction_loader,
        val_loader=None,
        num_epochs: int = 5,
        gradient_accumulation_steps: int = 8,
        log_interval: int = 50,
    ):
        """Stage 2: End-to-end interaction training.

        Trains on full-duplex interaction data with interleaved modalities.
        Generated latents are committed to history for subsequent units.
        """
        logger.info("=== Stage 2: End-to-end interaction training ===")
        self.optimizer.param_groups[0]["lr"] = self.config.stage2_learning_rate
        scheduler = CosineAnnealingLR(self.optimizer, T_max=num_epochs)

        self.model.train()
        global_step = 0

        for epoch in range(num_epochs):
            history = None  # streaming history state

            for batch_idx, batch in enumerate(interaction_loader):
                # Incorporate history into the model input
                loss, loss_dict, history = self._interaction_step(batch, history)
                loss = loss / gradient_accumulation_steps
                loss.backward()

                if (batch_idx + 1) % gradient_accumulation_steps == 0:
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    global_step += 1

                if global_step % log_interval == 0:
                    logger.info(
                        f"Stage2 Epoch {epoch} Step {global_step}: "
                        f"loss={loss_dict}"
                    )

            scheduler.step()

            if val_loader:
                val_metrics = self._validate_interaction(val_loader)
                logger.info(f"Stage2 Epoch {epoch} Validation: {val_metrics}")

            self._save_checkpoint(f"stage2_epoch{epoch}.pt")

    def train_stage3(
        self,
        student_model: WanStreamerTransformer,
        teacher_model: WanStreamerTransformer,
        train_loader,
        num_epochs: int = 3,
    ):
        """Stage 3: Distillation for low-latency streaming.

        Teacher (CFG + many solver steps) → Student (no CFG + few steps).
        """
        logger.info("=== Stage 3: Distillation ===")
        optimizer = AdamW(
            student_model.parameters(),
            lr=self.config.stage3_learning_rate,
        )

        teacher_model.eval()
        student_model.train()

        for epoch in range(num_epochs):
            for batch_idx, batch in enumerate(train_loader):
                # Teacher forward (with CFG, more steps)
                with torch.no_grad():
                    teacher_out = teacher_model(**batch)

                # Student forward (no CFG, few steps)
                student_out = student_model(**batch)

                # Distillation loss: match student to teacher
                loss = F.mse_loss(
                    student_out["audio_velocities"],
                    teacher_out["audio_velocities"],
                ) + F.mse_loss(
                    student_out["video_velocities"],
                    teacher_out["video_velocities"],
                )

                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

            self._save_checkpoint(f"stage3_epoch{epoch}.pt")

        return student_model

    def _training_step(self, batch: dict) -> tuple:
        """Single training step for Stage 1."""
        # Extract inputs
        text_tokens = batch.get("text_tokens")
        audio_latents = batch.get("audio_latents")
        video_latents = batch.get("video_latents")
        layout = batch.get("layout")
        target_text = batch.get("target_text")
        target_audio = batch.get("target_audio")
        target_video = batch.get("target_video")

        # Forward
        t = self.flow_scheduler.sample_time(
            text_tokens.shape[0], text_tokens.device,
        )
        model_out = self.model(
            text_tokens=text_tokens,
            audio_latents=audio_latents,
            video_latents=video_latents,
            sequence_layout=layout,
            flow_time=t,
        )

        # Compute loss
        loss, loss_dict = self.combined_loss(
            model_out, target_text, target_audio, target_video, t,
        )

        return loss, loss_dict

    def _interaction_step(self, batch: dict, history: dict) -> tuple:
        """Single interaction step for Stage 2.

        Includes history commit: generated latents become context for next unit.
        """
        # TODO: Implement streaming interaction step with history commit
        loss, loss_dict = self._training_step(batch)

        # Update history with generated outputs
        new_history = {}
        if history is not None:
            new_history = {**history, **new_history}

        return loss, loss_dict, new_history

    def _validate(self, val_loader) -> dict:
        """Validation for Stages 1 & 2."""
        self.model.eval()
        total_loss = 0.0
        total_samples = 0

        with torch.no_grad():
            for batch in val_loader:
                loss, _ = self._training_step(batch)
                total_loss += loss.item() * batch["text_tokens"].shape[0]
                total_samples += batch["text_tokens"].shape[0]

        self.model.train()
        return {"val_loss": total_loss / max(total_samples, 1)}

    def _validate_interaction(self, val_loader) -> dict:
        """Validation for interaction training."""
        return self._validate(val_loader)  # same for now

    def _save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        path = self.output_dir / filename
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config,
        }, path)
        logger.info(f"Saved checkpoint: {path}")


# F import for distillation
import torch.nn.functional as F
