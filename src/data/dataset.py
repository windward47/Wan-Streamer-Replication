"""Multi-modal streaming dataset.

Handles loading and streaming of interleaved text/audio/video interaction data.
Each sample is a conversation with synchronized modalities.
"""

from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

import torch
from torch.utils.data import Dataset, IterableDataset


@dataclass
class InteractionTurn:
    """One turn in an audio-visual conversation."""
    user_text: Optional[str] = None
    user_audio: Optional[torch.Tensor] = None   # waveform
    user_video: Optional[torch.Tensor] = None   # (C, T, H, W)
    agent_text: Optional[str] = None
    agent_audio: Optional[torch.Tensor] = None
    agent_video: Optional[torch.Tensor] = None
    duration_ms: int = 160


@dataclass
class StreamingSample:
    """A streaming interaction sample for training."""
    turns: List[InteractionTurn]
    sample_id: str


class InteractionDataset(Dataset):
    """Map-style dataset for interaction data.

    Each item is a full multi-turn interaction.
    """

    def __init__(
        self,
        data_path: str,
        max_turns: int = 20,
        chunk_duration_ms: int = 160,
    ):
        super().__init__()
        self.data_path = data_path
        self.max_turns = max_turns
        self.chunk_duration_ms = chunk_duration_ms
        self.samples: List[StreamingSample] = []

    def load(self):
        """Load interaction data from disk."""
        # TODO: Implement actual data loading
        # Expected format: list of {turns: [{user_text, user_audio_path, ...}, ...]}
        raise NotImplementedError("Data loading not yet implemented")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> StreamingSample:
        return self.samples[idx]


class StreamingInteractionDataset(IterableDataset):
    """Iterable dataset for continuous streaming interaction.

    Yields individual streaming units (160ms chunks) rather than full
    conversations. This is the format used in Stage 2 training.
    """

    def __init__(
        self,
        data_path: str,
        chunk_duration_ms: int = 160,
        audio_sample_rate: int = 24000,
        video_fps: int = 25,
        shuffle_buffer_size: int = 1000,
    ):
        super().__init__()
        self.data_path = data_path
        self.chunk_duration_ms = chunk_duration_ms
        self.audio_sample_rate = audio_sample_rate
        self.video_fps = video_fps
        self.shuffle_buffer_size = shuffle_buffer_size

        # Derived
        self.audio_chunk_samples = int(
            audio_sample_rate * chunk_duration_ms / 1000
        )
        self.video_chunk_frames = int(
            video_fps * chunk_duration_ms / 1000
        )

    def __iter__(self) -> Iterator[InteractionTurn]:
        """Yield streaming chunks from conversations."""
        # TODO: Implement streaming data pipeline
        raise NotImplementedError("Streaming data pipeline not yet implemented")


def collate_streaming_batch(
    batch: List[InteractionTurn],
) -> dict:
    """Collate a batch of streaming units into tensors.

    Returns dict with:
        user_text_tokens: (B, max_len) padded
        user_audio: (B, audio_chunk_samples)
        user_video: (B, C, T, H, W)
        agent_text_tokens: (B, max_len) padded
        agent_audio_latents: (B, n_frames, latent_dim)
        agent_video_latents: (B, z_dim, T', H', W')
    """
    # Placeholder — pad and stack modalities
    return {}
