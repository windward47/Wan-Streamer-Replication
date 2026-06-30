"""Tests for model configuration and transformer."""

import torch
import pytest

from configs.model_config import WanStreamerConfig, SmallConfig, MediumConfig
from src.models.transformer import (
    ModalEmbedding,
    BlockInfo,
    build_block_info,
    create_block_causal_mask,
)


class TestModelConfig:
    """Test configuration dataclasses."""

    def test_default_config(self):
        config = WanStreamerConfig()
        assert config.hidden_size == 3584
        assert config.num_hidden_layers == 28
        assert config.vocab_size == 152064

    def test_small_config(self):
        config = SmallConfig()
        assert config.hidden_size == 896
        assert config.num_attention_heads == 14

    def test_medium_config(self):
        config = MediumConfig()
        assert config.hidden_size == 1536

    def test_streaming_params(self):
        config = WanStreamerConfig()
        assert config.streaming_unit_ms == 160
        assert config.frames_per_unit == 4  # 25fps * 0.16s
        assert config.audio_tokens_per_unit == 2  # 12.5Hz * 0.16s


class TestModalEmbedding:
    """Test modal type embeddings."""

    def test_embedding_output_shape(self):
        config = WanStreamerConfig()
        emb = ModalEmbedding(config)
        modal_types = ["text_input", "audio_input", "video_input",
                       "text_output", "audio_output", "video_output"]
        out = emb(modal_types)
        assert out.shape == (6, config.hidden_size)

    def test_embedding_is_learnable(self):
        config = WanStreamerConfig()
        emb = ModalEmbedding(config)
        assert any(p.requires_grad for p in emb.parameters())


class TestBlockCausalMaskIntegration:
    """Integration tests for block-causal mask with the transformer module."""

    def test_mask_creation_basic(self):
        layout = [
            (4, "video_input"),
            (2, "audio_input"),
            (3, "text_output"),
        ]
        blocks = build_block_info(layout)
        mask = create_block_causal_mask(9, blocks, torch.device("cpu"))

        # Check shape
        assert mask.shape == (9, 9)
        # Diagonal should be True (self-attention)
        assert mask.diag().all()

    def test_mask_respects_user_agent_boundary(self):
        """User cannot peek at agent's future output."""
        layout = [
            (2, "text_input"),
            (2, "text_output"),
        ]
        blocks = build_block_info(layout)
        mask = create_block_causal_mask(4, blocks, torch.device("cpu"))

        # text_input[0] cannot see text_output[2]
        assert mask[0, 2].item() is False
        # text_input[1] cannot see text_output[3]
        assert mask[1, 3].item() is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
