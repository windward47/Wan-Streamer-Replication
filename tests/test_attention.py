"""Tests for block-causal attention mask."""

import torch
import pytest

from src.models.attention import (
    StreamBlock,
    parse_layout,
    create_streaming_mask,
    is_user_block,
    is_agent_block,
)


class TestBlockCausalMask:
    """Test the block-causal attention mask generation."""

    def test_is_user_block(self):
        assert is_user_block("text_input")
        assert is_user_block("audio_input")
        assert is_user_block("video_input")
        assert not is_user_block("text_output")
        assert not is_user_block("audio_output")

    def test_is_agent_block(self):
        assert is_agent_block("text_output")
        assert is_agent_block("audio_output")
        assert is_agent_block("video_output")
        assert not is_agent_block("text_input")
        assert not is_agent_block("audio_input")

    def test_parse_single_unit_layout(self):
        """Test parsing a single streaming unit."""
        layout = [
            (4, "video_input"),
            (2, "audio_input"),
            (3, "text_input"),
            (5, "text_output"),
            (2, "audio_output"),
            (4, "video_output"),
        ]
        unit_sizes = [20]  # total = 20

        blocks = parse_layout(layout, unit_sizes)

        assert len(blocks) == 6
        # All blocks in unit 0
        assert all(b.unit_idx == 0 for b in blocks)

        # Check boundaries
        assert blocks[0].start == 0 and blocks[0].end == 4   # video_input
        assert blocks[1].start == 4 and blocks[1].end == 6   # audio_input
        assert blocks[2].start == 6 and blocks[2].end == 9   # text_input
        assert blocks[3].start == 9 and blocks[3].end == 14  # text_output
        assert blocks[4].start == 14 and blocks[4].end == 16  # audio_output
        assert blocks[5].start == 16 and blocks[5].end == 20  # video_output

    def test_parse_multi_unit_layout(self):
        """Two streaming units."""
        layout = [
            (4, "video_input"),   # unit 0
            (2, "audio_input"),   # unit 0
            (3, "text_input"),    # unit 0
            (5, "text_output"),   # unit 0
            (4, "video_input"),   # unit 1
            (2, "audio_input"),   # unit 1
            (2, "audio_output"),  # unit 1
        ]
        unit_sizes = [14, 22]  # unit0: 0-13, unit1: 14-21

        blocks = parse_layout(layout, unit_sizes)

        # First 4 blocks in unit 0
        assert blocks[0].unit_idx == 0
        assert blocks[3].unit_idx == 0
        # Last 3 in unit 1
        assert blocks[4].unit_idx == 1
        assert blocks[6].unit_idx == 1

    def test_mask_same_block_bidirectional(self):
        """Tokens within the same block can attend to each other."""
        layout = [(5, "text_input"), (3, "text_output")]
        unit_sizes = [8]
        blocks = parse_layout(layout, unit_sizes)
        mask = create_streaming_mask(blocks)

        # Token 0 can see token 4 (same block, text_input)
        assert mask[0, 4].item() is True
        # Token 4 can see token 0
        assert mask[4, 0].item() is True

    def test_mask_agent_sees_user(self):
        """Agent tokens can see user tokens in the same unit."""
        layout = [
            (4, "video_input"),
            (2, "audio_input"),
            (4, "text_output"),
            (2, "audio_output"),
        ]
        unit_sizes = [12]
        blocks = parse_layout(layout, unit_sizes)
        mask = create_streaming_mask(blocks)

        # text_output (start=6) can see video_input (start=0)
        assert mask[6, 0].item() is True
        # audio_output (start=10) can see audio_input (start=4)
        assert mask[10, 4].item() is True

    def test_mask_user_cannot_see_agent(self):
        """User tokens CANNOT see agent tokens in the same unit."""
        layout = [
            (4, "video_input"),
            (4, "text_output"),
        ]
        unit_sizes = [8]
        blocks = parse_layout(layout, unit_sizes)
        mask = create_streaming_mask(blocks)

        # video_input (start=0) cannot see text_output (start=4)
        assert mask[0, 4].item() is False

    def test_mask_future_unit_blocked(self):
        """Tokens in a future unit are blocked."""
        layout = [
            (2, "text_input"),    # unit 0
            (2, "text_input"),    # unit 1
        ]
        unit_sizes = [2, 4]
        blocks = parse_layout(layout, unit_sizes)
        mask = create_streaming_mask(blocks)

        # Unit 0 cannot see unit 1
        assert mask[0, 2].item() is False
        assert mask[1, 3].item() is False

    def test_mask_past_unit_visible(self):
        """Tokens in a past unit are fully visible."""
        layout = [
            (2, "text_input"),    # unit 0
            (2, "text_output"),   # unit 1
        ]
        unit_sizes = [2, 4]
        blocks = parse_layout(layout, unit_sizes)
        mask = create_streaming_mask(blocks)

        # Unit 1 can see unit 0
        assert mask[2, 0].item() is True
        assert mask[3, 1].item() is True

    def test_mask_agent_agent_same_unit(self):
        """Agent blocks in the same unit can cross-attend (joint generation)."""
        layout = [
            (2, "text_output"),
            (2, "audio_output"),
            (4, "video_output"),
        ]
        unit_sizes = [8]
        blocks = parse_layout(layout, unit_sizes)
        mask = create_streaming_mask(blocks)

        # text_output can see audio_output
        assert mask[0, 2].item() is True
        # audio_output can see video_output
        assert mask[2, 4].item() is True
        # video_output can see text_output
        assert mask[4, 0].item() is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
