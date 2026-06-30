"""Block-causal attention utilities.

Implements the custom attention mask pattern described in Wan-Streamer:
- Within each streaming unit, user tokens attend to each other bidirectionally,
  agent tokens attend to each other bidirectionally, and agent tokens can see
  all user tokens.
- Across units: strict causal masking.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class StreamBlock:
    """One block of tokens in the multimodal stream."""
    start: int
    end: int
    modal: str           # one of: text_input, audio_input, video_input,
                         #          text_output, audio_output, video_output
    unit_idx: int        # streaming unit index


def parse_layout(layout: List[Tuple[int, str]], unit_sizes: List[int]) -> List[StreamBlock]:
    """Parse a flat sequence layout into StreamBlocks.

    Args:
        layout: list of (length, modal_type) defining the full sequence
        unit_sizes: cumulative token counts per streaming unit

    Returns:
        List of StreamBlock with unit assignments
    """
    blocks = []
    offset = 0
    unit_idx = 0
    unit_boundary = unit_sizes[unit_idx] if unit_sizes else float("inf")

    for length, modal in layout:
        end = offset + length
        if end > unit_boundary and unit_idx + 1 < len(unit_sizes):
            unit_idx += 1
            unit_boundary = unit_sizes[unit_idx]

        blocks.append(StreamBlock(
            start=offset, end=end, modal=modal, unit_idx=unit_idx,
        ))
        offset = end

    return blocks


def is_user_block(modal: str) -> bool:
    return "input" in modal


def is_agent_block(modal: str) -> bool:
    return "output" in modal


def create_streaming_mask(
    blocks: List[StreamBlock],
    dtype: torch.dtype = torch.bool,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Create the block-causal attention mask for streaming interaction.

    Attention rules:
    1. Blocks in FUTURE units: NO attention
    2. Blocks in SAME unit:
       a. Same block: FULL bidirectional
       b. User→User: FULL (user tokens see each other)
       c. Agent→Agent: FULL (joint generation with cross-modal coupling)
       d. Agent→User: FULL (agent can see all user input)
       e. User→Agent: NO (user cannot see agent's response before it's generated)
    3. Blocks in PAST units: FULL (all history visible)
    """
    total_len = sum(b.end - b.start for b in blocks)
    mask = torch.zeros(total_len, total_len, dtype=dtype, device=device)

    for i, bi in enumerate(blocks):
        for j, bj in enumerate(blocks):
            # Rule 1: future units blocked
            if bj.unit_idx > bi.unit_idx:
                continue

            same_unit = bj.unit_idx == bi.unit_idx

            if same_unit:
                if bi.start == bj.start:
                    # Rule 2a: same block — full bidirectional
                    mask[bi.start:bi.end, bj.start:bj.end] = True
                elif is_user_block(bi.modal) and is_user_block(bj.modal):
                    # Rule 2b: user→user
                    mask[bi.start:bi.end, bj.start:bj.end] = True
                elif is_agent_block(bi.modal) and is_agent_block(bj.modal):
                    # Rule 2c: agent→agent (joint generation)
                    mask[bi.start:bi.end, bj.start:bj.end] = True
                elif is_agent_block(bi.modal) and is_user_block(bj.modal):
                    # Rule 2d: agent→user
                    mask[bi.start:bi.end, bj.start:bj.end] = True
                # Rule 2e: user→agent — blocked (implicitly False)
            else:
                # Rule 3: past units — full access
                mask[bi.start:bi.end, bj.start:bj.end] = True

    return mask


def create_causal_unit_mask(
    seq_len: int,
    unit_boundaries: List[int],
    blocks_per_unit: List[List[StreamBlock]],
    dtype: torch.dtype = torch.bool,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Alternative: create mask from unit-boundary-based block list.

    Args:
        seq_len: total sequence length
        unit_boundaries: list of ending positions for each unit
        blocks_per_unit: blocks organized per streaming unit
    """
    mask = torch.zeros(seq_len, seq_len, dtype=dtype, device=device)

    for unit_a, blocks_a in enumerate(blocks_per_unit):
        for unit_b, blocks_b in enumerate(blocks_per_unit):
            if unit_b > unit_a:
                continue  # future

            if unit_b == unit_a:
                # Same-unit rules
                for bi in blocks_a:
                    for bj in blocks_b:
                        if bi.start == bj.start:
                            mask[bi.start:bi.end, bj.start:bj.end] = True
                        elif is_user_block(bi.modal) and is_user_block(bj.modal):
                            mask[bi.start:bi.end, bj.start:bj.end] = True
                        elif is_agent_block(bi.modal) and is_agent_block(bj.modal):
                            mask[bi.start:bi.end, bj.start:bj.end] = True
                        elif is_agent_block(bi.modal) and is_user_block(bj.modal):
                            mask[bi.start:bi.end, bj.start:bj.end] = True
            else:
                # Past units — full
                for bi in blocks_a:
                    for bj in blocks_b:
                        mask[bi.start:bi.end, bj.start:bj.end] = True

    return mask


def to_float_mask(
    bool_mask: torch.Tensor,
    mask_value: float = float("-inf"),
) -> torch.Tensor:
    """Convert boolean mask to float mask for attention (True → 0, False → -inf)."""
    return torch.where(bool_mask, 0.0, mask_value)
