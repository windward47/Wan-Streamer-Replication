"""Thinker process for Wan-Streamer inference.

The thinker runs on GPU 0 and handles:
1. Encoding current user audio-visual observations (causal)
2. Running the token-causal Transformer pass for language prediction & state update
3. Decoding the previous unit's generated latents into audio/video output
4. Exchanging KV-cache slices with the performer
"""

import logging
from typing import Optional

import torch

from configs.model_config import WanStreamerConfig
from src.models.transformer import WanStreamerTransformer

logger = logging.getLogger(__name__)


class Thinker:
    """The "understanding" side of the streaming pipeline."""

    def __init__(
        self,
        config: WanStreamerConfig,
        model: WanStreamerTransformer,
        audio_encoder,
        video_encoder,
        audio_decoder,
        video_decoder,
        device: torch.device = torch.device("cuda:0"),
    ):
        self.config = config
        self.model = model
        self.audio_encoder = audio_encoder
        self.video_encoder = video_encoder
        self.audio_decoder = audio_decoder
        self.video_decoder = video_decoder
        self.device = device

        # Streaming state
        self.history_kv: Optional[list] = None
        self.history_text: list = []
        self.history_audio_latents: list = []
        self.history_video_latents: list = []
        self.unit_idx: int = 0

        # Caches for causal encoders/decoders
        self.audio_enc_cache: Optional[torch.Tensor] = None
        self.audio_dec_cache: Optional[torch.Tensor] = None
        self.video_enc_cache: Optional[torch.Tensor] = None
        self.video_dec_cache: Optional[torch.Tensor] = None

    @torch.inference_mode()
    def step(
        self,
        user_audio: torch.Tensor,
        user_video: torch.Tensor,
        user_text_tokens: Optional[torch.Tensor] = None,
        performer_latents: Optional[dict] = None,
    ) -> dict:
        """Execute one streaming step (~160ms).

        Args:
            user_audio: (B, audio_samples) current user audio chunk
            user_video: (B, C, T, H, W) current user video chunk
            user_text_tokens: (B, T) optional text from ASR
            performer_latents: {audio: ..., video: ...} from previous performer step

        Returns:
            {
                "audio_output": waveform,
                "video_output": frames,
                "text_output": str,
                "kv_slice": ...  # to send to performer
            }
        """
        # 1. Encode current user observations
        u_a, self.audio_enc_cache = self.audio_encoder(
            user_audio, self.audio_enc_cache,
        )
        u_v, self.video_enc_cache = self.video_encoder(
            user_video, self.video_enc_cache,
        )

        # 2. Build input sequence
        layout, text_tokens, audio_latents, video_latents = self._build_input(
            user_text_tokens, u_a, u_v,
        )

        # 3. Run transformer
        model_out = self.model(
            text_tokens=text_tokens,
            audio_latents=audio_latents,
            video_latents=video_latents,
            sequence_layout=layout,
            past_key_values=self.history_kv,
        )

        # Update KV cache
        self.history_kv = model_out.get("past_key_values")

        # 4. Decode previous unit's latents (if available)
        audio_out = None
        video_out = None
        if performer_latents is not None:
            audio_out, self.audio_dec_cache = self.audio_decoder(
                performer_latents["audio"], self.audio_dec_cache,
            )
            video_out, self.video_dec_cache = self.video_decoder(
                performer_latents["video"], self.video_dec_cache,
            )

        # 5. Extract text output
        text_out = None
        if model_out.get("text_logits") is not None:
            text_ids = model_out["text_logits"].argmax(dim=-1)
            text_out = text_ids  # detokenize later

        # 6. Update history
        self._update_history(user_text_tokens, u_a, u_v, text_out)

        self.unit_idx += 1

        return {
            "audio_output": audio_out,
            "video_output": video_out,
            "text_output": text_out,
            "kv_slice": model_out.get("past_key_values"),
        }

    def _build_input(
        self,
        text_tokens: Optional[torch.Tensor],
        audio_latents: torch.Tensor,
        video_latents: torch.Tensor,
    ):
        """Build the interleaved input sequence."""
        # Layout: [video_input] [audio_input] [text_input] [text_output] [audio_output] [video_output]
        n_vid = video_latents.shape[1] if video_latents is not None else 0
        n_aud = audio_latents.shape[1] if audio_latents is not None else 0
        n_txt = text_tokens.shape[1] if text_tokens is not None else 0

        layout = []
        all_text = []
        all_audio = []
        all_video = []

        if n_vid > 0:
            layout.append((n_vid, "video_input"))
            all_video.append(video_latents)
        if n_aud > 0:
            layout.append((n_aud, "audio_input"))
            all_audio.append(audio_latents)
        if n_txt > 0:
            layout.append((n_txt, "text_input"))
            all_text.append(text_tokens)

        # Concatenate
        text_t = torch.cat(all_text, dim=1) if all_text else torch.empty(1, 0, dtype=torch.long)
        audio_t = torch.cat(all_audio, dim=1) if all_audio else torch.empty(1, 0, self.config.audio_latent_dim)
        video_t = torch.cat(all_video, dim=1) if all_video else torch.empty(1, 0, self.config.video_latent_dim)

        return layout, text_t, audio_t, video_t

    def _update_history(self, text, audio, video, agent_text):
        """Append observed/generated tokens to history."""
        if text is not None:
            self.history_text.append(text)
        if audio is not None:
            self.history_audio_latents.append(audio)
        if video is not None:
            self.history_video_latents.append(video)

    def reset(self):
        """Reset streaming state for a new conversation."""
        self.history_kv = None
        self.history_text = []
        self.history_audio_latents = []
        self.history_video_latents = []
        self.unit_idx = 0
        self.audio_enc_cache = None
        self.audio_dec_cache = None
        self.video_enc_cache = None
        self.video_dec_cache = None
