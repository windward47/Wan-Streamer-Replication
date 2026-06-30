# Wan-Streamer v0.1: End-to-end Real-time Interactive Foundation Models

> **Authors**: Wan Team, Alibaba Group  
> **arXiv**: [2606.25041v3](https://arxiv.org/abs/2606.25041) | **Website**: [wan-streamer.com](https://wan-streamer.com)  
> **License**: CC BY 4.0 | **Date**: June 2026  
> *See [Contributions and Acknowledgements](#appendix-a) for the full author list.*

---

## Abstract

We present **Wan-Streamer**, a native-streaming, end-to-end interactive foundation model designed from the ground up for real-time, low-latency, full-duplex audio-visual interaction. Wan-Streamer seamlessly models language, audio, and video as both input and output within **a single Transformer**, where the sequence is represented as interleaved visual, audio, and text input tokens together with visual, audio, and text output tokens, coordinated by block-causal attention for incremental streaming. Unlike cascaded interactive systems that rely on separate VAD, ASR, language, TTS, audio-driven animation, or video-generation modules, Wan-Streamer does not rely on external language, speech, avatar, or video-generation modules: perception, reasoning, generation, response timing, turn management, and cross-modal synchronization are learned jointly within one unified model, reducing pipeline latency and error accumulation. To support natural audio-visual responsiveness, we redesign the entire stack around streamability, including causal encoders, causal decoders, block-causal attention, and low-latency multimodal token scheduling, enabling streaming units as short as 160 ms at 25 fps. Wan-Streamer achieves approximately **200 ms** model-side response latency and approximately **550 ms** total interaction latency when combined with 350 ms bidirectional network latency, supporting sub-second duplex audio-visual communication. These results position Wan-Streamer as a unified, end-to-end, multimodal interactive foundation model for low-latency streaming interaction.

---

## 1. Introduction

Human interaction with the physical world is fundamentally streaming and full-duplex. People do not first finish perceiving, then reason in isolation, and only afterwards produce a response. Instead, they continuously watch, listen, speak, gesture, react, pause, and interrupt, with perception and expression overlapping at audio-visual timescales. Building artificial systems with the same interaction pattern is becoming increasingly important for embodied assistants, real-time digital humans, live broadcasting, interactive entertainment, and world models that can be explored or controlled online.

Recent progress has advanced several pieces of this goal. Multimodal language models can reason over visual and acoustic inputs, while large-scale video generation models can synthesize increasingly realistic motion and appearance from text, audio, camera trajectories, or actions. Causal and streaming generation methods further make incremental synthesis feasible by replacing offline bidirectional generation with cached context and rolling prediction. However, these advances are still usually assembled as asymmetric or cascaded systems. Some systems perceive audio and video but respond only in text or speech; others generate audio-visual behavior but rely on external language, ASR, TTS, animation, or rendering modules. Even when the interface appears multimodal, text is often used as a hidden intermediate representation between separately trained components. Such pipelines introduce waiting time at module boundaries, accumulate recognition and synchronization errors, and make response timing, turn management, identity preservation, and long-horizon consistency difficult to learn as part of one behavior.

**The core difficulty** is that real-time audio-visual interaction is not simply the union of multimodal understanding and multimodal generation. It is intrinsically full-duplex: when the user is speaking, the agent should still produce visible listening behavior, and when the agent is responding, it should still perceive the user's feedback for interruption and adaptation. Different modalities have different token rates, representations, objectives, and latency constraints, yet they must be causally aligned within a single ongoing process. Incoming speech and video should immediately affect outgoing speech and motion; generated audio and visual states should be coupled before decoding, not repaired afterwards; and every emitted unit must become part of the full interaction history. **These requirements make streamability a modeling constraint rather than a serving optimization.**

**Wan-Streamer** is built around one streaming contract: every component must operate causally, every newly observed unit must be usable immediately, and every generated unit must be emitted and committed back into the interaction history. Language, audio, and video, on both the input and output sides, form an interleaved causal sequence processed by **a single Transformer**. There is no external VAD, ASR, language, TTS, audio-driven animation, or video-generation module.

During inference, Wan-Streamer is deployed as a **thinker-performer** streaming pipeline across two GPUs. At each streaming step (160ms), the thinker encodes user observations, updates the KV-cache via the Transformer, and decodes the previous unit's latents into audio/video output. Meanwhile, the performer runs only the flow-matching solver on the full-history KV context to generate the next audio-visual latents. This overlap achieves ~200 ms model-side response latency.

### Contributions
1. Wan-Streamer — a native-streaming, end-to-end interactive foundation model with language, audio, and video as both inputs and outputs within a single Transformer, without external modules.
2. A fully causal multimodal architecture: strictly causal audio and video VAEs, causal encoders/decoders, block-causal multimodal attention, and full-history autoregressive streaming.
3. A low-latency thinker-performer inference system preserving unified model state through KV-cache exchange, achieving ~200 ms model-side latency and ~550 ms total interaction latency.

---

## 2. Method

### 2.1 Overview

Wan-Streamer models interaction as a continuous causal stream. At the *k*-th streaming unit, let `u_k = (u_k^t, u_k^a, u_k^v)` denote the user's language, audio, and video observations, and `y_k = (y_k^t, y_k^a, y_k^v)` the agent response. The model predicts:

```
p_θ(y_{1:K} | u_{1:K}) = ∏ p_θ(y_k^t, y_k^a, y_k^v | u_{≤k}^t, u_{≤k}^a, u_{≤k}^v, y_{<k}^t, y_{<k}^a, y_{<k}^v)
```

where K is the number of streaming units. Generated responses are appended to the history and become context for the next unit.

- **Language response**: discrete tokens, optimized with next-token prediction (cross-entropy loss).
- **Audio and video responses**: continuous latent spaces, generated jointly with conditional flow matching.

**Flow Matching formulation**: For modality m ∈ {a, v}, let z₀^m be the clean target latent, ε^m ~ N(0,I) be Gaussian noise. At flow time τ:

```
z_τ^m = (1-τ) z₀^m + τ ε^m,    ∂z_τ^m/∂τ = ε^m - z₀^m
```

Let c_k denote the clean streaming context (past user observations + committed agent responses). The model estimates velocity fields for both noisy audio and video latents:

```
L_FM^m = E_ε^m ‖ f_θ(z_τ^a, z_τ^v, c_k, τ) - ∂z_τ^m/∂τ ‖²₂
```

The same clean context conditions both velocity predictions, allowing speech, motion, appearance, and scene evolution to be optimized as a coupled response. After denoising, estimated clean latents are appended directly to the history as context for subsequent units.

### 2.2 Data

Wan-Streamer is trained on a broad mixture:

1. **Understanding-oriented**: image, audio, and video understanding data, text dialogue, ASR, TTS, audio dialogue, and language-audio-visual supervision. These teach the model to convert streaming multimodal observations into a shared causal context.
2. **Generation-oriented**: image generation, audio generation, video generation, and joint audio-visual generation tasks (single-modality and cross-modality conditions).
3. **End-to-end duplex interaction data**: text, audio, and video on both the input and output sides. This exposes the model to simultaneous multimodal perception and expression.

### 2.3 Training

**Stage 1 — Independent-task pretraining**: The unified Transformer is initialized from a language model (Qwen2.5/Qwen3). The multimodal interface is trained with the mixture above. Understanding and generation tasks are mixed so that perception, language reasoning, and latent generation are aligned in one sequence model.

**Stage 2 — End-to-end interaction training**: Trained on duplex interaction data where user text/audio/video inputs and agent text/audio/video outputs are interleaved in the same causal stream. Response timing, active listening behavior, interruption handling, and long-context consistency are learned under the same causal format used at inference.

**Stage 3 — Distillation for low-latency streaming**: A stronger teacher with classifier-free guidance (CFG) and more flow-matching solver steps is distilled into an efficient student. The distillation absorbs CFG into the student and reduces solver steps while preserving audio-visual quality. **Rolling distillation** mitigates long-horizon degradation: the student is rolled out over consecutive streaming units and trained on its own generated history, using a self-forcing strategy with distribution matching to align the student trajectory with the teacher under realistic rollout conditions. This substantially reduces train-test mismatch and improves long-form generation quality.

### 2.4 Inference

Although Wan-Streamer is trained as a single end-to-end model, it is deployed as a separated **thinker-performer pipeline** to maximize overlap and hardware utilization:

- **Thinker** (GPU 0): hosts causal audio/video encoders, the token-causal Transformer path for language prediction and state update, KV-cache construction, and causal audio/video decoders.
- **Performer** (GPU 1): hosts only the latent generation path.

After system prefill, the thinker broadcasts the initial KV cache to the performer so both sides share the same full-history state.

**Per streaming step k**:
1. Thinker consumes current user observations → causal encoders → token-causal decoding → new KV-cache slice
2. Thinker receives from performer the clean audio/video latents from the PREVIOUS step
3. Thinker sends the new KV slice to the performer
4. Thinker decodes the returned latents into audio/video output (emitted immediately)
5. Performer appends the received KV slice to its full-history cache → runs flow-matching solver for the NEXT audio-visual latent unit
6. Resulting clean latents stay on performer, sent back to thinker at next step

This pipelines current-frame perception, previous-frame decoding, KV/latent communication, and next-frame denoising across adjacent units. Real-time throughput requires only that performer time + communication fits within one 160 ms streaming unit.

The signal-to-signal latency (~200 ms) is the sum of encoding, thinker state update, performer latent generation, and decoding. CUDA graph capture, compilation, optimized kernels, and KV-cache exchange further improve throughput.

---

## 3. Experiments

### Latency and Runtime Comparison

For real-time interaction, the most relevant metric is delay from the user's latest signal to the first perceptible assistant response. Wan-Streamer's two-GPU thinker-performer path achieves:

| Metric | Value |
|--------|-------|
| Model-side signal-to-signal latency | **~200 ms** |
| Total interaction latency (with 350ms network) | **~550 ms** |
| Video output | **25 FPS** |
| Streaming unit | 160 ms |

#### Table 1: Response-latency comparison (speech & omni-modal systems)

| System | Interaction | User-visible Response | Other Metrics |
|--------|------------|----------------------|---------------|
| Doubao Realtime Voice | speech-to-speech | ~1 s overall | ~700 ms bare-model |
| Seeduplex | speech-to-speech | N/R absolute | -250ms endpoint, -300ms interruption vs previous Doubao |
| GPT-4o / Realtime API | speech-to-speech, audio/vision input | protocol-dependent | 232/320 ms audio; ~500ms API TTFB; ~800ms target voice-to-voice |
| Hume EVI 3 | speech-to-speech | 0.9–1.4 s web-app | under 300 ms model response |
| Gemini Live API | speech-to-speech | 1.2–3.6 s API benchmark | N/R model-side |
| Sesame web app | speech-to-speech | 0.8–1.2 s web-app benchmark | N/R model-side |
| Moshi | speech-to-speech | N/R product path | 160 ms theoretical; 200 ms practical model |
| Qwen3/3.5-Omni | audio-video-text in, speech/text out | N/R interaction loop | first-packet: 234/547 ms |
| MiniCPM-o 4.5 | audio-video in, speech/text out | N/R interaction loop | 0.58 s first-token; RTF 0.20–0.27 |
| **Wan-Streamer (ours)** | **text/audio/video in/out** | **~550 ms total** (incl. 350ms network) | **~200 ms model-side; 25 FPS** |

*N/R = no aligned absolute response latency publicly reported. Numbers mix measurement boundaries; see paper for exact definitions.*

#### Table 2: Runtime comparison (visual agents, streaming avatars, audio-visual generators)

| System | Visual Interaction Scope | Reported Runtime | Main Difference |
|--------|-------------------------|------------------|-----------------|
| **Full-loop or interactive digital-human systems** |
| Body of Her | end-to-end humanoid agent | next frame ≤ 42 ms @ 24 FPS | No deployed signal-to-signal latency |
| MIDAS | multimodal digital-human video synthesis | real-time frame-by-frame | No absolute response latency |
| U-Mind | text, speech, motion, video interaction | real-time video rendering claimed | Text-first pipeline |
| X-Streamer | open-ended video chat (portrait) | 25 FPS on 2× A100 | No absolute latency disclosed |
| LPM 1.0 | online character performance | low-latency real-time causal | External A2A systems |
| MAViD | audio-visual dialogue framework | no absolute latency | Modular framework |
| M.I.O | interactive omni-avatar | bounded-latency design discussed | Multi-module embodied |
| **Avatar rendering or joint audio-visual generation components** |
| VASA-1 | audio-driven talking face | 40 FPS, 170 ms preceding | Renderer only; no dialogue |
| TalkingMachines | FaceTime-style audio-driven video | real-time chunk (TTBC) | External audio LLM |
| StreamAvatar | streaming talking/listening avatar | FFD 0.33–0.39 s; ~1.20 s video | No unified dialogue model |
| AvatarForcing (Ki) | interactive head-avatar reactions | ~500 ms reaction; 6.8× speedup | No dialogue speech generation |
| AvatarForcing (Cui) | one-step streaming talking avatar | 34 ms/frame; 0.51 s A→V delay | Not perceptual dialogue |
| LiveTalk | multimodal interactive avatar | 24.82 FPS; 0.33 s FFD | Qwen3-Omni for speech; video separate |
| Hallo-Live | text-driven joint audio-video avatar | 20.38 FPS, 0.94 s latency | Text-driven; no continuous perception |
| OmniForcing | text-to-audio-video streaming | TTFC ~0.7 s; ~25 FPS | First-chunk generation latency |
| **Wan-Streamer (ours)** | **text/audio/video perceptual dialogue + synchronized speech & video** | **25 FPS; ~550 ms total; ~200 ms model-side** | **Single causal Transformer for all** |

### Naturalness

Beyond speed, Wan-Streamer continuously generates visible behavior during non-speaking intervals:

- **Idle state**: maintains identity, gaze, posture, breathing, and subtle facial motion — no frozen portrait.
- **Listening state**: gaze shifts, nods, micro-expressions, posture changes temporally coupled with user's speech and visual cues.
- **Lip-sync**: speech and video latents predicted from the same causal context → native synchronization (no post-hoc alignment).

### Interruption and Proactive Speaking

Full-duplex behavior is **learned from interleaved interaction data**, not hand-crafted rules:

- User inputs and agent outputs from all modalities share the same causal timeline during training.
- At inference, the model keeps consuming user observations while generating → can stop, shorten, or redirect speech when interrupted.
- **Proactive speaking**: when salient visual events appear, the model can initiate comments or questions without explicit spoken requests.

---

## 4. Related Works

### Full-duplex spoken dialogue
Recent models (Moshi, OmniFlatten, SALM-Duplex, DuplexSLA, Seeduplex) model listening and speaking on a shared streaming timeline. However, they are speech or speech-text only — no visual agent, no streaming video observations.

### Interactive digital humans and audio-visual avatars
VASA-1, TalkingMachines, StreamAvatar, LiveTalk, Hallo-Live, OmniForcing improve latency for audio-visual generation. MIDAS, MAViD, M.I.O, U-Mind, LPM, X-Streamer connect dialogue with visual generation. Most still assemble separate modules — duplex behavior is system-level control, not learned end-to-end with visual perception and expression.

### End-to-end audio-visual interaction
Body of Her, FlowAct-R1 explore unified agents. Wan-Streamer targets a stricter setting: all modalities on both input/output sides, one Transformer, fully causal encoders/decoders, and full-history streaming inference.

---

## 5. Conclusion

Wan-Streamer is a native-streaming, end-to-end foundation model for real-time full-duplex text, audio, and video interaction — all processed by a single Transformer with fully causal VAE and block-causal attention. Together with the thinker-performer serving design, it reaches sub-second interactive latency (550 ms total, 200 ms model-side) at 25 FPS.

**Current v0.1**: validated at preliminary 192p output resolution — proof of concept for the end-to-end streaming design. Scaling to higher resolutions is straightforward and left to future work.

---

## Appendix A: Contributions and Acknowledgements

### Core Contributors
Lianghua Huang, Zhi-Fan Wu, Wei Wang, Yupeng Shi, Mengyang Feng, Junjie He, Chen-Wei Xie, Yu Liu, and Jingren Zhou.

### Contributors (alphabetical)
Ang Wang, Bang Zhang, Baole Ai, Chen Liang, Cheng Yu, Chongyang Zhong, Jinwei Qi, Kai Zhu, Pandeng Li, Peng Zhang, Wenyuan Zhang, Xinhua Cheng, Yitong Huang, Yun Zheng, Yuzheng Wang, and Zoubin Bi.

---

*Source: arXiv 2606.25041v3 — [PDF](https://arxiv.org/pdf/2606.25041v3) | [HTML](https://arxiv.org/html/2606.25041v3) | [Website](https://wan-streamer.com)*
