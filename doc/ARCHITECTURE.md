# Wan-Streamer 架构详细设计

> 本文档详细描述复现 Wan-Streamer 所需的每个组件设计

---

## 1. Causal Audio VAE (基于 Mimi 适配)

### 设计选择
直接使用 **Mimi** (Kyutai) 作为 Causal Audio VAE，而非从零训练。

**理由**:
- 已实现严格因果编解码，专为实时全双工对话设计
- 12.5 Hz 帧率 (80ms)，压缩比极高
- 语义+声学 token 分离（第一层 codebook 蒸馏自 WavLM）
- CC-BY 4.0 许可证，商用友好

### 集成方式

```python
# src/models/audio_vae.py
from transformers import MimiModel

class StreamingAudioVAE:
    """Causal streaming audio VAE wrapper around Mimi."""
    
    def __init__(self):
        self.model = MimiModel.from_pretrained("kyutai/mimi")
        self.sample_rate = 24000
        self.frame_rate = 12.5  # Hz
        self.frame_duration = 0.08  # 80ms per frame
        
    def encode_streaming(self, audio_chunk: torch.Tensor) -> torch.Tensor:
        """
        Encode a streaming audio chunk.
        Input:  (batch, samples)  — e.g., 24kHz * 0.16s = 3840 samples
        Output: (batch, n_frames, n_codebooks, codebook_dim)
        """
        ...
    
    def decode_streaming(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode audio latents to waveform."""
        ...
```

### 参数
- 采样率: 24 kHz
- 帧率: 12.5 Hz
- 每帧 token 数: 取决于 codebook 层数 (默认 8 层 RVQ)
- 每流式单元 (160ms): 2 帧

---

## 2. Causal Video VAE (Wan-VAE)

直接使用 Wan2.1 中的 **3D Causal VAE**。

### 关键特性
- 3D 因果卷积: `CausalConv3d(padding=(pad_t, 0, 0))`
- 特征缓存: 维护最后 `CACHE_T=2` 帧的特征，支持流式编解码
- 压缩比: 时间 4×, 空间 8×8
- Latent dim: 16

### 集成方式

```python
# src/models/video_vae.py
from wan.modules.vae import WanVAE

class StreamingVideoVAE:
    """Causal streaming video VAE (from Wan2.1)."""
    
    def __init__(self, vae_path: str):
        self.vae = WanVAE.from_pretrained(vae_path)
        self.temporal_stride = 4  # 4:1 temporal compression
        self.spatial_stride = 8   # 8:1 spatial
        
    def encode_streaming(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Input:  (B, C, T, H, W)  — e.g., (1, 3, 4, 192, 192) for 160ms @ 25fps
        Output: (B, z_dim, T//4, H//8, W//8)
        """
        ...

    def decode_streaming(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode video latents to frames."""
        ...
```

### 参数 (192p 输出)
- 输入帧: 4 帧 × (3, 192, 192) @ 25fps = 160ms
- Token 数: 4/4 × 192/8 × 192/8 = 1 × 24 × 24 = 576 tokens/frame
- 每流式单元: 576 tokens

---

## 3. Unified Transformer

### 3.1 初始化

基于 **Qwen2.5-7B** 架构扩展：

```python
# configs/model_config.py
@dataclass
class WanStreamerConfig:
    # From Qwen2.5-7B
    hidden_size: int = 3584        # Qwen2.5-7B dim
    num_hidden_layers: int = 28
    num_attention_heads: int = 28
    num_key_value_heads: int = 4   # GQA
    intermediate_size: int = 18944
    vocab_size: int = 152064       # Qwen tokenizer
    
    # Multimodal extensions
    audio_latent_dim: int = 512    # Mimi codebook dim
    video_latent_dim: int = 16     # Wan-VAE z_dim
    max_audio_tokens: int = 256    # per chunk
    max_video_tokens: int = 2304   # per chunk (576 * 4 frames)
    
    # Streaming
    streaming_unit_ms: int = 160
    video_fps: int = 25
    audio_frame_rate: float = 12.5
    
    # Flow matching
    flow_solver_steps: int = 4     # After distillation
```

### 3.2 Embedding 层扩展

```
原始 Qwen: token_embedding[vocab_size, hidden_size]
扩展后:
  ┌─ text_embedding[vocab_size, hidden_size]         ← Qwen 原始
  ├─ audio_input_proj[audio_latent_dim, hidden_size]  ← 新增
  ├─ video_input_proj[video_latent_dim, hidden_size]  ← 新增
  ├─ audio_output_head[hidden_size, audio_latent_dim] ← 新增
  └─ video_output_head[hidden_size, video_latent_dim] ← 新增
```

### 3.3 Modal Embedding

为区分不同模态来源，添加可学习的模态嵌入：

```python
modal_types = ["text_input", "audio_input", "video_input",
               "text_output", "audio_output", "video_output"]
modal_embedding = nn.Embedding(len(modal_types), hidden_size)
```

### 3.4 位置编码

- 文本: Qwen 原始 RoPE
- 音频: 1D RoPE (时间维度)
- 视频: 3D RoPE (T, H, W)，来自 Wan2.1

---

## 4. Block-Causal Attention

### 核心实现

```python
def create_block_causal_mask(
    seq_info: List[Tuple[int, str]],  # [(len, modal_type), ...]
    device: torch.device
) -> torch.Tensor:
    """
    构建 block-causal attention mask。
    
    规则:
    1. 同一 block 内的 user tokens (u^v, u^a, u^t) 可以互相关注
    2. 同一 block 内的 agent tokens (y^t, y^a, y^v) 可以互相关注
    3. y^t (agent text) 可以看到所有 user tokens + 之前的 agent tokens
    4. y^a, y^v 可以看到所有（联合去噪）
    5. 跨 block 严格因果（只能看当前及之前的 block）
    """
    total_len = sum(l for l, _ in seq_info)
    mask = torch.zeros(total_len, total_len, dtype=torch.bool, device=device)
    
    # Build per-block boundaries
    block_boundaries = []
    offset = 0
    for length, mtype in seq_info:
        block_boundaries.append((offset, offset + length, mtype))
        offset += length
    
    for i, (start_i, end_i, mtype_i) in enumerate(block_boundaries):
        for j, (start_j, end_j, mtype_j) in enumerate(block_boundaries):
            if j > i:  # Future blocks
                continue
            if j == i:  # Same block
                # ... block-internal rules (see above)
                mask[start_i:end_i, start_j:end_j] = True
            else:  # Past blocks
                mask[start_i:end_i, start_j:end_j] = True
    
    return mask
```

### 与 FlashAttention 集成

```python
# Use FlashAttention's custom mask support
from flash_attn import flash_attn_varlen_func

# Or fall back to PyTorch SDPA with custom mask
torch.nn.functional.scaled_dot_product_attention(
    query, key, value, attn_mask=custom_mask
)
```

---

## 5. Flow Matching

### 公式

**噪声调度** (Linear interpolation):
```
z_τ = (1-τ) · z_0 + τ · ε,   ε ~ N(0, I),   τ ∈ [0, 1]
```

**速度场**:
```
v(z_τ, c, τ) = d(z_τ)/dτ = ε - z_0
```

**训练损失** (对音频和视频分别):
```
L_FM^m = E_ε || f_θ(z_τ^a, z_τ^v, c_k, τ) - v^m ||²₂
```

### 实现

```python
# src/models/flow_matching.py
class FlowMatchingTrainer:
    def compute_loss(self, z0_audio, z0_video, context, model):
        tau = torch.rand(batch_size, device=device)
        eps_a = torch.randn_like(z0_audio)
        eps_v = torch.randn_like(z0_video)
        
        # Noise the latents
        zt_a = (1 - tau) * z0_audio + tau * eps_a
        zt_v = (1 - tau) * z0_video + tau * eps_v
        
        # Target velocities
        v_target_a = eps_a - z0_audio
        v_target_v = eps_v - z0_video
        
        # Model prediction
        v_pred_a, v_pred_v = model(zt_a, zt_v, context, tau)
        
        loss_a = F.mse_loss(v_pred_a, v_target_a)
        loss_v = F.mse_loss(v_pred_v, v_target_v)
        
        return loss_a + loss_v
```

### Solver (推理)

```python
# 使用 Wan2.1 的 FlowDPMSolverMultistepScheduler
# 蒸馏后仅需 ~4 步 solver
```

---

## 6. Thinker-Performer 推理

### 时序图

```
Time ─────────────────────────────────────────────────►

Thinker (GPU 0):  [encode u_k] [Transformer pass] [decode y_{k-1}] [encode u_{k+1}] ...
                       │              │                  │
                       │         send KV slice            │
                       ▼              ▼                  ▼
Performer (GPU 1):  [FM solver for y_k]           [FM solver for y_{k+1}] ...
                       │                             │
                       └── send latents ─────────────┘
```

### Thinker 流程

```python
def thinker_step(k, user_audio, user_video, prev_latents):
    # 1. Encode current user observations
    u_a = audio_encoder(user_audio)     # causal
    u_v = video_encoder(user_video)     # causal
    
    # 2. Build input sequence: [history... u_a u_v u_t]
    input_seq = concat(history, u_a, u_v, u_t)
    
    # 3. Run transformer (language prediction + state update)
    with flash_attn(block_causal_mask):
        hidden, new_kv = transformer(input_seq, past_kv)
    
    # 4. Decode previous unit's latents
    if prev_latents is not None:
        audio_out = audio_decoder(prev_latents.a)
        video_out = video_decoder(prev_latents.v)
    
    # 5. Send KV slice to performer
    send_to_performer(new_kv)
    
    # 6. Update history with user obs + generated response
    update_history(u_a, u_v, u_t, y_hat_t, clean_latents_a, clean_latents_v)
    
    return audio_out, video_out, text_out
```

### Performer 流程

```python
def performer_step(kv_context):
    # 1. Receive KV from thinker
    full_kv = receive_from_thinker()
    
    # 2. Initialize noise
    zt_a = torch.randn(audio_latent_shape)
    zt_v = torch.randn(video_latent_shape)
    
    # 3. Run flow matching solver (few steps)
    for step in solver.schedule:
        v_a, v_v = transformer.flow_head(zt_a, zt_v, full_kv, step.tau)
        zt_a = solver.step(zt_a, v_a, step)
        zt_v = solver.step(zt_v, v_v, step)
    
    # 4. Return clean latents to thinker
    send_to_thinker(zt_a, zt_v)
```

---

## 7. 数据格式

### 训练样本结构

```python
@dataclass
class InteractionSample:
    # User inputs (streaming chunks)
    user_audio: List[torch.Tensor]   # List of (samples,) per chunk
    user_video: List[torch.Tensor]   # List of (3, H, W, T) per chunk
    user_text: List[List[int]]       # List of token sequences
    
    # Agent outputs (streaming chunks)
    agent_text: List[List[int]]
    agent_audio: List[torch.Tensor]  # List of audio latents
    agent_video: List[torch.Tensor]  # List of video latents
    
    # Metadata
    chunk_duration_ms: int = 160
    sample_rate: int = 24000
    video_fps: int = 25
```

### 数据来源规划

| 类型 | 数据集 | 用途 |
|------|--------|------|
| 文本对话 | ShareGPT, OpenOrca, etc. | Stage 1 语言能力 |
| 图像理解 | LLaVA, COCO captions | Stage 1 视觉理解 |
| 视频理解 | VideoChat, ActivityNet | Stage 1 时序理解 |
| 音频理解 | LibriSpeech, Common Voice | Stage 1 ASR |
| TTS | LibriTTS, VCTK | Stage 1 音频生成 |
| 视频生成 | 内部数据 / WebVid | Stage 1 视频生成 |
| 双工交互 | 需自行构建 ⚠️ | Stage 2 |

---

## 8. 工程约束

| 约束 | 值 | 说明 |
|------|-----|------|
| 最小 GPU | 2× A100-80G | Thinker + Performer |
| 训练 GPU | 8× A100/H100 | 多卡 FSDP |
| 框架 | PyTorch 2.x | FlashAttention 2/3 |
| 精度 | bfloat16 | 训练和推理 |
| 通信 | NCCL | KV-cache 传输 |
