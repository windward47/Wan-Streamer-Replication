# Wan-Streamer 复现研究报告

> 本文档记录论文分析、开源组件调研和技术决策依据

---

## 一、论文核心解读

### 1.1 论文基本信息

- **标题**: Wan-Streamer v0.1: End-to-end Real-time Interactive Foundation Models
- **arXiv**: 2606.25041v3 (cs.CV)
- **提交**: 2026-06-23 (v1) → 2026-06-29 (v3)
- **团队**: Lianghua Huang, Zhi-Fan Wu, Wei Wang 等 (Wan Team, Alibaba Group)
- **许可**: CC BY 4.0

### 1.2 三阶段训练

1. **Stage 1 — 独立任务预训练**:
   - 从 Qwen2.5/3 初始化 Transformer
   - 混合理解 (图像/音频/视频理解、ASR、TTS、对话) + 生成 (图像/音频/视频/联合) 数据
   - 文本: CE loss; 音视频: Flow Matching MSE

2. **Stage 2 — 端到端交互训练**:
   - 双工交互数据: user + agent text/audio/video 交错在同一因果流
   - 学习: 响应时机、倾听行为 (点头/注视/微表情)、打断处理、长程一致性
   - 生成的 clean latent 立即加入历史上下文

3. **Stage 3 — 低延迟蒸馏**:
   - Teacher: CFG + 多步 Flow Matching solver
   - Student: 无 CFG + 少数 solver 步
   - CUDA Graph 捕获 + 编译优化

### 1.3 关键创新

1. **统一端到端**: 单一 Transformer 处理所有模态的输入和输出，无外部 VAD/ASR/TTS/动画模块
2. **全因果栈**: 因果 VAE (音+视)、因果编码器/解码器、block-causal attention
3. **Thinker-Performer**: KV-cache 交换保持统一模型状态，流水线化感知/生成/解码
4. **全双工学习**: 从交错交互数据中学习打断、主动发言、非语言反馈

---

## 二、开源组件调研

### 2.1 Causal Audio VAE

| 方案 | 优点 | 缺点 | 决定 |
|------|------|------|------|
| **Mimi** (Kyutai) | 专为全双工设计; 12.5Hz; 80ms帧; CC-BY 4.0 | 24kHz采样率，需适配 | ✅ **采用** |
| EnCodec (Meta) | 成熟; 多采样率 | 非因果优先设计; CC-BY-NC | ❌ |
| DAC (Descript) | 高保真 | 非流式设计 | ❌ |
| SpeechTokenizer | 语义+声学分离 | 非流式 | ❌ |

**决策**: 采用 Mimi。它是目前唯一专为实时全双工对话设计的流式音频 codec，架构与 Wan-Streamer 需求高度吻合。其第一层 codebook 蒸馏自 WavLM 语义特征，与 Wan-Streamer 的语义+声学联合建模思路一致。

### 2.2 Causal Video VAE

| 方案 | 优点 | 缺点 | 决定 |
|------|------|------|------|
| **Wan-VAE** (Wan2.1) | 同团队开发; 3D因果; Apache 2.0 | 需自行集成 | ✅ **采用** |
| CogVideoX VAE | 3D因果; Apache 2.0 (2B) | 不同架构; 可能需要额外适配 | 备选 |

**决策**: 直接采用 Wan-VAE。与 Wan-Streamer 同源，架构一致。

### 2.3 Transformer 初始化

| 方案 | 参数 | 层数 | 优点 | 决定 |
|------|------|------|------|------|
| **Qwen2.5-7B** | 7B | 28 | 稳定; Apache 2.0; Wan Team 开发 | ✅ **默认** |
| Qwen3-8B | 8B | 32 | 更新; 思考模式; 256K 上下文 | 备选 |
| Qwen2.5-1.5B | 1.5B | 28 | 小规模验证 | 开发阶段 |

**决策**: 生产使用 Qwen2.5-7B，开发验证使用 Qwen2.5-1.5B。

### 2.4 Flow Matching

| 方案 | 优点 | 缺点 | 决定 |
|------|------|------|------|
| **Wan2.1 FM Solver** | 同源; DPM-Solver; UniPC | 视频特化 | ✅ **采用** |
| Diffusers FlowMatch | 通用; Apache 2.0 | 需适配多模态 | 参考 |
| Meta flow_matching | 教育性实现 | CC BY-NC | ❌ |

### 2.5 全双工参考

| 方案 | 相关度 | 可用性 | 决定 |
|------|--------|--------|------|
| **Moshi** (Kyutai) | 最相关 (音频全双工) | MIT + CC-BY 4.0 | ✅ **参考架构** |
| OmniFlatten | 相关 | 未开源 | ❌ |
| SALM-Duplex | 相关 | 未完全开源 | ❌ |

---

## 三、需自研的组件

### 3.1 Block-Causal Attention (⚠️ 关键)

**现状**: 无开源实现。Moshi 的 multi-stream attention 是最接近的参考。

**难点**:
- 需要支持多模态 token 交错序列
- Block 内各模态有不同的 attention 规则
- 需与 FlashAttention 兼容以获得高性能
- 跨单元因果 + 单元内 block-diagonal

**实现计划**:
1. 先用纯 PyTorch 实现 + 验证正确性
2. 用 Triton 编写专用 kernel 或适配 FlashAttention varlen
3. 用 xformers BlockDiagonalMask 加速

### 3.2 Thinker-Performer 部署 (⚠️ 关键)

**现状**: 无开源实现。是论文的独特创新。

**难点**:
- 跨 GPU KV-cache 传输 (NCCL P2P)
- 流式单元间重叠调度 (perception || denoising || decoding || communication)
- 严格满足 160ms 单元延迟约束
- CUDA Graph 捕获以消除 kernel launch overhead

**实现计划**:
1. 先实现非重叠版本 (thinker 执行完 → performer 执行)
2. 用 CUDA streams + NCCL 实现重叠
3. 用 CUDA graphs 捕获重复计算

### 3.3 联合音视频训练管线 (⚠️ 关键)

**现状**: 无开源实现。现有方案都是单模态生成。

**难点**:
- 音频 (12.5Hz, 1D) 和视频 (25fps, 3D) 的 token 速率对齐
- 联合 Flow Matching 的噪声调度
- 多模态数据加载的 streaming 格式

---

## 四、竞品对比

### 4.1 全双工语音系统

| 系统 | 全双工 | 视频输入 | 视频输出 | 端到端 | 延迟 |
|------|--------|----------|----------|--------|------|
| Moshi | ✅ | ❌ | ❌ | ✅ | 160-200ms |
| GPT-4o Realtime | ~ | ✅ | ❌ | ❌ | ~800ms |
| Doubao Voice | ✅ | ✅ | ❌ | ❌ | ~1s |
| Gemini Live | ❌ | ~ | ❌ | ❌ | 1.2-3.6s |

### 4.2 视觉数字人系统

| 系统 | 感知视频 | 输出视频 | 端到端 | 延迟 |
|------|----------|----------|--------|------|
| VASA-1 | ❌ | ✅ | ❌ | 170ms |
| StreamAvatar | ~ | ✅ | ❌ | ~1.2s |
| LiveTalk | ✅ | ✅ | ❌ | 0.33s FFD |
| X-Streamer | ✅ | ✅ | ✅ | 未公开 |
| **Wan-Streamer** | ✅ | ✅ | ✅ | **~550ms 总** |

### 4.3 Wan-Streamer 独特优势

| 能力 | Wan-Streamer | 其他系统 |
|------|:---:|:---:|
| 视频感知 | ✅ | 部分 |
| 同步视频输出 | ✅ | 部分 (渲染) |
| 全双工 | ✅ | 仅 Moshi |
| 端到端 (单模型) | ✅ | 无 |
| 亚秒响应 | ✅ (550ms) | 仅语音系统 |
| 打断/主动发言 | ✅ | 无 |
| 非语言反馈 (点头/注视) | ✅ | 无 |

---

## 五、关键未公开细节

以下信息来自论文的不足之处，需要在复现中自行探索：

1. **模型具体参数**: 论文未明确 Transformer 的 hidden_size、层数等 —— 推测基于 Qwen2.5-7B 或类似规模
2. **数据规模和组成**: 仅定性描述，"broad mixture" —— 需自行构建
3. **训练超参数**: 学习率、batch size、训练步数等未公开
4. **Block-causal attention 的具体 mask 规则**: 仅概念描述
5. **音频 VAE 架构**: 未描述 —— 推测类似 Mimi 或自研
6. **蒸馏细节**: Teacher/Student 的具体配置
7. **量化/编译优化**: CUDA Graph 的具体实现

---

## 六、风险与缓解

| 风险 | 严重度 | 缓解措施 |
|------|--------|----------|
| Block-causal attention 性能不足 | 高 | 用 Triton 编写专用 kernel |
| 双工交互数据获取困难 | 高 | 先用合成数据 (TTS+视频生成) 验证 |
| 训练不稳定 (联合 FM + CE) | 中 | 分开预训练各模态，逐步联合 |
| 160ms 延迟约束难以满足 | 中 | 先用更大 chunk (320ms) 验证正确性 |
| 开源模型不出官方权重 | 低 | 自行训练（已有完整方案） |
