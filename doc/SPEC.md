# Wan-Streamer 复现工程规范 (Reproduction Specification)

> **目标**: 复现 Wan-Streamer v0.1 —— 端到端实时全双工音视频交互基础模型
> **论文**: [arXiv:2606.25041v3](https://arxiv.org/html/2606.25041v3)
> **官方**: [wan-streamer.com](https://wan-streamer.com)
> **团队**: Wan Team, Alibaba Group (阿里巴巴)

---

## 一、项目目标与范围

### 1.1 核心目标

构建一个 **原生流式、端到端** 的全双工音视频交互模型，在单一 Transformer 中同时将语言、音频、视频作为输入和输出进行建模。

### 1.2 关键性能指标 (Target KPIs)

| 指标 | 目标值 | 备注 |
|------|--------|------|
| 模型侧延迟 | ~200ms | signal-to-signal: 编码→状态更新→latent生成→解码 |
| 总交互延迟 | ~550ms | 含350ms双向网络延迟 |
| 视频帧率 | 25 FPS | 流式单元 160ms |
| 输出分辨率 | 192p (v0.1) | 概念验证阶段，后续可扩展 |
| 音频帧率 | 12.5 Hz | 对应 Mimi codec 80ms 帧 |

### 1.3 范围划分

**v0.1 (当前阶段):**
- [x] 论文分析与架构设计
- [ ] 核心组件独立实现与验证
- [ ] 小规模端到端训练验证
- [ ] 推理流水线验证

**v0.2 (后续):**
- [ ] 大规模数据构建
- [ ] 完整三阶段训练
- [ ] Thinker-Performer 部署
- [ ] 高分辨率扩展

---

## 二、架构总览

### 2.1 系统组成

```
┌─────────────────────────────────────────────────────────┐
│                   Unified Transformer                     │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐              │
│  │  Causal  │  │  Causal  │  │  Text    │              │
│  │  Audio   │  │  Video   │  │Tokenizer │              │
│  │  Encoder │  │  Encoder │  │          │              │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘              │
│       │              │              │                    │
│  ┌────▼──────────────▼──────────────▼─────┐              │
│  │       Block-Causal Attention           │              │
│  │  (interleaved A/V/T input + output     │              │
│  │   tokens with streaming causal mask)   │              │
│  └────┬──────────────┬──────────────┬─────┘              │
│       │              │              │                    │
│  ┌────▼─────┐  ┌─────▼────┐  ┌─────▼────┐              │
│  │  Causal  │  │  Causal  │  │  Text    │              │
│  │  Audio   │  │  Video   │  │ Decoder  │              │
│  │  Decoder │  │  Decoder │  │ (head)   │              │
│  └──────────┘  └──────────┘  └──────────┘              │
└─────────────────────────────────────────────────────────┘

         ┌──────────────┐    ┌──────────────┐
         │   Thinker     │◄──►│  Performer   │
         │ (GPU 0)       │KV │ (GPU 1)       │
         │  - encoder    │   │  - FM solver │
         │  - lang pred  │   │  - latent gen│
         │  - decoder    │   │              │
         └──────────────┘    └──────────────┘
```

### 2.2 Token 序列结构

每个流式单元 k 的 token 序列：

```
[...history...] [u_k^v] [u_k^a] [u_k^t] [y_k^t] [y_k^a] [y_k^v]
                ├─ user video ─┤├─ user audio ─┤├─ user text ─┤
                                ├─ agent text ──┤├─ agent audio ─┤├─ agent video ─┤
```

- Video tokens: 从 Wan-VAE latent 得到，25 fps → 每160ms单元 = 4帧 × latent grid
- Audio tokens: 从 Causal Audio VAE 得到，~12.5 Hz → 每160ms单元 = ~2 tokens
- Text tokens: 离散 tokenizer (Qwen tokenizer)

### 2.3 Block-Causal Attention Mask

```
          u^v  u^a  u^t  y^t  y^a  y^v
    u^v [  1    1    1    0    0    0  ]  同一单元内 user tokens 互相关注
    u^a [  1    1    1    0    0    0  ]
    u^t [  1    1    1    0    0    0  ]
    y^t [  1    1    1    1    0    0  ]  agent text 可看全部 user + 前面 agent tokens
    y^a [  1    1    1    1    1    1  ]  agent audio 可看所有（联合去噪）
    y^v [  1    1    1    1    1    1  ]  agent video 可看所有（联合去噪）
```

跨单元：严格因果（只能看当前及之前的单元）

---

## 三、训练三阶段

### Stage 1: 独立任务预训练

**目标**: 将 Qwen LLM 扩展为多模态理解+生成模型

**数据**:
- 理解类: 图像/音频/视频理解, 文本对话, ASR, TTS, 音频对话
- 生成类: 图像生成, 音频生成, 视频生成, 联合音视频生成

**损失**:
- 文本: next-token cross-entropy
- 音频/视频: conditional flow matching (velocity prediction, MSE)

**初始权重**: Qwen2.5 或 Qwen3

### Stage 2: 端到端交互训练

**目标**: 在全双工交互数据上学习响应时机、倾听行为、打断处理

**数据**: 双工交互数据 (user text/audio/video + agent text/audio/video 交错序列)

**关键**: 生成的 clean latents 立即作为历史上下文用于后续单元

### Stage 3: 蒸馏

**目标**: 低延迟推理

**方法**: 带 CFG + 多步 solver 的 teacher 蒸馏到小步数 student

---

## 四、开源组件依赖

| 组件 | 开源方案 | 许可证 | 状态 |
|------|----------|--------|------|
| Transformer 初始化 | Qwen2.5 (7B) / Qwen3 (8B) | Apache 2.0 | 直接可用 |
| Causal Video VAE | Wan-VAE (Wan2.1) | Apache 2.0 | 直接可用 |
| Causal Audio VAE | Mimi (Kyutai/Moshi) | CC-BY 4.0 | 直接可用 |
| Flow Matching | Wan2.1 FM solver + Diffusers | Apache 2.0 | 直接可用 |
| Full-Duplex 参考 | Moshi (Kyutai) | MIT/Apache 2.0 | 架构参考 |
| Block-Causal Attention | **无开源实现** | — | 需自研 ⚠️ |
| Thinker-Performer 部署 | **无开源实现** | — | 需自研 ⚠️ |
| 联合音视频训练管线 | **无开源实现** | — | 需自研 ⚠️ |

---

## 五、里程碑

### M1: 基础架构搭建 (Week 1-2)
- [ ] Block-causal attention 实现与单测
- [ ] 多模态 tokenizer 集成 (Mimi + Wan-VAE + Qwen tokenizer)
- [ ] 统一 Transformer 骨架（基于 Qwen2.5 扩展）
- [ ] Flow matching 训练循环

### M2: 各模态独立验证 (Week 3-4)
- [ ] 文本理解/生成 (保持 Qwen 原始能力)
- [ ] 音频理解/生成 (ASR + TTS 方向)
- [ ] 视频理解/生成 (图/视频 caption + 生成)

### M3: 端到端集成 (Week 5-6)
- [ ] 双工交互训练
- [ ] Thinker-Performer 推理管线
- [ ] 延迟测量与优化

### M4: 蒸馏与部署 (Week 7-8)
- [ ] Teacher-Student 蒸馏
- [ ] CUDA Graph 优化
- [ ] 端到端演示

---

## 六、参考资源

- [项目网站](https://wan-streamer.com/)
- [论文 HTML](https://arxiv.org/html/2606.25041v3)
- [论文 PDF](https://arxiv.org/pdf/2606.25041)
- [Wan2.1 GitHub](https://github.com/Wan-Video/Wan2.1)
- [Moshi GitHub](https://github.com/kyutai-labs/moshi)
- [Mimi (HF)](https://huggingface.co/kyutai/mimi)
- [Qwen2.5 (HF)](https://huggingface.co/Qwen/Qwen2.5-7B)
