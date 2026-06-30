# Wan-Streamer 复现工程

> Reproduction of Wan-Streamer v0.1: End-to-end Real-time Interactive Foundation Models
> 
> Paper: [arXiv:2606.25041](https://arxiv.org/abs/2606.25041) | Website: [wan-streamer.com](https://wan-streamer.com)
>
> Team: Wan Team, Alibaba Group

---

## 项目概述

Wan-Streamer 是首个**原生流式、端到端**的全双工音视频交互基础模型。它在单一 Transformer 中同时将语言、音频和视频作为输入和输出进行建模，无需外部 VAD/ASR/TTS/动画模块。

### 关键指标

| 指标 | 目标值 |
|------|--------|
| 模型侧延迟 | ~200ms |
| 总交互延迟 | ~550ms |
| 视频帧率 | 25 FPS |
| 流式单元 | 160ms |

---

## 项目结构

```
├── doc/
│   ├── SPEC.md              # 复现规范与路线图
│   ├── ARCHITECTURE.md      # 架构详细设计
│   └── RESEARCH.md          # 论文分析与组件调研
├── configs/
│   └── model_config.py      # 模型配置 (多规格)
├── src/
│   ├── models/
│   │   ├── transformer.py   # 统一 Transformer + block-causal attention
│   │   ├── attention.py     # Block-causal attention mask
│   │   ├── audio_vae.py     # Causal audio VAE (Mimi)
│   │   ├── video_vae.py     # Causal video VAE (Wan-VAE)
│   │   └── flow_matching.py # Flow matching 训练 + 求解器
│   ├── data/
│   │   ├── tokenizers.py    # 统一多模态 tokenizer
│   │   └── dataset.py       # 流式交互数据集
│   ├── training/
│   │   ├── trainer.py       # 三阶段训练器
│   │   └── losses.py        # 组合损失函数
│   └── inference/
│       ├── thinker.py       # Thinker 推理进程
│       └── performer.py     # Performer 推理进程
├── scripts/                 # 训练/推理脚本
├── tests/                   # 单元测试
└── requirements.txt
```

---

## 快速开始

### 安装

```bash
# 基础依赖
pip install torch>=2.4.0 transformers>=4.45.0

# 音频 codec (Mimi)
pip install transformers  # Mimi 已集成在 transformers 中

# 视频 VAE (Wan2.1)
git clone https://github.com/Wan-Video/Wan2.1
cd Wan2.1 && pip install -e .

# Flash Attention (可选, 用于加速)
pip install flash-attn --no-build-isolation
```

### 运行测试

```bash
pytest tests/ -v
```

---

## 训练流程

### Stage 1: 独立任务预训练

```bash
python scripts/train_stage1.py \
    --config configs/model_config.py \
    --model_size 1.5B \
    --data_path /path/to/multimodal/data \
    --output_dir ./checkpoints/stage1
```

### Stage 2: 端到端交互训练

```bash
python scripts/train_stage2.py \
    --pretrained ./checkpoints/stage1/stage1_epoch9.pt \
    --interaction_data /path/to/duplex/data \
    --output_dir ./checkpoints/stage2
```

### Stage 3: 蒸馏

```bash
python scripts/train_stage3.py \
    --teacher ./checkpoints/stage2/stage2_epoch4.pt \
    --student_config configs/model_config.py \
    --output_dir ./checkpoints/stage3
```

---

## 开源依赖

| 组件 | 来源 | 许可证 |
|------|------|--------|
| Transformer 初始化 | Qwen2.5 | Apache 2.0 |
| Causal Video VAE | Wan2.1 (Wan-VAE) | Apache 2.0 |
| Causal Audio VAE | Mimi (Kyutai) | CC-BY 4.0 |
| Flow Matching | Wan2.1 / Diffusers | Apache 2.0 |
| Full-Duplex 参考 | Moshi (Kyutai) | MIT / CC-BY 4.0 |

---

## 许可证

本项目代码: MIT License

依赖的开源组件各具独立许可证，详见各组件仓库。

---

## 参考引用

```bibtex
@misc{huang2026wanstreamerv01endtoendrealtime,
  title  = {Wan-Streamer v0.1: End-to-end Real-time Interactive Foundation Models},
  author = {Lianghua Huang and Zhi-Fan Wu and Wei Wang and ...},
  year   = {2026},
  eprint = {2606.25041},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
}
```
