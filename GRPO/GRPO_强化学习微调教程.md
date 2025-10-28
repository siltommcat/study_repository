# GRPO强化学习微调教程

## 📖 教程概述

本教程将详细介绍如何使用**GRPO（Group Relative Policy Optimization）**进行大语言模型的强化学习微调。GRPO是一种先进的强化学习算法，专门用于语言模型的微调，相比传统的PPO方法具有更好的稳定性和效率。

## 🎯 项目目标

通过本教程，您将学会：
1. **理解GRPO强化学习的基本原理**
2. **准备和格式化训练数据集**
3. **配置和运行GRPO训练流程**
4. **评估和测试微调后的模型**
5. **将训练好的模型集成到应用中**

## 🔧 技术栈

- **编程语言**: Python 3.8+
- **深度学习框架**: PyTorch
- **大语言模型**: Qwen/Qwen1.5-1.8B-Chat
- **强化学习库**: TRL (Transformer Reinforcement Learning)
- **参数高效微调**: LoRA (Low-Rank Adaptation)
- **硬件要求**: NVIDIA GPU (推荐16G+显存)

## 📁 项目结构

```
d:\jiarvis_pro\
├── finetune_grpo.py          # GRPO训练主脚本
├── simple_chat_dataset.json  # 训练数据集
├── grpo_output/              # 训练输出目录
├── test_trained_grpo.py      # 模型测试脚本
└── GRPO_强化学习微调教程.md    # 本教程文档
```

## 🚀 快速开始

### 1. 环境准备

确保已安装必要的依赖：
```bash
pip install -r requirements_finetune.txt
```

### 2. 运行训练

```bash
python finetune_grpo.py
```

### 3. 测试模型

```bash
python test_trained_grpo.py
```

## 📊 GRPO算法详解

### 什么是GRPO？

GRPO（Group Relative Policy Optimization）是一种基于策略优化的强化学习算法，专门为大语言模型设计。它的核心思想是：

1. **分组策略**: 将生成的回复分组，在组内进行比较
2. **相对奖励**: 使用相对比较而非绝对分数
3. **稳定性**: 减少奖励函数的方差，提高训练稳定性

### GRPO vs PPO

| 特性 | GRPO | PPO |
|------|------|-----|
| 稳定性 | 更高 | 中等 |
| 训练速度 | 较快 | 较慢 |
| 内存使用 | 中等 | 较高 |
| 实现复杂度 | 中等 | 复杂 |

## 🔍 代码解析

### 核心组件

#### 1. 配置类 (Config)
```python
class Config:
    MODEL_NAME = "Qwen/Qwen1.5-1.8B-Chat"
    BATCH_SIZE = 2
    EPOCHS = 3
    LEARNING_RATE = 1e-5
    # ... 更多配置
```

#### 2. 奖励模型 (SimpleRewardModel)
```python
class SimpleRewardModel:
    def get_reward(self, prompt, completion):
        # 基于关键词、长度、相关性计算奖励
        reward = 0.0
        # ... 奖励计算逻辑
        return reward
```

#### 3. 数据格式化函数
```python
def formatting_func(example, tokenizer):
    # 将数据转换为GRPO训练器需要的格式
    prompt = f"<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n"
    return {"prompt": prompt, "chosen": example['output']}
```

#### 4. GRPO训练器
```python
trainer = GRPOTrainer(
    model=model,
    args=grpo_config,
    train_dataset=formatted_dataset,
    processing_class=tokenizer,
    reward_funcs=get_reward_for_completion
)
```

## 🎨 训练流程

### 步骤1: 数据准备
- 加载JSON格式的训练数据
- 转换为Hugging Face数据集格式
- 应用格式化函数

### 步骤2: 模型准备
- 加载预训练模型和分词器
- 配置LoRA参数高效微调
- 设置模型训练参数

### 步骤3: GRPO训练
- 配置GRPO训练参数
- 开始强化学习微调
- 监控训练进度和损失

### 步骤4: 模型保存
- 保存微调后的模型
- 保存分词器和配置文件

### 步骤5: 模型测试
- 加载训练好的模型
- 生成测试回复
- 计算奖励分数
- 评估模型性能

## 📈 性能优化建议

### 硬件优化
1. **GPU选择**: 推荐RTX 4060 Ti 16G或更高配置
2. **内存管理**: 使用混合精度训练减少显存占用
3. **批量大小**: 根据显存大小调整batch_size

### 算法优化
1. **奖励函数**: 设计更精确的奖励计算逻辑
2. **超参数调优**: 调整学习率、beta值等参数
3. **数据质量**: 确保训练数据的质量和多样性

## 🐛 常见问题解决

### 问题1: 显存不足
**解决方案**:
- 减小batch_size
- 使用gradient_accumulation_steps
- 启用fp16混合精度训练

### 问题2: 训练不稳定
**解决方案**:
- 调整beta值（KL散度惩罚）
- 优化奖励函数设计
- 增加训练数据多样性

### 问题3: 模型过拟合
**解决方案**:
- 使用早停策略
- 增加正则化
- 使用更多样的训练数据

## 🔮 进阶应用

### 自定义奖励函数
您可以修改`SimpleRewardModel`类来实现更复杂的奖励逻辑：

```python
def get_reward(self, prompt, completion):
    # 基于语义相似度、事实准确性、风格一致性等
    reward = calculate_semantic_similarity(prompt, completion)
    reward += calculate_factual_accuracy(completion)
    reward += calculate_style_consistency(completion)
    return reward
```

### 多任务学习
可以扩展支持多个任务的GRPO微调：

```python
# 支持问答、翻译、创作等多种任务
tasks = ["qa", "translation", "creative_writing"]
for task in tasks:
    # 为每个任务配置不同的奖励函数
    task_specific_reward = get_task_reward(task, prompt, completion)
```

## 📚 学习资源

### 官方文档
- [TRL库文档](https://huggingface.co/docs/trl)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [LoRA论文](https://arxiv.org/abs/2106.09685)

### 相关论文
- GRPO算法论文
- 强化学习微调综述
- 大语言模型优化技术

## 🤝 贡献指南

欢迎贡献代码、报告问题或提出改进建议！

## 📄 许可证

本项目采用MIT许可证。

---

*本教程将持续更新，欢迎关注最新版本！*