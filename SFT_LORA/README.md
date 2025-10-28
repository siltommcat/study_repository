# SFT_LORA - 监督式微调与LoRA技术

本项目实现了基于LoRA（Low-Rank Adaptation）技术的监督式微调（SFT），专门针对16G显存的4060Ti显卡优化。

## 项目结构

```
SFT_LORA/
├── finetune_sft.py          # 主训练脚本
├── requirements.txt          # 依赖包
├── README.md                # 项目说明
├── configs/                 # 配置文件目录
│   └── training_config.json # 训练配置
├── scripts/                 # 辅助脚本
│   ├── start_training.py    # 训练启动脚本
│   └── test_model.py        # 模型测试脚本
├── input_data/              # 输入数据目录
└── output/                  # 输出目录
```

## 功能特性

- **LoRA高效微调**: 使用LoRA技术大幅减少训练参数
- **显存优化**: 针对16G显存优化，支持4位量化
- **多模型支持**: 支持Qwen、ChatGLM、Llama等主流模型
- **配置化管理**: 通过JSON配置文件管理训练参数
- **测试验证**: 提供完整的模型测试功能

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备数据

将训练数据放入 `input_data/` 目录，格式为JSON：

```json
[
  {
    "instruction": "用户指令",
    "input": "输入内容（可选）",
    "output": "期望输出"
  }
]
```

### 3. 配置训练参数

编辑 `configs/training_config.json`：

```json
{
  "model_name": "Qwen/Qwen1.5-1.8B-Chat",
  "dataset_path": "../input_data/simple_chat_dataset.json",
  "batch_size": 2,
  "epochs": 3,
  "learning_rate": 2e-4
}
```

### 4. 开始训练

```bash
# 使用启动脚本
python scripts/start_training.py

# 或直接运行主脚本
python finetune_sft.py
```

### 5. 测试模型

```bash
python scripts/test_model.py
```

## 配置说明

### 模型配置

- `model_name`: 预训练模型名称
- `use_4bit_quantization`: 是否使用4位量化（节省显存）

### LoRA配置

- `lora_r`: LoRA秩（rank）
- `lora_alpha`: LoRA缩放参数
- `lora_dropout`: LoRA dropout率

### 训练配置

- `batch_size`: 批次大小
- `epochs`: 训练轮数
- `learning_rate`: 学习率
- `output_dir`: 输出目录

## 支持的模型

- Qwen系列: `Qwen/Qwen1.5-1.8B-Chat`
- ChatGLM系列: `THUDM/chatglm3-6b-int4`
- Llama系列: `meta-llama/Llama-3-8B-Instruct`（需要更多显存）

## 显存优化建议

1. **使用量化模型**: 选择 `*-int4` 或 `*-int8` 量化版本
2. **减小批次大小**: 将 `batch_size` 设置为1或2
3. **使用梯度累积**: 在代码中启用梯度累积
4. **启用4位量化**: 设置 `use_4bit_quantization=true`

## 故障排除

### 常见问题

1. **显存不足**: 减小批次大小或使用量化模型
2. **模型下载失败**: 检查网络连接或使用镜像源
3. **数据格式错误**: 确保JSON文件格式正确

### 日志查看

训练日志保存在 `output/` 目录中，包含详细的训练进度和错误信息。

## 相关项目

- [GRPO](./../GRPO): 基于强化学习的策略优化
- [AIGC_Learning_Project](./../AIGC_Learning_Project): AIGC学习项目
- [NPC_AI](./../NPC_AI): NPC对话AI系统

## 许可证

本项目基于MIT许可证开源。