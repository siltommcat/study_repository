#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
统一GRPO训练脚本
支持多种训练模式和配置参数
"""

import os
import json
import torch
import argparse
import time
import psutil
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from datasets import Dataset
from trl import GRPOTrainer, GRPOConfig
from peft import LoraConfig, get_peft_model

# 训练模式配置
TRAINING_MODES = {
    "quick": {
        "name": "快速训练",
        "dataset": "simple_chat_dataset.json",
        "epochs": 2,
        "batch_size": 4,
        "learning_rate": 1e-5,
        "output_dir": "./grpo_output_quick"
    },
    "standard": {
        "name": "标准训练",
        "dataset": "simple_chat_dataset.json",
        "epochs": 3,
        "batch_size": 8,
        "learning_rate": 1e-5,
        "output_dir": "./grpo_output"
    },
    "medium": {
        "name": "中等规模训练",
        "dataset": "expanded_dataset_1000.json",
        "epochs": 3,
        "batch_size": 8,
        "learning_rate": 1e-5,
        "output_dir": "./grpo_output_medium"
    },
    "extended": {
        "name": "扩展训练",
        "dataset": "expanded_dataset_1000.json",
        "epochs": 10,
        "batch_size": 8,
        "learning_rate": 3e-5,
        "output_dir": "./grpo_output_extended"
    },
    "large": {
        "name": "大规模训练",
        "dataset": "large_dataset_10000.json",
        "epochs": 15,
        "batch_size": 8,
        "learning_rate": 2e-5,
        "output_dir": "./grpo_output_large"
    },
    "safe": {
        "name": "安全训练",
        "dataset": "large_dataset_10000.json",
        "epochs": 1,
        "batch_size": 2,
        "learning_rate": 1e-5,
        "output_dir": "./grpo_output_safe"
    }
}

class SimpleRewardModel:
    """简单的奖励模型，用于GRPO训练"""
    
    def __init__(self):
        # 简单的关键词奖励机制
        self.positive_keywords = ["正确", "准确", "详细", "清晰", "有帮助", "谢谢", "很好"]
        self.negative_keywords = ["错误", "不对", "不清楚", "模糊", "没用", "不好"]
    
    def get_reward(self, prompt, completion):
        """计算奖励分数"""
        reward = 0.0
        
        # 基于长度的奖励
        if len(completion) > 10:  # 避免过短的回复
            reward += 0.1
        
        # 基于关键词的奖励
        for keyword in self.positive_keywords:
            if keyword in completion:
                reward += 0.2
        
        for keyword in self.negative_keywords:
            if keyword in completion:
                reward -= 0.3
        
        # 基于问题相关性的简单判断
        if "计算" in prompt and any(char.isdigit() for char in completion):
            reward += 0.5
        
        if "解释" in prompt and len(completion) > 50:
            reward += 0.3
        
        # 确保奖励在合理范围内
        reward = max(-1.0, min(1.0, reward))
        
        return reward

def load_and_preprocess_dataset(dataset_path):
    """加载并预处理数据集"""
    print(f"📊 加载数据集: {dataset_path}")
    
    # 检查文件大小
    file_size = os.path.getsize(dataset_path) / (1024 * 1024)  # MB
    print(f"📁 文件大小: {file_size:.2f} MB")
    
    # 读取JSON文件
    with open(dataset_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 转换为Hugging Face数据集格式
    dataset = Dataset.from_list(data)
    
    # 详细的数据集分析
    print(f"📈 数据集包含 {len(dataset)} 条样本")
    
    # 分析样本长度分布
    instruction_lengths = [len(sample['instruction']) for sample in data]
    output_lengths = [len(sample['output']) for sample in data]
    
    print(f"📏 指令长度统计:")
    print(f"   平均长度: {sum(instruction_lengths) / len(instruction_lengths):.1f} 字符")
    print(f"   最大长度: {max(instruction_lengths)} 字符")
    print(f"   最小长度: {min(instruction_lengths)} 字符")
    
    print(f"📏 输出长度统计:")
    print(f"   平均长度: {sum(output_lengths) / len(output_lengths):.1f} 字符")
    print(f"   最大长度: {max(output_lengths)} 字符")
    print(f"   最小长度: {min(output_lengths)} 字符")
    
    # 检查是否有输入字段
    has_input = any(sample.get('input', '') for sample in data)
    print(f"🔍 包含输入字段的样本: {sum(1 for sample in data if sample.get('input', ''))}/{len(data)}")
    
    print("📋 数据集示例:")
    for i in range(min(3, len(dataset))):
        print(f"  样本 {i+1}:")
        print(f"    指令: {dataset[i]['instruction'][:100]}{'...' if len(dataset[i]['instruction']) > 100 else ''}")
        if dataset[i]['input']:
            print(f"    输入: {dataset[i]['input'][:50]}{'...' if len(dataset[i]['input']) > 50 else ''}")
        print(f"    输出: {dataset[i]['output'][:100]}{'...' if len(dataset[i]['output']) > 100 else ''}")
        print()
    
    return dataset

def get_gpu_info():
    """获取GPU信息"""
    if torch.cuda.is_available():
        gpu_info = {}
        for i in range(torch.cuda.device_count()):
            gpu_info[f"GPU_{i}"] = {
                "name": torch.cuda.get_device_name(i),
                "memory_total": torch.cuda.get_device_properties(i).total_memory / (1024**3),  # GB
                "memory_allocated": torch.cuda.memory_allocated(i) / (1024**3),  # GB
                "memory_cached": torch.cuda.memory_reserved(i) / (1024**3),  # GB
                "utilization": None  # 简化处理，避免兼容性问题
            }
        return gpu_info
    return None

def print_system_info():
    """打印系统信息"""
    print("💻 系统信息:")
    print(f"  CPU核心数: {psutil.cpu_count(logical=False)} 物理核心 / {psutil.cpu_count(logical=True)} 逻辑核心")
    print(f"  内存总量: {psutil.virtual_memory().total / (1024**3):.2f} GB")
    print(f"  内存使用率: {psutil.virtual_memory().percent}%")
    
    gpu_info = get_gpu_info()
    if gpu_info:
        print("🎮 GPU信息:")
        for gpu_id, info in gpu_info.items():
            print(f"  {gpu_id}: {info['name']}")
            print(f"    显存总量: {info['memory_total']:.2f} GB")
            print(f"    已分配显存: {info['memory_allocated']:.2f} GB")
            print(f"    缓存显存: {info['memory_cached']:.2f} GB")
            if info['utilization']:
                print(f"    利用率: {info['utilization']}%")
    else:
        print("⚠️  未检测到GPU")

def prepare_model_and_tokenizer(model_name="Qwen/Qwen1.5-1.8B-Chat"):
    """准备模型和分词器"""
    print(f"🤖 准备模型: {model_name}")
    
    # 打印初始GPU状态
    print("📊 初始GPU状态:")
    gpu_info = get_gpu_info()
    if gpu_info:
        for gpu_id, info in gpu_info.items():
            print(f"  {gpu_id}: {info['memory_allocated']:.2f} GB / {info['memory_total']:.2f} GB")
    
    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 加载模型前记录时间
    start_time = time.time()
    
    # 加载模型
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    
    # 记录加载时间
    load_time = time.time() - start_time
    print(f"⏱️  模型加载耗时: {load_time:.2f} 秒")
    
    # 打印加载后的GPU状态
    print("📊 模型加载后GPU状态:")
    gpu_info = get_gpu_info()
    if gpu_info:
        for gpu_id, info in gpu_info.items():
            print(f"  {gpu_id}: {info['memory_allocated']:.2f} GB / {info['memory_total']:.2f} GB")
    
    # 配置LoRA
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    
    # 应用LoRA
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # 打印最终GPU状态
    print("📊 LoRA应用后GPU状态:")
    gpu_info = get_gpu_info()
    if gpu_info:
        for gpu_id, info in gpu_info.items():
            print(f"  {gpu_id}: {info['memory_allocated']:.2f} GB / {info['memory_total']:.2f} GB")
    
    return model, tokenizer

def formatting_func(example, tokenizer):
    """格式化样本为GRPO训练器需要的格式"""
    instruction = example["instruction"]
    if example["input"]:
        instruction += "\n" + example["input"]
    
    # GRPO训练器需要prompt字段
    prompt = f"<|im_start|>system\n你是一个有用的助手。<|im_end|>\n<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n"
    
    return {"prompt": prompt, "chosen": example['output']}

def get_reward_for_completion(prompts, completions, **kwargs):
    """为生成的回复计算奖励"""
    reward_model = SimpleRewardModel()
    rewards = []
    for prompt, completion in zip(prompts, completions):
        rewards.append(reward_model.get_reward(prompt, completion))
    return rewards

def monitor_gpu_usage():
    """监控GPU使用情况"""
    if torch.cuda.is_available():
        gpu_info = get_gpu_info()
        if gpu_info:
            for gpu_id, info in gpu_info.items():
                memory_usage = (info['memory_allocated'] / info['memory_total']) * 100
                print(f"🎮 {gpu_id}: {info['memory_allocated']:.2f} GB / {info['memory_total']:.2f} GB ({memory_usage:.1f}%)")

def train_model_with_grpo(model, tokenizer, dataset, config, resume_from=None):
    """使用GRPO训练模型"""
    print(f"🚀 开始{config['name']}...")
    print("📋 训练配置:")
    print(f"  数据集: {config['dataset']}")
    print(f"  训练轮数: {config['epochs']}")
    print(f"  批次大小: {config['batch_size']}")
    print(f"  学习率: {config['learning_rate']}")
    print(f"  输出目录: {config['output_dir']}")
    
    # 检查是否从暂存检查点恢复
    if resume_from:
        print(f"🔄 从暂存检查点恢复: {resume_from}")
        if not os.path.exists(resume_from):
            print(f"❌ 暂存检查点不存在: {resume_from}")
            return
    
    # 打印训练前系统状态
    print("\n📊 训练前系统状态:")
    print_system_info()
    
    # 计算NUM_GENERATIONS
    num_generations = config['batch_size'] // 2  # 确保整除关系
    
    # 格式化数据集
    print("\n🔧 格式化数据集...")
    start_time = time.time()
    formatted_dataset = dataset.map(lambda example: formatting_func(example, tokenizer))
    format_time = time.time() - start_time
    print(f"⏱️  数据集格式化耗时: {format_time:.2f} 秒")
    
    # 创建暂存检查点目录
    temp_checkpoint_dir = os.path.join(config['output_dir'], "temp_checkpoints")
    os.makedirs(temp_checkpoint_dir, exist_ok=True)
    print(f"📁 暂存检查点目录: {temp_checkpoint_dir}")
    
    # GRPO配置
    grpo_config = GRPOConfig(
        output_dir=config['output_dir'],
        learning_rate=config['learning_rate'],
        per_device_train_batch_size=config['batch_size'],
        gradient_accumulation_steps=4,
        num_train_epochs=config['epochs'],
        beta=0.1,  # KL散度惩罚系数
        max_prompt_length=512,
        max_completion_length=256,
        num_generations=num_generations,
        logging_steps=10,
        save_steps=100,  # 更频繁的检查点保存
        save_total_limit=10,  # 限制检查点数量
        bf16=False,
        fp16=True,
        remove_unused_columns=False,
        push_to_hub=False,
        report_to="none",
        resume_from_checkpoint=resume_from if resume_from else None  # 支持从检查点恢复
    )
    
    # 创建GRPO训练器
    print("\n🔧 创建GRPO训练器...")
    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=formatted_dataset,
        processing_class=tokenizer,
        reward_funcs=get_reward_for_completion
    )
    
    # 打印训练开始信息
    print("\n🎯 开始训练...")
    print("📊 训练开始时的GPU状态:")
    monitor_gpu_usage()
    
    # 开始训练
    start_time = time.time()
    
    # 添加训练循环，以便能够保存暂存检查点
    try:
        # 计算总步数
        total_steps = len(formatted_dataset) * config['epochs'] // (config['batch_size'] * 4)  # 考虑梯度累积
        print(f"📈 预计总训练步数: {total_steps}")
        
        # 训练循环
        for epoch in range(config['epochs']):
            print(f"\n📅 第 {epoch + 1}/{config['epochs']} 轮训练开始")
            
            # 使用trainer的train方法进行训练
            trainer.train()
            
            # 每轮结束后保存暂存检查点
            temp_checkpoint_path = os.path.join(temp_checkpoint_dir, f"epoch_{epoch + 1}")
            trainer.save_model(temp_checkpoint_path)
            tokenizer.save_pretrained(temp_checkpoint_path)
            print(f"💾 暂存检查点已保存: {temp_checkpoint_path}")
            
            # 打印当前进度
            current_step = (epoch + 1) * len(formatted_dataset) // config['batch_size']
            progress = (current_step / total_steps) * 100
            print(f"📊 训练进度: {progress:.1f}% ({current_step}/{total_steps} 步)")
            
            # 监控GPU使用情况
            monitor_gpu_usage()
            
    except KeyboardInterrupt:
        print("\n⚠️  训练被用户中断")
        # 保存当前进度到暂存检查点
        temp_checkpoint_path = os.path.join(temp_checkpoint_dir, "interrupted")
        trainer.save_model(temp_checkpoint_path)
        tokenizer.save_pretrained(temp_checkpoint_path)
        print(f"💾 中断检查点已保存: {temp_checkpoint_path}")
        print("📋 您可以从这个检查点恢复训练")
        
    except Exception as e:
        print(f"\n❌ 训练过程中发生错误: {e}")
        # 保存错误检查点
        temp_checkpoint_path = os.path.join(temp_checkpoint_dir, "error")
        trainer.save_model(temp_checkpoint_path)
        tokenizer.save_pretrained(temp_checkpoint_path)
        print(f"💾 错误检查点已保存: {temp_checkpoint_path}")
        raise
    
    training_time = time.time() - start_time
    
    # 打印训练完成信息
    print(f"\n✅ {config['name']}完成！")
    print(f"⏱️  总训练时间: {training_time:.2f} 秒 ({training_time/60:.2f} 分钟)")
    print("📊 训练完成后的GPU状态:")
    monitor_gpu_usage()
    
    # 保存模型
    print("\n💾 保存模型...")
    model.save_pretrained(os.path.join(config['output_dir'], "final_model"))
    tokenizer.save_pretrained(os.path.join(config['output_dir'], "final_model"))
    
    print(f"✅ 模型已保存到 {config['output_dir']}/final_model")
    
    # 打印最终系统状态
    print("\n📊 最终系统状态:")
    print_system_info()

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="统一GRPO训练脚本")
    parser.add_argument("--mode", choices=list(TRAINING_MODES.keys()), 
                       default="standard", help="训练模式")
    parser.add_argument("--model", default="Qwen/Qwen1.5-1.8B-Chat", 
                       help="模型名称")
    parser.add_argument("--custom-dataset", help="自定义数据集路径")
    parser.add_argument("--epochs", type=int, help="自定义训练轮数")
    parser.add_argument("--batch-size", type=int, help="自定义批次大小")
    parser.add_argument("--learning-rate", type=float, help="自定义学习率")
    parser.add_argument("--resume-from", help="从暂存检查点恢复训练")
    
    args = parser.parse_args()
    
    # 打印启动信息
    print("🚀 统一GRPO训练脚本启动")
    print("=" * 60)
    
    # 打印系统信息
    print_system_info()
    print("=" * 60)
    
    # 获取基础配置
    config = TRAINING_MODES[args.mode].copy()
    
    # 应用自定义参数
    if args.custom_dataset:
        config['dataset'] = args.custom_dataset
    if args.epochs:
        config['epochs'] = args.epochs
    if args.batch_size:
        config['batch_size'] = args.batch_size
    if args.learning_rate:
        config['learning_rate'] = args.learning_rate
    
    # 检查GPU
    if torch.cuda.is_available():
        print(f"✅ GPU可用: {torch.cuda.get_device_name(0)}")
        print(f"💾 显存: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    else:
        print("⚠️  警告: 没有检测到GPU！将使用CPU训练")
    
    # 构建完整数据集路径
    dataset_path = f"./input_data/{config['dataset']}"
    
    # 步骤1: 加载数据集
    dataset = load_and_preprocess_dataset(dataset_path)
    
    # 步骤2: 准备模型和分词器
    model, tokenizer = prepare_model_and_tokenizer(args.model)
    
    # 步骤3: 使用GRPO训练模型
    train_model_with_grpo(model, tokenizer, dataset, config, args.resume_from)

if __name__ == "__main__":
    print("🚀 统一GRPO训练脚本")
    print("=" * 50)
    print("可用训练模式:")
    for mode, config in TRAINING_MODES.items():
        print(f"  {mode}: {config['name']} - {config['dataset']} ({config['epochs']}轮)")
    print("=" * 50)
    main()