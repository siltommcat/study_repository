#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
优化版GRPO训练脚本 - 批次大小增加到8
充分利用RTX 4060 Ti的16GB显存
"""

import os
import json
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import Dataset
from trl import GRPOTrainer, GRPOConfig
from peft import LoraConfig, get_peft_model

# 优化配置参数
class OptimizedConfig:
    # 模型配置
    MODEL_NAME = "Qwen/Qwen1.5-1.8B-Chat"
    
    # 数据集配置
    DATASET_PATH = "./input_data/expanded_dataset_1000.json"  # 使用1000条数据的扩展数据集
    
    # GRPO训练配置 - 优化版本
    OUTPUT_DIR = "./optimized_grpo_output"
    BATCH_SIZE = 8  # 增加到8，充分利用16GB显存
    EPOCHS = 3
    LEARNING_RATE = 1e-5
    
    # LoRA配置
    LORA_R = 16
    LORA_ALPHA = 32
    LORA_DROPOUT = 0.05
    
    # GRPO特定配置
    BETA = 0.1
    MAX_PROMPT_LENGTH = 512
    MAX_COMPLETION_LENGTH = 256
    NUM_GENERATIONS = 4  # 8/4=2，符合整除要求

class SimpleRewardModel:
    """简单的奖励模型"""
    
    def __init__(self):
        self.positive_keywords = ["正确", "准确", "详细", "清晰", "有帮助", "谢谢", "很好"]
        self.negative_keywords = ["错误", "不对", "不清楚", "模糊", "没用", "不好"]
    
    def get_reward(self, prompt, completion):
        reward = 0.0
        
        if len(completion) > 10:
            reward += 0.1
        
        for keyword in self.positive_keywords:
            if keyword in completion:
                reward += 0.2
        
        for keyword in self.negative_keywords:
            if keyword in completion:
                reward -= 0.3
        
        if "计算" in prompt and any(char.isdigit() for char in completion):
            reward += 0.5
        
        if "解释" in prompt and len(completion) > 50:
            reward += 0.3
        
        return max(-1.0, min(1.0, reward))

def load_and_preprocess_dataset(dataset_path):
    """加载并预处理数据集"""
    print(f"加载数据集: {dataset_path}")
    
    with open(dataset_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    dataset = Dataset.from_list(data)
    print(f"数据集包含 {len(dataset)} 条样本")
    
    return dataset

def prepare_model_and_tokenizer():
    """准备模型和分词器"""
    print(f"准备模型: {OptimizedConfig.MODEL_NAME}")
    
    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(OptimizedConfig.MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 加载模型到GPU
    model = AutoModelForCausalLM.from_pretrained(
        OptimizedConfig.MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    
    # 配置LoRA
    lora_config = LoraConfig(
        r=OptimizedConfig.LORA_R,
        lora_alpha=OptimizedConfig.LORA_ALPHA,
        lora_dropout=OptimizedConfig.LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    
    # 应用LoRA
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    return model, tokenizer

def formatting_func(example, tokenizer):
    """格式化样本"""
    instruction = example["instruction"]
    if example["input"]:
        instruction += "\n" + example["input"]
    
    prompt = f"<|im_start|>system\n你是一个有用的助手。<|im_end|>\n<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n"
    
    return {"prompt": prompt, "chosen": example['output']}

def get_reward_for_completion(prompts, completions, **kwargs):
    """计算奖励"""
    reward_model = SimpleRewardModel()
    rewards = []
    for prompt, completion in zip(prompts, completions):
        rewards.append(reward_model.get_reward(prompt, completion))
    return rewards

def train_model_with_grpo(model, tokenizer, dataset):
    """使用GRPO训练模型"""
    print("开始优化版GRPO强化学习微调...")
    print(f"批次大小: {OptimizedConfig.BATCH_SIZE}")
    print(f"生成数量: {OptimizedConfig.NUM_GENERATIONS}")
    
    # 格式化数据集
    formatted_dataset = dataset.map(lambda example: formatting_func(example, tokenizer))
    
    # GRPO配置
    grpo_config = GRPOConfig(
        output_dir=OptimizedConfig.OUTPUT_DIR,
        learning_rate=OptimizedConfig.LEARNING_RATE,
        per_device_train_batch_size=OptimizedConfig.BATCH_SIZE,
        gradient_accumulation_steps=2,  # 减少梯度累积步数
        num_train_epochs=OptimizedConfig.EPOCHS,
        beta=OptimizedConfig.BETA,
        max_prompt_length=OptimizedConfig.MAX_PROMPT_LENGTH,
        max_completion_length=OptimizedConfig.MAX_COMPLETION_LENGTH,
        num_generations=OptimizedConfig.NUM_GENERATIONS,
        logging_steps=10,
        save_steps=500,
        bf16=False,
        fp16=True,
        remove_unused_columns=False,
        push_to_hub=False,
        report_to="none"
    )
    
    # 创建GRPO训练器
    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=formatted_dataset,
        processing_class=tokenizer,
        reward_funcs=get_reward_for_completion
    )
    
    # 开始训练
    trainer.train()
    
    # 保存模型
    model.save_pretrained(os.path.join(OptimizedConfig.OUTPUT_DIR, "final_model"))
    tokenizer.save_pretrained(os.path.join(OptimizedConfig.OUTPUT_DIR, "final_model"))
    
    print(f"优化版GRPO训练完成！模型已保存到 {OptimizedConfig.OUTPUT_DIR}/final_model")

def main():
    """主函数"""
    # 检查GPU
    if torch.cuda.is_available():
        print(f"GPU可用: {torch.cuda.get_device_name(0)}")
        print(f"显存: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    else:
        print("警告: 没有检测到GPU！")
    
    # 步骤1: 加载数据集
    dataset = load_and_preprocess_dataset(OptimizedConfig.DATASET_PATH)
    
    # 步骤2: 准备模型和分词器
    model, tokenizer = prepare_model_and_tokenizer()
    
    # 步骤3: 使用GRPO训练模型
    train_model_with_grpo(model, tokenizer, dataset)

if __name__ == "__main__":
    main()