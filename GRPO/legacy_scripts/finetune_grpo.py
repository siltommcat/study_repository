#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
GRPO强化学习微调脚本
使用Group Relative Policy Optimization进行强化学习微调
适用于16G显存的4060Ti显卡
"""

import os
import json
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from datasets import Dataset
from trl import GRPOTrainer, GRPOConfig
from peft import LoraConfig, get_peft_model

# 配置参数
class Config:
    # 模型配置
    MODEL_NAME = "Qwen/Qwen1.5-1.8B-Chat"  # 使用较小的模型
    USE_MOCK_MODEL = False  # 使用真实模型
    
    # 数据集配置
    DATASET_PATH = "./input_data/simple_chat_dataset.json"
    
    # GRPO训练配置
    OUTPUT_DIR = "./grpo_output"
    BATCH_SIZE = 8  # 增加到8，充分利用RTX 4060 Ti的16GB显存
    EPOCHS = 3
    LEARNING_RATE = 1e-5  # GRPO通常使用较小的学习率
    
    # LoRA配置
    LORA_R = 16
    LORA_ALPHA = 32
    LORA_DROPOUT = 0.05
    
    # GRPO特定配置
    BETA = 0.1  # KL散度惩罚系数
    MAX_PROMPT_LENGTH = 512
    MAX_COMPLETION_LENGTH = 256
    NUM_GENERATIONS = 4  # 增加到4，因为批量大小=8，8/4=2，符合整除要求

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
    print(f"加载数据集: {dataset_path}")
    
    # 读取JSON文件
    with open(dataset_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 转换为Hugging Face数据集格式
    dataset = Dataset.from_list(data)
    
    # 打印数据集信息
    print(f"数据集包含 {len(dataset)} 条样本")
    print("数据集示例:")
    for i in range(min(2, len(dataset))):
        print(f"  样本 {i+1}:")
        print(f"    指令: {dataset[i]['instruction']}")
        print(f"    输入: {dataset[i]['input']}")
        print(f"    输出: {dataset[i]['output']}")
    
    return dataset

def prepare_model_and_tokenizer():
    """准备模型和分词器"""
    if Config.USE_MOCK_MODEL:
        print("GRPO不支持模拟模型，将使用真实模型...")
        Config.USE_MOCK_MODEL = False
    
    print(f"准备模型: {Config.MODEL_NAME}")
    
    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(Config.MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 加载模型
    model = AutoModelForCausalLM.from_pretrained(
        Config.MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    
    # 配置LoRA
    lora_config = LoraConfig(
        r=Config.LORA_R,
        lora_alpha=Config.LORA_ALPHA,
        lora_dropout=Config.LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    
    # 应用LoRA
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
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

def train_model_with_grpo(model, tokenizer, dataset):
    """使用GRPO训练模型"""
    print("开始GRPO强化学习微调...")
    
    # 格式化数据集
    formatted_dataset = dataset.map(lambda example: formatting_func(example, tokenizer))
    
    # GRPO配置
    grpo_config = GRPOConfig(
        output_dir=Config.OUTPUT_DIR,
        learning_rate=Config.LEARNING_RATE,
        per_device_train_batch_size=Config.BATCH_SIZE,
        gradient_accumulation_steps=4,
        num_train_epochs=Config.EPOCHS,
        beta=Config.BETA,
        max_prompt_length=Config.MAX_PROMPT_LENGTH,
        max_completion_length=Config.MAX_COMPLETION_LENGTH,
        num_generations=Config.NUM_GENERATIONS,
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
    model.save_pretrained(os.path.join(Config.OUTPUT_DIR, "final_model"))
    tokenizer.save_pretrained(os.path.join(Config.OUTPUT_DIR, "final_model"))
    
    print(f"GRPO训练完成！模型已保存到 {Config.OUTPUT_DIR}/final_model")

def test_model(model, tokenizer):
    """测试微调后的模型"""
    print("\n测试GRPO微调后的模型:")
    
    test_prompts = [
        "请简单解释什么是机器学习？",
        "计算：25乘以36等于多少？",
        "如何学习编程？"
    ]
    
    for prompt in test_prompts:
        # 准备输入
        input_text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        
        # 生成回复
        inputs = tokenizer(input_text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id
            )
        
        # 解码并打印回复
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # 提取assistant的回复部分
        if "<|im_start|>assistant" in response:
            assistant_response = response.split("<|im_start|>assistant")[-1].strip()
        else:
            assistant_response = response[len(input_text):] if input_text in response else response
        
        print(f"\n用户问题: {prompt}")
        print(f"模型回答: {assistant_response}")
        
        # 计算并显示奖励分数（添加错误处理）
        try:
            rewards = get_reward_for_completion([prompt], [assistant_response])
            if rewards and isinstance(rewards[0], (int, float)):
                print(f"奖励分数: {rewards[0]:.2f}")
            else:
                print(f"奖励分数: {rewards}")
        except Exception as e:
            print(f"奖励计算失败: {e}")
            # 提供默认奖励值
            print("奖励分数: 0.00 (默认)")

def main():
    """主函数"""
    # 检查GPU
    if torch.cuda.is_available():
        print(f"GPU可用: {torch.cuda.get_device_name(0)}")
        print(f"显存: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    else:
        print("警告: 没有检测到GPU，GRPO训练可能会非常慢！")
    
    # 步骤1: 加载数据集
    dataset = load_and_preprocess_dataset(Config.DATASET_PATH)
    
    # 步骤2: 准备模型和分词器
    model, tokenizer = prepare_model_and_tokenizer()
    
    # 步骤3: 使用GRPO训练模型
    train_model_with_grpo(model, tokenizer, dataset)
    
    # 步骤4: 测试模型
    test_model(model, tokenizer)

if __name__ == "__main__":
    main()