#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SFT_LORA模型测试脚本
"""

import os
import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def test_trained_model(model_path):
    """测试训练后的模型"""
    print(f"加载训练后的模型: {model_path}")
    
    try:
        # 加载分词器
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # 加载模型
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        
        print("模型加载成功！")
        
        # 测试对话
        test_prompts = [
            "你好，请介绍一下你自己。",
            "什么是机器学习？",
            "如何学习编程？"
        ]
        
        for prompt in test_prompts:
            print(f"\n输入: {prompt}")
            
            # 编码输入
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            
            # 生成回复
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=100,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            # 解码输出
            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            print(f"输出: {response}")
            
    except Exception as e:
        print(f"测试失败: {e}")

def main():
    print("=== SFT_LORA 模型测试 ===")
    
    # 检查输出目录
    output_dir = "../output"
    if os.path.exists(output_dir):
        print(f"检查输出目录: {output_dir}")
        
        # 查找最新的检查点
        checkpoints = []
        for item in os.listdir(output_dir):
            if item.startswith("checkpoint-"):
                checkpoints.append(item)
        
        if checkpoints:
            # 按检查点编号排序
            checkpoints.sort(key=lambda x: int(x.split("-")[1]))
            latest_checkpoint = os.path.join(output_dir, checkpoints[-1])
            print(f"找到最新检查点: {latest_checkpoint}")
            
            # 测试模型
            test_trained_model(latest_checkpoint)
        else:
            print("未找到检查点，请先运行训练")
    else:
        print("输出目录不存在，请先运行训练")

if __name__ == "__main__":
    main()