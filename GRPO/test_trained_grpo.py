#!/usr/bin/env python3
"""
GRPO训练模型测试脚本
直接使用训练好的模型进行测试，验证奖励分数计算
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import os

# 配置
MODEL_PATH = "./grpo_output/final_model"
BASE_MODEL = "microsoft/DialoGPT-small"

def load_trained_model():
    """加载训练好的GRPO模型"""
    print("正在加载训练好的GRPO模型...")
    
    # 检查模型文件是否存在
    if not os.path.exists(MODEL_PATH):
        print(f"错误：模型路径 {MODEL_PATH} 不存在")
        return None, None
    
    try:
        # 加载tokenizer和模型
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        model = AutoModelForCausalLM.from_pretrained(MODEL_PATH)
        
        print("✓ 模型加载成功")
        return tokenizer, model
    except Exception as e:
        print(f"模型加载失败: {e}")
        return None, None

def generate_response(tokenizer, model, prompt, max_length=100):
    """使用训练好的模型生成回复"""
    try:
        # 编码输入
        inputs = tokenizer.encode(prompt + tokenizer.eos_token, return_tensors="pt")
        
        # 生成回复
        with torch.no_grad():
            outputs = model.generate(
                inputs,
                max_length=max_length,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=True,
                temperature=0.7,
                top_p=0.9
            )
        
        # 解码回复
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # 移除原始prompt部分
        response = response.replace(prompt, "").strip()
        
        return response
    except Exception as e:
        print(f"生成回复失败: {e}")
        return None

def simple_reward_calculation(prompt, response):
    """简化的奖励计算函数"""
    try:
        # 基于回复长度和内容质量计算奖励
        reward = 0.0
        
        # 基础奖励：回复长度
        if len(response) > 10:
            reward += 0.3
        
        # 质量奖励：检查回复是否合理
        if "?" in response or "。" in response or "！" in response:
            reward += 0.2
        
        # 相关性奖励：检查是否包含关键词
        keywords = ["学习", "模型", "智能", "数据", "算法"]
        for keyword in keywords:
            if keyword in response:
                reward += 0.1
                break
        
        # 确保奖励在合理范围内
        reward = min(reward, 1.0)
        return reward
    except Exception as e:
        print(f"奖励计算失败: {e}")
        return 0.0

def test_model():
    """测试训练好的模型"""
    print("\n=== GRPO训练模型测试 ===")
    
    # 加载模型
    tokenizer, model = load_trained_model()
    if tokenizer is None or model is None:
        print("模型加载失败，无法进行测试")
        return
    
    # 测试用例
    test_prompts = [
        "请简单解释什么是机器学习？",
        "人工智能和机器学习有什么区别？",
        "深度学习是什么？",
        "如何训练一个神经网络模型？"
    ]
    
    for i, prompt in enumerate(test_prompts, 1):
        print(f"\n--- 测试 {i} ---")
        print(f"用户问题: {prompt}")
        
        # 生成回复
        response = generate_response(tokenizer, model, prompt)
        if response:
            print(f"模型回答: {response}")
            
            # 计算奖励分数
            reward = simple_reward_calculation(prompt, response)
            print(f"奖励分数: {reward:.2f}")
            
            # 评估回复质量
            if reward > 0.5:
                print("✓ 回复质量良好")
            elif reward > 0.2:
                print("✓ 回复质量一般")
            else:
                print("⚠ 回复质量较差")
        else:
            print("❌ 生成回复失败")
    
    print("\n=== 测试完成 ===")

if __name__ == "__main__":
    test_model()