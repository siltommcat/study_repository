#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
基础文本生成示例
使用Hugging Face的Transformers库进行文本生成
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import warnings
warnings.filterwarnings('ignore')

def safe_print(text):
    """安全打印函数，处理编码问题"""
    try:
        print(text)
    except UnicodeEncodeError:
        # 使用GBK编码并替换无法显示的字符
        print(text.encode('gbk', errors='replace').decode('gbk'))

def basic_gpt2_generation():
    """使用GPT-2进行基础文本生成"""
    safe_print("[文本生成] 基础GPT-2文本生成示例")
    safe_print("=" * 50)
    
    # 加载模型和分词器
    model_name = "gpt2"
    safe_print(f"加载模型: {model_name}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    
    # 设置pad_token（GPT-2没有pad_token）
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    safe_print("模型加载完成")
    
    # 文本生成示例
    prompts = [
        "今天天气很好，",
        "人工智能的未来",
        "学习编程的乐趣在于",
        "在一个遥远的星球上，"
    ]
    
    for i, prompt in enumerate(prompts, 1):
        safe_print(f"\n示例 {i}: {prompt}")
        
        # 编码输入
        inputs = tokenizer.encode(prompt, return_tensors='pt')
        
        # 生成文本
        with torch.no_grad():
            outputs = model.generate(
                inputs,
                max_length=50,
                num_return_sequences=1,
                temperature=0.8,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # 解码输出
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        safe_print(f"生成结果: {generated_text}")

def text_generation_pipeline():
    """使用pipeline进行文本生成"""
    safe_print("\n[文本生成] 使用Pipeline进行文本生成")
    safe_print("=" * 50)
    
    # 创建文本生成pipeline
    generator = pipeline(
        "text-generation",
        model="gpt2",
        tokenizer="gpt2",
        device=0 if torch.cuda.is_available() else -1
    )
    
    safe_print("Pipeline创建完成")
    
    # 生成示例
    prompts = [
        "写一个关于机器人的短故事:",
        "解释什么是深度学习:",
        "创作一首关于秋天的诗:"
    ]
    
    for i, prompt in enumerate(prompts, 1):
        safe_print(f"\n示例 {i}: {prompt}")
        
        result = generator(
            prompt,
            max_length=100,
            num_return_sequences=1,
            temperature=0.7,
            do_sample=True
        )
        
        generated_text = result[0]['generated_text']
        safe_print(f"生成结果: {generated_text}")

def creative_writing_example():
    """创意写作示例"""
    safe_print("\n[创意写作] 创意写作示例")
    safe_print("=" * 50)
    
    generator = pipeline(
        "text-generation",
        model="gpt2",
        device=0 if torch.cuda.is_available() else -1
    )
    
    # 创意写作提示
    creative_prompts = [
        {
            "prompt": "在一个魔法世界里，",
            "max_length": 150,
            "temperature": 0.9
        },
        {
            "prompt": "如果时间可以倒流，",
            "max_length": 120,
            "temperature": 0.8
        },
        {
            "prompt": "未来的城市生活",
            "max_length": 100,
            "temperature": 0.7
        }
    ]
    
    for i, config in enumerate(creative_prompts, 1):
        safe_print(f"\n创意示例 {i}: {config['prompt']}")
        safe_print(f"   温度: {config['temperature']}, 最大长度: {config['max_length']}")
        
        result = generator(
            config['prompt'],
            max_length=config['max_length'],
            temperature=config['temperature'],
            do_sample=True
        )
        
        generated_text = result[0]['generated_text']
        safe_print(f"生成故事: {generated_text}")

def parameter_exploration():
    """参数探索示例"""
    safe_print("\n[参数探索] 生成参数探索")
    safe_print("=" * 50)
    
    generator = pipeline("text-generation", model="gpt2")
    
    base_prompt = "人工智能"
    
    # 不同温度参数
    temperatures = [0.3, 0.7, 1.2]
    
    for temp in temperatures:
        safe_print(f"\n温度参数: {temp}")
        
        result = generator(
            base_prompt,
            max_length=50,
            temperature=temp,
            do_sample=True,
            num_return_sequences=2
        )
        
        for j, seq in enumerate(result, 1):
            safe_print(f"  结果 {j}: {seq['generated_text']}")

def main():
    """主函数"""
    safe_print("[文本生成] AIGC文本生成入门示例")
    safe_print("=" * 50)
    
    # 检查GPU
    if torch.cuda.is_available():
        safe_print("GPU可用，使用GPU加速")
        safe_print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        safe_print("GPU不可用，使用CPU运行（速度较慢）")
    
    try:
        # 运行各个示例
        basic_gpt2_generation()
        text_generation_pipeline()
        creative_writing_example()
        parameter_exploration()
        
        safe_print("\n所有示例运行完成！")
        safe_print("\n学习要点:")
        safe_print("• 温度参数控制生成文本的随机性")
        safe_print("• max_length控制生成文本的最大长度")
        safe_print("• do_sample=True启用随机采样")
        safe_print("• 不同模型会产生不同的风格和效果")
        
    except Exception as e:
        safe_print(f"运行过程中发生错误: {e}")
        safe_print("建议: 检查网络连接，确保能正常下载模型")

if __name__ == "__main__":
    main()