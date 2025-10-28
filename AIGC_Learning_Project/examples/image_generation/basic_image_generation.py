#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
基础图像生成示例
使用Stable Diffusion进行图像生成
"""

import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from PIL import Image
import os
import warnings
warnings.filterwarnings('ignore')

def basic_stable_diffusion():
    """基础Stable Diffusion图像生成"""
    print("[图像生成] 基础Stable Diffusion图像生成示例")
    print("=" * 50)
    
    # 检查GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    
    # 加载模型
    model_id = "runwayml/stable-diffusion-v1-5"
    print(f"正在加载模型: {model_id}")
    
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        safety_checker=None,  # 禁用安全检查器以加快速度
        requires_safety_checker=False
    )
    pipe = pipe.to(device)
    
    # 使用更快的调度器
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    
    print("✅ 模型加载完成")
    
    # 图像生成提示词
    prompts = [
        "a beautiful sunset over a mountain lake, digital art",
        "a cute robot reading a book, cartoon style",
        "a futuristic city with flying cars, cyberpunk style",
        "a peaceful garden with flowers and butterflies"
    ]
    
    # 创建输出目录
    os.makedirs("output/images", exist_ok=True)
    
    for i, prompt in enumerate(prompts, 1):
        print(f"\n生成图像 {i}: {prompt}")
        
        # 生成图像
        with torch.autocast(device_type=device):
            image = pipe(
                prompt,
                num_inference_steps=20,  # 减少步数以加快生成
                guidance_scale=7.5,
                width=512,
                height=512
            ).images[0]
        
        # 保存图像
        filename = f"output/images/generated_image_{i}.png"
        image.save(filename)
        print(f"图像已保存: {filename}")
        
        # 显示图像信息
        print(f"图像尺寸: {image.size}")
        print(f"提示词: {prompt}")

def style_transfer_example():
    """风格转换示例"""
    print("\n[风格转换] 风格转换示例")
    print("=" * 50)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 加载模型
    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        safety_checker=None
    ).to(device)
    
    # 不同风格的提示词
    style_prompts = [
        {
            "subject": "a cat",
            "styles": ["oil painting", "watercolor", "pixel art", "anime style"]
        },
        {
            "subject": "a landscape",
            "styles": ["impressionist", "surreal", "minimalist", "photorealistic"]
        }
    ]
    
    for config in style_prompts:
        subject = config["subject"]
        print(f"\n主题: {subject}")
        
        for style in config["styles"]:
            prompt = f"{subject}, {style}"
            print(f"  生成: {prompt}")
            
            with torch.autocast(device_type=device):
                image = pipe(
                    prompt,
                    num_inference_steps=25,
                    guidance_scale=7.5,
                    width=512,
                    height=512
                ).images[0]
            
            # 保存图像
            safe_style = style.replace(" ", "_")
            safe_subject = subject.replace(" ", "_")
            filename = f"output/images/{safe_subject}_{safe_style}.png"
            image.save(filename)
            print(f"  保存为: {filename}")

def parameter_exploration():
    """参数探索示例"""
    print("\n[参数探索] 生成参数探索")
    print("=" * 50)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        safety_checker=None
    ).to(device)
    
    base_prompt = "a fantasy castle on a hill"
    
    # 不同引导尺度
    guidance_scales = [5.0, 7.5, 10.0]
    
    for guidance_scale in guidance_scales:
        print(f"\n引导尺度: {guidance_scale}")
        
        with torch.autocast(device_type=device):
            image = pipe(
                base_prompt,
                num_inference_steps=20,
                guidance_scale=guidance_scale,
                width=512,
                height=512
            ).images[0]
        
        filename = f"output/images/castle_guidance_{guidance_scale}.png"
        image.save(filename)
        print(f"保存为: {filename}")

def creative_prompt_examples():
    """创意提示词示例"""
    print("\n[创意提示词] 创意提示词示例")
    print("=" * 50)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        safety_checker=None
    ).to(device)
    
    creative_prompts = [
        "a dragon made of crystals, highly detailed, fantasy art",
        "an astronaut riding a horse on Mars, photorealistic",
        "a library inside a giant tree, magical, fairytale style",
        "a steampunk robot drinking tea in a Victorian cafe"
    ]
    
    for i, prompt in enumerate(creative_prompts, 1):
        print(f"\n创意示例 {i}: {prompt}")
        
        with torch.autocast(device_type=device):
            image = pipe(
                prompt,
                num_inference_steps=30,
                guidance_scale=8.0,
                width=512,
                height=512
            ).images[0]
        
        filename = f"output/images/creative_{i}.png"
        image.save(filename)
        print(f"保存为: {filename}")

def main():
    """主函数"""
    print("[图像生成] AIGC图像生成入门示例")
    print("=" * 50)
    
    # 检查GPU
    if torch.cuda.is_available():
        print("GPU可用，图像生成将使用GPU加速")
        gpu_props = torch.cuda.get_device_properties(0)
        print(f"GPU内存: {gpu_props.total_memory / 1024**3:.1f} GB")
        print(f"GPU型号: {gpu_props.name}")
    else:
        print("GPU不可用，将使用CPU运行（速度会很慢）")
        print("建议: 对于图像生成任务，强烈建议使用GPU")
    
    try:
        # 创建输出目录
        os.makedirs("output/images", exist_ok=True)
        
        # 运行各个示例
        basic_stable_diffusion()
        style_transfer_example()
        parameter_exploration()
        creative_prompt_examples()
        
        print("\n所有图像生成示例运行完成！")
        print("\n学习要点:")
        print("• 提示词的质量直接影响生成效果")
        print("• 引导尺度控制生成图像与提示词的匹配程度")
        print("• 推理步数影响图像质量和生成时间")
        print("• 不同的模型会产生不同的艺术风格")
        print("\n提示: 生成的图像保存在 output/images/ 目录中")
        
    except Exception as e:
        print(f"运行过程中发生错误: {e}")
        print("建议:")
        print("• 检查网络连接，确保能正常下载模型")
        print("• 确保有足够的GPU内存（至少4GB）")
        print("• 如果内存不足，尝试减小图像尺寸或使用CPU")

if __name__ == "__main__":
    main()