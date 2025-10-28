#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AIGC学习项目安装脚本
"""

import os
import sys
import subprocess
import platform
from pathlib import Path

def check_python_version():
    """检查Python版本"""
    if sys.version_info < (3, 8):
        print("❌ Python版本需要3.8或更高版本")
        print(f"当前版本: {sys.version}")
        return False
    print(f"✅ Python版本检查通过: {sys.version}")
    return True

def check_pip():
    """检查pip是否可用"""
    try:
        import pip
        print("✅ pip检查通过")
        return True
    except ImportError:
        print("❌ pip未安装，请先安装pip")
        return False

def install_requirements():
    """安装依赖包"""
    print("📦 开始安装依赖包...")
    
    # 读取requirements.txt
    requirements_file = Path("requirements.txt")
    if not requirements_file.exists():
        print("❌ requirements.txt文件不存在")
        return False
    
    try:
        # 使用pip安装
        result = subprocess.run([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ 依赖包安装成功")
            return True
        else:
            print("❌ 依赖包安装失败")
            print(f"错误信息: {result.stderr}")
            return False
            
    except Exception as e:
        print(f"❌ 安装过程中发生错误: {e}")
        return False

def create_environment_file():
    """创建环境配置文件"""
    env_content = """# AIGC学习项目环境配置

# Hugging Face Token (可选，用于下载模型)
# HUGGINGFACE_HUB_TOKEN=your_token_here

# OpenAI API Key (可选，用于OpenAI相关功能)
# OPENAI_API_KEY=your_api_key_here

# 项目配置
PROJECT_ROOT=.
DATA_DIR=./data
MODELS_DIR=./models
OUTPUT_DIR=./output

# 日志配置
LOG_LEVEL=INFO
LOG_FILE=./logs/aigc_learning.log

# 模型配置
DEFAULT_TEXT_MODEL=gpt2
DEFAULT_IMAGE_MODEL=runwayml/stable-diffusion-v1-5
DEFAULT_AUDIO_MODEL=facebook/musicgen-small
"""
    
    env_file = Path(".env.example")
    env_file.write_text(env_content, encoding='utf-8')
    print("✅ 环境配置文件已创建: .env.example")
    
    # 创建实际环境文件
    actual_env = Path(".env")
    if not actual_env.exists():
        actual_env.write_text(env_content, encoding='utf-8')
        print("✅ 实际环境文件已创建: .env")

def create_directories():
    """创建必要的目录结构"""
    directories = [
        "data",
        "models", 
        "output",
        "logs",
        "examples/text_generation",
        "examples/image_generation", 
        "examples/audio_generation",
        "tutorials",
        "docs",
        "projects"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"📁 创建目录: {directory}")

def check_gpu():
    """检查GPU可用性"""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            print(f"🎮 GPU检测: {gpu_count}个GPU可用")
            print(f"🎮 GPU型号: {gpu_name}")
            
            # 检查CUDA版本
            cuda_version = torch.version.cuda
            print(f"🎮 CUDA版本: {cuda_version}")
        else:
            print("⚠️  未检测到GPU，将使用CPU运行")
            print("💡 建议: 对于图像生成等任务，GPU会显著提升性能")
            
    except ImportError:
        print("⚠️  torch未安装，无法检测GPU")

def main():
    """主安装函数"""
    print("🚀 AIGC学习项目环境配置")
    print("=" * 50)
    
    # 检查系统信息
    print(f"💻 操作系统: {platform.system()} {platform.release()}")
    print(f"🐍 Python路径: {sys.executable}")
    
    # 执行检查步骤
    checks = [
        ("Python版本检查", check_python_version),
        ("pip检查", check_pip),
        ("创建目录结构", create_directories),
        ("创建环境文件", create_environment_file),
        ("GPU检查", check_gpu),
        ("安装依赖包", install_requirements)
    ]
    
    all_passed = True
    for check_name, check_func in checks:
        print(f"\n🔍 正在执行: {check_name}")
        if not check_func():
            all_passed = False
            print(f"❌ {check_name}失败")
            break
        else:
            print(f"✅ {check_name}通过")
    
    if all_passed:
        print("\n🎉 环境配置完成！")
        print("\n📚 下一步:")
        print("1. 编辑 .env 文件配置API密钥（可选）")
        print("2. 运行 python examples/text_generation/basic_text_generation.py 测试文本生成")
        print("3. 查看 tutorials/ 目录开始学习")
    else:
        print("\n❌ 环境配置失败，请检查上述错误信息")
        sys.exit(1)

if __name__ == "__main__":
    main()