#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
修复requirements.txt编码问题
Windows系统默认使用GBK编码，但requirements.txt可能是UTF-8编码
"""

import os
import sys

def fix_requirements_encoding():
    """修复requirements.txt文件的编码问题"""
    
    requirements_file = "requirements.txt"
    backup_file = "requirements_backup.txt"
    
    print("🔧 修复requirements.txt编码问题")
    print("=" * 50)
    
    if not os.path.exists(requirements_file):
        print(f"❌ 文件 {requirements_file} 不存在")
        return False
    
    try:
        # 备份原文件
        with open(requirements_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 保存备份
        with open(backup_file, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print(f"✅ 已创建备份: {backup_file}")
        
        # 重新以GBK编码写入（Windows兼容）
        with open(requirements_file, 'w', encoding='gbk') as f:
            f.write(content)
        
        print(f"✅ 已修复 {requirements_file} 编码")
        print("💡 现在可以正常使用 pip install -r requirements.txt")
        
        return True
        
    except UnicodeDecodeError as e:
        print(f"❌ 读取文件时出现编码错误: {e}")
        
        # 尝试其他编码方式
        encodings = ['utf-8', 'gbk', 'latin-1', 'cp1252']
        
        for encoding in encodings:
            try:
                with open(requirements_file, 'r', encoding=encoding) as f:
                    content = f.read()
                
                # 重新以GBK编码写入
                with open(requirements_file, 'w', encoding='gbk') as f:
                    f.write(content)
                
                print(f"✅ 使用 {encoding} 编码成功修复文件")
                return True
                
            except Exception as e:
                print(f"❌ 使用 {encoding} 编码失败: {e}")
        
        return False
    
    except Exception as e:
        print(f"❌ 修复过程中出现错误: {e}")
        return False

def install_requirements():
    """安装依赖包"""
    
    print("\n📦 开始安装依赖包")
    print("=" * 50)
    
    # 先尝试直接安装
    try:
        import subprocess
        
        result = subprocess.run([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ], capture_output=True, text=True, encoding='gbk')
        
        if result.returncode == 0:
            print("✅ 依赖包安装成功！")
            
            # 显示安装的包
            lines = result.stdout.split('\n')
            for line in lines:
                if 'Successfully installed' in line:
                    print(f"📦 {line}")
            
            return True
        else:
            print("❌ 安装失败")
            print(f"错误信息: {result.stderr}")
            return False
            
    except Exception as e:
        print(f"❌ 安装过程中出现错误: {e}")
        return False

def create_simple_requirements():
    """创建简化版的requirements.txt"""
    
    print("\n🔄 创建简化版requirements.txt")
    print("=" * 50)
    
    simple_content = """# 简化版依赖包（解决编码问题）

# 核心依赖
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.5.0

# 深度学习基础
torch>=1.9.0
torchvision>=0.10.0
transformers>=4.20.0

# 图像处理
Pillow>=9.0.0

# 音频处理
soundfile>=0.10.0

# 其他工具
tqdm>=4.60.0
python-dotenv>=0.19.0
"""
    
    with open("requirements_simple.txt", "w", encoding="gbk") as f:
        f.write(simple_content)
    
    print("✅ 已创建简化版 requirements_simple.txt")
    print("💡 可以运行: pip install -r requirements_simple.txt")
    
    return "requirements_simple.txt"

def main():
    """主函数"""
    
    print("🔧 AIGC项目依赖安装工具")
    print("=" * 60)
    print("本工具将帮助解决Windows系统下的编码问题")
    print("\n")
    
    # 检查当前目录
    current_dir = os.getcwd()
    print(f"📁 当前目录: {current_dir}")
    
    # 1. 尝试修复编码
    if fix_requirements_encoding():
        # 2. 尝试安装
        if install_requirements():
            print("\n🎉 所有依赖安装完成！")
            return
    
    # 如果修复失败，创建简化版
    print("\n🔄 尝试替代方案...")
    simple_file = create_simple_requirements()
    
    # 安装简化版
    try:
        import subprocess
        
        result = subprocess.run([
            sys.executable, "-m", "pip", "install", "-r", simple_file
        ], capture_output=True, text=True, encoding='gbk')
        
        if result.returncode == 0:
            print("✅ 简化版依赖包安装成功！")
            print("💡 基础功能已可用，如需完整功能请手动安装其他包")
        else:
            print("❌ 简化版安装失败")
            print("💡 建议手动安装核心包:")
            print("   pip install numpy torch transformers Pillow soundfile")
            
    except Exception as e:
        print(f"❌ 安装过程中出现错误: {e}")
        print("💡 建议手动安装核心包:")
        print("   pip install numpy torch transformers Pillow soundfile")

if __name__ == "__main__":
    main()