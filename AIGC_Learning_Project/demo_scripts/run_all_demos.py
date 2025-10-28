#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AIGC学习项目演示脚本
运行所有示例代码，展示文本、图像、音频生成功能
"""

import os
import sys
import time
import subprocess
from pathlib import Path

def safe_print(text):
    """安全打印函数，处理编码问题"""
    try:
        print(text)
    except UnicodeEncodeError:
        # 使用GBK编码并替换无法显示的字符
        print(text.encode('gbk', errors='replace').decode('gbk'))

def setup_environment():
    """设置运行环境"""
    safe_print("[环境设置] 设置运行环境")
    safe_print("=" * 50)
    
    # 创建必要的输出目录
    directories = [
        "output/images",
        "output/audio", 
        "output/text",
        "logs"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        safe_print(f"目录已创建: {directory}")
    
    safe_print("")

def check_dependencies():
    """检查依赖包"""
    safe_print("[依赖检查] 检查依赖包")
    safe_print("=" * 50)
    
    required_packages = [
        "torch",
        "transformers",
        "diffusers",
        "PIL",
        "soundfile",
        "numpy"
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == "PIL":
                import PIL
            else:
                __import__(package)
            safe_print(f"{package} 已安装")
        except ImportError:
            missing_packages.append(package)
            safe_print(f"{package} 未安装")
    
    if missing_packages:
        safe_print(f"\n缺少以下包: {', '.join(missing_packages)}")
        safe_print("建议运行: pip install -r requirements.txt")
        return False
    
    safe_print("\n所有依赖包检查通过")
    return True

def run_text_generation_demo():
    """运行文本生成演示"""
    safe_print("\n[文本生成] 文本生成演示")
    safe_print("=" * 50)
    
    demo_file = "examples/text_generation/basic_text_generation.py"
    
    if os.path.exists(demo_file):
        safe_print("启动文本生成演示...")
        
        try:
            # 运行文本生成脚本
            result = subprocess.run([
                sys.executable, demo_file
            ], capture_output=True, text=True, timeout=300)
            
            if result.returncode == 0:
                safe_print("文本生成演示完成")
                
                # 显示部分输出
                lines = result.stdout.split('\n')
                for line in lines[-10:]:  # 显示最后10行
                    if line.strip():
                        safe_print(f"   {line}")
            else:
                safe_print("文本生成演示失败")
                safe_print(f"错误信息: {result.stderr}")
                
        except subprocess.TimeoutExpired:
            safe_print("文本生成演示超时，跳过...")
        except Exception as e:
            safe_print(f"运行文本生成演示时出错: {e}")
    else:
        safe_print(f"演示文件不存在: {demo_file}")

def run_image_generation_demo():
    """运行图像生成演示"""
    safe_print("[图像生成] 图像生成演示")
    safe_print("=" * 50)
    
    demo_file = "examples/image_generation/basic_image_generation.py"
    
    if os.path.exists(demo_file):
        safe_print("启动图像生成演示...")
        safe_print("注意: 图像生成可能需要较长时间，特别是首次运行需要下载模型")
        
        try:
            # 运行图像生成脚本（设置较长的超时时间）
            result = subprocess.run([
                sys.executable, demo_file
            ], capture_output=True, text=True, timeout=600)  # 10分钟超时
            
            if result.returncode == 0:
                safe_print("图像生成演示完成")
                
                # 显示生成的文件
                image_dir = "output/images"
                if os.path.exists(image_dir):
                    images = list(Path(image_dir).glob("*.png"))
                    if images:
                        safe_print(f"生成了 {len(images)} 张图像:")
                        for img in images[:5]:  # 只显示前5个
                            safe_print(f"   • {img.name}")
                        if len(images) > 5:
                            safe_print(f"   ... 还有 {len(images)-5} 张图像")
            else:
                safe_print("图像生成演示失败")
                # 显示错误信息但不暴露太多细节
                error_lines = result.stderr.split('\n')
                for line in error_lines[-3:]:
                    if line.strip():
                        safe_print(f"   错误: {line}")
                
        except subprocess.TimeoutExpired:
            safe_print("图像生成演示超时，跳过...")
        except Exception as e:
            safe_print(f"运行图像生成演示时出错: {e}")
    else:
        safe_print("图像生成演示文件不存在")
    
    safe_print("")

def run_audio_generation_demo():
    """运行音频生成演示"""
    safe_print("[音频生成] 音频生成演示")
    safe_print("=" * 50)
    
    demo_file = "examples/audio_generation/basic_audio_generation.py"
    
    if os.path.exists(demo_file):
        safe_print("启动音频生成演示...")
        
        try:
            # 运行音频生成脚本
            result = subprocess.run([
                sys.executable, demo_file
            ], capture_output=True, text=True, timeout=300)
            
            if result.returncode == 0:
                safe_print("音频生成演示完成")
                
                # 显示生成的文件
                audio_dir = "output/audio"
                if os.path.exists(audio_dir):
                    audio_files = list(Path(audio_dir).glob("*.wav"))
                    if audio_files:
                        safe_print(f"生成了 {len(audio_files)} 个音频文件:")
                        for audio in audio_files[:5]:
                            safe_print(f"   • {audio.name}")
                        if len(audio_files) > 5:
                            safe_print(f"   ... 还有 {len(audio_files)-5} 个音频文件")
            else:
                safe_print("音频生成演示失败")
                
        except subprocess.TimeoutExpired:
            safe_print("音频生成演示超时，跳过...")
        except Exception as e:
            safe_print(f"运行音频生成演示时出错: {e}")
    else:
        safe_print("音频生成演示文件不存在")
    
    safe_print("")

def generate_summary_report():
    """生成演示总结报告"""
    safe_print("[总结报告] 演示总结报告")
    safe_print("=" * 50)
    
    # 统计生成的文件
    text_files = list(Path("output/text").glob("*.*")) if Path("output/text").exists() else []
    image_files = list(Path("output/images").glob("*.*")) if Path("output/images").exists() else []
    audio_files = list(Path("output/audio").glob("*.*")) if Path("output/audio").exists() else []
    
    safe_print(f"文本文件: {len(text_files)} 个")
    safe_print(f"图像文件: {len(image_files)} 个")
    safe_print(f"音频文件: {len(audio_files)} 个")
    
    total_files = len(text_files) + len(image_files) + len(audio_files)
    safe_print(f"总计: {total_files} 个生成文件")
    
    # 显示学习路径建议
    safe_print("\n下一步学习建议:")
    safe_print("1. 阅读 tutorials/ 目录中的教程文档")
    safe_print("2. 修改示例代码中的参数进行实验")
    safe_print("3. 尝试创建自己的AIGC项目")
    safe_print("4. 参与开源社区和讨论")
    
    # 显示项目结构
    safe_print("\n项目结构概览:")
    project_structure = """
AIGC_Learning_Project/
├── examples/           # 示例代码
│   ├── text_generation/
│   ├── image_generation/
│   └── audio_generation/
├── tutorials/          # 教程文档
├── demo_scripts/       # 演示脚本
├── output/            # 生成文件输出
└── requirements.txt   # 依赖配置
"""
    safe_print(project_structure)

def main():
    """主函数"""
    safe_print("[演示脚本] AIGC学习项目演示脚本")
    safe_print("=" * 50)
    safe_print("本脚本将运行所有AIGC生成示例，展示文本、图像、音频生成功能")
    safe_print("")
    
    # 记录开始时间
    start_time = time.time()
    
    try:
        # 1. 设置环境
        setup_environment()
        
        # 2. 检查依赖
        if not check_dependencies():
            safe_print("依赖检查失败，部分演示可能无法运行")
            safe_print("建议先运行: pip install -r requirements.txt")
            
            # 询问是否继续
            response = input("是否继续运行演示？(y/n): ").lower().strip()
            if response not in ['y', 'yes']:
                safe_print("演示已取消")
                return
        
        # 3. 运行文本生成演示
        run_text_generation_demo()
        
        # 4. 运行图像生成演示
        run_image_generation_demo()
        
        # 5. 运行音频生成演示
        run_audio_generation_demo()
        
        # 6. 生成总结报告
        generate_summary_report()
        
        # 计算总耗时
        total_time = time.time() - start_time
        safe_print(f"\n总运行时间: {total_time:.2f} 秒")
        
        safe_print("\n所有演示运行完成！")
        safe_print("提示: 生成的文本、图像、音频文件保存在 output/ 目录中")
        
    except KeyboardInterrupt:
        safe_print("\n演示被用户中断")
    except Exception as e:
        safe_print(f"\n演示运行过程中发生错误: {e}")
        safe_print("建议检查错误信息并确保所有依赖包已正确安装")

def quick_demo():
    """快速演示模式（只运行基础功能）"""
    safe_print("[快速演示] 快速演示模式")
    safe_print("=" * 50)
    
    # 只运行文本生成演示
    setup_environment()
    
    if check_dependencies():
        run_text_generation_demo()
        generate_summary_report()
    else:
        safe_print("依赖检查失败，无法运行快速演示")

def tutorial_mode():
    """教程模式（显示教程文档）"""
    safe_print("[教程模式] 教程模式")
    safe_print("=" * 50)
    
    tutorial_files = [
        "tutorials/01_basic_concepts.md",
        "tutorials/02_text_generation_techniques.md", 
        "tutorials/03_image_generation_techniques.md",
        "tutorials/04_audio_generation_techniques.md"
    ]
    
    available_tutorials = []
    
    for tutorial in tutorial_files:
        if os.path.exists(tutorial):
            available_tutorials.append(tutorial)
            safe_print(f"{tutorial}")
        else:
            safe_print(f"{tutorial} (文件不存在)")
    
    if available_tutorials:
        safe_print(f"\n共有 {len(available_tutorials)} 个教程文档可用")
        safe_print("使用文本编辑器打开这些文件进行学习")
    else:
        safe_print("没有找到可用的教程文档")

if __name__ == "__main__":
    # 解析命令行参数
    if len(sys.argv) > 1:
        mode = sys.argv[1].lower()
        
        if mode == "quick":
            quick_demo()
        elif mode == "tutorial":
            tutorial_mode()
        elif mode == "help":
            safe_print("""
使用方法:
  python run_all_demos.py          # 完整演示模式
  python run_all_demos.py quick    # 快速演示模式（只运行文本生成）
  python run_all_demos.py tutorial  # 教程模式（显示可用教程）
  python run_all_demos.py help      # 显示帮助信息

环境要求:
  • Python 3.8+
  • 安装 requirements.txt 中的依赖包
  • 建议使用GPU以获得更好的性能

注意:
  • 首次运行需要下载模型文件，请确保网络连接
  • 图像和音频生成需要较多计算资源
  • 生成的文件保存在 output/ 目录中
""")
        else:
            safe_print(f"未知模式: {mode}")
            safe_print("使用 'python run_all_demos.py help' 查看帮助")
    else:
        # 默认运行完整演示
        main()