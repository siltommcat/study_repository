#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SFT_LORA训练启动脚本
"""

import os
import sys
import json

# 添加父目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def load_config(config_path):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def main():
    print("=== SFT_LORA 训练启动 ===")
    
    # 加载配置
    config_path = os.path.join(os.path.dirname(__file__), "../configs/training_config.json")
    config = load_config(config_path)
    
    print(f"模型: {config['model_name']}")
    print(f"数据集: {config['dataset_path']}")
    print(f"批次大小: {config['batch_size']}")
    print(f"训练轮数: {config['epochs']}")
    
    # 导入并运行训练
    try:
        from finetune_sft import main as train_main
        train_main()
    except ImportError as e:
        print(f"导入错误: {e}")
        print("请确保finetune_sft.py文件存在")
    except Exception as e:
        print(f"训练错误: {e}")

if __name__ == "__main__":
    main()