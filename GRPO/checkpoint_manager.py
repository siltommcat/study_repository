#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
暂存检查点管理器
用于管理GRPO训练中的暂存检查点
"""

import os
import json
import argparse
import glob
from datetime import datetime

def list_checkpoints(output_dir):
    """列出所有可用的检查点"""
    temp_checkpoint_dir = os.path.join(output_dir, "temp_checkpoints")
    
    if not os.path.exists(temp_checkpoint_dir):
        print(f"❌ 暂存检查点目录不存在: {temp_checkpoint_dir}")
        return
    
    print(f"📁 检查点目录: {temp_checkpoint_dir}")
    print("=" * 60)
    
    checkpoints = []
    
    # 查找所有检查点
    for item in os.listdir(temp_checkpoint_dir):
        checkpoint_path = os.path.join(temp_checkpoint_dir, item)
        if os.path.isdir(checkpoint_path):
            # 检查是否包含必要的文件
            required_files = ["adapter_config.json", "adapter_model.safetensors"]
            has_required = all(os.path.exists(os.path.join(checkpoint_path, f)) for f in required_files)
            
            if has_required:
                # 获取修改时间
                mtime = os.path.getmtime(checkpoint_path)
                mtime_str = datetime.fromtimestamp(mtime).strftime('%Y-%m-%d %H:%M:%S')
                
                checkpoints.append({
                    'name': item,
                    'path': checkpoint_path,
                    'modified': mtime_str,
                    'size': get_folder_size(checkpoint_path)
                })
    
    if not checkpoints:
        print("❌ 未找到有效的检查点")
        return
    
    # 按修改时间排序
    checkpoints.sort(key=lambda x: x['modified'], reverse=True)
    
    print("📋 可用检查点:")
    for i, checkpoint in enumerate(checkpoints, 1):
        print(f"{i}. {checkpoint['name']}")
        print(f"   路径: {checkpoint['path']}")
        print(f"   修改时间: {checkpoint['modified']}")
        print(f"   大小: {checkpoint['size']:.2f} MB")
        print()
    
    return checkpoints

def get_folder_size(folder_path):
    """计算文件夹大小（MB）"""
    total_size = 0
    for dirpath, dirnames, filenames in os.walk(folder_path):
        for filename in filenames:
            filepath = os.path.join(dirpath, filename)
            total_size += os.path.getsize(filepath)
    return total_size / (1024 * 1024)  # 转换为MB

def delete_checkpoint(checkpoint_path):
    """删除指定的检查点"""
    if not os.path.exists(checkpoint_path):
        print(f"❌ 检查点不存在: {checkpoint_path}")
        return False
    
    try:
        import shutil
        shutil.rmtree(checkpoint_path)
        print(f"✅ 已删除检查点: {checkpoint_path}")
        return True
    except Exception as e:
        print(f"❌ 删除检查点时出错: {e}")
        return False

def cleanup_old_checkpoints(output_dir, keep_count=5):
    """清理旧的检查点，只保留最新的几个"""
    checkpoints = list_checkpoints(output_dir)
    if not checkpoints:
        return
    
    if len(checkpoints) <= keep_count:
        print(f"📊 当前有 {len(checkpoints)} 个检查点，无需清理")
        return
    
    print(f"🧹 清理检查点，保留最新的 {keep_count} 个...")
    
    # 按修改时间排序，删除最旧的
    checkpoints.sort(key=lambda x: x['modified'])
    
    deleted_count = 0
    for i in range(len(checkpoints) - keep_count):
        if delete_checkpoint(checkpoints[i]['path']):
            deleted_count += 1
    
    print(f"✅ 已清理 {deleted_count} 个旧检查点")

def get_latest_checkpoint(output_dir):
    """获取最新的检查点"""
    checkpoints = list_checkpoints(output_dir)
    if not checkpoints:
        return None
    
    return checkpoints[0]['path']

def create_resume_command(output_dir, mode="standard"):
    """创建恢复训练的命令"""
    latest_checkpoint = get_latest_checkpoint(output_dir)
    
    if not latest_checkpoint:
        print("❌ 未找到可用的检查点")
        return
    
    command = f"python unified_train.py --mode {mode} --resume-from {latest_checkpoint}"
    
    print("📋 恢复训练命令:")
    print(f"   {command}")
    print("\n💡 使用方法:")
    print(f"   1. 复制上面的命令")
    print(f"   2. 在终端中执行")
    print(f"   3. 训练将从检查点 {latest_checkpoint} 恢复")
    
    return command

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="暂存检查点管理器")
    parser.add_argument("--output-dir", default="./grpo_output", 
                       help="训练输出目录")
    parser.add_argument("--action", choices=['list', 'cleanup', 'latest', 'resume'], 
                       default='list', help="执行的操作")
    parser.add_argument("--keep-count", type=int, default=5, 
                       help="清理时保留的检查点数量")
    parser.add_argument("--mode", default="standard", 
                       help="恢复训练时的模式")
    
    args = parser.parse_args()
    
    print("🚀 GRPO暂存检查点管理器")
    print("=" * 60)
    
    if args.action == 'list':
        list_checkpoints(args.output_dir)
    elif args.action == 'cleanup':
        cleanup_old_checkpoints(args.output_dir, args.keep_count)
    elif args.action == 'latest':
        latest = get_latest_checkpoint(args.output_dir)
        if latest:
            print(f"📅 最新检查点: {latest}")
    elif args.action == 'resume':
        create_resume_command(args.output_dir, args.mode)

if __name__ == "__main__":
    main()