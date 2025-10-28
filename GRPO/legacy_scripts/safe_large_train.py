# safe_large_train.py - 安全的大规模训练脚本
import os
import sys
from finetune_grpo import Config, train_model_with_grpo, prepare_model_and_tokenizer, load_and_preprocess_dataset

def main():
    print("=== 安全的大规模训练 ===")
    print("优化配置以减少资源消耗...")
    
    # 优化配置
    config = Config()
    config.dataset_path = './large_dataset_10000.json'
    config.num_train_epochs = 1  # 减少训练轮数
    config.batch_size = 2         # 减小批次大小
    config.gradient_accumulation_steps = 2  # 梯度累积
    config.learning_rate = 1e-5   # 降低学习率
    config.max_length = 256      # 减小序列长度
    config.output_dir = './grpo_output_large_safe'
    
    print("配置信息:")
    print(f"  数据集: {config.dataset_path}")
    print(f"  训练轮数: {config.num_train_epochs}")
    print(f"  批次大小: {config.batch_size}")
    print(f"  序列长度: {config.max_length}")
    
    try:
        # 准备模型和数据集
        print("准备模型和分词器...")
        model, tokenizer = prepare_model_and_tokenizer()
        
        print("加载和预处理数据集...")
        dataset = load_and_preprocess_dataset(config.dataset_path)
        
        # 使用部分数据进行测试训练
        print("使用前1000条数据进行测试训练...")
        test_dataset = dataset.select(range(min(1000, len(dataset))))
        
        print("开始安全训练...")
        train_model_with_grpo(model, tokenizer, test_dataset)
        
        print("🎉 安全训练完成！")
        
    except Exception as e:
        print(f"训练过程中出现错误: {e}")
        print("建议使用中等规模数据进行训练")

if __name__ == "__main__":
    main()