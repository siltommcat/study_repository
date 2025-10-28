# train_large_dataset_10000.py
import json
from finetune_grpo import Config, train_model_with_grpo, test_model, prepare_model_and_tokenizer, load_and_preprocess_dataset

def main():
    # 加载大规模数据集
    with open('./input_data/large_dataset_10000.json', 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    
    print(f"数据集大小: {len(dataset)} 条")
    
    # 配置训练参数
    config = Config()
    config.dataset_path = './input_data/large_dataset_10000.json'
    config.num_train_epochs = 15  # 增加训练轮数
    config.learning_rate = 2e-5   # 调整学习率
    config.batch_size = 8         # 调整批次大小
    config.max_length = 512       # 增加最大长度
    
    # 准备模型和分词器
    model, tokenizer = prepare_model_and_tokenizer()
    
    # 加载并预处理数据集
    dataset = load_and_preprocess_dataset(config.dataset_path)
    
    # 开始训练
    print("开始使用大规模数据集进行训练...")
    trainer = train_model_with_grpo(model, tokenizer, dataset)
    
    # 测试模型
    print("训练完成，开始测试模型...")
    test_model(config)

if __name__ == "__main__":
    main()
