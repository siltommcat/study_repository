# train_with_expanded_data.py
import json
from finetune_grpo import Config, train_model_with_grpo, prepare_model_and_tokenizer, load_and_preprocess_dataset

def main():
    # 加载扩展数据集
    with open('./input_data/expanded_dataset_1000.json', 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    
    print(f"数据集大小: {len(dataset)} 条")
    
    # 配置训练参数
    config = Config()
    config.dataset_path = './input_data/expanded_dataset_1000.json'
    config.num_train_epochs = 10  # 增加训练轮数
    config.learning_rate = 3e-5   # 调整学习率
    config.output_dir = './grpo_output_medium'
    
    # 准备模型和分词器
    print("准备模型和分词器...")
    model, tokenizer = prepare_model_and_tokenizer()
    
    # 加载和预处理数据集
    print("加载和预处理数据集...")
    dataset = load_and_preprocess_dataset(config.dataset_path)
    
    # 开始训练
    print("开始使用扩展数据集进行训练...")
    train_model_with_grpo(model, tokenizer, dataset)
    
    print("训练完成！")

if __name__ == "__main__":
    main()
