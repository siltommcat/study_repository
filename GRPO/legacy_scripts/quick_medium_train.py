
import json
from finetune_grpo import Config, train_model_with_grpo, prepare_model_and_tokenizer, load_and_preprocess_dataset

# 修改配置为快速训练
config = Config()
config.dataset_path = './input_data/expanded_dataset_1000.json'
config.num_train_epochs = 2  # 减少训练轮数
config.batch_size = 4        # 调整批次大小
config.output_dir = './grpo_output_medium'

# 准备模型和数据集
model, tokenizer = prepare_model_and_tokenizer()
dataset = load_and_preprocess_dataset(config.dataset_path)

# 开始训练
train_model_with_grpo(model, tokenizer, dataset)
print("中等规模模型训练完成！")
