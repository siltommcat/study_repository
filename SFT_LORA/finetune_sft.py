#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LLM模型微调示例脚本
适用于16G显存的4060Ti显卡
使用LoRA技术进行高效微调
"""

import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, AutoConfig
from datasets import Dataset
from trl import SFTTrainer
from peft import LoraConfig, get_peft_model

# 配置参数
class Config:
    # 模型配置
    # 使用更小的中文模型，更适合4060Ti 16G显存
    # MODEL_NAME = "meta-llama/Llama-3-8B-Instruct"  # 太大，不适合16G显存
    # MODEL_NAME = "THUDM/chatglm3-6b-int4"  # 量化版本，更节省显存
    MODEL_NAME = "Qwen/Qwen1.5-1.8B-Chat"  # 更小的模型，更适合16G显存
    USE_MOCK_MODEL = False  # 设置为False使用真实模型，现在网络连接正常
    
    # 数据集配置
    DATASET_PATH = "SFT_LORA/input_data/simple_chat_dataset.json"
    
    # 训练配置
    OUTPUT_DIR = "./output"
    BATCH_SIZE = 2  # 小批量以节省显存
    EPOCHS = 3
    LEARNING_RATE = 2e-4
    MAX_SEQ_LENGTH = 512  # 最大序列长度
    
    # LoRA配置
    LORA_R = 16
    LORA_ALPHA = 32
    LORA_DROPOUT = 0.05
    
    # 显存优化配置
    USE_4BIT_QUANTIZATION = False  # chatglm3-6b-int4本身已是量化模型，不需要再量化
    # 注意：如果使用已量化的模型（如*int4, *int8结尾的模型），可以设置为False

def load_and_preprocess_dataset(dataset_path):
    """加载并预处理数据集"""
    print(f"加载数据集: {dataset_path}")
    
    # 读取JSON文件
    with open(dataset_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 转换为Hugging Face数据集格式
    dataset = Dataset.from_list(data)
    
    # 打印数据集信息
    print(f"数据集包含 {len(dataset)} 条样本")
    print("数据集示例:")
    for i in range(min(2, len(dataset))):
        print(f"  样本 {i+1}:")
        print(f"    指令: {dataset[i]['instruction']}")
        print(f"    输入: {dataset[i]['input']}")
        print(f"    输出: {dataset[i]['output']}")
    
    return dataset

def prepare_model_and_tokenizer():
    """准备模型和分词器"""
    if Config.USE_MOCK_MODEL:
        print("使用模拟模型进行测试，尝试下载小型分词器...")
        # 尝试下载一个小型的中文分词器
        try:
            print("尝试下载bert-base-chinese分词器...")
            tokenizer = AutoTokenizer.from_pretrained("bert-base-chinese")
            print("成功下载bert-base-chinese分词器")
        except Exception as e:
            print(f"无法下载分词器: {e}，将创建简单分词器")
            # 如果无法下载，创建一个非常简单的分词器
            from transformers import PreTrainedTokenizerFast
            import tempfile
            
            # 创建一个简单的词表
            vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "[MASK]": 4}
            # 添加一些常用中文词
            common_chars = "你好我是在这有个人们可以学习编程模型微调"
            for char in common_chars:
                if char not in vocab:
                    vocab[char] = len(vocab)
            
            # 保存临时词表文件
            with tempfile.NamedTemporaryFile(mode='w', delete=False, encoding='utf-8') as f:
                for token, idx in vocab.items():
                    f.write(f"{token}\t{idx}\n")
                vocab_path = f.name
            
            # 创建简单分词器
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_file=vocab_path,
                padding_side='right',
                truncation_side='right',
                max_length=128,
                pad_token="[PAD]",
                unk_token="[UNK]",
                cls_token="[CLS]",
                sep_token="[SEP]",
                mask_token="[MASK]"
            )
            os.unlink(vocab_path)
            print("已创建简单分词器")
        
        # 创建一个非常小的模拟模型
        from transformers import BertConfig, BertLMHeadModel
        
        # 创建一个极小的配置
        config = BertConfig(
            vocab_size=tokenizer.vocab_size,
            hidden_size=128,  # 非常小的隐藏层
            num_hidden_layers=2,  # 只有2层
            num_attention_heads=2,
            intermediate_size=512,
            max_position_embeddings=128
        )
        
        # 创建模型
        model = BertLMHeadModel(config)
        print("已创建模拟模型 (极小版本用于测试)")
    else:
        print(f"准备模型: {Config.MODEL_NAME}")
        
        # 加载分词器
        tokenizer = AutoTokenizer.from_pretrained(Config.MODEL_NAME)
        # 设置最大序列长度
        tokenizer.model_max_length = Config.MAX_SEQ_LENGTH
        
        # 加载模型
        if Config.USE_4BIT_QUANTIZATION:
            # 使用4位量化以节省显存
            model = AutoModelForCausalLM.from_pretrained(
                Config.MODEL_NAME,
                torch_dtype=torch.float16,
                device_map="auto",
                load_in_4bit=True
            )
        else:
            # 不使用量化
            model = AutoModelForCausalLM.from_pretrained(
                Config.MODEL_NAME,
                torch_dtype=torch.float16,
                device_map="auto"
            )
    
    # 配置LoRA
    if Config.USE_MOCK_MODEL:
        # 对于BERT模型，使用正确的层名称
        lora_config = LoraConfig(
            r=Config.LORA_R,
            lora_alpha=Config.LORA_ALPHA,
            lora_dropout=Config.LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["self.query", "self.key", "self.value", "self.output.dense"]
        )
    else:
        # 对于实际模型，使用标准名称
        lora_config = LoraConfig(
            r=Config.LORA_R,
            lora_alpha=Config.LORA_ALPHA,
            lora_dropout=Config.LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
        )
    
    # 应用LoRA
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    return model, tokenizer

def formatting_func(example, tokenizer):
    """格式化样本为模型输入格式"""
    # 构建指令
    instruction = example["instruction"]
    if example["input"]:
        instruction += "\n" + example["input"]
    
    # 对于模拟模型，使用简单的格式
    if Config.USE_MOCK_MODEL:
        # 简单格式，适合测试
        formatted = f"[CLS]{instruction}[SEP]{example['output']}[SEP]"
    else:
        # 根据不同模型使用不同的模板
        if "llama" in Config.MODEL_NAME.lower():
            # Llama模型的ChatML格式
            messages = [
                {"role": "system", "content": "你是一个有用的助手。"},
                {"role": "user", "content": instruction},
                {"role": "assistant", "content": example["output"]}
            ]
            formatted = tokenizer.apply_chat_template(messages, tokenize=False)
        
        elif "chatglm" in Config.MODEL_NAME.lower():
            # ChatGLM格式
            formatted = f"<s>问：{instruction}\n答：{example['output']}</s>"
        
        elif "qwen" in Config.MODEL_NAME.lower():
            # Qwen模型格式
            formatted = f"<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n{example['output']}<|im_end|>"
    
    return formatted

def train_model():
    """训练模型的主函数"""
    print("开始SFT微调训练...")
    
    # 加载数据集
    dataset = load_and_preprocess_dataset(Config.DATASET_PATH)
    
    # 准备模型和分词器
    model, tokenizer = prepare_model_and_tokenizer()
    
    # 配置训练参数
    training_args = TrainingArguments(
        output_dir=Config.OUTPUT_DIR,
        per_device_train_batch_size=Config.BATCH_SIZE,
        num_train_epochs=Config.EPOCHS,
        learning_rate=Config.LEARNING_RATE,
        logging_steps=10,
        save_steps=100,
        eval_steps=100,
        warmup_steps=100,
        fp16=True,  # 使用混合精度训练节省显存
        gradient_accumulation_steps=4,  # 梯度累积
        dataloader_pin_memory=False,  # 禁用pin_memory以节省显存
        remove_unused_columns=False,
        report_to=[]  # 禁用wandb等报告工具
    )
    
    # 创建SFT训练器
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        peft_config=None,  # 已经在prepare_model_and_tokenizer中应用了LoRA
        formatting_func=lambda example: formatting_func(example, tokenizer)
    )
    
    # 开始训练
    print("开始训练...")
    trainer.train()
    
    # 保存最终模型
    trainer.save_model()
    print(f"训练完成！模型已保存到: {Config.OUTPUT_DIR}")

if __name__ == "__main__":
    train_model()