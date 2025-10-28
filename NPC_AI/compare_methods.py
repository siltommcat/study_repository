#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
对比实验脚本：比较SFT和GRPO两种微调方法的效果
"""

import os
import json
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import Dataset
import matplotlib.pyplot as plt
import seaborn as sns

# 测试问题集
TEST_QUESTIONS = [
    "请简单解释什么是机器学习？",
    "计算：25乘以36等于多少？",
    "如何学习编程？",
    "什么是人工智能？",
    "请解释一下深度学习的基本概念",
    "Python和Java有什么区别？",
    "如何提高编程能力？",
    "什么是神经网络？",
    "请解释一下监督学习和无监督学习的区别",
    "如何开始学习机器学习？"
]

class ModelEvaluator:
    """模型评估器"""
    
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen1.5-1.8B-Chat")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def load_model(self, model_path):
        """加载模型"""
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        return model
    
    def generate_response(self, model, prompt):
        """生成回复"""
        input_text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        
        inputs = self.tokenizer(input_text, return_tensors="pt").to("cuda")
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 提取assistant的回复部分
        if "<|im_start|>assistant" in response:
            assistant_response = response.split("<|im_start|>assistant")[-1].strip()
        else:
            assistant_response = response[len(input_text):] if input_text in response else response
        
        return assistant_response
    
    def evaluate_response(self, prompt, response):
        """评估回复质量"""
        scores = {}
        
        # 1. 长度评分
        scores['length_score'] = min(len(response) / 100, 1.0)
        
        # 2. 相关性评分（基于关键词匹配）
        relevance_keywords = {
            "机器学习": ["学习", "算法", "数据", "模型", "预测"],
            "计算": ["900", "等于", "结果", "乘法"],
            "编程": ["代码", "语言", "学习", "实践", "项目"],
            "人工智能": ["智能", "机器", "学习", "算法", "系统"],
            "深度学习": ["神经网络", "层次", "学习", "特征"],
            "Python": ["Python", "简洁", "易学", "库"],
            "Java": ["Java", "跨平台", "面向对象", "企业级"],
            "神经网络": ["神经元", "连接", "权重", "激活"],
            "监督学习": ["标签", "训练", "预测", "分类"],
            "无监督学习": ["聚类", "模式", "无标签", "发现"]
        }
        
        relevance_score = 0
        for keyword, related_words in relevance_keywords.items():
            if keyword in prompt:
                for word in related_words:
                    if word in response:
                        relevance_score += 0.1
        scores['relevance_score'] = min(relevance_score, 1.0)
        
        # 3. 流畅度评分（基于句子结构）
        fluency_score = 0
        if len(response.split('。')) > 1:  # 有完整句子
            fluency_score += 0.3
        if '，' in response:  # 有逗号分隔
            fluency_score += 0.2
        if len(response) > 20:  # 有一定长度
            fluency_score += 0.3
        if not response.endswith('？'):  # 不是以问号结尾
            fluency_score += 0.2
        scores['fluency_score'] = fluency_score
        
        # 4. 信息量评分
        info_score = min(len(response.split()) / 30, 1.0)
        scores['info_score'] = info_score
        
        # 综合评分
        scores['overall_score'] = (
            scores['length_score'] * 0.2 +
            scores['relevance_score'] * 0.4 +
            scores['fluency_score'] * 0.2 +
            scores['info_score'] * 0.2
        )
        
        return scores

def compare_models():
    """比较SFT和GRPO模型"""
    print("开始比较SFT和GRPO微调方法...")
    
    evaluator = ModelEvaluator()
    
    # 检查模型是否存在
    sft_model_path = "./finetune_output/final_model"
    grpo_model_path = "./grpo_output/final_model"
    
    models_to_test = []
    
    if os.path.exists(sft_model_path):
        print("找到SFT微调模型")
        models_to_test.append(("SFT", sft_model_path))
    else:
        print("警告: SFT模型不存在，请先运行SFT微调")
    
    if os.path.exists(grpo_model_path):
        print("找到GRPO微调模型")
        models_to_test.append(("GRPO", grpo_model_path))
    else:
        print("警告: GRPO模型不存在，请先运行GRPO微调")
    
    if not models_to_test:
        print("没有找到任何微调模型，无法进行比较")
        return
    
    # 加载基础模型作为对比
    print("加载基础模型作为对比...")
    base_model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen1.5-1.8B-Chat",
        torch_dtype=torch.float16,
        device_map="auto"
    )
    models_to_test.insert(0, ("基础模型", None))
    
    # 评估结果存储
    results = {}
    
    for model_name, model_path in models_to_test:
        print(f"\n评估 {model_name} 模型...")
        
        if model_name == "基础模型":
            model = base_model
        else:
            model = evaluator.load_model(model_path)
        
        model_results = []
        
        for i, question in enumerate(TEST_QUESTIONS):
            print(f"  问题 {i+1}: {question}")
            
            try:
                response = evaluator.generate_response(model, question)
                scores = evaluator.evaluate_response(question, response)
                
                model_results.append({
                    'question': question,
                    'response': response,
                    'scores': scores
                })
                
                print(f"    回复: {response[:100]}...")
                print(f"    综合评分: {scores['overall_score']:.3f}")
                
            except Exception as e:
                print(f"    生成回复时出错: {e}")
                model_results.append({
                    'question': question,
                    'response': "生成失败",
                    'scores': {'overall_score': 0}
                })
        
        results[model_name] = model_results
    
    # 分析结果
    analyze_results(results)
    
    # 可视化结果
    visualize_results(results)

def analyze_results(results):
    """分析评估结果"""
    print("\n" + "="*50)
    print("评估结果分析")
    print("="*50)
    
    for model_name, model_results in results.items():
        overall_scores = [r['scores']['overall_score'] for r in model_results]
        avg_score = np.mean(overall_scores)
        std_score = np.std(overall_scores)
        
        print(f"\n{model_name}:")
        print(f"  平均综合评分: {avg_score:.3f} ± {std_score:.3f}")
        print(f"  最高评分: {max(overall_scores):.3f}")
        print(f"  最低评分: {min(overall_scores):.3f}")
        
        # 显示最佳和最差回答
        best_idx = np.argmax(overall_scores)
        worst_idx = np.argmin(overall_scores)
        
        print(f"  最佳回答 (评分: {overall_scores[best_idx]:.3f}):")
        print(f"    问题: {model_results[best_idx]['question']}")
        print(f"    回答: {model_results[best_idx]['response'][:100]}...")
        
        print(f"  最差回答 (评分: {overall_scores[worst_idx]:.3f}):")
        print(f"    问题: {model_results[worst_idx]['question']}")
        print(f"    回答: {model_results[worst_idx]['response'][:100]}...")

def visualize_results(results):
    """可视化评估结果"""
    try:
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False
        
        # 创建图表
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('SFT vs GRPO 微调方法对比', fontsize=16)
        
        # 1. 综合评分对比
        model_names = list(results.keys())
        avg_scores = [np.mean([r['scores']['overall_score'] for r in results[model]]) for model in model_names]
        
        axes[0, 0].bar(model_names, avg_scores, color=['skyblue', 'lightcoral', 'lightgreen'])
        axes[0, 0].set_title('平均综合评分对比')
        axes[0, 0].set_ylabel('评分')
        
        # 2. 各维度评分对比
        score_types = ['length_score', 'relevance_score', 'fluency_score', 'info_score']
        score_labels = ['长度评分', '相关性评分', '流畅度评分', '信息量评分']
        
        for i, score_type in enumerate(score_types):
            scores = [np.mean([r['scores'][score_type] for r in results[model]]) for model in model_names]
            axes[0, 1].bar([f"{model}\n{label}" for model, label in zip(model_names, score_labels)], 
                          scores, alpha=0.7)
        axes[0, 1].set_title('各维度评分对比')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. 评分分布
        all_scores = []
        labels = []
        for model_name, model_results in results.items():
            scores = [r['scores']['overall_score'] for r in model_results]
            all_scores.extend(scores)
            labels.extend([model_name] * len(scores))
        
        import pandas as pd
        df = pd.DataFrame({'模型': labels, '评分': all_scores})
        sns.violinplot(data=df, x='模型', y='评分', ax=axes[1, 0])
        axes[1, 0].set_title('评分分布对比')
        
        # 4. 问题类型分析
        question_types = ['概念解释', '计算问题', '学习方法', '技术对比']
        type_scores = {}
        
        for model_name, model_results in results.items():
            type_scores[model_name] = []
            # 简单的问题类型分类
            for i, result in enumerate(model_results):
                if i < 3:
                    type_scores[model_name].append(('概念解释', result['scores']['overall_score']))
                elif i < 6:
                    type_scores[model_name].append(('计算问题', result['scores']['overall_score']))
                elif i < 8:
                    type_scores[model_name].append(('学习方法', result['scores']['overall_score']))
                else:
                    type_scores[model_name].append(('技术对比', result['scores']['overall_score']))
        
        # 绘制问题类型分析
        type_data = []
        for model_name, scores in type_scores.items():
            for q_type, score in scores:
                type_data.append({'模型': model_name, '问题类型': q_type, '评分': score})
        
        df_type = pd.DataFrame(type_data)
        sns.boxplot(data=df_type, x='问题类型', y='评分', hue='模型', ax=axes[1, 1])
        axes[1, 1].set_title('不同问题类型表现对比')
        
        plt.tight_layout()
        plt.savefig('comparison_results.png', dpi=300, bbox_inches='tight')
        print("\n对比图表已保存为 'comparison_results.png'")
        
    except Exception as e:
        print(f"可视化过程中出错: {e}")
        print("请确保已安装matplotlib和seaborn库: pip install matplotlib seaborn")

def main():
    """主函数"""
    print("SFT vs GRPO 微调方法对比实验")
    print("="*50)
    
    # 检查依赖
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        import pandas as pd
    except ImportError as e:
        print(f"缺少依赖库: {e}")
        print("请安装: pip install matplotlib seaborn pandas")
        return
    
    compare_models()

if __name__ == "__main__":
    main()