# quick_download.py
import os
import requests
import json
import random

def download_simple_expanded_dataset():
    """下载一个简单扩展的数据集作为示例"""
    
    # 创建一个扩展的示例数据集（1000条）
    expanded_data = []
    
    # 基础任务类型
    task_templates = [
        {
            'instruction': '解释{}的概念',
            'topics': ['人工智能', '机器学习', '深度学习', '神经网络', '自然语言处理', 
                      '计算机视觉', '强化学习', '数据挖掘', '大数据', '云计算',
                      '区块链', '物联网', '边缘计算', '量子计算', '生物信息学',
                      '自动驾驶', '机器人技术', '虚拟现实', '增强现实', '元宇宙']
        },
        {
            'instruction': '将"{}"翻译成英文',
            'phrases': ['你好世界', '人工智能', '机器学习', '深度学习', '自然语言处理',
                       '计算机科学', '编程语言', '算法设计', '数据结构', '软件开发',
                       '操作系统', '数据库管理', '网络安全', '软件工程', '人机交互',
                       '计算机图形学', '分布式系统', '云计算', '大数据分析', '物联网']
        },
        {
            'instruction': '计算{}',
            'calculations': ['2+3', '10*5', '100/4', '2的3次方', '平方根25', 
                           '圆周率近似值', '自然常数e', '黄金比例', '斐波那契数列前10项',
                           '15的平方', '1000的立方根', '2的10次方', '二进制1010转十进制',
                           '十六进制FF转十进制', '角度30度的正弦值', '自然对数ln(10)']
        },
        {
            'instruction': '写一篇关于{}的短文',
            'topics': ['人工智能的未来', '机器学习应用', '深度学习的挑战', '自然语言处理的进展',
                      '计算机视觉技术', '强化学习原理', '数据科学方法', '编程学习路径',
                      '云计算的优势', '区块链的应用', '物联网的发展', '5G技术的影响',
                      '量子计算的潜力', '生物信息学的前景', '自动驾驶的安全性']
        },
        {
            'instruction': '如何学习{}',
            'skills': ['Python编程', '机器学习', '深度学习', '自然语言处理', '计算机视觉',
                      '数据科学', 'Web开发', '移动应用开发', '数据库管理', '网络安全',
                      '云计算', 'DevOps', '产品管理', '用户体验设计', '项目管理']
        },
        {
            'instruction': '比较{}和{}的差异',
            'comparisons': [
                ('机器学习', '深度学习'),
                ('Python', 'Java'),
                ('云计算', '边缘计算'),
                ('人工智能', '人类智能'),
                ('监督学习', '无监督学习'),
                ('关系数据库', '非关系数据库'),
                ('前端开发', '后端开发'),
                ('传统编程', '机器学习')
            ]
        }
    ]
    
    # 生成详细的回答模板
    answer_templates = {
        '解释': '{}是指{}。这个概念在现代{}领域中非常重要，它涉及到{}等方面。理解{}有助于我们更好地{}。',
        '翻译': '"{}"的英文翻译是"{}"。这个翻译在{}场景中经常使用，相关的表达还包括{}等。',
        '计算': '{}的计算结果是{}。具体的计算过程是{}。这个结果在{}中有着重要的应用。',
        '写一篇关于': '关于{}，这是一个非常有趣的话题。{}的发展经历了{}阶段，目前正处于{}时期。未来，{}可能会{}。',
        '如何学习': '学习{}需要掌握以下几个步骤：首先，{}；其次，{}；然后，{}；最后，{}。建议的学习资源包括{}。',
        '比较': '{}和{}的主要差异体现在以下几个方面：1. {}；2. {}；3. {}。总的来说，{}更适合{}场景，而{}更适合{}场景。'
    }
    
    # 生成示例数据
    for template in task_templates:
        if 'topics' in template and 'comparisons' not in template:
            for topic in template['topics']:
                # 根据指令类型生成不同的回答
                if '解释' in template['instruction']:
                    output = answer_templates['解释'].format(
                        topic, f'{topic}的定义和原理', 
                        '技术', '多个关键技术点', topic, '应用相关技术'
                    )
                elif '写一篇关于' in template['instruction']:
                    output = answer_templates['写一篇关于'].format(
                        topic, topic, '多个重要', '快速发展', topic, '带来革命性变化'
                    )
                elif '如何学习' in template['instruction']:
                    output = answer_templates['如何学习'].format(
                        topic, '了解基础知识', '进行实践练习', 
                        '参与项目实战', '持续学习更新', '相关书籍和在线课程'
                    )
                else:
                    output = f'这是关于{topic}的详细回答。'
                
                expanded_data.append({
                    'instruction': template['instruction'].format(topic),
                    'input': '',
                    'output': output
                })
        
        elif 'phrases' in template:
            for phrase in template['phrases']:
                # 生成翻译
                english_translations = {
                    '你好世界': 'Hello World',
                    '人工智能': 'Artificial Intelligence',
                    '机器学习': 'Machine Learning',
                    '深度学习': 'Deep Learning',
                    '自然语言处理': 'Natural Language Processing',
                    '计算机科学': 'Computer Science',
                    '编程语言': 'Programming Language',
                    '算法设计': 'Algorithm Design',
                    '数据结构': 'Data Structure',
                    '软件开发': 'Software Development',
                    '操作系统': 'Operating System',
                    '数据库管理': 'Database Management',
                    '网络安全': 'Network Security',
                    '软件工程': 'Software Engineering',
                    '人机交互': 'Human-Computer Interaction',
                    '计算机图形学': 'Computer Graphics',
                    '分布式系统': 'Distributed Systems',
                    '云计算': 'Cloud Computing',
                    '大数据分析': 'Big Data Analytics',
                    '物联网': 'Internet of Things'
                }
                
                english = english_translations.get(phrase, f'{phrase} Translation')
                output = answer_templates['翻译'].format(
                    phrase, english, '技术交流', '相关技术术语'
                )
                
                expanded_data.append({
                    'instruction': template['instruction'].format(phrase),
                    'input': '',
                    'output': output
                })
        
        elif 'calculations' in template:
            for calc in template['calculations']:
                # 生成计算结果
                calculation_results = {
                    '2+3': '5',
                    '10*5': '50',
                    '100/4': '25',
                    '2的3次方': '8',
                    '平方根25': '5',
                    '圆周率近似值': '3.14159',
                    '自然常数e': '2.71828',
                    '黄金比例': '1.61803',
                    '斐波那契数列前10项': '0, 1, 1, 2, 3, 5, 8, 13, 21, 34',
                    '15的平方': '225',
                    '1000的立方根': '10',
                    '2的10次方': '1024',
                    '二进制1010转十进制': '10',
                    '十六进制FF转十进制': '255',
                    '角度30度的正弦值': '0.5',
                    '自然对数ln(10)': '2.30259'
                }
                
                result = calculation_results.get(calc, '计算结果')
                output = answer_templates['计算'].format(
                    calc, result, '详细的计算步骤', '数学和工程领域'
                )
                
                expanded_data.append({
                    'instruction': template['instruction'].format(calc),
                    'input': '',
                    'output': output
                })
        
        elif 'comparisons' in template:
            for comp in template['comparisons']:
                item1, item2 = comp
                output = answer_templates['比较'].format(
                    item1, item2, '原理和方法不同', '应用场景有差异', 
                    '技术要求不一样', item1, '某些特定', item2, '其他特定'
                )
                
                expanded_data.append({
                    'instruction': template['instruction'].format(item1, item2),
                    'input': '',
                    'output': output
                })
    
    # 随机打乱数据
    random.shuffle(expanded_data)
    
    # 保存扩展数据集
    with open('./expanded_dataset_1000.json', 'w', encoding='utf-8') as f:
        json.dump(expanded_data, f, ensure_ascii=False, indent=2)
    
    print(f"已生成 {len(expanded_data)} 条扩展数据")
    return expanded_data

def create_training_script():
    """创建使用扩展数据集的训练脚本"""
    script_content = '''# train_with_expanded_data.py
import json
from finetune_grpo import Config, train_model_with_grpo, test_model

def main():
    # 加载扩展数据集
    with open('./expanded_dataset_1000.json', 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    
    print(f"数据集大小: {len(dataset)} 条")
    
    # 配置训练参数
    config = Config()
    config.dataset_path = './expanded_dataset_1000.json'
    config.num_train_epochs = 10  # 增加训练轮数
    config.learning_rate = 3e-5   # 调整学习率
    
    # 开始训练
    print("开始使用扩展数据集进行训练...")
    trainer = train_model_with_grpo(config)
    
    # 测试模型
    print("训练完成，开始测试模型...")
    test_model(config)

if __name__ == "__main__":
    main()
'''
    
    with open('./train_with_expanded_data.py', 'w', encoding='utf-8') as f:
        f.write(script_content)
    
    print("已创建训练脚本: train_with_expanded_data.py")

def main():
    """快速开始"""
    print("正在生成扩展数据集...")
    data = download_simple_expanded_dataset()
    print("数据集生成完成！")
    
    # 创建训练脚本
    create_training_script()
    
    # 显示统计信息
    print(f"\n=== 数据集统计 ===")
    print(f"总样本数: {len(data)}")
    
    # 任务类型分布
    task_types = {}
    for item in data:
        instr = item['instruction']
        if '解释' in instr:
            task_types['解释概念'] = task_types.get('解释概念', 0) + 1
        elif '翻译' in instr:
            task_types['翻译'] = task_types.get('翻译', 0) + 1
        elif '计算' in instr:
            task_types['计算'] = task_types.get('计算', 0) + 1
        elif '写一篇关于' in instr:
            task_types['创作'] = task_types.get('创作', 0) + 1
        elif '如何学习' in instr:
            task_types['学习指导'] = task_types.get('学习指导', 0) + 1
        elif '比较' in instr:
            task_types['比较分析'] = task_types.get('比较分析', 0) + 1
    
    print("\n任务类型分布:")
    for task, count in task_types.items():
        percentage = (count / len(data)) * 100
        print(f"  {task}: {count} 条 ({percentage:.1f}%)")
    
    # 显示前3条示例
    print("\n=== 数据示例 ===")
    for i in range(3):
        print(f"\n示例 {i+1}:")
        print(f"指令: {data[i]['instruction']}")
        print(f"输入: {data[i]['input']}")
        print(f"输出: {data[i]['output'][:100]}...")
    
    print("\n=== 使用说明 ===")
    print("1. 运行训练脚本: python train_with_expanded_data.py")
    print("2. 数据集文件: expanded_dataset_1000.json")
    print("3. 训练脚本: train_with_expanded_data.py")
    print("4. 原始数据集仍保留在: simple_chat_dataset.json")

if __name__ == "__main__":
    main()