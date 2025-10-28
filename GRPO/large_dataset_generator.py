# large_dataset_generator.py
import json
import random
import os
from datetime import datetime

def generate_large_dataset(num_samples=5000):
    """生成大规模数据集"""
    
    # 扩展的任务模板
    task_templates = [
        # 技术类任务
        {
            'instruction': '解释{}的概念',
            'topics': ['人工智能', '机器学习', '深度学习', '神经网络', '自然语言处理', 
                      '计算机视觉', '强化学习', '数据挖掘', '大数据', '云计算',
                      '区块链', '物联网', '边缘计算', '量子计算', '生物信息学',
                      '自动驾驶', '机器人技术', '虚拟现实', '增强现实', '元宇宙',
                      '分布式系统', '微服务架构', '容器化技术', 'DevOps', 'CI/CD',
                      '敏捷开发', 'Scrum方法', '测试驱动开发', '持续集成', '持续部署']
        },
        {
            'instruction': '如何学习{}',
            'skills': ['Python编程', '机器学习', '深度学习', '自然语言处理', '计算机视觉',
                      '数据科学', 'Web开发', '移动应用开发', '数据库管理', '网络安全',
                      '云计算', 'DevOps', '产品管理', '用户体验设计', '项目管理',
                      'Java编程', 'C++编程', 'JavaScript开发', 'React框架', 'Vue.js',
                      'Node.js', 'Docker容器', 'Kubernetes', 'Git版本控制', 'Linux系统']
        },
        {
            'instruction': '比较{}和{}的差异',
            'comparisons': [
                ('机器学习', '深度学习'), ('Python', 'Java'), ('云计算', '边缘计算'),
                ('人工智能', '人类智能'), ('监督学习', '无监督学习'), ('关系数据库', '非关系数据库'),
                ('前端开发', '后端开发'), ('传统编程', '机器学习'), ('微服务', '单体架构'),
                ('Docker', '虚拟机'), ('React', 'Vue'), ('MySQL', 'PostgreSQL'),
                ('敏捷开发', '瀑布模型'), ('Git', 'SVN'), ('Windows', 'Linux')
            ]
        },
        
        # 学术类任务
        {
            'instruction': '写一篇关于{}的学术论文摘要',
            'topics': ['人工智能伦理', '机器学习公平性', '深度学习优化', '自然语言处理进展',
                      '计算机视觉应用', '强化学习算法', '数据隐私保护', '网络安全技术',
                      '量子计算发展', '生物信息学方法', '自动驾驶安全', '机器人学习',
                      '虚拟现实技术', '增强现实应用', '元宇宙经济']
        },
        {
            'instruction': '分析{}的研究现状',
            'fields': ['人工智能', '机器学习', '深度学习', '自然语言处理', '计算机视觉',
                      '强化学习', '数据科学', '网络安全', '云计算', '区块链',
                      '物联网', '量子计算', '生物信息学', '自动驾驶']
        },
        
        # 实用类任务
        {
            'instruction': '如何解决{}问题',
            'problems': ['代码调试', '性能优化', '内存泄漏', '并发问题', '数据库连接',
                        'API设计', '系统架构', '安全漏洞', '用户体验', '团队协作',
                        '项目延期', '需求变更', '技术选型', '系统迁移']
        },
        {
            'instruction': '编写一个{}的代码示例',
            'examples': ['排序算法', '数据结构', '网络请求', '文件操作', '数据库查询',
                        'API调用', '错误处理', '单元测试', '日志记录', '配置管理']
        },
        
        # 创意类任务
        {
            'instruction': '创作一个关于{}的故事',
            'themes': ['人工智能助手', '未来科技', '太空探索', '虚拟世界', '机器人伙伴',
                      '智能城市', '量子穿越', '生物科技', '网络安全战', '数据革命']
        },
        {
            'instruction': '设计一个{}的系统架构',
            'systems': ['电商平台', '社交网络', '在线教育', '智能家居', '智慧医疗',
                       '金融科技', '物流管理', '内容推荐', '实时聊天', '视频流媒体']
        }
    ]
    
    # 详细的回答模板
    answer_templates = {
        '解释': '{}是指{}。这个概念在现代{}领域中非常重要，它涉及到{}等方面。理解{}有助于我们更好地{}。从技术角度来看，{}主要包含{}等关键技术。',
        '如何学习': '学习{}需要掌握以下几个步骤：首先，{}；其次，{}；然后，{}；最后，{}。建议的学习资源包括{}。实践过程中要注意{}。',
        '比较': '{}和{}的主要差异体现在以下几个方面：1. {}；2. {}；3. {}。总的来说，{}更适合{}场景，而{}更适合{}场景。选择时需要根据{}来决定。',
        '写一篇关于': '关于{}，这是一个非常重要的研究领域。{}的发展经历了{}阶段，目前正处于{}时期。主要的研究方向包括{}。未来，{}可能会{}。',
        '分析': '{}的研究现状可以从以下几个方面分析：技术发展方面，{}；应用场景方面，{}；挑战与机遇方面，{}。当前的研究热点包括{}。',
        '如何解决': '解决{}问题需要采取以下步骤：1. {}；2. {}；3. {}。常见的解决方案包括{}。在实施过程中要注意{}。',
        '编写一个': '以下是一个{}的代码示例：\n```python\n# 代码实现\n{}\n```\n这段代码实现了{}功能，主要特点是{}。',
        '创作一个': '这是一个关于{}的故事：{}。故事中，{}经历了{}，最终{}。这个故事告诉我们{}。',
        '设计一个': '{}的系统架构设计如下：\n1. 前端层：{}\n2. 业务逻辑层：{}\n3. 数据层：{}\n关键技术包括{}。'
    }
    
    # 代码示例模板
    code_examples = {
        '排序算法': 'def bubble_sort(arr):\n    n = len(arr)\n    for i in range(n):\n        for j in range(0, n-i-1):\n            if arr[j] > arr[j+1]:\n                arr[j], arr[j+1] = arr[j+1], arr[j]\n    return arr',
        '数据结构': 'class Node:\n    def __init__(self, data):\n        self.data = data\n        self.next = None\n\nclass LinkedList:\n    def __init__(self):\n        self.head = None',
        '网络请求': 'import requests\n\nresponse = requests.get("https://api.example.com/data")\nif response.status_code == 200:\n    data = response.json()',
        '文件操作': 'with open("file.txt", "r") as f:\n    content = f.read()\n\nwith open("output.txt", "w") as f:\n    f.write("Hello World")',
        '数据库查询': 'import sqlite3\n\nconn = sqlite3.connect("database.db")\ncursor = conn.cursor()\ncursor.execute("SELECT * FROM users WHERE age > ?", (18,))'
    }
    
    dataset = []
    
    # 生成数据
    for i in range(num_samples):
        template = random.choice(task_templates)
        
        if 'topics' in template and 'comparisons' not in template:
            topic = random.choice(template['topics'])
            
            if '解释' in template['instruction']:
                output = answer_templates['解释'].format(
                    topic, f'{topic}的定义、原理和应用', '技术', 
                    '多个关键技术点', topic, '应用相关技术', topic, '核心技术'
                )
            elif '如何学习' in template['instruction']:
                output = answer_templates['如何学习'].format(
                    topic, '建立基础知识体系', '进行实践练习', 
                    '参与实际项目', '持续学习更新', '相关书籍、在线课程和实践项目',
                    '理论与实践相结合'
                )
            elif '写一篇关于' in template['instruction']:
                output = answer_templates['写一篇关于'].format(
                    topic, topic, '多个重要发展', '快速创新', 
                    '核心技术研究', topic, '带来重大突破'
                )
            elif '分析' in template['instruction']:
                output = answer_templates['分析'].format(
                    topic, '技术不断进步', '应用场景日益广泛', 
                    '面临新的挑战和机遇', '前沿技术方向'
                )
            else:
                output = f'这是关于{topic}的详细分析和说明。'
            
            dataset.append({
                'instruction': template['instruction'].format(topic),
                'input': '',
                'output': output
            })
        
        elif 'comparisons' in template:
            comp = random.choice(template['comparisons'])
            item1, item2 = comp
            output = answer_templates['比较'].format(
                item1, item2, '基本原理和方法不同', '适用场景和需求有差异', 
                '技术实现复杂度不一样', item1, '特定业务', item2, '其他业务',
                '具体需求和资源情况'
            )
            
            dataset.append({
                'instruction': template['instruction'].format(item1, item2),
                'input': '',
                'output': output
            })
        
        elif 'skills' in template:
            skill = random.choice(template['skills'])
            output = answer_templates['如何学习'].format(
                skill, '掌握基础概念和语法', '进行实际编码练习',
                '参与项目开发', '学习高级特性和最佳实践',
                '官方文档、教程视频和开源项目', '循序渐进的学习方法'
            )
            
            dataset.append({
                'instruction': template['instruction'].format(skill),
                'input': '',
                'output': output
            })
        
        elif 'problems' in template:
            problem = random.choice(template['problems'])
            output = answer_templates['如何解决'].format(
                problem, '分析问题根源', '设计解决方案', '实施并验证效果',
                '多种技术方法和工具', '监控和优化过程'
            )
            
            dataset.append({
                'instruction': template['instruction'].format(problem),
                'input': '',
                'output': output
            })
        
        elif 'examples' in template:
            example = random.choice(template['examples'])
            code = code_examples.get(example, '# 代码示例')
            output = answer_templates['编写一个'].format(
                example, code, example, '清晰易懂、实用性强'
            )
            
            dataset.append({
                'instruction': template['instruction'].format(example),
                'input': '',
                'output': output
            })
        
        elif 'themes' in template:
            theme = random.choice(template['themes'])
            output = answer_templates['创作一个'].format(
                theme, f'在未来的世界里，{theme}成为了日常生活的一部分',
                '主角', '一系列冒险和挑战', '实现了重要目标',
                '科技与人文的融合具有重要意义'
            )
            
            dataset.append({
                'instruction': template['instruction'].format(theme),
                'input': '',
                'output': output
            })
        
        elif 'systems' in template:
            system = random.choice(template['systems'])
            output = answer_templates['设计一个'].format(
                system, '用户界面和交互层', '业务逻辑处理和服务层',
                '数据存储和管理层', '微服务、容器化和自动化部署'
            )
            
            dataset.append({
                'instruction': template['instruction'].format(system),
                'input': '',
                'output': output
            })
        
        elif 'fields' in template:
            field = random.choice(template['fields'])
            output = answer_templates['分析'].format(
                field, '技术不断创新突破', '应用领域不断扩展',
                '面临新的技术和社会挑战', '前沿研究方向'
            )
            
            dataset.append({
                'instruction': template['instruction'].format(field),
                'input': '',
                'output': output
            })
    
    # 随机打乱数据
    random.shuffle(dataset)
    
    return dataset

def save_dataset(dataset, filename):
    """保存数据集到文件"""
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    
    print(f"数据集已保存到: {filename}")
    print(f"数据集大小: {len(dataset)} 条样本")

def analyze_dataset(dataset):
    """分析数据集统计信息"""
    print("\n=== 数据集分析 ===")
    print(f"总样本数: {len(dataset)}")
    
    # 任务类型分布
    task_types = {}
    for item in dataset:
        instr = item['instruction']
        if '解释' in instr:
            task_types['解释概念'] = task_types.get('解释概念', 0) + 1
        elif '如何学习' in instr:
            task_types['学习指导'] = task_types.get('学习指导', 0) + 1
        elif '比较' in instr:
            task_types['比较分析'] = task_types.get('比较分析', 0) + 1
        elif '写一篇关于' in instr:
            task_types['学术写作'] = task_types.get('学术写作', 0) + 1
        elif '分析' in instr:
            task_types['研究分析'] = task_types.get('研究分析', 0) + 1
        elif '如何解决' in instr:
            task_types['问题解决'] = task_types.get('问题解决', 0) + 1
        elif '编写一个' in instr:
            task_types['代码示例'] = task_types.get('代码示例', 0) + 1
        elif '创作一个' in instr:
            task_types['创意写作'] = task_types.get('创意写作', 0) + 1
        elif '设计一个' in instr:
            task_types['系统设计'] = task_types.get('系统设计', 0) + 1
    
    print("\n任务类型分布:")
    for task, count in task_types.items():
        percentage = (count / len(dataset)) * 100
        print(f"  {task}: {count} 条 ({percentage:.1f}%)")
    
    # 输出长度统计
    instr_lengths = [len(item['instruction']) for item in dataset]
    output_lengths = [len(item['output']) for item in dataset]
    
    print(f"\n指令平均长度: {sum(instr_lengths)/len(instr_lengths):.1f} 字符")
    print(f"输出平均长度: {sum(output_lengths)/len(output_lengths):.1f} 字符")
    print(f"指令最大长度: {max(instr_lengths)} 字符")
    print(f"输出最大长度: {max(output_lengths)} 字符")

def create_training_script(dataset_size):
    """创建训练脚本"""
    script_content = f'''# train_large_dataset.py
import json
from finetune_grpo import Config, train_model_with_grpo, test_model

def main():
    # 加载大规模数据集
    with open('./large_dataset_{dataset_size}.json', 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    
    print(f"数据集大小: {{len(dataset)}} 条")
    
    # 配置训练参数
    config = Config()
    config.dataset_path = './large_dataset_{dataset_size}.json'
    config.num_train_epochs = 15  # 增加训练轮数
    config.learning_rate = 2e-5   # 调整学习率
    config.batch_size = 8         # 调整批次大小
    config.max_length = 512       # 增加最大长度
    
    # 开始训练
    print("开始使用大规模数据集进行训练...")
    trainer = train_model_with_grpo(config)
    
    # 测试模型
    print("训练完成，开始测试模型...")
    test_model(config)

if __name__ == "__main__":
    main()
'''
    
    filename = f'train_large_dataset_{dataset_size}.py'
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(script_content)
    
    print(f"已创建训练脚本: {filename}")

def main():
    """主函数"""
    print("=== 大规模数据集生成器 ===")
    print("1. 生成 1000 条样本")
    print("2. 生成 5000 条样本") 
    print("3. 生成 10000 条样本")
    
    choice = input("请选择数据集大小 (1-3): ").strip()
    
    sizes = {'1': 1000, '2': 5000, '3': 10000}
    size = sizes.get(choice, 1000)
    
    print(f"\n正在生成 {size} 条样本的数据集...")
    
    # 生成数据集
    dataset = generate_large_dataset(size)
    
    # 保存数据集
    filename = f'large_dataset_{size}.json'
    save_dataset(dataset, filename)
    
    # 分析数据集
    analyze_dataset(dataset)
    
    # 创建训练脚本
    create_training_script(size)
    
    # 显示示例
    print("\n=== 数据示例 ===")
    for i in range(3):
        print(f"\n示例 {i+1}:")
        print(f"指令: {dataset[i]['instruction']}")
        print(f"输入: {dataset[i]['input']}")
        print(f"输出: {dataset[i]['output'][:150]}...")
    
    print(f"\n=== 使用说明 ===")
    print(f"1. 数据集文件: {filename}")
    print(f"2. 训练脚本: train_large_dataset_{size}.py")
    print(f"3. 运行训练: python train_large_dataset_{size}.py")
    print(f"4. 数据集包含 {size} 条多样化样本，适合大规模训练")

if __name__ == "__main__":
    main()