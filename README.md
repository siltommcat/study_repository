# LLM游戏NPC对话系统

这是一个为游戏AI研究人员转型到LLM/AIGC领域设计的入门项目。该项目将帮助您学习如何将大语言模型集成到游戏NPC对话系统中。

## 项目特点

- 利用LLM为游戏NPC提供智能对话能力
- 支持上下文记忆，实现连续对话
- 可自定义NPC性格和行为模式
- 简单易用的API接口

## 技术栈

- Python 3.8+
- OpenAI API (或其他开源LLM替代方案)
- Flask (用于简单的Web界面演示)

## 快速开始

1. 安装依赖：
```bash
pip install -r requirements.txt
```

2. 配置API密钥：
   - 复制 `.env.example` 到 `.env`
   - 填写您的API密钥

3. 运行演示：
```bash
python app.py
```

## 项目结构

- `app.py`: 主应用入口
- `npc_chatbot.py`: NPC对话系统核心逻辑
- `character_profiles.py`: NPC性格配置文件
- `requirements.txt`: 项目依赖
- `.env.example`: 环境变量示例