# NPC对话系统核心逻辑

import os
import time
import random
from openai import OpenAI, RateLimitError, APIError
from typing import List, Dict, Any, Optional
from pydantic import BaseModel
from dotenv import load_dotenv

from .character_profiles import NPC_PROFILES

# 加载环境变量
load_dotenv()

class Message(BaseModel):
    """消息模型"""
    role: str  # 'system', 'user', 'assistant'
    content: str

class ConversationHistory:
    """对话历史管理"""
    def __init__(self, max_history_length: int = 10):
        self.max_history_length = max_history_length
        self.messages: List[Message] = []
    
    def add_message(self, role: str, content: str):
        """添加消息到对话历史"""
        self.messages.append(Message(role=role, content=content))
        # 保持历史记录在限制范围内
        if len(self.messages) > self.max_history_length:
            # 保留system消息（如果有的话）
            system_messages = [msg for msg in self.messages if msg.role == 'system']
            # 保留最新的对话消息
            recent_messages = self.messages[-self.max_history_length:]
            # 合并并移除重复的system消息
            self.messages = system_messages + [
                msg for msg in recent_messages if msg.role != 'system'
            ]
    
    def get_messages(self) -> List[Dict[str, str]]:
        """获取格式化为字典列表的消息"""
        return [msg.model_dump() for msg in self.messages]
    
    def clear_history(self):
        """清空对话历史（保留system消息）"""
        system_messages = [msg for msg in self.messages if msg.role == 'system']
        self.messages = system_messages

class NPCChatbot:
    """NPC对话系统"""
    def __init__(self):
        # 初始化OpenAI客户端
        self.client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY")
        )
        # 配置参数
        self.model_name = os.getenv("MODEL_NAME", "gpt-3.5-turbo")
        self.temperature = float(os.getenv("TEMPERATURE", "0.7"))
        self.max_tokens = int(os.getenv("MAX_TOKENS", "150"))
        # 对话历史
        self.conversation_history = ConversationHistory()
        # 当前角色
        self.current_character = None
    
    def set_character(self, character_id: str):
        """设置当前NPC角色"""
        if character_id not in NPC_PROFILES:
            raise ValueError(f"未知的角色ID: {character_id}")
        
        self.current_character = NPC_PROFILES[character_id]
        # 设置角色后，重置对话历史并添加系统提示
        self.conversation_history.clear_history()
        system_prompt = self.current_character.get_system_prompt()
        self.conversation_history.add_message("system", system_prompt)
        
        return self.current_character.name
    
    def generate_response(self, user_input: str) -> str:
        """生成NPC回复，包含错误处理和重试机制"""
        if not self.current_character:
            raise ValueError("请先设置NPC角色")
        
        # 添加用户消息到历史
        self.conversation_history.add_message("user", user_input)
        
        max_retries = 3
        base_wait_time = 1.0  # 基础等待时间
        
        for attempt in range(max_retries):
            try:
                # 调用OpenAI API
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=self.conversation_history.get_messages(),
                    temperature=self.temperature,
                    max_tokens=self.max_tokens
                )
                
                # 获取AI回复
                ai_response = response.choices[0].message.content
                # 添加AI回复到历史
                self.conversation_history.add_message("assistant", ai_response)
                
                return ai_response
            
            except RateLimitError as e:
                # 处理请求频率限制错误
                error_message = f"请求频率限制: {str(e)}"
                print(f"尝试 {attempt + 1}/{max_retries}: {error_message}")
                
                if attempt < max_retries - 1:
                    # 指数退避策略，增加随机抖动避免雪崩效应
                    wait_time = base_wait_time * (2 ** attempt) + random.uniform(0, 0.5)
                    print(f"等待 {wait_time:.2f} 秒后重试...")
                    time.sleep(wait_time)
                else:
                    return "抱歉，系统暂时繁忙，请稍后再试。也许我们可以直接聊些简单的话题？"
            
            except APIError as e:
                # 处理其他API错误
                error_message = f"API错误: {str(e)}"
                print(f"尝试 {attempt + 1}/{max_retries}: {error_message}")
                
                if attempt < max_retries - 1:
                    # 简单退避后重试
                    wait_time = base_wait_time + random.uniform(0, 0.3)
                    time.sleep(wait_time)
                else:
                    return f"抱歉，我连接不上我的知识库了... ({str(e)[:30]})"
            
            except Exception as e:
                # 处理其他异常
                error_message = f"生成回复时出错: {str(e)}"
                print(error_message)
                return "抱歉，我好像有点不太舒服... 让我们稍后再聊吧。"
    
    def _get_mock_doubao_response(self):
        """获取豆包API的模拟回复（当豆包API未完全实现时使用）"""
        # 模拟基于角色的回复
        if self.current_character:
            # 根据角色生成一些简单的模拟回复
            role_name = self.current_character.name
            mock_responses = [
                f"我是{role_name}，很高兴认识你！",
                f"作为{role_name}，我很乐意帮助你。",
                f"关于这个问题，{role_name}认为...",
                f"谢谢你的提问，{role_name}在这里为你服务。",
                f"我理解你的意思，{role_name}有一些想法想要分享。"
            ]
            return random.choice(mock_responses)
        return "你好！我是一个AI助手，很高兴为你服务。"
    
    def reset_conversation(self):
        """重置对话"""
        self.conversation_history.clear_history()
        if self.current_character:
            system_prompt = self.current_character.get_system_prompt()
            self.conversation_history.add_message("system", system_prompt)

# 创建全局NPC对话系统实例
npc_chatbot = NPCChatbot()