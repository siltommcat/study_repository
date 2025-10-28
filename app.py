# 主应用入口

from flask import Flask, render_template, render_template_string, request, jsonify
from NPC_AI.npc_chatbot import npc_chatbot

app = Flask(__name__)

# 主页路由
@app.route('/')
def index():
    return render_template_string('''
    <!DOCTYPE html>
    <html lang="zh-CN">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>LLM游戏NPC对话系统</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                max-width: 800px;
                margin: 0 auto;
                padding: 20px;
                background-color: #f0f0f0;
            }
            .container {
                background-color: white;
                border-radius: 10px;
                padding: 20px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            }
            h1 {
                text-align: center;
                color: #333;
            }
            .character-select {
                margin-bottom: 20px;
            }
            .character-select select {
                width: 100%;
                padding: 10px;
                font-size: 16px;
                border: 1px solid #ddd;
                border-radius: 5px;
            }
            .chat-box {
                height: 400px;
                border: 1px solid #ddd;
                border-radius: 5px;
                padding: 10px;
                overflow-y: auto;
                margin-bottom: 20px;
                background-color: #f9f9f9;
            }
            .message {
                margin-bottom: 10px;
                padding: 10px;
                border-radius: 5px;
                max-width: 80%;
            }
            .user-message {
                background-color: #dcf8c6;
                margin-left: auto;
                text-align: right;
            }
            .npc-message {
                background-color: #ffffff;
                border: 1px solid #ddd;
            }
            .character-name {
                font-weight: bold;
                color: #0066cc;
            }
            .input-area {
                display: flex;
            }
            .input-area input {
                flex: 1;
                padding: 10px;
                font-size: 16px;
                border: 1px solid #ddd;
                border-radius: 5px 0 0 5px;
            }
            .input-area button {
                padding: 10px 20px;
                background-color: #0066cc;
                color: white;
                border: none;
                border-radius: 0 5px 5px 0;
                cursor: pointer;
                font-size: 16px;
            }
            .input-area button:hover {
                background-color: #0052a3;
            }
            .reset-button {
                margin-top: 10px;
                padding: 8px 16px;
                background-color: #ff6666;
                color: white;
                border: none;
                border-radius: 5px;
                cursor: pointer;
            }
            .reset-button:hover {
                background-color: #cc0000;
            }
            .loading {
                text-align: center;
                color: #666;
                padding: 10px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>LLM游戏NPC对话系统</h1>
            
            <div class="character-select">
                <label for="character">选择NPC角色：</label>
                <select id="character" onchange="selectCharacter()">
                    <option value="">-- 请选择角色 --</option>
                    <option value="warrior">阿克斯 (战士)</option>
                    <option value="merchant">莉娜 (商人)</option>
                    <option value="mage">埃尔文 (法师)</option>
                    <option value="innkeeper">莫莉 (酒馆老板)</option>
                </select>
            </div>
            
            <div class="chat-box" id="chat-box">
                <div class="message npc-message">
                    请先选择一个NPC角色开始对话。
                </div>
            </div>
            
            <div class="input-area">
                <input type="text" id="user-input" placeholder="输入你的对话内容..." disabled>
                <button id="send-button" disabled>发送</button>
            </div>
            
            <button id="reset-button" class="reset-button" disabled onclick="resetConversation()">
                重置对话
            </button>
        </div>
        
        <script>
            let currentCharacter = null;
            const chatBox = document.getElementById('chat-box');
            const userInput = document.getElementById('user-input');
            const sendButton = document.getElementById('send-button');
            const resetButton = document.getElementById('reset-button');
            
            // 选择角色
            function selectCharacter() {
                const characterSelect = document.getElementById('character');
                const characterId = characterSelect.value;
                
                if (characterId) {
                    addMessage('system', '正在加载角色...');
                    
                    fetch(`/set_character?character_id=${characterId}`)
                        .then(response => response.json())
                        .then(data => {
                            if (data.success) {
                                currentCharacter = data.character_name;
                                chatBox.innerHTML = '';
                                addMessage('npc', `你好，我是${currentCharacter}。很高兴见到你！`);
                                
                                // 启用输入和按钮
                                userInput.disabled = false;
                                sendButton.disabled = false;
                                resetButton.disabled = false;
                            } else {
                                addMessage('system', '角色加载失败: ' + data.error);
                            }
                        })
                        .catch(error => {
                            addMessage('system', '发生错误: ' + error);
                        });
                }
            }
            
            // 发送消息
            function sendMessage() {
                const message = userInput.value.trim();
                if (!message || !currentCharacter) return;
                
                addMessage('user', message);
                userInput.value = '';
                
                // 显示加载状态
                const loadingElement = document.createElement('div');
                loadingElement.className = 'loading';
                loadingElement.id = 'loading';
                loadingElement.textContent = '正在思考...';
                chatBox.appendChild(loadingElement);
                scrollToBottom();
                
                // 发送请求到服务器
                fetch('/send_message', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify({ message: message })
                })
                .then(response => response.json())
                .then(data => {
                    // 移除加载状态
                    document.getElementById('loading').remove();
                    
                    if (data.success) {
                        addMessage('npc', data.response);
                    } else {
                        addMessage('system', '出错了: ' + data.error);
                    }
                })
                .catch(error => {
                    document.getElementById('loading').remove();
                    addMessage('system', '发生错误: ' + error);
                });
            }
            
            // 添加消息到聊天框
            function addMessage(role, content) {
                const messageElement = document.createElement('div');
                messageElement.className = role === 'user' ? 'message user-message' : 'message npc-message';
                
                if (role === 'npc') {
                    messageElement.innerHTML = `<span class="character-name">${currentCharacter}:</span> ${content}`;
                } else if (role === 'user') {
                    messageElement.textContent = content;
                } else {
                    messageElement.textContent = content;
                    messageElement.style.fontStyle = 'italic';
                    messageElement.style.color = '#666';
                }
                
                chatBox.appendChild(messageElement);
                scrollToBottom();
            }
            
            // 滚动到底部
            function scrollToBottom() {
                chatBox.scrollTop = chatBox.scrollHeight;
            }
            
            // 重置对话
            function resetConversation() {
                fetch('/reset_conversation')
                    .then(response => response.json())
                    .then(data => {
                        if (data.success) {
                            chatBox.innerHTML = '';
                            addMessage('npc', `你好，我是${currentCharacter}。我们可以重新开始对话！`);
                        }
                    });
            }
            
            // 绑定事件
            sendButton.addEventListener('click', sendMessage);
            userInput.addEventListener('keypress', function(e) {
                if (e.key === 'Enter') {
                    sendMessage();
                }
            });
        </script>
    </body>
    </html>
    ''')

# 设置角色的API路由
@app.route('/set_character')
def set_character():
    character_id = request.args.get('character_id')
    try:
        character_name = npc_chatbot.set_character(character_id)
        return jsonify({"success": True, "character_name": character_name})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

# 发送消息的API路由
@app.route('/send_message', methods=['POST'])
def send_message():
    data = request.get_json()
    user_message = data.get('message')
    
    try:
        response = npc_chatbot.generate_response(user_message)
        return jsonify({"success": True, "response": response})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

# 重置对话的API路由
@app.route('/reset_conversation')
def reset_conversation():
    try:
        npc_chatbot.reset_conversation()
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

if __name__ == '__main__':
    print("LLM游戏NPC对话系统启动中...")
    print("请确保已创建.env文件并配置好OpenAI API密钥")
    print("访问 http://127.0.0.1:5000 开始体验")
    app.run(debug=True)