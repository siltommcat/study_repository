#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
基础音频生成示例
使用Bark、MusicGen等模型进行音频生成
"""

import torch
import numpy as np
import soundfile as sf
import os
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

def text_to_speech_basic():
    """基础文本转语音示例"""
    print("[音频生成] 基础文本转语音示例")
    print("=" * 50)
    
    try:
        # 尝试使用Bark模型
        from transformers import BarkModel, AutoProcessor
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"使用设备: {device}")
        
        # 加载模型和处理器
        print("正在加载Bark模型...")
        
        processor = AutoProcessor.from_pretrained("suno/bark-small")
        model = BarkModel.from_pretrained("suno/bark-small").to(device)
        
        # 启用代码优化
        model = model.to_bettertransformer()
        
        print("Bark模型加载完成")
        
        # 文本转语音示例
        texts = [
            "Hello, welcome to the world of AI audio generation!",
            "This is a demonstration of text-to-speech technology.",
            "人工智能正在改变我们与计算机交互的方式。"
        ]
        
        for i, text in enumerate(texts, 1):
            print(f"\n示例 {i}: {text}")
            
            # 处理输入
            inputs = processor(text, voice_preset="v2/en_speaker_6")
            
            # 生成音频
            with torch.no_grad():
                speech_output = model.generate(**inputs.to(device))
            
            # 转换为numpy数组
            audio_array = speech_output.cpu().numpy().squeeze()
            
            # 保存音频文件
            filename = f"output/audio/tts_sample_{i}.wav"
            sf.write(filename, audio_array, samplerate=24000)
            print(f"音频已保存: {filename}")
            print(f"音频长度: {len(audio_array)/24000:.2f} 秒")
            
    except ImportError:
        print("Bark模型不可用，使用模拟音频生成")
        generate_simulated_audio()

def music_generation_example():
    """音乐生成示例"""
    print("\n[音乐生成] 音乐生成示例")
    print("=" * 50)
    
    try:
        from transformers import MusicgenForConditionalGeneration, AutoProcessor
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print("正在加载MusicGen模型...")
        
        # 加载模型
        processor = AutoProcessor.from_pretrained("facebook/musicgen-small")
        model = MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-small").to(device)
        
        print("MusicGen模型加载完成")
        
        # 音乐描述
        music_descriptions = [
            "happy electronic dance music with catchy melodies",
            "calm piano music for relaxation",
            "epic orchestral soundtrack for a fantasy movie"
        ]
        
        for i, description in enumerate(music_descriptions, 1):
            print(f"\n音乐描述 {i}: {description}")
            
            # 处理输入
            inputs = processor(
                text=[description],
                padding=True,
                return_tensors="pt"
            ).to(device)
            
            # 生成音乐
            with torch.no_grad():
                audio_values = model.generate(**inputs, max_new_tokens=512)
            
            # 保存音频
            audio_data = audio_values[0].cpu().numpy()
            filename = f"output/audio/music_sample_{i}.wav"
            sf.write(filename, audio_data, samplerate=32000)
            print(f"音乐已保存: {filename}")
            print(f"音乐长度: {len(audio_data)/32000:.2f} 秒")
            
    except ImportError:
        print("MusicGen模型不可用，跳过音乐生成示例")

def audio_style_transfer():
    """音频风格转换示例"""
    print("\n[风格转换] 音频风格转换示例")
    print("=" * 50)
    
    try:
        # 使用AudioLDM进行音频风格转换
        from transformers import AudioLDMForConditionalGeneration, AutoProcessor
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print("正在加载AudioLDM模型...")
        
        processor = AutoProcessor.from_pretrained("cvssp/audioldm-s-full")
        model = AudioLDMForConditionalGeneration.from_pretrained("cvssp/audioldm-s-full").to(device)
        
        print("AudioLDM模型加载完成")
        
        # 音频生成描述
        audio_descriptions = [
            "rain falling on a rooftop with thunder in the distance",
            "birds chirping in a peaceful forest",
            "city traffic with car horns and people talking"
        ]
        
        for i, description in enumerate(audio_descriptions, 1):
            print(f"\n场景描述 {i}: {description}")
            
            inputs = processor(
                text=description,
                return_tensors="pt",
                sampling_rate=16000
            ).to(device)
            
            # 生成音频
            with torch.no_grad():
                audio = model.generate(**inputs)
            
            # 保存音频
            audio_data = audio[0].cpu().numpy()
            filename = f"output/audio/soundscape_{i}.wav"
            sf.write(filename, audio_data, samplerate=16000)
            print(f"音频已保存: {filename}")
            
    except ImportError:
        print("AudioLDM模型不可用，跳过音频风格转换示例")

def generate_simulated_audio():
    """生成模拟音频（当真实模型不可用时）"""
    print("\n[模拟音频] 生成模拟音频示例")
    print("=" * 50)
    
    # 创建简单的正弦波音频
    samplerate = 44100
    duration = 3.0  # 3秒
    
    # 生成不同频率的正弦波
    frequencies = [261.63, 329.63, 392.00]  # C, E, G 音符
    
    for i, freq in enumerate(frequencies, 1):
        print(f"\n正弦波 {i}: {freq} Hz")
        
        # 生成时间序列
        t = np.linspace(0, duration, int(samplerate * duration))
        
        # 生成正弦波
        audio_data = 0.5 * np.sin(2 * np.pi * freq * t)
        
        # 添加淡入淡出效果
        fade_samples = int(0.1 * samplerate)  # 100ms淡入淡出
        audio_data[:fade_samples] *= np.linspace(0, 1, fade_samples)
        audio_data[-fade_samples:] *= np.linspace(1, 0, fade_samples)
        
        # 保存音频
        filename = f"output/audio/sine_wave_{i}.wav"
        sf.write(filename, audio_data, samplerate)
        print(f"模拟音频已保存: {filename}")
        print(f"频率: {freq} Hz")
        print(f"时长: {duration} 秒")

def parameter_exploration():
    """参数探索示例"""
    print("\n[参数探索] 音频参数探索示例")
    print("=" * 50)
    
    # 演示不同的音频参数
    print("\n音频参数说明:")
    print("• 采样率 (Sampling Rate): 音频采样的频率，常见值: 8kHz, 16kHz, 44.1kHz, 48kHz")
    print("• 位深度 (Bit Depth): 每个样本的精度，常见值: 16-bit, 24-bit")
    print("• 声道数 (Channels): 单声道(1)或立体声(2)")
    print("• 音频格式: WAV, MP3, FLAC等")
    
    # 生成不同参数的示例音频
    samplerates = [8000, 16000, 44100]
    durations = [1.0, 2.0, 3.0]
    
    for sr in samplerates:
        for dur in durations:
            print(f"\n参数配置: 采样率={sr}Hz, 时长={dur}s")
            
            # 生成简单的音频
            t = np.linspace(0, dur, int(sr * dur))
            audio_data = 0.3 * np.sin(2 * np.pi * 440 * t)  # A4音符
            
            filename = f"output/audio/param_sr{sr}_dur{int(dur)}s.wav"
            sf.write(filename, audio_data, sr)
            print(f"保存为: {filename}")

def main():
    """主函数"""
    print("[音频生成] AIGC音频生成入门示例")
    print("=" * 50)
    
    # 检查依赖
    print("检查依赖包...")
    try:
        import soundfile
        print("soundfile 可用")
    except ImportError:
        print("soundfile 不可用，请安装: pip install soundfile")
        return
    
    # 创建输出目录
    os.makedirs("output/audio", exist_ok=True)
    
    # 检查GPU
    if torch.cuda.is_available():
        print("GPU可用，音频生成将使用GPU加速")
        gpu_props = torch.cuda.get_device_properties(0)
        print(f"GPU内存: {gpu_props.total_memory / 1024**3:.1f} GB")
    else:
        print("GPU不可用，将使用CPU运行")
    
    try:
        # 运行各个示例
        text_to_speech_basic()
        music_generation_example()
        audio_style_transfer()
        parameter_exploration()
        
        print("\n所有音频生成示例运行完成！")
        print("\n学习要点:")
        print("• 文本转语音(TTS)将文字转换为自然语音")
        print("• 音乐生成根据描述创建原创音乐")
        print("• 音频风格转换生成特定场景的声音")
        print("• 采样率和位深度影响音频质量")
        print("\n提示: 生成的音频保存在 output/audio/ 目录中")
        print("注意: 某些模型需要大量GPU内存，如果遇到内存错误请使用较小的模型")
        
    except Exception as e:
        print(f"运行过程中发生错误: {e}")
        print("建议:")
        print("• 检查网络连接，确保能正常下载模型")
        print("• 确保安装了所有必要的依赖包")
        print("• 如果GPU内存不足，尝试使用CPU或较小的模型")

if __name__ == "__main__":
    main()