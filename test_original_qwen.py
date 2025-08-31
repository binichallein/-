#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
原始Qwen模型测试工具
用于测试未经微调的Qwen2.5-7B-Instruct模型
可以与微调后的模型进行对比
"""

import os
import json
import torch
import logging
import argparse
import random
from typing import List, Dict, Any, Optional
from transformers import GenerationConfig
from modelscope import (
    AutoTokenizer,
    AutoModelForCausalLM
)
import time

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OriginalQwenTester:
    """原始Qwen模型测试器"""
    
    def __init__(self, 
                 model_name: str = "qwen/Qwen2.5-7B-Instruct",
                 cache_dir: str = "./models"):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.tokenizer = None
        self.model = None
        
    def load_model(self):
        """加载原始模型"""
        logger.info("开始加载原始Qwen模型...")
        
        # 加载分词器
        logger.info(f"加载分词器: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            padding_side="right",
            cache_dir=self.cache_dir
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        # 加载基础模型（不加载LoRA适配器）
        logger.info(f"加载基础模型: {self.model_name}")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map="auto",
            cache_dir=self.cache_dir
        )
        
        logger.info("原始模型加载完成")
        
    def create_prompt(self, original_text: str) -> str:
        """创建测试提示"""
        prompt = f"""<|im_start|>system
你是一位精通中国现代文学的创作助手，擅长分析文本风格并进行散文续写。请分析以下朱自清散文片段的风格特征，然后创作出无缝衔接的续写内容。
<|im_end|>
<|im_start|>user
请分析以下朱自清散文片段并续写：

原文：{original_text}

请严格按照要求的格式输出，不要添加任何额外内容。
<|im_end|>
<|im_start|>assistant
"""
        return prompt
        
    def generate_response(self, prompt: str, max_length: int = 1024, temperature: float = 0.7) -> str:
        """生成回应"""
        # 编码输入
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        # 生成配置
        generation_config = GenerationConfig(
            max_new_tokens=max_length,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            top_k=50,
            repetition_penalty=1.1,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        
        # 生成
        with torch.no_grad():
            start_time = time.time()
            outputs = self.model.generate(
                **inputs,
                generation_config=generation_config
            )
            generation_time = time.time() - start_time
            
        # 解码输出
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=False)
        
        # 提取assistant部分
        if "<|im_start|>assistant" in response:
            assistant_response = response.split("<|im_start|>assistant")[1]
            if "<|im_end|>" in assistant_response:
                assistant_response = assistant_response.split("<|im_end|>")[0]
            response = assistant_response.strip()
        
        logger.info(f"生成耗时: {generation_time:.2f}秒")
        return response
        
    def interactive_test(self):
        """交互式测试"""
        logger.info("进入原始Qwen模型交互式测试模式")
        logger.info("输入 'quit' 或 'exit' 退出")
        logger.info("输入 'clear' 清屏")
        logger.info("-" * 50)
        
        while True:
            try:
                # 获取用户输入
                original_text = input("\n请输入朱自清散文片段: ").strip()
                
                if original_text.lower() in ['quit', 'exit']:
                    logger.info("退出交互式测试")
                    break
                    
                if original_text.lower() == 'clear':
                    os.system('clear' if os.name == 'posix' else 'cls')
                    continue
                    
                if not original_text:
                    continue
                    
                # 生成回应
                prompt = self.create_prompt(original_text)
                response = self.generate_response(prompt)
                
                # 显示结果
                print("\n" + "="*60)
                print("原始Qwen模型回应:")
                print("="*60)
                print(response)
                print("="*60)
                
            except KeyboardInterrupt:
                logger.info("\n用户中断，退出测试")
                break
            except Exception as e:
                logger.error(f"生成过程中出现错误: {e}")
                
    def load_test_data(self, test_data_path: str) -> List[Dict[str, Any]]:
        """加载测试数据"""
        if not os.path.exists(test_data_path):
            logger.error(f"测试数据文件不存在: {test_data_path}")
            return []
            
        with open(test_data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        # 过滤有效数据
        valid_data = []
        for item in data:
            if (item.get("原文", "").strip() and 
                item.get("风格诊断", "").strip() and 
                item.get("散文续写", "").strip()):
                if not (item["风格诊断"].startswith("处理出错") or 
                       item["散文续写"].startswith("处理出错")):
                    valid_data.append(item)
                    
        logger.info(f"加载测试数据: {len(valid_data)} 条")
        return valid_data
        
    def auto_test(self, test_data_path: str = "zhu_ziqing_continuations.json", 
                  num_samples: int = 5, save_results: bool = True):
        """自动测试"""
        logger.info("开始原始模型自动测试")
        
        # 加载测试数据
        test_data = self.load_test_data(test_data_path)
        if not test_data:
            logger.error("没有可用的测试数据")
            return
            
        # 随机选择测试样本
        if num_samples > len(test_data):
            num_samples = len(test_data)
            
        test_samples = random.sample(test_data, num_samples)
        logger.info(f"选择 {num_samples} 个样本进行原始模型测试")
        
        results = []
        
        for i, sample in enumerate(test_samples, 1):
            logger.info(f"测试样本 {i}/{num_samples}")
            
            original_text = sample["原文"]
            expected_style = sample["风格诊断"]
            expected_continuation = sample["散文续写"]
            
            # 生成回应
            prompt = self.create_prompt(original_text)
            response = self.generate_response(prompt)
            
            # 保存结果
            result = {
                "sample_id": i,
                "model_type": "original_qwen",
                "original_text": original_text,
                "expected_style": expected_style,
                "expected_continuation": expected_continuation,
                "generated_response": response,
                "prompt": prompt
            }
            results.append(result)
            
            # 显示结果
            print(f"\n{'='*20} 原始模型测试样本 {i} {'='*20}")
            print(f"原文: {original_text[:100]}...")
            print(f"\n期望风格诊断: {expected_style[:100]}...")
            print(f"\n期望续写: {expected_continuation[:100]}...")
            print(f"\n原始Qwen模型生成:")
            print(response)
            print("="*60)
            
        # 保存测试结果
        if save_results:
            output_file = f"original_qwen_results_{int(time.time())}.json"
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            logger.info(f"原始模型测试结果已保存到: {output_file}")
            
        return results
        
    def quick_test(self):
        """快速测试"""
        test_texts = [
            "月光如流水一般，静静地泻在这一片叶子和花上。",
            "春天像刚落地的娃娃，从头到脚都是新的。",
            "我看见他戴着黑布小帽，穿着黑布大马褂，深青布棉袍。",
            "荷塘四面，长着许多树，蓊蓊郁郁的。",
            "风里带来些新翻的泥土的气息，混着青草味儿。"
        ]
        
        print("="*60)
        print("原始Qwen2.5-7B模型 - 快速测试")
        print("="*60)
        
        for i, text in enumerate(test_texts, 1):
            print(f"\n【测试 {i}/{len(test_texts)}】")
            print(f"输入文本: {text}")
            
            try:
                # 生成回应
                prompt = self.create_prompt(text)
                response = self.generate_response(prompt, max_length=300, temperature=0.7)
                
                print(f"原始模型回应:")
                print("-" * 40)
                print(response)
                print("-" * 40)
                
            except Exception as e:
                print(f"生成失败: {e}")
                continue
                
        print(f"\n{'='*60}")
        print("原始模型快速测试完成！")
        print("="*60)

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="原始Qwen模型测试工具")
    parser.add_argument("--mode", choices=["interactive", "auto", "quick"], 
                       default="quick", help="测试模式")
    parser.add_argument("--model", default="qwen/Qwen2.5-7B-Instruct", 
                       help="模型名称")
    parser.add_argument("--test_data", default="zhu_ziqing_continuations.json", 
                       help="测试数据路径")
    parser.add_argument("--num_samples", type=int, default=5, 
                       help="自动测试样本数")
    parser.add_argument("--cache_dir", default="./models", 
                       help="模型缓存目录")
    
    args = parser.parse_args()
    
    # 创建测试器
    tester = OriginalQwenTester(
        model_name=args.model,
        cache_dir=args.cache_dir
    )
    
    # 加载模型
    tester.load_model()
    
    # 根据模式执行测试
    if args.mode == "interactive":
        tester.interactive_test()
    elif args.mode == "auto":
        tester.auto_test(args.test_data, args.num_samples)
    elif args.mode == "quick":
        tester.quick_test()

if __name__ == "__main__":
    main()
