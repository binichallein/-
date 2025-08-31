#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型对比测试工具
同时测试原始Qwen模型和微调后的LoRA模型，进行效果对比
"""

import os
import json
import torch
import logging
import argparse
import random
from typing import List, Dict, Any, Tuple
from transformers import GenerationConfig
from modelscope import (
    AutoTokenizer,
    AutoModelForCausalLM
)
from peft import PeftModel
import time
from datetime import datetime

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelComparator:
    """模型对比器"""
    
    def __init__(self, 
                 base_model_name: str = "qwen/Qwen2.5-7B-Instruct",
                 lora_adapter_path: str = "./qwen_zhu_ziqing_lora",
                 cache_dir: str = "./models"):
        self.base_model_name = base_model_name
        self.lora_adapter_path = lora_adapter_path
        self.cache_dir = cache_dir
        
        # 模型和分词器
        self.tokenizer = None
        self.original_model = None
        self.finetuned_model = None
        
    def load_models(self):
        """加载两个模型"""
        logger.info("开始加载模型进行对比...")
        
        # 加载分词器
        logger.info(f"加载分词器: {self.base_model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_name,
            trust_remote_code=True,
            padding_side="right",
            cache_dir=self.cache_dir
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        # 加载原始模型
        logger.info(f"加载原始模型: {self.base_model_name}")
        self.original_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map="auto",
            cache_dir=self.cache_dir
        )
        
        # 加载微调模型
        logger.info(f"加载基础模型用于LoRA: {self.base_model_name}")
        base_model_for_lora = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map="auto",
            cache_dir=self.cache_dir
        )
        
        if os.path.exists(self.lora_adapter_path):
            logger.info(f"加载LoRA适配器: {self.lora_adapter_path}")
            self.finetuned_model = PeftModel.from_pretrained(
                base_model_for_lora, 
                self.lora_adapter_path,
                torch_dtype=torch.float16
            )
            logger.info("微调模型加载完成")
        else:
            logger.warning(f"LoRA适配器路径不存在: {self.lora_adapter_path}")
            logger.warning("将只测试原始模型")
            self.finetuned_model = None
            
        logger.info("所有模型加载完成")
        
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
        
    def generate_response(self, model, prompt: str, max_length: int = 1024, temperature: float = 0.7) -> Tuple[str, float]:
        """生成回应"""
        # 编码输入
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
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
            outputs = model.generate(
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
        
        return response, generation_time
        
    def compare_single_text(self, text: str, show_detailed: bool = True) -> Dict[str, Any]:
        """对比单个文本的生成结果"""
        prompt = self.create_prompt(text)
        
        # 生成原始模型回应
        logger.info("生成原始模型回应...")
        original_response, original_time = self.generate_response(self.original_model, prompt)
        
        # 生成微调模型回应
        finetuned_response, finetuned_time = None, None
        if self.finetuned_model:
            logger.info("生成微调模型回应...")
            finetuned_response, finetuned_time = self.generate_response(self.finetuned_model, prompt)
        
        result = {
            "input_text": text,
            "original_model": {
                "response": original_response,
                "generation_time": original_time,
                "response_length": len(original_response)
            },
            "finetuned_model": {
                "response": finetuned_response,
                "generation_time": finetuned_time,
                "response_length": len(finetuned_response) if finetuned_response else 0
            } if self.finetuned_model else None
        }
        
        if show_detailed:
            self.display_comparison(result)
            
        return result
        
    def display_comparison(self, result: Dict[str, Any]):
        """显示对比结果"""
        print("\n" + "="*80)
        print("模型对比结果")
        print("="*80)
        print(f"输入文本: {result['input_text']}")
        print("-"*80)
        
        # 原始模型结果
        print("【原始Qwen模型】")
        print(f"生成时间: {result['original_model']['generation_time']:.2f}秒")
        print(f"回应长度: {result['original_model']['response_length']} 字符")
        print("生成内容:")
        print(result['original_model']['response'])
        print("-"*80)
        
        # 微调模型结果
        if result['finetuned_model']:
            print("【微调LoRA模型】")
            print(f"生成时间: {result['finetuned_model']['generation_time']:.2f}秒")
            print(f"回应长度: {result['finetuned_model']['response_length']} 字符")
            print("生成内容:")
            print(result['finetuned_model']['response'])
            print("-"*80)
            
            # 简单对比分析
            time_diff = result['finetuned_model']['generation_time'] - result['original_model']['generation_time']
            length_diff = result['finetuned_model']['response_length'] - result['original_model']['response_length']
            
            print("【对比分析】")
            print(f"生成时间差异: {time_diff:+.2f}秒 ({'微调模型更快' if time_diff < 0 else '原始模型更快'})")
            print(f"回应长度差异: {length_diff:+d} 字符 ({'微调模型更长' if length_diff > 0 else '原始模型更长'})")
            
            # 检查格式遵循情况
            original_has_format = "【风格诊断】" in result['original_model']['response'] and "【散文续写】" in result['original_model']['response']
            finetuned_has_format = "【风格诊断】" in result['finetuned_model']['response'] and "【散文续写】" in result['finetuned_model']['response']
            
            print(f"原始模型格式遵循: {'✓' if original_has_format else '✗'}")
            print(f"微调模型格式遵循: {'✓' if finetuned_has_format else '✗'}")
        
        print("="*80)
        
    def interactive_compare(self):
        """交互式对比测试"""
        logger.info("进入交互式模型对比模式")
        logger.info("输入 'quit' 或 'exit' 退出")
        logger.info("输入 'clear' 清屏")
        logger.info("-" * 50)
        
        while True:
            try:
                # 获取用户输入
                text = input("\n请输入朱自清散文片段: ").strip()
                
                if text.lower() in ['quit', 'exit']:
                    logger.info("退出交互式对比测试")
                    break
                    
                if text.lower() == 'clear':
                    os.system('clear' if os.name == 'posix' else 'cls')
                    continue
                    
                if not text:
                    continue
                    
                # 进行对比
                self.compare_single_text(text)
                
            except KeyboardInterrupt:
                logger.info("\n用户中断，退出测试")
                break
            except Exception as e:
                logger.error(f"对比过程中出现错误: {e}")
                
    def batch_compare(self, test_texts: List[str], save_results: bool = True) -> List[Dict[str, Any]]:
        """批量对比测试"""
        logger.info(f"开始批量对比测试，共 {len(test_texts)} 个样本")
        
        results = []
        for i, text in enumerate(test_texts, 1):
            logger.info(f"对比测试 {i}/{len(test_texts)}")
            print(f"\n{'='*20} 对比测试 {i}/{len(test_texts)} {'='*20}")
            
            result = self.compare_single_text(text, show_detailed=True)
            results.append(result)
        
        # 保存结果
        if save_results:
            timestamp = int(time.time())
            output_file = f"model_comparison_{timestamp}.json"
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            logger.info(f"对比结果已保存到: {output_file}")
            
        # 生成统计报告
        self.generate_comparison_report(results)
        
        return results
        
    def generate_comparison_report(self, results: List[Dict[str, Any]]):
        """生成对比报告"""
        if not results or not results[0]['finetuned_model']:
            logger.warning("无法生成对比报告：缺少微调模型结果")
            return
            
        print("\n" + "="*60)
        print("模型对比统计报告")
        print("="*60)
        
        # 统计数据
        total_samples = len(results)
        original_total_time = sum(r['original_model']['generation_time'] for r in results)
        finetuned_total_time = sum(r['finetuned_model']['generation_time'] for r in results)
        
        original_avg_length = sum(r['original_model']['response_length'] for r in results) / total_samples
        finetuned_avg_length = sum(r['finetuned_model']['response_length'] for r in results) / total_samples
        
        # 格式遵循统计
        original_format_count = sum(1 for r in results 
                                  if "【风格诊断】" in r['original_model']['response'] 
                                  and "【散文续写】" in r['original_model']['response'])
        finetuned_format_count = sum(1 for r in results 
                                   if "【风格诊断】" in r['finetuned_model']['response'] 
                                   and "【散文续写】" in r['finetuned_model']['response'])
        
        print(f"测试样本数: {total_samples}")
        print(f"总生成时间 - 原始模型: {original_total_time:.2f}秒")
        print(f"总生成时间 - 微调模型: {finetuned_total_time:.2f}秒")
        print(f"平均生成时间 - 原始模型: {original_total_time/total_samples:.2f}秒")
        print(f"平均生成时间 - 微调模型: {finetuned_total_time/total_samples:.2f}秒")
        print(f"平均回应长度 - 原始模型: {original_avg_length:.1f} 字符")
        print(f"平均回应长度 - 微调模型: {finetuned_avg_length:.1f} 字符")
        print(f"格式遵循率 - 原始模型: {original_format_count/total_samples:.2%}")
        print(f"格式遵循率 - 微调模型: {finetuned_format_count/total_samples:.2%}")
        
        # 性能对比
        time_improvement = ((original_total_time - finetuned_total_time) / original_total_time) * 100
        format_improvement = ((finetuned_format_count - original_format_count) / total_samples) * 100
        
        print(f"\n性能改进:")
        print(f"生成速度: {'提升' if time_improvement > 0 else '下降'} {abs(time_improvement):.1f}%")
        print(f"格式遵循: {'提升' if format_improvement > 0 else '下降'} {abs(format_improvement):.1f} 百分点")
        print("="*60)

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="模型对比测试工具")
    parser.add_argument("--mode", choices=["interactive", "batch", "quick"], 
                       default="quick", help="测试模式")
    parser.add_argument("--base_model", default="qwen/Qwen2.5-7B-Instruct", 
                       help="基础模型名称")
    parser.add_argument("--lora_path", default="./qwen_zhu_ziqing_lora", 
                       help="LoRA适配器路径")
    parser.add_argument("--cache_dir", default="./models", 
                       help="模型缓存目录")
    
    args = parser.parse_args()
    
    # 创建对比器
    comparator = ModelComparator(
        base_model_name=args.base_model,
        lora_adapter_path=args.lora_path,
        cache_dir=args.cache_dir
    )
    
    # 加载模型
    comparator.load_models()
    
    # 根据模式执行测试
    if args.mode == "interactive":
        comparator.interactive_compare()
    elif args.mode == "batch":
        # 使用预定义测试文本
        test_texts = [
            "月光如流水一般，静静地泻在这一片叶子和花上。",
            "春天像刚落地的娃娃，从头到脚都是新的。",
            "我看见他戴着黑布小帽，穿着黑布大马褂，深青布棉袍。",
            "荷塘四面，长着许多树，蓊蓊郁郁的。",
            "风里带来些新翻的泥土的气息，混着青草味儿。"
        ]
        comparator.batch_compare(test_texts)
    elif args.mode == "quick":
        # 快速对比一个样本
        test_text = "月光如流水一般，静静地泻在这一片叶子和花上。"
        print("快速模型对比测试")
        comparator.compare_single_text(test_text)

if __name__ == "__main__":
    main()
