#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速测试脚本 - 简化版本的模型测试
适用于快速验证模型是否正常工作
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from test_model import ZhuZiQingModelTester
import logging

# 设置简化日志
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

def quick_test():
    """快速测试函数"""
    
    # 预定义的测试文本
    test_texts = [
        "月光如流水一般，静静地泻在这一片叶子和花上。",
        "春天像刚落地的娃娃，从头到脚都是新的。",
        "我看见他戴着黑布小帽，穿着黑布大马褂，深青布棉袍。",
        "荷塘四面，长着许多树，蓊蓊郁郁的。",
        "风里带来些新翻的泥土的气息，混着青草味儿。"
    ]
    
    print("="*60)
    print("朱自清散文续写模型 - 快速测试")
    print("="*60)
    
    try:
        # 创建测试器
        print("正在加载模型...")
        tester = ZhuZiQingModelTester()
        tester.load_model()
        
        print(f"\n开始测试 {len(test_texts)} 个预设文本片段...")
        print("-"*60)
        
        for i, text in enumerate(test_texts, 1):
            print(f"\n【测试 {i}/{len(test_texts)}】")
            print(f"输入文本: {text}")
            
            try:
                # 生成回应
                prompt = tester.create_prompt(text)
                response = tester.generate_response(prompt, max_length=300, temperature=0.7)
                
                print(f"模型回应:")
                print("-" * 40)
                print(response)
                print("-" * 40)
                
            except Exception as e:
                print(f"生成失败: {e}")
                continue
                
        print(f"\n{'='*60}")
        print("快速测试完成！")
        print("如需更详细的测试，请运行: python test_model.py")
        print("="*60)
        
    except Exception as e:
        print(f"测试过程中出现错误: {e}")
        print("请检查:")
        print("1. 模型文件是否存在")
        print("2. GPU内存是否充足")
        print("3. 依赖包是否正确安装")
        return False
        
    return True

if __name__ == "__main__":
    success = quick_test()
    sys.exit(0 if success else 1)
