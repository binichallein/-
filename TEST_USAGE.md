# 朱自清散文续写模型测试工具使用说明

## 功能介绍

`test_model.py` 是专门为朱自清散文续写模型设计的测试工具，支持以下功能：

- **交互式测试**: 用户手动输入文本进行实时测试
- **自动测试**: 从数据集中随机选择样本进行批量测试
- **结果评估**: 提供基本的评估指标
- **结果保存**: 自动保存测试结果到JSON文件

## 安装依赖

确保已安装所需的Python包：

```bash
pip install torch transformers peft modelscope datasets
```

## 使用方法

### 1. 交互式测试（默认模式）

```bash
python test_model.py
```

或者显式指定交互模式：

```bash
python test_model.py --mode interactive
```

**使用步骤：**
1. 等待模型加载完成
2. 输入朱自清散文片段
3. 查看模型生成的风格分析和续写
4. 输入 `quit` 或 `exit` 退出

### 2. 自动测试模式

```bash
python test_model.py --mode auto --num_samples 10
```

**参数说明：**
- `--num_samples`: 测试样本数量（默认5个）

### 3. 综合测试模式

```bash
python test_model.py --mode both --num_samples 3
```

先进行自动测试，然后进入交互式测试。

### 4. 自定义参数

```bash
python test_model.py \
    --mode auto \
    --base_model "qwen/Qwen2.5-7B-Instruct" \
    --lora_path "./qwen_zhu_ziqing_lora" \
    --test_data "zhu_ziqing_continuations.json" \
    --num_samples 10 \
    --cache_dir "./models"
```

## 参数详解

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--mode` | `interactive` | 测试模式：`interactive`、`auto`、`both` |
| `--base_model` | `qwen/Qwen2.5-7B-Instruct` | 基础模型名称 |
| `--lora_path` | `./qwen_zhu_ziqing_lora` | LoRA适配器路径 |
| `--test_data` | `zhu_ziqing_continuations.json` | 测试数据文件路径 |
| `--num_samples` | `5` | 自动测试的样本数量 |
| `--cache_dir` | `./models` | 模型缓存目录 |

## 输出说明

### 交互式测试输出

```
请输入朱自清散文片段: 荷塘月色下，清风徐来...

============================================================
模型回应:
============================================================
【风格诊断】
这段文字展现了朱自清典型的散文风格特征：...

【散文续写】
水波不兴，月光如水银泻地，静静地洒在荷叶上...
============================================================
```

### 自动测试输出

```
==================== 测试样本 1 ====================
原文: 荷塘月色下，清风徐来...
期望风格诊断: 这段文字具有朱自清散文的典型特征...
期望续写: 荷香阵阵，令人心旷神怡...
模型生成:
【风格诊断】
...
【散文续写】
...
============================================================
```

### 评估结果

```
========================================
评估结果:
========================================
测试样本数: 5
平均回应长度: 234.2 字符
风格分析完成率: 100.00%
续写完成率: 100.00%
========================================
```

## 文件结构

```
bert/
├── sft.py                          # 训练脚本
├── test_model.py                   # 测试脚本
├── TEST_USAGE.md                   # 使用说明
├── zhu_ziqing_continuations.json   # 训练/测试数据
├── qwen_zhu_ziqing_lora/          # LoRA适配器目录
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── ...
├── models/                         # 基础模型缓存
└── test_results_*.json            # 测试结果文件
```

## 注意事项

1. **首次运行**: 需要下载基础模型，可能需要较长时间
2. **GPU内存**: 建议使用至少8GB显存的GPU
3. **LoRA适配器**: 确保训练完成后的LoRA适配器文件存在
4. **测试数据**: 使用与训练相同的数据格式

## 故障排除

### 1. 模型加载失败
```bash
# 检查LoRA适配器路径
ls -la ./qwen_zhu_ziqing_lora/

# 检查基础模型缓存
ls -la ./models/
```

### 2. 显存不足
```bash
# 检查GPU状态
nvidia-smi

# 减少batch size或使用量化
```

### 3. 测试数据格式错误
确保JSON文件包含以下字段：
- `原文`
- `风格诊断`  
- `散文续写`

## 示例测试文本

以下是一些适合测试的朱自清风格文本片段：

1. **荷塘月色风格**：
   ```
   月光如流水一般，静静地泻在这一片叶子和花上。
   ```

2. **春风格**：
   ```
   春天像刚落地的娃娃，从头到脚都是新的。
   ```

3. **背影风格**：
   ```
   我看见他戴着黑布小帽，穿着黑布大马褂。
   ```

## 高级用法

### 批量测试脚本

创建 `batch_test.sh`：

```bash
#!/bin/bash
echo "开始批量测试..."

python test_model.py --mode auto --num_samples 10 > test_log_1.txt
python test_model.py --mode auto --num_samples 20 > test_log_2.txt
python test_model.py --mode auto --num_samples 50 > test_log_3.txt

echo "批量测试完成，结果保存在 test_log_*.txt"
```

### 自定义评估指标

可以修改 `evaluate_results` 方法添加更多评估指标：

- 文本相似度计算
- BLEU分数
- 情感分析
- 风格一致性检查

---

**联系方式**: 如有问题请参考代码注释或联系开发者。
