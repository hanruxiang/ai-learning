# BERT模型评估指南

> BERT微调完成后，如何全面评估模型效果

---

## 目录

1. [评估指标详解](#1-评估指标详解)
2. [快速使用评估脚本](#2-快速使用评估脚本)
3. [评估结果分析](#3-评估结果分析)
4. [如何改进模型](#4-如何改进模型)

---

## 1. 评估指标详解

### 1.1 准确率 (Accuracy)

```python
准确率 = 预测正确的样本数 / 总样本数

# Top-1准确率
预测第1名正确的比例

# Top-K准确率
真实答案在前K个预测中的比例
```

**什么时候用？**
- 类别平衡时首选准确率
- Top-K适合推荐场景（用户可能接受前几个推荐）

### 1.2 Precision/Recall/F1

```
Precision（精确率）= TP / (TP + FP)
→ 预测为A的样本中，真正是A的比例
→ "我预测的有多准？"

Recall（召回率）= TP / (TP + FN)
→ 真实是A的样本中，被正确预测为A的比例
→ "我能找出多少真实的A？"

F1-Score = 2 × (Precision × Recall) / (Precision + Recall)
→ Precision和Recall的调和平均
→ "综合考虑准确率和召回率"
```

**例子：意图分类**

```
场景：预测用户是否要"退货"

预测为"退货"的100个用户中：
├─ 真实退货：85个  (TP)
└─ 真实查询：15个 (FP)

真实退货的120个用户中：
├─ 被预测为退货：85个  (TP)
└─ 被预测为其他：35个 (FN)

Precision = 85 / (85 + 15) = 85%  → 预测退货的准确度
Recall = 85 / (85 + 35) = 70.8%  → 找出退货的能力
F1 = 2 × 0.85 × 0.708 / (0.85 + 0.708) = 77.3%
```

### 1.3 Weighted vs Macro

```
Weighted Average（加权平均）
→ 按样本数量加权
→ 适合类别不平衡的场景
→ 大类别对结果影响更大

Macro Average（宏平均）
→ 简单平均，每个类别同等重要
→ 关注小类别的表现
→ 适合想评估整体公平性
```

**例子：**

```
类别      样本数   F1
退货      1000    0.90
查询      100     0.70
投诉      10      0.50

Weighted F1 = (1000×0.9 + 100×0.7 + 10×0.5) / 1110 = 0.88
Macro F1   = (0.9 + 0.7 + 0.5) / 3 = 0.70

→ 如果小类别也很重要，看Macro F1
→ 如果只关心整体效果，看Weighted F1
```

### 1.4 混淆矩阵 (Confusion Matrix)

```
              预测
         退货  查询  投诉
真  退货  85    10    5
实  查询   8   180    2
    投诉   3     1   46

对角线：预测正确的
非对角线：预测错误的
```

**分析混淆矩阵可以发现：**
- 哪些类别容易被混淆
- 模型在哪些类别上表现不好
- 是否有系统性错误

---

## 2. 快速使用评估脚本

### 2.1 脚本位置

```
/Users/hrx/code/bert/evaluate_model.py
```

### 2.2 使用方法

```bash
cd /Users/hrx/code/bert
python evaluate_model.py
```

### 2.3 输出文件

```
evaluation_results.json   # 详细评估数据
confusion_matrix.png      # 混淆矩阵热力图
per_class_metrics.png     # 类别指标柱状图
error_analysis.csv        # 错误案例分析
```

### 2.4 核心功能

| 功能 | 说明 |
|-----|------|
| **整体指标** | 准确率、损失、Top-K准确率 |
| **分类指标** | Precision/Recall/F1（Weighted/Macro） |
| **类别指标** | 每个类别的详细指标 |
| **混淆矩阵** | 可视化各类别预测情况 |
| **错误分析** | 找出预测错误的样本及原因 |

---

## 3. 评估结果分析

### 3.1 理想情况

```
整体指标：
- 准确率 > 90%
- Top-3准确率 > 95%
- F1-Score (Weighted) > 0.90

各类别指标：
- 所有类别 F1 > 0.85
- 最小类别 F1 > 0.80

混淆矩阵：
- 对角线清晰
- 非对角线元素很少
```

### 3.2 常见问题诊断

#### 问题1: 整体准确率高，但某些类别F1低

```
原因：类别不平衡
解决：
1. 增加少数类样本
2. 使用类别权重
3. 调整分类阈值
```

#### 问题2: 某两个类别经常混淆

```
原因：语义相似
解决：
1. 增加区分性样本
2. 特征工程
3. 调整模型架构
```

#### 问题3: 训练集好，测试集差

```
原因：过拟合
解决：
1. 增加训练数据
2. 减少模型复杂度
3. 增强正则化
4. 早停
```

#### 问题4: 损失不下降

```
原因：学习率问题
解决：
1. 调整学习率
2. 检查数据标注
3. 检查模型实现
```

### 3.3 混淆矩阵分析

```python
# 案例分析
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 混淆矩阵热力图
plt.figure(figsize=(10, 8))
sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap='Blues')
plt.show()

# 找出混淆最多的类别对
for i in range(len(classes)):
    for j in range(len(classes)):
        if i != j and confusion_matrix[i][j] > threshold:
            print(f"类别 {classes[i]} 经常被误判为 {classes[j]}")
```

---

## 4. 如何改进模型

### 4.1 数据层面

```
1. 增加训练数据
   - 收集更多标注数据
   - 数据增强

2. 处理类别不平衡
   - 过采样少数类
   - 欠采样多数类
   - 使用类别权重

3. 提高数据质量
   - 检查标注错误
   - 去除噪声数据
   - 统一数据格式
```

### 4.2 模型层面

```
1. 调整超参数
   - 学习率: 1e-5 ~ 5e-5
   - Batch Size: 16 ~ 64
   - 训练轮数: 3 ~ 10

2. 调整冻结策略
   - 解冻更多层
   - 全部微调

3. 尝试更大的模型
   - BERT-Large
   - RoBERTa
   - DeBERTa
```

### 4.3 训练技巧

```
1. 学习率调度
   - Warmup + 线性衰减
   - 余弦退火

2. 梯度累积
   - 模拟大batch size

3. 早停
   - 监控验证集指标

4. 模型集成
   - 多模型投票
```

### 4.4 后处理

```
1. 阈值调整
   - 不使用argmax
   - 根据业务需求调整

2. 规则增强
   - 关键词匹配
   - 规则引擎

3. 级联分类
   - 粗分类 + 细分类
```

---

## 5. 完整评估流程

```
1. 加载模型和测试数据
   ↓
2. 运行评估脚本
   ↓
3. 查看整体指标
   - 准确率是否满足要求？
   - F1分数是否达标？
   ↓
4. 分析混淆矩阵
   - 哪些类别容易混淆？
   - 是否有系统性错误？
   ↓
5. 查看错误案例
   - 找出典型错误
   - 分析错误原因
   ↓
6. 决定改进方向
   - 需要更多数据？
   - 需要调整超参数？
   - 需要改进模型？
   ↓
7. 迭代优化
   ↓
8. 重新评估
```

---

## 6. 评估脚本使用示例

```python
# 快速评估
from evaluate_model import evaluate_model, plot_confusion_matrix

# 评估模型
results, conf_matrix, labels, preds = evaluate_model(
    model=test_model,
    test_loader=test_loader,
    num_classes=10,
    class_names=['退货', '查询', '投诉', ...]
)

# 查看结果
print(f"准确率: {results['整体指标']['准确率']:.4f}")
print(f"F1分数: {results['加权平均']['F1-Score']:.4f}")

# 绘制混淆矩阵
plot_confusion_matrix(conf_matrix, class_names)
```

---

## 附录：常用评估命令

```bash
# 运行完整评估
python evaluate_model.py

# 只测试准确率
python -c "from evaluate_model import quick_eval; quick_eval()"

# 生成混淆矩阵
python -c "from evaluate_model import plot_confusion_matrix; plot_confusion_matrix(...)"

# 错误分析
python -c "from evaluate_model import analyze_errors; analyze_errors(...)"
```

---

*更新时间: 2025-03-12*
