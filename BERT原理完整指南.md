# BERT 原理完整指南

> 涵盖预训练、微调、运行（推理）全流程

---

## 目录

1. [BERT 运行（推理）原理](#1-bert-运行推理原理)
2. [BERT 预训练原理](#2-bert-预训练原理)
3. [BERT 微调原理](#3-bert-微调原理)
4. [三种流程对比](#4-三种流程对比)

---

## 1. BERT 运行（推理）原理

### 1.1 什么是推理？

**推理** = 使用已经训练好的模型，对新数据进行预测。

类比：学生学完知识后，用学到的知识去解决考试题目。

### 1.2 推理流程

```
输入文本
    ↓
1. 分词 (Tokenization)
    ↓
2. 添加特殊标记 [CLS], [SEP]
    ↓
3. Embedding (Token + Position + Type)
    ↓
4. BERT Encoder (24层)
    ├─ Self-Attention (理解上下文)
    └─ Feed-Forward (提取特征)
    ↓
5. 取 [CLS] 位置的输出
    ↓
6. 分类层 (Linear)
    ↓
输出 Logits → 概率 → 预测结果
```

![BERT推理流程](bert-diagrams/bert-inference.png)

### 1.3 详细步骤

#### 步骤1: 分词

```python
# 输入
text = "我想退货"

# 分词
tokens = tokenizer.tokenize(text)
# ['我', '想', '退', '货']

# 添加特殊标记
tokens = ['[CLS]'] + tokens + ['[SEP]']
# ['[CLS]', '我', '想', '退', '货', '[SEP]']

# 转换为ID
input_ids = tokenizer.convert_tokens_to_ids(tokens)
# [101, 2869, 4285, 3736, 6443, 102]
```

#### 步骤2: Embedding

```python
# 三种Embedding相加

# 1. Token Embedding: 词本身的含义
# [101, 2869, ...] → [[0.1, 0.2, ...], [0.3, 0.1, ...], ...]

# 2. Position Embedding: 位置信息
# [0, 1, 2, 3, 4, 5] → [[0.01, 0.02, ...], [0.04, 0.05, ...], ...]

# 3. Token Type Embedding: 句子类型（单句全是0）
# [0, 0, 0, 0, 0, 0] → [[0.1, 0.1, ...], [0.1, 0.1, ...], ...]

# 最终Embedding = 三者相加
# shape: [batch_size, seq_len, 1024]
```

#### 步骤3: BERT Encoder (24层)

每一层包含两个子层：

**子层1: Self-Attention（让每个token看到其他token）**

```python
# 通俗理解：聊天时互相听取对方的意见

# 输入: "我想退货"
# 每个token只知道自己
['我', '想', '退', '货']

# Self-Attention后，每个token融合了上下文
# "退货" 看到了前面的 "我想"
# 理解为 "我要退货" 而不是单纯的两个词

# 计算过程：
Q = x @ W_q  # Query（查询）
K = x @ W_k  # Key（键）
V = x @ W_v  # Value（值）

# 注意力分数 = Q @ K^T / sqrt(d_k)
attn_scores = torch.matmul(Q, K.transpose(-2, -2)) / sqrt(d_k)

# Softmax得到权重
attn_weights = softmax(attn_scores)

# 加权求和
output = attn_weights @ V
```

![Self-Attention机制](bert-diagrams/self-attention.png)

**子层2: Feed-Forward（对每个token的向量做非线性变换）**

```python
# 通俗理解：听完信息后的思考加工

# 输入: [batch, seq_len, 1024]
# 线性变换 + 激活 + 线性变换
x = Linear(1024 → 4096)(x)
x = GELU(x)
x = Linear(4096 → 1024)(x)

# 输出: [batch, seq_len, 1024]

# 残差连接（保留原始信息）
output = x + input
```

**为什么要24层？**

```
第1层:  理解词之间简单关系
        "退货" 知道 "想" 在它前面

第12层: 理解短语和句子结构
        "想退货" 被识别为一个动作

第24层: 理解完整语义和意图
        整句话 = "退货意图"
```

#### 步骤4: 输出

```python
# BERT输出
sequence_output = bert(input_ids, attention_mask)
# shape: [batch, seq_len, 1024]
# 每个token都有一个1024维的向量

# 取 [CLS] 位置的输出（包含整句语义）
pooled_output = sequence_output[:, 0, :]
# shape: [batch, 1024]

# 分类层
logits = classifier(pooled_output)
# shape: [batch, num_classes]
# 例如: [[2.3, -1.2, 0.5]]  三个意图类别的分数

# 转换为概率
probs = softmax(logits)
# [[0.84, 0.12, 0.04]]

# 预测结果
pred_class = argmax(probs)
# 0 (退货意图)
```

### 1.4 你的代码中的推理

```python
# torch_bert.py 第57-62行
def forward(self, ids, mask):
    # BERT编码
    _, outs = self.bert(input_ids=ids, attention_mask=mask, return_dict=False)
    # outs: [batch, 1024]  [CLS]位置的输出

    # Dropout
    pooled_outs = self.dropout(outs)

    # 分类层
    logits = self.fc(pooled_outs)
    # logits: [batch, num_classes]  原始分数，未经过softmax

    return logits
```

---

## 2. BERT 预训练原理

### 2.1 什么是预训练？

**预训练** = 在海量无标注文本上训练BERT，让它学会理解语言的基本规律。

类比：上大学接受通识教育，学习各种基础知识（数学、语文、英语...）

### 2.2 预训练的两个任务

#### 任务1: MLM (Masked Language Modeling) 掩码语言模型

**目标**: 随机mask掉15%的token，让BERT预测被mask的词。

```python
# 原始文本
text = "我想退货"

# 随机Mask 15%
masked_text = "我 想 货"  # mask了"退"
# 或者: "我  想 退货"  # mask了"退"和"货"

# 输入到BERT
input_ids = tokenizer(masked_text)
# [101, 2869, 103, 6443, 102]  # 103是[mask]

# BERT输出预测
logits = bert(input_ids)
# shape: [batch, seq_len, vocab_size]
# logits[0, 2, :]  位置2预测每个token的分数

# 计算损失（只计算被mask的位置）
loss = CrossEntropyLoss(logits[mask_positions], true_tokens)
```

**Mask策略**：

```
80%: 替换为 [MASK]
10%: 替换为随机token
10%: 保持不变

例子："我想退货"

80%情况: "我[MASK]退货"  → 预测"想"
10%情况: "我吃退货"    → 预测"想"
10%情况: "我想退货"    → 预测"想"
```

**为什么要这样设计？**

- `[MASK]`：让模型学会根据上下文预测
- 随机替换：让模型不依赖特殊标记
- 保持不变：让模型学习词的位置信息

#### 任务2: NSP (Next Sentence Prediction) 下一句预测

**目标**: 判断句子B是否是句子A的下一句。

```python
# 正例（IsNext=1）
sentence_A = "今天天气很好"
sentence_B = "我去公园散步"
# B确实是A的下一句

# 负例（IsNext=0）
sentence_A = "今天天气很好"
sentence_B = "人工智能很强"
# B是随机句子，不是A的下一句

# 输入格式
input_text = "[CLS]今天天气很好[SEP]我去公园散步[SEP]"

# BERT编码
sequence_output, pooled_output = bert(input_text)

# 取[CLS]位置的输出做分类
nsp_logits = nsp_classifier(pooled_output)
# shape: [batch, 2]  [IsNext分数, NotNext分数]

# 计算损失
loss = CrossEntropyLoss(nsp_logits, [1])  # 1表示IsNext
```

![BERT预训练任务](bert-diagrams/bert-pretraining.png)

### 2.3 预训练损失

```python
# 总损失 = MLM损失 + NSP损失
total_loss = mlm_loss + nsp_loss

# MLM损失示例
masked_logits = bert(masked_input)[mask_positions]  # 被mask位置的预测
true_tokens = [2869, 4285]  # 真实的token ID

mlm_loss = CrossEntropyLoss(masked_logits, true_tokens)
# 例如: -log(softmax(logits)[correct_token])

# NSP损失示例
nsp_logits = [2.3, -1.2]  # [IsNext分数, NotNext分数]
nsp_label = 1  # IsNext

nsp_loss = CrossEntropyLoss(nsp_logits, nsp_label)
# = -log(exp(2.3) / (exp(2.3) + exp(-1.2)))

# 总损失
total_loss = mlm_loss + nsp_loss
```

### 2.4 预训练数据流

```
海量文本（维基百科、书籍等）
    ↓
随机Mask 15%的token (MLM)
+ 构造句子对 (NSP)
    ↓
BERT前向传播
    ├─ Self-Attention × 24层
    └─ Feed-Forward × 24层
    ↓
输出预测
    ├─ MLM: 预测被mask的token
    └─ NSP: 预测是否下一句
    ↓
计算损失 (MLM + NSP)
    ↓
反向传播（计算梯度）
    ↓
更新参数（AdamW优化器）
    ↓
重复100万步...
```

### 2.5 预训练规模

| 模型 | 参数量 | 训练数据 | 训练步数 | 训练时间 |
|-----|--------|---------|---------|---------|
| BERT-Base | 110M | 维基百科 + BookCorpus | 1M步 | 4天 (16 TPU) |
| BERT-Large | 340M | 维基百科 + BookCorpus | 1M步 | 4天 (64 TPU) |

---

## 3. BERT 微调原理

### 3.1 什么是微调？

**微调** = 在预训练模型基础上，用特定任务的标注数据进行训练。

类比：大学毕业后，参加职业技能培训，快速掌握特定工作技能。

### 3.2 为什么微调有效？

```
预训练学到的知识：
- 语法规则
- 语义理解
- 上下文关系
- 世界知识

↓ 只需要少量数据

微调适应特定任务：
- 意图分类
- 命名实体识别
- 情感分析
- 问答系统
```

**优势**：

| 从头训练 | 微调 |
|---------|------|
| 需要100万+标注数据 | 只需几百~几千条 |
| 训练数天~数周 | 训练数小时~数天 |
| 需要多GPU/TPU | 单GPU即可 |

### 3.3 微调架构（你的意图分类任务）

```
输入: "我想退货"
    ↓
BERT编码（大部分层冻结）
    ↓
[CLS]向量: [1024维]
    ↓
分类层: Linear(1024 → num_classes)
    ↓
输出: [2.3, -1.2, 0.5]  三个意图类别的分数
    ↓
预测: 退货意图 (类别0)
```

### 3.4 冻结策略（你的代码）

```python
# torch_bert.py 第37-53行

# 只训练最后5层 + 分类层，其他层冻结
free_layers_start = ['encoder.layer.19', 'encoder.layer.20',
                     'encoder.layer.21', 'encoder.layer.22', 'encoder.layer.23']

for name, param in self.bert.named_parameters():
    param.requires_grad = False  # 默认冻结
    for layer in free_layers_start:
        if name.startswith(layer):
            param.requires_grad = True  # 解冻最后5层
            break
```

**为什么要冻结？**

```
层0-18: 冻结
├─ 保留预训练的语言理解能力
└─ 减少参数更新量，防止过拟合

层19-23 + 分类层: 可训练
└─ 适应特定任务（意图分类）
```

**可训练参数量**：

```
全部参数: ~340M
可训练参数: ~20M (最后5层 + 分类层)
比例: 约6%
```

### 3.5 微调损失计算

```python
# torch_bert.py 第178-179行

# 前向传播
ybar = my_model(input_ids, input_mask)
# ybar: [batch, num_classes]
# 例如: [[2.3, -1.2, 0.5],  第1句预测
#       [-0.8, 3.1, 0.2]]   第2句预测

# 真实标签
y = [0, 1]  # 第1句是类别0(退货)，第2句是类别1(查询)

# 计算损失
loss = crit(ybar, y)  # CrossEntropyLoss

# 内部计算过程：
# 1. Softmax: logits → probs
#    [[2.3, -1.2, 0.5]] → [[0.84, 0.03, 0.13]]
#
# 2. CrossEntropy: -log(正确类别的概率)
#    第1句: -log(0.84) = 0.17
#    第2句: -log(0.92) = 0.08
#
# 3. 平均
#    loss = (0.17 + 0.08) / 2 = 0.125
```

### 3.6 反向传播与参数更新

```python
# 反向传播（第181行）
loss.backward()
# 计算所有requires_grad=True的参数的梯度

# 参数更新（第167行 + 第182行）
opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, my_model.parameters()), lr=1e-5)

# 每个batch更新一次
opt.step()
```

**AdamW更新示例**：

```python
# 假设某个参数 W = 0.5，梯度 = -0.08

# 1. 权重衰减
W = 0.5 * (1 - 1e-5 * 0.01) = 0.4999995

# 2. 梯度的指数移动平均（一阶矩）
m = 0.9 * 0 + 0.1 * (-0.08) = -0.008

# 3. 梯度平方的指数移动平均（二阶矩）
v = 0.999 * 0 + 0.001 * (0.0064) = 0.0000064

# 4. 偏差修正
m_hat = -0.008 / (1 - 0.9^1) = -0.08
v_hat = 0.0000064 / (1 - 0.999^1) = 0.0064

# 5. 更新参数
W_new = 0.4999995 - 1e-5 * (-0.08) / sqrt(0.0064)
      = 0.4999995 + 0.000032
      = 0.5000315

# 参数略微增加，因为梯度是负的
# 下次预测正确类别时，分数会更高
```

### 3.7 微调训练循环（你的代码）

```python
# torch_bert.py 第171-184行

my_model.train()  # 设置为训练模式（启用dropout）

for ep in range(num_eps):  # 20个epoch
    ep_loss = 0

    for step, batch in enumerate(train_xy):
        # 准备数据
        input_ids, input_mask, y = batch
        input_ids = input_ids.to(DEVICE)
        input_mask = input_mask.to(DEVICE)
        y = y.to(DEVICE)

        # 前向传播
        ybar = my_model(input_ids, input_mask)
        # ybar: [batch, num_classes]

        # 计算损失
        loss = crit(ybar, y)
        ep_loss += loss

        # 反向传播
        loss.backward()

        # 更新参数
        opt.step()
        # 注意：这里没有zero_grad()，可能是之前漏掉了
        # 标准做法：optimizer.zero_grad() 在每个batch开始前调用

    print(f'Epoch {ep}, Loss: {ep_loss / (step + 1):.3f}')
```

**标准训练循环**（建议修改）：

```python
my_model.train()

for ep in range(num_eps):
    ep_loss = 0

    for step, batch in enumerate(train_xy):
        input_ids, input_mask, y = batch
        input_ids, input_mask, y = input_ids.to(DEVICE), input_mask.to(DEVICE), y.to(DEVICE)

        # 清空梯度
        opt.zero_grad()

        # 前向传播
        ybar = my_model(input_ids, input_mask)

        # 计算损失
        loss = crit(ybar, y)

        # 反向传播
        loss.backward()

        # 梯度裁剪（防止梯度爆炸）
        torch.nn.utils.clip_grad_norm_(my_model.parameters(), max_norm=1.0)

        # 更新参数
        opt.step()

        ep_loss += loss.item()

    print(f'Epoch {ep}, Loss: {ep_loss / (step + 1):.3f}')

    # 验证
    val_loss, val_acc = evaluate(my_model, test_xy)
    print(f'Val Loss: {val_loss:.3f}, Val Acc: {val_acc:.3f}')
```

### 3.8 微调超参数

| 超参数 | 你的代码 | 常用值 |
|-------|---------|--------|
| 学习率 | 1e-5 | 1e-5 ~ 5e-5 |
| Batch Size | 64 | 16 ~ 64 |
| Epochs | 20 | 3 ~ 10 |
| 优化器 | AdamW | AdamW |
| 权重衰减 | 默认 | 0.01 |
| 冻结层数 | 前19层 | 前6~18层 |

---

## 4. 三种流程对比

![BERT三种流程对比](bert-diagrams/bert-three-processes.png)

### 4.1 核心区别

| 维度 | 预训练 (Pre-training) | 微调 (Fine-tuning) | 运行 (Inference) |
|-----|---------------------|-------------------|-----------------|
| **目标** | 学习通用语言表示 | 适应特定任务 | 对新数据预测 |
| **数据** | 海量无标注文本 | 少量标注数据 | 单个输入 |
| **任务** | MLM + NSP | 分类/NER等 | - |
| **参数更新** | 全部参数 | 部分/全部参数 | 不更新 |
| **计算量** | 巨大（多天，多GPU） | 中等（数小时） | 小（毫秒级） |
| **输出** | 预训练模型 | 任务模型 | 预测结果 |

### 4.2 完整流程图

```
预训练阶段
┌─────────────────────────────────────────────────┐
│ 海量无标注文本                                    │
│  ↓                                              │
│ 随机Mask + 构造句子对                            │
│  ↓                                              │
│ BERT 24层Encoder                                │
│  ↓                                              │
│ MLM预测 + NSP预测                               │
│  ↓                                              │
│ Loss = MLM_Loss + NSP_Loss                     │
│  ↓                                              │
│ 反向传播 → 更新全部参数 (AdamW)                 │
│  ↓                                              │
│ 重复100万步...                                  │
│  ↓                                              │
└─────────────────────────────────────────────────┘
         ↓
    预训练BERT模型
         ↓
┌─────────────────────────────────────────────────┐
│ 微调阶段                                          │
│ 任务标注数据 ("我想退货" → "退货意图")            │
│  ↓                                              │
│ BERT编码（冻结前19层，只更新后5层）              │
│  ↓                                              │
│ 分类层 (Linear 1024 → num_classes)              │
│  ↓                                              │
│ Loss = CrossEntropyLoss(logits, labels)         │
│  ↓                                              │
│ 反向传播 → 更新部分参数 (AdamW, lr=1e-5)        │
│  ↓                                              │
│ 重复20个epoch...                                │
│  ↓                                              │
└─────────────────────────────────────────────────┘
         ↓
    微调后的任务模型
         ↓
┌─────────────────────────────────────────────────┐
│ 运行阶段                                          │
│ 新输入 ("我要退款")                              │
│  ↓                                              │
│ BERT编码（不更新参数）                           │
│  ↓                                              │
│ 分类层                                          │
│  ↓                                              │
│ 输出logits → softmax → 预测结果                  │
│  ↓                                              │
│ "退货意图" (置信度92%)                           │
└─────────────────────────────────────────────────┘
```

### 4.3 数据流对比

**预训练**：
```
无标注文本 → Mask → BERT → 预测 → Loss → 梯度 → 更新
    (亿级)     (15%)   (24层)  (MLM+NSP)           (全部参数)
```

**微调**：
```
标注数据 → BERT → 分类层 → Loss → 梯度 → 更新
 (几千)   (冻结前19层)       (部分参数)
```

**运行**：
```
新输入 → BERT → 分类层 → Logits → 概率 → 预测
 (1个)   (不更新)
```

### 4.4 损失函数对比

**预训练损失**：
```python
# 两个任务
mlm_loss = CrossEntropyLoss(masked_logits, true_tokens)
nsp_loss = CrossEntropyLoss(nsp_logits, nsp_labels)

# 总损失
total_loss = mlm_loss + nsp_loss
```

**微调损失**：
```python
# 单个任务
loss = CrossEntropyLoss(logits, labels)
```

**运行**：
```python
# 不计算损失
logits = model(input_ids)
probs = softmax(logits)
pred = argmax(probs)
```

---

## 总结

### 关键要点

1. **预训练**：
   - 在海量无标注文本上学习通用语言知识
   - 两个任务：MLM（预测被mask的词）+ NSP（判断句子顺序）
   - 输出：预训练BERT模型

2. **微调**：
   - 在预训练基础上，用少量标注数据适应特定任务
   - 冻结底层参数，只更新顶层
   - 输出：任务专用模型

3. **运行**：
   - 使用训练好的模型对新数据预测
   - 不更新参数，只做前向传播
   - 输出：预测结果

### 通俗类比

```
预训练 = 大学通识教育（学习广泛知识）
微调   = 职业技能培训（掌握特定工作技能）
运行   = 实际工作（用学到的技能解决问题）
```

### 你的代码流程

```python
# 1. 使用预训练的BERT
BASE_MODEL = BertModel.from_pretrained('./models/bert/chinese_bert_py/')

# 2. 构建微调模型
class BertTC(nn.Module):
    def __init__(self, nc):
        self.bert = BASE_MODEL
        # 冻结前19层
        # 只训练后5层 + 分类层
        self.fc = nn.Linear(1024, nc)

# 3. 微调训练
model = BertTC(nc=num_classes)
optimizer = AdamW(model.parameters(), lr=1e-5)
criterion = CrossEntropyLoss()

for epoch in range(20):
    for batch in train_loader:
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

# 4. 保存微调模型
torch.save(model.state_dict(), 'bert_ft.pth')

# 5. 运行推理
model.load_state_dict(torch.load('bert_ft.pth'))
model.eval()
logits = model(new_input_ids)
pred = logits.argmax(dim=-1)
```

---

*文档生成时间: 2025-03-12*
