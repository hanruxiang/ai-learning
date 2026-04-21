# LLM 训练与微调核心知识

## 目录

1. [模型推理：从文本到向量的完整流程](#1-模型推理从文本到向量的完整流程)
2. [Tokenizer 的角色：只管整数，不管向量](#2-tokenizer-的角色只管整数不管向量)
3. [FFN 的作用：独立思考与非线性变换](#3-ffn-的作用独立思考与非线性变换)
4. [LLM 训练全流程：预训练→SFT→对齐](#4-llm-训练全流程预训练sft对齐)
5. [无监督学习在训练中的位置](#5-无监督学习在训练中的位置)
6. [奖励模型训练详解](#6-奖励模型训练详解)
7. [LoRA 微调原理](#7-lora-微调原理)
8. [意图识别评估与数据挖掘](#8-意图识别评估与数据挖掘)

---

## 1. 模型推理：从文本到向量的完整流程

```
文字 "你好"
  │
  ▼  Tokenizer（代码里手动做的）
整数 108386
  │
  ▼  Embedding 层（模型内部自动做的）
向量 [0.12, -0.34, 0.56, ..., 0.78]   ← 1536维浮点数
  │
  ▼  Transformer 层（28层）
向量 [0.01, 0.89, -0.23, ..., 0.45]
  │
  ▼  lm_head 层（模型内部）
整数 3837  ← 预测出的下一个 token
  │
  ▼  Tokenizer（代码里手动做的）
文字 "，"
```

代码中 `model.generate(**inputs)` 内部帮用户做了所有事：

```python
# 模型内部实际执行过程
embeddings = self.embed(input_ids)   # 整数 → 向量
hidden = self.transformer(embeddings) # 向量 → 向量（28层计算）
logits = self.lm_head(hidden)        # 向量 → 概率分布
next_token = argmax(logits)           # 概率 → 整数
```

---

## 2. Tokenizer 的角色：只管整数，不管向量

```python
inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
```

这一步做的是**文本到整数 ID 的映射**，不是向量转换。

```
文字: "<|im_start|>system\n你是一个有帮助的AI助手。<|im_end|>..."
  │
  ▼  Tokenizer
整数: [151644, 8948, 872, 198, 1134, 539, 330, ...]
  │
  ▼  return_tensors="pt"（只是包装成 PyTorch tensor 格式）
tensor([[151644, 8948, 872, 198, 1134, 539, 330, ...]])
```

`return_tensors="pt"` 只是告诉 tokenizer 返回 PyTorch tensor 类型，数据本身还是整数。整数变向量是后续 `model.generate()` 内部的 embedding 层做的事。

验证方式：

```python
inputs = tokenizer(input_text, return_tensors="pt")
print(inputs["input_ids"].dtype)  # torch.int64 ← 整数类型，不是浮点
```

---

## 3. FFN 的作用：独立思考与非线性变换

Transformer 每一层有两步操作：

```
输入向量
    │
    ▼
Attention（注意力）    ← 和其他 token 交互信息："上下文里谁跟我有关？"
    │
    ▼
FFN（前馈网络）        ← 每个位置独立计算："我自己的信息怎么处理？"
    │
    ▼
输出向量
```

### FFN 具体结构

```python
FFN(x) = ReLU(x · W1 + b1) · W2 + b2
```

```
输入: 1536维向量
  │
  ▼  W1: 1536 → 6144（升维，变宽）
ReLU 激活（把负数变0，引入非线性）
  │
  ▼  W2: 6144 → 1536（降维，变回原大小）
输出: 1536维向量
```

### 与 Attention 的分工

以 `"猫 坐在 垫子 上"` 为例：

```
Attention 阶段:
  "猫" 看到了 "坐在" 和 "垫子"
  → 知道这里的猫是坐着的猫（信息搬运）

FFN 阶段:
  "猫" 拿到这些信息后独立处理
  → 把"坐着的猫"这个语义特征强化并存储到向量中
  → 其他 token 各自做同样的事，互不影响（信息加工）
```

### 为什么不能只有 Attention

Attention 本质是**线性操作**（加权求和），没有非线性变换能力：

- 只有 Attention → 模型等价于一个大矩阵乘法 → 表达能力有限
- 加了 FFN → 中间有 ReLU 非线性激活 → 能拟合复杂函数

类比：
- Attention = 开会交流，互相传递信息
- FFN = 会后各自回去消化思考，把信息内化成自己的知识

### 升维的意义

FFN 中间层一般是输入的 4 倍宽（1536 → 6144）：
- 1536 维空间里某些概念可能挤在一起
- 升到 6144 维后，空间变大，概念之间分得更开
- ReLU 激活后只保留有用的维度，丢弃其他的
- 降回 1536 维，信息更干净了

---

## 4. LLM 训练全流程：预训练→SFT→对齐

### 4.1 预训练（Pretraining）

- **输入**：海量无标注文本（网页、书籍、代码、论文）
- **目标**：下一个 token 预测（Next Token Prediction）
- **产出**：基座模型（Base Model）— 会续写文本，但不会对话

```
输入: "中国的首都是"
输出: "北京"（概率最高的下一个token）
```

### 4.2 有监督微调（SFT, Supervised Fine-Tuning）

- **输入**：高质量问答对（问题 + 标准回答）
- **目标**：学会"听指令、给回答"的格式
- **产出**：对话模型 — 能按指令交互

```
输入: <|im_start|>user\n你是谁？<|im_end|><|im_start|>assistant
输出: 我是Qwen大语言模型...<|im_end|>
```

### 4.3 人类偏好对齐（RLHF / DPO）

**RLHF（基于人类反馈的强化学习）：**
1. 训练奖励模型 — 人类给模型回答打分，训练一个打分器
2. PPO 优化 — 用奖励模型的分数引导模型生成更好的回答

**DPO（直接偏好优化）** — 更简单，跳过奖励模型：
- **输入**：同一个问题的两个回答（一个好一个差）
- **目标**：让模型倾向于生成好的回答

### 4.4 后续可选项

| 阶段 | 目的 | 方法 |
|------|------|------|
| 知识蒸馏 | 用大模型教小模型 | 用大模型的输出做 SFT 数据 |
| RLAIF | 用 AI 代替人类打分 | GPT-4 等给回答打分，替代人工 |
| 迭代 DPO | 持续提升质量 | 多轮收集偏好数据，反复 DPO |
| 系统提示词微调 | 学会角色扮演 | 加入 system prompt 的训练数据 |

### 一句话总结

```
预训练 → 给模型知识（会说话）
  ↓
SFT → 给模型规矩（会对话）
  ↓
RLHF/DPO → 给模型价值观（说好话）
```

---

## 5. 无监督学习在训练中的位置

预训练就是无监督学习，两者是同一个东西。

```
预训练 = 无监督学习（Unsupervised Learning）
SFT    = 有监督学习（Supervised Learning）
```

### 为什么预训练是无监督？

- **数据没有标签** — 网页、书籍、代码都是纯文本，没有人标注"标准答案"
- **任务自动生成标签** — 把文本往后移一个 token，前半段当输入，最后一个 token 就是"标签"

```
原始文本: "今天 天气 很 好 我们 去 公园 散步"

自动拆成:
  输入:   "今天 天气 很 好 我们 去 公园"
  标签:   "散步"    ← 天然的下一个词

  输入:   "今天 天气 很 好 我们 去"
  标签:   "公园"
```

模型不需要人工标注，文本本身就能自监督，所以也叫**自监督学习（Self-Supervised Learning）**。

### 对比

| 阶段 | 学习方式 | 数据 | 人工成本 |
|------|---------|------|---------|
| 预训练 | 无监督（自监督） | 互联网随意抓 | 几乎为零 |
| SFT | 有监督 | 人工写问答对 | 非常高 |
| RLHF/DPO | 有监督（偏好） | 人工对比打分 | 最高 |

---

## 6. 奖励模型训练详解

### 整体流程

```
人工标注 (几千条排序)
    → 训练奖励模型 (一个裁判)
        → 用裁判指导强化学习 (百万次自动反馈)
```

### 第一步：收集偏好数据

让 SFT 模型对同一个问题生成多个回答，人工排序：

```
问题: "解释什么是量子纠缠"
  回答A: 详细准确（人类排序第一）
  回答B: 粗略但有错
  回答C: 敷衍或有害
```

收集上万条这样的排序数据构成训练集。

### 第二步：训练奖励模型

奖励模型是一个"打分器"，输入 (问题, 回答)，输出一个分数：

```
输入: ("解释什么是量子纠缠", 回答A)  → 输出: 4.2 分
输入: ("解释什么是量子纠缠", 回答C)  → 输出: 0.8 分
```

损失函数核心：好的回答分数必须高于差的回答：

```python
score_good = reward_model(question, chosen_answer)   # 比如 4.2
score_bad  = reward_model(question, rejected_answer) # 比如 0.8
loss = -log(sigmoid(score_good - score_bad))
```

模型结构：

```
问题 + 回答
    │
    ▼
[基座模型的 Transformer]         ← 复用预训练模型的编码能力
    │
    ▼
[一个线性层 Linear(1536, 1)]    ← 把 1536 维向量压成 1 个分数
    │
    ▼
标量分数 (reward score)
```

就比普通语言模型多了一个 1 维输出头，其他完全一样。

### 第三步：用奖励模型指导强化学习（PPO）

```python
for 问题 in 训练集:
    回答 = 语言模型.generate(问题)
    分数 = 奖励模型.score(问题, 回答)  # 裁判打分

    # 根据分数调整语言模型的参数
    # 分数高 → 强化这种回答方式
    # 分数低 → 抑制这种回答方式
    loss = -PPO_objective(语言模型, 奖励模型)
```

### 奖励模型为什么能"打分"

奖励模型本身什么都不"理解"，它只是从人类偏好数据中**学到了模式**：

- 人类喜欢：有细节的 > 敷衍的
- 人类喜欢：正确的 > 错误的
- 人类喜欢：有结构的 > 乱七八糟的
- 人类喜欢：安全的 > 有害的

Transformer 的注意力机制在参数里捕捉到了这些模式。

### 奖励模型的局限性

```
标注员觉得"回答越长越好" → 模型写废话
标注员喜欢"客气语气"     → 模型过于讨好
标注员没发现错误信息     → 模型一本正经胡说八道（幻觉）
```

奖励模型是**人类偏好的放大器**，不是真理判断器。

---

## 7. LoRA 微调原理

### 核心思想

LoRA 利用低秩假设：模型从"不会对话"到"会对话"，参数的变化 ΔW 可以用很低秩的小矩阵近似。

```python
# 普通微调：直接改原始权重 W
y = (W + ΔW) · x        ΔW 要训练 236万参数

# LoRA：W 冻结不动，旁边并一个 A·B
y = W · x + B · A · x      B·A 只训练 2.4万参数 (r=8时)

# 推理时合并，不增加推理开销
y = (W + B·A) · x
```

其中：
- `W`：原始权重矩阵 (1536 x 1536 = 236万参数)，**冻结不训练**
- `A`：降维矩阵 (r x 1536)，**可训练**
- `B`：升维矩阵 (1536 x r)，**可训练**
- `r`：秩（rank），一般取 8~64

### 与 QKV 的关系

LoRA **就是用在 QKV 的权重矩阵上**的：

```python
# QKV 本身就是矩阵乘法
Q = Wq · x
K = Wk · x
V = Wv · x

# 加上 LoRA 后
Q = (Wq + Bq·Aq) · x    ← Wq 冻结，Bq·Aq 可训练
K = (Wk + Bk·Ak) · x    ← Wk 冻结，Bk·Ak 可训练
V = (Wv + Bv·Av) · x    ← 可选
```

### 为什么主要加在 Q 和 K 上

- Q 决定"我要找什么" — 不同任务关注的东西不同，变化最大
- K 决定"我是什么" — 不同任务需要强调不同的特征
- V 决定"我提供什么信息" — 变化相对小
- FFN 也可以加 LoRA，但参数量增大，性价比不高

### 与其他冻结参数方法的区别

| 方法 | 做法 | 特点 |
|------|------|------|
| LoRA | 在权重旁加 A·B 小矩阵 | 精度高，推理无额外开销 |
| Adapter | 在层之间插入小 MLP | 推理有额外计算 |
| Prompt Tuning | 在输入前加可训练 token | 不改模型结构 |
| 冻结前几层 | 只微调最后几层 | 效果受限 |

| 对比项 | 普通微调 | LoRA |
|--------|---------|------|
| 训练参数量 | 全部 (1.54B) | ~1% |
| 显存需求 | 高 | 低 |
| 效果 | 最好 | 接近普通微调 |
| 多任务 | 不行，权重互相覆盖 | 可以，每任务一个 LoRA |
| 推理开销 | 无 | 无（合并后） |

### 一句话类比

- 普通微调 = 整本书重新改写一遍
- LoRA = 书旁边贴几张便利贴，标注修改内容

---

## 8. 意图识别评估与数据挖掘

### 数据清洗

数仓原始数据清洗流程：

```sql
-- 去噪音
SELECT * FROM raw_feedback
WHERE user_input IS NOT NULL
  AND LENGTH(TRIM(user_input)) > 1
  AND user_feedback IS NOT NULL
  AND model_intent IS NOT NULL
  AND session_time > DATE_SUB(NOW(), 90)
  AND user_id NOT IN (
      SELECT user_id FROM raw_feedback
      GROUP BY user_id HAVING COUNT(*) > 100
  );

-- 意图标签统一（建立映射表）
CREATE TABLE intent_mapping (
    raw_feedback_intent   VARCHAR,  -- 用户反馈的原始说法
    canonical_intent      VARCHAR   -- 标准意图名
);
```

### 准确率验证

```sql
-- 整体准确率
SELECT
    COUNT(*) AS total_feedback,
    SUM(CASE WHEN user_feedback = 'correct' THEN 1 ELSE 0 END) / COUNT(*) AS accuracy
FROM clean_feedback;

-- 每个意图的准确率
SELECT
    model_intent,
    SUM(CASE WHEN user_feedback = 'correct' THEN 1 ELSE 0 END) * 100.0 / COUNT(*) AS accuracy_pct
FROM clean_feedback
GROUP BY model_intent
ORDER BY accuracy_pct ASC;

-- 混淆矩阵：哪些意图容易被搞混
SELECT
    model_intent,
    standard_feedback_intent,
    COUNT(*) AS confusion_cnt,
    ANY_VALUE(user_input) AS example_input
FROM clean_feedback f
JOIN intent_mapping m ON f.feedback_intent = m.raw_feedback_intent
WHERE user_feedback = 'wrong' AND model_intent != m.canonical_intent
GROUP BY model_intent, standard_feedback_intent
ORDER BY confusion_cnt DESC;

-- 置信度校准
SELECT
    CASE
        WHEN model_confidence >= 0.9 THEN '0.9-1.0'
        WHEN model_confidence >= 0.7 THEN '0.7-0.9'
        WHEN model_confidence >= 0.5 THEN '0.5-0.7'
        ELSE '0-0.5'
    END AS confidence_bucket,
    SUM(CASE WHEN user_feedback = 'wrong' THEN 1 ELSE 0 END) * 100.0 / COUNT(*) AS actual_error_rate
FROM clean_feedback
GROUP BY confidence_bucket;
```

### 新意图挖掘

**方法一：从用户纠错中找已有意图库没覆盖的**

```sql
SELECT standard_feedback_intent, COUNT(*) AS cnt
FROM clean_feedback f
JOIN intent_mapping m ON f.feedback_intent = m.raw_feedback_intent
WHERE user_feedback = 'wrong'
  AND standard_feedback_intent NOT IN (SELECT intent_name FROM intent_catalog)
GROUP BY standard_feedback_intent
ORDER BY cnt DESC;
```

**方法二：对低置信度输入做文本聚类**

```python
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans

# 提取低置信度输入
df = pd.read_sql("""
    SELECT DISTINCT user_input, model_confidence
    FROM raw_feedback WHERE model_confidence < 0.5
""", connection)

# 向量化 + 聚类
encoder = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
vectors = encoder.encode(df["user_input"].tolist())
kmeans = KMeans(n_clusters=30, random_state=42)
df["cluster"] = kmeans.fit_predict(vectors)

# 每个聚类就是一个潜在的新意图候选
for cluster_id in range(30):
    cluster_data = df[df["cluster"] == cluster_id]
    print(f"聚类 {cluster_id}: {cluster_data['user_input'].head(10).tolist()}")
```

### 评估指标选择

| 阶段 | 方法 | 工具 |
|------|------|------|
| 开发阶段 | classification_report + 混淆矩阵 | sklearn |
| 边界测试 | LLM judge 辅助判断 | LLM API |
| 上线验证 | A/B 测试 + 用户纠错率 | 埋点统计 |
| 持续监控 | 每日准确率看板 | SQL + BI 工具 |
