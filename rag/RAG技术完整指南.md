# RAG 技术完整指南

> 检索增强生成（Retrieval-Augmented Generation）- 结合知识检索与LLM生成的混合架构

---

## 目录

1. [RAG 简介](#1-rag-简介)
2. [RAG 核心原理](#2-rag-核心原理)
3. [向量数据库与嵌入](#3-向量数据库与嵌入)
4. [RAG 架构流程](#4-rag-架构流程)
5. [高级优化技术](#5-高级优化技术)
6. [实战 Demo](#6-实战-demo)

---

## 1. RAG 简介

### 1.1 什么是 RAG？

**RAG (Retrieval-Augmented Generation)** = 检索 + 增强 + 生成

```
传统 LLM 的局限：
├── 知识截止日期限制
├── 幻觉问题（编造事实）
├── 无法访问私有数据
└── 无法引用信息来源

RAG 的解决方案：
├── 检索外部知识库
├── 基于事实生成回答
├── 支持实时更新数据
└── 可以引用来源
```

### 1.2 RAG vs Fine-tuning

| 维度 | RAG | Fine-tuning |
|-----|-----|-------------|
| **知识更新** | 实时（更新知识库） | 需要重新训练 |
| **数据需求** | 文档即可 | 需要训练数据 |
| **幻觉** | 低（基于检索） | 中等 |
| **成本** | 低 | 高 |
| **隐私** | 好（数据本地） | 风险（数据进模型） |
| **适用场景** | 知识问答、文档分析 | 特定任务、风格迁移 |

### 1.3 RAG 应用场景

```python
rag_applications = {
    "企业知识库": {
        "描述": "员工查询公司文档、政策、流程",
        "优势": "实时更新，无需重新训练"
    },
    "客服问答": {
        "描述": "基于产品手册回答客户问题",
        "优势": "准确引用官方信息，减少幻觉"
    },
    "法律咨询": {
        "描述": "检索法律条文和判例",
        "优势": "可引用具体法规，有据可依"
    },
    "医疗问答": {
        "描述": "基于医学文献回答健康问题",
        "优势": "结合权威来源，给出建议"
    },
    "代码助手": {
        "描述": "检索代码库生成代码",
        "优势": "基于项目实际代码风格"
    }
}
```

---

## 2. RAG 核心原理

### 2.1 RAG 工作流程

![RAG工作流程](rag-workflow-flowchart.png)

**流程图说明：**
- 🟠 **橙色**：用户输入（起点）
- 🔵 **蓝色**：检索阶段 - 问题转向量 → 向量数据库搜索 → 返回相关文档片段
- 🟢 **绿色**：增强阶段 - 将问题+检索到的文档组装成增强Prompt
- 🟣 **紫色**：生成阶段 - LLM基于上下文生成回答
- 🟢 **绿色**：最终答案（终点）

```
用户问题: "公司的请假政策是什么？"
    ↓
┌─────────────────────────────────────┐
│ 1. 检索阶段 (Retrieval)             │
├─────────────────────────────────────┤
│   问题 → 向量化 → 相似度搜索        │
│   ↓                                 │
│   找到相关文档片段                   │
│   └─ "员工请假管理办法.docx"        │
│   └─ "HR FAQ 页面"                  │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│ 2. 增强阶段 (Augmentation)          │
├─────────────────────────────────────┤
│   将问题 + 检索到的文档             │
│   组合成增强的 Prompt               │
│                                     │
│   Prompt = """                      │
│   请根据以下文档回答问题：           │
│   [文档1]: ...                      │
│   [文档2]: ...                      │
│                                     │
│   问题: 公司的请假政策是什么？       │
│   """                               │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│ 3. 生成阶段 (Generation)            │
├─────────────────────────────────────┤
│   LLM 基于检索到的上下文            │
│   生成准确的回答                    │
│                                     │
│   回答: "根据公司请假政策...         │
│   年假5-15天，需提前3天申请..."      │
└─────────────────────────────────────┘
```

### 2.2 为什么需要向量化？

![向量空间语义搜索](vector-space-semantic-search.png)

**图表说明：**
- 🔴 **红色区域**：关键词搜索 - 只能精确匹配词汇
- 🔵 **蓝色区域**：向量空间搜索 - 理解语义相似性
- 🟢 **绿色文档**：相关文档（包括同义词）
- 🟣 **紫色区域**：余弦相似度计算公式

```python
# 传统关键词搜索的问题
keyword_search = {
    "查询": "apple phone",
    "问题": "只能匹配包含 'apple' 和 'phone' 的文档",
    "局限": "无法理解 'iPhone' 是相同概念"
}

# 向量语义搜索的优势
vector_search = {
    "查询": "apple phone",
    "向量化": "[0.2, -0.5, 0.8, ..., 0.3]",
    "匹配": "可以找到包含 'iPhone'、'苹果手机' 的文档",
    "原因": "向量空间中，这些词的表示相近"
}

# 简化的向量空间示例
"""
        [水果: 苹果]
            ↑
            |
[手机: iPhone] ----- [手机: 苹果手机]
            |
            ↓
       [科技: Apple]

查询 "apple phone" 会找到整个区域的相关文档
"""
```

---

## 3. 向量数据库与嵌入

### 3.1 文本嵌入 (Embedding)

```python
# 文本 → 向量 转换过程

import sentence_transformers

# 1. 加载嵌入模型
model = sentence_transformers.SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

# 2. 文本转向量
text = "公司的年假政策是：工作1-5年5天，5-10年10天，10年以上15天"
embedding = model.encode(text)

# 3. 输出
print(f"向量维度: {embedding.shape}")  # (384,)
print(f"向量示例: {embedding[:5]}")    # [0.12, -0.34, 0.56, ...]
```

### 3.2 相似度计算

```python
import numpy as np

# 余弦相似度（最常用）
def cosine_similarity(vec1, vec2):
    """计算两个向量的余弦相似度"""
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    return dot_product / (norm1 * norm2)

# 示例
query_vec = model.encode("年假多少天")
doc1_vec = model.encode("年假5-15天")
doc2_vec = model.encode("公司地址在北京")

sim1 = cosine_similarity(query_vec, doc1_vec)  # ≈ 0.85 (高相似度)
sim2 = cosine_similarity(query_vec, doc2_vec)  # ≈ 0.12 (低相似度)

print(f"文档1相似度: {sim1:.2f}")  # 更相关
print(f"文档2相似度: {sim2:.2f}")
```

### 3.3 常用嵌入模型

| 模型 | 维度 | 特点 | 适用场景 |
|-----|------|------|---------|
| **text-embedding-3-small** | 1536 | OpenAI出品，高质量 | 通用 |
| **text-embedding-ada-002** | 1536 | 经典模型 | 通用 |
| **bge-base-zh-v1.5** | 768 | BAAI出品，中文优化 | 中文 |
| **m3e-base** | 768 | 中文多任务 | 中文 |
| **paraphrase-MiniLM-L12** | 384 | 轻量级，多语言 | 多语言 |

```python
# 使用 BGE 中文模型
from sentence_transformers import SentenceTransformer

# 加载模型
model = SentenceTransformer('BAAI/bge-base-zh-v1.5')

# 编码
sentences = [
    "年假有多少天？",
    "工作满一年有5天年假",
    "今天天气不错"
]

embeddings = model.encode(sentences)

# 计算相似度矩阵
from sklearn.metrics.pairwise import cosine_similarity

similarity_matrix = cosine_similarity(embeddings)
# [[1.00, 0.82, 0.15],   # 年假问题 vs 各句子
#  [0.82, 1.00, 0.12],   # 年假回答 vs 各句子
#  [0.15, 0.12, 1.00]]   # 天气 vs 各句子
```

### 3.4 向量数据库

```python
# 为什么需要向量数据库？

传统数据库问题:
├── PostgreSQL: 不支持高效向量搜索
├── MySQL: 没有向量索引
└── MongoDB: 不支持余弦相似度

向量数据库优势:
├── 专门优化的向量索引（HNSW, IVF）
├── 支持亿级向量的毫秒级搜索
├── 支持过滤条件（元数据过滤）
└── 可扩展性强
```

**主流向量数据库对比：**

| 数据库 | 特点 | 推荐场景 |
|-------|------|---------|
| **Chroma** | 轻量级，易用 | 原型开发、学习 |
| **FAISS** | Facebook出品，高性能 | 大规模搜索 |
| **Pinecone** | 托管服务，无需运维 | 生产环境 |
| **Milvus** | 开源，功能全 | 自建部署 |
| **Weaviate** | 支持多模态 | 图文混合搜索 |

---

## 4. RAG 架构流程

### 4.1 完整架构图

![RAG系统架构](rag-architecture-diagram.png)

**架构说明：**
- 🟠 **橙色椭圆**：用户输入问题（起点）
- 🔵 **蓝色区域**（检索阶段）：问题转向量 → 向量数据库搜索 → 返回相关文档片段
- 🟢 **浅蓝椭圆**（增强阶段）：将问题+检索到的文档组装成增强Prompt
- 🟣 **紫色椭圆**（生成阶段）：LLM基于上下文生成回答
- 🟢 **绿色椭圆**：返回最终答案+来源（终点）

这个图展示了RAG的核心流程：检索→增强→生成，也被称为RAG三阶段模式。

```
┌─────────────────────────────────────────────────────────────────┐
│                        RAG 系统架构                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  离线阶段（索引构建）                                            │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  文档知识库                                              │  │
│  │  ┌──────────┐ ┌──────────┐ ┌──────────┐                │  │
│  │  │ 文档1.pdf│ │ 文档2.doc│ │网页.html │                │  │
│  │  └──────────┘ └──────────┘ └──────────┘                │  │
│  │         ↓           ↓           ↓                       │  │
│  │  ┌──────────────────────────────────────────────────┐   │  │
│  │  │              文档加载与解析                        │   │  │
│  │  └──────────────────────────────────────────────────┘   │  │
│  │         ↓                                                 │  │
│  │  ┌──────────────────────────────────────────────────┐   │  │
│  │  │                  文本分块                          │   │  │
│  │  │  (Chunk: 500-1000 tokens, 重叠100 tokens)        │   │  │
│  │  └──────────────────────────────────────────────────┘   │  │
│  │         ↓                                                 │  │
│  │  ┌──────────────────────────────────────────────────┐   │  │
│  │  │                 向量化                            │   │  │
│  │  │  Embedding Model → 文档向量                       │   │  │
│  │  └──────────────────────────────────────────────────┘   │  │
│  │         ↓                                                 │  │
│  │  ┌──────────────────────────────────────────────────┐   │  │
│  │  │              存储到向量数据库                      │   │  │
│  │  │  向量 + 元数据 + 原始文本                         │   │  │
│  │  └──────────────────────────────────────────────────┘   │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                 │
│  在线阶段（查询处理）                                            │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  用户查询: "年假多少天？"                                  │  │
│  │         ↓                                                 │  │
│  │  ┌──────────────────────────────────────────────────┐   │  │
│  │  │              问题向量化                            │   │  │
│  │  │  Query → [0.2, -0.5, 0.8, ...]                   │   │  │
│  │  └──────────────────────────────────────────────────┘   │  │
│  │         ↓                                                 │  │
│  │  ┌──────────────────────────────────────────────────┐   │  │
│  │  │              向量检索（Top-K）                     │   │  │
│  │  │  余弦相似度 → 返回最相关的5个文档块               │   │  │
│  │  └──────────────────────────────────────────────────┘   │  │
│  │         ↓                                                 │  │
│  │  ┌──────────────────────────────────────────────────┐   │  │
│  │  │              Prompt 组装                          │   │  │
│  │  │  问题 + 检索到的上下文 → 增强Prompt               │   │  │
│  │  └──────────────────────────────────────────────────┘   │  │
│  │         ↓                                                 │  │
│  │  ┌──────────────────────────────────────────────────┐   │  │
│  │  │              LLM 生成                             │   │  │
│  │  │  基于上下文生成准确回答                           │   │  │
│  │  └──────────────────────────────────────────────────┘   │  │
│  │         ↓                                                 │  │
│  │  返回答案 + 引用来源                                       │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 4.2 文档分块策略

```python
# 分块是 RAG 成功的关键！

# 为什么需要分块？
# 1. 嵌入模型有长度限制（通常512 tokens）
# 2. 小块语义更聚焦，检索更准确
# 3. 需要重叠来保持上下文连贯性

# 策略1: 固定大小分块
def fixed_size_chunk(text, chunk_size=500, overlap=50):
    """固定大小分块，带重叠"""
    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap  # 有重叠

    return chunks

# 策略2: 按段落分块
def paragraph_chunk(text):
    """按段落分块"""
    chunks = text.split('\n\n')
    return [c.strip() for c in chunks if c.strip()]

# 策略3: 语义分块（推荐）
def semantic_chunk(text, model, max_chars=1000):
    """根据语义相似度分块"""
    sentences = text.split('。')
    chunks = []
    current_chunk = ""

    for sent in sentences:
        if len(current_chunk) + len(sent) < max_chars:
            current_chunk += sent + '。'
        else:
            chunks.append(current_chunk.strip())
            current_chunk = sent + '。'

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks

# 实际使用建议
chunking_best_practices = {
    "块大小": "500-1000 tokens",
    "重叠": "50-100 tokens",
    "边界": "尽量在句子、段落边界",
    "元数据": "保留文件名、页码等信息"
}
```

### 4.3 检索策略

```python
# 基础检索：向量相似度搜索
def basic_retrieval(query, vector_db, top_k=5):
    """基础检索"""
    # 1. 查询向量化
    query_vec = embedding_model.encode(query)

    # 2. 向量搜索
    results = vector_db.search(query_vec, top_k=top_k)

    return results

# 混合检索：向量 + 关键词
def hybrid_retrieval(query, vector_db, keyword_db, top_k=5):
    """混合检索（更准确）"""
    # 1. 向量检索
    vector_results = vector_db.search(query, top_k=top_k*2)

    # 2. 关键词检索
    keyword_results = keyword_db.search(query, top_k=top_k*2)

    # 3. 融合排序（RRF算法）
    final_results = reciprocal_rank_fusion(vector_results, keyword_results)

    return final_results[:top_k]

# RRF（倒数排名融合）
def reciprocal_rank_fusion(results1, results2, k=60):
    """融合两个排序列表"""
    scores = {}

    for rank, doc in enumerate(results1):
        doc_id = doc['id']
        scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)

    for rank, doc in enumerate(results2):
        doc_id = doc['id']
        scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)

    # 按分数排序
    sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [doc for doc, score in sorted_docs]
```

---

## 5. 高级优化技术

### 5.1 重排序 (Reranking)

```python
# 检索后重排序，提高精度

def rag_with_reranking(query, vector_db, top_k=20, rerank_top_k=5):
    """带重排序的RAG"""

    # 1. 第一阶段：向量检索（召回更多）
    candidates = vector_db.search(query, top_k=top_k)

    # 2. 第二阶段：精细重排序
    # 使用更强但更慢的模型
    reranked = rerank_model.score(query, candidates)

    # 3. 取 Top-K
    final_results = reranked[:rerank_top_k]

    return final_results

# 常用重排序模型
reranking_models = {
    "Cohere Rerank": "高质量，API服务",
    "BGE Reranker": "开源，中文友好",
    "Cross-Encoder": "ms-marco 系列模型"
}
```

### 5.2 查询改写 (Query Rewriting)

```python
# 改善用户查询，提高检索效果

def query_expansion(original_query, llm):
    """查询扩展"""

    prompt = f"""
    请为以下查询生成3个改写版本，用于文档检索：

    原查询: {original_query}

    改写要求:
    1. 保持原意
    2. 使用不同表述
    3. 补充相关词汇

    输出格式:
    - 改写1: ...
    - 改写2: ...
    - 改写3: ...
    """

    rewritten = llm.generate(prompt)

    # 使用所有查询检索
    all_results = []
    for query in [original_query] + rewritten:
        results = vector_db.search(query, top_k=5)
        all_results.extend(results)

    # 去重并排序
    unique_results = deduplicate_and_rank(all_results)

    return unique_results[:5]
```

### 5.3 HyDE (Hypothetical Document Embeddings)

```python
# 生成假设性文档来改善检索

def hyde_retrieval(query, llm, vector_db):
    """HyDE 检索流程"""

    # 1. 让 LLM 生成假设性答案
    prompt = f"""
    请为以下问题生成一个假设性的详细答案：

    问题: {query}

    注意: 这是一个假设性答案，不需要完全准确。
    """
    hypothetical_doc = llm.generate(prompt)

    # 2. 用假设性文档的向量来检索
    hypothetical_vec = embedding_model.encode(hypothetical_doc)
    results = vector_db.search(hypothetical_vec, top_k=5)

    return results

# HyDE 原理:
# 查询 "年假政策" 向量可能不准确
# 但 "假设答案: 公司年假5-15天..." 的向量
# 与真实相关文档的向量更接近
```

### 5.4 自适应 RAG

```python
# 根据问题类型决定是否需要检索

class AdaptiveRAG:
    def __init__(self, llm, vector_db):
        self.llm = llm
        self.vector_db = vector_db

    def route(self, query):
        """路由判断"""

        prompt = f"""
        判断以下问题是否需要检索外部信息：

        问题: {query}

        回答 "需要检索" 或 "直接回答"
        """

        decision = self.llm.generate(prompt)

        if "需要检索" in decision:
            return self.rag_answer(query)
        else:
            return self.direct_answer(query)

    def rag_answer(self, query):
        """RAG 模式"""
        docs = self.vector_db.search(query, top_k=5)
        prompt = f"基于以下文档回答：\n{docs}\n\n问题: {query}"
        return self.llm.generate(prompt)

    def direct_answer(self, query):
        """直接回答模式（如问候、闲聊）"""
        return self.llm.generate(query)

# 示例
adaptive_rag = AdaptiveRAG(llm, vector_db)

adaptive_rag.route("你好")        # 直接回答
adaptive_rag.route("年假多少天")  # 需要 RAG
```

---

## 6. 实战 Demo

### 6.1 简单 RAG 实现

```python
# rag/simple_rag.py

from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import openai

class SimpleRAG:
    def __init__(self, embedding_model_name="BAAI/bge-base-zh-v1.5"):
        # 1. 初始化嵌入模型
        self.embedding_model = SentenceTransformer(embedding_model_name)

        # 2. 初始化向量数据库
        self.chroma_client = chromadb.Client(Settings(
            chroma_db_impl="duckdb+parquet",
            persist_directory="./chroma_db"
        ))
        self.collection = self.chroma_client.get_or_create_collection(
            name="documents"
        )

    def index_documents(self, documents):
        """索引文档"""
        for doc in documents:
            # 生成嵌入
            embedding = self.embedding_model.encode(doc['text'])

            # 存储到向量数据库
            self.collection.add(
                embeddings=[embedding.tolist()],
                documents=[doc['text']],
                metadatas=[{'source': doc.get('source', 'unknown')}],
                ids=[doc['id']]
            )

        print(f"已索引 {len(documents)} 个文档")

    def query(self, question, top_k=3):
        """查询"""
        # 1. 问题向量化
        question_embedding = self.embedding_model.encode(question)

        # 2. 检索相关文档
        results = self.collection.query(
            query_embeddings=[question_embedding.tolist()],
            n_results=top_k
        )

        # 3. 组装 Prompt
        context = "\n\n".join(results['documents'][0])
        sources = results['metadatas'][0]

        prompt = f"""
        请基于以下文档内容回答问题。如果文档中没有答案，请明确说明。

        文档内容:
        {context}

        问题: {question}

        回答:
        """

        # 4. 调用 LLM
        response = openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}]
        )

        return {
            "answer": response.choices[0].message.content,
            "sources": sources
        }

# 使用示例
if __name__ == "__main__":
    # 初始化 RAG
    rag = SimpleRAG()

    # 准备文档
    documents = [
        {
            "id": "doc1",
            "text": "公司年假政策：工作1-5年享受5天年假，5-10年享受10天年假，10年以上享受15天年假。年假需提前3天申请，经部门经理批准后方可休假。",
            "source": "员工手册-第3章"
        },
        {
            "id": "doc2",
            "text": "病假规定：员工因病需要休假时，需提供医院开具的病假证明。病假期间工资按基本工资的80%发放。全年病假累计不超过15天。",
            "source": "员工手册-第4章"
        },
        {
            "id": "doc3",
            "text": "事假规定：事假为无薪假，需提前一周申请。特殊情况除外，需部门经理批准。全年事假累计不超过10天。",
            "source": "员工手册-第5章"
        }
    ]

    # 索引文档
    rag.index_documents(documents)

    # 查询
    result = rag.query("我有3年工龄，能休多少天年假？")
    print(f"回答: {result['answer']}")
    print(f"来源: {result['sources']}")
```

### 6.2 完整 RAG 系统模板

```python
# rag/complete_rag.py

import os
from typing import List, Dict
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from openai import OpenAI

class CompleteRAG:
    """完整的 RAG 系统"""

    def __init__(
        self,
        embedding_model: str = "BAAI/bge-base-zh-v1.5",
        llm_model: str = "gpt-4o-mini",
        collection_name: str = "rag_documents"
    ):
        self.embedding_model = SentenceTransformer(embedding_model)
        self.llm_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.llm_model = llm_model

        # 初始化 ChromaDB
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name
        )

    def add_documents(self, documents: List[Dict]) -> None:
        """添加文档到知识库"""
        batch_size = 100

        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]

            texts = [doc['text'] for doc in batch]
            embeddings = self.embedding_model.encode(texts)

            self.collection.add(
                embeddings=embeddings.tolist(),
                documents=texts,
                metadatas=[doc.get('metadata', {}) for doc in batch],
                ids=[doc['id'] for doc in batch]
            )

            print(f"已添加 {len(batch)} 个文档")

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        """检索相关文档"""
        query_embedding = self.embedding_model.encode(query)

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k
        )

        documents = []
        for i in range(len(results['ids'][0])):
            documents.append({
                'id': results['ids'][0][i],
                'text': results['documents'][0][i],
                'metadata': results['metadatas'][0][i],
                'distance': results['distances'][0][i]
            })

        return documents

    def generate_answer(
        self,
        query: str,
        retrieved_docs: List[Dict],
        stream: bool = False
    ) -> str:
        """生成回答"""
        context = "\n\n".join([
            f"[来源: {doc['metadata'].get('source', 'unknown')}]\n{doc['text']}"
            for doc in retrieved_docs
        ])

        system_prompt = """你是一个专业的问答助手。请基于提供的文档内容回答用户问题。

回答要求:
1. 只基于提供的文档内容回答
2. 如果文档中没有答案，明确告知用户
3. 回答要准确、简洁、有条理
4. 必要时引用具体的文档来源"""

        user_prompt = f"""文档内容:

{context}

问题: {query}

请回答:"""

        if stream:
            response = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                stream=True
            )
            return response
        else:
            response = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ]
            )
            return response.choices[0].message.content

    def query(self, question: str, top_k: int = 5, stream: bool = False) -> Dict:
        """完整的查询流程"""
        # 1. 检索
        retrieved_docs = self.retrieve(question, top_k=top_k)

        # 2. 生成
        answer = self.generate_answer(question, retrieved_docs, stream=stream)

        return {
            'answer': answer,
            'sources': [doc['metadata'] for doc in retrieved_docs],
            'retrieved_docs': retrieved_docs
        }

    def delete_collection(self) -> None:
        """删除集合"""
        self.chroma_client.delete_collection(self.collection.name)
        print(f"已删除集合: {self.collection.name}")


# 使用示例
if __name__ == "__main__":
    # 初始化
    rag = CompleteRAG()

    # 添加文档
    docs = [
        {
            "id": "policy_001",
            "text": "公司实行五天工作制，周一至周五9:00-18:00。午餐时间12:00-13:00不计入工作时间。",
            "metadata": {"source": "员工手册-工作时间", "page": 1}
        },
        {
            "id": "policy_002",
            "text": "加班需提前申请，经批准后方可加班。工作日加班按1.5倍工资计算，周末加班按2倍，法定节假日加班按3倍。",
            "metadata": {"source": "员工手册-加班规定", "page": 5}
        },
        {
            "id": "policy_003",
            "text": "公司为员工缴纳五险一金，包括养老保险、医疗保险、失业保险、工伤保险、生育保险和住房公积金。个人承担部分从工资中代扣。",
            "metadata": {"source": "员工手册-福利保障", "page": 8}
        }
    ]

    rag.add_documents(docs)

    # 查询
    result = rag.query("周末加班工资怎么算？")
    print(f"问题: 周末加班工资怎么算？")
    print(f"回答: {result['answer']}")
    print(f"来源: {result['sources']}")
```

### 6.3 从文件构建知识库

```python
# rag/build_knowledge_base.py

import os
from pathlib import Path
import PyPDF2
import docx
from complete_rag import CompleteRAG

def load_text_file(file_path: str) -> str:
    """加载文本文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()

def load_pdf_file(file_path: str) -> str:
    """加载PDF文件"""
    text = ""
    with open(file_path, 'rb') as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text += page.extract_text() + "\n"
    return text

def load_docx_file(file_path: str) -> str:
    """加载Word文件"""
    doc = docx.Document(file_path)
    text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
    return text

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list:
    """文本分块"""
    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap

    return chunks

def build_knowledge_base(
    data_dir: str,
    rag_system: CompleteRAG,
    chunk_size: int = 500,
    overlap: int = 50
) -> None:
    """从文件夹构建知识库"""

    documents = []
    file_count = 0

    # 遍历文件夹
    for root, _, files in os.walk(data_dir):
        for file in files:
            file_path = os.path.join(root, file)

            # 根据文件类型加载
            if file.endswith('.txt'):
                text = load_text_file(file_path)
            elif file.endswith('.pdf'):
                text = load_pdf_file(file_path)
            elif file.endswith('.docx'):
                text = load_docx_file(file_path)
            else:
                continue

            # 分块
            chunks = chunk_text(text, chunk_size, overlap)

            # 创建文档对象
            for i, chunk in enumerate(chunks):
                documents.append({
                    'id': f"{file}_{i}",
                    'text': chunk,
                    'metadata': {
                        'source': file,
                        'chunk': i,
                        'path': file_path
                    }
                })

            file_count += 1
            print(f"已处理: {file} ({len(chunks)} 个分块)")

    # 添加到 RAG 系统
    print(f"\n总共处理 {file_count} 个文件，生成 {len(documents)} 个文档块")
    print("正在添加到知识库...")
    rag_system.add_documents(documents)
    print("知识库构建完成！")

# 使用
if __name__ == "__main__":
    rag = CompleteRAG(collection_name="company_kb")
    build_knowledge_base("./data/documents", rag)
```

---

## 总结

### RAG 核心要点

```
1. RAG = 检索 + 增强 + 生成
   ├─ 检索: 从向量数据库找相关文档
   ├─ 增强: 将文档加入 Prompt
   └─ 生成: LLM 基于上下文回答

2. 关键技术
   ├─ 文本嵌入: 将文本转为向量
   ├─ 向量数据库: 高效相似度搜索
   ├─ 文档分块: 合理切割文档
   └─ Prompt 工程: 优化生成质量

3. 优化方向
   ├─ 混合检索: 向量 + 关键词
   ├─ 重排序: 提高检索精度
   ├─ 查询改写: 改善用户查询
   └─ 自适应 RAG: 智能路由

4. 工具选择
   ├─ 嵌入: BGE (中文), OpenAI (通用)
   ├─ 向量库: Chroma (简单), Milvus (生产)
   └─ 框架: LangChain, LlamaIndex
```

### 学习路线

```
第1步: 理解基本概念
└─ 向量、嵌入、相似度

第2步: 实现 Simple RAG
└─ 索引文档 + 向量检索 + LLM 生成

第3步: 优化检索质量
└─ 分块策略、混合检索、重排序

第4步: 生产级部署
└─ API封装、监控、日志

第5步: 高级技术
└─ HyDE、自适应 RAG、Agent 结合
```

---

*文档生成时间: 2025-03-12*
