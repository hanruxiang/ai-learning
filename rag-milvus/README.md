# RAG with Milvus

基于 Milvus 向量数据库的检索增强生成 (RAG) 实现。

## 功能特性

### 核心组件

| 模块 | 功能 |
|-----|------|
| **document_splitter.py** | 文档加载与分割 |
| **milvus_store.py** | Milvus 向量存储与索引 |
| **rag_retriever.py** | RAG 检索器 |

### 支持的文档格式

- PDF (`.pdf`)
- Markdown (`.md`, `.markdown`)
- Word (`.docx`)
- HTML (`.html`, `.htm`)
- 纯文本 (`.txt`)

### 文档分割策略

| 策略 | 描述 | 适用场景 |
|-----|------|---------|
| **recursive** | 递归分割，保持语义完整 | 通用场景 |
| **semantic** | 语义分割，基于句子边界 | 长文本、结构化内容 |
| **sliding_window** | 滑动窗口，保持上下文连续性 | 需要重叠的检索 |

### 索引类型

| 类型 | 特点 | 速度 | 精度 |
|-----|------|-----|------|
| **HNSW** | 图索引，高精度 | 快 | 高 |
| **IVF_FLAT** | 聚类索引 | 中等 | 中等 |
| **IVF_PQ** | 压缩索引，节省内存 | 最快 | 中低 |
| **FLAT** | 暴力搜索 | 慢 | 最高 |

---

## 快速开始

### 1. 安装 Milvus

使用 Docker Compose 快速启动 Milvus：

```bash
# 下载 docker-compose.yml
wget https://github.com/milvus-io/milvus/releases/download/v2.4.0/milvus-standalone-docker-compose.yml -O docker-compose.yml

# 启动 Milvus
docker-compose up -d
```

或使用 Milvus Cloud: https://zillizcloud.com

### 2. 安装依赖

```bash
cd rag-milvus
pip install -r requirements.txt
```

### 3. 配置环境变量

```bash
cp .env.example .env

# 编辑 .env 文件，配置 Milvus 连接信息
```

### 4. 准备文档

将文档放入 `data/` 目录：

```bash
data/
├── example.pdf
├── docs.md
└── readme.txt
```

### 5. 运行主程序

```bash
python main.py
```

---

## 使用示例

### 基本用法

```python
from modules import create_retriever

# 创建检索器
retriever = create_retriever(
    collection_name="my_docs",
    split_strategy="semantic",
)

# 索引文档
stats = retriever.index_documents("data/")
print(f"索引完成: {stats}")

# 检索
results = retriever.retrieve("什么是RAG？", top_k=3)

for result in results:
    print(f"相似度: {result.score:.4f}")
    print(f"内容: {result.text}")
```

### 获取 LLM 上下文

```python
# 获取用于 LLM 的上下文
context = retriever.get_context(
    query="RAG的原理是什么？",
    top_k=3,
    max_length=2000,
)

# 将上下文传给 LLM
prompt = f"""
基于以下上下文回答问题：

{context}

问题: RAG的原理是什么？
"""

# llm.generate(prompt)
```

### 自定义配置

```python
from modules import MilvusConfig, IndexConfig, MilvusVectorStore

# 自定义 Milvus 配置
config = MilvusConfig(
    host="localhost",
    port=19530,
)

# 自定义索引配置
index_config = IndexConfig(
    index_type="HNSW",
    metric_type="COSINE",
    params={"M": 16, "efConstruction": 256},
)

# 创建向量存储
store = MilvusVectorStore(
    config=config,
    index_config=index_config,
    embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    collection_name="custom_collection",
    dimension=384,
)
```

---

## 项目结构

```
rag-milvus/
├── data/               # 文档存储目录
├── embeddings/         # 本地向量缓存（可选）
├── logs/               # 日志文件
├── modules/            # 核心模块
│   ├── __init__.py
│   ├── document_splitter.py
│   ├── milvus_store.py
│   └── rag_retriever.py
├── main.py             # 主程序
├── requirements.txt    # 依赖包
├── .env.example        # 环境变量模板
└── README.md           # 本文档
```

---

## 高级功能

### 过滤检索

```python
# 只检索特定来源的文档
results = retriever.retrieve(
    query="RAG应用",
    filter_expr='source == "example.pdf"',
)
```

### 混合检索

```python
from modules import HybridRetriever

# 结合向量检索和关键词检索
hybrid_retriever = HybridRetriever(vector_store=store)

results = hybrid_retriever.retrieve(
    query="检索增强生成",
    alpha=0.7,  # 70% 向量检索 + 30% 关键词检索
)
```

### 文档管理

```python
# 获取统计信息
stats = retriever.get_stats()
print(f"总文档数: {stats['total_documents']}")

# 删除文档
store.delete('source == "old_doc.pdf"')

# 删除整个 Collection
store.drop()
```

---

## RAG 三阶段说明

```
┌─────────────────────────────────────────────────────────┐
│                    RAG 检索流程                          │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  1. 索引阶段 (Indexing)                                 │
│  ─────────────────────────                              │
│  文档加载 → 分割 → 向量化 → 存入 Milvus                  │
│                                                          │
│  2. 检索阶段 (Retrieval)                                │
│  ────────────────────────                               │
│  查询转向量 → 相似度搜索 → 返回 Top-K 结果               │
│                                                          │
│  3. 生成阶段 (Generation)                               │
│  ──────────────────────                                 │
│  查询 + 上下文 → LLM → 生成答案                          │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

---

## 参考资源

- [Milvus 文档](https://milvus.io/docs)
- [LangChain 文档](https://python.langchain.com)
- [Sentence Transformers](https://www.sbert.net)
- [RAG 综述论文](https://arxiv.org/abs/2312.10997)

---

## 许可证

MIT License
