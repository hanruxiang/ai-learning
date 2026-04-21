# RAG Demo 代码

本目录包含 RAG（检索增强生成）技术的演示代码。

## 文件说明

```
rag/
├── RAG技术完整指南.md      # 完整的学习笔记
├── README.md                # 本文件
├── simple_rag_demo.py       # 简单演示（无需API Key）
└── complete_rag_system.py   # 完整系统（需要API Key）
```

## 快速开始

### 1. 安装依赖

```bash
pip install sentence-transformers chromadb openai
```

### 2. 运行简单演示

`simple_rag_demo.py` 不需要 OpenAI API Key，直接运行即可：

```bash
python simple_rag_demo.py
```

这个脚本会：
1. 加载嵌入模型（首次运行会自动下载）
2. 索引示例文档
3. 执行查询并生成 Prompt
4. 将生成的 Prompt 打印出来，你可以复制到 ChatGPT/Claude 获取答案

### 3. 运行完整系统

`complete_rag_system.py` 集成了 LLM，需要设置 API Key：

```bash
export OPENAI_API_KEY="your-api-key-here"
python complete_rag_system.py
```

## 代码结构

### SimpleRAG 类（简单版）

```python
# 主要方法
rag = SimpleRAG()
rag.index_documents(documents)    # 索引文档
rag.print_prompt(question)        # 打印 Prompt
```

### CompleteRAG 类（完整版）

```python
# 主要方法
rag = CompleteRAG()
rag.add_documents(documents)      # 添加文档
rag.retrieve(query, top_k=5)      # 检索文档
rag.query(question)               # 完整查询（检索+生成）
```

## 示例查询

```python
# 假期相关
"我有3年工龄，能休多少天年假？"
"病假工资怎么算？"

# 加班相关
"周末加班工资怎么算？"
"每天最多加班几小时？"

# 报销相关
"报销需要什么材料？"
"多少金额需要总监审批？"
```

## 扩展使用

### 添加自己的文档

```python
from complete_rag_system import CompleteRAG

rag = CompleteRAG(collection_name="my_kb")

# 方式1: 直接添加
documents = [
    {
        "id": "doc1",
        "text": "你的文档内容",
        "metadata": {"source": "文档来源"}
    }
]
rag.add_documents(documents)

# 方式2: 从文本文件添加
rag.add_text_file("my_document.txt", chunk_size=500, overlap=50)
```

### 查询并获取详细结果

```python
result = rag.query("你的问题", top_k=5)

print(result['answer'])           # LLM 生成的回答
print(result['sources'])          # 文档来源列表
print(result['retrieved_docs'])   # 完整的检索结果
```

## 常见问题

### Q1: 嵌入模型下载慢怎么办？

```python
# 使用国内镜像
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

rag = SimpleRAG()
```

### Q2: 如何更换嵌入模型？

```python
# 中文推荐
rag = SimpleRAG(embedding_model="BAAI/bge-base-zh-v1.5")

# 英文推荐
rag = SimpleRAG(embedding_model="all-MiniLM-L6-v2")

# 多语言
rag = SimpleRAG(embedding_model="paraphrase-multilingual-MiniLM-L12-v2")
```

### Q3: 如何持久化向量数据库？

```python
# 使用 PersistentClient，数据自动保存
rag = CompleteRAG(db_path="./my_database")

# 下次启动时数据仍然存在
```

## 下一步学习

1. **高级检索**: 尝试混合检索、重排序
2. **查询优化**: 实现查询改写、HyDE
3. **Agent 结合**: 让 RAG 与 Agent 结合实现更复杂功能
4. **生产部署**: 添加 API 接口、监控日志

## 参考资料

- [学习笔记](./RAG技术完整指南.md)
- [ChromaDB 文档](https://docs.trychroma.com/)
- [Sentence Transformers](https://www.sbert.net/)
- [LangChain RAG 教程](https://python.langchain.com/docs/use_cases/question_answering/)
