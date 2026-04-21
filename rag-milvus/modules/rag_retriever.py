"""
RAG 检索器模块

整合文档加载、分割、向量化存储和检索的完整流程
"""

import os
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from langchain.schema import Document

from .document_splitter import (
    DocumentLoader,
    DocumentSplitter,
    create_splitter,
)
from .milvus_store import (
    MilvusVectorStore,
    MilvusConfig,
    IndexConfig,
)


@dataclass
class RetrievalResult:
    """检索结果"""
    text: str
    source: str
    chunk_id: int
    score: float
    page_num: Optional[int] = None
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class RAGRetriever:
    """
    RAG 检索器 - 整合完整的 RAG 流程

    功能：
    1. 加载和索引文档
    2. 向量相似度检索
    3. 混合检索（可选）
    """

    def __init__(
        self,
        vector_store: MilvusVectorStore,
        splitter: Optional[DocumentSplitter] = None,
    ):
        """
        初始化 RAG 检索器

        Args:
            vector_store: Milvus 向量存储实例
            splitter: 文档分割器（可选）
        """
        self.vector_store = vector_store
        self.splitter = splitter

    def index_documents(
        self,
        source: str,
        split_strategy: str = "recursive",
        split_kwargs: Optional[Dict[str, Any]] = None,
        batch_size: int = 100,
    ) -> Dict[str, int]:
        """
        索引文档

        Args:
            source: 文档路径或目录
            split_strategy: 分割策略
            split_kwargs: 分割参数
            batch_size: 批量插入大小

        Returns:
            统计信息
        """
        # 加载文档
        print(f"加载文档: {source}")
        if os.path.isfile(source):
            documents = DocumentLoader.load(source)
        else:
            documents = DocumentLoader.load_directory(source)

        print(f"加载了 {len(documents)} 个文档")

        # 分割文档
        if self.splitter is None:
            split_kwargs = split_kwargs or {}
            self.splitter = create_splitter(strategy=split_strategy, **split_kwargs)

        print("分割文档...")
        chunks = self.splitter.split_documents(documents)
        print(f"分割成 {len(chunks)} 个块")

        # 准备插入数据
        documents_data = []
        for chunk in chunks:
            documents_data.append({
                "text": chunk.page_content,
                "source": chunk.metadata.get("source", ""),
                "chunk_id": chunk.metadata.get("chunk_id", 0),
                "page_num": chunk.metadata.get("page_num", -1),
            })

        # 插入向量库
        count = self.vector_store.insert_documents(documents_data, batch_size=batch_size)

        return {
            "documents": len(documents),
            "chunks": len(chunks),
            "inserted": count,
        }

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filter_expr: Optional[str] = None,
    ) -> List[RetrievalResult]:
        """
        检索相关文档

        Args:
            query: 查询文本
            top_k: 返回结果数量
            filter_expr: 过滤表达式

        Returns:
            检索结果列表
        """
        results = self.vector_store.search(
            query=query,
            top_k=top_k,
            expr=filter_expr,
        )

        formatted_results = []
        for result in results:
            formatted_results.append(RetrievalResult(
                text=result.pop("text", ""),
                source=result.pop("source", ""),
                chunk_id=result.pop("chunk_id", 0),
                score=result.pop("score", 0.0),
                page_num=result.pop("page_num", None),
                metadata=result,
            ))

        return formatted_results

    def get_context(
        self,
        query: str,
        top_k: int = 5,
        max_length: int = 2000,
        separator: str = "\n\n---\n\n",
    ) -> str:
        """
        获取用于 LLM 的上下文

        Args:
            query: 查询文本
            top_k: 检索数量
            max_length: 最大长度
            separator: 分隔符

        Returns:
            组装的上下文字符串
        """
        results = self.retrieve(query, top_k=top_k)

        context_parts = []
        current_length = 0

        for result in results:
            text = f"[来源: {result.source}]\n{result.text}"
            text_length = len(text)

            if current_length + text_length > max_length:
                # 截断最后一个文本
                remaining = max_length - current_length
                if remaining > 100:  # 至少保留100字符
                    text = text[:remaining] + "..."
                    context_parts.append(text)
                break

            context_parts.append(text)
            current_length += text_length + len(separator)

        return separator.join(context_parts)

    def get_stats(self) -> Dict[str, Any]:
        """获取检索器统计信息"""
        return {
            "total_documents": self.vector_store.count(),
            "collection_info": self.vector_store.get_info(),
        }


class HybridRetriever(RAGRetriever):
    """
    混合检索器 - 结合向量检索和关键词检索

    注意：这需要额外的关键词检索支持（如 Elasticsearch）
    """

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        alpha: float = 0.5,
        filter_expr: Optional[str] = None,
    ) -> List[RetrievalResult]:
        """
        混合检索

        Args:
            query: 查询文本
            top_k: 返回结果数量
            alpha: 向量检索权重（0-1），1-alpha 为关键词检索权重
            filter_expr: 过滤表达式

        Returns:
            检索结果列表
        """
        # TODO: 实现混合检索
        # 需要集成 Elasticsearch 或其他关键词检索引擎

        # 目前仅使用向量检索
        return super().retrieve(query, top_k=top_k, filter_expr=filter_expr)


# ==================== 工厂函数 ====================

def create_retriever(
    milvus_host: str = "localhost",
    milvus_port: int = 19530,
    collection_name: str = "rag_documents",
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    index_type: str = "HNSW",
    metric_type: str = "COSINE",
    dimension: int = 384,
    split_strategy: str = "recursive",
    split_kwargs: Optional[Dict[str, Any]] = None,
) -> RAGRetriever:
    """
    创建 RAG 检索器的便捷函数

    Args:
        milvus_host: Milvus 主机地址
        milvus_port: Milvus 端口
        collection_name: Collection 名称
        embedding_model: 嵌入模型
        index_type: 索引类型
        metric_type: 距离度量类型
        dimension: 向量维度
        split_strategy: 文档分割策略
        split_kwargs: 文档分割参数

    Returns:
        RAGRetriever 实例
    """
    # 创建向量存储
    config = MilvusConfig(host=milvus_host, port=milvus_port)
    index_config = IndexConfig(index_type=index_type, metric_type=metric_type)

    vector_store = MilvusVectorStore(
        config=config,
        index_config=index_config,
        embedding_model=embedding_model,
        collection_name=collection_name,
        dimension=dimension,
    )

    # 创建分割器
    split_kwargs = split_kwargs or {}
    splitter = create_splitter(strategy=split_strategy, **split_kwargs)

    # 创建检索器
    return RAGRetriever(vector_store=vector_store, splitter=splitter)


# ==================== 使用示例 ====================

if __name__ == "__main__":
    import sys

    # 示例：创建检索器并索引文档

    # 1. 创建检索器
    retriever = create_retriever(
        collection_name="demo_retriever",
        split_strategy="semantic",
    )

    # 2. 索引文档（如果提供了路径）
    if len(sys.argv) > 1:
        doc_path = sys.argv[1]
        print(f"索引文档: {doc_path}")
        stats = retriever.index_documents(doc_path)
        print(f"索引完成: {stats}")
    else:
        print("未提供文档路径，跳过索引")
        print("用法: python rag_retriever.py <文档路径或目录>")

    # 3. 执行检索
    query = "RAG技术是什么？"
    print(f"\n查询: {query}")

    results = retriever.retrieve(query, top_k=3)

    print(f"\n找到 {len(results)} 个结果:")
    for i, result in enumerate(results):
        print(f"\n结果 {i+1}:")
        print(f"  相似度: {result.score:.4f}")
        print(f"  文本: {result.text[:100]}...")
        print(f"  来源: {result.source}")

    # 4. 获取上下文
    context = retriever.get_context(query, top_k=3)
    print(f"\n生成的上下文:\n{context}")

    # 5. 统计信息
    stats = retriever.get_stats()
    print(f"\n统计信息: {stats}")
