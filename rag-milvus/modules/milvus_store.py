"""
Milvus 向量存储模块

功能：
1. 连接 Milvus 服务
2. 创建 Collection 和索引
3. 插入文档向量
4. 向量相似度搜索
5. Collection 管理
"""

import os
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

from pymilvus import (
    connections,
    utility,
    Collection,
    CollectionSchema,
    FieldSchema,
    DataType,
    AnnInsertParam,
)

from sentence_transformers import SentenceTransformer

# ==================== 配置类 ====================

@dataclass
class MilvusConfig:
    """Milvus 连接配置"""
    host: str = "localhost"
    port: int = 19530
    alias: str = "default"

    # Milvus Cloud 配置
    uri: Optional[str] = None
    token: Optional[str] = None

    def connect(self) -> None:
        """建立连接"""
        if self.uri and self.token:
            # 使用 Milvus Cloud
            connections.connect(
                alias=self.alias,
                uri=self.uri,
                token=self.token
            )
        else:
            # 使用本地 Milvus
            connections.connect(
                alias=self.alias,
                host=self.host,
                port=self.port
            )


@dataclass
class IndexConfig:
    """索引配置"""
    index_type: str = "HNSW"  # HNSW, IVF_FLAT, IVF_PQ, FLAT
    metric_type: str = "COSINE"  # COSINE, L2, IP
    params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """设置默认参数"""
        if not self.params:
            # HNSW 默认参数
            if self.index_type == "HNSW":
                self.params = {
                    "M": 16,          # 图的连接数
                    "efConstruction": 256,  # 构建时的搜索深度
                }
            # IVF_FLAT 默认参数
            elif self.index_type == "IVF_FLAT":
                self.params = {
                    "nlist": 128,     # 聚类中心数
                }
            # IVF_PQ 默认参数
            elif self.index_type == "IVF_PQ":
                self.params = {
                    "nlist": 128,
                    "m": 16,          # PQ 压缩维度
                }


# ==================== Milvus Store ====================

class MilvusVectorStore:
    """
    Milvus 向量存储类

    支持：
    - 自动创建 Collection 和索引
    - 文档向量化存储
    - 相似度搜索
    - Collection 管理
    """

    # 默认 Schema 定义
    DEFAULT_FIELDS = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
        FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="chunk_id", dtype=DataType.INT64),
        FieldSchema(name="page_num", dtype=DataType.INT64),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, max_length=384),
        FieldSchema(name="created_at", dtype=DataType.VARCHAR, max_length=64),
    ]

    def __init__(
        self,
        config: MilvusConfig,
        index_config: IndexConfig,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        embedding_device: str = "cpu",
        collection_name: str = "rag_documents",
        dimension: int = 384,
    ):
        """
        初始化 Milvus 向量存储

        Args:
            config: Milvus 连接配置
            index_config: 索引配置
            embedding_model: 嵌入模型名称
            embedding_device: 嵌入模型运行设备
            collection_name: Collection 名称
            dimension: 向量维度
        """
        self.config = config
        self.index_config = index_config
        self.collection_name = collection_name
        self.dimension = dimension

        # 连接 Milvus
        self.config.connect()

        # 加载嵌入模型
        print(f"加载嵌入模型: {embedding_model}")
        self.embedder = SentenceTransformer(embedding_model, device=embedding_device)

        # 获取或创建 Collection
        self.collection = self._get_or_create_collection()

    def _get_or_create_collection(self) -> Collection:
        """获取或创建 Collection"""
        # 检查是否存在
        if utility.has_collection(self.collection_name, using=self.config.alias):
            print(f"Collection '{self.collection_name}' 已存在，正在加载...")
            collection = Collection(self.collection_name)
        else:
            print(f"创建新 Collection: '{self.collection_name}'")
            collection = self._create_collection()

        return collection

    def _create_collection(self) -> Collection:
        """创建新的 Collection"""
        # 定义 Schema
        fields = self.DEFAULT_FIELDS.copy()
        # 更新向量维度
        for field in fields:
            if field.name == "embedding":
                field = FieldSchema(
                    name="embedding",
                    dtype=DataType.FLOAT_VECTOR,
                    max_length=self.dimension
                )
                fields[-1] = field

        schema = CollectionSchema(
            fields=fields,
            description=f"RAG 文档向量存储 - {self.collection_name}",
            enable_dynamic_field=True,  # 允许动态字段
        )

        # 创建 Collection
        collection = Collection(
            name=self.collection_name,
            schema=schema,
            using=self.config.alias
        )

        # 创建索引
        self._create_index(collection)

        print(f"Collection '{self.collection_name}' 创建成功")
        return collection

    def _create_index(self, collection: Collection) -> None:
        """为向量字段创建索引"""
        index_params = {
            "index_type": self.index_config.index_type,
            "metric_type": self.index_config.metric_type,
            "params": self.index_config.params,
        }

        print(f"创建索引: {index_params}")
        collection.create_index(
            field_name="embedding",
            index_params=index_params
        )

    def insert_documents(
        self,
        documents: List[Dict[str, Any]],
        batch_size: int = 100,
    ) -> int:
        """
        插入文档向量

        Args:
            documents: 文档列表，每个文档包含 text 和 metadata
            batch_size: 批量插入大小

        Returns:
            插入的文档数量
        """
        total_inserted = 0
        total_docs = len(documents)

        print(f"开始插入 {total_docs} 个文档...")

        # 批量处理
        for i in range(0, total_docs, batch_size):
            batch = documents[i:i + batch_size]

            # 提取文本并生成向量
            texts = [doc["text"] for doc in batch]
            embeddings = self.embedder.encode(texts, show_progress_bar=False)

            # 准备插入数据
            data = []
            for doc, emb in zip(batch, embeddings):
                data.append({
                    "text": doc["text"],
                    "source": doc.get("source", ""),
                    "chunk_id": doc.get("chunk_id", 0),
                    "page_num": doc.get("page_num", -1),
                    "embedding": emb.tolist(),
                    "created_at": datetime.now().isoformat(),
                    **{k: v for k, v in doc.items() if k not in ["text", "source", "chunk_id", "page_num"]}
                })

            # 插入 Milvus
            insert_result = self.collection.insert(data)
            total_inserted += len(data)

            print(f"已插入 {total_inserted}/{total_docs} 个文档")

        # 刷新数据，确保可搜索
        self.collection.flush()
        print(f"插入完成，共 {total_inserted} 个文档")

        return total_inserted

    def search(
        self,
        query: str,
        top_k: int = 5,
        output_fields: Optional[List[str]] = None,
        expr: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        向量相似度搜索

        Args:
            query: 查询文本
            top_k: 返回结果数量
            output_fields: 返回的字段列表
            expr: 过滤表达式（如: "source == 'test.pdf'"）

        Returns:
            搜索结果列表
        """
        # 加载 Collection（如果需要）
        self._load_if_needed()

        # 生成查询向量
        query_vector = self.embedder.encode([query])[0]

        # 定义输出字段
        if output_fields is None:
            output_fields = ["text", "source", "chunk_id", "page_num"]

        # 搜索参数
        search_params = {
            "metric_type": self.index_config.metric_type,
            "params": {
                # HNSW 搜索参数
                "ef": 64 if self.index_config.index_type == "HNSW" else 16,
                # IVF 搜索参数
                "nprobe": 16 if "IVF" in self.index_config.index_type else 1,
            }
        }

        # 执行搜索
        results = self.collection.search(
            data=[query_vector.tolist()],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            expr=expr,
            output_fields=output_fields,
        )

        # 格式化结果
        formatted_results = []
        for hit in results[0]:
            formatted_results.append({
                "score": hit.score,
                "distance": hit.distance,
                **hit.entity,
            })

        return formatted_results

    def _load_if_needed(self) -> None:
        """如果需要，加载 Collection 到内存"""
        if not self.collection.is_loaded:
            print(f"加载 Collection '{self.collection_name}' 到内存...")
            self.collection.load()

    def delete(
        self,
        expr: str,
    ) -> int:
        """
        根据表达式删除文档

        Args:
            expr: 删除表达式（如: "source == 'test.pdf'"）

        Returns:
            删除的文档数量
        """
        result = self.collection.delete(expr)
        return result.delete_count

    def count(self) -> int:
        """获取文档总数"""
        self.collection.flush()
        return self.collection.num_entities

    def drop(self) -> None:
        """删除 Collection"""
        print(f"删除 Collection: '{self.collection_name}'")
        utility.drop_collection(self.collection_name)

    def get_info(self) -> Dict[str, Any]:
        """获取 Collection 信息"""
        return {
            "name": self.collection_name,
            "count": self.count(),
            "index": self.collection.indexes,
            "schema": str(self.collection.schema),
        }


# ==================== 便捷函数 ====================

def create_milvus_store(
    host: str = "localhost",
    port: int = 19530,
    collection_name: str = "rag_documents",
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    index_type: str = "HNSW",
    metric_type: str = "COSINE",
    dimension: int = 384,
) -> MilvusVectorStore:
    """
    创建 Milvus 向量存储的便捷函数

    Args:
        host: Milvus 主机地址
        port: Milvus 端口
        collection_name: Collection 名称
        embedding_model: 嵌入模型
        index_type: 索引类型
        metric_type: 距离度量类型
        dimension: 向量维度

    Returns:
        MilvusVectorStore 实例
    """
    config = MilvusConfig(host=host, port=port)
    index_config = IndexConfig(index_type=index_type, metric_type=metric_type)

    return MilvusVectorStore(
        config=config,
        index_config=index_config,
        embedding_model=embedding_model,
        collection_name=collection_name,
        dimension=dimension,
    )


# ==================== 使用示例 ====================

if __name__ == "__main__":
    # 示例：创建和使用 Milvus 存储

    # 1. 创建存储实例
    store = create_milvus_store(
        host="localhost",
        port=19530,
        collection_name="demo_docs",
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    )

    # 2. 插入测试文档
    test_docs = [
        {
            "text": "RAG是一种结合检索和生成的AI技术",
            "source": "test1.txt",
            "chunk_id": 0,
        },
        {
            "text": "Milvus是一个高性能的向量数据库",
            "source": "test1.txt",
            "chunk_id": 1,
        },
        {
            "text": "Sentence Transformers用于生成文本向量",
            "source": "test2.txt",
            "chunk_id": 0,
        },
    ]

    print("插入测试文档...")
    store.insert_documents(test_docs)

    # 3. 搜索
    print("\n执行搜索...")
    results = store.search("什么是RAG？", top_k=2)

    print(f"\n找到 {len(results)} 个结果:")
    for i, result in enumerate(results):
        print(f"\n结果 {i+1}:")
        print(f"  相似度: {result['score']:.4f}")
        print(f"  文本: {result['text']}")
        print(f"  来源: {result['source']}")

    # 4. 获取统计信息
    print(f"\n文档总数: {store.count()}")
