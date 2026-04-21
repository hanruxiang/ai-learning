#!/usr/bin/env python3
"""
RAG with Milvus - 主程序

完整的 RAG 检索-生成流程演示
"""

import os
import sys
from pathlib import Path

# 添加模块路径
sys.path.insert(0, str(Path(__file__).parent))

from modules import create_retriever, RetrievalResult


def main():
    """主函数"""
    print("=" * 60)
    print("RAG with Milvus - 检索增强生成演示")
    print("=" * 60)

    # 1. 创建检索器
    print("\n[1/3] 创建检索器...")
    retriever = create_retriever(
        milvus_host=os.getenv("MILVUS_HOST", "localhost"),
        milvus_port=int(os.getenv("MILVUS_PORT", "19530")),
        collection_name="rag_demo",
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        index_type="HNSW",
        metric_type="COSINE",
        dimension=384,
        split_strategy="semantic",
    )
    print("✓ 检索器创建成功")

    # 2. 索引文档
    data_dir = Path(__file__).parent / "data"

    if not data_dir.exists():
        print(f"\n创建数据目录: {data_dir}")
        data_dir.mkdir(parents=True, exist_ok=True)
        print(f"请将文档放入 {data_dir} 目录后重新运行")
        return

    print(f"\n[2/3] 索引文档: {data_dir}")
    stats = retriever.index_documents(
        source=str(data_dir),
        split_strategy="semantic",
        split_kwargs={"max_chunk_size": 500, "min_chunk_size": 100},
        batch_size=50,
    )

    print(f"✓ 索引完成")
    print(f"  - 原始文档: {stats['documents']} 个")
    print(f"  - 文档块: {stats['chunks']} 个")
    print(f"  - 已插入: {stats['inserted']} 个")

    # 3. 交互式检索
    print("\n[3/3] 开始检索（输入 'quit' 退出）")
    print("-" * 60)

    while True:
        try:
            query = input("\n请输入查询: ").strip()

            if not query:
                continue

            if query.lower() in ["quit", "exit", "q"]:
                print("退出程序")
                break

            # 执行检索
            results = retriever.retrieve(query, top_k=3)

            print(f"\n找到 {len(results)} 个相关结果:")

            for i, result in enumerate(results, 1):
                print(f"\n结果 {i}:")
                print(f"  相似度: {result.score:.4f}")
                print(f"  来源: {result.source}")
                print(f"  内容: {result.text[:150]}...")

            # 获取上下文（用于 LLM）
            context = retriever.get_context(query, top_k=3, max_length=1000)
            print(f"\n--- 上下文预览 ---")
            print(f"{context[:500]}...")

        except KeyboardInterrupt:
            print("\n\n退出程序")
            break
        except Exception as e:
            print(f"\n错误: {e}")

    # 显示统计信息
    stats = retriever.get_stats()
    print(f"\n统计信息:")
    print(f"  总文档数: {stats['total_documents']}")


if __name__ == "__main__":
    main()
