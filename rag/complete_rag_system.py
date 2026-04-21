"""
完整的 RAG 系统实现
包含文档索引、向量检索、LLM生成完整流程

依赖安装:
pip install sentence-transformers chromadb openai python-docx PyPDF2

使用前请设置环境变量:
export OPENAI_API_KEY="your-api-key"
"""

import os
import json
from typing import List, Dict, Optional, Generator
from pathlib import Path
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
        collection_name: str = "rag_documents",
        db_path: str = "./chroma_db"
    ):
        """初始化 RAG 系统

        Args:
            embedding_model: 嵌入模型名称
            llm_model: LLM 模型名称
            collection_name: 向量数据库集合名称
            db_path: 数据库存储路径
        """
        print("初始化 RAG 系统...")

        # 初始化嵌入模型
        print(f"加载嵌入模型: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)

        # 初始化 LLM 客户端
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("警告: 未设置 OPENAI_API_KEY，生成功能将不可用")
        self.llm_client = OpenAI(api_key=api_key) if api_key else None
        self.llm_model = llm_model

        # 初始化 ChromaDB
        print(f"初始化向量数据库: {db_path}")
        self.chroma_client = chromadb.PersistentClient(path=db_path)
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name
        )

        print(f"集合名称: {collection_name}")
        print(f"当前文档数: {self.collection.count()}\n")

    # ==================== 文档管理 ====================

    def add_documents(
        self,
        documents: List[Dict],
        batch_size: int = 100
    ) -> None:
        """添加文档到知识库

        Args:
            documents: 文档列表，每个文档包含 id, text, metadata
            batch_size: 批处理大小
        """
        print(f"添加 {len(documents)} 个文档...")

        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]

            texts = [doc['text'] for doc in batch]
            embeddings = self.embedding_model.encode(texts, show_progress_bar=False)

            self.collection.add(
                embeddings=embeddings.tolist(),
                documents=texts,
                metadatas=[doc.get('metadata', {}) for doc in batch],
                ids=[doc['id'] for doc in batch]
            )

            print(f"  已添加 {min(i + batch_size, len(documents))}/{len(documents)} 个文档")

        print(f"完成！当前总文档数: {self.collection.count()}\n")

    def add_text_file(
        self,
        file_path: str,
        chunk_size: int = 500,
        overlap: int = 50
    ) -> None:
        """从文本文件添加文档

        Args:
            file_path: 文件路径
            chunk_size: 分块大小（字符数）
            overlap: 重叠大小
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()

        chunks = self._chunk_text(text, chunk_size, overlap)
        documents = [
            {
                'id': f"{Path(file_path).stem}_{i}",
                'text': chunk,
                'metadata': {'source': file_path, 'chunk': i}
            }
            for i, chunk in enumerate(chunks)
        ]

        self.add_documents(documents)

    def delete_documents(self, ids: List[str]) -> None:
        """删除文档"""
        self.collection.delete(ids=ids)
        print(f"已删除 {len(ids)} 个文档")

    def clear_collection(self) -> None:
        """清空集合"""
        # 删除并重新创建集合
        self.chroma_client.delete_collection(self.collection.name)
        self.collection = self.chroma_client.create_collection(
            name=self.collection.name
        )
        print("集合已清空\n")

    # ==================== 检索功能 ====================

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filter_metadata: Optional[Dict] = None
    ) -> List[Dict]:
        """检索相关文档

        Args:
            query: 查询文本
            top_k: 返回文档数量
            filter_metadata: 元数据过滤条件

        Returns:
            检索到的文档列表
        """
        query_embedding = self.embedding_model.encode(query)

        kwargs = {
            "query_embeddings": [query_embedding.tolist()],
            "n_results": top_k
        }

        if filter_metadata:
            kwargs["where"] = filter_metadata

        results = self.collection.query(**kwargs)

        if not results['ids'][0]:
            return []

        documents = []
        for i in range(len(results['ids'][0])):
            documents.append({
                'id': results['ids'][0][i],
                'text': results['documents'][0][i],
                'metadata': results['metadatas'][0][i],
                'similarity': 1 - results['distances'][0][i]  # 转换为相似度
            })

        return documents

    # ==================== 生成功能 ====================

    def generate_answer(
        self,
        query: str,
        retrieved_docs: List[Dict],
        system_prompt: Optional[str] = None,
        stream: bool = False
    ) -> str:
        """基于检索结果生成回答

        Args:
            query: 用户问题
            retrieved_docs: 检索到的文档
            system_prompt: 系统提示词
            stream: 是否流式输出

        Returns:
            生成的回答
        """
        if not self.llm_client:
            return "错误: 未配置 LLM，请设置 OPENAI_API_KEY"

        # 构建上下文
        context = "\n\n---\n\n".join([
            f"【来源: {doc['metadata'].get('source', 'unknown')} | 相似度: {doc['similarity']:.2f}】\n{doc['text']}"
            for doc in retrieved_docs
        ])

        # 默认系统提示词
        if system_prompt is None:
            system_prompt = """你是一个专业的知识问答助手。请基于提供的文档内容回答用户问题。

回答要求:
1. 只基于提供的文档内容回答，不要编造信息
2. 如果文档中没有答案，明确告知用户
3. 回答要准确、简洁、有条理
4. 必要时引用具体的文档来源和相似度"""

        user_prompt = f"""参考文档:

{context}

问题: {query}

请基于上述文档回答问题："""

        try:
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

        except Exception as e:
            return f"生成出错: {str(e)}"

    def query(
        self,
        question: str,
        top_k: int = 5,
        stream: bool = False,
        show_retrieval: bool = True
    ) -> Dict:
        """完整查询流程

        Args:
            question: 用户问题
            top_k: 检索文档数量
            stream: 是否流式输出
            show_retrieval: 是否显示检索过程

        Returns:
            包含回答和检索结果的字典
        """
        # 检索
        retrieved_docs = self.retrieve(question, top_k=top_k)

        if show_retrieval:
            print(f"\n检索到 {len(retrieved_docs)} 个相关文档:")
            for i, doc in enumerate(retrieved_docs):
                print(f"  [{i+1}] 相似度: {doc['similarity']:.2f} | 来源: {doc['metadata'].get('source', 'unknown')}")
                print(f"      {doc['text'][:80]}...")

        # 生成
        if stream:
            answer = self.generate_answer(question, retrieved_docs, stream=True)
        else:
            answer = self.generate_answer(question, retrieved_docs, stream=False)

        return {
            'answer': answer,
            'sources': [doc['metadata'] for doc in retrieved_docs],
            'retrieved_docs': retrieved_docs
        }

    # ==================== 辅助方法 ====================

    def _chunk_text(
        self,
        text: str,
        chunk_size: int = 500,
        overlap: int = 50
    ) -> List[str]:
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

    def get_collection_info(self) -> Dict:
        """获取集合信息"""
        return {
            'name': self.collection.name,
            'count': self.collection.count(),
            'metadata': self.collection.metadata
        }


# ==================== 便捷函数 ====================

def create_sample_documents() -> List[Dict]:
    """创建示例文档"""
    return [
        {
            "id": "policy_yearly_leave",
            "text": "公司年假政策：工作1-5年享受5天年假，5-10年享受10天年假，10年以上享受15天年假。年假需提前3天申请，经部门经理批准后方可休假。当年未休完的年假可延续至次年3月底，超过部分作废。",
            "metadata": {"source": "员工手册-第3章", "category": "假期制度"}
        },
        {
            "id": "policy_sick_leave",
            "text": "病假规定：员工因病需要休假时，需提供医院开具的病假证明。病假期间工资按基本工资的80%发放。全年病假累计不超过15天，超过部分按事假处理。连续病假超过15天需经人力资源部审核。",
            "metadata": {"source": "员工手册-第3章", "category": "假期制度"}
        },
        {
            "id": "policy_personal_leave",
            "text": "事假规定：事假为无薪假，需提前一周申请。紧急情况除外，但需事后说明原因。全年事假累计不超过10天。事假申请需经部门经理批准，3天以上需经人力资源部批准。",
            "metadata": {"source": "员工手册-第3章", "category": "假期制度"}
        },
        {
            "id": "policy_overtime",
            "text": "加班规定：加班需提前申请，经批准后方可加班。工作日加班按1.5倍工资计算，周末加班按2倍，法定节假日加班按3倍。每日加班不超过3小时，每月不超过36小时。",
            "metadata": {"source": "员工手册-第4章", "category": "考勤管理"}
        },
        {
            "id": "policy_social_security",
            "text": "社保公积金：公司为员工缴纳五险一金，包括养老保险、医疗保险、失业保险、工伤保险、生育保险和住房公积金。个人承担部分从工资中代扣。入职满一个月后开始缴纳。",
            "metadata": {"source": "员工手册-第5章", "category": "福利保障"}
        },
        {
            "id": "policy_reimbursement",
            "text": "报销流程：员工因公产生的费用需在费用发生后30天内提交报销申请。报销需提供正规发票，填写报销单，经部门经理审批后提交财务部。超过5000元的报销需财务总监审批。",
            "metadata": {"source": "财务制度-第2章", "category": "费用报销"}
        },
        {
            "id": "policy_travel",
            "text": "差旅规定：员工因公出差可乘坐高铁二等座、飞机经济舱。住宿标准：一线城市500元/晚，二线城市400元/晚，三线城市300元/晚。出差补助：一线城市200元/天，二线城市150元/天。",
            "metadata": {"source": "财务制度-第3章", "category": "差旅管理"}
        }
    ]


# ==================== 演示代码 ====================

def demo():
    """演示完整 RAG 系统"""
    print("="*70)
    print("完整 RAG 系统演示")
    print("="*70)
    print()

    # 初始化系统
    rag = CompleteRAG(
        embedding_model="BAAI/bge-base-zh-v1.5",
        llm_model="gpt-4o-mini",
        collection_name="company_knowledge_base"
    )

    # 清空并重建
    rag.clear_collection()

    # 添加示例文档
    print("添加示例文档...")
    documents = create_sample_documents()
    rag.add_documents(documents)

    # 查询示例
    questions = [
        "我有3年工龄，能休多少天年假？",
        "周末加班工资怎么算？",
        "去北京出差住宿标准是多少？"
    ]

    print("\n" + "="*70)
    print("开始查询演示")
    print("="*70)

    for question in questions:
        print(f"\n{'='*70}")
        print(f"问题: {question}")
        print('='*70)

        result = rag.query(question, top_k=3, show_retrieval=True)

        print(f"\n回答: {result['answer']}")

    # 流式输出演示
    print(f"\n{'='*70}")
    print("流式输出演示")
    print('='*70)

    question = "报销需要什么流程？"
    print(f"\n问题: {question}\n")

    result = rag.query(question, top_k=3, show_retrieval=True, stream=True)

    print("\n回答: ", end="", flush=True)
    for chunk in result['answer']:
        if chunk.choices[0].delta.content:
            content = chunk.choices[0].delta.content
            print(content, end="", flush=True)

    print("\n")


if __name__ == "__main__":
    demo()
