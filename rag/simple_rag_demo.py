"""
RAG 简单演示
运行前请先安装依赖: pip install sentence-transformers chromadb openai
"""

import os
from typing import List, Dict
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings


class SimpleRAG:
    """简单的 RAG 实现"""

    def __init__(self, embedding_model: str = "BAAI/bge-base-zh-v1.5"):
        # 初始化嵌入模型（首次运行会自动下载）
        print("正在加载嵌入模型...")
        self.embedding_model = SentenceTransformer(embedding_model)

        # 初始化 ChromaDB 向量数据库
        print("正在初始化向量数据库...")
        self.chroma_client = chromadb.Client(Settings(
            chroma_db_impl="duckdb+parquet",
            persist_directory="./chroma_db"
        ))
        self.collection = self.chroma_client.get_or_create_collection(
            name="documents"
        )
        print("初始化完成！\n")

    def index_documents(self, documents: List[Dict]) -> None:
        """索引文档到向量数据库"""
        print(f"开始索引 {len(documents)} 个文档...")

        for i, doc in enumerate(documents):
            # 生成嵌入向量
            embedding = self.embedding_model.encode(doc['text'])

            # 存储到向量数据库
            self.collection.add(
                embeddings=[embedding.tolist()],
                documents=[doc['text']],
                metadatas=[{'source': doc.get('source', 'unknown')}],
                ids=[doc['id']]
            )
            print(f"  [{i+1}/{len(documents)}] 已索引: {doc['id']}")

        print(f"索引完成！共 {len(documents)} 个文档\n")

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict]:
        """检索相关文档"""
        print(f"正在检索: '{query}'")

        # 查询向量化
        query_embedding = self.embedding_model.encode(query)

        # 向量搜索
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k
        )

        # 整理结果
        documents = []
        for i in range(len(results['ids'][0])):
            documents.append({
                'id': results['ids'][0][i],
                'text': results['documents'][0][i],
                'source': results['metadatas'][0][i]['source'],
                'distance': results['distances'][0][i]
            })

        return documents

    def query(self, question: str, top_k: int = 3) -> Dict:
        """完整查询流程"""
        # 1. 检索相关文档
        retrieved_docs = self.retrieve(question, top_k=top_k)

        print(f"\n检索到 {len(retrieved_docs)} 个相关文档:")
        for i, doc in enumerate(retrieved_docs):
            print(f"\n  [文档 {i+1}] 来源: {doc['source']}")
            print(f"  相似度: {1 - doc['distance']:.2f}")
            print(f"  内容: {doc['text'][:100]}...")

        # 2. 组装 Prompt
        context = "\n\n".join([
            f"[来源: {doc['source']}]\n{doc['text']}"
            for doc in retrieved_docs
        ])

        prompt = f"""请基于以下文档内容回答问题。如果文档中没有答案，请明确说明。

文档内容:
{context}

问题: {question}

回答:"""

        return {
            'prompt': prompt,
            'sources': [doc['source'] for doc in retrieved_docs],
            'retrieved_docs': retrieved_docs
        }

    def print_prompt(self, question: str, top_k: int = 3):
        """打印生成的 Prompt（可直接复制到 LLM）"""
        result = self.query(question, top_k)
        print("\n" + "="*60)
        print("生成的 Prompt（可复制到 ChatGPT/Claude 使用）:")
        print("="*60)
        print(result['prompt'])
        print("="*60)


def demo():
    """RAG 演示"""
    print("="*60)
    print("RAG (检索增强生成) 简单演示")
    print("="*60)
    print()

    # 1. 初始化 RAG 系统
    rag = SimpleRAG()

    # 2. 准备示例文档（模拟企业知识库）
    documents = [
        {
            "id": "doc001",
            "text": "公司年假政策：工作1-5年享受5天年假，5-10年享受10天年假，10年以上享受15天年假。年假需提前3天申请，经部门经理批准后方可休假。当年未休完的年假可延续至次年3月底。",
            "source": "员工手册-第3章-假期制度"
        },
        {
            "id": "doc002",
            "text": "病假规定：员工因病需要休假时，需提供医院开具的病假证明。病假期间工资按基本工资的80%发放。全年病假累计不超过15天，超过部分按事假处理。连续病假超过15天需经人力资源部审核。",
            "source": "员工手册-第3章-假期制度"
        },
        {
            "id": "doc003",
            "text": "事假规定：事假为无薪假，需提前一周申请。紧急情况除外，但需事后说明原因。全年事假累计不超过10天。事假申请需经部门经理批准，3天以上需经人力资源部批准。",
            "source": "员工手册-第3章-假期制度"
        },
        {
            "id": "doc004",
            "text": "加班规定：加班需提前申请，经批准后方可加班。工作日加班按1.5倍工资计算，周末加班按2倍，法定节假日加班按3倍。每日加班不超过3小时，每月不超过36小时。加班需在加班后一个月内调休或发放加班费。",
            "source": "员工手册-第4章-考勤管理"
        },
        {
            "id": "doc005",
            "text": "社保公积金：公司为员工缴纳五险一金，包括养老保险、医疗保险、失业保险、工伤保险、生育保险和住房公积金。个人承担部分从工资中代扣。入职满一个月后开始缴纳，缴纳基数为基本工资。",
            "source": "员工手册-第5章-福利保障"
        },
        {
            "id": "doc006",
            "text": "报销流程：员工因公产生的费用需在费用发生后30天内提交报销申请。报销需提供正规发票，填写报销单，经部门经理审批后提交财务部。超过5000元的报销需财务总监审批。报销款将在提交后10个工作日内到账。",
            "source": "财务制度-第2章-费用报销"
        },
        {
            "id": "doc007",
            "text": "差旅规定：员工因公出差可乘坐高铁二等座、飞机经济舱。住宿标准：一线城市500元/晚，二线城市400元/晚，三线城市300元/晚。出差补助：一线城市200元/天，二线城市150元/天，三线城市100元/天。",
            "source": "财务制度-第3章-差旅管理"
        },
        {
            "id": "doc008",
            "text": "培训发展：公司为员工提供年度培训计划，包括新员工入职培训、专业技能培训、管理能力培训等。员工可申请外部培训，经批准后公司承担80%培训费用，但需签署培训服务协议，服务期不少于2年。",
            "source": "人力资源制度-第4章-培训发展"
        }
    ]

    # 3. 索引文档
    rag.index_documents(documents)

    # 4. 查询示例
    questions = [
        "我有3年工龄，能休多少天年假？",
        "周末加班工资怎么算？",
        "去北京出差住宿标准是多少？",
        "报销需要什么材料？"
    ]

    print("="*60)
    print("开始查询演示")
    print("="*60)
    print()

    for question in questions:
        print(f"\n{'='*60}")
        print(f"问题: {question}")
        print('='*60)
        rag.print_prompt(question)
        print()

    print("\n提示: 将上面的 Prompt 复制到 ChatGPT 或 Claude 即可获得答案！")
    print("如需集成 LLM，请安装 openai 包并配置 API key。")


if __name__ == "__main__":
    demo()
