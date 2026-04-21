# AI 学习资料

> 个人 AI 技术学习笔记与实践项目，涵盖大模型原理、RAG、向量数据库、智能体等核心主题。

---

## 目录结构

```
.
├── bert-diagrams/          # BERT 原理可视化图表 (Excalidraw + PNG)
├── rag/                    # RAG 检索增强生成
│   ├── simple_rag_demo.py  # 简单 RAG 演示
│   ├── complete_rag_system.py # 完整 RAG 系统
│   └── *.excalidraw/*.png  # 架构图与流程图
├── rag-milvus/             # 基于 Milvus 的 RAG 系统
│   ├── main.py             # 入口
│   ├── modules/            # 文档分割、Milvus 存储、检索模块
│   ├── data/               # 示例数据
│   └── docker-compose.yml  # Milvus 容器配置
└── skills/                 # Claude Code 技能 (私有)
```

## 技术指南

### 基础模型

| 文档 | 说明 |
|------|------|
| [Transformer完整指南](./Transformer完整指南.md) | Transformer 架构详解 |
| [BERT原理完整指南](./BERT原理完整指南.md) | 预训练、微调、推理全流程 |
| [BERT模型评估指南](./BERT模型评估指南.md) | 评估指标与错误分析 |
| [LLM训练与微调核心知识](./LLM训练与微调核心知识.md) | 大模型训练方法论 |
| [MoE混合专家架构指南](./MoE混合专家架构指南.md) | MoE 架构原理 |

### RAG 与向量数据库

| 文档 | 说明 |
|------|------|
| [RAG技术完整指南](./rag/RAG技术完整指南.md) | 检索增强生成原理与实现 |
| [Milvus向量数据库完整指南](./Milvus向量数据库完整指南.md) | Milvus 安装、使用、优化 |
| [向量数据库横向对比指南](./向量数据库横向对比指南.md) | 主流向量数据库选型 |

### 智能体与工具

| 文档 | 说明 |
|------|------|
| [智能体意图识别技术指南](./智能体意图识别技术指南.md) | Agent 意图识别方案 |
| [OpenClaw记忆模块技术指南](./OpenClaw记忆模块技术指南.md) | 智能体记忆系统设计 |
| [Claude-Code多Agent协作机制指南](./Claude-Code多Agent协作机制指南.md) | Claude Code Agent 编排 |
| [Claude-Code记忆系统技术指南](./Claude-Code记忆系统技术指南.md) | Claude Code 记忆机制 |
| [主流大模型API接口规范对比指南](./主流大模型API接口规范对比指南.md) | OpenAI / Claude / Gemini API 对比 |

### 调研文档

| 文档 | 说明 |
|------|------|
| [MCP技术调研.pdf](./MCP技术调研.pdf) | Model Context Protocol 技术调研 |
| [A2A技术调研.docx](./A2A技术调研.docx) | Agent-to-Agent 协议调研 |

## 快速开始

### RAG 系统 (简单版)

```bash
cd rag
pip install -r requirements.txt
python simple_rag_demo.py
```

### RAG 系统 (Milvus 版)

```bash
cd rag-milvus
cp .env.example .env
# 编辑 .env 配置 Milvus 连接信息

# 启动 Milvus (Docker)
docker-compose up -d

# 安装依赖
pip install -r requirements.txt

# 运行
python main.py
```

## 技术图表

项目包含多张 Excalidraw 技术图表，位于以下目录：

- `bert-diagrams/` - BERT Self-Attention、推理流程、预训练任务
- `rag/` - RAG 系统架构、工作流程、向量空间语义搜索

## 许可

MIT
