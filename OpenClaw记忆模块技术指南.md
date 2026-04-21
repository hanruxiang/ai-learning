# OpenClaw 记忆模块技术指南

## 概述

OpenClaw 记忆模块采用 **6 层架构设计**，实现了高效的长期记忆存储、检索和向量搜索功能。

---

## 架构层次

```
┌─────────────────────────────────────────────────────────────┐
│  第 6 层：API 接口层                        │
│  - 统一 API、工具集成、插件扩展                                  │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  第 5 层：搜索管理层                              │
│  - 混合搜索（向量+关键词）、结果排序、时间衰减                         │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  第 4 层：嵌入操作层                           │
│  - 向量生成、批量优化、缓存、故障恢复                                 │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  第 3 层：同步操作层                             │
│  - 文件监听、增量同步、会话更新                                       │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  第 2 层：数据模型层                                │
│  - 数据结构、表结构、分块逻辑                                          │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  第 1 层：数据存储层                           │
│  - SQLite + sqlite-vec 向量扩展                                  │
└─────────────────────────────────────────────────────────────┘
```

| 层级 | 核心文件 | 主要职责 |
|------|----------|----------|
| 6. API 接口层 | `index.ts`, `memory-tool.ts` | 统一接口、工具集成 |
| 5. 搜索管理层 | `manager.ts` | 混合搜索、结果融合 |
| 4. 嵌入操作层 | `manager-embedding-ops.ts` | 向量生成、缓存 |
| 3. 同步操作层 | `manager-sync-ops.ts` | 文件监听、同步 |
| 2. 数据模型层 | `internal.ts`, `memory-schema.ts` | 数据结构、分块 |
| 1. 数据存储层 | `sqlite.ts`, `sqlite-vec.ts` | SQLite、向量索引 |

---

## SQLite 存储结构

### 表结构

```sql
-- 1. meta: 元数据
CREATE TABLE meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

-- 2. files: 文件索引
CREATE TABLE files (
  path TEXT PRIMARY KEY,
  source TEXT NOT NULL DEFAULT 'memory',
  hash TEXT NOT NULL,
  mtime INTEGER NOT NULL,
  size INTEGER NOT NULL
);

-- 3. chunks: 内容分块（核心表）
CREATE TABLE chunks (
  id TEXT PRIMARY KEY,
  path TEXT NOT NULL,
  source TEXT NOT NULL DEFAULT 'memory',
  start_line INTEGER NOT NULL,
  end_line INTEGER NOT NULL,
  hash TEXT NOT NULL,
  model TEXT NOT NULL,
  text TEXT NOT NULL,
  embedding TEXT NOT NULL,
  updated_at INTEGER NOT NULL
);

-- 4. embedding_cache: 嵌入缓存
CREATE TABLE embedding_cache (
  provider TEXT NOT NULL,
  model TEXT NOT NULL,
  provider_key TEXT NOT NULL,
  hash TEXT NOT NULL,
  embedding TEXT NOT NULL,
  dims INTEGER,
  updated_at INTEGER NOT NULL,
  PRIMARY KEY (provider, model, provider_key, hash)
);

-- 5. chunks_fts: 全文搜索索引（FTS5 虚拟表）
CREATE VIRTUAL TABLE chunks_fts USING fts5(
  text,
  id UNINDEXED,
  path UNINDEXED,
  source UNINDEXED,
  model UNINDEXED,
  start_line UNINDEXED,
  end_line UNINDEXED
);
```

### 存储内容示例

| 表 | 存什么 | 用途 |
|---|--------|------|
| `meta` | 版本、配置 | 元数据管理 |
| `files` | 文件列表 | 增量同步、变更检测 |
| `chunks` | 文本分块 + 向量 | **向量语义搜索** |
| `embedding_cache` | 向量缓存 | 避免重复计算 |
| `chunks_fts` | 全文索引 | 关键词搜索 |

---

## Chunk 切分策略

### 切分参数

```typescript
chunkMarkdown(content, {
  tokens: 1000,    // 每个 chunk 约 1000 tokens
  overlap: 200     // chunk 之间重叠 200 tokens
})
```

### 切分规则

1. **按行切分**：保持 Markdown 行结构完整
2. **大小限制**：每个 chunk ≈ `tokens * 4` 字符
3. **重叠策略**：相邻 chunk 重叠 `overlap * 4` 字符
4. **长行处理**：单行超过限制时强制切分

### 举例

```
原文：
# 项目记录
## 数据库迁移
决定使用 PostgreSQL
迁移时间：下周五

切分结果（tokens=50, overlap=20）：

Chunk 1 (lines 1-4):
┌─────────────────────────────┐
│ # 项目记录                   │
│ ## 数据库迁移                │
│ 决定使用 PostgreSQL          │
└─────────────────────────────┘
        ↓ overlap ↓
┌─────────────────────────────┐
Chunk 2 (lines 3-5):          │
│ ## 数据库迁移                │  ← 重叠部分
│ 决定使用 PostgreSQL          │
│ 迁移时间：下周五             │
└─────────────────────────────┘
```

---

## 记忆工具调用流程

### 什么时候调用记忆工具？

`memory_search` 和 `memory_get` 由 **LLM 根据系统提示自主决定**是否调用，不是自动触发。

### 系统提示引导

```
"Before answering anything about prior work, decisions, dates,
people, preferences, or todos: run memory_search on MEMORY.md +
memory/*.md; then use memory_get to pull only the needed lines."
```

### 完整调用流程示例

```
用户: "我上周三关于数据库迁移做了什么决定？"
   ↓
Agent 收到问题，系统提示要求先查记忆
   ↓
LLM 决定调用 memory_search({ query: "数据库迁移 决定" })
   ↓
SQLite 混合搜索（向量 70% + 关键词 30%）
   ↓
返回匹配的 chunks（片段）
   ↓
LLM 调用 memory_get 获取完整上下文
   ↓
LLM 组装最终回复
```

### 两个工具的区别

| 工具 | 从哪里获取 | 返回什么 |
|------|-----------|----------|
| `memory_search` | SQLite | 匹配的 chunk（片段） |
| `memory_get` | 原始文件 | 指定行的完整内容 |

**为什么要读完整内容？**
- Chunk 可能缺少上下文
- 相关内容可能跨越多个 chunk
- LLM 需要足够信息才能准确回答

---

## 向量查询实现

### sqlite-vec 扩展

SQLite 本身不支持向量查询，通过 **sqlite-vec 扩展**实现：

```typescript
import sqliteVec from "sqlite-vec";
sqliteVec.load(db);  // 启用向量功能
```

### 向量查询 SQL

```sql
-- 使用余弦距离搜索相似向量
SELECT c.id, c.path, c.text,
       vec_distance_cosine(v.embedding, ?) AS dist
  FROM vector_index v
  JOIN chunks c ON c.id = v.id
 WHERE c.model = ?
 ORDER BY dist ASC
 LIMIT 5
```

**关键函数**：`vec_distance_cosine(向量1, 向量2)` → 返回距离（越小越相似）

### 降级方案

如果 sqlite-vec 加载失败，在内存中计算余弦相似度：

```typescript
// 备用方案
const scored = candidates.map((chunk) => ({
  chunk,
  score: cosineSimilarity(queryVec, chunk.embedding)
}));
```

---

## 混合搜索策略

### 搜索算法

```typescript
// 向量搜索（70%）+ 关键词搜索（30%）
const [vectorResults, textResults] = await Promise.all([
  searchByVector(queryVec),    // 语义相似度
  searchByFts(query),          // 关键词匹配
]);

// 融合结果
const merged = mergeHybridResults(vectorResults, textResults);

// 时间衰减（30天半衰期）
const ranked = applyTemporalDecay(merged, decayDays = 30);
```

### 支持的嵌入提供商

- OpenAI
- Gemini
- Voyage
- Mistral
- Ollama
- Local

---

## 关键文件路径

| 功能 | 文件 |
|------|------|
| 记忆管理 | `src/memory/manager.ts` |
| 记忆工具 | `src/agents/tools/memory-tool.ts` |
| 系统提示 | `src/agents/system-prompt.ts` |
| 引导文件 | `src/agents/bootstrap-files.ts` |
| 上下文保护 | `src/agents/context-window-guard.ts` |
| 会话历史 | `src/agents/tools/sessions-history-tool.ts` |
| 分块逻辑 | `src/memory/internal.ts` |
| 向量搜索 | `src/memory/manager-search.ts` |
| 嵌入操作 | `src/memory/manager-embedding-ops.ts` |

---

## 核心概念总结

| 概念 | 说明 |
|------|------|
| **Chunk** | 文本分块，是搜索的最小单元 |
| **Embedding** | 文本的向量表示，用于语义搜索 |
| **混合搜索** | 向量搜索 + 关键词搜索，提高准确率 |
| **时间衰减** | 旧记忆权重降低，确保时效性 |
| **增量同步** | 文件变化时只更新受影响的 chunks |
| **重叠分块** | 避免关键信息被切断在 chunk 边界 |
