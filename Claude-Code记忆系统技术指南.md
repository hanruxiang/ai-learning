# Claude Code 记忆系统技术指南

## 概述

Claude Code 的记忆系统**没有使用 RAG 或向量数据库**，而是一套纯文件系统 + LLM 辅助的方案。核心思路是让模型自己管理 markdown 文件，通过文件名 + 描述做 LLM 排序来实现相关性检索。

---

## 存储结构

### 目录位置

记忆文件不在 `~/.claude/` 根目录，而是按 git 仓库隔离存储：

```
~/.claude/projects/<sanitized-git-root>/memory/
├── MEMORY.md                    ← 索引文件（始终加载到 system prompt）
├── user-prefs.md                ← 用户偏好
├── feedback-code-style.md       ← 反馈/风格指导
├── project-decisions.md         ← 项目决策
└── logs/                        ← 每日日志（KAIROS 模式）
    └── 2026/04/2026-04-02.md
```

`<sanitized-git-root>` 是项目 git 根目录的 sanitized 路径，例如项目在 `/Users/hrx/code/my-app`，对应路径为 `~/.claude/projects/-Users-hrx-code-my-app/memory/`。

### 记忆文件格式

每个记忆文件使用 YAML frontmatter + markdown 内容：

```markdown
---
name: user-prefs
description: User prefers TypeScript and Bun runtime
type: user
---

具体内容...
```

### 记忆分类（4 种类型）

| 类型 | 说明 | 默认可见性 |
|------|------|-----------|
| `user` | 用户角色、目标、偏好 | 始终私有 |
| `feedback` | 工作方式反馈——纠偏和确认 | 默认私有 |
| `project` | 进行中的工作上下文、截止日期、决策 | 倾向团队共享 |
| `reference` | 外部系统指针——Linear、Grafana、Slack | 通常团队共享 |

### 不应该记忆的内容

- 代码模式（代码本身就是文档）
- 架构信息（直接看代码）
- Git 历史（直接查 git）
- 调试方案（一次性问题）
- CLAUDE.md 已有的内容
- 临时的任务细节

---

## 四层记忆架构

### 1. CLAUDE.md 层（静态指令）

项目目录层级发现的 markdown 文件，每次对话都加载：

```
~/.claude/CLAUDE.md              ← 用户全局指令
~/.claude/rules/*.md             ← 用户全局规则（按目录组织）
<project>/CLAUDE.md              ← 项目根指令
<project>/.claude/CLAUDE.md      ← 项目 .claude 指令
<project>/src/CLAUDE.md          ← 子目录级指令（嵌套）
<project>/CLAUDE.local.md        ← 本地覆盖（不入 git）
```

发现机制：从项目根到 CWD 逐级扫描，支持 `@include` 指令（递归展开，最大深度 5）、YAML frontmatter、glob 条件匹配。注入方式是拼到 user context message 中。

### 2. Auto-Memory 层（跨会话持久记忆）

核心的记忆系统，存储在 `~/.claude/projects/<slug>/memory/` 目录。

**写入路径（两种方式）：**

1. **主 agent 直接写** — 模型在对话中通过 FileWrite/Edit 工具直接写文件
2. **后台 extractMemories agent** — 每轮对话结束后，后台 fork 一个子 agent 分析对话内容，主动提取值得记忆的信息

后台 agent 的约束：
- 只能用 Read/Grep/Glob + 有限的 Edit/Write（仅限 memdir 目录）
- 最多跑 5 轮
- 与主 agent 互斥（主 agent 已写过就跳过）

**读取路径（每轮查询动态计算）：**

通过 `findRelevantMemories()` 实现，具体流程：

1. **扫描** memdir 下所有 `.md` 文件，读取前 30 行 frontmatter
2. **格式化**为文本 manifest（文件名 + 描述 + 类型 + 时间戳），最多 200 条
3. **调用 Sonnet** 做 LLM 排序，输入用户查询 + manifest，返回最相关的 ≤5 个文件名
4. **读取**选中文件内容（每个文件上限 200 行 / 4KB）
5. **注入**为 `<system-reminder>` 附件

**这不是传统的 Rerank，而是一次普通的 LLM API 调用，让 Sonnet 做"选择题"。**

**MEMORY.md** 是特殊的索引文件，始终加载到 system prompt（截断到 200 行 / 25KB）。

### 3. Session Memory 层（会话内笔记）

用于解决上下文窗口溢出问题。当对话压缩（compact）时，提前提取关键信息为结构化笔记：

```markdown
## Session Title
## Current State
## Task specification
## Files and Functions
## Workflow
## Errors & Corrections
## Learnings
## Key results
## Worklog
```

实现方式：
- 通过 post-sampling hook 触发
- Fork 子 agent（只能用 FileEditTool）
- 上下文达 10K token 首次提取，之后每增长 5K 更新
- 压缩时注入压缩后对话，保证关键信息不丢

### 4. Auto-Dream 层（记忆整理）

后台定期运行的记忆整理任务：
- 每天最多运行一次
- 至少积累 5 个新会话才触发
- Fork 子 agent，阅读多个会话 transcript，合并/去重/整理记忆文件

---

## 检索机制详解

### Sonnet 排序的具体实现

```typescript
// findRelevantMemories.ts:98
const result = await sideQuery({
  model: getDefaultSonnetModel(),    // 固定用 Sonnet，不受用户选择的模型影响
  system: "你是一个记忆选择器，选出最相关的记忆文件（最多5个）",
  messages: [{
    role: 'user',
    content: `Query: ${query}\n\nAvailable memories:\n${manifest}`,
  }],
  max_tokens: 256,
  output_format: { type: 'json_schema', schema: { ... } },
})
```

输入给 Sonnet 的内容示例：

```
Query: 帮我写一个用户模块，需要 CRUD 接口

Available memories:
- [user] user-prefs.md (2 days ago): 偏好 TypeScript，使用 pnpm
- [project] project-decisions.md (3 days ago): 使用 Prisma + PostgreSQL
- [feedback] code-style.md (5 days ago): 代码风格偏好简洁
```

Sonnet 返回 JSON：

```json
{ "selected_memories": ["project-decisions.md", "code-style.md"] }
```

### 与传统 Rerank 的区别

| 维度 | Claude Code 做法 | 传统 Rerank |
|------|-----------------|-------------|
| 模型 | Sonnet（通用 LLM） | 专门的 cross-encoder 模型 |
| 输入 | 文件名 + 描述（几十字） | query + 文档全文 |
| 输出 | 选中/未选中（二值选择） | 相关性分数（连续值排序） |
| 速度 | ~1-2 秒 | ~10-50ms |
| 成本 | 每次 ~几百 token | 几乎为零 |
| 粒度 | 粗（基于文件名+描述） | 细（基于内容语义） |

### 调用频率控制

每轮 query loop 会尝试调用，但有多层过滤：

| 过滤层 | 条件 |
|--------|------|
| `isAutoMemoryEnabled()` | 环境变量 / 设置关闭则跳过 |
| Feature Flag | `tengu_moth_copse` 远程配置开关 |
| 输入检查 | 单词输入（如 "help"）跳过 |
| 会话总量上限 | 累计注入 ≥ 60KB 停止，compact 后重置 |
| 去重 | 已注入路径不传给 Sonnet，已通过工具读过的不注入 |

调用方式是**异步预取**（非阻塞），与主模型的 API 调用并行执行。如果 Sonnet 还没返回主模型就停了，结果直接丢弃。

### sideQuery 强制走 Anthropic

记忆排序的 `sideQuery()` 底层通过 `getAnthropicClient()` 创建客户端，只支持四种 provider：

- Anthropic Direct（`ANTHROPIC_API_KEY`）
- AWS Bedrock
- Google Vertex
- Azure Foundry

即使主对话用的 GLM 等非 Anthropic 模型，记忆排序仍然固定用 Sonnet + Anthropic API。没有 OpenAI 兼容接口。

---

## 数据流总图

```
写入路径：
  对话中 → 主 agent 通过工具写 memdir 文件
  对话后 → extractMemories 后台 agent 自动提取
  定期   → autoDream 合并/去重整理

读取路径（每次查询时）：
  ┌─────────────────────────────────────────────┐
  │ System Prompt（固定加载）                     │
  │   ├── 记忆行为指令（怎么读/写记忆）             │
  │   └── MEMORY.md 索引内容                      │
  ├─────────────────────────────────────────────┤
  │ User Context                                │
  │   └── CLAUDE.md 层级内容（项目/用户规则）       │
  ├─────────────────────────────────────────────┤
  │ Attachments（每轮动态计算）                    │
  │   └── relevant_memories（Sonnet 选出的         │
  │       ≤5 个最相关记忆文件，带陈旧警告）           │
  └─────────────────────────────────────────────┘
        │
        ▼
    发送给主模型 API
```

---

## 与 OpenClaw 记忆系统的对比

| 维度 | Claude Code | OpenClaw |
|------|-------------|----------|
| 检索方式 | LLM 排序（Sonnet 看文件名+描述选 5 个） | 混合检索（BM25 + 向量 + MMR） |
| 存储 | 纯文件系统（.md 文件） | SQLite + sqlite-vec（向量索引） |
| 嵌入模型 | 无 | OpenAI/Gemini/Voyage/Ollama/本地 |
| 写入方式 | 主 agent + 后台 fork agent | 后台提取 |
| 索引文件 | MEMORY.md（手动/自动维护） | FTS5 + 向量索引（自动） |
| 相关性粒度 | 粗（基于文件名+描述） | 细（基于内容嵌入） |
| 跨会话共享 | 按项目 git 目录隔离 | 按 agent 隔离 + 团队共享 |
| 成本 | 每轮有 Sonnet API 调用成本 | 本地计算，无 API 成本 |
| 实现复杂度 | 低（纯文件 + LLM） | 高（向量库 + 嵌入 + 混合检索） |

---

## 手动操作

### 查看记忆目录

```bash
# 查看所有项目的记忆
ls ~/.claude/projects/

# 查看特定项目的记忆
ls ~/.claude/projects/-Users-hrx-code-my-app/memory/
```

### 手动创建记忆文件

```bash
mkdir -p ~/.claude/projects/-Users-hrx-code-my-app/memory

# 创建索引文件
cat > ~/.claude/projects/-Users-hrx-code-my-app/memory/MEMORY.md << 'EOF'
# Memory Index
- [user] code-style.md: User prefers concise code
EOF

# 创建具体记忆文件
cat > ~/.claude/projects/-Users-hrx-code-my-app/memory/code-style.md << 'EOF'
---
name: code-style
description: User prefers concise code style
type: user
---

- 代码风格保持简易，不要过度抽象
- 不要写冗长的注释
EOF
```

### 在 Claude Code 中操作

```
/memory              ← 打开记忆文件选择器，可创建/编辑/开关自动记忆
```

### 环境变量控制

```bash
# 关闭自动记忆
export CLAUDE_CODE_DISABLE_AUTO_MEMORY=1

# 自定义记忆目录
export CLAUDE_COWORK_MEMORY_PATH_OVERRIDE=/custom/path/
```

---

## 反编译版注意事项

在这个反编译项目中（`feature()` 始终返回 `false`），以下功能被关闭：

| Feature Flag | 功能 | 代码位置 |
|-------------|------|---------|
| `tengu_moth_copse` | 记忆相关性检索预取 | `attachments.ts:2368` |
| `tengu_passport_quail` | 后台自动提取记忆 | `paths.ts:70` |
| `tengu_session_memory` | Session Memory | SessionMemory 模块 |
| `tengu_onyx_plover` | Auto-Dream 整理 | autoDream 模块 |
| `tengu_herring_clock` | Team Memory | teamMemPaths.ts |

如需开启，修改 `src/entrypoints/cli.tsx:3`：

```typescript
const ENABLED_FLAGS = new Set([
  'tengu_moth_copse',
  'tengu_passport_quail',
  'tengu_session_memory',
  'tengu_onyx_plover',
])
const feature = (name: string) => ENABLED_FLAGS.has(name);
```

开启后仍需 Anthropic API key，因为 Sonnet 排序通过 `sideQuery()` → `getAnthropicClient()` 调用。

---

## 快速总结

### 日常感知

| 时刻 | 发生了什么 | 对应层 |
|------|-----------|--------|
| **每次启动 Claude Code** | 自动读取项目/用户的 CLAUDE.md 规则 | 第 1 层 |
| **每轮对话中** | Sonnet 从记忆目录选出 ≤5 个相关文件注入 | 第 2 层 |
| **对话太长时** | 压缩前自动提取关键信息为结构化笔记 | 第 3 层 |
| **后台定期** | 整理合并分散的记忆文件，去重清理 | 第 4 层 |

### 一句话总结各层

| 层 | 名称 | 一句话 |
|---|------|--------|
| 1 | CLAUDE.md | **静态规则** — 每次对话都加载的项目/用户指令 |
| 2 | Auto-Memory | **跨会话记忆** — 按项目存储的 .md 文件，Sonnet 动态选相关文件 |
| 3 | Session Memory | **压缩保护** — 对话太长时提取笔记，compact 后塞回防止信息丢失 |
| 4 | Auto-Dream | **垃圾回收** — 定期整理第 2 层，合并去重过时信息 |

### 各层触发条件与注入方式

| 层 | 存储位置 | 触发时机 | 注入方式 |
|---|---------|---------|---------|
| 1 | `~/.claude/` 和 `<project>/.claude/` | 每次对话启动 | user context message |
| 2 | `~/.claude/projects/<slug>/memory/*.md` | 每轮查询 | `<system-reminder>` |
| 3 | 会话临时文件 | 上下文达 10K token 提取，每增 5K 更新 | compact 时注入 |
| 4 | 整理第 2 层文件 | 每天最多一次，≥5 个新会话后 | 离线运行，不直接注入 |

### KAIROS 每日日志（内部功能）

`logs/` 目录下的每日日志（如 `2026/04/2026-04-02.md`）属于 **KAIROS 模式**，是 Anthropic 内部的 Assistant 永久会话功能，普通用户无法使用。KAIROS 模式下模型以 append-only 方式往当天日志文件追加条目，再由 `/dream` 技能夜间整理为 MEMORY.md 和主题文件。
