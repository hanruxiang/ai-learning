# Claude Code 多 Agent 协作机制指南

> 理解 Claude Code 中子 Agent 的工作原理、路由机制和执行模式

---

## 核心原理

Claude Code 的 Agent 协作通过 **Task 工具**实现，采用"主-子"架构：

- **主 Agent**：你直接对话的 Claude，负责接收用户消息、决策调度、汇总结果、回复用户
- **子 Agent**：由主 Agent 通过 Task 工具启动的独立实例，负责完成具体任务

**一句话概括：子 Agent 是主 Agent 的"手"，不是"嘴"。用户永远只和主 Agent 交互。**

---

## 工作流程

### 基础流程

```
用户输入消息
    │
    ▼
主 Agent 收到消息 + 系统提示词（含工具定义）+ 对话历史
    │
    ▼
LLM 生成 tool_use（调用 Task 工具）
    │
    ▼
Claude Code 运行时解析 tool_use，启动子 Agent
    │
    ▼
子 Agent 在独立上下文中完成任务，返回文本摘要
    │
    ▼
摘要结果进入主 Agent 上下文
    │
    ▼
主 Agent 继续生成下一步（启动更多 Agent / 汇总 / 回复用户）
```

### 并行执行（无依赖）

```
你: "同时检查安全性和代码质量"
    │
    ▼ 主 Agent 一次输出多个 Task 调用
    ├── Task → 子 Agent A (security-reviewer)  ┐
    ├── Task → 子 Agent B (python-reviewer)    ├─ 同时启动
    └── Task → 子 Agent C (Bash: 跑测试)       ┘
    │
    ▼ 结果同时返回
主 Agent 汇总回复
```

**实现方式**：LLM 在一条输出中包含多个 `tool_use`，Claude Code 运行时检测到多个 Task 调用，同时启动。

### 串行执行（有依赖）

```
你: "先扫安全问题，再根据结果写修复代码"
    │
    ▼ 主 Agent 第一轮输出：只启动一个 Task
Task → 子 Agent A (security-reviewer) → 返回结果 ①
    │
    ▼ 主 Agent 第二轮：上下文中已有结果 ①
Task → 子 Agent B (general-purpose, prompt含①) → 返回结果 ②
    │
    ▼
主 Agent 汇总回复
```

**实现方式**：LLM 判断任务有依赖，第一轮只输出一个 Task 调用。拿到结果后，第二轮才输出第二个 Task 调用，并把前一个结果写入 prompt。

---

## 底层机制：LLM 驱动的 Tool-Use 循环

**没有规则引擎，没有状态机，没有编排器。** 全靠 LLM 的 next-token 预测来决定下一步做什么。

### LLM 输出的原始格式

```json
{
  "content": [
    {
      "type": "text",
      "text": "我来同时启动安全和质量审查..."
    },
    {
      "type": "tool_use",
      "id": "toolu_xxx",
      "name": "Task",
      "input": {
        "subagent_type": "everything-claude-code:security-reviewer",
        "prompt": "扫描 /path/to/project 的安全问题",
        "description": "Security scan"
      }
    }
  ]
}
```

Claude Code 运行时只做两件事：
1. 把工具定义和对话历史喂给 LLM
2. 拿到 LLM 输出的 `tool_use` 后去执行，再把结果喂回去

### 循环过程

```
LLM 生成 tool_call → 运行时执行 → 结果回到上下文 → LLM 再生成下一步
```

---

## Agent 路由机制

### 主 Agent 如何决定启动哪个 Agent

在系统提示词里，Claude Code 把所有可用的 `subagent_type` 列表注入到工具定义中。LLM 根据用户消息和这个列表，**自主决定**调用哪个。

可用的 Agent 列表示例（系统提示词的一部分）：

```
Available agent types:
- Bash              → 只能执行命令
- Explore           → 只能搜索和读文件（用 Haiku 省钱）
- Plan              → 规划实现方案（只读）
- general-purpose   → 全部工具权限
- everything-claude-code:security-reviewer
- everything-claude-code:code-reviewer
- everything-claude-code:python-reviewer
- code-reviewer     (自定义)
- ai-knowledge-tutor (自定义)
...
```

### 路由依据

LLM 的决策依据：
1. **用户消息的语义**：用户说了什么
2. **Agent 的 description**：每个 Agent 的描述中包含触发条件
3. **`<example>` 块**：Agent 定义中的示例对话

### 自定义 Agent 的 description 示例

```markdown
description: |
  Security vulnerability scanner for demo projects.
  Use this agent to scan code for common security issues.

  <example>
  Context: User wants to scan a project for security issues.
  user: "帮我扫描这个项目的安全问题"
  assistant: "I'll launch the demo-security-scout agent."
  <commentary>
  User explicitly asked for a security scan.
  </commentary>
  </example>
```

LLM 读取这些 description 和 example，匹配用户意图，决定是否调用。

---

## 子 Agent 的特性

| 特性 | 说明 |
|-----|------|
| **独立上下文** | 子 Agent 不共享主对话历史，有自己的上下文窗口 |
| **不能嵌套** | 子 Agent 不能再启动子 Agent（单层结构） |
| **结果形式** | 完成后输出文本摘要，不是完整对话记录 |
| **可见性** | 子 Agent 对用户不可见，用户只看到主 Agent 的输出 |
| **信息传递** | 子 Agent 之间不能直接通信，所有信息交换经过主 Agent |

### 前台 vs 后台

| 模式 | 行为 | 适用场景 |
|-----|------|---------|
| **Foreground**（默认） | 阻塞主对话，等子 Agent 完成 | 需要结果才能继续的任务 |
| **Background** | 不阻塞，主 Agent 可以继续 | 不依赖结果的独立任务 |

后台模式限制：自动拒绝所有未预批准的权限请求。

---

## Agent 的三种来源

### 1. 内置 Agent

| Agent | 工具 | 模型 | 用途 |
|-------|------|------|------|
| **Bash** | Bash only | 继承主 Agent | 执行 shell 命令 |
| **Explore** | Read, Glob, Grep | Haiku | 快速搜索和读取（省钱） |
| **Plan** | Read, Glob, Grep | 继承主 Agent | 实现方案规划（只读） |
| **general-purpose** | All tools | 继承主 Agent | 通用任务，全权限 |

### 2. 自定义 Agent

| 位置 | 作用域 |
|------|--------|
| `~/.claude/agents/*.md` | 全局（所有项目可用） |
| `.claude/agents/*.md` | 项目级（仅当前项目） |

### 3. 插件 Agent

通过 MCP 插件提供的 Agent（如 everything-claude-code 插件提供了大量专业 Agent）。

---

## 创建自定义 Agent

Agent 定义就是一个带 YAML frontmatter 的 Markdown 文件：

### 文件结构

```markdown
---
name: my-agent                          # 标识符（必填）
model: sonnet                           # haiku / sonnet / opus（必填）
color: blue                             # blue / cyan / green / yellow / magenta / red（必填）
tools: ["Read", "Grep", "Glob"]         # 限制可用工具（可选，不填则全部）
description: |                          # 触发描述（必填）
  Use this agent when...
  <example>...</example>
---

系统提示词内容，定义 Agent 的行为规范...
```

### tools 字段：安全隔离的关键

```markdown
# 只读审查（不改代码）
tools: ["Read", "Grep", "Glob"]

# 可以修改代码
tools: ["Read", "Grep", "Glob", "Write", "Edit"]

# 可以执行命令
tools: ["Read", "Grep", "Glob", "Bash"]

# 不限制（全部工具）
# 不写 tools 字段即可
```

### 完整配置参考

```yaml
---
name: my-agent
description: What this agent does
tools: ["Read", "Glob", "Grep", "Bash", "Write", "Edit"]
disallowedTools: ["Bash"]          # 显式禁用某工具
model: sonnet                       # haiku / sonnet / opus
maxTurns: 10                        # 最大对话轮次
memory: project                     # 持久记忆（user / project / local）
permissionMode: acceptEdits         # 权限模式
isolation: worktree                 # 在独立 git worktree 中运行
initialPrompt: "先读 README"        # 预设初始 prompt
---
```

### 实际例子：安全审查 Agent

```markdown
---
name: security-scout
model: sonnet
color: red
tools:
  - Read
  - Grep
  - Glob
description: |
  Security vulnerability scanner.
  <example>
  user: "扫描安全问题"
  assistant: "启动 security-scout agent..."
  </example>
---

You are a security vulnerability scanner.

## Scan Checklist
1. Hardcoded Secrets (API keys, passwords, tokens)
2. SQL Injection (f-string/format in SQL)
3. Input Validation
4. XSS Risks

## Process
1. Glob 查找所有源文件
2. Grep 搜索漏洞模式
3. 读取匹配文件
4. 按严重级别分类

## Output Format
| 严重级别 | 文件:行号 | 问题类型 | 描述 | 修复建议 |
```

---

## 模型选择策略

| 模型 | 能力 | 成本 | 适用场景 |
|------|------|------|---------|
| **Haiku** | Sonnet 的 90% | 1/3 | 探索、简单搜索、快速检查 |
| **Sonnet** | 最强编码 | 基准 | 代码生成、分析、审查 |
| **Opus** | 最强推理 | 5x | 复杂架构决策、深度分析 |

自定义 Agent 可以通过 `model` 字段指定模型，不写则继承主 Agent 的模型。

---

## Agent Teams（实验性）

跨会话的多 Agent 协作模式，多个独立的 Claude Code 进程互相通信：

```bash
export CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS=1
```

特性：
- 邮箱系统实现 Agent 间通信
- 共享任务列表
- 空闲通知机制
- SendMessage 工具直接通信

适用场景：长时间运行的并行任务。日常使用子 Agent 模式即可。

---

## 实践建议

1. **限制工具权限**：审查类 Agent 只给只读工具，防止意外修改代码
2. **选择合适模型**：简单任务用 Haiku 省钱，复杂任务用 Sonnet/Opus
3. **写清晰的 description**：包含 `<example>` 块帮助 LLM 正确路由
4. **设置 maxTurns**：防止子 Agent 无限消耗 token
5. **用 worktree 隔离**：并行修改文件时使用 `isolation: worktree` 避免冲突
6. **利用持久记忆**：频繁运行的 Agent 设置 `memory: project` 积累项目知识

---

## 失败处理与防无限循环

> 详细的失败处理机制见 [Claude-Code失败处理与防无限循环机制.md](./Claude-Code失败处理与防无限循环机制.md)

### 核心原则

**错误 → 喂回 LLM → LLM 自己决定怎么办。** 没有用代码写死重试策略。

### 防无限循环的兜底机制

| 层级 | 机制 | 说明 |
|------|------|------|
| **第1层** | maxTurns | 主循环 `while(true)` 每轮检查，超限硬终止 ✂ |
| **第2层** | Auto Compact | 上下文快满时自动压缩，压缩多次后 LLM 自然停止 |
| **第3层** | max_output_tokens 恢复限制 | 连续 3 次输出被截断 → 放弃恢复 |
| **第4层** | API 指数退避重试 | 429/5xx 自动重试，超限终止 |
| **第5层** | Auto Mode 保护 | 连续被拒 3 次或累计 20 次 → 退出 auto mode |

### 子 Agent 失败不影响主 Agent

子 Agent 崩溃 → 返回部分结果给主 Agent → 主 Agent 继续正常工作。错误在 Agent 边界被消化。

---

*文档生成时间: 2026-04-02*
*基于 Claude Code 实际对话整理*
