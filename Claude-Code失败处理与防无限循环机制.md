# Claude Code 失败处理与防无限循环机制

> 理解 Claude Code 如何处理工具/Agent 失败，以及防止 LLM 陷入无限循环的多层防护

---

## 核心原则

**错误 → 喂回 LLM → LLM 自己决定怎么办。**

Claude Code 没有用代码写死重试/回退策略。错误信息被格式化后，作为 `tool_result`（带 `is_error: true`）塞回 LLM 上下文，让 LLM 推理下一步行动。

正常情况下 LLM 几次失败后会换策略（换工具、换参数、直接告诉用户做不到）。极端情况下有多层硬性兜底强制终止。

---

## 工具调用失败处理

### 处理流程

源码：`src/services/tools/toolExecution.ts`

```
工具执行抛错
    │
    ▼
formatError(error) — 格式化错误信息
    │
    ▼
runPostToolUseFailureHooks() — 触发 PostToolUseFailure 钩子
    │                              （钩子可以注入 additionalContext）
    ▼
构造 tool_result 消息，设置 is_error: true
    │
    ▼
返回给 LLM 上下文，LLM 下一轮看到错误，自己决定怎么办
```

### 源码关键片段

```typescript
// toolExecution.ts:1715-1724
return [
  {
    message: createUserMessage({
      content: [
        {
          type: 'tool_result',
          content,            // formatError(error) 的结果
          is_error: true,     // ← 标记为错误
          tool_use_id: toolUseID,
        },
      ],
    }),
  },
]
```

LLM 收到的消息：
```json
{
  "type": "tool_result",
  "content": "Error calling Bash: Command exited with non-zero status code 1",
  "is_error": true,
  "tool_use_id": "toolu_xxx"
}
```

### 工具不存在的处理

```typescript
// toolExecution.ts:396-410
yield {
  message: createUserMessage({
    content: [{
      type: 'tool_result',
      content: `<tool_use_error>Error: No such tool available: ${toolName}</tool_use_error>`,
      is_error: true,
      tool_use_id: toolUse.id,
    }],
  }),
}
```

LLM 收到错误后，下一轮会换一个有效的工具。

---

## 子 Agent 失败处理

源码：`src/tools/AgentTool/AgentTool.tsx`

### 前台 Agent 失败

```
子 Agent 抛错
    │
    ├─ AbortError（用户取消）→ 直接抛出，终止
    │
    └─ 其他错误:
       │
       ▼
     保留已收集的 agentMessages（部分结果）
       │
       ▼
     把部分结果作为 tool_result 返回给主 Agent
```

关键设计：**子 Agent 失败不会崩掉主 Agent**。它尝试返回已收集的部分结果。

```typescript
// AgentTool.tsx:1227-1233
// 子 Agent 出错后，返回部分结果给主 Agent
logForDebugging("Sync agent recovering from error with N messages");
```

### 后台 Agent 失败

```
后台子 Agent 抛错
    │
    ▼
failAsyncAgent(taskId, errorMessage) — 标记任务为失败
    │
    ▼
主 Agent 通过通知机制得知失败
```

后台 Agent 的特殊限制：如果缺少权限，工具调用会**静默失败**，Agent 继续运行但没有那个工具的结果。

---

## 权限拒绝处理

| 场景 | 处理方式 | LLM 看到 |
|------|---------|---------|
| **用户按 ESC 取消** | 返回 `CANCEL_MESSAGE` | 知道用户取消了 |
| **权限规则拒绝** | 工具不执行，返回拒绝原因 | 知道为什么被拒 |
| **Auto mode 分类器拒绝** | 触发 `PermissionDenied` 钩子 | 可尝试替代方案 |
| **PreToolUse 钩子拒绝** | 返回 `permissionDecision: "deny"` + 原因 | 理解拒绝原因 |

---

## 多层防无限循环机制

### 第一层：maxTurns（最大轮次）⭐ 最硬的兜底

源码：`src/query.ts:1707-1714`

主循环是 `while(true)`，但每轮结束时检查：

```typescript
// query.ts:1707
if (maxTurns && nextTurnCount > maxTurns) {
  yield createAttachmentMessage({
    type: 'max_turns_reached',
    maxTurns,
    turnCount: nextTurnCount,
  })
  return { reason: 'max_turns', turnCount: nextTurnCount }
}
```

到达上限后**硬性中断**，返回 `error_max_turns`，LLM 没有选择余地。

- **主 Agent**：由 `--max-turns` 参数控制
- **子 Agent**：由 Agent 定义的 `maxTurns` frontmatter 字段控制

### 第二层：Auto Compact（上下文自动压缩）

对话历史快塞满上下文窗口时，自动触发压缩：
- 旧对话被总结成摘要，腾出空间继续
- 压缩太多次后信息损失严重，LLM 无法正常工作，自然停止

### 第三层：max_output_tokens 恢复限制

源码：`src/query.ts:164`

```typescript
const MAX_OUTPUT_TOKENS_RECOVERY_LIMIT = 3
```

LLM 连续 3 次因输出 token 用尽被截断 → 直接放弃恢复，终止。

### 第四层：API 级别重试（指数退避）

源码：`src/services/api/withRetry.ts`

处理**基础设施错误**（网络超时、限流、服务端错误），不处理工具逻辑失败：

```
API 请求失败（429 限流、5xx 服务端错误）
    │
    ▼
自动重试，指数退避（1s → 2s → 4s → ...）
    │
    ▼
达到最大重试次数 → 彻底失败
```

### 第五层：Auto Mode 权限拒绝保护

```
连续被权限拒绝 3 次 → 退出 auto mode，回到手动
累计被权限拒绝 20 次 → 退出 auto mode
```

防止 LLM 在 auto mode 下反复尝试被拒绝的操作。

### 第六层：子 Agent 隔离保护

子 Agent 崩溃 → 返回部分结果 → 主 Agent 拿到的是部分结果 + 错误信息，不是崩溃信号。主 Agent 崩溃的链路在子 Agent 这一层被切断。

---

## 完整防护链

```
工具失败 → is_error 喂回 LLM
    │
    ├─ LLM 换个工具重试 → 成功 → 继续 ✅
    │
    ├─ LLM 反复失败 → 轮次 +1
    │       │
    │       ├─ turnCount > maxTurns → 硬终止 ✂
    │       │
    │       └─ 上下文快满 → 自动压缩 → 压缩后继续
    │               │
    │               └─ 压缩多次信息不足 → LLM 自然停止
    │
    ├─ API 层面 429/5xx → withRetry 指数退避 → 超限终止 ✂
    │
    ├─ LLM 输出被截断 3 次 → 放弃恢复终止 ✂
    │
    └─ Auto mode 反复被拒 → 退出 auto mode ✂
```

---

## Hooks 干预点

Claude Code 提供了多个 Hook 钩子，允许用户自定义错误处理行为：

| Hook | 触发时机 | 能做什么 |
|------|---------|---------|
| **PreToolUse** | 工具执行前 | 拦截/拒绝工具调用，注入 `permissionDecisionReason` |
| **PostToolUseFailure** | 工具失败后 | 注入 `additionalContext` 给 LLM 更多上下文 |
| **PermissionDenied** | 权限被拒后 | 设置 `retry: true` 让 LLM 重试 |
| **SubagentStop** | 子 Agent 停止时 | 用 `decision: "block"` 阻止子 Agent 停止，强制继续 |
| **TeammateIdle** | Agent Teams 成员空闲时 | 用 exit code 2 发送反馈，强制成员继续工作 |
| **StopFailure** | API 错误导致回合结束时 | 记录错误类型（rate_limit, authentication_failed 等） |

### PostToolUseFailure 示例

```json
{
  "hookSpecificOutput": {
    "hookEventName": "PostToolUseFailure",
    "additionalContext": "测试失败是因为 8080 端口被占用。请先终止占用端口的进程。"
  }
}
```

这会让 LLM 收到额外的上下文信息，辅助它做出更好的决策。

### PermissionDenied retry 示例

```json
{
  "hookSpecificOutput": {
    "hookEventName": "PermissionDenied",
    "retry": true
  }
}
```

设置 `retry: true` 后，Claude Code 会在对话中添加一条消息，告诉 LLM 它可以重试被拒绝的工具调用。

---

## 设计哲学

| 信念 | 说明 |
|------|------|
| **LLM 驱动恢复** | 把错误当作信息的一部分交给 LLM 处理，而不是用代码写死重试策略 |
| **硬兜底防失控** | maxTurns 是最后的保险丝，防止极端情况下无限消耗 token |
| **隔离防传染** | 子 Agent 崩溃不影响主 Agent，错误在边界被消化 |
| **Hook 可扩展** | 默认行为不够时，用户可以通过 Hook 自定义错误处理 |

---

*文档生成时间: 2026-04-02*
*基于 Claude Code 源码分析和官方文档整理*
