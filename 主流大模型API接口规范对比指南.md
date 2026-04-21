# 主流大模型 API 接口规范对比指南

> 更新时间：2026-03
> 涵盖模型：OpenAI GPT、Anthropic Claude、Google Gemini、智谱 GLM、阿里通义千问 Qwen、DeepSeek

## 目录

1. [API 格式总览](#1-api-格式总览)
2. [模型规格对比（上下文 / 最大输出）](#2-模型规格对比上下文--最大输出)
3. [各厂商 API 详细规范](#3-各厂商-api-详细规范)
   - [OpenAI GPT](#openai-gpt)
   - [Anthropic Claude](#anthropic-claude)
   - [Google Gemini](#google-gemini)
   - [智谱 GLM](#智谱-glm)
   - [通义千问 Qwen](#通义千问-qwen)
   - [DeepSeek](#deepseek)
4. [流式输出对比](#4-流式输出对比)
5. [Function Calling / Tools 对比](#5-function-calling--tools-对比)
6. [多模态支持对比](#6-多模态支持对比)
7. [定价对比](#7-定价对比)
8. [SDK 兼容性速查](#8-sdk-兼容性速查)

---

## 1. API 格式总览

| 厂商 | API 风格 | 兼容 OpenAI | 基础端点 |
|------|---------|:-----------:|---------|
| **OpenAI** | Chat Completions / Responses | 原生 | `https://api.openai.com/v1/` |
| **Anthropic Claude** | Messages API | 不兼容 | `https://api.anthropic.com/v1/messages` |
| **Google Gemini** | generateContent | 不兼容 | `https://generativelanguage.googleapis.com/v1beta/` |
| **智谱 GLM** | OpenAI 兼容 | 兼容（国内） | `https://open.bigmodel.cn/api/paas/v4/` |
| **通义千问 Qwen** | OpenAI 兼容 | 兼容 | `https://dashscope.aliyuncs.com/compatible-mode/v1/` |
| **DeepSeek** | OpenAI 兼容 | 兼容 | `https://api.deepseek.com/v1/` |

### 请求格式对比

**OpenAI 风格（OpenAI / Qwen / DeepSeek / GLM）：**

```json
POST /v1/chat/completions
Authorization: Bearer $API_KEY

{
  "model": "gpt-4o",
  "messages": [
    {"role": "system", "content": "你是一个助手"},
    {"role": "user", "content": "你好"}
  ],
  "temperature": 0.7,
  "max_tokens": 4096,
  "stream": false,
  "tools": [...]
}
```

**Anthropic Claude 风格：**

```json
POST /v1/messages
x-api-key: $API_KEY
anthropic-version: 2023-06-01

{
  "model": "claude-sonnet-4-20250514",
  "max_tokens": 4096,
  "system": "你是一个助手",
  "messages": [
    {"role": "user", "content": "你好"}
  ],
  "stream": false,
  "tools": [...]
}
```

**Google Gemini 风格：**

```json
POST /v1beta/models/gemini-2.5-pro:generateContent?key=$API_KEY

{
  "contents": [
    {"role": "user", "parts": [{"text": "你好"}]}
  ],
  "systemInstruction": {"parts": [{"text": "你是一个助手"}]},
  "generationConfig": {
    "temperature": 0.7,
    "maxOutputTokens": 4096
  },
  "tools": [...]
}
```

### 关键差异一览

| 特性 | OpenAI | Claude | Gemini | GLM | Qwen | DeepSeek |
|------|--------|--------|--------|-----|------|----------|
| system 消息 | messages 中 | 独立 `system` 字段 | `systemInstruction` | messages 中 | messages 中 | messages 中 |
| 最大 token 参数 | `max_tokens` 或 `max_output_tokens` | `max_tokens`（必填） | `maxOutputTokens` | `max_tokens` | `max_tokens` | `max_tokens` |
| 流式参数 | `stream: true` | `stream: true` | `streamGenerateContent` 端点 | `stream: true` | `stream: true` | `stream: true` |
| 鉴权方式 | Bearer Token | x-api-key Header | URL 参数或 OAuth | Bearer Token | Bearer Token | Bearer Token |

---

## 2. 模型规格对比（上下文 / 最大输出）

### 旗舰模型

| 模型 | 上下文窗口 | 最大输出 | 参数量 |
|------|-----------|---------|--------|
| **GPT-5** | 400K | 128K | 未公开 |
| **Claude Opus 4.6** | 1M | 128K（Beta 300K） | 未公开 |
| **Claude Sonnet 4.6** | 1M | 64K（Beta 300K） | 未公开 |
| **Gemini 2.5 Pro** | 1M | 65K | 未公开 |
| **Gemini 3.1 Pro** | 1M | 65K | 未公开 |
| **GLM-5** | 200K | 128K | 744B (MoE 40B active) |
| **Qwen3-Max** | 256K（非思考）/ 80K（思考） | 64K | >1T (MoE) |
| **DeepSeek V4** | 128K+ | 8K-32K | 未公开 |
| **DeepSeek R1** | 128K | 32K（最优 8K） | 671B (MoE) |

### 高性价比模型

| 模型 | 上下文窗口 | 最大输出 |
|------|-----------|---------|
| **GPT-4.1** | 1M | 32K |
| **GPT-4o mini** | 128K | 16K |
| **Claude Haiku 4.5** | 200K | 8K |
| **Gemini 2.5 Flash** | 1M | 65K |
| **Gemini 2.5 Flash-Lite** | 1M | 65K |
| **GLM-4-Flash** | 128K | 4K |
| **GLM-4-Long** | 1M | 4K |
| **Qwen3-Plus** | 128K | 32K |
| **DeepSeek V3** | 128K | 8K |

---

## 3. 各厂商 API 详细规范

### OpenAI GPT

**端点：**
- Chat Completions: `POST /v1/chat/completions`
- Responses API（新版）: `POST /v1/responses`

**核心请求参数：**

| 参数 | 类型 | 必填 | 说明 |
|------|------|:----:|------|
| `model` | string | 是 | 模型 ID |
| `messages` | array | 是 | 消息列表 `[{"role", "content"}]` |
| `max_tokens` / `max_output_tokens` | int | 否 | 最大输出 token 数 |
| `temperature` | float | 否 | 0-2，默认 1 |
| `top_p` | float | 否 | 核采样，默认 1 |
| `stream` | bool | 否 | 是否流式输出 |
| `tools` | array | 否 | 函数调用定义 |
| `tool_choice` | string/object | 否 | `"auto"` / `"none"` / 指定函数 |
| `response_format` | object | 否 | `"text"` / `"json_object"` / 结构化 JSON Schema |
| `stop` | string/array | 否 | 停止序列 |
| `n` | int | 否 | 生成几个候选，默认 1 |
| `frequency_penalty` | float | 否 | -2 到 2 |
| `presence_penalty` | float | 否 | -2 到 2 |

**消息角色：** `system` / `user` / `assistant` / `tool`

**Function Calling：**
```json
"tools": [
  {
    "type": "function",
    "function": {
      "name": "get_weather",
      "description": "获取天气",
      "parameters": {
        "type": "object",
        "properties": {
          "city": {"type": "string"}
        },
        "required": ["city"]
      }
    }
  }
]
```

**特色功能：** 结构化输出（JSON Schema）、Web 搜索工具、文件搜索、代码解释器、Responses API（新版）

---

### Anthropic Claude

**端点：** `POST https://api.anthropic.com/v1/messages`

**鉴权：**
```
x-api-key: $API_KEY
anthropic-version: 2023-06-01
content-type: application/json
```

**核心请求参数：**

| 参数 | 类型 | 必填 | 说明 |
|------|------|:----:|------|
| `model` | string | 是 | 模型 ID |
| `messages` | array | 是 | 消息列表（不含 system） |
| `max_tokens` | int | **是** | 最大输出 token 数（必填） |
| `system` | string | 否 | 系统提示（独立字段，不在 messages 中） |
| `temperature` | float | 否 | 0-1，默认 1 |
| `top_p` | float | 否 | 默认未设置 |
| `top_k` | int | 否 | Anthropic 独有参数 |
| `stream` | bool | 否 | 是否流式输出 |
| `tools` | array | 否 | 工具定义 |
| `tool_choice` | object | 否 | `{"type": "auto"}` / `{"type": "any"}` / 指定 |
| `stop_sequences` | array | 否 | 停止序列 |
| `metadata` | object | 否 | 用户 ID 等元数据 |
| `thinking` | object | 否 | 扩展思考模式（budget_tokens） |

**消息角色：** `user` / `assistant`

**Function Calling：**
```json
"tools": [
  {
    "name": "get_weather",
    "description": "获取天气",
    "input_schema": {
      "type": "object",
      "properties": {
        "city": {"type": "string"}
      },
      "required": ["city"]
    }
  }
]
```

**返回格式差异：**
```json
{
  "content": [
    {"type": "text", "text": "回答内容"},
    {"type": "tool_use", "id": "toolu_xxx", "name": "get_weather", "input": {"city": "北京"}}
  ],
  "stop_reason": "end_turn" | "tool_use" | "max_tokens"
}
```

**特色功能：** 扩展思考（Extended Thinking）、PDF 输入、缓存提示（Prompt Caching）、消息批次 API（支持 300K 输出 Beta）

---

### Google Gemini

**端点：**
- 生成: `POST /v1beta/models/{model}:generateContent?key=$KEY`
- 流式: `POST /v1beta/models/{model}:streamGenerateContent?key=$KEY`

**核心请求参数：**

| 参数 | 类型 | 必填 | 说明 |
|------|------|:----:|------|
| `model` | string | 是 | 模型 ID（路径参数） |
| `contents` | array | 是 | 内容列表 `[{"role", "parts"}]` |
| `systemInstruction` | object | 否 | 系统指令 |
| `generationConfig` | object | 否 | 生成配置 |
| `tools` | array | 否 | 工具定义 |
| `toolConfig` | object | 否 | 工具配置 |

**generationConfig 子参数：**

| 参数 | 类型 | 说明 |
|------|------|------|
| `temperature` | float | 0-2 |
| `topP` | float | 核采样 |
| `topK` | int | Top-K 采样 |
| `maxOutputTokens` | int | 最大输出 token |
| `stopSequences` | array | 停止序列 |
| `responseMimeType` | string | `"text/plain"` / `"application/json"` |
| `responseSchema` | object | 结构化输出 Schema |

**消息格式差异（parts 结构）：**
```json
{
  "contents": [
    {
      "role": "user",
      "parts": [{"text": "你好"}, {"inline_data": {"mime_type": "image/png", "data": "base64..."}}]
    }
  ]
}
```

**Function Calling：**
```json
"tools": [
  {
    "function_declarations": [
      {
        "name": "get_weather",
        "description": "获取天气",
        "parameters": {
          "type": "object",
          "properties": {
            "city": {"type": "string"}
          },
          "required": ["city"]
        }
      }
    ]
  }
]
```

**返回格式差异：**
```json
{
  "candidates": [
    {
      "content": {
        "parts": [
          {"text": "回答内容"},
          {"functionCall": {"name": "get_weather", "args": {"city": "北京"}}}
        ]
      }
    }
  ]
}
```

**特色功能：** 原生多模态（图文音视频）、Google Search Grounding、Gemini Live API（实时语音对话）、代码执行、3 级思考模式

---

### 智谱 GLM

**端点：** `POST https://open.bigmodel.cn/api/paas/v4/chat/completions`

**API 风格：** OpenAI 兼容格式，可直接使用 OpenAI SDK。

**核心请求参数：**

| 参数 | 类型 | 必填 | 说明 |
|------|------|:----:|------|
| `model` | string | 是 | 模型名（如 `glm-5`） |
| `messages` | array | 是 | 消息列表 |
| `max_tokens` | int | 否 | 默认 4096 |
| `temperature` | float | 否 | 默认 0.7 |
| `top_p` | float | 否 | 默认 0.7 |
| `stream` | bool | 否 | 流式输出 |
| `tools` | array | 否 | 函数调用 |
| `request_id` | string | 否 | 请求追踪 ID |
| `do_sample` | bool | 否 | 是否采样 |

**消息角色：** `system` / `user` / `assistant` / `tool`

**Function Calling：** 格式与 OpenAI 一致（`type: "function"`, `function.name`, `function.parameters`）

**特色功能：** 上下文缓存（Context Caching）、流式工具调用（stream-tool）、深度思考模式（GLM-5 / GLM-4.7）

---

### 通义千问 Qwen

**端点：** `POST https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions`

**API 风格：** OpenAI 兼容格式，可直接使用 OpenAI SDK。

**核心请求参数：**

| 参数 | 类型 | 必填 | 说明 |
|------|------|:----:|------|
| `model` | string | 是 | 模型名（如 `qwen3-max`） |
| `messages` | array | 是 | 消息列表 |
| `max_tokens` | int | 否 | 1 到模型最大输出 |
| `temperature` | float | 否 | 默认 0.7 |
| `top_p` | float | 否 | 默认 0.8 |
| `stream` | bool | 否 | 流式输出 |
| `tools` | array | 否 | 函数调用 |
| `enable_thinking` | bool | 否 | 启用思考模式 |
| `thinking_budget` | int | 否 | 思考预算（token 数） |
| `repetition_penalty` | float | 否 | 重复惩罚，1.0-2.0 |

**消息角色：** `system` / `user` / `assistant` / `tool`

**Function Calling：** 格式与 OpenAI 一致

**特色功能：** 思考/非思考模式切换、上下文缓存折扣、ChunkFlow（100 万上下文）、百炼平台 Agent 框架

---

### DeepSeek

**端点：** `POST https://api.deepseek.com/v1/chat/completions`

**API 风格：** OpenAI 完全兼容，可直接使用 OpenAI SDK。

**核心请求参数：**

| 参数 | 类型 | 必填 | 说明 |
|------|------|:----:|------|
| `model` | string | 是 | `deepseek-chat` 或 `deepseek-reasoner` |
| `messages` | array | 是 | 消息列表 |
| `max_tokens` | int | 否 | 最大输出 token |
| `temperature` | float | 否 | 默认 1 |
| `top_p` | float | 否 | 默认 1 |
| `stream` | bool | 否 | 流式输出 |
| `tools` | array | 否 | 函数调用 |
| `response_format` | object | 否 | `{"type": "json_object"}` |

**消息角色：** `system` / `user` / `assistant` / `tool`

**推理模型（R1）特殊返回：**
```json
{
  "choices": [{
    "message": {
      "role": "assistant",
      "reasoning_content": "让我一步步思考...",
      "content": "最终答案是..."
    }
  }]
}
```

R1 模型会额外返回 `reasoning_content` 字段，包含完整的思维链过程。

**特色功能：** 推理模式（reasoning_content）、JSON 强制输出、FIM 续写、Prefix Caching

---

## 4. 流式输出对比

| 厂商 | 流式参数 | 流式协议 | 响应格式 |
|------|---------|---------|---------|
| **OpenAI** | `stream: true` | SSE | `choices[0].delta.content` |
| **Claude** | `stream: true` | SSE | `event: content_block_delta` |
| **Gemini** | `streamGenerateContent` 端点 | SSE / gRPC | `candidates[0].content.parts[0].text` |
| **GLM** | `stream: true` | SSE | `choices[0].delta.content` |
| **Qwen** | `stream: true` | SSE | `choices[0].delta.content` |
| **DeepSeek** | `stream: true` | SSE | `choices[0].delta.content` |

### OpenAI 流式示例

```python
from openai import OpenAI
client = OpenAI()

stream = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "讲个故事"}],
    stream=True,
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

### Claude 流式示例

```python
import anthropic
client = anthropic.Anthropic()

with client.messages.stream(
    model="claude-sonnet-4-20250514",
    max_tokens=4096,
    messages=[{"role": "user", "content": "讲个故事"}],
) as stream:
    for text in stream.text_stream:
        print(text, end="")
```

### Gemini 流式示例

```python
import google.generativeai as genai
model = genai.GenerativeModel("gemini-2.5-pro")

response = model.generate_content(
    "讲个故事",
    stream=True,
)
for chunk in response:
    print(chunk.text, end="")
```

### DeepSeek / Qwen / GLM 流式示例（OpenAI SDK 兼容）

```python
from openai import OpenAI

# DeepSeek
client = OpenAI(api_key="xxx", base_url="https://api.deepseek.com/v1")
# Qwen
# client = OpenAI(api_key="xxx", base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")
# GLM
# client = OpenAI(api_key="xxx", base_url="https://open.bigmodel.cn/api/paas/v4")

stream = client.chat.completions.create(
    model="deepseek-chat",
    messages=[{"role": "user", "content": "讲个故事"}],
    stream=True,
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

---

## 5. Function Calling / Tools 对比

| 厂商 | 工具定义字段名 | Schema 字段 | 返回格式 | 工具结果回传方式 |
|------|--------------|------------|---------|----------------|
| **OpenAI** | `tools[].function` | `function.parameters` | `tool_calls[].function` | `role: "tool"`, `tool_call_id` |
| **Claude** | `tools[]` | `input_schema` | `content[{type: "tool_use"}]` | `content[{type: "tool_result"}]` |
| **Gemini** | `tools[].function_declarations` | `parameters` | `parts[{functionCall}]` | `parts[{functionResponse}]` |
| **GLM** | `tools[].function` | `function.parameters` | `tool_calls[].function` | `role: "tool"`, `tool_call_id` |
| **Qwen** | `tools[].function` | `function.parameters` | `tool_calls[].function` | `role: "tool"`, `tool_call_id` |
| **DeepSeek** | `tools[].function` | `function.parameters` | `tool_calls[].function` | `role: "tool"`, `tool_call_id` |

**关键区别：**

1. **Claude** 的工具定义是扁平结构（直接在 tools 下），不是 `type: "function"` 包裹
2. **Claude** 用 `input_schema` 而不是 `parameters`
3. **Gemini** 用 `function_declarations`（复数）包裹，返回用 `functionCall` / `functionResponse`
4. **Gemini** 内置了 Google Search 等官方工具，可以和自定义函数组合使用
5. **GLM / Qwen / DeepSeek** 与 OpenAI 格式完全一致

---

## 6. 多模态支持对比

| 能力 | OpenAI | Claude | Gemini | GLM | Qwen | DeepSeek |
|------|--------|--------|--------|-----|------|----------|
| 图片输入 | GPT-4o+ | 全系列 | 全系列 | GLM-4V | Qwen-VL | 暂不支持 |
| 图片输出 | DALL-E | 暂不支持 | Imagen 3 | 暂不支持 | 暂不支持 | 暂不支持 |
| 语音输入 | Whisper / GPT-4o | 暂不支持 | Gemini Live | 暂不支持 | Qwen-Omni | 暂不支持 |
| 语音输出 | TTS API | 暂不支持 | Gemini Live | 暂不支持 | Qwen-Omni | 暂不支持 |
| 视频理解 | GPT-4o | 暂不支持 | Gemini 1.5+ | GLM-4V | Qwen-VL | 暂不支持 |
| PDF 输入 | 暂不支持 | 原生支持 | Vertex AI | 暂不支持 | 暂不支持 | 暂不支持 |
| 实时对话 | Realtime API | 暂不支持 | Gemini Live | 暂不支持 | 暂不支持 | 暂不支持 |

---

## 7. 定价对比

> 价格为每百万 token，数据截至 2026-03，可能随时变动

### 旗舰模型（输入 / 输出）

| 模型 | 输入价格 | 输出价格 | 备注 |
|------|---------|---------|------|
| GPT-5 | $10 | $30 | ~$0.75M 上下文以上加价 |
| Claude Opus 4.6 | $5 | $25 | 200K 以上加价 |
| Claude Sonnet 4.6 | $3 | $15 | |
| Gemini 2.5 Pro | $1.25 | $15 | |
| Gemini 3.1 Pro | $1.25 | $12 | Preview |
| GLM-5 | ¥5 | ¥10 | 国内定价 |
| Qwen3-Max | ¥2.5 | ¥12 | 32K 以内输入 |

### 高性价比模型

| 模型 | 输入价格 | 输出价格 |
|------|---------|---------|
| GPT-4.1 | $2 | $8 |
| GPT-4o mini | $0.15 | $0.60 |
| Claude Haiku 4.5 | $0.80 | $4 |
| Gemini 2.5 Flash | $0.10 | $0.50 |
| Gemini 2.5 Flash-Lite | $0.05 | $0.15 |
| GLM-4-Flash | **免费** | **免费** |
| GLM-4-Air | ¥1 | ¥1 |
| DeepSeek V3 | $0.27 | $1.10 |
| DeepSeek R1 | $0.55 | $2.19 |

---

## 8. SDK 兼容性速查

### OpenAI 兼容阵营（改 base_url 即可）

```python
from openai import OpenAI

# DeepSeek
client = OpenAI(api_key="sk-xxx", base_url="https://api.deepseek.com/v1")

# Qwen
client = OpenAI(api_key="sk-xxx", base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")

# GLM
client = OpenAI(api_key="xxx", base_url="https://open.bigmodel.cn/api/paas/v4")

# 通用调用
response = client.chat.completions.create(
    model="对应模型名",
    messages=[{"role": "user", "content": "你好"}],
    stream=True,
)
```

### 各厂商官方 SDK

```python
# OpenAI
pip install openai
from openai import OpenAI

# Claude
pip install anthropic
import anthropic
client = anthropic.Anthropic()

# Gemini
pip install google-generativeai
import google.generativeai as genai

# GLM（国内用 zhipuai 包）
pip install zhipuai
from zhipuai import ZhipuAI
client = ZhipuAI(api_key="xxx")

# Qwen（国内用 dashscope 包）
pip install dashscope
import dashscope

# DeepSeek（直接用 openai SDK）
pip install openai
```

### 统一调用示例（LiteLLM / OneAPI）

```python
# 使用 litellm 统一调用所有模型
pip install litellm

import litellm
litellm.api_key = "xxx"

# OpenAI
litellm.completion(model="gpt-4o", messages=[...])
# Claude
litellm.completion(model="claude-sonnet-4-20250514", messages=[...])
# Gemini
litellm.completion(model="gemini/gemini-2.5-pro", messages=[...])
# DeepSeek
litellm.completion(model="deepseek/deepseek-chat", messages=[...])
# Qwen
litellm.completion(model="openai/qwen3-max", messages=[...], api_base="https://dashscope.aliyuncs.com/compatible-mode/v1")
```

---

## 参考链接

- [OpenAI API Models](https://developers.openai.com/api/docs/models)
- [Anthropic Claude Models Overview](https://platform.claude.com/docs/en/about-claude/models/overview)
- [Google Gemini API Models](https://ai.google.dev/gemini-api/docs/models)
- [智谱 AI 开放文档](https://docs.bigmodel.cn)
- [阿里云百炼模型列表](https://help.aliyun.com/zh/model-studio/models)
- [DeepSeek API 文档](https://api-docs.deepseek.com/zh-cn/)
- [OpenAI Streaming Guide](https://developers.openai.com/api/docs/guides/streaming-responses/)
- [Anthropic Messages API](https://platform.claude.com/docs/en/build-with-claude/working-with-messages)
- [Gemini Function Calling](https://ai.google.dev/gemini-api/docs/function-calling)
