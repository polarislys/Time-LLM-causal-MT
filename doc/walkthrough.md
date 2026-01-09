# Time-LLM + 分层因果模块 架构图

## 📐 整体架构

```mermaid
flowchart TB
    subgraph Input["📊 输入层"]
        X["时间序列 X<br/>(B, T, N)"]
        XMark["时间标记<br/>(B, T, 4)"]
    end

    subgraph Preprocessing["🔧 预处理"]
        Norm["标准化层"]
        Stats["统计特征提取<br/>min/max/median/trends"]
        Patch["Patch Embedding<br/>(B×N, P, d_model)"]
    end

    subgraph CausalBranch["🔗 因果知识分支"]
        direction TB
        subgraph HierEncoder["HierarchicalCausalEncoder"]
            EdgeEnc["边编码器<br/>cause + effect + lag + strength"]
            StaticEnc["静态编码器<br/>(warmup阶段)"]
            CrossAttn["交叉注意力池化<br/>K个query tokens"]
            Mix["残差混合<br/>(1-w)×static + w×learned"]
        end
        CausalPrompt["简化因果Prompt<br/>C:HUFL↑←MULL(L2)→OT(L3)"]
        CausalTokens["因果Soft Tokens<br/>(B, K, d_llm)"]
    end

    subgraph LLMBranch["🧠 LLM处理分支"]
        Tokenizer["GPT2 Tokenizer"]
        PromptEmb["Prompt Embeddings<br/>(B×N, Lp, d_llm)"]
        Reprogram["Reprogramming Layer<br/>时序→文本空间映射"]
        Concat["拼接<br/>[Prompt | Causal | Patch]"]
        GPT2["GPT2 Backbone<br/>(6层, 768维)"]
    end

    subgraph Output["📈 输出层"]
        Project["输出投影"]
        Denorm["反标准化"]
        Pred["预测结果<br/>(B, H, N)"]
    end

    subgraph Loss["📉 损失函数"]
        MSE["MSE Loss"]
        CausalLoss["因果一致性Loss"]
        TotalLoss["Total Loss<br/>= MSE + λ×Causal"]
    end

    %% 数据流
    X --> Norm --> Stats
    Stats --> Patch
    Stats -->|trends| HierEncoder
    Stats -->|trends| CausalPrompt
    
    HierEncoder --> CausalTokens
    CausalPrompt --> Tokenizer --> PromptEmb
    
    Patch --> Reprogram
    
    PromptEmb --> Concat
    CausalTokens --> Concat
    Reprogram --> Concat
    
    Concat --> GPT2 --> Project --> Denorm --> Pred
    
    Pred --> MSE --> TotalLoss
    Pred --> CausalLoss --> TotalLoss
```

---

## 🔍 核心组件详解

### 1️⃣ 输入处理

```
时间序列 X: (Batch=8, Time=512, Variables=7)
                    │
                    ▼
            ┌───────────────┐
            │   Normalize   │
            └───────┬───────┘
                    │
        ┌───────────┼───────────┐
        ▼           ▼           ▼
    统计特征    趋势计算     Patch切分
    min/max    diff→mean    (B×N, 64, 32)
    median
```

### 2️⃣ 分层因果编码器

```
因果关系数据 (106条)
        │
        ▼ 筛选top-100强边
┌───────────────────────────────────────────┐
│          HierarchicalCausalEncoder        │
├───────────────────────────────────────────┤
│                                           │
│   ┌─────────────┐    ┌─────────────┐     │
│   │ 边编码器    │    │ 静态编码器  │     │
│   │ cause_emb   │    │ Linear(100) │     │
│   │ effect_emb  │    │     ↓       │     │
│   │ lag_emb     │    │   GELU      │     │
│   │ strength    │    │     ↓       │     │
│   │     ↓       │    │ (K, d_model)│     │
│   │ (E, d_model)│    └──────┬──────┘     │
│   └──────┬──────┘           │            │
│          │                  │            │
│          ▼                  │            │
│   ┌─────────────┐           │            │
│   │ Cross-Attn  │◄──trends  │            │
│   │ K queries   │           │            │
│   │     ↓       │           │            │
│   │ (B,K,d_model│           │            │
│   └──────┬──────┘           │            │
│          │                  │            │
│          └────────┬─────────┘            │
│                   ▼                      │
│          ┌───────────────┐               │
│          │  残差混合     │               │
│          │ (1-w)×S + w×L │               │
│          │ w = warmup    │               │
│          └───────┬───────┘               │
│                  │                       │
│                  ▼                       │
│          ┌───────────────┐               │
│          │  输出投影     │               │
│          │ (B, K, d_llm) │               │
│          └───────────────┘               │
└───────────────────────────────────────────┘
                   │
                   ▼
           因果Soft Tokens
            (B, 8, 768)
```

### 3️⃣ GPT2处理流程

```
┌──────────────────────────────────────────────────────────┐
│                    序列拼接                               │
├──────────────────────────────────────────────────────────┤
│                                                          │
│  Prompt Emb    Causal Tokens    Patch Emb               │
│  (B×N, ~30,    (B×N, 8, 768)    (B×N, 64, 768)          │
│   768)                                                   │
│      │              │               │                    │
│      └──────────────┼───────────────┘                    │
│                     ▼                                    │
│              ┌─────────────┐                             │
│              │   Concat    │                             │
│              │ dim=1       │                             │
│              └──────┬──────┘                             │
│                     │                                    │
│                     ▼                                    │
│         (B×N, ~102, 768)  ← 总序列长度                   │
│                     │                                    │
│                     ▼                                    │
│              ┌─────────────┐                             │
│              │   GPT2      │                             │
│              │  6 layers   │                             │
│              │  768 dim    │                             │
│              └──────┬──────┘                             │
│                     │                                    │
│                     ▼                                    │
│         (B×N, ~102, 768)                                 │
└──────────────────────────────────────────────────────────┘
```

### 4️⃣ 损失函数

```
                预测输出 Ŷ
                    │
        ┌───────────┼───────────┐
        ▼                       ▼
   ┌─────────┐            ┌──────────────┐
   │ MSE     │            │ Causal Loss  │
   │ (Ŷ, Y)  │            │ 符号一致性   │
   └────┬────┘            └──────┬───────┘
        │                        │
        │     λ = 0.1 × warmup   │
        │          │             │
        └──────────┼─────────────┘
                   ▼
            ┌─────────────┐
            │ Total Loss  │
            │ = MSE + λ×C │
            └─────────────┘
```

---

## 📊 关键参数

| 参数 | 值 | 说明 |
|-----|---|-----|
| `batch_size` | 8 | 批次大小 |
| `seq_len` | 512 | 输入序列长度 |
| `pred_len` | 96 | 预测长度 |
| `n_vars` | 7 | 变量数 (ETTh1) |
| `causal_token_k` | 8 | 因果token数量 |
| `max_edges` | 100 | 最大因果边数 |
| `d_model` | 32 | 模型维度 |
| `d_llm` | 768 | GPT2隐藏维度 |
| `llm_layers` | 6 | GPT2层数 |
| `max_length` | 512 | Prompt最大长度 |

---

## 🔄 训练流程

```mermaid
flowchart LR
    subgraph Epoch["每个Epoch"]
        direction TB
        SetEpoch["设置epoch<br/>用于warmup"]
        Train["训练循环"]
        Vali["验证"]
        Test["测试"]
        EarlyStop{"Early<br/>Stopping?"}
    end
    
    SetEpoch --> Train --> Vali --> Test --> EarlyStop
    EarlyStop -->|No| SetEpoch
    EarlyStop -->|Yes| Save["保存模型"]
```

---

## 🎯 创新点总结

1. **分层因果编码**：将因果图压缩为K个可学习token
2. **Warmup机制**：静态→学习的平滑过渡
3. **趋势自适应**：不同样本关注不同因果关系
4. **简化Prompt**：O(1)复杂度，固定长度
5. **因果一致性Loss**：符号一致性正则化
