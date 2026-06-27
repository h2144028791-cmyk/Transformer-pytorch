# Transformer-pytorch

这是我在学习 Transformer 过程中完成的一个 PyTorch 练习项目，任务选择为**英文到中文的机器翻译**。项目的目标不是直接调用封装好的 `nn.Transformer`，而是尽量按照《Attention Is All You Need》的结构，把 Encoder、Decoder、Multi-Head Attention、Position Encoding、Mask、Feed Forward、Noam 学习率调度和 Beam Search 等核心组件拆开实现一遍。

对我来说，这个仓库更像是一份“可运行的学习笔记”，记录了我学习transformer的过程以及自己的一些心得体会

## 项目内容

项目目前覆盖了一个基础机器翻译系统的主要流程：

- 使用 SentencePiece 训练英文和中文 BPE 子词分词器；
- 构建中英平行语料的数据集、padding、batch 和 attention mask；
- 从底层模块实现 Encoder-Decoder Transformer；
- 使用 CrossEntropyLoss 训练自回归翻译模型；
- 使用 Noam 学习率策略进行 warmup 和衰减；
- 使用 SacreBLEU 在验证集上评估翻译效果；
- 使用 Beam Search 进行推理阶段解码。

当前数据规模：

| 数据集 | 句对数 |
| --- | ---: |
| train | 176,943 |
| dev | 25,278 |
| test | 50,556 |

当前配置中使用的主要超参数：

| 参数 | 值 |
| --- | ---: |
| `d_model` | 512 |
| `n_heads` | 8 |
| `n_layers` | 6 |
| `d_ff` | 2048 |
| `dropout` | 0.1 |
| `batch_size` | 32 |
| `beam_size` | 3 |
| `src_vocab_size` / `tgt_vocab_size` | 32,000 |

## 项目结构

```text
.
├── beam_decoder.py          # Beam Search 解码
├── config.py                # 模型、训练、路径和设备配置
├── main.py                  # 训练、验证和 BLEU 评估入口
├── translate.py             # 单句翻译入口
├── model/
│   ├── tf_model.py          # Transformer 主体结构
│   └── train_utils.py       # Loss 计算与 Noam 学习率调度
├── tools/
│   ├── data_loader.py       # Dataset、Batch、mask 构造
│   ├── tokenizer_utils.py   # SentencePiece 分词器加载
│   └── create_exp_folder.py # 实验目录创建
├── tokenizer/
│   ├── tokenize.py          # 训练 SentencePiece 分词器
│   ├── eng.model / .vocab
│   └── chn.model / .vocab
└── data/
    ├── json/                # train/dev/test 平行语料
    ├── corpus.en
    └── corpus.ch
```

## 理论学习心得

### 1. Self-Attention 的核心是“动态查表”

传统 RNN 需要按时间顺序传递隐藏状态，而 Self-Attention 让序列中任意两个 token 可以直接建立联系。我的理解是：每个 token 会生成三个向量 `Q`、`K`、`V`。

- `Q` 表示当前位置想查询什么信息；
- `K` 表示每个位置能提供什么索引；
- `V` 表示真正被聚合的内容；
- `QK^T` 得到相关性分数，softmax 后作为权重加权求和 `V`。

代码中的缩放点积注意力对应公式：

```text
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
```

除以 `sqrt(d_k)` 的意义是避免维度变大后点积值过大，导致 softmax 过早饱和，梯度变小。通过手写这部分，我对“注意力不是玄学，而是一种可微分的内容寻址机制”理解得更清楚了。

### 2. Multi-Head Attention 不是简单重复，而是学习不同子空间

单个注意力头只能在一个表示空间中计算相关性。多头注意力会把 `d_model` 拆成多个较小的子空间，每个 head 独立学习一种对齐关系，最后再 concat 并线性变换。

在翻译任务中，不同 head 可能关注不同层面的关系，例如：

- 主语和谓语的搭配；
- 修饰语和中心词；
- 长距离依赖；
- 源语言和目标语言之间的局部对齐。

实现时最重要的是张量形状变化：从 `[batch, seq_len, d_model]` 变成 `[batch, head, seq_len, d_k]`，注意力计算结束后再转回 `[batch, seq_len, d_model]`。这让我意识到 Transformer 的很多难点不只是公式，而是如何把公式正确落到 batch 维度和 head 维度上。

### 3. Positional Encoding 解决“并行计算缺少顺序感”的问题

Self-Attention 本身对输入顺序不敏感。如果不加入位置信息，模型只知道有哪些 token，不知道它们的先后关系。

本项目使用正弦/余弦位置编码：

```text
PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
```

我对这部分的理解是：不同频率的三角函数给每个位置生成唯一但连续的表示，使模型既能区分绝对位置，也能通过线性关系学习相对位置信息。相比直接学习位置 embedding，这种方式还能自然外推到训练长度之外的位置。

### 4. Encoder 和 Decoder 的职责不同

Encoder 的任务是把源语言句子编码成上下文表示。每一层由两部分组成：

- self-attention：建模源句内部 token 之间的关系；
- feed-forward network：对每个位置做非线性变换。

Decoder 的任务是基于已生成的目标词和 Encoder 的输出继续生成下一个词。它比 Encoder 多了一个 cross-attention：

- masked self-attention：只能看见已经生成的目标词；
- cross-attention：用目标端表示作为 query，去源端 memory 中取信息；
- feed-forward network：继续增强每个位置的表达。

这让我更明确地理解了翻译模型中的两个阶段：Encoder 负责“读懂原文”，Decoder 负责“在不偷看答案的情况下逐词写译文”。

### 5. Mask 是训练自回归模型的关键

项目中主要有两类 mask：

- padding mask：屏蔽 `<pad>`，避免模型把补齐长度的无效 token 当成真实内容；
- subsequent mask：屏蔽未来 token，保证 Decoder 在预测第 `t` 个词时只能看到 `1...t-1` 的目标词。

之前只看公式时，我容易忽略 mask 的重要性。真正实现后才发现，mask 直接决定了训练目标是否成立。如果 Decoder 训练时能看到未来词，loss 会虚假变低，但推理时模型无法使用这些信息，训练和推理就会脱节。

### 6. 残差连接和 LayerNorm 保证深层模型可训练

Transformer 每个子层外都有残差连接和 LayerNorm。本项目采用的是 Pre-LN 风格：

```text
x + Dropout(Sublayer(LayerNorm(x)))
```

我对这部分的理解是：

- 残差连接提供梯度直通路径，缓解深层网络训练困难；
- LayerNorm 稳定每个样本内部的特征分布；
- Dropout 用于降低过拟合风险。

如果只关注注意力机制，很容易低估这些“工程结构”的价值。实际训练时，模型能否稳定收敛，往往取决于这些细节。

### 7. Feed Forward Network 提供逐位置的非线性表达能力

注意力层负责跨位置的信息交互，而 FFN 负责对每个位置的表示做更强的非线性变换。它的结构是：

```text
Linear(d_model, d_ff) -> ReLU -> Dropout -> Linear(d_ff, d_model)
```

这里 `d_ff` 通常比 `d_model` 大很多。本项目中 `d_model=512`，`d_ff=2048`，相当于先升维再压回去。我的理解是：attention 负责“混合信息”，FFN 负责“加工信息”，两者交替堆叠形成 Transformer 的表达能力。

### 8. Noam 学习率策略体现了 Transformer 训练的节奏

本项目实现了论文中的学习率调度：

```text
lr = factor * d_model^(-0.5) * min(step^(-0.5), step * warmup^(-1.5))
```

训练前期使用 warmup 逐步增大学习率，避免模型参数在随机初始化阶段被过大的梯度破坏；训练后期再按步数衰减，让模型逐渐稳定。这个过程让我理解到：优化器不只是选择 Adam 或 SGD，学习率曲线本身也是模型能否训练好的重要部分。

### 9. Beam Search 是生成质量和搜索成本的折中

贪心解码每一步只选概率最大的 token，容易因为局部最优导致整体句子不佳。Beam Search 会保留多个候选序列，每一步扩展后选择累计 log probability 更高的路径。

本项目中 `beam_size=3`。它不会保证找到全局最优翻译，但相比 greedy decoding 通常更稳。实现 Beam Search 后，我对“模型输出的是概率分布，而最终译文还取决于解码策略”这件事有了更具体的认识。

## 训练与推理

建议使用 Python 3.10。项目提供了 `pyproject.toml`，也保留了 `requirements.txt`。

使用 uv：

```bash
uv sync
uv run python main.py
```

或使用 pip：

```bash
pip install -r requirements.txt
python main.py
```

单句翻译：

```bash
python translate.py
```

说明：模型权重文件较大，已在 `.gitignore` 中忽略。训练后的权重默认保存在 `run/train/exp*/weights/` 下。

## 当前结果

当前仓库中曾训练出验证集 BLEU 约为 `26.30` 的权重文件。这个结果对我来说主要用于验证实现链路是通的：数据处理、模型训练、验证评估和解码推理可以完整跑起来。

我没有把这个项目定位为高性能翻译系统，而是把它作为学习 Transformer 原理的实践项目。相比单纯追求指标，我更重视以下收获：

- 能从张量维度角度理解 attention 的计算过程；
- 能解释 Encoder、Decoder、mask、position encoding 各自解决的问题；
- 能把论文公式对应到 PyTorch 代码；
- 能理解训练阶段 teacher forcing 和推理阶段自回归解码的差异；
- 能独立搭建一个从分词到 BLEU 评估的机器翻译最小闭环。

## 后续改进方向

这个项目后续还可以继续完善：

- 增加训练日志可视化，记录 loss、BLEU 和学习率曲线；
- 增加单元测试，重点验证 mask、attention shape、beam search 回溯逻辑；
- 对比 greedy decoding、beam search 和不同 `beam_size` 的效果；
- 尝试 Label Smoothing，观察对翻译质量和过拟合的影响；
- 增加 checkpoint resume，方便中断后继续训练；
- 整理代码注释编码问题，让中文注释在不同环境下稳定显示；
- 尝试使用更小配置跑通 CPU demo，降低复现实验门槛。

## 总结

完成这个项目后，我最大的体会是：Transformer 的核心并不只是“注意力机制”四个字，而是一组互相配合的设计。

Attention 负责建立 token 之间的依赖，multi-head 让模型在多个子空间里观察句子，position encoding 补上顺序信息，mask 保证自回归训练的正确性，残差连接和 LayerNorm 让深层网络可训练，Noam 学习率让优化过程更稳定，Beam Search 则把概率分布转化为可读的译文。

通过从零实现这些模块，我不只是知道 Transformer “是什么”，也更清楚它“为什么这样设计”。
