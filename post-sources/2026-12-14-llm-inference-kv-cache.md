---
title: "从 Transformer 到大语言模型：推理与 KV Cache"
date: 2026-12-14
author: zoyass
tags: [读书笔记]
permalink: /2026/12/14/llm-inference-kv-cache/
---

这篇接着上一篇 [Self-Attention](https://zoyassisoe.github.io/2024/01/09/self-attention/) 往下写。上一篇最后说到，预测的时候把已经生成的词接到序列后面，再去预测下一个词。

这里有个问题，假如模型已经读完了 8192 个 token，往后每多生成一个 token，都要把前面这 8192 个位置重新算一遍吗？

把这个问题放到上一篇的矩阵乘法里面看，其实就是，**给输入矩阵多加一列，原来算好的哪些列还可以用？**

## 现在的大模型改了哪些地方

上一篇讲的是 2017 年用来做机器翻译的 Transformer。Encoder 处理原文，Decoder 一边看前面已经生成的译文，一边通过 Cross-Attention 去读 Encoder 的输出。

现在很多生成式语言模型用的是 Decoder-only 架构。拿 [Llama 3 的文本模型](https://arxiv.org/html/2407.21783v3) 来说，问题和回答放在同一个序列里。生成回答的时候，前面的问题也在这个序列里，直接通过因果 Self-Attention 就能读到。所以这里没有单独的 Encoder，也没有原来 Decoder 里读 Encoder 输出的那层 Cross-Attention。

再看其中一层。沿用上一篇的记号，一个 token 对应一列，输入为 $X$，省略层号：

$$
\begin{aligned}
U&=X+\operatorname{Attn}(\operatorname{RMSNorm}(X)),\\
Y&=U+\operatorname{FFN}(\operatorname{RMSNorm}(U)).
\end{aligned}
$$

和上一篇对照一下，残差连接还在，有几个地方变了。

**归一化。** 原来是先做残差相加，再做 LayerNorm。这里先归一化，再把结果送进 Attention 或 FFN，最后加回原来的输入，叫 Pre-Norm。至于用哪种归一化是另外一个问题。RMSNorm 把每列除以它的均方根（实际计算时在根号内加一个很小的数），再逐维乘上可学习的系数。不像 LayerNorm，它不先减去均值。

**位置编码。** 原来在输入端把位置编码和词向量相加。这里用 [RoPE](https://arxiv.org/html/2104.09864v5)，每层把投影得到的 $q,k$ 按各自的位置做旋转。记位置 $i$ 对应的旋转矩阵为 $R_i$，则

$$
(R_iq^i)^T(R_jk^j)=(q^i)^TR_{j-i}k^j.
$$

两个绝对位置相减，内积里面就出现了相对位置。后面缓存 $k$ 的时候，还要注意这个旋转是在什么地方做的。

**前馈网络。** [LLaMA](https://arxiv.org/html/2302.13971v1) 用了 SwiGLU。拿其中一列 $u$ 来看，

$$
\operatorname{FFN}(u)=W_2\big[\operatorname{SiLU}(W_1u)\odot(W_3u)\big].
$$

同一个输入做两次投影，一路经过激活函数，和另一路逐元素相乘，再映射回原来的维度。这里的 $\odot$ 表示逐元素相乘。

有些模型还会把 FFN 换成一组专家，由路由器给每个 token 选出其中几个，再把结果加权合起来，比如 [Mixtral](https://arxiv.org/abs/2401.04088)。这是 MoE。它解决的是这一层选哪些网络来算，和下面 Attention 的几个头共用一份 K、V 是两件事。

## 一次推理到底算了什么

Tokenizer 先把输入文本转换成一串 token ID。一个 token 不一定对应一个汉字或者一个英文单词。把这些 ID 拿去查 Embedding 矩阵，就得到了前面的 $X$。

假设输入为 $x_1,\ldots,x_n$。经过所有层和最后一次归一化，取最后一列 $h_n$，做一次线性变换：

$$
z_n=W_{\rm out}h_n,\qquad z_n\in\mathbb{R}^{|\mathcal{V}|}.
$$

$\mathcal V$ 是词表。$z_n$ 里面每个数是一个候选 token 的分数，这组分数叫 logits。注意第 $n$ 个位置给出的分数，是用来预测第 $n+1$ 个 token 的。

直接取分数最大的那个就是贪心解码。如果要采样，可以给定温度 $\tau>0$，计算

$$
p(x_{n+1}=j\mid x_1,\ldots,x_n)
=\frac{\exp(z_{n,j}/\tau)}{\sum_r\exp(z_{n,r}/\tau)}.
$$

温度越低，概率越集中在分数高的几个 token 上。还可以按概率从大到小排序，取累计概率刚好达到或超过阈值 $p$ 的最短前缀，在这个集合里重新归一化再采样，也就是 top-p。

### Prefill 和 Decode

只看一条请求，开启 [KV Cache](https://huggingface.co/docs/transformers/main/en/cache_explanation)，按最普通的自回归方式生成。把输入记为 $x_1,\ldots,x_n$，新生成的 token 依次记为 $y_1,y_2,\ldots$。

| 阶段 | 这次送进模型的 token | 算完后缓存的长度 | 用这次的输出选出 |
| --- | --- | --- | --- |
| Prefill | $x_1,\ldots,x_n$ | $n$ | $y_1$ |
| 第一次 Decode | $y_1$ | $n+1$ | $y_2$ |
| 第二次 Decode | $y_2$ | $n+2$ | $y_3$ |

**第一个输出 token 是用 Prefill 最后一个位置的 logits 选出来的。** 这时候虽然已经知道了 $y_1$ 的 ID，模型却还没有算过 $y_1$ 的 K、V。等下一次把它送进去，才有了它的 K、V，同时得到了用来预测 $y_2$ 的分数。

所以只需要生成一个 token 的话，Prefill 完做一次选择就可以结束了。如果在第 $m$ 个 token 停止，按上面的方式就是一次 Prefill 加 $m-1$ 次单 token 的 Decode。可以对照一下 [Meta 的生成循环](https://github.com/meta-llama/llama3/blob/a0940f9cf7065d45bb6675660f80d305c041a754/llama/generation.py#L179-L208)。

## 为什么可以缓存 K、V

先看第一层。把 $y_1$ 接到输入末尾，前面 $n$ 个 token 的词向量和位置都没变。算第 $i$ 个位置的时候，由于有因果 mask，它只能看到第 1 到第 $i$ 个位置。新加进来的 $y_1$ 根本没有参与这次加权求和。

再往后看，RMSNorm 和 FFN 都是对每个位置单独计算的，残差也是对应位置相加。所以第一层输出的前 $n$ 列没变。既然第二层输入的前 $n$ 列没变，同样的道理，第二层输出的前 $n$ 列也没变。一直推到最后一层都成立。

这里的前提是模型参数、已有前缀、位置和掩码规则保持不变。换成上一篇可以双向看的 Encoder，新加一列就可能改变原来每一列的输出，这个结论也就不成立了。

现在单独取某一层的一个头。记这一层已经保存的矩阵为 $K_n,V_n$，新位置投影出来的向量为 $q,k,v$。这里的 $q,k$ 已经做了 RoPE。还是按上一篇的列向量来写：

$$
\begin{aligned}
K_{n+1}&=[K_n,\ k],\\
V_{n+1}&=[V_n,\ v],\\
b&=V_{n+1}\operatorname{softmax}
\left(\frac{K_{n+1}^{T}q}{\sqrt{d_h}}\right).
\end{aligned}
$$

$d_h$ 是一个头的维度。$K_{n+1}^{T}q$ 是一个 $(n+1)\times1$ 的列向量。和上一篇的 $K^TQ$ 对比一下，**这次只算了注意力分数矩阵的最后一列**。

这也就解释了为什么叫 KV Cache。计算这一列需要以前所有的 $k,v$，却用不到以前的 $q$。下一个位置的 query 又会变，刚算出来的这一列注意力权重也用不上了。

还有一点，每一层的输入和投影矩阵都不一样，所以**每一层都要保存自己的 K、V**。在 [Llama 3 的实现](https://github.com/meta-llama/llama3/blob/a0940f9cf7065d45bb6675660f80d305c041a754/llama/model.py#L154-L188)里，先对新位置的 Q、K 做旋转，再把旋转后的 K 和投影得到的 V 写到各自的缓存里。下次读出旧的 K，不需要再旋转一遍。

## KV Cache 要占多少显存

上一篇讲多头注意力的时候，一个 query 头对应一组自己的 K、V。现在也可以让几个 query 头共用一组 K、V。设 query 头数为 $H_q$，K、V 的头数为 $H_{kv}$。

- **MHA**：$H_{kv}=H_q$，每个 query 头各用一组。
- **MQA**：$H_{kv}=1$，所有 query 头共用一组。
- **GQA**：把 query 头分组，组内共用一组 K、V。

共用 K、V 以后，各个头仍然有各自的 query 投影。即使用的是同一个 $K$，乘上不同的 $q$，算出来的注意力权重也可以不同。[GQA](https://arxiv.org/abs/2305.13245) 减少了要存的 K、V，并没有把同一组里几个头的输出变成一样。

假设有 $L$ 层，每层都是全长注意力，K、V 每个头的维度都是 $d_h$，每个元素占 $s$ 字节。一条序列已经缓存了 $T$ 个 token，不考虑预分配和对齐，缓存本身的大小就是

$$
M_{\rm KV}=2LTH_{kv}d_hs\quad\text{bytes}.
$$

开头的 2 分别是 K 和 V。这里乘的是 $H_{kv}$，不是 $H_q$。

按 [Llama 3 论文表 3](https://arxiv.org/html/2407.21783v3) 的 8B 配置来算，32 层，隐藏层维度 4096，32 个 query 头，8 个 KV 头。每个头的维度是 $4096/32=128$。假设 KV Cache 使用 BF16，一个元素占 2 字节，每增加一个 token 就要多存

$$
2\times32\times8\times128\times2
=131072\ \text{bytes}=128\ \text{KiB}.
$$

回到开头的 8192 个 token，一条序列就占了 **1 GiB**。如果其他参数不变，把 8 个 KV 头换成 32 个，就是 4 GiB；换成 1 个，就是 128 MiB。这里只比较缓存大小，不代表可以直接改一个已经训练好的模型的头数。

同时处理多条独立序列时，要把各条序列实际缓存的 token 数加起来。模型权重可以共用，各个请求的历史通常不同。即使权重量化成了 4 bit，如果 KV Cache 还是 BF16，上面这笔账也没变。

## 有了缓存，上下文长了为什么还是会慢

再看一眼 $K_{n+1}^Tq$。虽然只算一列，但是这一列有 $n+1$ 个数。做完 softmax 以后，还要对 $n+1$ 个 value 加权求和。

所以对于全长注意力，Prefill 处理 $n$ 个位置，需要计算的有效位置对有 $n(n+1)/2$ 个。到了单步 Decode，有了 KV Cache，这一步只需要算新位置和已有位置的关系，注意力部分的计算量随上下文长度线性增长。新位置自己的投影和 FFN 也仍然要算。

缓存放在显存里，使用的时候还得读。上下文很长时，反复读取历史 K、V 的[显存带宽开销](https://arxiv.org/abs/1911.02150)也会很可观。至于某次推理具体慢在哪里，还要看模型权重、批量大小和实际用的算子。

[vLLM 的 PagedAttention](https://arxiv.org/abs/2309.06180) 把 KV Cache 分块管理，逻辑上相邻的 token 不必在物理显存里连续存放。这样可以按需分配，减少碎片，也便于共享相同的前缀。至于一个新的 $q$ 需要和多少个 $k$ 做内积，单靠分页并没有改变它。

所以开头那个问题可以分成两句来回答：前面 8192 个位置的隐藏状态不用再算一遍。但把新生成的 token 送回模型时，它仍然要在每一层读前面 8192 个位置的 K、V。
