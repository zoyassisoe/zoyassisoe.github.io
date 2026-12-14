---
title: "从 Transformer 到大语言模型：推理与 KV Cache"
date: 2026-12-14
author: zoyass
tags: [读书笔记]
permalink: /2026/12/14/llm-inference-kv-cache/
---

接上一篇 [Self-Attention](https://zoyassisoe.github.io/2024/01/09/self-attention/)，仍然把一个向量写成一列。现在给输入矩阵 $X$ 增加一列，前面哪些计算可以省掉？

## 1. Decoder-only

<figure id="llama-architecture" style="margin:1.25em 0;text-align:center;">
<div style="overflow-x:auto;" role="region" aria-label="Llama 3.1 官方架构图，可横向滚动" tabindex="0">
<a href="https://zoyassisoe.github.io/2026/12/14/llm-inference-kv-cache/llama-3-1-meta-original.png"><img src="https://zoyassisoe.github.io/2026/12/14/llm-inference-kv-cache/llama-3-1-meta-original.png" alt="Meta 官方 Llama 3.1 架构图：文本 token 经嵌入、多个自注意力与前馈网络块后输出下一个 token，再送回输入。" width="3840" height="1050" style="display:block;width:100%;min-width:620px;height:auto;margin:0 auto;background:#fff;"></a>
</div>
<figcaption>Meta 官方 <a href="https://ai.meta.com/blog/meta-llama-3-1/">Llama 3.1 发布文章</a>原图。图示为 Decoder-only 主干和自回归循环，层内的 RMSNorm、RoPE 和 GQA 见下文。</figcaption>
</figure>

以 [Llama 3](https://arxiv.org/html/2407.21783v3) 的文本模型为例，提示词和生成的 token 在同一条序列中。和上一篇相比，去掉了 Encoder 和 Cross-Attention，保留了带因果 mask 的 Self-Attention。

设一层的输入为 $X=(x^1,\ldots,x^n)\in\mathbb{R}^{d\times n}$。把一个子层记为 $F$，比较一下归一化的位置：

$$
\begin{aligned}
\text{Post-LN}:&\quad Y=\operatorname{LN}(X+F(X)),\\
\text{Pre-Norm}:&\quad Y=X+F(N(X)).
\end{aligned}
$$

这里 $N$ 取 RMSNorm，对每列单独计算：

$$
N(x)=g\odot\frac{x}{\sqrt{\frac1d\sum_{i=1}^d x_i^2+\epsilon}}.
$$

$g$ 是可学习参数，$\odot$ 表示逐元素相乘。将多头 Attention 和 FFN 代入，一层的计算为

$$
\begin{aligned}
U&=X+\operatorname{Attention}(N_1(X)),\\
Y&=U+\operatorname{FFN}(N_2(U)).
\end{aligned}
$$

**Attention.** 令 $a^i=N_1(x^i)$。取其中一个头，使用 [RoPE](https://arxiv.org/html/2104.09864v5)：

$$
\begin{aligned}
q^i&=R_iW^q a^i,\\
k^j&=R_jW^k a^j,\\
v^j&=W^v a^j.
\end{aligned}
$$

$R_i$ 是第 $i$ 个位置对应的旋转矩阵。于是

$$
\begin{aligned}
\alpha_{ij}&=\langle q^i,k^j\rangle\\
&=(W^q a^i)^T R_{j-i}(W^k a^j).
\end{aligned}
$$

**FFN.** 将原来的 ReLU 前馈网络换成 [SwiGLU](https://arxiv.org/html/2302.13971v1)，对任意一列 $u$ 有

$$
\operatorname{FFN}(u)=W_2\big[\operatorname{SiLU}(W_1u)\odot W_3u\big].
$$

## 2. 推理

输入文本经 Tokenizer 得到 $n$ 个 token，记为 $s_1,\ldots,s_n$。令 $E$ 为词嵌入矩阵，$L$ 为层数，则

$$
\begin{aligned}
X_0&=(E_{:,s_1},\ldots,E_{:,s_n}),\\
X_\ell&=\operatorname{Block}_\ell(X_{\ell-1}),\quad \ell=1,\ldots,L.
\end{aligned}
$$

取 $X_L$ 的最后一列 $x_L^n$，经最终归一化 $N_f$，映射到词表上得到 logits：

$$
\begin{aligned}
z_n&=W_{\rm out}N_f(x_L^n),\\
P(s_{n+1}=j\mid s_1,\ldots,s_n)
&=[\operatorname{softmax}(z_n)]_j.
\end{aligned}
$$

从该分布采样，或者直接取 $\arg\max_j z_{n,j}$。记新生成的 token 依次为 $y_1,y_2,\ldots$，开启 KV Cache 后：

| 阶段 | 本次输入 | 缓存长度 | 预测 |
| --- | --- | --- | --- |
| Prefill | $s_1,\ldots,s_n$ | $n$ | $y_1$ |
| Decode 1 | $y_1$ | $n+1$ | $y_2$ |
| Decode 2 | $y_2$ | $n+2$ | $y_3$ |

注意，选出 $y_1$ 时还没有计算它的 K、V。按上面的[自回归推理方式](https://github.com/meta-llama/llama3/blob/a0940f9cf7065d45bb6675660f80d305c041a754/llama/generation.py#L179-L208)，生成 $m$ 个 token 需要 1 次 Prefill 和 $m-1$ 次单 token 的 Decode。

## 3. KV Cache

沿用上一篇的记号，每个头的维度为 $d_h$，第 $i$ 列对应第 $i$ 个 query。

$$
\begin{aligned}
A&=\frac{K^TQ}{\sqrt{d_h}}+M,\\
M_{ji}&=\begin{cases}0,&j\le i,\\-\infty,&j>i,\end{cases}\\
\widehat A&=\operatorname{softmax}_{\rm col}(A),\\
B&=V\widehat A.
\end{aligned}
$$

将 $B$ 的第 $i$ 列展开：

$$
b^i=\sum_{j=1}^{i}
\frac{\exp(\alpha_{ij}/\sqrt{d_h})}
{\sum_{r=1}^{i}\exp(\alpha_{ir}/\sqrt{d_h})}v^j.
$$

求和的上限是 $i$，而不是序列长度 $n$。模型、已有 token、位置和掩码规则不变时，在末尾增加一个 token，前 $n$ 列的结果不变。RMSNorm 和 FFN 都是逐列计算的，故逐层有

$$
X_\ell(s_1,\ldots,s_n,y_1)
=\big[X_\ell(s_1,\ldots,s_n),\ x_\ell^{n+1}\big].
$$

所以每一层只需要算新的一列。省略层号，将该层原来缓存的 K、V 记为 $K_n,V_n$，则

$$
\begin{aligned}
K_{n+1}&=[K_n,\ k^{n+1}],\\
V_{n+1}&=[V_n,\ v^{n+1}],\\
b^{n+1}&=V_{n+1}\operatorname{softmax}
\left(\frac{K_{n+1}^Tq^{n+1}}{\sqrt{d_h}}\right).
\end{aligned}
$$

看一下最后一步的维度：

$$
\underbrace{K_{n+1}^T}_{(n+1)\times d_h}
\underbrace{q^{n+1}}_{d_h\times1}
\in\mathbb{R}^{(n+1)\times1}.
$$

只用到了当前的 $q^{n+1}$ 和所有的 K、V，故不需要缓存以前的 Q。各层的输入和投影矩阵不同，K、V 也要[分层缓存](https://github.com/meta-llama/llama3/blob/a0940f9cf7065d45bb6675660f80d305c041a754/llama/model.py#L154-L188)。

## 4. 显存和计算量

设有 $H_q$ 个 query 头，$H_{kv}$ 组 K、V。同一组的多个 query 头[共用 K、V](https://arxiv.org/abs/2305.13245)，各自计算注意力权重。

$$
\begin{aligned}
\text{MHA}:&\quad H_{kv}=H_q,\\
\text{GQA}:&\quad 1<H_{kv}<H_q,\\
\text{MQA}:&\quad H_{kv}=1.
\end{aligned}
$$

每层缓存 $T$ 个 token，每个元素占 $s$ 字节。一条序列的 KV Cache 大小如下，系数 2 对应 K 和 V：

$$
M_{\rm KV}=2LTH_{kv}d_hs
\quad\text{bytes}.
$$

按 [Llama 3 8B 的配置](https://arxiv.org/html/2407.21783v3)，$L=32$，$H_q=32$，$H_{kv}=8$，$d_h=4096/32=128$。用 BF16 缓存，$s=2$，则

$$
\begin{aligned}
M_{\rm KV}/T&=2\times32\times8\times128\times2\\
&=128\ \text{KiB},\\
M_{\rm KV}(8192)&=8192\times128\ \text{KiB}=1\ \text{GiB}.
\end{aligned}
$$

最后只看一个头里算分数和加权求和的计算量。全长因果注意力下，预填充 $n$ 个位置和随后单步解码分别为

$$
\begin{aligned}
\text{Prefill}:&\quad \sum_{i=1}^n i\,d_h=O(n^2d_h),\\
\text{Decode}:&\quad (n+1)d_h=O(nd_h).
\end{aligned}
$$

KV Cache 省掉了前 $n$ 列的重复计算，但新的一列仍然有 $n+1$ 个分数要算，上下文越长，需要[读取的 K、V](https://arxiv.org/abs/1911.02150) 也越多。
