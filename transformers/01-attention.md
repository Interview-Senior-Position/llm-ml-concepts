# Attention & self-attention

**Navigate:** [Home](../README.md) · **Previous:** [N-grams & neural LMs](../nlp/03-ngrams-and-neural-lms.md) · **Next:** [Transformer architecture](02-transformer-architecture.md)

---

## Query–Key–Value

Given queries \(Q\), keys \(K\), values \(V\) (as matrices):

\[
\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
\]

**Scaled dot-product** prevents softmax saturation when \(d_k\) is large.

```python
import numpy as np

def softmax_rows(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

def attention(Q, K, V):
    d_k = Q.shape[1]
    scores = (Q @ K.T) / np.sqrt(d_k)
    attn = softmax_rows(scores)
    return attn @ V, attn
```

## Self-attention

\(Q, K, V\) all derived from the **same** sequence (via learned projections). Each position attends to all positions.

## Masking

**Causal mask** for autoregressive LM: positions cannot attend to future tokens.

---

## Conceptual questions

1. Why scale by \(\sqrt{d_k}\)?
2. What is \(O(T^2)\) complexity referring to in full self-attention over sequence length \(T\)?
3. How does **cross-attention** differ from self-attention in encoder–decoder models?
4. Name one **linear attention** or **sparse attention** motivation.

---

**Navigate:** [Home](../README.md) · **Previous:** [N-grams & neural LMs](../nlp/03-ngrams-and-neural-lms.md) · **Next:** [Transformer architecture](02-transformer-architecture.md)
