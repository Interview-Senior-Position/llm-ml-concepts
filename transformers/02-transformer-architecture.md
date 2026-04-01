# Transformer architecture

**Navigate:** [Home](../README.md) · **Previous:** [Attention](01-attention.md) · **Next:** [Positional encoding & KV cache](03-positional-encoding-kv-cache.md)

---

## Encoder block (BERT-style)

- Multi-head self-attention
- Feed-forward network (often \(4\times\) hidden dim)
- Residual connections + LayerNorm (Pre-LN vs Post-LN variants exist)

```python
import torch.nn as nn

class FFN(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.lin1 = nn.Linear(d_model, d_ff)
        self.act = nn.GELU()
        self.lin2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.lin2(self.act(self.lin1(x)))
```

## Decoder block (GPT-style)

Causal self-attention + FFN; stacked to form autoregressive LM.

## Encoder–decoder (T5, original Transformer)

Encoder sees full source; decoder cross-attends to encoder memory.

---

## Conceptual questions

1. What is the role of the **feed-forward** sublayer after attention?
2. Why are **residual** connections important for optimization depth?
3. Compare **encoder-only**, **decoder-only**, and **encoder–decoder** designs with example tasks for each.
4. What does **parameter sharing** across layers mean and when is it used?

---

**Navigate:** [Home](../README.md) · **Previous:** [Attention](01-attention.md) · **Next:** [Positional encoding & KV cache](03-positional-encoding-kv-cache.md)
