# Pre-training objectives

**Navigate:** [Home](../README.md) · **Previous:** [Scaling & families](01-scaling-and-families.md) · **Next:** [Context & long context](03-context-and-long-context.md)

---

## Causal language modeling (CLM)

Predict next token: standard for GPT-like models.

## Masked language modeling (MLM)

Mask random tokens; predict them from bidirectional context (BERT).

## Span corruption (T5)

Replace corrupted spans with sentinel; encoder–decoder reconstructs.

## Code snippet — CLM loss mask (conceptual)

```python
import torch
import torch.nn.functional as F

def clm_loss(logits, labels, ignore_index=-100):
    # logits: (B, T, V); labels: (B, T) with future/pad masked to ignore_index
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)),
        labels[:, 1:].reshape(-1),
        ignore_index=ignore_index,
    )
```

## Multimodal & others

Contrastive (CLIP), prefix LM, diffusion objectives — broader pre-training landscape.

---

## Conceptual questions

1. Why is CLM natural for **autoregressive generation** but not for fill-in-the-blank without adaptation?
2. What **label leakage** issues motivated careful masking strategies in BERT training?
3. How does **denoising** in T5 differ from pure next-token prediction?
4. Why might you combine **multi-task** objectives during pre-training?

---

**Navigate:** [Home](../README.md) · **Previous:** [Scaling & families](01-scaling-and-families.md) · **Next:** [Context & long context](03-context-and-long-context.md)
