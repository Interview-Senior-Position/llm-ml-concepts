# Decoding & sampling

**Navigate:** [Home](../README.md) · **Previous:** [Context & long context](03-context-and-long-context.md) · **Next:** [Fine-tuning & SFT](../training/01-fine-tuning-and-sft.md)

---

## Greedy decoding

Pick argmax each step; fast but repetitive.

## Beam search

Keep top-\(k\) partial hypotheses; good for structured outputs with scores—less common in open-ended chat.

## Stochastic sampling

Sample from softmax distribution; **temperature** scales logits:

\[
p_i \propto \exp(z_i / T)
\]

Low \(T\) → peaked; high \(T\) → flat.

```python
import numpy as np

def sample_token(logits, temperature=1.0):
    z = logits / max(temperature, 1e-6)
    z = z - np.max(z)
    p = np.exp(z) / np.sum(np.exp(z))
    return np.random.choice(len(p), p=p)
```

## Top-\(k\), top-\(p\) (nucleus)

Truncate distribution to likely tail to reduce garbage tails.

## Speculative decoding

Draft small model proposes tokens; large model verifies in parallel for speedups.

---

## Conceptual questions

1. Why does greedy decoding often produce **loops**?
2. What failure mode does high temperature exacerbate?
3. When might you prefer **beam search** over sampling?
4. How does **logit bias** or constrained decoding enforce JSON / grammar?

---

**Navigate:** [Home](../README.md) · **Previous:** [Context & long context](03-context-and-long-context.md) · **Next:** [Fine-tuning & SFT](../training/01-fine-tuning-and-sft.md)
