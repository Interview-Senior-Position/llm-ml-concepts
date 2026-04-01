# N-grams & neural language models

**Navigate:** [Home](../README.md) · **Previous:** [Word embeddings](02-word-embeddings.md) · **Next:** [Attention](../transformers/01-attention.md)

---

## Count-based language models

Markov assumption: \(P(w_t | w_{<t}) \approx P(w_t | w_{t-n+1:t-1})\). Smoothing (Kneser–Ney, etc.) fights sparsity.

## Neural language models

Use learned embeddings + RNN / CNN / Transformer to condition on **variable** history.

**Next-token objective:**

\[
\max \sum_t \log P(w_t | w_{<t})
\]

```python
import torch
import torch.nn as nn

class TinyLM(nn.Module):
    def __init__(self, vocab, d_model, n_layers=1):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.rnn = nn.GRU(d_model, d_model, num_layers=n_layers, batch_first=True)
        self.out = nn.Linear(d_model, vocab)

    def forward(self, token_ids):
        x = self.emb(token_ids)
        h, _ = self.rnn(x)
        logits = self.out(h)
        return logits
```

## Perplexity

\(\mathrm{PPL} = \exp\left(-\frac{1}{T}\sum_t \log p(w_t|w_{<t})\right)\). Lower is better (for same tokenization).

---

## Conceptual questions

1. Why do n-gram models suffer **sparsity** as \(n\) grows?
2. What does perplexity actually measure about a model?
3. How does teacher forcing differ from **autoregressive generation** at inference?
4. Why does predicting the **next token** produce generalizable representations?

---

**Navigate:** [Home](../README.md) · **Previous:** [Word embeddings](02-word-embeddings.md) · **Next:** [Attention](../transformers/01-attention.md)
