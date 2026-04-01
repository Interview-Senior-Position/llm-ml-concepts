# Tokenization & text representation

**Navigate:** [Home](../README.md) · **Previous:** [RNN, LSTM, GRU](../deep-learning/06-rnn-lstm-gru.md) · **Next:** [Word embeddings](02-word-embeddings.md)

---

## From characters to subwords

- **Character-level:** small vocab; long sequences.
- **Word-level:** huge vocab; OOV issues.
- **Subword (BPE, WordPiece, SentencePiece):** balances frequency and coverage—**standard for LLMs**.

### Fake BPE-style merge intuition

```python
from collections import Counter

def pair_counts(word_pieces):
    c = Counter()
    for w in word_pieces:
        for a, b in zip(w, w[1:]):
            c[(a, b)] += 1
    return c

# Real BPE repeatedly merges highest-count adjacent pairs in corpus
```

## Special tokens

`[CLS]`, `[SEP]`, `<s>`, `<|endoftext|>`, padding—model- and training-dependent.

## Encoding pipeline (conceptual)

`text -> tokenizer -> token ids -> embedding lookup -> model`

---

## Conceptual questions

1. Why does a larger vocabulary reduce sequence length but increase embedding parameter count?
2. What is an **OOV** word and how do subword models mitigate it?
3. Why can tokenization affect **fair comparison** between models?
4. How does **byte-level** BPE relate to handling arbitrary Unicode?

---

**Navigate:** [Home](../README.md) · **Previous:** [RNN, LSTM, GRU](../deep-learning/06-rnn-lstm-gru.md) · **Next:** [Word embeddings](02-word-embeddings.md)
