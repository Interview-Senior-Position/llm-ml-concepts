# Word embeddings (Word2Vec, GloVe, fastText)

**Navigate:** [Home](../README.md) · **Previous:** [Tokenization](01-tokenization-and-representation.md) · **Next:** [N-grams & neural LMs](03-ngrams-and-neural-lms.md)

---

## Static embeddings

Each word type maps to a vector \(e_w \in \mathbb{R}^d\). **Distributional hypothesis:** similar contexts imply similar meaning.

## Word2Vec intuition

- **Skip-gram:** predict context from center word.
- **CBOW:** predict center from context.

**Negative sampling** trains binary classifiers to distinguish true context pairs from noise.

```python
import numpy as np

# Toy: softmax over vocab too expensive at scale — negative sampling replaces full softmax
def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))
```

## GloVe

Co-occurrence statistics factorized into word vectors (global matrix factorization view).

## fastText

Subword n-grams → better for morphology and rare words.

---

## Conceptual questions

1. Why are analogies like `king - man + woman ≈ queen` plausible in embedding space?
2. What biases can static embeddings inherit from corpora?
3. Why do **contextual** embeddings (ELMo, Transformers) supersede static vectors for many NLP tasks?
4. How does increasing embedding dimension affect **capacity** vs overfitting on small corpora?

---

**Navigate:** [Home](../README.md) · **Previous:** [Tokenization](01-tokenization-and-representation.md) · **Next:** [N-grams & neural LMs](03-ngrams-and-neural-lms.md)
