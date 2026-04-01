# RAG & tool use

**Navigate:** [Home](../README.md) · **Previous:** [Prompt engineering](01-prompt-engineering.md) · **Next:** [Agents & planning](03-agents-and-planning.md)

---

## Retrieval-augmented generation (RAG)

Retrieve documents/snippets relevant to query, inject into prompt, then generate—**grounds** answers in external corpora (imperfectly).

### Chunking & embedding retrieval (conceptual)

```python
import numpy as np

def cosine_topk(query_vec, doc_vecs, k=5):
    q = query_vec / (np.linalg.norm(query_vec) + 1e-9)
    d = doc_vecs / (np.linalg.norm(doc_vecs, axis=1, keepdims=True) + 1e-9)
    scores = d @ q
    return np.argpartition(-scores, kth=k-1)[:k]
```

## Tool use / function calling

Expose structured **tools** (search, calculator, DB) the model can invoke via schemas (JSON).

## Failure modes

Bad retrieval, stale corpora, prompt injection via retrieved text, tool misuse.

---

## Conceptual questions

1. When does RAG beat simply increasing model **param count**?
2. What is **hybrid retrieval** (lexical + dense) trying to fix?
3. How does **prompt injection** differ from traditional code injection?
4. Why re-rank retrieved chunks before synthesis?

---

**Navigate:** [Home](../README.md) · **Previous:** [Prompt engineering](01-prompt-engineering.md) · **Next:** [Agents & planning](03-agents-and-planning.md)
